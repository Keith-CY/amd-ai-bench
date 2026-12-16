"""Use pinned public datasets as data only, with no downloaded Python or pip dependencies."""

import json
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(1, str(SRC.parent))
import bench as b
from cases import (
    GROUPS,
    PROTOCOL,
    check_instruction,
    digest,
    grade,
    pack,
    paragraph,
    rank,
)
from sqlgrade import sql_task

SOURCES = json.loads((SRC / "sources.json").read_text())
TEMPLATES = json.loads((SRC / "longprompts.json").read_text())
IF_KEYS = [
    1629,
    1675,
    2790,
    3453,
    3323,
    1187,
    1446,
    1939,
    2832,
    2314,
    2857,
    1075,
    1498,
    2142,
    2107,
    2350,
    2567,
    2485,
    1005,
    1372,
]
CACHE = b.BASE / "public90-data-v1"


def ensure(x, msg):
    if not x:
        raise RuntimeError(msg)


def fetch(group):
    s = SOURCES[group]
    dst = CACHE / (group + "-" + s["sha256"][:14] + "-" + s["file"].split("/")[-1])
    if dst.is_file() and not dst.is_symlink() and b.sha(dst) == s["sha256"]:
        print("Verified cached data", s["repo"])
        return dst
    partial = dst.with_suffix(dst.suffix + ".part")
    for ix, url in enumerate(s["urls"]):
        print("Download and verify", s["repo"], s["file"], "mirror", ix + 1, flush=True)
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "GEEKOM-Public90/1.0", "Accept-Encoding": "identity"}
            )
            with urllib.request.urlopen(req, timeout=65) as resp, partial.open("xb") as out:
                ensure(
                    resp.geturl().startswith("https://") and resp.status == 200,
                    "requires HTTPS full response",
                )
                while True:
                    data = resp.read(1024 * 1024)
                    if not data:
                        break
                    out.write(data)
                    ensure(out.tell() <= s["bytes_cap"], "Source exceeds expected size")
            ensure(b.sha(partial) == s["sha256"], "dataset SHA256 mismatch")
            partial.replace(dst)
            return dst
        except Exception as e:
            print("Download failed", type(e).__name__, getattr(e, "code", ""), flush=True)
            if ix < 2:
                time.sleep(2 * (ix + 1))
        finally:
            partial.unlink(missing_ok=True)
    raise RuntimeError(s["repo"] + " Download or checksum failed. Retry later.")


def lines(fp):
    return [(n, json.loads(line)) for n, line in enumerate(fp, 1) if line.strip()]


def task(g, j, source_id, n, prompt, gold, limit, **extras):
    return dict(
        id=g + ("%02d" % j),
        group=g,
        source=GROUPS[g].split(" · ")[0],
        source_id=str(source_id),
        source_line=n,
        question=prompt,
        question_hash=digest(prompt),
        gold=gold,
        limit=limit,
        **extras,
    )


def short(group, p):
    with p.open("rb") as f:
        a = lines(f)
    ensure(len(a) == dict(P=800, I=541, R=1319)[group], "Unexpected row count " + group)
    if group == "I":
        by = {int(r["key"]): (n, r) for n, r in a}
        selected = [by[k] for k in IF_KEYS]
    else:
        selected = sorted(a, key=lambda x: rank(group + "/" + str(x[0])))[:20]
    for j, (n, r) in enumerate(selected, 1):
        if group == "R":
            ensure("####" in r["answer"], "Missing reference answer")
            prompt = (
                r["question"]
                + "\n\nSolve the problem. End your response with a line containing #### followed by only the final number."
            )
            yield task("R", j, "test.jsonl#L%d" % n, n, prompt, r["answer"].split("####")[-1].strip(), 1536)
        elif group == "P":
            prompt = (
                "Predict the return value of the following Python function call. Output only one Python literal. Quote strings, escape newlines and keep the correct Python types. Do not write an explanation.\n\n"
                + r["code"]
                + "\n\nCall: f("
                + r["input"]
                + ")\nReturn value:"
            )
            yield task("P", j, r["id"], n, prompt, r["output"], 1024)
        else:
            ensure(len(r["instruction_id_list"]) == len(r["kwargs"]) == 1, "IFEval Sampling rule changed")
            gold = dict(instruction=r["instruction_id_list"][0], args=r["kwargs"][0])
            check_instruction(gold, "example")
            yield task("I", j, "key=" + str(r["key"]), n, r["prompt"], gold, 2048)


def wiki(archive):
    # Read only the three named test artifacts. Never extract arbitrary tar members.
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="read-test-") as tmp:
        tmp = Path(tmp)
        names = {"test.jsonl", "test.tables.jsonl", "test.db"}
        with tarfile.open(archive, "r|bz2") as tar:
            for member in tar:
                base = Path(member.name).name
                if not member.isfile() or base not in names:
                    continue
                ensure(0 < member.size < 300000000, "WikiSQL Unexpected file size")
                with tar.extractfile(member) as inp, (tmp / base).open("xb") as out:
                    shutil.copyfileobj(inp, out)
                names.remove(base)
                if not names:
                    break
        ensure(not names, "WikiSQL Missing test file")
        with (tmp / "test.jsonl").open("rb") as f:
            items = lines(f)
        ensure(len(items) == 15878, "WikiSQL Unexpected sample count")
        with (tmp / "test.tables.jsonl").open("rb") as f:
            tables = {}
            for line in f:
                if not line.strip():
                    continue
                m = json.loads(line)
                tables[m["id"]] = {k: m[k] for k in ("header", "types")}
        seen = set()
        selected = []
        with closing(sqlite3.connect((tmp / "test.db").as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            for n, r in sorted(items, key=lambda x: rank("S/" + str(x[0]))):
                tid = r["table_id"]
                if tid in seen or tid not in tables:
                    continue
                try:
                    prompt, gold, table = sql_task(r, tables[tid], db)
                except (ValueError, OverflowError, IndexError, sqlite3.Error):
                    continue
                seen.add(tid)
                selected.append(
                    task(
                        "S",
                        len(seen),
                        "test.jsonl#L%d/%s" % (n, tid),
                        n,
                        prompt,
                        gold,
                        768,
                        table=table,
                        original_sql=r["sql"],
                    )
                )
                if len(seen) == 20:
                    break
        ensure(len(selected) == 20, "Too few valid WikiSQL tables")
        return selected


def longcases(archive):
    tasks = []
    with zipfile.ZipFile(archive) as z:
        for lang in ("zh", "en"):
            dataset = "passage_retrieval_" + lang
            members = [
                m for m in z.infolist() if Path(m.filename).name == dataset + ".jsonl" and not m.is_dir()
            ]
            ensure(
                len(members) == 1 and members[0].file_size < 80000000, "LongBench invalid file " + dataset
            )
            with z.open(members[0]) as f:
                items = lines(f)
            ensure(len(items) >= 5, "LongBench insufficient records")
            for n, r in sorted(items, key=lambda x: rank(dataset + "/" + str(x[0])))[:5]:
                prompt = TEMPLATES[lang].format(context=r["context"], input=r["input"])
                ans = [str(a) for a in r["answers"]]
                ensure(
                    r["context"] and r["input"] and ans and all(1 <= paragraph(a) <= 100 for a in ans),
                    "LongBench invalid answer key",
                )
                tasks.append(
                    task(
                        "L",
                        len(tasks) + 1,
                        dataset + "/" + str(r.get("_id") or ("L%d" % n)),
                        n,
                        prompt,
                        ans,
                        256,
                        subset=dataset,
                    )
                )
    return tasks


def validate(tasks):
    ensure(
        Counter(t["group"] for t in tasks) == {"S": 20, "P": 20, "R": 20, "I": 20, "L": 10},
        "Quota mismatch",
    )
    for key in ("id", "source_id", "question_hash"):
        ensure(len({t[key] for t in tasks}) == 90, "Repeated question " + key)
    for t in tasks:
        ensure(t["question_hash"] == digest(t["question"]), "Prompt checksum failed")
        g = t["group"]
        a = t["gold"]
        if g == "I":
            check_instruction(a, "example")
            continue
        raw = a["sql"] if g == "S" else ("#### " + a if g == "R" else a[0] if g == "L" else a)
        ensure(grade(t, raw, "stop")[0], "Reference answer failed self-test " + t["id"])
    return sorted(tasks, key=lambda t: rank("order/" + t["id"]))


def save(tasks, root):
    tasks = validate(tasks)
    doc = "".join(pack(t) + "\n" for t in tasks)
    path = root / "questions.jsonl"
    path.write_text(doc, encoding="utf8")
    manifest = {
        "protocol": PROTOCOL,
        "questions_sha256": digest(doc),
        "datasets": SOURCES,
        "selection_seed": 8050,
        "selection": "P and R: 20 by SHA256 rank of line numbers. S: first 20 valid distinct tables with nonempty results by the same rank. I: fixed 20 keys across ten single-rule types. L: 5 per language by line hash. One-based source lines. See prepare.py.",
        "samples": [
            {k: t[k] for k in ["id", "source", "source_id", "source_line", "question_hash", "limit"]}
            for t in tasks
        ],
    }
    b.write(root / "manifest.json", manifest)
    return manifest


def main():
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    ensure(CACHE.resolve().parent == b.BASE and not CACHE.is_symlink(), "Invalid cache path")
    tasks = []
    for g in "PRISL":
        f = fetch(g)
        items = wiki(f) if g == "S" else longcases(f) if g == "L" else list(short(g, f))
        tasks.extend(items)
        print("Prepared", GROUPS[g], len(items), "questions", flush=True)
    m = save(tasks, CACHE)
    print("90 questions verified. SHA-256", m["questions_sha256"], flush=True)


if __name__ == "__main__":
    main()
