"""Rebuild the report from the measured rows alone. No GPU or third-party packages."""

import csv
import json
import sys
from html import escape
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workloads import ORDER


def key(row):
    return row["quant"], row["mode"], row["id"], row["rep"]


def pairs(rows):
    index = {key(r): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate observations.")
    result = []
    for a in rows:
        if a["mode"] != "plain":
            continue
        b = index.get((a["quant"], "mtp", a["id"], a["rep"]))
        if not b:
            continue
        for k in ("input", "prompt_sha256", "limit", "lang", "scene", "target"):
            if a[k] != b[k]:
                raise ValueError("Unmatched " + k)
        result.append(
            {
                **{k: a[k] for k in ("quant", "scene", "id", "lang", "target", "rep", "input", "limit")},
                **{
                    m["mode"] + "_" + k: m[k]
                    for m in [a, b]
                    for k in ("decode_tps", "output", "wall_s", "prefill_tps", "finish")
                },
                "accepted": b["accepted"],
                "draft_n": b["draft_n"],
                "acceptance_pct": b["acceptance_pct"],
                "speedup": b["decode_tps"] / a["decode_tps"],
                "wall_saved_s": a["wall_s"] - b["wall_s"],
                "same_answer": a["response_sha256"] == b["response_sha256"],
            }
        )
    return sorted(result, key=lambda r: (r["scene"], r["quant"], r["id"], r["rep"]))


def summarize(records, detail=False):
    groups = {}
    for row in records:
        name = row["id"] if detail else row["scene"]
        groups.setdefault((name, row["quant"]), []).append(row)
    for (name, quant), group in sorted(
        groups.items(), key=lambda item: (ORDER.index(item[1][0]["scene"]), item[0])
    ):

        def mid(k):
            return median(r[k] for r in group)

        draft = sum(r["draft_n"] for r in group)
        accepted = sum(r["accepted"] for r in group)
        matches = [r for r in group if r["same_answer"]]
        yield dict(
            group=name,
            quant=quant,
            pairs=len(group),
            input_median=mid("input"),
            plain_tps=mid("plain_decode_tps"),
            mtp_tps=mid("mtp_decode_tps"),
            accepted=accepted,
            draft_n=draft,
            acceptance_pct=100 * accepted / draft if draft else None,
            speedup=mid("speedup"),
            same_answer=len(matches),
            matched_speedup=median(r["speedup"] for r in matches) if matches else None,
            plain_output=mid("plain_output"),
            mtp_output=mid("mtp_output"),
            plain_wall_s=mid("plain_wall_s"),
            mtp_wall_s=mid("mtp_wall_s"),
            wall_saved_s=mid("wall_saved_s"),
            plain_capped=sum(r["plain_finish"] == "length" for r in group),
            mtp_capped=sum(r["mtp_finish"] == "length" for r in group),
        )


def export(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def fmt(n, places=2):
    return "—" if n is None else f"{n:.{places}f}"


def html_table(records):
    headers = [
        "Task",
        "Quant",
        "Pairs",
        "Plain t/s",
        "MTP t/s",
        "Accepted",
        "Speedup",
        "Saved (s)",
        "Equal text",
        "Capped off / on",
    ]
    body = ""
    for row in records:
        values = [
            row["group"],
            row["quant"],
            row["pairs"],
            fmt(row["plain_tps"]),
            fmt(row["mtp_tps"]),
            fmt(row["acceptance_pct"], 1) + "%" if row["draft_n"] else "—",
            fmt(row["speedup"]) + "×",
            fmt(row["wall_saved_s"]),
            f"{row['same_answer']}/{row['pairs']}",
            f"{row['plain_capped']} / {row['mtp_capped']}",
        ]
        body += "<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in values) + "</tr>"
    return (
        "<div><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def build(folder, info, rows):
    paired = pairs(rows)
    summary = list(summarize(paired))
    detail = list(summarize(paired, True))
    for name, data in (("requests", rows), ("paired", paired), ("summary", summary), ("by_prompt", detail)):
        export(folder / (name + ".csv"), data)
    status = f"{info['status']} | {len(rows)}/{info['expected']} requests | {len(paired)} complete pairs"
    lines = [
        status,
        "Qwen4-35B-A3B  /  llama.cpp b13304  /  ROCm 10  /  MTP depth 3",
        "Task       Quant  Pairs   Plain t/s   MTP t/s   Accepted   Speedup   Saved s",
    ]
    for r in summary:
        acc = fmt(r["acceptance_pct"], 1) + "%" if r["draft_n"] else "n/a"
        lines.append(
            f"{r['group']:<10} {r['quant']:<5} {r['pairs']:>5} {r['plain_tps']:>11.2f}"
            f" {r['mtp_tps']:>9.2f} {acc:>10} {r['speedup']:>8.2f}x {r['wall_saved_s']:>8.2f}"
        )
    note = (
        "Rates use server decode timings. Acceptance is total accepted / total drafted. "
        "Speedup is the median of paired MTP / plain decode rates. Positive time saved favors MTP. "
        "Equal text counts matching output hashes. Capped replies are retained. "
        "See by_prompt.csv for short vs long documents and paired.csv for each trial."
    )
    lines.append(note)
    if info.get("error"):
        lines.append(info["error"])
    text = "\n".join(lines) + "\n"
    (folder / "summary.txt").write_text(text, encoding="utf8")
    template = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen4 · MTP by workload</title>
<style>body{font:16px/1.55 system-ui;color:#142c40;max-width:1100px;margin:42px auto;padding:0 16px}
small,b{color:#096a60}h1{margin:.3em 0;letter-spacing:-.04em}h2{margin:1.8em 0 .4em}div{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:.65em .6em;text-align:right;border-bottom:1px solid #dbe4eb}td:first-child,th:first-child{text-align:left}
th{background:#15354e;color:white}tr:nth-child(even){background:#edf5f6}td:nth-child(5),td:nth-child(7){font-weight:650;color:#096a60}
p{max-width:92ch}aside{border-left:4px solid #14786a;padding:.7em 1em;background:#f0f8f6}
@media print{body{font-size:11px;margin:10px auto}th{color:black}div{overflow:visible}tr{break-inside:avoid}}</style>
<body><small>RADEON 8050S &nbsp; / &nbsp; QWEN4-35B-A3B &nbsp; / &nbsp; ROCm</small>
<h1>Does MTP help on this task?</h1>"""
    html = (
        template
        + "<aside>"
        + escape(status)
        + " "
        + escape(info.get("error", ""))
        + "</aside>"
        + "<p>Single user · English and Chinese · greedy decoding · thinking off · no prompt reuse. "
        "The model can stop naturally. Warm-ups and loading are excluded.</p>"
        + "<h2>Performance by task</h2>"
        + html_table(summary)
        + "<p>"
        + escape(note)
        + "</p><p>When answers differ, elapsed time also reflects the length and "
        "content of the answer. Output equality does not measure correctness. Tables include only complete pairs.</p>"
        + "<h2>Performance by prompt</h2><p>Odd IDs are English, even IDs are Chinese. Summary 1–2 target 8K "
        "input tokens and 3–4 target 32K. The actual lengths include the chat template.</p>"
        + html_table(detail)
        + "</body></html>"
    )
    (folder / "report.html").write_text(html, encoding="utf8")
    return text


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    info = json.loads((folder / "run.json").read_text())
    rows = json.loads((folder / "observations.json").read_text())
    print(build(folder, info, rows))
