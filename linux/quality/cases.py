"""Paired public benchmark subset. No execution of generated Python. No model-as-judge."""

import ast
import decimal
import hashlib
import json
import re
import sqlite3

from sqlgrade import equal_results, execute

GROUPS = {
    "S": "WikiSQL · SQL queries",
    "P": "CRUXEval-O · Python tracing",
    "R": "GSM8K · math",
    "I": "IFEval · instruction following",
    "L": "LongBench · passage retrieval",
}
PROTOCOL = "8050S-public90-v1"


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def rank(s):
    return digest("GEEKOM-public-v1/8050/" + str(s))


def unfence(s):
    f = chr(96) * 3
    mo = re.fullmatch(f + r"(?:sqlite|sql|python|py|json|text)?\s*(.*?)\s*" + f, s.strip(), re.S | re.I)
    return mo[1].strip() if mo else s.strip()


def py_value(s):
    s = s.strip()
    if not s or len(s) > 3200:
        raise ValueError("literal size")
    tree = ast.parse(s, mode="eval")
    if sum(1 for n in ast.walk(tree)) > 500:
        raise ValueError("literal length")
    val = ast.literal_eval(tree)

    def normalized(v):
        if type(v) is dict:
            return ("dict", frozenset((normalized(k), normalized(x)) for k, x in v.items()))
        if type(v) in (tuple, list):
            return (type(v).__name__, tuple(normalized(x) for x in v))
        if type(v) in (int, float, bool, str, type(None)):
            return (type(v).__name__, v)
        raise ValueError("unexpected type")

    return normalized(val)


def numeric(s):
    s = s.strip()
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
        raise ValueError("number")
    return decimal.Decimal(s.replace(",", ""))


def final_num(s):
    s = unfence(s)
    m = re.search(r"(?im)^\s*(?:####|(?:final )?answer\s*[:=])\s*\$?([+-]?[\d,.]+)\s*\Z", s)
    if m:
        return numeric(m[1].removesuffix("."))
    m = re.search(r"\\boxed\{([^{}]+)\}\s*[\$.]*$", s)
    if m:
        return numeric(m[1])
    return numeric(s.removeprefix("$").removesuffix("."))


def paragraph(s):
    m = re.fullmatch(r"\s*(?:paragraph|段落)?\s*(\d{1,3})[.。]?\s*", s, re.I)
    if not m:
        raise ValueError("paragraph number")
    return int(m[1])


def check_instruction(g, s):
    k = g["instruction"]
    a = g["args"]
    if not s.strip():
        return False

    def compare(n, rel, n0):
        if rel not in ("at least", "less than"):
            raise ValueError("unsupported relation")
        return n >= n0 if rel == "at least" else n < n0

    if k == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", s, re.I) for w in a["forbidden_words"])
    if k == "keywords:existence":
        return all(w.lower() in s.lower() for w in a["keywords"])
    if k == "keywords:frequency":
        return compare(s.lower().count(a["keyword"].lower()), a["relation"], a["frequency"])
    if k == "keywords:letter_frequency":
        return compare(s.lower().count(a["letter"].lower()), a["let_relation"], a["let_frequency"])
    if k == "punctuation:no_comma":
        return "," not in s
    if k == "startend:end_checker":
        return s.strip().strip('"').lower().endswith(a["end_phrase"].strip().lower())
    if k == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", s)) >= a["num_placeholders"]
    if k == "detectable_format:number_bullet_lists":
        return sum(len(re.findall(p, s, re.M)) for p in (r"^\s*\*[^*].*$", r"^\s*-.*$")) == a["num_bullets"]
    if k == "detectable_format:number_highlighted_sections":
        return (
            sum(
                bool(m.strip("*").strip())
                for p in (r"\*[^*\n]*\*", r"\*\*[^*\n]*\*\*")
                for m in re.findall(p, s)
            )
            >= a["num_highlights"]
        )
    if k == "detectable_format:json_format":
        f = chr(96) * 3
        value = s.strip()
        for tag in ("json", "Json", "JSON", ""):
            value = value.removeprefix(f + tag)
        try:
            json.loads(value.removesuffix(f).strip())
            return True
        except (ValueError, RecursionError):
            return False
    raise ValueError("unsupported IFEval instruction " + k)


def grade(t, raw, finish):
    if finish != "stop":
        return False, False, "Output capped or unexpected termination"
    s = raw.strip()
    if not s:
        return False, False, "Empty answer"
    g = t["group"]
    gold = t["gold"]
    try:
        if g == "S":
            ok = equal_results(execute(t["table"], unfence(s)), gold["values"])
            why = "Query results differ"
        elif g == "P":
            s = unfence(s)
            v = re.sub(r"(?i)^(?:\[?output\]?|answer|return value)\s*[:=]\s*", "", s)
            ok = py_value(v) == py_value(gold)
            why = "Different value or type"
        elif g == "R":
            ok = final_num(s) == numeric(gold)
            why = "Incorrect numeric answer"
        elif g == "L":
            ok = paragraph(unfence(s)) in [paragraph(x) for x in gold]
            why = "Wrong paragraph number"
        elif g == "I":
            ok = check_instruction(gold, s)
            why = "Instruction constraint failed"
        else:
            raise RuntimeError(g)
        return ok, ok, ("Instruction constraint satisfied" if g == "I" else "Pass") if ok else why
    except (
        ValueError,
        TypeError,
        RecursionError,
        OverflowError,
        SyntaxError,
        MemoryError,
        sqlite3.Error,
        decimal.InvalidOperation,
    ):
        return (
            False,
            False,
            {
                "S": "Invalid or disallowed query",
                "P": "Expected a single Python literal",
                "R": "Missing final number",
                "L": "Missing unique paragraph number",
            }.get(g, "Invalid format"),
        )
