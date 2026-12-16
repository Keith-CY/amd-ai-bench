"""WikiSQL test split. Restrict all model SQL to one read-only, in-memory copy of one table."""

import json
import math
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing

AGG = ("", "MAX", "MIN", "COUNT", "SUM", "AVG")
OPS = ("=", ">", "<")


def literal(value, kind):
    if kind == "real":
        x = float(str(value).replace(",", ""))
        if not math.isfinite(x):
            raise ValueError("non-finite condition")
        return repr(x)
    return "'" + str(value).lower().replace("'", "''") + "'"


def reference(sql, types):
    col = "col" + str(int(sql["sel"]))
    fun = AGG[int(sql["agg"])]
    if fun:
        col = fun + "(" + col + ")"
    cond = ["col%d %s %s" % (i, OPS[op], literal(s, types[i])) for i, op, s in sql["conds"]]
    return "SELECT " + col + " FROM t" + (" WHERE " + " AND ".join(cond) if cond else "")


def execute(t, query):
    if len(query) > 6000 or not re.match(r"(?is)^\s*select\b", query):
        raise ValueError("Expected one SELECT query")
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as conn:
        types = t["types"]
        if not all(k in ("text", "real") for k in types):
            raise ValueError("unexpected schema")
        conn.execute("CREATE TABLE t (" + ", ".join("col%d %s" % (n, k) for n, k in enumerate(types)) + ")")
        conn.executemany("INSERT INTO t VALUES (" + ",".join("?" for _ in types) + ")", t["rows"])
        conn.commit()
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA query_only=ON")
        for lim, cap in [
            ("LENGTH", 100000),
            ("SQL_LENGTH", 6500),
            ("COLUMN", 128),
            ("EXPR_DEPTH", 40),
            ("COMPOUND_SELECT", 1),
            ("LIKE_PATTERN_LENGTH", 256),
            ("VDBE_OP", 5000),
            ("ATTACHED", 0),
            ("VARIABLE_NUMBER", 0),
            ("FUNCTION_ARG", 8),
        ]:
            conn.setlimit(getattr(sqlite3, "SQLITE_LIMIT_" + lim), cap)
        allowed = {
            "avg",
            "min",
            "max",
            "sum",
            "count",
            "round",
            "lower",
            "upper",
            "substr",
            "trim",
            "replace",
            "like",
            "abs",
            "length",
            "coalesce",
            "ifnull",
            "total",
        }
        selects = 0
        reads = 0

        def auth(action, x, y, db, origin):
            nonlocal selects, reads
            if action == sqlite3.SQLITE_SELECT and not selects:
                selects += 1
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and x == "t" and db in (None, "main"):
                reads += 1
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (y or "").lower() in allowed:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(auth)
        budget = 2000
        deadline = time.monotonic() + 1

        def limit():
            nonlocal budget
            budget -= 1
            return int(budget < 0 or time.monotonic() > deadline)

        conn.set_progress_handler(limit, 100)
        cur = conn.execute(query)
        if not reads or not cur.description or len(cur.description) != 1:
            raise ValueError("Select from t and return one column")
        result = cur.fetchmany(len(t["rows"]) + 1)
        if len(result) > len(t["rows"]):
            raise ValueError("Too many rows")
        return [r[0] for r in result]


def equal_results(a, b):
    def canon(x):
        if isinstance(x, (int, float)):
            return ("n", round(x, 7))
        return ("s", x)

    return Counter(map(canon, a)) == Counter(map(canon, b))


def sql_task(r, meta, db):
    tid = r["table_id"]
    if not re.fullmatch(r"\d+(?:-\d+)+", tid):
        raise ValueError("table ID")
    types = [k.lower() for k in meta["types"]]
    if not 2 <= len(types) <= 24 or len(types) != len(meta["header"]):
        raise ValueError("schema")
    table = "table_" + tid.replace("-", "_")
    names = ", ".join("col" + str(j) for j in range(len(types)))
    records = db.execute("SELECT " + names + " FROM " + table).fetchmany(301)
    if not 2 <= len(records) <= 300:
        raise ValueError("size")
    t = dict(table_id=tid, types=types, header=meta["header"], rows=[list(v) for v in records])
    ref = reference(r["sql"], types)
    result = execute(t, ref)
    if not result or None in result or (r["sql"]["agg"] == 3 and result == [0]):
        raise ValueError("empty gold")
    schema = "\n".join(
        "col%d %s = %s" % (j, k.upper(), json.dumps(label, ensure_ascii=False))
        for j, (k, label) in enumerate(zip(types, t["header"]))
    )
    prompt = (
        "Write one SQLite SELECT statement answering the question. The table is named t. Use only the physical column names col0, col1, etc. The original headers are shown after =. Text values in the database are lowercase. Return only SQL, one result column, no explanation.\n\nTable t:\n"
        + schema
        + "\n\nQuestion: "
        + r["question"]
    )
    return prompt, dict(sql=ref, values=result), t
