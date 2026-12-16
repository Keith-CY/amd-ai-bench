"""Synthetic SQL QA. Five independent in-memory fixtures, no real database or shell."""

import random
import re
import time
from contextlib import closing

try:
    import sqlite3 as db
except ImportError:
    db = None
SCHEMA = """SQLite 方言。只有一张表 sale(id INTEGER PRIMARY KEY, shop TEXT, buyer TEXT, day INTEGER, amount INTEGER, state TEXT)。
除 buyer 外所有列都非空。buyer 为 NULL 表示匿名顾客。day 是从 1 起算的整数日期，可跳日。amount 是非负的整数分。
state 只有 'ok'、'void'、'refund'。下文中“成交”只指 ok。数据可能有同日、同额、匿名记录，也可能没有成交。
写一条只读 SELECT（可用 WITH 和窗口函数），只返回指定列，严格按要求排序。只给 SQL，不加解释。"""
TASKS = [
    "按 shop 升序，列出每个店的 shop、成交笔数、成交总金额。没有成交的店也要出现，后两项均填 0。",
    "按 shop 升序，返回各店成交中最近一笔的 shop、id、amount。同日选 id 最大的那笔。没有成交的店不列。",
    "分别求每店第二高的不同成交金额。仅列至少有两种不同成交金额的店，输出 shop、该金额，按 shop 升序。",
    "列出有至少两个不同成交日的非匿名买家，输出 buyer、不同成交日数、成交金额合计。按日数降序，再按 buyer 升序。",
    "先按 day 汇总所有店当日的成交额，仅保留有成交的日期。按 day 升序输出 day、当天成交额、截至当天的累计成交额。",
    "仅看非匿名成交。对每个买家，按 day、id 的升序选其第二笔成交，输出 buyer、该笔 id、该笔与第一笔相隔的天数，按 buyer 升序。",
    "每个店取成交金额最高的两笔（仅一笔则取一笔），同额按 id 升序打破平局。输出 shop、id，按 shop 升序、金额降序、id 升序。",
    "按 shop 升序列出 shop、净收入。成交加金额，refund 减金额，void 计 0。只列净收入严格大于 0 的店。",
    "找出有成交且从未有 refund 记录的非匿名买家。输出 buyer，去重后升序。",
    "按 shop 升序、day 升序返回各店有成交日期的 shop、day、成交笔数，以及该店前一个有成交日期的成交笔数。无前一个时填 0。",
    "输出所有成交中，金额严格高于本店全部成交平均金额的 id、shop、amount。按 id 升序。",
    "同店、同一非匿名买家、同一天至少两笔成交的情况，输出 shop、buyer、day、笔数。按前三列依次升序。",
    "按 day 升序列出有任意记录的日期，输出 day、截至该日最近三个自然日（含该日）内所有店的成交金额总和。无成交填 0，注意日期可能不连续。",
    "按 buyer 升序列出在至少两家不同店成交的非匿名买家，输出 buyer、不同店数、最早成交日期。",
    "仅看成交，按 shop 升序、id 升序，输出每店所有并列最高金额成交的 shop、id、amount。",
    "按 shop 升序列出全部店的 shop、非匿名成交顾客数（去重）、匿名成交笔数。零也要列出。",
    "找出有至少一对相邻自然日均成交的非匿名买家，输出 buyer、其第一对相邻成交日中较早的日期，按 buyer 升序。",
    "只看有成交的店，按 shop 升序输出 shop、首个成交日期、在该店首个成交日期当天的成交总额。",
    "各店内部按 day 升序、id 升序排列。对每家店分别找出前笔为 void 且后笔为 ok 的所有相邻对。输出 shop、前笔 id、后笔 id，按 shop、前笔 id 升序。",
    "仅看非匿名成交，按 buyer 升序输出 buyer、成交笔数、最近成交日的所有成交合计。同一买家可跨店。",
]
REF = [
    "select shop,sum(state='ok'),sum(case when state='ok' then amount else 0 end) from sale group by shop order by shop",
    "select shop,id,amount from (select *,row_number() over(partition by shop order by day desc,id desc) r from sale where state='ok') where r=1 order by shop",
    "select distinct shop,amount from (select *,dense_rank() over(partition by shop order by amount desc) r from sale where state='ok') where r=2 order by shop",
    "select buyer,count(distinct day),sum(amount) from sale where buyer is not null and state='ok' group by buyer having count(distinct day)>1 order by 2 desc,1",
    "select day,sum(amount),sum(sum(amount)) over(order by day) from sale where state='ok' group by day order by day",
    "with a as (select *,row_number() over(partition by buyer order by day,id) r,min(day) over(partition by buyer) d from sale where state='ok' and buyer is not null) select buyer,id,day-d from a where r=2 order by buyer",
    "select shop,id from (select *,row_number() over(partition by shop order by amount desc,id) r from sale where state='ok') where r<=2 order by shop,amount desc,id",
    "select shop,sum(case state when 'ok' then amount when 'refund' then -amount else 0 end) from sale group by shop having sum(case state when 'ok' then amount when 'refund' then -amount else 0 end)>0 order by shop",
    "select buyer from sale where buyer is not null group by buyer having sum(state='ok')>0 and sum(state='refund')=0 order by buyer",
    "select shop,day,count(*),lag(count(*),1,0) over(partition by shop order by day) from sale where state='ok' group by shop,day order by shop,day",
    "select id,shop,amount from (select *,avg(amount) over(partition by shop) av from sale where state='ok') where amount>av order by id",
    "select shop,buyer,day,count(*) from sale where state='ok' and buyer is not null group by shop,buyer,day having count(*)>=2 order by 1,2,3",
    "select d.day,coalesce((select sum(amount) from sale where state='ok' and day between d.day-2 and d.day),0) from (select distinct day from sale) d order by 1",
    "select buyer,count(distinct shop),min(day) from sale where state='ok' and buyer is not null group by buyer having count(distinct shop)>=2 order by buyer",
    "select shop,id,amount from sale s where state='ok' and amount=(select max(amount) from sale t where t.shop=s.shop and t.state='ok') order by shop,id",
    "select shop,count(distinct case when state='ok' then buyer end),sum(buyer is null and state='ok') from sale group by shop order by shop",
    "select a.buyer,min(a.day) from sale a join sale b on a.buyer=b.buyer and a.day+1=b.day where a.state='ok' and b.state='ok' group by a.buyer order by a.buyer",
    "with f as (select shop,min(day) d from sale where state='ok' group by shop) select s.shop,f.d,sum(amount) from sale s join f on s.shop=f.shop and s.day=f.d where state='ok' group by s.shop,f.d order by s.shop",
    "with a as (select *,lag(id) over(partition by shop order by day,id) lastid,lag(state) over(partition by shop order by day,id) prev from sale) select shop,lastid,id from a where state='ok' and prev='void' order by shop,lastid",
    "with a as (select *,max(day) over(partition by buyer) d from sale where state='ok' and buyer is not null) select buyer,count(*),sum(case when day=d then amount else 0 end) from a group by buyer order by buyer",
]


def fixtures():
    e = [
        (11, "A", "x", 2, 70, "ok"),
        (4, "A", "x", 2, 70, "ok"),
        (14, "A", "x", 5, 7, "ok"),
        (6, "B", None, 1, 9, "refund"),
        (9, "B", "x", 3, 80, "void"),
        (1, "C", "y", 4, 0, "ok"),
        (8, "C", None, 4, 50, "ok"),
        (2, "C", "x", 3, 55, "ok"),
        (15, "A", "y", 3, 15, "ok"),
        (7, "A", "y", 6, 180, "refund"),
        (16, "A", "w", 7, 10, "void"),
        (12, "A", "x", 8, 2, "ok"),
        (13, "A", "x", 8, 12, "ok"),
        (21, "Z", None, 13, 4, "void"),
    ]
    yield e
    yield [(1, "L", None, 1, 0, "void"), (2, "K", "Z", 12, 8, "refund")]
    for seed in (314, 80, 502):
        r = random.Random(seed)
        d = [
            (
                j + 1,
                r.choice("ABCD"),
                r.choice([None, "x", "aa", "z", "y", "cc"]),
                r.choice((1, 2, 4, 7, 8, 9, 15, 25)),
                r.choice((0, 3, 6, 9, 13, 13, 22, 250)),
                r.choice(("ok", "ok", "ok", "void", "refund")),
            )
            for j in range(40 + seed % 17)
        ]
        r.shuffle(d)
        yield d


def test_sql(j, statement):
    if db is None:
        raise RuntimeError("requires Python sqlite3 standard module")
    if len(statement) > 6000 or not re.match(r"(?is)\s*(select|with)\b", statement):
        return False, "Expected one SELECT or WITH queries"
    for num, rows in enumerate(fixtures(), 1):
        with closing(db.connect(":memory:", cached_statements=0)) as c:
            c.execute("PRAGMA temp_store=MEMORY")
            c.execute("pragma trusted_schema=OFF")
            c.execute(
                "create table sale(id INTEGER PRIMARY KEY,shop TEXT not null,buyer TEXT,day INTEGER not null,amount INTEGER not null,state TEXT not null)"
            )
            c.executemany("insert into sale values(?,?,?,?,?,?)", rows)
            c.execute("PRAGMA query_only=ON")
            if hasattr(c, "setlimit"):
                for k, v in [
                    ("ATTACHED", 0),
                    ("SQL_LENGTH", 12000),
                    ("LENGTH", 65536),
                    ("COLUMN", 80),
                    ("EXPR_DEPTH", 60),
                    ("COMPOUND_SELECT", 12),
                    ("VDBE_OP", 7500),
                    ("VARIABLE_NUMBER", 8),
                    ("LIKE_PATTERN_LENGTH", 128),
                ]:
                    if hasattr(db, "SQLITE_LIMIT_" + k):
                        c.setlimit(getattr(db, "SQLITE_LIMIT_" + k), v)

            def permit(action, x, y, *tail):
                if action == db.SQLITE_SELECT or (action == db.SQLITE_READ and (x or "").lower() == "sale"):
                    return db.SQLITE_OK
                if (
                    action == db.SQLITE_FUNCTION
                    and (y or "").lower()
                    in "sum max min avg round count nullif coalesce ifnull iif abs total trim lower upper lag lead row_number rank dense_rank first_value last_value nth_value length sign floor ceil cast".split()
                ):
                    return db.SQLITE_OK
                return db.SQLITE_DENY

            expected = c.execute(REF[j]).fetchall()
            c.set_authorizer(permit)
            stop = time.monotonic() + 1
            ticks = [0]

            def bound():
                ticks[0] += 1
                return int(ticks[0] > 3000 or time.monotonic() > stop)

            c.set_progress_handler(bound, 500)
            try:
                got = c.execute(statement).fetchmany(len(expected) + 1)
            except (db.Error, ValueError, OverflowError, MemoryError) as exc:
                return False, "Query failed or exceeded limits " + str(exc)[:120]
            if got != expected:
                return False, "Fixture %d results or order differ" % num
    return True, "5 fixtures passed"
