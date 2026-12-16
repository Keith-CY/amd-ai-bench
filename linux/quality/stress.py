"""Offline, fixed, synthetic evaluation. Only the question field goes to the model."""

import collections
import functools
import hashlib
import itertools
import json
import random
import re

from stress_sql import REF, SCHEMA, TASKS, test_sql

PROTOCOL = "8050S-quality-1"
GROUPS = {
    "S": "SQL generation",
    "P": "Python tracing",
    "R": "reasoning",
    "J": "structured output",
    "L": "passage retrieval",
    "X": "extended retrieval",
}


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def item(g, j, question, gold, limit=512, **extras):
    return dict(id=g + ("%02d" % (j + 1)), group=g, question=question, gold=gold, limit=limit, **extras)


PYTHON = [
    """a=[[0]]*3
a[0].append(1)
a[1]=a[1]+[2]
a[-1][0]=7
print(a)""",
    """def f(n,b=[]):
    b.append(n)
    return b
a=f(2)
b=f(4,[])
c=f(1)
print([a,b,c])""",
    """x=6
a=[lambda i=i: i+x for i in range(4)]
b=[lambda: i-x for i in range(4)]
x=-2
print([f() for f in a+b])""",
    """it=iter(range(2,13))
a=list(zip(it,it))
print([sum(i*j for i,j in a),list(it)])""",
    """d={True:4, 1:2, 0:8, False:7, 2:3}
d[1.0]+=d[0]
print([len(d),list(d.values())])""",
    """a=[4,0,7,3,6,1]
a[1:5:2]=a[-1:1:-2]
a[2:4]=a[:3]
print(a[::-2])""",
    """s=[]
def f(x):
    try:
        s.append(x)
        if x%2: return x*2
        raise ValueError()
    except ValueError:
        return -x
    finally:
        s.append(x+1)
        if x==2: return 9
print([[f(i) for i in (1,2,4)],s])""",
    """a=[2,4,5,6]
g=(x+1 for x in a if x%2==0)
a[0]=1
b=next(g)
a.append(8)
print([b,list(g)])""",
    """a=[8,2,7,1,5,3]
for i in range(1,len(a)):
    a[i-1],a[i]=a[i]+a[i-1],a[i]-a[i-1]
print(a)""",
    """a=[1,2,3]
x=[0]
for v in a:
    x.extend([t+v for t in x if (v+t)%2])
print(x)""",
    """from itertools import groupby
a=[1,1,2,2,2,1,3,3,2]
print([[k,sum(g)] for k,g in groupby(a)])""",
    """a=[11,4,2,14,8,5,9,6]
a.sort(key=lambda x: -x//4)
a.sort(key=lambda x: x%3,reverse=True)
print(a)""",
    """def f(x):
    if x<3: return 1+x
    return f(x//2)+f(x-3)
print([f(5),f(8),f(12)])""",
    """def step():
    x=2
    while True:
        n=yield x
        x=x+1 if n is None else n*x
g=step()
print([next(g),g.send(3),next(g),g.send(-2)])""",
    """s=[7,2,3,4]
r=[]
while s:
    x=s.pop(0)
    if x%2: s.append(x//2)
    else: r.append(x)
print(r)""",
    """a=[2,3,7,1]
b=a
c=a[:]
a+=[4]
b=b+[9]
a[1:3]=b[:1]
print([a,b,c])""",
    """from functools import lru_cache
count=0
@lru_cache(maxsize=2)
def f(x):
    global count
    count+=1
    return x*count
r=[f(n) for n in [2,3,2,4,3,4,2]]
print([r,count])""",
    """a=[1,2,3,4,5,6]
r=[]
for x in a:
    if x%2==0: a.remove(x)
    r.append(x)
print([a,r])""",
    """n=12
b=[]
for x in [3,6,11,4]:
    n=(n^x)+(n&x)
    b.append(n)
print(b)""",
    """a=[0,2,1,3]
for i in range(3):
    a=[(x+y+i)%5 for x,y in zip(a,a[1:]+a[:1])]
print(a)""",
]
# Ground truth below is generated offline once from these authored snippets, never from candidate code.
PYGOLD = [
    [[7, 1], [0, 1, 2], [7, 1]],
    [[2, 1], [4], [2, 1]],
    [-2, -1, 0, 1, 5, 5, 5, 5],
    [250, []],
    [3, [9, 7, 3]],
    [1, 7, 4, 4],
    [[2, 9, -4], [1, 2, 2, 3, 4, 5]],
    [5, [7, 9]],
    [10, 1, 14, -7, 20, -14],
    [0, 1, 3, 3],
    [[1, 2], [2, 6], [1, 1], [3, 6], [2, 2]],
    [14, 11, 8, 5, 2, 4, 9, 6],
    [6, 11, 17],
    [2, 6, 7, -14],
    [2, 4, 0, 0],
    [[2, 2, 1, 4], [2, 3, 7, 1, 4, 9], [2, 3, 7, 1]],
    [[2, 6, 2, 12, 12, 12, 10], 5],
    [[1, 3, 5], [1, 2, 4, 6]],
    [15, 15, 15, 15],
    [1, 3, 1, 4],
]


def logic():
    cases = []

    def push(s, g):
        cases.append((s, g))

    a = [n for n in range(100, 600) if n % 7 == 4 and n % 9 == 1 and n % 5 == 2]
    push(
        "100 到 599 的整数中，除以 7 余 4、除以 9 余 1、除以 5 余 2 的数有几个？最小的是多少？按 [个数,最小值] 输出。",
        [len(a), min(a)],
    )
    z = [
        p
        for p in itertools.permutations("ABCDE")
        if p.index("A") < p.index("B")
        and abs(p.index("D") - p.index("B")) != 1
        and p.index("E") == p.index("C") + 1
    ]
    push(
        "A 到 E 五个不同字母各用一次排成一行。A 比 B 靠前，D 不紧挨 B，E 紧跟在 C 后面。输出 [合法排列总数,按字典序最小的字符串]。",
        [len(z), "".join(min(z))],
    )
    push(
        "时区固定且无夏令时。一场会议在 UTC+9 的周二 00:20 开始，持续 155 分钟。按 UTC-5 计算开始、结束时间。输出 [开始星期数,开始小时,开始分钟,结束星期数,结束小时,结束分钟]，周一为 1。",
        [1, 10, 20, 1, 12, 55],
    )
    push(
        "5 名工人 6 天共做 90 件。每天每人效率相同。现在要求 8 天完成 300 件，前两天每天只有 5 人，后六天每天的人数相同。后六天每天至少共要几人？输出整数。",
        15,
    )
    push(
        "某商品先打八折，再减 180 元，最后按减后价格加收 10% 服务费，实际付了 858 元。原价多少元？输出整数。",
        1200,
    )
    z = [x for x in itertools.product(range(1, 7), repeat=3) if sum(x) == 12 and len(set(x)) == 3]
    push("三个有编号的普通六面骰子，三个点数互不相同且和为 12。有多少种有序结果？输出整数。", len(z))
    z = [(a, b) for a in range(16) for b in range(16) if 4 * a + 7 * b == 53]
    push(
        "仅有 4 个装和 7 个装两种盒子，需要刚好装满 53 个物品。最少用多少盒？输出 [最少总盒数,此时7个装盒数]。",
        list(min((a + b, b) for a, b in z)),
    )
    push(
        "每 6 分钟一班的车从 07:02 开始，每 10 分钟一班的车从 07:06 开始。08:00 之后首次同时发车的时间是多少？只输出 [小时,分钟]。",
        [8, 26],
    )
    push(
        "三个串行阶段分别用时 15、25、10 分钟。现在每阶段各有一台独立设备，同一件产品按顺序经过三阶段，各阶段可同时处理不同产品，缓冲区无限。连续做完 9 件最少几分钟？输出整数。",
        250,
    )
    push(
        "左闭右开预约为 [1,5)、[5,8)、[2,7)、[7,9)、[4,6)、[10,12)、[8,10)。每个预约独占一个房间。输出 [最少房间数,首次达到此并发数的时间]。",
        [3, 4],
    )
    push(
        "从 1 到 60 的整数中，删掉所有 4 或 6 的倍数。输出 [剩余数量,剩余数字之和]。",
        [len(v := [i for i in range(1, 61) if i % 4 and i % 6]), sum(v)],
    )
    push(
        "库存初始 120。每天先卖掉当前库存的四分之一（向下取整），再补 13 件。第 4 天补货后有几件？输出整数。",
        functools.reduce(lambda n, _: n - n // 4 + 13, range(4), 120),
    )
    push(
        "三人甲乙丙中仅一人拿了钥匙。甲说“乙拿了”，乙说“甲没拿”，丙说“乙没拿”。三句话中仅一句为真。用 1、2、3 分别代表甲乙丙，输出拿钥匙者的编号。",
        1,
    )
    z = [
        s
        for s in itertools.product((0, 1), repeat=8)
        if sum(s) == 3 and all(not (a and b) for a, b in zip(s, s[1:]))
    ]
    push(
        "长为 8 的二进制串，恰有三个 1，且不允许有相邻的两个 1。允许首位为零，首尾不视为相邻。共有多少串？输出整数。",
        len(z),
    )
    push(
        "有向边及权重 A→B 4，A→C 2，C→B 1，B→D 5，C→D 7，D→E 2，B→E 8。输出 [从 A 到 E 最短距离,按顺序连接路径字母的字符串]。",
        [10, "ACBDE"],
    )
    push(
        "一个 5 行 5 列的方格点阵，从第1行第1列到第5行第5列，每步只能向右或向下移到相邻点，不能经过第3行第3列。共有几条路径？输出整数。",
        34,
    )
    push(
        "A 一人 12 小时可完成，B 一人 18 小时可完成。两人先合作 3 小时，然后 A 独立完成剩下的工作。总共用了多少分钟？输出整数。",
        600,
    )
    z = [
        a for a in itertools.permutations(range(1, 6)) if a[0] + a[1] == 7 and a[2] < a[3] and a[4] % 2 == 1
    ]
    push(
        "1 到 5 的数字各用一次组成五位数，前两位数字之和为 7，第三位小于第四位，末位是奇数。输出 [数量,满足条件的最小整数]。",
        [len(z), int("".join(map(str, min(z))))],
    )
    push(
        "从 4 红、3 蓝、2 绿共九颗球中不放回均匀抽两颗。两颗颜色相同的概率化为最简分数后，输出 [分子,分母]。",
        [5, 18],
    )
    push(
        "输入数据按次序 8,3,9,2,7,4,6,5。窗口长度为 4，每步右移一位，偶数项的中位数按中间两项的平均值。按顺序输出所有完整窗口的中位数数组。",
        [5.5, 5, 5.5, 5, 5.5],
    )
    return cases


def instructions():
    for t in range(5):
        rng = random.Random(1917 + t)
        order = list("ADFXRB")
        rng.shuffle(order)
        a, b, c, d, e, f = order
        rows = [
            [a, 3, "open"],
            [b, 2, "open"],
            [e, 3, "hold"],
            [c, 4, "open"],
            [a, 3, "closed"],
            [d, 2, "open"],
            [f, 1, "open"],
            [c, 1, "closed"],
            [c, 2, "open"],
            [e, 3, "open"],
        ]
        notes = [(r[0], r[1] + t, r[2]) for r in rows]
        values = {i: (p, s) for i, p, s in notes}
        ids = sorted(
            [i for i, (p, s) in values.items() if s == "open" and p >= 2 + t],
            key=lambda i: (-values[i][0], i),
        )
        yield (
            (
                '工单记录为 [id,优先级,状态]，每次更新整行替换。保留每个 id 最后一条记录，再选状态为 open 且优先级不低于 %d 的工单，按优先级降序、同优先级按 id 升序。只输出对象 {"ids":[排序后的id],"sum":所选优先级总和}。'
                % (2 + t)
            )
            + pack(notes),
            {"ids": ids, "sum": sum(values[i][0] for i in ids)},
        )
        cities = ["東京", "大阪", "山形", "奈良", "金沢"]
        rng.shuffle(cities)
        x, y, z, u, v = cities
        notes = [
            [x, 300 + t * 9, "済"],
            [y, 210 + t, "済"],
            [x, 400, "取消"],
            [y, 50, "返金"],
            [z, 210 + t, "済"],
            [u, 300 + t * 9, "済"],
            [v, 120, "未払"],
            [x, (81, 112, 95, 150, 119)[t], "返金"],
        ]
        sums = collections.Counter()
        for city, amt, state in notes:
            if state in ("済", "返金"):
                sums[city] += amt if state == "済" else -amt
        winners = sorted(sums, key=lambda c: -sums[c])[:2]
        yield (
            (
                '次の配列は [支店,金額,状態] です。「済」を加算し、「返金」を減算し、「取消」と「未払」は行を無視します。支店ごとに集計し、純額の上位2支店だけを金額の高い順に [{"name":支店名,"net":純額},...] で返してください。'
                + pack(notes)
            ),
            [dict(name=city, net=sums[city]) for city in winners],
        )
        names = [a + "x", b + "Y", c + "e", d + "D"]
        raw = [
            names[0] + "@A.LAB",
            " " + names[1].upper() + "@b.lab ",
            names[2] + "@A.lab",
            names[0].lower() + "@a.lab",
            names[3] + "@c.LAB",
            names[2].upper() + "@A.LAB",
            names[1].lower() + "@B.lab",
        ]
        rng.shuffle(raw)
        norm = [r.strip().lower() for r in raw]
        out = list(dict.fromkeys(r for r in norm if not r.endswith("@c.lab")))
        yield (
            'Trim outer spaces and lowercase each string first. Remove c.lab addresses, then deduplicate the rest in first-seen order. Return an object with exactly "kept" (the ordered normalized addresses) and "duplicates" (number removed by deduplication only). '
            + pack(raw),
            dict(kept=out, duplicates=len(norm) - 1 - len(out)),
        )
        rows = [[a, t, 3], [b, t + 5, 4], [c, t + 1, 5], [d, t + 2, 0], [e, t, 4], [f, t + 9, 1]]
        blocked = {a, c} if t % 2 else {b, e}
        available = sorted(
            [r for r in rows if r[0] not in blocked and r[2] > 0], key=lambda x: (x[1], x[0])
        )
        need = 6
        pick = []
        total = 0
        for i, p, n in available:
            take = min(need, n)
            if take:
                pick.append([i, take])
                total += p * take
                need -= take
        yield (
            "每行是 [批次,单价,库存]。排除批次 "
            + pack(sorted(blocked))
            + ' 后按单价升序、同价按批次字母升序采购 6 件。前一批能买多少就买多少。仅输出 {"picks":[[批次,实际购买数],...],"total":总金额,"missing":缺货数}。仅列买到的批次，按购买顺序。'
            + pack(rows),
            dict(picks=pick, total=total, missing=need),
        )


def small():
    tasks = []
    for j, s in enumerate(TASKS):
        tasks.append(item("S", j, SCHEMA + "\n" + s, REF[j], 900))
    for j, (src, ans) in enumerate(zip(PYTHON, PYGOLD)):
        tasks.append(
            item(
                "P",
                j,
                "按 Python 3.12 语义，下面程序最后打印什么？只能输出结果的 JSON 值，忽略空格差异，不要加解释或代码围栏。\n"
                + src,
                ans,
            )
        )
    for g, pairs in (("R", logic()), ("J", list(instructions()))):
        for j, (s, ans) in enumerate(pairs):
            tasks.append(
                item(
                    g,
                    j,
                    s + "\n只返回一个合法 JSON 值，用双引号表示字符串，不要附加说明或 Markdown。",
                    ans,
                    512,
                )
            )
    assert len(tasks) == len({t["question"] for t in tasks}) == 80
    random.Random(8050).shuffle(tasks)
    return tasks


LEVELS = [4, 8, 8, 16, 16, 32, 32, 64, 128, 256]


def archive(j, count):
    rng = random.Random(1500 + j)

    def code():
        return "".join(rng.choice("ABCDEFHJKLMNPRSTUVWXYZ23456789") for _ in range(7))

    def make(i):
        return f"B{100000 + i} | {rng.choice('SWNE')} | v{rng.randrange(1, 8)} | {rng.choice(['ok', 'hold', 'ok'])} | {code()}"

    lines = [make(i) for i in range(count)]
    # Identical ID lengths for decoys and targets.
    labels = ["B" + str(x) for x in rng.sample(range(300000, 999999), 7)]
    targets = labels[:4]
    zones = rng.choices(list("SWNE"), k=4)
    answers = [code(), code(), code(), None]
    marks = []
    for i, (label, zone) in enumerate(zip(targets, zones)):
        other = rng.choice([s for s in "SWNE" if s != zone])
        k = rng.randint(3, 7)
        marks.extend(
            [f"{label} | {other} | v9 | ok | {code()}", f"{label} | {zone} | v{k + 1} | hold | {code()}"]
        )
        if i < 3:
            marks.extend(
                [
                    f"{label} | {zone} | v{k} | ok | {answers[i]}",
                    f"{label} | {zone} | v{k - 2} | ok | {code()}",
                ]
            )
    rng.shuffle(marks)
    for k, line in enumerate(marks):
        lines[int((k + rng.uniform(0.14, 0.85)) * count / len(marks))] = line
    order = rng.sample(range(4), 4)
    query = pack([[targets[i], zones[i]] for i in order])
    rules = "每行是工单号 | 区域 | 版本 | 状态 | 取件码。对每个指定的[工单号,区域]，只在两项都匹配且状态为 ok 的行中选择版本号最大的取件码，忽略 hold。没有合格记录填 JSON null。"
    prompt = (
        rules
        + "请关注 "
        + query
        + "。\n记录开始\n"
        + "\n".join(lines)
        + "\n记录结束\n"
        + rules
        + "目标顺序为 "
        + query
        + "。只输出由四个取件码或 null 组成的 JSON 数组，按目标顺序，不写说明。"
    )
    return item(
        "L" if j < 8 else "X",
        j if j < 8 else j - 8,
        prompt,
        [answers[i] for i in order],
        256,
        nominal_k=LEVELS[j],
        records=count,
    )


def longcase(j, tokens):
    target = LEVELS[j] * 1024
    n = max(50, (target - 260) // 23)
    for _ in range(6):
        c = archive(j, n)
        length = tokens(c["question"])
        if abs(length - (target - 24)) <= max(28, target * 0.002):
            break
        n = max(50, round(n * (target - 24 - 245) / max(1, length - 245)))
    if abs(length - target) > max(120, target * 0.015):
        raise ValueError("Cannot calibrate long input " + str((target, length)))
    c["body_tokens"] = length
    return c


def same(x, y):
    if type(y) in (float, int):
        return type(x) in (float, int) and x == y
    if type(x) != type(y):
        return False
    if isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in y)
    if isinstance(y, list):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)


def grade(t, raw, finish):
    s = raw.strip()
    g = t["group"]
    if finish != "stop":
        return False, False, "Unexpected finish " + str(finish)
    if g == "S":
        w = re.fullmatch(r"~~~(?:sqlite|sql)?\s*(.*?)\s*~~~".replace("~~~", chr(96) * 3), s, re.I | re.S)
        if w:
            s = w[1]
        ok, why = test_sql(int(t["id"][1:]) - 1, s)
        return ok, ok, why

    def parse(v):
        return json.loads(
            v, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError())
        )

    try:
        got = parse(s)
        ok = same(got, t["gold"])
        return ok, ok, "Correct" if ok else "Incorrect value, type, field or order"
    except (ValueError, RecursionError, OverflowError):
        s = re.sub(r"^(?:json|~~~(?:json|python)?)\s*".replace("~~~", chr(96) * 3), "", s, flags=re.I)
        s = s.removesuffix(chr(96) * 3).strip()
        try:
            semantic = same(parse(s), t["gold"])
        except (ValueError, RecursionError, OverflowError):
            semantic = False
        return False, semantic, "Formatting only" if semantic else "Expected a single JSON value"
