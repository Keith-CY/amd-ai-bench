"""Original bilingual fixtures. Never read user documents or send requests off the host."""

import hashlib
import json
import random

# A tuple with three strings represents a conversation with a fixed previous reply.
# The previous reply is part of the input, never generated during the measurement.
SHORT = {
    "chat": [
        (
            "en",
            "I have rice, eggs, a carrot, and half a cabbage left in the fridge. "
            "What could I make for two in 20 minutes using just a frying pan? Tell me what to do first.",
        ),
        (
            "zh",
            "周日下午我和两位朋友想一起玩三个小时，不想排队，也不想一直看手机。一个人不太能走路，外面还可能下雨。给两个具体方案，顺便说说怎么选。",
        ),
        (
            "en",
            "My first apartment has one bright windowsill. What can I grow there?",
            "Basil and mint are forgiving if you give them separate pots. How often are you away?",
            "I'm out of town every other weekend. I cook mostly noodles. Pick one herb and walk me through the first week.",
        ),
        (
            "zh",
            "我想养成每天读书的习惯，但每天回家都很累。",
            "先试试睡前读两页。你最容易在哪个时间段拿起书？",
            "早上坐地铁有二十分钟，不过总在刷消息。帮我安排一个能坚持两周的小计划，断了一天也容易接着做。",
        ),
    ],
    "writing": [
        (
            "en",
            "Draft a warm email of about 180 words to a neighborhood choir. Our first outdoor rehearsal moves "
            "from Friday to Sunday at 4 pm because of rain. The park entrance is closed, so please meet by the library. "
            "Offer a way for people who cannot attend to catch up. Include a subject line.",
        ),
        (
            "zh",
            "写一篇约 450 字的城市随笔。清晨，老照相馆的招牌刚被拆下，街角早餐店照常开门。用第一人称，以一个小动作开场，结尾照应开头。不要列提纲。",
        ),
        (
            "en",
            "Write a 320-word opening scene for an original short story. A night train arrives early in a town "
            "where every clock shows a different time. Use dialogue between two strangers and leave one detail unresolved.",
        ),
        (
            "zh",
            "请写一份面向全体员工的内部提案，约 350 字。建议把每周五的进度会换成异步周报，试行四周。给出具体模板、适用例外、评估办法，并回应新同事怕漏掉信息的担心。",
        ),
    ],
    "code": [
        (
            "en",
            "Write a Python 3 function that merges overlapping half-open integer intervals without modifying the "
            "input. Adjacent intervals must stay separate. Explain the complexity and include six executable unit tests.",
        ),
        (
            "zh",
            "用 TypeScript 实现一个最多同时运行三个任务的异步队列。结果按提交顺序返回，单个失败不能影响其余任务。给出完整实现和包含一次失败的用例，不依赖外部库。",
        ),
        (
            "en",
            "Implement a small Python CLI that reads UTF-8 CSV with columns product, region, units. "
            "Skip blank rows, report invalid unit counts with line numbers, aggregate totals by region and product, "
            "and print a sorted JSON report. Use only the standard library. Show a compact test with sample data.",
        ),
        (
            "zh",
            "给定 SQLite 表 reservations(room, start_min, end_min, id)，写一条查询找同一房间内时间相交的预约对，首尾相接不算冲突。每对只出现一次，给最小建表和测试数据，说明如何加索引。",
        ),
    ],
}
LIMITS = {"chat": 512, "writing": 1024, "code": 1024, "summary": 768}
CTX = 40960
ORDER = tuple(LIMITS)
WARMUP = [
    {
        "role": "user",
        "content": "In two short sentences explain why a shadow changes length during the day.",
    }
]


def fingerprint(value):
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf8")).hexdigest()


def records(lang, seed):
    """Generate varied but reproducible field reports for a fictional library network."""
    rng = random.Random(8050 + seed)
    names = ("Willow", "River", "South", "Pine", "Park", "Lane", "Meadow", "Hill")
    zh_names = ("柳桥", "滨河", "南区", "松林", "公园", "小巷", "草场", "山丘")
    observations = (
        ("visitors missed the new pick-up hours", "读者没有注意到新的取书时间"),
        ("the lift was unavailable on two afternoons", "有两个下午电梯暂停使用"),
        ("a school visit shifted most demand to the morning", "学校参观使需求集中在上午"),
        ("the family reading group filled every seat", "亲子共读活动座无虚席"),
        ("a sign near the door reduced repeat questions", "门口增设告示后重复询问减少"),
        ("staff found duplicate holds after the migration", "系统迁移后工作人员发现重复预约"),
        ("people preferred printed instructions at the desk", "到访者更愿意使用服务台的纸质说明"),
        (
            "a volunteer translated the orientation for first-time visitors",
            "志愿者为初次到访者翻译了入馆指南",
        ),
        ("the late bus made the last session hard to reach", "末班车延误影响了最后一场的出席率"),
        ("the returns counter and new arrivals shared a narrow corridor", "还书处和新书架共用一条狭窄通道"),
    )
    actions = (
        ("test a second entrance", "试开第二入口"),
        ("contact registered participants before Friday", "周五前联系报名者"),
        ("compare weekday visits with Saturday visits", "对比工作日与周六的客流"),
        ("add a volunteer to the next shift", "下一班增派一名志愿者"),
        ("verify the original sign-in sheets", "核对原始签到表"),
        ("pause new reservations until the next review", "下次复核前暂停新增预约"),
    )
    for ix in range(1200):
        week, site = divmod(ix, 8)
        n, m = rng.randint(60, 190), rng.randint(5, 24)
        fact = rng.choice(observations)[lang == "zh"]
        action = rng.choice(actions)[lang == "zh"]
        if lang == "zh":
            yield rng.choice(
                (
                    f"第{week + 1}周，{zh_names[site]}分馆。活动登记{n}人，未到{m}人。现场反馈提到{fact}。负责人建议{action}，尚未批准。",
                    f"{zh_names[site]}馆的第{week + 1}周回访中，馆员记下了一个变化，{fact}。共有{n - m}人到场，另有{m}人缺席。下一步拟{action}。",
                    f"第{week + 1}周例会摘录（{zh_names[site]}）。签到人数为{n - m}人，预约{n}人。团队倾向于{action}。讨论中提到{fact}，原因还在核实。",
                )
            )
        else:
            yield rng.choice(
                (
                    f"Week {week + 1}, {names[site]} branch. Of {n} registrations, {m} did not attend. "
                    f"Staff noticed that {fact}. A proposal to {action} awaits approval.",
                    f"At {names[site]} in week {week + 1}, {fact}. The team would like to {action}. "
                    f"The register shows {n - m} arrivals and {m} absences.",
                    f"{names[site]} minutes, week {week + 1}. A total of {n - m} visitors checked in against {n} bookings. "
                    f"The branch may {action}. One unresolved observation was that {fact}.",
                )
            )


def document(lang, target, tokenize):
    """Keep whole paragraphs. Locate the budget with the actual model tokenizer."""
    if lang == "en":
        start = (
            "Summarize the following internal notes in English in about 220 words. Separate final decisions "
            "from proposals, mention recurring issues with two examples, and list owners and deadlines. "
            "Do not invent facts.\n\nOpening plan. Extend evening hours at all eight branches in May."
        )
        mid = "Interim review. The pilot is on hold until funding is confirmed. The audit team will check attendance by June 10."
        end = (
            "Final minutes. This supersedes the opening plan. Only River and Hill will pilot the new hours, "
            "beginning July 3. Operations must publish the roster by June 25. Funding for other branches is undecided."
        )
    else:
        start = (
            "将以下内部材料总结成约400字的中文简报。分清已决定事项与建议，列举两个反复出现的问题及实例，"
            "写明责任团队和截止日期。不要补充材料中没有的事实。\n\n最初方案。八家分馆拟于五月全部延长夜间服务。"
        )
        mid = "期中评审。等待经费确认，试点暂缓。审计组需要在六月十日之前核对出席数据。"
        end = (
            "最终会议纪要。原计划作废，只有松林和公园两馆从七月六日起试点延时。"
            "运营组须在六月二十八日前公布排班。其他分馆的经费尚未确定。"
        )
    it = records(lang, target)
    paragraphs = []
    n = target // 55
    for _ in range(7):
        while len(paragraphs) < n:
            paragraphs.append(next(it))
        text = "\n\n".join([start, *paragraphs[: n // 2], mid, *paragraphs[n // 2 : n], end])
        length = tokenize(text)
        if abs(length - target) <= max(130, target * 0.02):
            return text
        n = max(2, min(1200, round(n * target / max(1, length))))
    raise ValueError(f"Cannot calibrate summary near {target} tokens (got {length}).")


def make_tasks(tokenize):
    tasks = []
    for i in range(4):
        for scene in ORDER:
            target = 0
            if scene == "summary":
                lang = ("en", "zh")[i % 2]
                target = (8192, 32768)[i // 2]
                turns = (document(lang, target, tokenize),)
            else:
                lang, *turns = SHORT[scene][i]
            messages = [
                {"role": "user" if j % 2 == 0 else "assistant", "content": value}
                for j, value in enumerate(turns)
            ]
            tasks.append(
                dict(
                    id=f"{scene}-{i + 1}",
                    scene=scene,
                    lang=lang,
                    messages=messages,
                    target=target,
                    limit=LIMITS[scene],
                    prompt_sha256=fingerprint(messages),
                )
            )
    return tasks
