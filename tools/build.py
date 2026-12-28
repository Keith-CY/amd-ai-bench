#!/usr/bin/env python3
"""Build the interference lab page from the measured data. Standard library only.
usage: build.py <data dir> <out index.html>"""
import json, sys, html
D, OUT = sys.argv[1], sys.argv[2]
P = json.load(open(f"{D}/interference/2026-12-24/pair-and-bubbles.json"))
U = json.load(open(f"{D}/interference/2026-12-24/gpu-duty.json"))
PH = json.load(open(f"{D}/phases/2026-12-23/phases.json"))
by = {r["label"]: r for r in P}
INK, SIG, MUTE, GRID, PAPER = "#0b0b0b", "#ee3b17", "#6f6f6f", "rgb(11 11 11/.09)", "#fff"
e = html.escape

def mark(kind, x, y, colour, hollow=False, title=""):
    fill = PAPER if hollow else colour
    shape = {"gpu": f'<path d="M{x} {y-6.5} {x+6.5} {y} {x} {y+6.5} {x-6.5} {y}z"', "npu": f'<path d="M{x} {y-6.5} {x+6.5} {y+5} {x-6.5} {y+5}z"'}[kind]
    return f'{shape} fill="{fill}" stroke="{colour if hollow else PAPER}" stroke-width="2"><title>{e(title)}</title></path>'

def frame(w, h, l, r, t, b, xs, ys, xlab, ylab, xt, yt):
    """Axes. xs/ys map a value to a pixel; xt/yt are (value, label) ticks."""
    s = f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{e(ylab)} against {e(xlab)}" style="min-width:{w}px">'
    for v, lab in yt:
        s += f'<line x1="{l}" x2="{w-r}" y1="{ys(v)}" y2="{ys(v)}" stroke="{GRID}"/><text x="{l-10}" y="{ys(v)+4}" text-anchor="end" class="t">{lab}</text>'
    for v, lab in xt:
        s += f'<text x="{xs(v)}" y="{h-b+22}" text-anchor="middle" class="t">{lab}</text>'
    s += f'<text x="0" y="12" class="t">{e(ylab)}</text><text x="{w-r}" y="{h-6}" text-anchor="end" class="t">{e(xlab)}</text>'
    return s

def chart_bubble():
    w, h, l, r, t, b = 640, 360, 56, 150, 44, 52
    ks = [0, 1, 2, 4, 8]
    xs = lambda k: l + ks.index(k) * (w - l - r) / 4
    ys = lambda v: t + (100 - v) * (h - t - b) / 50
    s = frame(w, h, l, r, t, b, xs, ys, "processes copying memory beside it", "reply speed kept, %", [(k, str(k)) for k in ks], [(v, str(v)) for v in (50, 60, 70, 80, 90, 100)])
    for name, colour in (("gpu", INK), ("npu", SIG)):
        base = by[f"{name} alone"][name]["write_tps"]
        pts = [(0, 100.0, base)] + [(k, by[f"{name} + mem k={k}"][name]["write_tps"] / base * 100, by[f"{name} + mem k={k}"][name]["write_tps"]) for k in ks[1:]]
        s += f'<polyline fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{xs(k):.1f},{ys(v):.1f}" for k, v, _ in pts)}"/>'
        s += "".join(mark(name, round(xs(k), 1), round(ys(v), 1), colour, title=f"{name.upper()} beside {k} copying processes: {tps:.1f} tokens/s, {v:.0f}% kept") for k, v, tps in pts)
        k, v, _ = pts[-1]
        s += f'<text x="{xs(k)+14}" y="{ys(v)+4}" class="l" fill="{INK}">{name.upper()} {v:.0f}%</text>'
    return s + "</svg>"

def duty_rows():
    alone = [r for r in U if r["share"] == 0]
    b1, b2 = alone[0]["npu_write"], (alone[1]["npu_write"] + alone[2]["npu_write"]) / 2
    rows = []
    for r in U:
        if r["share"] == 0:
            rows.append((r, None)); continue
        rows.append((r, r["npu_write"] / (b1 if r["mode"] == "write" else b2) * 100))
    return rows

def chart_power():
    w, h, l, r, t, b = 640, 360, 56, 120, 44, 52
    xs = lambda p: l + (p - 60) * (w - l - r) / 62
    ys = lambda v: t + (100 - v) * (h - t - b) / 40
    s = frame(w, h, l, r, t, b, xs, ys, "package power, W", "NPU reply speed kept, %", [(p, str(p)) for p in (60, 70, 80, 90, 100, 110, 120)], [(v, str(v)) for v in (60, 70, 80, 90, 100)])
    rows = duty_rows()
    wr = [(rows[0][0]["power_w"], 100.0, "GPU idle")] + [(r["power_w"], k, f"writing {int(r['share']*100)}%") for r, k in rows if k and r["mode"] == "write"]
    rd = [(r["power_w"], k, f"reading {int(r['share']*100)}%") for r, k in rows if k and r["mode"] == "read"]
    s += f'<polyline fill="none" stroke="{SIG}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{xs(p):.1f},{ys(v):.1f}" for p, v, _ in wr)}"/>'
    for p, v, lab in wr:
        s += mark("npu", round(xs(p), 1), round(ys(v), 1), SIG, title=f"{lab if lab == 'GPU idle' else 'GPU ' + lab}: {p} W, NPU keeps {v:.0f}%")
        s += f'<text x="{xs(p)-10}" y="{ys(v)+22}" text-anchor="end" class="l" fill="{INK}">{lab}</text>' if lab != "GPU idle" else f'<text x="{xs(p)}" y="{ys(v)-14}" text-anchor="middle" class="l" fill="{INK}">{lab}</text>'
    for p, v, lab in rd:
        s += mark("npu", round(xs(p), 1), round(ys(v), 1), INK, hollow=True, title=f"GPU {lab}: {p} W, NPU keeps {v:.0f}%")
        s += f'<text x="{xs(p)+13}" y="{ys(v)-7}" class="l" fill="{MUTE}">{lab}</text>'
    return s + "</svg>"

def table(head, rows, num_from=1):
    s = "<div class=scroll><table><tr>" + "".join(f"<th{' class=n' if i >= num_from else ''}>{e(h)}</th>" for i, h in enumerate(head)) + "</tr>"
    for row in rows:
        s += "<tr>" + "".join(f"<td{' class=n' if i >= num_from else ''}>{c}</td>" for i, c in enumerate(row)) + "</tr>"
    return s + "</table></div>"

g0, n0 = by["gpu alone"]["gpu"], by["npu alone"]["npu"]
pair = [by["gpu + npu together"], by["gpu + npu together 2"]]
avg = lambda eng, key: sum(p[eng][key] for p in pair) / 2
kept = {(eng, key): avg(eng, key) / (g0 if eng == "gpu" else n0)[key] for eng in ("gpu", "npu") for key in ("read_tps", "write_tps")}
pct = lambda x: f"{x*100:.0f}%"
f1 = lambda x: f"{x:.1f}"

pair_table = table(["", "Alone, tokens/s", "Together, tokens/s", "Kept"], [
    ["GPU reading a prompt", f"{g0['read_tps']:.0f}", f"{avg('gpu','read_tps'):.0f}", pct(kept[('gpu','read_tps')])],
    ["GPU writing a reply", f1(g0['write_tps']), f1(avg('gpu','write_tps')), pct(kept[('gpu','write_tps')])],
    ["NPU reading a prompt", f"{n0['read_tps']:.0f}", f"{avg('npu','read_tps'):.0f}", pct(kept[('npu','read_tps')])],
    ["NPU writing a reply", f1(n0['write_tps']), f1(avg('npu','write_tps')), pct(kept[('npu','write_tps')])]])

bubble_table = table(["Beside", "GPU read", "GPU write", "NPU read", "NPU write", "Copy rate beside GPU, GB/s", "Copy rate beside NPU, GB/s", "Copy rate alone, GB/s"], [
    [lab] + [f"{by[f'gpu{sfx}']['gpu']['read_tps']:.0f}", f1(by[f'gpu{sfx}']['gpu']['write_tps']), f"{by[f'npu{sfx}']['npu']['read_tps']:.0f}", f1(by[f'npu{sfx}']['npu']['write_tps']),
             str(by[f'gpu{sfx}']['bubble_gbps'] or "–"), str(by[f'npu{sfx}']['bubble_gbps'] or "–"), str(by.get(f"bubble alone k={k}", {}).get("bubble_gbps", "–")) if k else "–"]
    for lab, sfx, k in [("nothing", " alone", 0)] + [(f"{k} copying", f" + mem k={k}", k) for k in (1, 2, 4, 8)] + [("8 spinning, no memory", " + cpu k=8", 0), ("nothing, again", " alone again", 0)]])

duty_table = table(["GPU is", "GPU busy, %", "Package power, W", "CPU, °C", "CPU clock, MHz", "NPU read, tokens/s", "NPU write, tokens/s", "Write kept"], [
    [{"npu alone": "idle (first)", "npu alone again": "idle (second)", "npu alone third": "idle (third)"}.get(r["label"], r["label"].replace("gpu ", "").replace("writes", "writing").replace("reads", "reading")),
     f"{r['gpu_busy']:.0f}", f1(r["power_w"]), f1(r["cpu_temp_c"]), f"{r['cpu_mhz']:.0f}", f"{r['npu_read']:.0f}", f1(r["npu_write"]), f"{k:.0f}%" if k else "–"] for r, k in duty_rows()])

phase_table = table(["Channel", "Phase", "Seconds", "GPU busy, %", "Package power, W", "Peak VRAM, GiB", "Faults read from disk"], [
    [{"rocm": "ROCm", "vulkan": "Vulkan"}[c["backend"]] + f" · {c['tokens_per_second']:.1f} tokens/s", name, f1(c["phases"][k]["seconds"]), f1(c["phases"][k]["gpu_busy_mean_percent"]), f1(c["phases"][k]["soc_power_mean_w"]), f"{c['phases'][k]['vram_used_peak_gib']:.2f}", f"{c['phases'][k]['major_faults']:.0f}"]
    for c in PH["cells"] for k, name in (("load", "Loading the model"), ("read_prompt", "Reading prompts"), ("write_reply", "Writing replies"))], num_from=2)

REPO = "https://github.com/Keith-CY/amd-ai-bench/tree/lab-data"
LOGO = '<path fill="currentColor" d="M0 0h16v100h-16ZM0 84h68v16h-68ZM84 -7L130 100L38 100ZM62.29 84L105.71 84L84 33.51ZM143 0h16v100h-16ZM143 0H174A29 29 0 0 1 174 58H143ZM159 16V42H174A13 13 0 0 0 174 16ZM219 0h16v100h-16ZM219 84h68v16h-68ZM303 -7L349 100L257 100ZM281.29 84L324.71 84L303 33.51Z"/><path fill="none" stroke="currentColor" stroke-width="16" d="M451 8H418A21 21 0 0 0 418 50H422A21 21 0 0 1 422 92H389"/><path fill="currentColor" d="M465 0h16v100h-16Z"/>'
ARROW = '<svg viewBox="0 0 16 16" width=12 height=12 fill=none stroke=currentColor stroke-width=1.3 stroke-linecap=round stroke-linejoin=round aria-hidden=true><path d="M4.5 11.5l7-7M6 4.5h5.5V10"/></svg>'
page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; font-src 'self'; base-uri 'none'; form-action 'none'"><meta name=viewport content="width=device-width,initial-scale=1"><meta name=color-scheme content=light><title>GPU and NPU together · Lab · AMD · Lapla Arena</title><style>
@font-face{{font-family:"Schibsted Grotesk";src:url(../fonts/schibsted-grotesk.woff2) format("woff2");font-weight:400 900;font-display:swap}}
@font-face{{font-family:"IBM Plex Mono";src:url(../fonts/ibm-plex-mono-400.woff2) format("woff2");font-weight:400;font-display:swap}}
@font-face{{font-family:"IBM Plex Mono";src:url(../fonts/ibm-plex-mono-500.woff2) format("woff2");font-weight:500;font-display:swap}}
*,*::before,*::after{{box-sizing:border-box}}
:root{{--paper:#fff;--ink:#0b0b0b;--ink-2:#3b3b3b;--mute:#6f6f6f;--line:rgb(11 11 11/.13);--tint:#f2f2f0;--sig:#ee3b17;--sig-d:#c42d0b;--sans:"Schibsted Grotesk",ui-sans-serif,system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;--m:clamp(16px,3.34vw,48px);--g:clamp(12px,1.67vw,24px);--max:1920px;--sec:clamp(5rem,11vh,7.6rem);--e:cubic-bezier(.23,1,.32,1);--ex:cubic-bezier(.16,1,.3,1);color-scheme:light}}
html{{-webkit-text-size-adjust:100%;background:var(--paper)}}
body{{position:relative;margin:0;background:var(--paper);color:var(--ink);font:17px/1.5 var(--sans);-webkit-font-smoothing:antialiased;overflow-x:clip}}
h1,h2,h3,p,ul,ol{{margin:0}}ul,ol{{padding:0;list-style:none}}
a{{color:inherit;text-decoration:none}}
::selection{{background:rgb(238 59 23/.2)}}
:focus-visible{{outline:2px solid var(--sig);outline-offset:3px}}
code{{font:400 max(11px,.86em) var(--mono);background:var(--tint);padding:1px 5px;overflow-wrap:anywhere}}
.cols{{position:fixed;inset:0;z-index:0;display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);padding-inline:var(--m);max-width:var(--max);margin-inline:auto;pointer-events:none}}
.cols i{{box-shadow:inset 1px 0 0 rgb(11 11 11/.045),inset -1px 0 0 rgb(11 11 11/.045)}}
.hd,main{{position:relative;z-index:1}}
.hd{{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);align-items:center;max-width:var(--max);margin-inline:auto;padding:1.25rem var(--m) 1.1rem}}
.brand{{grid-column:1/span 3;justify-self:start;display:inline-flex;align-items:baseline;gap:.5rem;padding:11px 0;margin-block:-11px;white-space:nowrap}}
.brand svg{{display:block;height:21px;width:auto}}.brand span{{font-weight:600;font-size:22px;line-height:1;letter-spacing:-.035em}}
.hd-nav{{grid-column:4/span 6;display:flex;align-items:baseline;gap:1.6rem;font-size:15px;font-weight:500}}
.hd-nav a{{white-space:nowrap;padding-bottom:2px;transition:color 140ms var(--e)}}.hd-nav a:hover,.hd-end a:hover{{color:var(--sig-d)}}
.hd-nav a[aria-current]{{background:linear-gradient(var(--sig),var(--sig)) 0 100%/100% 1.5px no-repeat}}
.hd-sec{{font:400 12px var(--mono);color:var(--sig-d)}}
.hd-end{{grid-column:10/-1;display:flex;justify-content:flex-end;font-size:15px;font-weight:500}}
.hd-cta{{display:inline-flex;align-items:center;gap:.35rem;padding-bottom:2px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1.5px no-repeat;white-space:nowrap;transition:color 140ms var(--e)}}
main{{counter-reset:sec;max-width:var(--max);margin:0 auto;padding:0 var(--m)}}
.top{{padding-top:clamp(1.6rem,9vh,5.5rem)}}
.eyebrow{{font:400 12px/1.45 var(--mono);color:var(--sig-d);animation:rise .8s var(--ex) both}}
.stop{{color:var(--sig)}}
h1{{font-weight:760;font-size:clamp(36px,5.4vw,88px);letter-spacing:-.052em;line-height:.92;max-width:17ch;margin:1.1rem 0 0 -.03em;text-wrap:balance;animation:rise .9s var(--ex) .06s both}}
.lede{{font-size:clamp(17px,.36vw + 12px,20px);line-height:1.45;color:var(--ink-2);max-width:38em;margin-top:clamp(1.4rem,3.5vh,2.2rem);animation:rise .9s var(--ex) .12s both}}
section{{padding-top:var(--sec)}}
h2{{counter-increment:sec;font-weight:700;font-size:clamp(28px,3.2vw,52px);letter-spacing:-.045em;line-height:1;padding-right:max(0px,calc(100% - 22ch));padding-top:.55rem;box-shadow:inset 0 1.5px 0 var(--ink);text-wrap:balance}}
h2::before{{content:counter(sec,decimal-leading-zero);display:block;margin-bottom:clamp(1.8rem,4vh,2.8rem);font:400 12px/1.45 var(--mono);letter-spacing:0;color:var(--sig-d)}}
.note{{color:var(--ink-2);font-size:16px;max-width:44em;margin-top:1.1rem}}
.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:2rem var(--g);margin-top:clamp(2.4rem,6vh,4rem)}}
.shell{{margin-top:2rem}}.pair .shell{{margin-top:0}}
.pair .core{{display:flex;flex-direction:column;gap:1rem;padding-top:.9rem;box-shadow:inset 0 1px 0 var(--line)}}
.lab{{font:400 12px/1.45 var(--mono);color:var(--ink-2)}}
.big{{font-weight:700;font-size:clamp(56px,6vw,104px);letter-spacing:-.05em;line-height:.86}}.big.hot{{color:var(--sig)}}
.big+p{{color:var(--ink-2);font-size:15px;max-width:30em}}
.scroll{{overflow-x:auto}}svg{{display:block;width:100%;height:auto}}.core>.scroll svg{{max-width:820px}}
svg .t{{font:400 11px var(--mono);fill:var(--mute)}}svg .l{{font:500 12px var(--mono)}}
.key{{display:flex;gap:22px;flex-wrap:wrap;font:400 12px var(--mono);color:var(--ink-2);margin-bottom:18px}}.key span{{display:inline-flex;gap:8px;align-items:center}}.key svg{{width:14px;height:14px;display:inline-block}}
table{{border-collapse:collapse;width:100%;font:400 13px/1.3 var(--mono)}}
th{{font:400 12px/1.4 var(--mono);color:var(--ink);text-align:left;padding:.6rem 18px .6rem 0;vertical-align:bottom;box-shadow:inset 0 1.5px 0 var(--ink),inset 0 -1px 0 var(--ink)}}
td{{padding:.6rem 18px .6rem 0;box-shadow:inset 0 -1px 0 var(--line);white-space:nowrap;color:var(--ink-2)}}td:first-child{{font:500 14.5px/1.3 var(--sans);color:var(--ink)}}th.n,td.n{{text-align:right;padding-right:0;padding-left:18px}}
details{{margin-top:22px}}summary{{display:inline-flex;align-items:center;min-height:32px;font-size:14px;font-weight:500;cursor:pointer;list-style:none;padding-bottom:1px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}}summary::-webkit-details-marker{{display:none}}details .scroll{{margin-top:18px}}
.list{{margin-top:2rem}}.list li{{padding:1rem 0;box-shadow:inset 0 -1px 0 var(--line);max-width:52em;color:var(--ink-2)}}.list li:first-child{{box-shadow:inset 0 1px 0 var(--line),inset 0 -1px 0 var(--line)}}.list li b{{color:var(--ink);font-weight:600}}
.steps{{counter-reset:s;margin-top:2rem}}.steps li{{counter-increment:s;display:grid;grid-template-columns:3.2rem minmax(0,1fr);align-items:baseline;padding:1rem 0;box-shadow:inset 0 -1px 0 var(--line);max-width:52em;color:var(--ink-2)}}.steps li:first-child{{box-shadow:inset 0 1px 0 var(--line),inset 0 -1px 0 var(--line)}}.steps li::before{{content:"0" counter(s);font:400 12px var(--mono);color:var(--sig-d)}}
.measured{{margin-top:var(--sec);color:var(--mute);font-size:15px;max-width:52em}}.measured a{{color:var(--ink);background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}}
.ft{{container-type:inline-size;padding-bottom:1.6rem}}
.ft-sig{{display:block;margin-block:max(clamp(5rem,12vh,8rem),10.6cqw) 10.6cqw}}.ft-sig svg{{display:block;width:100%;height:auto}}
.ft-tb{{display:grid;grid-template-columns:auto minmax(0,1fr) auto auto;box-shadow:inset 0 1.5px 0 var(--ink);font:400 12px/1.45 var(--mono);color:var(--mute)}}
.ft-tb>*{{min-width:0;margin:0 1.2rem 0 0;padding:.9rem 1.2rem .9rem 0;box-shadow:inset -1px 0 0 var(--line)}}.ft-tb>*:last-child{{box-shadow:none;margin-right:0;padding-right:0}}
.ft-tb a{{color:var(--ink);background:linear-gradient(var(--line),var(--line)) 0 100%/100% 1px no-repeat}}.ft-tb a:hover{{color:var(--sig-d)}}
@keyframes rise{{from{{opacity:0;transform:translateY(14px)}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
@media (max-width:767px){{.hd{{row-gap:.9rem;padding-top:1rem}}.brand{{grid-column:1/span 7}}.hd-end{{grid-column:8/-1}}.hd-nav{{grid-column:1/-1;grid-row:2;gap:1.1rem;font-size:14.5px;overflow-x:auto}}.hd-cta{{font-size:14px}}
.ft-tb{{grid-template-columns:minmax(0,1fr)}}.ft-tb>*{{margin:0;padding:.7rem 0;box-shadow:inset 0 -1px 0 var(--line)}}.ft-tb>*:last-child{{box-shadow:none}}}}
</style>
<div class=cols aria-hidden=true><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<header class=hd><a class=brand href="../../index.html" aria-label="Lapla Arena: all sections"><svg viewBox="0 -7 481 107" width="94.4" height="21" aria-hidden=true>{LOGO}</svg><span>Arena</span></a><nav class=hd-nav aria-label=AMD><span class=hd-sec>AMD</span><a href="../index.html">Board</a><a href="../machines.html">Machines</a><a href="../compare.html">Compare</a><a href="./" aria-current=page>Lab</a></nav><div class=hd-end><a class=hd-cta href="../index.html#add">Add a result {ARROW}</a></div></header>
<main>
<div class=top>
<p class=eyebrow>AMD · Lab note · 24 Dec 2026 · small sample</p>
<h1>Run the GPU and the NPU together: the GPU keeps {pct(kept[('gpu','write_tps')])} of its speed, the NPU {pct(kept[('npu','write_tps')])}<span class=stop>.</span></h1>
<p class=lede>One Ryzen AI Max 390 with 128 GB ran Qwen4-35B-A3B twice at once: on the graphics chip through llama.cpp and Vulkan, and on the NPU through FastFlowLM. Both write {f1(avg('gpu','write_tps') + avg('npu','write_tps'))} tokens a second between them, against {f1(g0['write_tps'])} for the GPU alone. The cost is not shared evenly.</p>
<div class=pair>
<div class=shell><div class=core><p class=lab>GPU · llama.cpp · Vulkan</p><p class=big>{f1(avg('gpu','write_tps'))}</p><p>tokens a second writing a reply with the NPU busy, {f1(g0['write_tps'])} alone</p></div></div>
<div class=shell><div class=core><p class=lab>NPU · FastFlowLM</p><p class="big hot">{f1(avg('npu','write_tps'))}</p><p>tokens a second writing a reply with the GPU busy, {f1(n0['write_tps'])} alone</p></div></div>
</div>
<div class=shell><div class=core>{pair_table}</div></div>
<p class=note>Two runs together, three requests each for the GPU and two for the NPU. "Kept" is the speed together over the speed alone, measured minutes apart.</p>
</div>

<section>
<h2>How the loss was taken apart</h2>
<ol class=steps>
<li>Measure each engine alone, then beside a load that can be turned up: processes that copy memory without pause, or processes that only spin in the processor's cache.</li>
<li>Read how much that load is slowed by the engine. That is the pressure the engine puts on memory.</li>
<li>Make the GPU engine itself the load, busy a quarter, half, three quarters or all of the time, and watch the NPU beside it with package power, clocks and temperatures.</li>
<li>Predict the two engines together from those curves and compare with what was measured.</li>
</ol>
</section>

<section>
<h2>Both lose speed to memory traffic. The NPU loses more.</h2>
<p class=note>Reply speed kept as more processes copy memory beside the engine. The GPU engine is itself heavy on memory: it slows the copying by 34 to 45%. The NPU engine slows it by 16% at most.</p>
<div class=shell><div class=core>
<div class=key><span><svg viewBox="-8 -8 16 16"><path d="M0-6.5 6.5 0 0 6.5-6.5 0z" fill="{INK}"/></svg>GPU, llama.cpp on Vulkan</span><span><svg viewBox="-8 -8 16 16"><path d="M0-6.5 6.5 5-6.5 5z" fill="{SIG}"/></svg>NPU, FastFlowLM</span></div>
<div class=scroll>{chart_bubble()}</div>
<details><summary>Table</summary>{bubble_table}</details>
</div></div>
<p class=note>Tokens a second, median of three requests for the GPU and two for the NPU. The copy rate is counted by the copying processes themselves, read plus write, not by a hardware counter; it is not even linear in the number of processes.</p>
</section>

<section>
<h2>The NPU's loss follows how hard the GPU works, with a knee near 85 W</h2>
<p class=note>NPU reply speed kept against package power, as the GPU engine is busy a larger share of the time. A quarter of the time costs the NPU 2%. All of the time costs it a quarter. The loss is not shared out by time: below about 85 W almost nothing is lost, above it about 0.7% for each watt.</p>
<div class=shell><div class=core>
<div class=key><span><svg viewBox="-8 -8 16 16"><path d="M0-6.5 6.5 5-6.5 5z" fill="{SIG}"/></svg>GPU writing replies</span><span><svg viewBox="-8 -8 16 16"><path d="M0-6.5 6.5 5-6.5 5z" fill="{PAPER}" stroke="{INK}" stroke-width="2"/></svg>GPU reading prompts</span></div>
<div class=scroll>{chart_power()}</div>
<details><summary>Table</summary>{duty_table}</details>
</div></div>
<p class=note>Three requests a point; the three reply speeds of a point are within about 5% of each other. The first five rows are against the first idle reading, the two "reading" rows against the mean of the second and third. Power is the whole chip as it reports itself, not outlet power.</p>
</section>

<section>
<h2>What the curves predict, and what was measured</h2>
<div class=shell><div class=core>{table(["", "Predicted kept", "Measured kept", ""], [
 ["GPU reading, NPU beside it", "92%", pct(kept[('gpu','read_tps')]), "memory and processor terms"],
 ["GPU writing, NPU beside it", "100%", pct(kept[('gpu','write_tps')]), "memory and processor terms; 6 points short"],
 ["NPU writing, GPU beside it", "96%", pct(kept[('npu','write_tps')]), "memory and processor terms only; 25 points short"],
 ["NPU writing, GPU beside it", "72%", pct(kept[('npu','write_tps')]), "with the power term added"],
 ["NPU writing, GPU reading half the time", "92%", "90%", "power term, a point not used to draw the curve"],
 ["NPU writing, GPU reading all the time", "75%", "69%", "power term, a point not used to draw the curve"]])}</div></div>
<p class=note>The working model: what the NPU keeps is a power term times a memory term, times a processor term as well when it is reading a prompt. For the GPU the memory term does most of the work. The 72% row is not an independent test: the power term at full load and the two engines together are the same condition measured twice.</p>
</section>

<section>
<h2>The NPU alone slows as the machine warms</h2>
<p class=note>Three idle readings in one six-minute run, nothing else running: reading a prompt went 378, 270, 228 tokens a second and writing 13.8, 13.4, 12.4, while the processor went from 75 to 89 °C with its clock unchanged. That drift is larger than some of the effects above. Readings from different runs cannot be compared, and each point needs an idle reading beside it.</p>
</section>

<section>
<h2>One model, three phases</h2>
<p class=note>The same model alone on the GPU, split into loading, reading prompts and writing replies. From <code>aab run</code>, which now records this for every run.</p>
<div class=shell><div class=core>{phase_table}</div></div>
<p class=note>Qwen4-35B-A3B Q4_K_M, llama.cpp b13304, one user, nine requests. Faults read from disk are for the whole machine.</p>
</section>

<section>
<h2>Not settled</h2>
<ul class=list>
<li><b>Power or GPU share.</b> In these runs package power and the share of time the GPU is busy rise together. The "power term" may be a "GPU busy" term. Telling them apart needs a way to limit power directly.</li>
<li><b>Heat is mixed in.</b> The machine warmed through every run and no point waited for it to cool.</li>
<li><b>One reset.</b> On the first attempt the machine reset without a log entry while the GPU was busy half the time beside the NPU. The second attempt passed the same step. The cause is unknown.</li>
<li><b>Small sample.</b> Two or three requests a point, one machine, Vulkan only. Two cases were not run: the GPU measured beside an NPU that is busy only part of the time, and ROCm.</li>
</ul>
</section>

<p class=measured>Measured 23 and 24 December 2026 on a Ryzen AI Max 390 with 128 GB, Radeon 8050S, Ubuntu 26.04, kernel 7.0. GPU: llama.cpp b13304 on Vulkan, Qwen4-35B-A3B Q4_K_M. NPU: FastFlowLM 1.0.17, its low-memory build of the same model. The numbers, the one-second sensor log and the two scripts are in the <a href="{REPO}">lab-data branch</a>.</p>
<footer class=ft><a class=ft-sig href="https://lapla.si/" aria-label="Lapla SI"><svg viewBox="0 -7 481 107" width="539.4" height="120" aria-hidden=true>{LOGO}</svg></a><div class=ft-tb><p>© 2026 Lapla SI</p><p>A lab note: two engines on one machine at once.</p><p>Measured with amd-ai-bench</p><p><a href="{REPO}">lab-data</a></p></div></footer>
</main>
"""
open(OUT, "w").write(page)
print(len(page))
