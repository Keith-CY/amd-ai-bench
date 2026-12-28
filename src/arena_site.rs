//! Arena pages: leaderboard, machines and compare view, built from the rows `arena::build` collects.
//!
//! Submissions are untrusted. Text from them is HTML-escaped in markup, and the compare page gets
//! its data as JSON in a non-executing script block with `<`, `>` and `&` written as \u escapes.
//! The scripts build DOM nodes with `textContent`; they never parse data as HTML.
//!
//! One accent colour. A channel (ROCm, Vulkan, NPU, CPU) is told apart by the shape of its mark,
//! never by hue, and its name is always written next to the mark. Every page reads without
//! scripts; they add filtering, sorting and the compare view.

use crate::{registry, report};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Files the pages load, written next to them. Both fonts are under the SIL Open Font License.
pub const FILES: &[(&str, &[u8])] = &[
    ("fonts/sora.woff2", include_bytes!("../data/fonts/sora.woff2")),
    ("fonts/martian-mono.woff2", include_bytes!("../data/fonts/martian-mono.woff2")),
    ("fonts/LICENSE.txt", include_bytes!("../data/fonts/LICENSE.txt")),
];

/// How many results the scale at the top of the board draws. The list below has all of them.
const DIAL_MARKS: usize = 240;

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

/// JSON that is safe inside a `<script type="application/json">` block.
pub fn script_json(v: &Value) -> String {
    v.to_string().replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026").replace('\u{2028}', "\\u2028").replace('\u{2029}', "\\u2029")
}

fn fmt(v: f64) -> String {
    if v >= 100.0 { format!("{v:.0}") } else if v >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") }
}

fn st<'a>(r: &'a Value, k: &str) -> &'a str {
    r[k].as_str().unwrap_or("")
}

fn tps(r: &Value) -> Option<f64> {
    r["tokens_per_second"].as_f64()
}

fn by_speed(a: &&Value, b: &&Value) -> std::cmp::Ordering {
    tps(b).unwrap_or(0.0).total_cmp(&tps(a).unwrap_or(0.0))
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

fn backend_name(b: &str) -> String {
    report::backend_label(b)
}

/// The mark of a channel. A backend is an engine and a channel; the channel is its last part.
fn glyph(b: &str) -> &'static str {
    match b.rsplit('-').next().unwrap_or(b) {
        "rocm" => "<svg class=gl viewBox=\"0 0 10 10\" aria-hidden=true><circle cx=5 cy=5 r=4 /></svg>",
        "vulkan" => "<svg class=gl viewBox=\"0 0 10 10\" aria-hidden=true><path d=\"M5 .5 9.5 5 5 9.5.5 5z\"/></svg>",
        "npu" => "<svg class=gl viewBox=\"0 0 10 10\" aria-hidden=true><path class=h d=\"M5 1.2 9.3 8.8H.7z\"/></svg>",
        "cpu" => "<svg class=gl viewBox=\"0 0 10 10\" aria-hidden=true><rect class=h x=1.5 y=1.5 width=7 height=7 /></svg>",
        _ => "<svg class=gl viewBox=\"0 0 10 10\" aria-hidden=true><circle class=h cx=5 cy=5 r=3.5 /></svg>",
    }
}

/// Trust marks beside a result: verified by a maintainer, reproducible from its request
/// records, or far from the usual figure for that machine.
fn marks(r: &Value) -> String {
    let mut s = String::new();
    if r["verified"] == true {
        s.push_str("<span class=\"badge g\">verified</span>");
    } else if r["reproducible"] == true {
        s.push_str("<span class=\"badge g\">reproducible</span>");
    }
    if r["review"] == true {
        s.push_str("<span class=\"badge w\">needs review</span>");
    }
    s
}

fn placement(r: &Value) -> String {
    match r["placement"].as_str() {
        Some("full_offload") => "<span class=badge>all on GPU</span>".to_string(),
        Some("full_offload_with_caveats") => "<span class=\"badge w\">with caveats</span>".to_string(),
        // A server the user started: the engine's own word, where it gives one.
        Some(crate::endpoint::VERDICT) => match r["gpu_share"].as_f64() {
            Some(x) if x >= 0.999 => "<span class=badge>engine says all on GPU</span>".to_string(),
            Some(x) => format!("<span class=\"badge w\">engine says {:.0}% on GPU</span>", x * 100.0),
            None => String::new(),
        },
        other => format!("<span class=badge>{}</span>", esc(other.unwrap_or("unknown"))),
    }
}

const CSP_STATIC: &str = "default-src 'none'; style-src 'unsafe-inline'; font-src 'self'; base-uri 'none'; form-action 'none'";
const CSP_SCRIPT: &str = "default-src 'none'; style-src 'unsafe-inline'; font-src 'self'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
/// A report page carries its own styles, loads only the site's fonts and runs nothing.
const CSP_REPORT: &str = CSP_STATIC;

/// The site's name. The board is one section of it, in its own folder below the landing page.
pub const SITE_NAME: &str = "Lapla Arena";
pub const SECTION: &str = "amd";
const SECTION_NAME: &str = "AMD";

/// The two fonts, for a page whose path to the board's folder is `up`.
fn faces(up: &str) -> String {
    format!(
        "@font-face{{font-family:Sora;src:url({up}fonts/sora.woff2) format(\"woff2\");font-weight:100 800;font-display:swap}}@font-face{{font-family:\"Martian Mono\";src:url({up}fonts/martian-mono.woff2) format(\"woff2\");font-weight:100 800;font-display:swap}}"
    )
}

/// The navigation of the board's pages. `up` leads from the page to the board's folder: empty on
/// the board's own pages, `../` on a report. The name leads to the landing page.
fn nav(up: &str, current: &str) -> String {
    let mut h = format!("<nav class=nav aria-label=\"Site\"><a class=brand href=\"{up}../index.html\" title=\"{SITE_NAME}: all sections\"><span class=lp>{SITE_NAME}</span><span class=sec>{SECTION_NAME}</span></a>");
    for (href, name, class) in [("index.html", "Board", ""), ("machines.html", "Machines", ""), ("compare.html", "Compare", ""), ("interference/", "Lab", ""), ("index.html#add", "Add a result", " class=cta")] {
        let _ = write!(h, "<a href=\"{up}{href}\"{class}{}>{name}</a>", if href == current { " aria-current=page" } else { "" });
    }
    h + "</nav>"
}

fn head(title: &str, csp: &str, current: &str) -> String {
    format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\"><meta name=viewport content=\"width=device-width,initial-scale=1\"><meta name=color-scheme content=dark><title>{}</title><style>{}{BASE}{CSS}</style>{}<main>",
        esc(&if current == "index.html" { format!("{SECTION_NAME} · {SITE_NAME}") } else { format!("{title} · {SECTION_NAME} · {SITE_NAME}") }),
        faces(""),
        nav("", current),
    )
}

/// A report page as published on the site: dressed like the board, no scripts can run on it, and
/// it links back.
pub fn report_page(html: &str) -> String {
    html.replacen("<meta charset=utf-8>", &format!("<meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP_REPORT}\"><meta name=color-scheme content=dark>"), 1)
        .replacen("</style>", &format!("</style><style>{}{BASE}{REPORT_SKIN}</style>", faces("../")), 1)
        .replacen("<main>", &format!("{}<main><span class=\"tag mono\">{SECTION_NAME} · full report of one run</span>", nav("../", "")), 1)
        .replacen(" · amd-ai-bench</title>", &format!(" · {SECTION_NAME} · {SITE_NAME}</title>"), 1)
}

/// The page at an address the board had before it moved: it sends the reader to `to`, keeping
/// what follows `#`, which holds a selection on the compare view and the board.
pub fn moved(to: &str) -> String {
    let to = esc(to);
    format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\"><meta name=robots content=noindex><meta http-equiv=refresh content=\"0; url={to}\"><link rel=canonical href=\"{to}\"><title>Moved · {SITE_NAME}</title><script>location.replace(\"{to}\"+location.hash)</script><p>This page is now at <a href=\"{to}\">{to}</a>.</p></html>"
    )
}

/// The top of the site: what it is, and one card for each section with its fastest result.
pub fn landing(rows: &[Value]) -> String {
    let mut sorted: Vec<&Value> = rows.iter().collect();
    sorted.sort_by(by_speed);
    let machines = {
        let mut v: Vec<&str> = rows.iter().map(|r| st(r, "machine")).collect();
        v.sort();
        v.dedup();
        v.len()
    };
    let up = format!("{SECTION}/");
    let mut h = format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP_SCRIPT}\"><meta name=viewport content=\"width=device-width,initial-scale=1\"><meta name=color-scheme content=dark><meta name=description content=\"Independent measurements of local AI on real machines: speed, waiting time and power, each linked to the run behind it.\"><title>{SITE_NAME}</title><style>{}{BASE}{CSS}{LANDING}</style>\
<nav class=nav aria-label=\"Site\"><a class=brand href=\"index.html\" aria-current=page><span class=lp>{SITE_NAME}</span></a><a href=\"{up}index.html\">{SECTION_NAME}</a><a href=\"https://lapla.si/\">Lapla SI</a></nav><main>\
<header class=home><span class=\"tag mono\">Independent measurements</span><h1>Local AI, <b>measured</b> where it runs.</h1><p class=lede>Speed, waiting time and power from real machines, one family of hardware to a section. Every number links to the run behind it: the machine, its drivers, the engine and each request.</p></header>\
<section class=secs aria-label=\"Sections\"><a class=\"shell sx\" href=\"{up}index.html\"><div class=core><div class=sh><span class=\"mono lab\">01 · {SECTION_NAME}</span><span class=\"mono lab\">Radeon graphics · Ryzen AI</span></div><div class=sb><h2>{SECTION_NAME}</h2><p>llama.cpp on ROCm and Vulkan, and the engines owners run themselves, on Radeon graphics and Ryzen AI processors.</p></div>",
        faces(&up),
    );
    match sorted.first().filter(|r| tps(r).is_some()) {
        Some(top) => {
            let _ = write!(
                h,
                "<div class=sf><div class=\"big hot\">{}<small>tokens/s</small></div><p>The fastest so far: {} with <span class=nw>{}</span>, one user.</p></div>{}",
                tps(top).map_or("–".into(), fmt),
                esc(st(top, "gpu")),
                esc(st(top, "model")),
                dial(&sorted)
            );
        }
        None => h.push_str("<div class=sf><p>No results yet.</p></div>"),
    }
    let latest = rows.iter().map(|r| st(r, "date")).max().filter(|d| !d.is_empty()).map(|d| format!("<span class=dt> · latest {}</span>", esc(d))).unwrap_or_default();
    let _ = write!(
        h,
        "<div class=st><span class=mono>{} · {}{latest}</span><span class=go>Open the board<i aria-hidden=true><svg viewBox=\"0 0 12 12\"><path d=\"M3.5 8.5 8.5 3.5M4.5 3.5h4v4\"/></svg></i></span></div></div></a></section>\
<p class=note>Not affiliated with AMD or with any other company named here. Results are self-reported unless marked verified.</p>\
<footer><span>{SITE_NAME} is run by <a href=\"https://lapla.si/\">Lapla SI</a>. The numbers behind each section are in its <a href=\"{up}data.json\">data.json</a>.</span><span class=mono>amd-ai-bench</span></footer></main>\
<script>(function(){{var h=location.hash;if(h.indexOf('=')>0||h==='#add'||h==='#board')location.replace('{up}index.html'+h)}})()</script></html>",
        plural(rows.len(), "result"),
        plural(machines, "machine"),
    );
    h
}

/// One result as a row of a list. On the board it names its machine and can be picked for the
/// compare view; on a machine page the machine is the heading above it.
fn row(r: &Value, i: usize, max: f64, board: bool) -> String {
    let s = |k: &str| esc(st(r, k));
    let f = |k: &str| r[k].as_f64().map(|v| v.to_string()).unwrap_or_default();
    let bname = esc(&backend_name(st(r, "backend")));
    let mut h = String::from("<li");
    if board {
        let _ = write!(
            h,
            " data-id=\"{}\" data-model=\"{}\" data-gpu=\"{}\" data-backend=\"{}\" data-date=\"{}\" data-verified=\"{}\" data-tps=\"{}\" data-ttft=\"{}\" data-peak=\"{}\"{}",
            s("id"),
            s("model"),
            s("gpu"),
            s("backend"),
            s("date"),
            if r["verified"] == true { 1 } else { 0 },
            f("tokens_per_second"),
            f("first_token_seconds"),
            f("peak_total_tokens_per_second"),
            if i == 0 { " class=lead" } else { "" },
        );
    }
    let _ = write!(h, " style=\"--i:{}\"><span class=rk>{:02}</span><div class=who><b>{}</b><span class=meta>{}{bname}</span>", i.min(12), i + 1, s("model"), glyph(st(r, "backend")));
    if board {
        let _ = write!(h, "<span class=\"meta m2\"><a href=\"machines.html#{}\">{}</a>{}</span>", s("machine"), s("gpu"), if st(r, "system").is_empty() { String::new() } else { format!(" · {}", s("system")) });
    } else if !st(r, "kernel").is_empty() {
        let _ = write!(h, "<span class=meta>kernel {}</span>", s("kernel"));
    }
    let tags = marks(r) + &placement(r);
    if !tags.is_empty() {
        let _ = write!(h, "<span class=tags>{tags}</span>");
    }
    let v = tps(r);
    let _ = write!(
        h,
        "</div><div class=ln><i style=\"transform:scaleX({:.4})\"></i></div><div class=v><span class=vn>{}</span><span class=vu>tokens/s</span></div><div class=x>",
        v.filter(|_| max > 0.0).map_or(0.0, |v| (v / max).clamp(0.0, 1.0)),
        v.map_or("–".into(), fmt),
    );
    let mut lines = Vec::new();
    if let Some(t) = r["first_token_seconds"].as_f64() {
        lines.push(format!("first word {} s", fmt(t)));
    }
    if let (Some(p), Some(k)) = (r["peak_total_tokens_per_second"].as_f64(), r["peak_total_clients"].as_str()) {
        lines.push(format!("{} t/s with {} users", fmt(p), esc(k)));
    }
    let extra = [r["score"].as_f64().map(|v| format!("score {v:.0}")), r["mean_power_w"].as_f64().map(|w| format!("{w:.0} W package"))].into_iter().flatten().collect::<Vec<_>>().join(" · ");
    if !extra.is_empty() {
        lines.push(extra);
    }
    let _ = write!(h, "{}</div><div class=act><span>{}</span><a href=\"{}\">report</a>", lines.join("<br>"), s("date"), s("page"));
    if board {
        let _ = write!(h, "<label class=\"pick js\"><input type=checkbox class=pk value=\"{}\" data-model=\"{}\"><span>compare</span></label>", s("id"), s("model"));
    }
    h + "</div></li>"
}

fn fail_row(r: &Value, board: bool) -> String {
    let s = |k: &str| esc(st(r, k));
    let mut h = format!("<li class=fail><div class=who><b>{}</b><span class=meta>{}{}</span>", s("model"), glyph(st(r, "backend")), esc(&backend_name(st(r, "backend"))));
    if board {
        let _ = write!(h, "<span class=meta>{}</span>", s("gpu"));
    }
    let _ = write!(h, "</div><div><span class=\"badge c\">{}</span></div><div class=act><span>{}</span><a href=\"{}\">report</a></div></li>", s("failure"), s("date"), s("page"));
    h
}

/// Every result on one scale: a needle per result, the fastest one named.
fn dial(sorted: &[&Value]) -> String {
    let with: Vec<(&Value, f64)> = sorted.iter().filter_map(|r| Some((*r, tps(r)?))).collect();
    let Some(&(_, top)) = with.first() else { return String::new() };
    let low = with.last().map_or(top, |x| x.1);
    let axis = ((top / 10.0).ceil() * 10.0).max(10.0);
    let mut h = format!(
        "<div class=dial role=img aria-label=\"{} on one scale from 0 to {axis:.0} tokens per second. The fastest is {}, the slowest {}.\"><div class=ticks>",
        plural(with.len(), "result"),
        fmt(top),
        fmt(low)
    );
    for t in 0..=50 {
        let _ = write!(h, "<i{} style=\"left:{}%\"></i>", if t % 5 == 0 { " class=big" } else { "" }, t * 2);
    }
    h.push_str("</div><div class=labs>");
    for k in 0..=10 {
        let _ = write!(h, "<span style=\"left:{}%\">{:.0}</span>", k * 10, axis * k as f64 / 10.0);
    }
    h.push_str("</div>");
    for (i, (r, v)) in with.iter().enumerate().take(DIAL_MARKS) {
        let lead = i == 0;
        // Heights vary by position only, so that marks at nearly the same speed stay apart.
        let named = lead || (i + 1 == with.len() && (top - v) / axis > 0.12);
        let height = if lead { 150 } else if named { 134 } else { 60 + ((i * 37) % 5) * 14 };
        let _ = write!(
            h,
            "<div class=\"n{}\" style=\"left:{:.2}%;height:{height}px;--i:{}\" title=\"{} · {} · {}: {} tokens/s\">{}{}</div>",
            if lead { " lead" } else { "" },
            v / axis * 100.0,
            i.min(20),
            esc(st(r, "model")),
            esc(&backend_name(st(r, "backend"))),
            esc(st(r, "gpu")),
            fmt(*v),
            glyph(st(r, "backend")),
            if named { format!("<span>{}</span>", fmt(*v)) } else { String::new() },
        );
    }
    h + "</div>"
}

fn card(span: u8, lead: bool, label: &str, big: &str, unit: &str, text: &str, i: usize) -> String {
    format!("<div class=\"shell s{span}\" style=\"--i:{i}\"><div class=core><span class=\"mono lab\">{label}</span><div><div class=\"big{}\">{big}<small>{unit}</small></div><p>{text}</p></div></div></div>", if lead { " hot" } else { "" })
}

/// The facts the board can state from its own rows: the fastest result, the one that drew the
/// least power, the most output with many users, and ROCm against Vulkan on the same machine.
fn highlights(rows: &[Value], top: &Value) -> String {
    let mut cards: Vec<(bool, String, String, String, String)> = Vec::new();
    let mark = |r: &Value| format!("{}{}", glyph(st(r, "backend")), esc(&backend_name(st(r, "backend"))));
    cards.push((
        true,
        format!("{} · fastest", mark(top)),
        tps(top).map_or("–".into(), fmt),
        "tokens/s".into(),
        format!("{}, one user, 2,048 tokens in and 256 out.{}", esc(st(top, "model")), top["first_token_seconds"].as_f64().map_or(String::new(), |t| format!(" First word after {} s.", fmt(t)))),
    ));
    if let Some((r, w)) = rows.iter().filter_map(|r| Some((r, r["mean_power_w"].as_f64()?))).min_by(|a, b| a.1.total_cmp(&b.1)) {
        cards.push((false, format!("{} · least power", mark(r)), format!("{w:.0}"), "watts".into(), format!("{} at {} tokens/s. Package power as the chip reports it, not at the outlet.", esc(st(r, "model")), tps(r).map_or("–".into(), fmt))));
    }
    if let Some((r, p)) = rows.iter().filter_map(|r| Some((r, r["peak_total_tokens_per_second"].as_f64()?))).max_by(|a, b| a.1.total_cmp(&b.1)) {
        cards.push((false, format!("{} · many users", mark(r)), fmt(p), "tokens/s in total".into(), format!("{} serving {} users at once.", esc(st(r, "model")), esc(r["peak_total_clients"].as_str().unwrap_or("several")))));
    }
    // The built-in engine on both channels, same machine and model: the best run of each.
    let mut pairs: BTreeMap<(&str, &str), (f64, f64)> = BTreeMap::new();
    for r in rows {
        if let Some(v) = tps(r) {
            let e = pairs.entry((st(r, "machine"), st(r, "model"))).or_insert((0.0, 0.0));
            match st(r, "backend") {
                "rocm" => e.0 = e.0.max(v),
                "vulkan" => e.1 = e.1.max(v),
                _ => {}
            }
        }
    }
    let both: Vec<(&str, f64, f64)> = pairs.iter().filter(|(_, v)| v.0 > 0.0 && v.1 > 0.0).map(|(k, v)| (k.1, v.0, v.1)).collect();
    let gap = |x: &(&str, f64, f64)| x.1.max(x.2) / x.1.min(x.2) - 1.0;
    if let Some(p) = both.iter().max_by(|a, b| gap(a).total_cmp(&gap(b))).filter(|p| gap(p) >= 0.005) {
        let (winner, hi, lo) = if p.2 > p.1 { ("Vulkan", p.2, p.1) } else { ("ROCm", p.1, p.2) };
        let (v, r) = (both.iter().filter(|x| x.2 > x.1).count(), both.iter().filter(|x| x.1 > x.2).count());
        let rest = if both.len() == 1 { "Same machine, same model, same engine.".to_string() } else { format!("Of {} measured on both, Vulkan is faster on {v} and ROCm on {r}.", plural(both.len(), "model")) };
        cards.push((false, "ROCm or Vulkan".into(), format!("+{:.0}", gap(p) * 100.0), format!("% faster on {winner}"), format!("{}: {} against {} tokens/s. {rest}", esc(p.0), fmt(hi), fmt(lo))));
    }
    let spans: &[u8] = match cards.len() {
        1 => &[12],
        2 => &[7, 5],
        3 => &[7, 5, 12],
        _ => &[7, 5, 5, 7],
    };
    let mut h = String::from("<div class=bento>");
    for (i, (lead, label, big, unit, text)) in cards.iter().enumerate() {
        h.push_str(&card(spans[i], *lead, label, big, unit, text, i));
    }
    h + "</div>"
}

fn pill(name: &str, value: &str, label: &str, checked: bool) -> String {
    format!("<label class=pill><input type=radio name={name} value=\"{}\"{}><span>{}</span></label>", esc(value), if checked { " checked" } else { "" }, esc(label))
}

pub fn index(rows: &[Value], failed: &[Value], accepted: usize) -> String {
    let mut sorted: Vec<&Value> = rows.iter().collect();
    sorted.sort_by(by_speed);
    let uniq = |k: &str| {
        let mut v: Vec<&str> = rows.iter().map(|r| st(r, k)).collect();
        v.sort();
        v.dedup();
        v
    };
    let machines = uniq("machine").len();
    let mut h = head("Board", CSP_SCRIPT, "index.html");
    let _ = write!(h, "<header class=hero><span class=\"tag mono\">{SECTION_NAME} · {} · {}", plural(rows.len(), "result"), plural(machines, "machine"));
    // The date is left out on narrow screens, so that the tag stays on one line.
    if let Some(d) = rows.iter().map(|r| st(r, "date")).max().filter(|d| !d.is_empty()) {
        let _ = write!(h, "<span class=dt> · latest {}</span>", esc(d));
    }
    h.push_str("</span>");
    match sorted.first().filter(|r| tps(r).is_some()) {
        Some(top) => {
            let _ = write!(h, "<h1>{} writes <b>{} tokens a second</b> with {}.</h1>{}</header>", esc(st(top, "gpu")), tps(top).map_or("–".into(), fmt), esc(st(top, "model")), dial(&sorted));
            let _ = write!(h, "<section aria-label=\"Highlights\">{}</section>", highlights(rows, top));
        }
        None => h.push_str("<h1>No results yet.</h1></header>"),
    }

    let _ = write!(
        h,
        "<section id=board><h2>The board</h2><p class=note>{} from {}, ranked on one user sending 2,048 tokens and receiving 256. Measured with amd-ai-bench; the built-in engine is llama.cpp {}, other engines are measured as the user runs them. Results are self-reported unless marked verified. Every row links to its full report.</p>",
        plural(rows.len(), "result"),
        plural(accepted, "run"),
        esc(&registry::engine().source_tag)
    );
    // Filters are shown by the script; without it the page is the full ranked list.
    h.push_str("<form id=f class=\"filters js\" aria-label=\"Filter and sort the board\"><fieldset class=fr><legend class=vh>Model</legend>");
    h.push_str(&pill("model", "", "All models", true));
    for m in uniq("model") {
        h.push_str(&pill("model", m, m, false));
    }
    h.push_str("</fieldset><fieldset class=fr><legend class=vh>Sort by</legend>");
    for (i, (k, name)) in [("tps", "Speed"), ("ttft", "First word"), ("peak", "Many users"), ("date", "Newest")].iter().enumerate() {
        h.push_str(&pill("sort", k, name, i == 0));
    }
    h.push_str("</fieldset><div class=fr><label class=sel><span class=vh>Engine and channel</span><select name=backend><option value=\"\">All engines</option>");
    let mut backends = uniq("backend");
    backends.sort_by_key(|b| (match *b { "rocm" => 0, "vulkan" => 1, _ => 2 }, *b));
    for b in backends {
        let _ = write!(h, "<option value=\"{}\">{}</option>", esc(b), esc(&backend_name(b)));
    }
    h.push_str("</select></label><label class=sel><span class=vh>GPU</span><select name=gpu><option value=\"\">All GPUs</option>");
    for g in uniq("gpu") {
        let _ = write!(h, "<option value=\"{0}\">{0}</option>", esc(g));
    }
    h.push_str("</select></label><label class=pill><input type=checkbox name=verified><span>Verified only</span></label><button type=button id=reset>Reset</button><span id=count class=count role=status></span></div></form><ol class=rows id=rows>");
    let max = sorted.first().and_then(|r| tps(r)).unwrap_or(0.0);
    for (i, r) in sorted.iter().enumerate() {
        h.push_str(&row(r, i, max, true));
    }
    h.push_str("</ol><p class=note id=empty hidden>No result matches the filters.</p></section>");
    if !failed.is_empty() {
        h.push_str("<section><h2>Could not run</h2><p class=note>Combinations that were tried and failed. They are part of the record.</p><ul class=rows>");
        for r in failed {
            h.push_str(&fail_row(r, true));
        }
        h.push_str("</ul></section>");
    }
    h.push_str(ADD);
    h.push_str("<div id=cmp class=\"cmpbar js\" hidden><span id=cmpt role=status></span><a id=cmpgo class=btn>Compare</a><button type=button id=cmpx>Clear</button></div>");
    let _ = write!(h, "<footer><span>The same numbers are in <a href=\"data.json\">data.json</a>. Filters and the compare view need JavaScript; the list and the reports do not.</span><span class=mono>amd-ai-bench</span></footer></main><script>{JS_COMMON}{JS_INDEX}</script></html>");
    h
}

const ADD: &str = "<section id=add><h2>Add a result</h2><div class=bento><div class=\"shell s7\"><div class=core><ol class=steps>\
<li><p><b>Run.</b> On the machine, run <code>aab run</code>. The quick preset is enough for a row here; <code>--preset standard</code> adds long inputs, more clients and a sustained load.</p></li>\
<li><p><b>Submit.</b> Run <code>aab submit &lt;run folder&gt;</code>. It checks the run, writes the submission file into that folder and prints its name. Nothing is uploaded.</p></li>\
<li><p><b>Pull request.</b> Add the file, under the name it was given, to <code>submissions/</code> on the <code>arena-data</code> branch and open a pull request against that branch. Only runs with the default settings are listed. A check validates the file; once merged, the site rebuilds.</p></li>\
</ol></div></div><div class=\"shell s5\"><div class=core><div><span class=\"mono lab\">In the file</span><p>The machine model, BIOS, kernel and driver versions, and the measurements with a digest of the request records.</p></div>\
<div><span class=\"mono lab\">Not in the file</span><p>No host name, no serial number, no user name. It is a plain JSON file, so you can read it before sending it. Everything on the <code>arena-data</code> branch is public.</p></div></div></div></div>\
<p class=note>Results are self-reported. A run sent with its per-request records is marked reproducible once the figures have been recomputed from them, and verified only when a maintainer lists its file name in <code>verified.txt</code>. A result far from the others for the same machine is marked as needing review. A combination that failed is listed as failed.</p></section>";

/// All results of one GPU in one system, so an owner can see what to expect.
pub fn machines(rows: &[Value], failed: &[Value]) -> String {
    let mut groups: BTreeMap<(String, String, String), (Vec<&Value>, Vec<&Value>)> = BTreeMap::new();
    let key = |r: &Value| (st(r, "gpu").to_string(), st(r, "system").to_string(), st(r, "machine").to_string());
    for r in rows {
        groups.entry(key(r)).or_default().0.push(r);
    }
    for r in failed {
        groups.entry(key(r)).or_default().1.push(r);
    }
    let mut h = head("Machines", CSP_STATIC, "machines.html");
    let _ = write!(h, "<header class=top><span class=\"tag mono\">{SECTION_NAME} · {}</span><h1>Machines</h1><p class=note>Every result from the same GPU in the same system, across models and engines. One user sending 2,048 tokens and receiving 256. Results are self-reported unless marked verified.</p>", plural(groups.len(), "machine"));
    if groups.len() > 1 {
        h.push_str("<ul class=fr>");
        for ((gpu, system, id), (ok, bad)) in &groups {
            let _ = write!(h, "<li><a class=btn href=\"#{}\" title=\"{}\">{} · {}</a></li>", esc(id), esc(system), esc(gpu), ok.len() + bad.len());
        }
        h.push_str("</ul>");
    }
    h.push_str("</header>");
    if groups.is_empty() {
        h.push_str("<p class=note>No results yet.</p>");
    }
    for ((gpu, system, id), (ok, bad)) in &mut groups {
        let _ = write!(h, "<section id=\"{}\"><h2>{}</h2><p class=note>{} · {}</p>", esc(id), esc(gpu), esc(system), plural(ok.len() + bad.len(), "result"));
        if !ok.is_empty() {
            ok.sort_by(by_speed);
            let max = tps(ok[0]).unwrap_or(0.0);
            h.push_str("<ol class=rows>");
            for (i, r) in ok.iter().enumerate() {
                h.push_str(&row(r, i, max, false));
            }
            h.push_str("</ol>");
        }
        if !bad.is_empty() {
            h.push_str("<h3>Could not run</h3><ul class=rows>");
            for r in bad.iter() {
                h.push_str(&fail_row(r, false));
            }
            h.push_str("</ul>");
        }
        // The newest run describes the machine as last measured.
        if let Some(last) = ok.iter().max_by_key(|r| st(r, "date")) {
            let _ = write!(h, "<div class=\"shell facts\"><div class=core><span class=\"mono lab\">As last measured · {}</span><dl>", esc(st(last, "date")));
            for (k, label) in [("system", "System"), ("bios", "BIOS"), ("os", "OS"), ("kernel", "Kernel"), ("cpu", "CPU"), ("memory", "Memory split"), ("mesa", "Mesa"), ("linux_firmware", "linux-firmware"), ("gpu_driver", "GPU driver and VBIOS")] {
                let _ = write!(h, "<dt>{label}</dt><dd>{}</dd>", last["facts"][k].as_str().map_or("–".into(), esc));
            }
            h.push_str("</dl></div></div>");
        }
        h.push_str("</section>");
    }
    h + "<footer><span>Grouped by GPU label and system model as reported by the machine. Two units of the same model share a section.</span><span class=mono>amd-ai-bench</span></footer></main></html>"
}

/// The compare view. Its content is built in the browser from the embedded rows.
pub fn compare(rows: &[Value]) -> String {
    let mut h = head("Compare", CSP_SCRIPT, "compare.html");
    let _ = write!(h, "<header class=top><span class=\"tag mono\">{SECTION_NAME} · Compare</span><h1>Compare</h1><p class=note>Two to four results of the same model, side by side. The address of this page keeps the selection, so it can be shared.</p></header><noscript><div class=card><p>This view needs JavaScript. The <a href=\"index.html\">board</a>, the <a href=\"machines.html\">machine pages</a> and every report work without it.</p></div></noscript>");
    h.push_str("<form id=pick class=\"card js\" aria-label=\"Choose results\"><label class=sel><span class=vh>Model</span><select id=pm name=model></select></label><p class=note id=ph>Pick two to four results.</p><div id=pl class=picks></div></form><div id=out class=js></div>");
    let _ = write!(h, "<footer><span>Letters mark the selected results. A is the brightest bar, D the faintest.</span><span class=mono>amd-ai-bench</span></footer></main><script type=\"application/json\" id=arena-data>{}</script><script>{JS_COMMON}{JS_COMPARE}</script></html>", script_json(&json!({ "rows": rows })));
    h
}

/// What every page of the site shares: colours, type, the navigation and the eyebrow tag.
const BASE: &str = r##"
*,*::before,*::after{box-sizing:border-box}
:root{--bg:#050505;--core:#0c0c0c;--ink:#f4f1ea;--mute:#8d8a83;--sig:#ffb224;--shell:rgb(255 255 255/.045);--ring:rgb(255 255 255/.07);--e:cubic-bezier(.32,.72,0,1);--m:clamp(16px,4vw,64px);--mono:"Martian Mono",ui-monospace,monospace;color-scheme:dark}
html{-webkit-text-size-adjust:100%;scroll-behavior:smooth;scroll-padding-top:96px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Sora,ui-sans-serif,system-ui,sans-serif;-webkit-font-smoothing:antialiased;overflow-x:clip}
body::before{content:"";position:fixed;inset:0;background:radial-gradient(60vw 50vh at 78% -8%,rgb(255 178 36/.16),transparent 70%),radial-gradient(50vw 50vh at 0% 100%,rgb(255 120 40/.07),transparent 70%);pointer-events:none}
a{color:inherit;text-underline-offset:3px;text-decoration-color:rgb(244 241 234/.35)}a:hover{text-decoration-color:currentColor}
:focus-visible{outline:2px solid var(--sig);outline-offset:3px}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.mono{font:500 11px/1.4 var(--mono);letter-spacing:.1em;text-transform:uppercase}
code{font:500 max(11px,.84em) var(--mono);background:rgb(255 255 255/.07);padding:2px 6px;border-radius:6px;overflow-wrap:anywhere}
.nav{position:fixed;z-index:10;top:22px;left:50%;transform:translateX(-50%);display:flex;gap:2px;align-items:center;padding:6px;border-radius:999px;background:rgb(20 20 20/.6);-webkit-backdrop-filter:blur(22px);backdrop-filter:blur(22px);box-shadow:inset 0 0 0 1px rgb(255 255 255/.08);max-width:calc(100vw - 16px)}
.nav a{display:inline-flex;align-items:center;min-height:36px;padding:0 14px;border-radius:999px;font-size:13px;color:var(--mute);white-space:nowrap;text-decoration:none;transition:color .4s var(--e),background .4s var(--e),transform .4s var(--e)}
.nav a:hover,.nav a[aria-current]{color:var(--ink);background:rgb(255 255 255/.07)}.nav a:active{transform:scale(.97)}
.nav .brand{display:inline-flex;align-items:center;gap:10px;font-weight:700;font-size:15px;color:var(--ink);letter-spacing:-.01em;padding:0 10px 0 16px}.nav .brand:hover,.nav .brand[aria-current]{background:none}.nav .sec{font:500 11px/1 var(--mono);letter-spacing:.1em;padding:6px 9px;border-radius:99px;background:rgb(255 178 36/.14);color:var(--sig)}
.nav .cta,.nav .cta:hover{background:var(--sig);color:#1a1200;font-weight:600}
.tag{align-self:flex-start;display:inline-block;padding:7px 14px;border-radius:999px;background:rgb(255 255 255/.06);color:var(--mute);animation:rise .9s var(--e) both}
@keyframes rise{from{opacity:0;transform:translateY(18px)}}@keyframes needle{from{opacity:0;transform:scaleY(0)}}
@media(max-width:767px){.nav a{padding:0 11px;font-size:12.5px;min-height:40px}.nav .brand{padding:0 6px 0 8px}.nav .brand:has(.sec) .lp,.nav .cta{display:none}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*,*::before,*::after{animation:none!important;transition:none!important}}
"##;

const CSS: &str = r##"
h1,h2,h3,p,ol,ul,dl,dd,fieldset{margin:0}ol,ul{padding:0;list-style:none}fieldset{border:0;padding:0;min-width:0}
button,select,input{font:inherit;color:inherit}[hidden]{display:none!important}html:not(.js) .js{display:none!important}
.gl{width:10px;height:10px;flex:none;fill:currentColor}.gl .h{fill:none;stroke:currentColor;stroke-width:1.4}
main{position:relative;max-width:1560px;margin:0 auto;padding:0 var(--m)}
h1{font-weight:300;font-size:clamp(30px,4.4vw,64px);letter-spacing:-.035em;line-height:1.08;max-width:20ch;margin-top:26px;overflow-wrap:anywhere;animation:rise .9s var(--e) .08s both}h1 b{font-weight:700;color:var(--sig)}
h2{font-weight:300;font-size:clamp(30px,4vw,56px);letter-spacing:-.035em;line-height:1.08;overflow-wrap:anywhere}
h3{font-weight:600;font-size:18px;letter-spacing:-.01em;margin:36px 0 14px}
.note{color:var(--mute);font-size:15px;max-width:68ch;margin-top:14px}h2+.note{margin-bottom:34px}
.hero{display:flex;flex-direction:column;padding:150px 0 40px}.tag .dt{white-space:nowrap}
.top{display:flex;flex-direction:column;padding:150px 0 0}.top .fr{margin-top:26px}
.dial{position:relative;margin-top:clamp(40px,8vh,90px);height:230px;animation:rise 1s var(--e) .18s both}
.ticks i{position:absolute;bottom:34px;width:1px;height:10px;background:rgb(255 255 255/.22)}.ticks i.big{height:22px;background:rgb(255 255 255/.5)}
.labs span{position:absolute;bottom:0;transform:translateX(-50%);color:var(--mute);font:500 11px/1.4 var(--mono);letter-spacing:.1em}
.n{position:absolute;bottom:34px;width:2px;background:linear-gradient(to top,rgb(244 241 234/.9),rgb(244 241 234/.15));transform-origin:bottom;animation:needle 1s var(--e) both;animation-delay:calc(var(--i)*24ms + .2s)}
.n.lead{width:3px;color:var(--sig);background:linear-gradient(to top,var(--sig),rgb(255 178 36/.2))}
.n svg{position:absolute;top:-14px;left:50%;width:11px;height:11px;transform:translateX(-50%)}
.n span{position:absolute;top:-36px;left:50%;transform:translateX(-50%);white-space:nowrap;font:600 12px var(--mono)}
.n.lead span{font:700 clamp(34px,5vw,72px)/1 Sora,sans-serif;top:auto;bottom:calc(100% + 22px);left:auto;right:-10px;transform:none;letter-spacing:-.05em}
section{padding-top:clamp(84px,13vh,160px)}
.bento{display:grid;grid-template-columns:repeat(12,1fr);gap:18px}.s12{grid-column:span 12}.s7{grid-column:span 7}.s5{grid-column:span 5}
.shell{padding:6px;border-radius:34px;background:var(--shell);box-shadow:inset 0 0 0 1px var(--ring);animation:rise .9s var(--e) both;animation-delay:calc(var(--i,0)*70ms)}
.core{height:100%;border-radius:28px;background:var(--core);box-shadow:inset 0 1px 1px rgb(255 255 255/.12);padding:clamp(22px,2.6vw,36px);display:flex;flex-direction:column;justify-content:space-between;gap:36px}
.lab{color:var(--mute);display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.big{font-weight:700;font-size:clamp(54px,7vw,112px);letter-spacing:-.05em;line-height:.9;font-variant-numeric:tabular-nums}.big.hot{color:var(--sig)}
.big small{font:500 13px var(--mono);letter-spacing:0;color:var(--mute);margin-left:10px;overflow-wrap:break-word}
.core p{color:var(--mute);max-width:44ch;font-size:15px;margin-top:14px}.core .lab+p{color:var(--ink);margin-top:10px}
.steps{counter-reset:s;display:grid;gap:26px}.steps li{counter-increment:s;display:grid;grid-template-columns:44px minmax(0,1fr);align-items:baseline;color:var(--mute);font-size:15px}.steps p{max-width:62ch}.steps code{white-space:nowrap}h2+.bento{margin-top:34px}.steps li::before{content:"0" counter(s);font:500 12px/1.9 var(--mono);color:var(--sig)}.steps b{color:var(--ink);font-weight:600}
.filters{display:grid;gap:10px;margin-bottom:26px}.fr{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.pill{position:relative;display:inline-flex}.pill input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:pointer}
.pill span,select,button,.btn{display:inline-flex;align-items:center;min-height:40px;padding:0 16px;border:0;border-radius:999px;font-size:13px;line-height:1.2;background:rgb(255 255 255/.06);color:var(--mute);text-decoration:none;cursor:pointer;transition:background .4s var(--e),color .4s var(--e),transform .4s var(--e)}
.pill:hover span,select:hover,button:hover,.btn:hover{color:var(--ink)}.pill:active span,button:active,.btn:active{transform:scale(.97)}
.pill input:checked+span{background:var(--ink);color:#0a0a0a;font-weight:600}.pill input:focus-visible+span{outline:2px solid var(--sig);outline-offset:3px}
.sel{position:relative;display:inline-flex;max-width:100%}select{-webkit-appearance:none;appearance:none;padding-right:38px;max-width:100%;text-overflow:ellipsis}
.sel::after{content:"";position:absolute;right:17px;top:50%;width:6px;height:6px;border-right:1.5px solid var(--mute);border-bottom:1.5px solid var(--mute);transform:translateY(-70%) rotate(45deg);pointer-events:none}
.count{font:500 11px var(--mono);color:var(--mute);margin-left:8px}
.rows{padding:6px;border-radius:34px;background:var(--shell);box-shadow:inset 0 0 0 1px var(--ring);display:grid;gap:4px}
.rows>li{display:grid;grid-template-columns:30px minmax(0,1.5fr) minmax(0,1.2fr) 124px minmax(0,.9fr) auto;gap:20px;align-items:center;padding:18px 24px;border-radius:22px;background:var(--core);animation:rise .8s var(--e) both;animation-delay:calc(var(--i,0)*28ms)}
.rows>li:first-child{border-top-left-radius:28px;border-top-right-radius:28px}.rows>li:last-child{border-bottom-left-radius:28px;border-bottom-right-radius:28px}
.rows.still>li{animation:none}
.rows>li.fail{grid-template-columns:minmax(0,1.5fr) minmax(0,1.5fr) auto}
.rk{font:500 12px var(--mono);color:var(--mute)}
.who b{display:block;font-weight:600;font-size:17px;letter-spacing:-.01em;overflow-wrap:anywhere}
.meta{display:flex;gap:7px;align-items:center;font:500 11px/1.5 var(--mono);color:var(--mute);margin-top:4px;overflow-wrap:anywhere}.meta a{color:var(--ink)}.m2{display:block}
.tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:9px}
.badge{display:inline-block;font:500 11px/1.3 var(--mono);padding:4px 9px;border-radius:99px;background:rgb(255 255 255/.07);color:var(--ink);white-space:nowrap;flex:none}
.badge.g::before{content:"✓ "}.badge.w,.badge.c,.badge.d{background:none;box-shadow:inset 0 0 0 1px rgb(244 241 234/.4)}.badge.w::before{content:"! "}.badge.d{color:var(--sig);box-shadow:inset 0 0 0 1px rgb(255 178 36/.5)}
.ln{height:6px;border-radius:99px;background:rgb(255 255 255/.06);overflow:hidden}.ln i{display:block;height:100%;border-radius:99px;background:rgb(244 241 234/.75);transform-origin:left;transition:transform .7s var(--e)}
.v{text-align:right}.vn{display:block;font-weight:700;font-size:28px;letter-spacing:-.04em;line-height:1;font-variant-numeric:tabular-nums}.vu{display:block;font:500 11px var(--mono);color:var(--mute);margin-top:7px}
.x{font:500 11px/1.75 var(--mono);color:var(--mute)}
.act{display:flex;flex-direction:column;align-items:flex-end;gap:5px;font:500 11px/1.5 var(--mono);color:var(--mute);white-space:nowrap}.act a{color:var(--ink)}
.pick{display:inline-flex;align-items:center;gap:8px;min-height:28px;cursor:pointer}.pick:has(:disabled){opacity:.35;cursor:default}
input[type=checkbox]{width:17px;height:17px;margin:0;flex:none;accent-color:var(--sig)}
li.lead .vn{color:var(--sig)}li.lead .ln i{background:var(--sig)}
.cmpbar{position:fixed;z-index:9;left:50%;bottom:20px;transform:translateX(-50%);display:flex;gap:6px;align-items:center;padding:6px 6px 6px 20px;border-radius:999px;font-size:13px;background:rgb(20 20 20/.72);-webkit-backdrop-filter:blur(22px);backdrop-filter:blur(22px);box-shadow:inset 0 0 0 1px rgb(255 255 255/.1);width:max-content;max-width:calc(100vw - 16px)}
.cmpbar span{margin-right:10px;min-width:0}.cmpbar .btn{background:var(--sig);color:#1a1200;font-weight:600}.btn[aria-disabled]{background:rgb(255 255 255/.06);color:var(--mute);font-weight:400;cursor:default}
.facts{margin-top:18px}.facts .core{gap:22px;justify-content:flex-start}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:10px 32px;font-size:14px}dt{font:500 11px/1.9 var(--mono);color:var(--mute)}dd{overflow-wrap:anywhere}
.card{margin:24px 6px 0;padding:clamp(20px,2.4vw,32px);border-radius:28px;background:var(--core);box-shadow:0 0 0 6px var(--shell),inset 0 1px 1px rgb(255 255 255/.12)}
.card h3{margin:0 0 6px}.card .sub,.sub{color:var(--mute);font-size:13px}.card .note{margin-top:14px;font-size:13px}
#out>.sub{margin-top:28px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:24px 30px;margin-top:24px}.grid .card{margin-top:0}
.picks{margin-top:10px}.picks label{display:flex;align-items:center;gap:12px;min-height:46px;padding:6px 0;font-size:14px;border-top:1px solid var(--ring);cursor:pointer}
.key li{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:7px 0;font-size:14px}.key i{width:22px;height:6px;border-radius:9px;flex:none}
.lt{display:inline-block;min-width:22px;text-align:center;border-radius:6px;background:rgb(255 255 255/.08);font:600 11px/22px var(--mono);flex:none}
.bars{margin-top:16px}.bg{margin-top:16px}.bg:first-child{margin-top:0}.bc{font:500 11px var(--mono);color:var(--mute);margin-bottom:6px}
.br{display:grid;grid-template-columns:22px minmax(0,1fr);gap:10px;align-items:center;min-height:20px}.bk{font:600 11px var(--mono);color:var(--mute)}.bk b{font-weight:600}
.bt{display:flex;align-items:center;gap:8px;min-width:0}.bar{display:block;flex:none;height:6px;min-width:2px;border-radius:99px}.bv{font:500 11px var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.o0{background:var(--ink)}.o1{background:rgb(244 241 234/.62)}.o2{background:rgb(244 241 234/.4)}.o3{background:rgb(244 241 234/.24)}
details{margin-top:18px}summary{display:inline-flex;align-items:center;min-height:36px;padding:0 14px;border-radius:999px;background:rgb(255 255 255/.06);color:var(--mute);font-size:13px;cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}details[open] summary{color:var(--ink)}
.wrap{overflow-x:auto;margin-top:12px}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid var(--ring);overflow-wrap:anywhere}th{font:500 11px/1.7 var(--mono);color:var(--mute)}
.n{text-align:right;font-variant-numeric:tabular-nums}tr.diff th,tr.diff td{background:rgb(255 178 36/.07)}th .badge{margin-left:6px;padding:3px 7px}
footer{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap;padding:90px 0 110px;color:var(--mute);font-size:13px}
@media(max-width:1100px){.rows>li{grid-template-columns:minmax(0,1fr) auto;gap:10px 16px;padding:16px 18px}.rk{display:none}.who{grid-column:1;grid-row:1}.v{grid-column:2;grid-row:1}.ln{grid-column:1/3;grid-row:2}.x{grid-column:1/3;grid-row:3}.act{grid-column:1/3;grid-row:4;flex-direction:row;align-items:center;gap:16px;flex-wrap:wrap}
.rows>li.fail{grid-template-columns:minmax(0,1fr)}.rows>li.fail>*{grid-column:1;grid-row:auto}}
@media(max-width:767px){.hero{padding:110px 0 30px}.top{padding-top:110px}.dial{height:190px}.n span{display:none}.n.lead span{display:block}.labs span:nth-child(even){display:none}
.bento{grid-template-columns:minmax(0,1fr);gap:14px}.bento>*{grid-column:auto}dl{grid-template-columns:minmax(0,1fr);gap:2px}dd{margin-bottom:12px}
.wrap table,.wrap tr,.wrap th,.wrap td{display:block}.wrap tr:first-child{display:none}.wrap tr{padding:10px 0;border-bottom:1px solid var(--ring)}.wrap th,.wrap td{border:0;padding:2px 0;text-align:left}.wrap td{display:flex;gap:12px}.wrap td::before{content:attr(data-l);font:600 11px/1.7 var(--mono);color:var(--mute);min-width:16px}
.cmpbar{border-radius:26px;flex-wrap:wrap;justify-content:flex-end;padding:10px}.cmpbar span{flex-basis:100%;margin:0 6px 4px}}
@media(max-width:560px){.tag .dt{display:none}}
"##;

/// The landing page: a large statement and one card for each section.
const LANDING: &str = r##"
.home{display:flex;flex-direction:column;padding:clamp(140px,20vh,220px) 0 0}
.home h1{font-size:clamp(42px,7.4vw,116px);max-width:13ch;letter-spacing:-.05em;line-height:.98}
.lede{color:var(--mute);font-size:clamp(16px,1.35vw,19px);max-width:54ch;margin-top:30px;animation:rise .9s var(--e) .16s both}
.secs{padding-top:clamp(72px,11vh,130px)}
.sx{display:block;color:inherit;text-decoration:none;transition:transform .8s var(--e)}.sx:hover{transform:translateY(-4px)}.sx:active{transform:scale(.99)}
.sx .core{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:44px 56px;padding:clamp(24px,3.4vw,52px)}
.sh,.sx .dial,.st{grid-column:1/-1}.sh{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.sb h2{font-weight:700;font-size:clamp(64px,10vw,160px);letter-spacing:-.06em;line-height:.85}
.sx .core .sb p{color:var(--mute);font-size:16px;max-width:46ch;margin-top:22px}
.sf{align-self:end;justify-self:end;text-align:right}.sx .core .sf p{margin:14px 0 0 auto;max-width:34ch}
.sx .dial{margin-top:0;height:190px}.sx .n.lead span{display:none}
.st{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;padding-top:24px;box-shadow:inset 0 1px 0 var(--ring)}.st .mono{color:var(--mute)}
.go{display:inline-flex;align-items:center;gap:14px;min-height:50px;padding:6px 6px 6px 24px;border-radius:999px;background:var(--sig);color:#1a1200;font-weight:600;font-size:14px;transition:transform .5s var(--e)}
.go i{display:grid;place-items:center;width:38px;height:38px;border-radius:50%;background:rgb(26 18 0/.12);transition:transform .7s var(--e)}
.go svg{width:12px;height:12px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
.sx:hover .go i{transform:translate(2px,-2px) scale(1.06)}.sx:active .go{transform:scale(.98)}
.secs+.note{margin-top:30px}.nw{white-space:nowrap}
@media(max-width:560px){.st .dt{display:none}}
@media(max-width:767px){.home{padding-top:120px}.sx .core{grid-template-columns:minmax(0,1fr);gap:30px}.sf{justify-self:start;text-align:left}.sx .core .sf p{margin-left:0}.sx .dial{height:170px}.go{width:100%;justify-content:space-between}}
"##;

/// A run's report as published on the site: the report's own layout, in the site's colours and
/// type. Channels are told apart by lightness and named in each legend.
const REPORT_SKIN: &str = r##"
:root{--page:#050505;--surface:#0c0c0c;--ink:#f4f1ea;--ink2:#8d8a83;--rule:rgb(255 255 255/.08);--s-rocm:#f4f1ea;--s-vulkan:#8d8a83;--warn:#ffb224;--crit:#ffb224;--good:#f4f1ea}
main{position:relative;max-width:1180px;padding:150px var(--m) 110px}
h1{font-weight:300;font-size:clamp(30px,4.4vw,60px);letter-spacing:-.035em;line-height:1.08;margin:26px 0 14px;animation:rise .9s var(--e) .08s both}
h2{font-weight:300;font-size:clamp(26px,3vw,40px);letter-spacing:-.03em;line-height:1.12;margin:clamp(72px,10vh,120px) 0 14px}
h3{font-weight:600;font-size:15px;letter-spacing:-.01em;margin:0 0 4px}
.sub{color:var(--ink2);font-size:14px;max-width:80ch}h2+.sub{margin-bottom:10px}
.card{border:0;border-radius:28px;padding:clamp(18px,2.4vw,30px);margin:24px 6px;box-shadow:0 0 0 6px var(--shell),inset 0 1px 1px rgb(255 255 255/.12)}
.tiles{gap:18px;margin-top:40px}.tiles .card,.grid .card{margin:6px}.grid{gap:18px 24px}
.tile span{font-size:13px}.tile>span:first-child{font:500 11px/1.6 var(--mono);letter-spacing:.06em}
.tile b{font-weight:700;font-size:clamp(36px,3.6vw,52px);letter-spacing:-.045em;line-height:1;margin:12px 0 10px}.tile b small{font:500 12px var(--mono)!important;letter-spacing:0;color:var(--ink2);margin-left:4px}
th{font:500 11px/1.6 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--ink2);padding:0 14px 10px 0;vertical-align:bottom}
td{padding:9px 14px 9px 0;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid var(--rule)}
svg text{font-family:var(--mono);font-size:11px}
.legend{font:500 11px/1.6 var(--mono);letter-spacing:.04em;flex-wrap:wrap}.legend i{width:16px;height:6px;border-radius:9px;vertical-align:middle}
details{margin-top:16px}summary{display:inline-flex;align-items:center;min-height:34px;padding:0 14px;border-radius:999px;background:rgb(255 255 255/.06);list-style:none}summary::-webkit-details-marker{display:none}details[open] summary{color:var(--ink)}
.badge{font:500 11px/1.4 var(--mono);border:0;background:rgb(255 255 255/.07);padding:4px 9px;white-space:normal}
footer{margin-top:100px}
@media(max-width:767px){main{padding-top:110px}}
"##;

const JS_COMMON: &str = r##"'use strict';
var d=document;
function q(e,s){return Array.prototype.slice.call(e.querySelectorAll(s))}
function el(t,c,x){var e=d.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}
function clear(e){while(e.firstChild)e.removeChild(e.firstChild)}
function fmt(v){return v>=100?v.toFixed(0):v>=10?v.toFixed(1):v.toFixed(2)}
function bname(b){var N={rocm:'ROCm',vulkan:'Vulkan',cpu:'CPU',npu:'NPU',native:'Native'};if(N[b]&&b!=='cpu'&&b!=='npu'&&b!=='native')return 'llama.cpp · '+N[b];var i=(b||'').lastIndexOf('-'),c=i>0?N[b.slice(i+1)]:null;return c?b.slice(0,i)+' · '+c:(b||'?')}
function barRow(key,sub,cls,v,max,title){
var r=el('div','br'),k=el('span','bk'),t=el('span','bt');r.title=title;k.appendChild(el('b',null,key));
if(sub){k.appendChild(d.createTextNode(' '));k.appendChild(el('span','sub',sub))}
if(v!=null&&max>0){var i=el('i','bar '+cls);i.style.width='calc((100% - 64px)*'+Math.min(1,Math.max(0,v/max)).toFixed(4)+')';t.appendChild(i);t.appendChild(el('span','bv',fmt(v)))}
else t.appendChild(el('span','bv','–'));
r.appendChild(k);r.appendChild(t);return r}
"##;

const JS_INDEX: &str = r##"(function(){
var f=d.getElementById('f'),list=d.getElementById('rows');if(!f||!list)return;
d.documentElement.classList.add('js');
var items=q(list,'li'),count=d.getElementById('count'),empty=d.getElementById('empty'),cmp=d.getElementById('cmp'),cmpt=d.getElementById('cmpt'),go=d.getElementById('cmpgo'),boxes=q(d,'input.pk'),E=f.elements;
var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches||!list.animate;
var M={tps:{dir:-1,u:'tokens/s'},ttft:{dir:1,u:'s to first word'},peak:{dir:-1,u:'tokens/s in total'}};
var KEYS=['model','backend','gpu','sort'];
function at(e,k){return e.getAttribute('data-'+k)||''}
function nm(e,k){var v=parseFloat(at(e,k));return isFinite(v)?v:null}
function apply(move){
var model=E.model.value,backend=E.backend.value,gpu=E.gpu.value,sort=E.sort.value,key=M[sort]?sort:'tps',m=M[key],vis=[],max=0,was=null;
if(move&&!still){list.classList.add('still');was=items.map(function(e){return e.hidden?null:e.getBoundingClientRect()})}
items.forEach(function(e){var ok=(!model||at(e,'model')===model)&&(!backend||at(e,'backend')===backend)&&(!gpu||at(e,'gpu')===gpu)&&(!E.verified.checked||at(e,'verified')==='1');e.hidden=!ok;if(ok)vis.push(e)});
vis.sort(function(a,b){
if(sort==='date'){var x=at(a,'date'),y=at(b,'date');if(x!==y)return x<y?1:-1}
else{var p=nm(a,key),r=nm(b,key);if(p!==r){if(p==null)return 1;if(r==null)return -1;return(p-r)*m.dir}}
return(nm(b,'tps')||0)-(nm(a,'tps')||0)});
vis.forEach(function(e){var v=nm(e,key);if(v!=null)max=Math.max(max,v)});
vis.forEach(function(e,i){var v=nm(e,key);list.appendChild(e);
e.querySelector('.rk').textContent=(i<9?'0':'')+(i+1);e.querySelector('.vn').textContent=v==null?'–':fmt(v);e.querySelector('.vu').textContent=m.u;
e.querySelector('.ln i').style.transform='scaleX('+(v!=null&&max>0?(v/max).toFixed(4):'0')+')';
if(i===0)e.classList.add('lead');else e.classList.remove('lead')});
empty.hidden=vis.length>0;
count.textContent=vis.length===items.length?'':vis.length+' of '+items.length+' shown';
if(was){var H=window.innerHeight;items.forEach(function(e,i){if(e.hidden)return;var b=e.getBoundingClientRect(),o=was[i];
if((b.bottom<0||b.top>H)&&(!o||o.bottom<0||o.top>H))return;
var dy=o?o.top-b.top:16;if(o&&!dy)return;
e.animate([{transform:'translateY('+dy+'px)',opacity:o?1:0},{transform:'none',opacity:1}],{duration:520,easing:'cubic-bezier(.32,.72,0,1)'})})}
}
function set(k,v){var c=E[k],i;if(c.options){for(i=0;i<c.options.length;i++)if(c.options[i].value===v)c.selectedIndex=i}else q(f,'input[name="'+k+'"]').forEach(function(r){if(r.value===v)r.checked=true})}
function save(){
var p=[];KEYS.forEach(function(k){var v=E[k].value;if(v&&!(k==='sort'&&v==='tps'))p.push(k+'='+encodeURIComponent(v))});
if(E.verified.checked)p.push('verified=1');
try{history.replaceState(null,'',p.length?'#'+p.join('&'):location.pathname+location.search)}catch(e){}
}
function load(){
var h=location.hash.slice(1);if(h.indexOf('=')<0)return;
h.split('&').forEach(function(kv){var i=kv.indexOf('='),k=kv.slice(0,i),v;try{v=decodeURIComponent(kv.slice(i+1))}catch(e){return}
if(k==='verified')E.verified.checked=v==='1';else if(KEYS.indexOf(k)>=0)set(k,v)});
}
function picked(){
var on=boxes.filter(function(b){return b.checked}),model=on.length?on[0].getAttribute('data-model'):null;
boxes.forEach(function(b){b.disabled=!b.checked&&(on.length>=4||(model!==null&&b.getAttribute('data-model')!==model))});
cmp.hidden=!on.length;
cmpt.textContent=on.length+' selected'+(on.length<2?'. Pick two to four of the same model.':' · '+model);
if(on.length>=2){go.setAttribute('href','compare.html#r='+on.map(function(b){return encodeURIComponent(b.value)}).join(','));go.removeAttribute('aria-disabled')}
else{go.removeAttribute('href');go.setAttribute('aria-disabled','true')}
}
f.addEventListener('submit',function(e){e.preventDefault()});
f.addEventListener('change',function(){apply(true);save()});
d.getElementById('reset').addEventListener('click',function(){f.reset();apply(true);save()});
d.getElementById('cmpx').addEventListener('click',function(){boxes.forEach(function(b){b.checked=false});picked()});
boxes.forEach(function(b){b.addEventListener('change',picked)});
window.addEventListener('hashchange',function(){if(location.hash.indexOf('=')>=0){f.reset();load();apply(true)}});
load();apply(false);picked();
})();"##;

const JS_COMPARE: &str = r##"(function(){
var src=d.getElementById('arena-data'),out=d.getElementById('out'),pm=d.getElementById('pm'),pl=d.getElementById('pl'),ph=d.getElementById('ph');if(!src||!out)return;
var rows=[];try{rows=JSON.parse(src.textContent).rows||[]}catch(e){}
d.documentElement.classList.add('js');
var byId=Object.create(null),models=[],sel=[],L=['A','B','C','D'];
rows.forEach(function(r){if(typeof r.id==='string'){byId[r.id]=r;if(models.indexOf(r.model)<0)models.push(r.model)}});
models.sort();
var FACTS=[['backend','Backend'],['score','Score'],['efficiency','Efficiency'],['date','Date'],['status','Status'],['system','System'],['bios','BIOS'],['os','OS'],['kernel','Kernel'],['cpu','CPU'],['power','CPU power policy'],['memory','Memory split'],['mesa','Mesa'],['linux_firmware','linux-firmware'],['gpu_driver','GPU driver and VBIOS'],['engine','Engine'],['preset','Preset'],['placement','Placement'],['layers','Layers on GPU'],['model_buffers','Model buffers'],['peak_vram','Peak VRAM'],['least_free_ram','Least free RAM'],['caveats','Disabled or on CPU'],['digest','Cell digest']];
function name(r){return[r.gpu,r.system,bname(r.backend),r.date].filter(Boolean).join(' · ')}
function fact(r,k){
if(k==='backend')return bname(r.backend);if(k==='date')return r.date||'–';if(k==='status')return (r.verified?'verified':r.reproducible?'reproducible':'self-reported')+(r.review?' · needs review':'');
var v=r.facts&&r.facts[k];return v==null||v===''?'–':String(v)}
function parse(){
var m=/(?:^|&)r=([^&]*)/.exec(location.hash.slice(1)),ids=[],got=[];
if(m){try{ids=decodeURIComponent(m[1]).split(',')}catch(e){}}
ids.forEach(function(id){var r=byId[id];if(r&&got.indexOf(r)<0&&got.length<4&&(!got.length||r.model===got[0].model))got.push(r)});
return got}
function save(){try{history.replaceState(null,'',sel.length?'#r='+sel.map(function(r){return encodeURIComponent(r.id)}).join(','):location.pathname+location.search)}catch(e){}}
function shade(i){return 'o'+i}
function picker(){
clear(pl);
rows.filter(function(r){return r.model===pm.value}).sort(speed).forEach(function(r){
var lab=el('label'),box=el('input');box.type='checkbox';box.checked=sel.indexOf(r)>=0;box.disabled=!box.checked&&sel.length>=4;
box.addEventListener('change',function(){if(box.checked){if(sel.length<4)sel.push(r)}else sel=sel.filter(function(x){return x!==r});save();picker();render()});
lab.appendChild(box);lab.appendChild(el('span',null,name(r)+' · '+(typeof r.tokens_per_second==='number'?fmt(r.tokens_per_second)+' tokens/s':'–')+(r.verified?' · verified':'')));pl.appendChild(lab)});
ph.textContent=sel.length+' of 4 selected. Pick two to four results.';
}
function table(head,body,marks){
var w=el('div','wrap'),t=el('table'),tr=el('tr');head.forEach(function(h,i){tr.appendChild(el('th',i&&!marks?'n':null,h))});t.appendChild(tr);
body.forEach(function(row,ri){var tr=el('tr',marks&&marks[ri]?'diff':null);row.forEach(function(c,i){var e;if(i===0){e=el('th',null,c);e.scope='row';if(marks&&marks[ri]){e.appendChild(d.createTextNode(' '));e.appendChild(el('span','badge d','differs'))}}else{e=el('td',marks?null:'n',c);e.setAttribute('data-l',head[i])}tr.appendChild(e)});t.appendChild(tr)});
w.appendChild(t);return w}
function chart(title,note,unit,cats,get){
var card=el('div','card chart'),box=el('div','bars'),max=0,vals=cats.map(function(c){return sel.map(function(r){var v=get(r,c.k);return typeof v==='number'&&isFinite(v)?v:null})});
vals.forEach(function(a){a.forEach(function(v){if(v!=null)max=Math.max(max,v)})});
card.appendChild(el('h3',null,title));card.appendChild(el('p','sub',note));
if(!(max>0)){card.appendChild(el('p','sub','No measurement in the selected results.'));return card}
cats.forEach(function(c,ci){var g=el('div','bg');g.appendChild(el('div','bc',c.label));
sel.forEach(function(r,i){var v=vals[ci][i];g.appendChild(barRow(L[i],'',shade(i),v,max,L[i]+' · '+name(r)+', '+c.label+': '+(v==null?'no measurement':fmt(v)+' '+unit)))});box.appendChild(g)});
card.appendChild(box);
var det=el('details');det.appendChild(el('summary',null,'Table'));
det.appendChild(table(['Request'].concat(sel.map(function(r,i){return L[i]})),cats.map(function(c,ci){return[c.label].concat(vals[ci].map(function(v){return v==null?'–':fmt(v)}))})));
card.appendChild(det);return card}
function keys(field,cmpf){var k=[];sel.forEach(function(r){Object.keys(r[field]||{}).forEach(function(x){if(k.indexOf(x)<0)k.push(x)})});return k.sort(cmpf)}
function render(){
clear(out);
if(sel.length<2){out.appendChild(el('p','sub',sel.length?'One result selected. Pick at least one more of the same model.':'Nothing selected yet. Pick results above, or tick rows on the leaderboard.'));return}
var card=el('div','card'),ul=el('ul','key');card.appendChild(el('h3',null,sel[0].model));
sel.forEach(function(r,i){var li=el('li'),sw=el('i',shade(i));li.appendChild(el('span','lt',L[i]));li.appendChild(sw);li.appendChild(el('span',null,name(r)));
if(r.verified)li.appendChild(el('span','badge g','verified'));
if(/^runs\/[A-Za-z0-9-]+\.html$/.test(r.page||'')){var a=el('a',null,'full report');a.href=r.page;li.appendChild(a)}ul.appendChild(li)});
card.appendChild(ul);out.appendChild(card);
var tiers=keys('tiers',function(a,b){var x=a.split('/').map(Number),y=b.split('/').map(Number);return(x[0]-y[0])||(x[1]-y[1])}).map(function(k){var p=k.split('/');return{k:k,label:p[0]+' in / '+(p[1]||'?')+' out'}});
var levels=keys('concurrency',function(a,b){return Number(a)-Number(b)}).map(function(k){return{k:k,label:k+(k==='1'?' client':' clients')}});
var grid=el('div','grid');
grid.appendChild(chart('Generation speed','Tokens per second after the first token, one user, by request size in tokens. Higher is better.','tokens/s',tiers,function(r,k){return r.tiers&&r.tiers[k]&&r.tiers[k].tokens_per_second}));
grid.appendChild(chart('Wait for the first token','Seconds from sending the request, one user, by request size in tokens. Lower is better.','s',tiers,function(r,k){return r.tiers&&r.tiers[k]&&r.tiers[k].first_token_seconds}));
if(levels.length){
grid.appendChild(chart('Total output with several users','Tokens per second summed over all clients, each sending 2,048 in / 256 out. Higher is better.','tokens/s',levels,function(r,k){return r.concurrency&&r.concurrency[k]&&r.concurrency[k].total_tokens_per_second}));
grid.appendChild(chart('Speed each user sees','Median tokens per second per client. Higher is better.','tokens/s',levels,function(r,k){return r.concurrency&&r.concurrency[k]&&r.concurrency[k].per_user_tokens_per_second}))}
out.appendChild(grid);
var body=[],marks=[],n=0;
FACTS.forEach(function(f){var v=sel.map(function(r){return fact(r,f[0])}),diff=v.some(function(x){return x!==v[0]});if(v.every(function(x){return x==='–'}))return;body.push([f[1]].concat(v));marks.push(diff);if(diff)n++});
var fc=el('div','card');fc.appendChild(el('h3',null,'Configuration'));fc.appendChild(el('p','sub',n?n+' of '+body.length+' rows differ. They are marked.':'The selected results report the same configuration.'));
fc.appendChild(table([''].concat(sel.map(function(r,i){return L[i]})),body,marks));out.appendChild(fc);
}
function speed(a,b){return(b.tokens_per_second||0)-(a.tokens_per_second||0)}
function busiest(){var n=Object.create(null),best=null;rows.slice().sort(speed).forEach(function(r){n[r.model]=(n[r.model]||0)+1});
rows.slice().sort(speed).forEach(function(r){if(best===null||n[r.model]>n[best])best=r.model});return best}
function start(){
sel=parse();
clear(pm);models.forEach(function(m){var o=el('option',null,m);o.value=m;pm.appendChild(o)});
if(sel.length)pm.value=sel[0].model;
else if(models.length){
// Nothing chosen in the address: open on the model with the most results, its two fastest side by side.
pm.value=busiest();var two=rows.filter(function(r){return r.model===pm.value}).sort(speed).slice(0,2);if(two.length===2)sel=two}
picker();render();
}
pm.addEventListener('change',function(){sel=[];save();picker();render()});
d.getElementById('pick').addEventListener('submit',function(e){e.preventDefault()});
window.addEventListener('hashchange',start);
start();
})();"##;
