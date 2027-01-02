//! Arena pages: leaderboard, machines and compare view, built from the rows `arena::build` collects.
//!
//! Submissions are untrusted. Text from them is HTML-escaped in markup, and the compare page gets
//! its data as JSON in a non-executing script block with `<`, `>` and `&` written as \u escapes.
//! The scripts build DOM nodes with `textContent`; they never parse data as HTML.
//!
//! The pages wear Lapla SI's house style, as lapla.si does: white paper, ink, one red accent,
//! Schibsted Grotesk and IBM Plex Mono, square corners, faint twelve columns behind the page and
//! sections that open on an ink rule. A channel (ROCm, Vulkan, NPU, CPU) is told apart by the shape
//! of its mark, never by hue, and its name is always written next to the mark. Every page reads
//! without scripts; they add filtering, sorting and the compare view.

use crate::{registry, report};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Files the pages load, written next to them. Both fonts are under the SIL Open Font License.
pub const FILES: &[(&str, &[u8])] = &[
    ("fonts/schibsted-grotesk.woff2", include_bytes!("../data/fonts/schibsted-grotesk.woff2")),
    ("fonts/ibm-plex-mono-400.woff2", include_bytes!("../data/fonts/ibm-plex-mono-400.woff2")),
    ("fonts/ibm-plex-mono-500.woff2", include_bytes!("../data/fonts/ibm-plex-mono-500.woff2")),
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

/// What a result in the tuned column changed from the fixed configuration.
fn tuned(r: &Value) -> String {
    r["tuning"].as_array().into_iter().flatten().filter_map(|t| t.as_str()).map(|t| format!("<span class=\"badge t\">{}</span>", esc(t))).collect()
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

/// The Lapla SI wordmark, LΔPLΔ SI, drawn as lapla.si draws it (its src/logo.mjs is the source).
const LOGO: &str = "<path fill=\"currentColor\" d=\"M0 0h16v100h-16ZM0 84h68v16h-68ZM84 -7L130 100L38 100ZM62.29 84L105.71 84L84 33.51ZM143 0h16v100h-16ZM143 0H174A29 29 0 0 1 174 58H143ZM159 16V42H174A13 13 0 0 0 174 16ZM219 0h16v100h-16ZM219 84h68v16h-68ZM303 -7L349 100L257 100ZM281.29 84L324.71 84L303 33.51Z\"/><path fill=\"none\" stroke=\"currentColor\" stroke-width=\"16\" d=\"M451 8H418A21 21 0 0 0 418 50H422A21 21 0 0 1 422 92H389\"/><path fill=\"currentColor\" d=\"M465 0h16v100h-16Z\"/>";

fn logo(class: &str, height: f64) -> String {
    format!("<svg class={class} viewBox=\"0 -7 481 107\" width=\"{:.1}\" height=\"{height}\" aria-hidden=true>{LOGO}</svg>", height * 481.0 / 107.0)
}

const ARROW: &str = "<svg viewBox=\"0 0 16 16\" width=12 height=12 fill=none stroke=currentColor stroke-width=1.3 stroke-linecap=round stroke-linejoin=round aria-hidden=true><path d=\"M4.5 11.5l7-7M6 4.5h5.5V10\"/></svg>";

/// The twelve columns drawn faintly behind every page.
const COLS: &str = "<div class=cols aria-hidden=true><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>";

/// The two fonts, for a page whose path to the board's folder is `up`.
fn faces(up: &str) -> String {
    format!(
        "@font-face{{font-family:\"Schibsted Grotesk\";src:url({up}fonts/schibsted-grotesk.woff2) format(\"woff2\");font-weight:400 900;font-display:swap}}@font-face{{font-family:\"IBM Plex Mono\";src:url({up}fonts/ibm-plex-mono-400.woff2) format(\"woff2\");font-weight:400;font-display:swap}}@font-face{{font-family:\"IBM Plex Mono\";src:url({up}fonts/ibm-plex-mono-500.woff2) format(\"woff2\");font-weight:500;font-display:swap}}"
    )
}

/// The header of the board's pages. `up` leads from the page to the board's folder: empty on
/// the board's own pages, `../` on a report. The name leads to the landing page.
fn nav(up: &str, current: &str) -> String {
    let mut h = format!("{COLS}<header class=hd><a class=brand href=\"{up}../index.html\" aria-label=\"{SITE_NAME}: all sections\">{}<span>Arena</span></a><nav class=hd-nav aria-label=\"{SECTION_NAME}\"><span class=hd-sec>{SECTION_NAME}</span>", logo("logo", 21.0));
    for (href, name) in [("index.html", "Board"), ("machines.html", "Machines"), ("compare.html", "Compare"), ("interference/", "Lab")] {
        let _ = write!(h, "<a href=\"{up}{href}\"{}>{name}</a>", if href == current { " aria-current=page" } else { "" });
    }
    let _ = write!(h, "</nav><div class=hd-end><a class=hd-cta href=\"{up}index.html#add\">Add a result {ARROW}</a></div></header>");
    h
}

/// The foot of every page: the lab's name across the measure, then a title block.
fn footer(note: &str, data: &str) -> String {
    format!(
        "<footer class=ft><a class=\"ft-sig rv\" href=\"https://lapla.si/\" aria-label=\"Lapla SI\">{}</a><div class=\"ft-tb rv\"><p>© 2026 Lapla SI</p><p>{note}</p><p>Measured with amd-ai-bench</p><p><a href=\"{data}\">data.json</a></p></div><p class=ft-legal>{}</p></footer>",
        logo("ft-logo", 120.0),
        crate::report::INDEPENDENT
    )
}

fn head(title: &str, csp: &str, current: &str) -> String {
    format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\"><meta name=viewport content=\"width=device-width,initial-scale=1\"><meta name=color-scheme content=light><title>{}</title>{}<style>{}{BASE}{CSS}</style>{}<main>",
        esc(&if current == "index.html" { format!("{SECTION_NAME} · {SITE_NAME}") } else { format!("{title} · {SECTION_NAME} · {SITE_NAME}") }),
        if csp == CSP_SCRIPT { MOTION_READY } else { "" },
        faces(""),
        nav("", current),
    )
}

/// Marks a page that runs scripts as ready for motion before it first paints: only then do blocks
/// below the fold wait to rise into place. Pages without scripts show everything at once.
const MOTION_READY: &str = "<script>document.documentElement.classList.add('motion-ready')</script>";

/// A report page as published on the site: dressed like the board, no scripts can run on it, and
/// it links back.
pub fn report_page(html: &str) -> String {
    let mut page = html
        .replacen("<meta charset=utf-8>", &format!("<meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP_REPORT}\"><meta name=color-scheme content=light>"), 1)
        .replacen("</style>", &format!("</style><style>{}{BASE}{REPORT_SKIN}</style>", faces("../")), 1)
        .replacen("<main>", &format!("{}<main><p class=eyebrow>{SECTION_NAME} · full report of one run</p>", nav("../", "")), 1)
        .replacen(" · amd-ai-bench</title>", &format!(" · {SECTION_NAME} · {SITE_NAME}</title>"), 1);
    if let Some(at) = page.rfind("</main>") {
        page.insert_str(at, &footer("The full report of one run, as the tool wrote it.", "../data.json"));
    }
    page
}

/// The page at an address the board had before it moved: it sends the reader to `to`, keeping
/// what follows `#`, which holds a selection on the compare view and the board.
pub fn moved(to: &str) -> String {
    let to = esc(to);
    format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\"><meta name=robots content=noindex><meta http-equiv=refresh content=\"0; url={to}\"><link rel=canonical href=\"{to}\"><title>Moved · {SITE_NAME}</title><script>location.replace(\"{to}\"+location.hash)</script><p>This page is now at <a href=\"{to}\">{to}</a>.</p></html>"
    )
}

/// The top of the site: what it is, and one entry for each section with its fastest result.
pub fn landing(rows: &[Value]) -> String {
    // The fastest result and the dial speak for the fixed configuration, as the board's headline does.
    let mut sorted: Vec<&Value> = rows.iter().filter(|r| st(r, "column") != "tuned").collect();
    sorted.sort_by(by_speed);
    let machines = {
        let mut v: Vec<&str> = rows.iter().map(|r| st(r, "machine")).collect();
        v.sort();
        v.dedup();
        v.len()
    };
    let up = format!("{SECTION}/");
    let mut h = format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP_SCRIPT}\"><meta name=viewport content=\"width=device-width,initial-scale=1\"><meta name=color-scheme content=light><meta name=description content=\"Independent measurements of local AI on real machines: speed, waiting time and power, each linked to the run behind it.\"><title>{SITE_NAME}</title>{MOTION_READY}<style>{}{BASE}{CSS}{LANDING}</style>\
{COLS}<header class=hd><a class=brand href=\"index.html\" aria-label=\"{SITE_NAME}\" aria-current=page>{}<span>Arena</span></a><nav class=hd-nav aria-label=\"Sections\"><a href=\"{up}index.html\">{SECTION_NAME}</a></nav><div class=hd-end><a class=hd-cta href=\"https://lapla.si/\">lapla.si {ARROW}</a></div></header><main>\
<section class=home><p class=eyebrow>{SITE_NAME}</p><h1 class=poster>Local AI, measured where it runs<span class=stop>.</span></h1><div class=home-t><p class=rule>Independent measurements. Every number links to the run that produced it.</p><p class=lede>Speed, waiting time and power from real machines, one family of hardware to a section. Each run records the machine, its drivers, the engine and every request.</p></div></section>\
<section class=secs aria-label=\"Sections\"><h2 class=\"lbl rv\">Sections</h2><a class=\"item rv\" href=\"{up}index.html\"><span class=item-n>01</span><h3 class=item-h>{SECTION_NAME}</h3><p class=item-t>llama.cpp on ROCm and Vulkan, plus the engines that owners run themselves, on Radeon graphics and Ryzen AI processors.</p>",
        faces(&up),
        logo("logo", 21.0),
    );
    let latest = rows.iter().map(|r| st(r, "date")).max().filter(|d| !d.is_empty()).map(|d| format!("<span class=dt>latest {}</span>", esc(d))).unwrap_or_default();
    let _ = write!(h, "<p class=item-meta><span>{}</span><span>{}</span>{latest}</p>", plural(rows.len(), "result"), plural(machines, "machine"));
    match sorted.first().filter(|r| tps(r).is_some()) {
        Some(top) => {
            let _ = write!(
                h,
                "<div class=item-key><div class=fig>{}<small>tokens/s</small></div><span>The fastest so far: {} with <span class=nw>{}</span>, one user.</span></div><span class=item-go>Open the board<i>{ARROW}</i></span><div class=item-dial>{}</div>",
                figure(&tps(top).map_or("–".into(), fmt)),
                esc(st(top, "gpu")),
                esc(st(top, "model")),
                dial(&sorted)
            );
        }
        None => {
            let _ = write!(h, "<div class=item-key><span>No results yet.</span></div><span class=item-go>Open the board<i>{ARROW}</i></span>");
        }
    }
    let _ = write!(
        h,
        "</a></section><p class=note>Not affiliated with AMD or with any other company named here. Results are self-reported unless marked verified.</p>{}</main>\
<script>(function(){{var h=location.hash;if(h.indexOf('=')>0||h==='#add'||h==='#board')location.replace('{up}index.html'+h)}})();{JS_REVEAL}</script></html>",
        footer(&format!("{SITE_NAME} is run by Lapla SI."), &format!("{up}data.json")),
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
            " data-id=\"{}\" data-col=\"{}\" data-model=\"{}\" data-gpu=\"{}\" data-backend=\"{}\" data-date=\"{}\" data-verified=\"{}\" data-tps=\"{}\" data-ttft=\"{}\" data-peak=\"{}\"",
            s("id"),
            if st(r, "column") == "tuned" { "tuned" } else { "fixed" },
            s("model"),
            s("gpu"),
            s("backend"),
            s("date"),
            if r["verified"] == true { 1 } else { 0 },
            f("tokens_per_second"),
            f("first_token_seconds"),
            f("peak_total_tokens_per_second"),
        );
    }
    let _ = write!(h, " class=\"rv{}\" style=\"--i:{}\"><span class=rk>{:02}</span><div class=who><b>{}</b><span class=meta>{}{bname}</span>", if board && i == 0 { " lead" } else { "" }, i.min(12), i + 1, s("model"), glyph(st(r, "backend")));
    if board {
        let _ = write!(h, "<span class=\"meta m2\"><a href=\"machines.html#{}\">{}</a>{}</span>", s("machine"), s("gpu"), if st(r, "system").is_empty() { String::new() } else { format!(" · {}", s("system")) });
    } else if !st(r, "kernel").is_empty() {
        let _ = write!(h, "<span class=meta>kernel {}</span>", s("kernel"));
    }
    let tags = tuned(r) + &marks(r) + &placement(r);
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
    let extra = [r["score"].as_f64().map(|v| format!("score {v:.0}")), r["mean_power_w"].as_f64().map(|w| format!("{w:.0} W {}", crate::sensors::power_words(st(r, "power_scope")).1))].into_iter().flatten().collect::<Vec<_>>().join(" · ");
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
            // The fastest needle rises last, so the scale fills in before the record lands.
            if lead { with.len().min(DIAL_MARKS).min(21) } else { i.min(20) },
            esc(st(r, "model")),
            esc(&backend_name(st(r, "backend"))),
            esc(st(r, "gpu")),
            fmt(*v),
            glyph(st(r, "backend")),
            if lead { format!("<span>{}</span>", figure(&fmt(*v))) } else if named { format!("<span>{}</span>", fmt(*v)) } else { String::new() },
        );
    }
    h + "</div>"
}

/// The stand-in reply every lane of the replay writes. The page's script cuts it into
/// `RACE_TOKENS` pieces the size of a token; a test keeps the two in step.
const RACE_REPLY: &str = "Every result on this board answers the same request: a prompt of 2,048 tokens, then a reply of 256. The clock starts when the request is sent. Two figures come out of it: how long the machine reads before the first word appears, and how fast the rest of the reply arrives. A token is a piece of a word, so 256 tokens come to about two hundred words, roughly the length of this reply. At forty tokens a second, a reply this long takes about six seconds, faster than anyone reads. At ten, it takes almost half a minute, and the wait before the first word grows with the size of the model and the length of the prompt. One machine can also answer several people at once: each of them gets fewer tokens a second, but together they get more. The board measures that trade as well. Two results with the same speed can still feel different, because one of them takes longer to start; these lanes show exactly where that happens. Every figure here was measured on hardware that people own, with the drivers and engines they run, and every result links to its full report.";
const RACE_TOKENS: usize = 256;
const RACE_LANES: usize = 6;
const RACE_SETS: usize = 4;
const ICON_REPLAY: &str = "<svg width=13 height=13 viewBox=\"0 0 16 16\" fill=none stroke=currentColor stroke-width=1.6 stroke-linecap=round aria-hidden=true><path d=\"M3 8a5 5 0 1 0 1.6-3.7M3 2.6v2.6h2.6\"/></svg>";

/// An engine named in a sentence: "llama.cpp with Vulkan", "fastflowlm on the NPU".
fn engine_prose(b: &str) -> String {
    let n = backend_name(b);
    match n.split_once(" · ") {
        Some((e, c @ ("NPU" | "CPU"))) => format!("{e} on the {c}"),
        Some((e, c)) => format!("{e} with {c}"),
        None => n,
    }
}

/// The time on a clock or a ruler, one digit after the point.
fn clock_digits(t: f64) -> String {
    format!("{t:.1}").chars().map(|c| if c == '.' { "<i>.</i>".to_string() } else { format!("<b>{c}</b>") }).collect()
}

/// The fastest result for each key, fastest first.
fn best_by<'a>(rows: &[&'a Value], key: impl Fn(&Value) -> String) -> Vec<&'a Value> {
    let mut seen = std::collections::HashSet::new();
    rows.iter().copied().filter(|r| seen.insert(key(r))).collect()
}

/// The top of the board: results replayed at the speed they were measured. Each lane waits as long
/// as its first word took, then writes the same reply at its mean speed. Without a script, or with
/// reduced motion, the lanes show how the replay ends.
fn race(sorted: &[&Value]) -> String {
    let ft = |r: &Value| r["first_token_seconds"].as_f64().filter(|v| *v >= 0.0);
    let timed: Vec<&Value> = sorted.iter().copied().filter(|r| tps(r).is_some_and(|v| v > 0.0) && ft(r).is_some()).collect();
    let Some(top) = timed.first() else { return String::new() };
    let top_id = st(top, "id");
    let many_gpus = best_by(&timed, |r| st(r, "gpu").to_string()).len() > 1;
    let mut sets: Vec<(String, Vec<&Value>)> = vec![("Each model's fastest".into(), best_by(&timed, |r| st(r, "model").to_string()).into_iter().take(RACE_LANES).collect())];
    for model in best_by(&timed, |r| st(r, "model").to_string()) {
        let of: Vec<&Value> = timed.iter().copied().filter(|r| st(r, "model") == st(model, "model")).collect();
        let lanes: Vec<&Value> = best_by(&of, |r| format!("{}\u{0}{}", st(r, "gpu"), st(r, "backend"))).into_iter().take(RACE_LANES).collect();
        if lanes.len() > 1 && sets.len() <= RACE_SETS {
            sets.push((st(model, "model").to_string(), lanes));
        }
    }
    let end = |r: &Value| ft(r).unwrap_or(0.0) + (RACE_TOKENS - 1) as f64 / tps(r).unwrap_or(1.0);
    let first_end = sets[0].1.iter().map(|r| end(r)).fold(0.0, f64::max);
    let mut h = format!(
        "<figure class=ra aria-label=\"A replay at measured speed: each lane waits as long as its first word took, then writes a {RACE_TOKENS}-token reply at its mean speed.\"><div class=ra-top><div class=ra-clock aria-hidden=true><span class=ra-d>{}</span><small>seconds<br>since the request</small></div>",
        clock_digits(first_end)
    );
    if sets.len() > 1 {
        h.push_str("<div class=\"ra-sets js\" role=radiogroup aria-label=\"Lanes\">");
        for (k, (name, _)) in sets.iter().enumerate() {
            h.push_str(&pill("lanes", &k.to_string(), name, k == 0));
        }
        h.push_str("</div>");
    }
    let _ = write!(h, "<button class=\"btn solid ra-go js\" type=button><span>Replay</span><i>{ICON_REPLAY}</i></button></div>");
    for (k, (_, lanes)) in sets.iter().enumerate() {
        let tend = lanes.iter().map(|r| end(r)).fold(0.0, f64::max);
        let t = ((tend / 5.0).ceil() * 5.0).max(5.0);
        let _ = write!(h, "<div class=ra-set data-t={t}{}><ol class=ra-lanes>", if k == 0 { "" } else { " hidden" });
        for (i, r) in lanes.iter().enumerate() {
            let (f, e) = (ft(r).unwrap_or(0.0), end(r));
            let gpu = if many_gpus { format!(" · {}", esc(st(r, "gpu"))) } else { String::new() };
            let v = tps(r).map_or("–".into(), fmt);
            let _ = write!(
                h,
                "<li class=\"ra-l done{}\" data-ft=\"{f}\" data-tps=\"{}\" style=\"--a:{:.4};--b:{:.4}\"><div class=ra-who><b>{}</b><span class=ra-m>{}{}{gpu}</span></div><div class=ra-out aria-hidden=true><p><span class=ra-tx>{}</span><i class=ra-c></i></p></div><div class=ra-st><div class=ra-f>{}<small>tokens/s</small></div><p class=ra-s>done at {e:.1} s</p></div><div class=ra-tr aria-hidden=true><i class=ra-w></i><i class=ra-r></i></div></li>",
                if i == 0 { " lead" } else { "" },
                tps(r).unwrap_or(0.0),
                f / t,
                (e - f) / t,
                esc(st(r, "model")),
                glyph(st(r, "backend")),
                esc(&backend_name(st(r, "backend"))),
                // Only the lanes shown first carry the words; the script writes the others.
                if k == 0 { RACE_REPLY } else { "" },
                if st(r, "id") == top_id { figure(&v) } else { v },
            );
        }
        // The ruler under the lanes: a tick a second (every five past a minute), a label every five.
        let (step, every) = if t <= 60.0 { (1.0, 5.0) } else if t <= 150.0 { (5.0, 10.0) } else { (10.0, 30.0) };
        let mut d = String::new();
        let mut s = 0.0;
        while s <= t + 1e-9 {
            let _ = write!(d, "M{:.3} 0V{}", s / t * 100.0, if (s / every).fract().abs() < 1e-9 { 12 } else { 5 });
            s += step;
        }
        let mut labels = String::new();
        let mut s = 0.0;
        while s <= t + 1e-9 {
            let _ = write!(labels, "<span style=\"left:{:.3}%\">{s:.0}{}</span>", s / t * 100.0, if s + every > t + 1e-9 { " s" } else { "" });
            s += every;
        }
        let first = lanes.iter().copied().min_by(|a, b| end(a).total_cmp(&end(b))).unwrap_or(lanes[0]);
        let sum = if lanes.len() == 1 {
            format!("The reply was done at {tend:.1} s.")
        } else {
            format!("First to finish: {} on {}, at {:.1} s. The last lane finished at {tend:.1} s.", esc(st(first, "model")), esc(&engine_prose(st(first, "backend"))), end(first))
        };
        let _ = write!(
            h,
            "</ol><div class=ra-ax aria-hidden=true><svg viewBox=\"0 0 100 12\" preserveAspectRatio=none><path d=\"{d}\"/></svg><div class=ra-al>{labels}</div><span class=ra-mk style=\"--p:{:.4}\"></span></div><p class=ra-sum>{sum}</p></div>",
            tend / t
        );
    }
    let _ = write!(h, "<figcaption class=ra-cap>Each lane waits as long as its first word took, then writes a {RACE_TOKENS}-token reply at its measured mean speed, in real time. Every lane writes the same stand-in words; the timings are measured, with a prompt of 2,048 tokens.</figcaption></figure>");
    h
}

/// A figure whose decimal point wears the red of a headline's full stop: the site's mark for the
/// fastest result.
fn figure(v: &str) -> String {
    match v.split_once('.') {
        Some((a, b)) => format!("{a}<span class=pt>.</span>{b}"),
        None => v.to_string(),
    }
}

fn card(lead: bool, label: &str, big: &str, unit: &str, text: &str, i: usize) -> String {
    format!("<div class=\"hl rv{}\" style=\"--i:{i}\"><span class=lab>{label}</span><div class=fig>{big}<small>{unit}</small></div><p>{text}</p></div>", if lead { " lead" } else { "" })
}

/// The facts the board can state from its own rows besides the fastest result, which the
/// headline and the replay already show: the most output with many users, ROCm against Vulkan on the same machine, and
/// the result that drew the least power. The first of them leads. Empty when there are none.
fn highlights(rows: &[Value], tuned: &[&Value]) -> String {
    let mut cards: Vec<(bool, String, String, String, String)> = Vec::new();
    let mark = |r: &Value| format!("{}{}", glyph(st(r, "backend")), esc(&backend_name(st(r, "backend"))));
    let mut power = None;
    // Only readings of one kind are compared: package power where there is any, else card power.
    let scope = ["package", "card"].into_iter().find(|s| rows.iter().any(|r| st(r, "power_scope") == *s && r["mean_power_w"].is_number()));
    if let Some((r, w)) = rows.iter().filter(|r| scope.is_some_and(|s| st(r, "power_scope") == s)).filter_map(|r| Some((r, r["mean_power_w"].as_f64()?))).min_by(|a, b| a.1.total_cmp(&b.1)) {
        power = Some((false, format!("{} · least power", mark(r)), format!("{w:.0}"), "watts".into(), format!("{} at {} tokens/s. {}", esc(st(r, "model")), tps(r).map_or("–".into(), fmt), crate::sensors::power_words(st(r, "power_scope")).2)));
    }
    if let Some((r, p)) = rows.iter().filter_map(|r| Some((r, r["peak_total_tokens_per_second"].as_f64()?))).max_by(|a, b| a.1.total_cmp(&b.1)) {
        cards.push((false, format!("{} · many users", mark(r)), fmt(p), "tokens/s in total".into(), format!("{} serving {} users at once.", esc(st(r, "model")), esc(r["peak_total_clients"].as_str().unwrap_or("several")))));
    }
    // The fastest tuned result, against the fastest fixed one of the same model on that machine.
    if let Some((r, v)) = tuned.iter().filter_map(|r| Some((*r, tps(r)?))).max_by(|a, b| a.1.total_cmp(&b.1)) {
        let changed = r["tuning"].as_array().into_iter().flatten().filter_map(|t| t.as_str()).collect::<Vec<_>>().join(", ");
        let base = rows.iter().filter(|x| st(x, "machine") == st(r, "machine") && st(x, "model") == st(r, "model")).filter_map(tps).max_by(f64::total_cmp);
        let against = base.map_or(String::new(), |b| format!(" In the fixed configuration, the same model on the same machine writes {} tokens a second.", fmt(b)));
        cards.push((false, format!("{} · fastest reachable", mark(r)), fmt(v), "tokens/s".into(), format!("{} with {}.{against}", esc(st(r, "model")), esc(&changed))));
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
        cards.push((false, "ROCm or Vulkan".into(), format!("{:.0}%", gap(p) * 100.0), format!("faster on {winner}"), format!("{}: {} against {} tokens/s. {rest}", esc(p.0), fmt(hi), fmt(lo))));
    }
    cards.extend(power);
    if cards.is_empty() {
        return String::new();
    }
    cards[0].0 = true;
    let mut h = String::from("<div class=hls>");
    for (i, (lead, label, big, unit, text)) in cards.iter().enumerate() {
        h.push_str(&card(*lead, label, big, unit, text, i));
    }
    h + "</div>"
}

fn pill(name: &str, value: &str, label: &str, checked: bool) -> String {
    format!("<label class=pill><input type=radio name={name} value=\"{}\"{}><span>{}</span></label>", esc(value), if checked { " checked" } else { "" }, esc(label))
}

pub fn index(all: &[Value], failed: &[Value], accepted: usize) -> String {
    // The headline, the replay and the highlights speak for the fixed configuration.
    let rows: Vec<Value> = all.iter().filter(|r| st(r, "column") != "tuned").cloned().collect();
    let rows = &rows[..];
    let mut tuned: Vec<&Value> = all.iter().filter(|r| st(r, "column") == "tuned").collect();
    tuned.sort_by(by_speed);
    let mut sorted: Vec<&Value> = rows.iter().collect();
    sorted.sort_by(by_speed);
    let every = |k: &str| {
        let mut v: Vec<&str> = all.iter().map(|r| st(r, k)).collect();
        v.sort();
        v.dedup();
        v
    };
    let machines = every("machine").len();
    let mut h = head("Board", CSP_SCRIPT, "index.html");
    let _ = write!(h, "<header class=hero><p class=eyebrow>{SECTION_NAME} · {} · {}", plural(all.len(), "result"), plural(machines, "machine"));
    // The date is left out on narrow screens, so that the tag stays on one line.
    if let Some(d) = all.iter().map(|r| st(r, "date")).max().filter(|d| !d.is_empty()) {
        let _ = write!(h, "<span class=dt> · latest {}</span>", esc(d));
    }
    h.push_str("</p>");
    match sorted.first().filter(|r| tps(r).is_some()) {
        Some(top) => {
            let _ = write!(h, "<h1>{} writes {} tokens a second with {}<span class=stop>.</span></h1>{}</header>", esc(st(top, "gpu")), tps(top).map_or("–".into(), fmt), esc(st(top, "model")), race(&sorted));
            let facts = highlights(rows, &tuned);
            if !facts.is_empty() {
                let _ = write!(h, "<section><h2 class=\"lbl rv\"><span class=lbl-n></span>Highlights</h2>{facts}</section>");
            }
        }
        None => h.push_str("<h1>No results yet<span class=stop>.</span></h1></header>"),
    }

    let _ = write!(
        h,
        "<section id=board><h2 class=\"lbl rv\"><span class=lbl-n></span>The board</h2><p class=note>{} from {}, ranked on one user sending 2,048 tokens and receiving 256. Measured with amd-ai-bench, whose built-in engine is llama.cpp {}; other engines are measured as their owners run them. Results are self-reported unless marked verified. Every row links to its full report.</p>",
        plural(all.len(), "result"),
        plural(accepted, "run"),
        esc(&registry::engine().source_tag)
    );
    // Filters are shown by the script; without it the page is both ranked lists, one after the other.
    let _ = write!(
        h,
        "<form id=f class=\"filters js\" aria-label=\"Filter and sort the board\"><fieldset class=\"fr tabs\"><legend class=vh>Column</legend>\
<label class=tab><input type=radio name=col value=fixed checked><span>Fixed configuration<em>{}</em></span></label>\
<label class=tab><input type=radio name=col value=tuned><span>Fastest reachable<em>{}</em></span></label></fieldset>\
<p class=\"note about\" data-about=fixed>{FIXED_ABOUT}</p><p class=\"note about\" data-about=tuned hidden>{TUNED_ABOUT}</p><fieldset class=fr><legend class=vh>Model</legend>",
        rows.len(),
        tuned.len()
    );
    h.push_str(&pill("model", "", "All models", true));
    for m in every("model") {
        h.push_str(&pill("model", m, m, false));
    }
    h.push_str("</fieldset><fieldset class=fr><legend class=vh>Sort by</legend>");
    for (i, (k, name)) in [("tps", "Speed"), ("ttft", "First word"), ("peak", "Many users"), ("date", "Newest")].iter().enumerate() {
        h.push_str(&pill("sort", k, name, i == 0));
    }
    h.push_str("</fieldset><div class=fr><label class=sel><span class=vh>Engine and channel</span><select name=backend><option value=\"\">All engines</option>");
    let mut backends = every("backend");
    backends.sort_by_key(|b| (match *b { "rocm" => 0, "vulkan" => 1, _ => 2 }, *b));
    for b in backends {
        let _ = write!(h, "<option value=\"{}\">{}</option>", esc(b), esc(&backend_name(b)));
    }
    h.push_str("</select></label><label class=sel><span class=vh>GPU</span><select name=gpu><option value=\"\">All GPUs</option>");
    for g in every("gpu") {
        let _ = write!(h, "<option value=\"{0}\">{0}</option>", esc(g));
    }
    h.push_str("</select></label><label class=pill><input type=checkbox name=verified><span>Verified only</span></label><button type=button id=reset>Reset</button><span id=count class=count role=status></span></div></form><ol class=rows id=rows data-col=fixed>");
    let max = sorted.first().and_then(|r| tps(r)).unwrap_or(0.0);
    for (i, r) in sorted.iter().enumerate() {
        h.push_str(&row(r, i, max, true));
    }
    let _ = write!(h, "</ol><h3 class=\"colh nojs\">Fastest reachable</h3><p class=\"note nojs\">{TUNED_ABOUT}</p><ol class=rows id=rows-t data-col=tuned>");
    let max = tuned.first().and_then(|r| tps(r)).unwrap_or(0.0);
    for (i, r) in tuned.iter().enumerate() {
        h.push_str(&row(r, i, max, true));
    }
    let _ = write!(h, "</ol><p class=note id=none data-none=tuned{}>{TUNED_NONE}</p><p class=note id=empty hidden>No result matches the filters.</p></section>", if tuned.is_empty() { "" } else { " hidden" });
    if !failed.is_empty() {
        h.push_str("<section><h2 class=\"lbl rv\"><span class=lbl-n></span>Could not run</h2><p class=note>Combinations that were tried and failed. They are part of the record.</p><ul class=rows>");
        for r in failed {
            h.push_str(&fail_row(r, true));
        }
        h.push_str("</ul></section>");
    }
    h.push_str(ADD);
    let _ = write!(h, "<div id=cmp class=\"cmpbar js\" hidden><span id=cmpt role=status></span><a id=cmpgo class=\"btn solid\">Compare<i>{ARROW}</i></a><button type=button id=cmpx>Clear</button></div>");
    let _ = write!(h, "{}</main><script>{JS_REVEAL}{JS_COMMON}{JS_INDEX}{JS_RACE}</script></html>", footer("Filters and the compare view need JavaScript; the list and the reports do not.", "data.json"));
    h
}

const ADD: &str = "<section id=add><h2 class=\"lbl rv\"><span class=lbl-n></span>Add a result</h2><div class=add><ol class=steps>\
<li class=rv><p><b>Run.</b> On the machine, run <code>aab run</code>. The quick preset is enough for a row here; <code>--preset standard</code> adds long inputs, more clients and a sustained load.</p></li>\
<li class=rv><p><b>Submit.</b> Run <code>aab submit &lt;run folder&gt;</code>. It checks the run, writes the submission file into that folder and prints its name. Nothing is uploaded.</p></li>\
<li class=rv><p><b>Pull request.</b> Add the file, under the name it was given, to <code>submissions/</code> on the <code>arena-data</code> branch and open a pull request against that branch. Runs with the default settings are ranked in the fixed configuration; runs that draft tokens or change the settings, in the fastest reachable column. A check validates the file, and the site rebuilds once the pull request is merged.</p></li>\
</ol><div class=\"aside rv\"><div><span class=lab>In the file</span><p>The machine model, BIOS, kernel and driver versions, and the measurements with a digest of the request records.</p></div>\
<div><span class=lab>Not in the file</span><p>No host name, no serial number, no user name. It is a plain JSON file, so you can read it before sending it. Everything on the <code>arena-data</code> branch is public.</p></div></div></div>\
<p class=note>Results are self-reported. A run sent with its per-request records is marked reproducible once the figures have been recomputed from them, and verified only when a maintainer lists its file name in <code>verified.txt</code>. A result far from the others for the same machine is marked as needing review. A combination that failed is listed as failed.</p></section>";

const FIXED_ABOUT: &str = "The same settings on every machine: the built-in engine's defaults, with nothing drafted. Other engines appear as their owners run them, unless they report drafting.";
const TUNED_ABOUT: &str = "The fastest each machine reached once its owner changed something: drafting tokens ahead with a prediction head, or moving settings away from the defaults. Each row says what changed, and these rows are ranked only among themselves.";
const TUNED_NONE: &str = "Nothing here yet. A run that drafts tokens, with <code>--draft-mtp</code> or with Loom's own drafting, or that changes the settings, is ranked in this column.";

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
    let mut h = head("Machines", CSP_SCRIPT, "machines.html");
    let _ = write!(h, "<header class=top><p class=eyebrow>{SECTION_NAME} · {}</p><h1>Machines<span class=stop>.</span></h1><p class=lede>Every result from the same GPU in the same system, across models and engines. One user sending 2,048 tokens and receiving 256. Results are self-reported unless marked verified.</p>", plural(groups.len(), "machine"));
    if groups.len() > 1 {
        h.push_str("<ul class=jump>");
        for ((gpu, system, id), (ok, bad)) in &groups {
            let _ = write!(h, "<li><a href=\"#{}\" title=\"{}\">{} · {}</a></li>", esc(id), esc(system), esc(gpu), ok.len() + bad.len());
        }
        h.push_str("</ul>");
    }
    h.push_str("</header>");
    if groups.is_empty() {
        h.push_str("<p class=note>No results yet.</p>");
    }
    for ((gpu, system, id), (ok, bad)) in &mut groups {
        let _ = write!(h, "<section id=\"{}\"><h2 class=\"lbl rv\"><span class=lbl-n></span>{}</h2><h3 class=mh>{}</h3><p class=note>{}</p>", esc(id), esc(system), esc(gpu), plural(ok.len() + bad.len(), "result"));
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
            let _ = write!(h, "<div class=\"facts rv\"><span class=lab>As last measured · {}</span><dl>", esc(st(last, "date")));
            for (k, label) in [("system", "System"), ("bios", "BIOS"), ("os", "OS"), ("kernel", "Kernel"), ("cpu", "CPU"), ("memory", "Memory split"), ("mesa", "Mesa"), ("linux_firmware", "linux-firmware"), ("gpu_driver", "GPU driver and VBIOS")] {
                let _ = write!(h, "<dt>{label}</dt><dd>{}</dd>", last["facts"][k].as_str().map_or("–".into(), esc));
            }
            h.push_str("</dl></div>");
        }
        h.push_str("</section>");
    }
    h + &footer("Grouped by GPU label and system model as reported by the machine. Two units of the same model share a section.", "data.json") + "</main><script>" + JS_REVEAL + "</script></html>"
}

/// The compare view. Its content is built in the browser from the embedded rows.
pub fn compare(rows: &[Value]) -> String {
    let mut h = head("Compare", CSP_SCRIPT, "compare.html");
    let _ = write!(h, "<header class=top><p class=eyebrow>{SECTION_NAME} · Compare</p><h1>Compare<span class=stop>.</span></h1><p class=lede>Two to four results of the same model, side by side. The address of this page keeps the selection, so it can be shared.</p></header><noscript><div class=card><p>This view needs JavaScript. The <a href=\"index.html\">board</a>, the <a href=\"machines.html\">machine pages</a> and every report work without it.</p></div></noscript>");
    h.push_str("<form id=pick class=\"card js\" aria-label=\"Choose results\"><label class=sel><span class=vh>Model</span><select id=pm name=model></select></label><p class=note id=ph>Pick two to four results.</p><div id=pl class=picks></div></form><div id=out class=js></div>");
    let _ = write!(h, "{}</main><script type=\"application/json\" id=arena-data>{}</script><script>{JS_REVEAL}{JS_COMMON}{JS_COMPARE}</script></html>", footer("Letters mark the selected results. A is the darkest bar, D the faintest.", "data.json"), script_json(&json!({ "rows": rows })));
    h
}

/// What every page of the site shares, after lapla.si: paper, ink, one accent, the type, the
/// columns, the header, section labels, buttons and the foot.
const BASE: &str = r##"
*,*::before,*::after{box-sizing:border-box}
:root{--paper:#fff;--ink:#0b0b0b;--ink-2:#3b3b3b;--mute:#6f6f6f;--line:rgb(11 11 11/.13);--line-2:rgb(11 11 11/.07);--tint:#f2f2f0;--tint-2:#e6e6e2;--sig:#ee3b17;--sig-d:#c42d0b;--sans:"Schibsted Grotesk",ui-sans-serif,system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;--m:clamp(16px,3.34vw,48px);--g:clamp(12px,1.67vw,24px);--max:1920px;--sec:clamp(5rem,11vh,7.6rem);--e:cubic-bezier(.23,1,.32,1);--ex:cubic-bezier(.16,1,.3,1);color-scheme:light}
html{-webkit-text-size-adjust:100%;background:var(--paper);scroll-behavior:smooth;scroll-padding-top:24px}
body{position:relative;margin:0;background:var(--paper);color:var(--ink);font:17px/1.5 var(--sans);-webkit-font-smoothing:antialiased;overflow-x:clip}
a{color:inherit;text-decoration:none}
::selection{background:rgb(238 59 23/.2)}
:focus-visible{outline:2px solid var(--sig);outline-offset:3px}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
code{font:400 max(11px,.86em) var(--mono);background:var(--tint);padding:1px 5px;overflow-wrap:anywhere}
.cols{position:fixed;inset:0;z-index:0;display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);padding-inline:var(--m);max-width:var(--max);margin-inline:auto;pointer-events:none}
.cols i{box-shadow:inset 1px 0 0 rgb(11 11 11/.045),inset -1px 0 0 rgb(11 11 11/.045)}
.hd,main{position:relative;z-index:1}
.hd{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);align-items:center;max-width:var(--max);margin-inline:auto;padding:1.25rem var(--m) 1.1rem}
.brand{grid-column:1/span 3;justify-self:start;display:inline-flex;align-items:baseline;gap:.5rem;padding:11px 0;margin-block:-11px;color:var(--ink);white-space:nowrap}
.brand .logo{display:block;height:21px;width:auto}.brand span{font-weight:600;font-size:22px;line-height:1;letter-spacing:-.035em}
.hd-nav{grid-column:4/span 6;display:flex;align-items:baseline;gap:1.6rem;font-size:15px;font-weight:500}
.hd-nav a{white-space:nowrap;padding-bottom:2px;transition:color 140ms var(--e)}
.hd-nav a:hover,.hd-end a:hover{color:var(--sig-d)}
.hd-nav a[aria-current]{background:linear-gradient(var(--sig),var(--sig)) 0 100%/100% 1.5px no-repeat}
.hd-sec{font:400 12px var(--mono);color:var(--sig-d)}
.hd-end{grid-column:10/-1;display:flex;justify-content:flex-end;align-items:center;gap:1.4rem;font-size:15px;font-weight:500}
.hd-cta{display:inline-flex;align-items:center;gap:.35rem;padding-bottom:2px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1.5px no-repeat;white-space:nowrap;transition:color 140ms var(--e)}
.eyebrow{margin:0;font:400 12px/1.45 var(--mono);color:var(--sig-d);animation:rise .8s var(--ex) both}
.stop{color:var(--sig)}
main{counter-reset:sec}
.lbl{counter-increment:sec;display:flex;align-items:baseline;gap:.8rem;margin:0 0 clamp(1.8rem,4vh,2.8rem);padding-top:.55rem;box-shadow:inset 0 1.5px 0 var(--ink);font:400 12px/1.45 var(--mono);color:var(--ink-2)}
.lbl-n{color:var(--sig-d)}.lbl-n::before{content:counter(sec,decimal-leading-zero)}
.lab{display:flex;gap:7px;align-items:center;flex-wrap:wrap;font:400 12px/1.45 var(--mono);color:var(--ink-2)}
.btn{display:inline-flex;align-items:center;gap:.9rem;min-height:48px;padding:.3rem .3rem .3rem 1.05rem;font-size:15.5px;font-weight:560;line-height:1.2;cursor:pointer;transition:scale 140ms var(--e),background-color 150ms var(--e)}
.btn i{display:grid;place-items:center;width:38px;height:38px;flex:none;transition:transform 380ms var(--e)}
.btn:hover i{transform:translate(2px,-1px)}.btn:active{scale:.97}
.btn.solid{background:var(--ink);color:var(--paper)}.btn.solid i{background:var(--sig);color:var(--paper)}
.ft{container-type:inline-size;padding-bottom:1.6rem}
.ft-sig{display:block;margin-block:max(clamp(5rem,12vh,8rem),10.6cqw) 10.6cqw;color:var(--ink)}
.ft-logo{display:block;width:100%;height:auto}
.ft-tb{display:grid;grid-template-columns:auto minmax(0,1fr) auto auto;box-shadow:inset 0 1.5px 0 var(--ink);font:400 12px/1.45 var(--mono);color:var(--mute)}
.ft-tb>*{min-width:0;margin:0 1.2rem 0 0;padding:.9rem 1.2rem .9rem 0;box-shadow:inset -1px 0 0 var(--line)}
.ft-tb>*:last-child{box-shadow:none;margin-right:0;padding-right:0}
.ft-tb a{color:var(--ink);background:linear-gradient(var(--line),var(--line)) 0 100%/100% 1px no-repeat}.ft-tb a:hover{color:var(--sig-d)}
.ft-legal{margin:0;padding:.9rem 0 0;box-shadow:inset 0 1px 0 var(--line);font:400 12px/1.45 var(--mono);color:var(--mute)}
.pt{color:var(--sig)}
@keyframes rise{from{opacity:0;transform:translateY(14px)}}@keyframes needle{from{opacity:0;transform:scaleY(0)}}
@media(prefers-reduced-motion:no-preference){.motion-ready .rv{transition:opacity 700ms var(--e),translate 900ms var(--e)}.motion-ready .rv:not(.in){opacity:0;translate:0 16px}
.motion-ready .dial:not(.in) .n,.motion-ready .dial:not(.in) .n>span{animation-play-state:paused}}
@media(max-width:767px){.hd{row-gap:.9rem;padding-top:1rem}.brand{grid-column:1/span 7}.hd-end{grid-column:8/-1}.hd-nav{grid-column:1/-1;grid-row:2;gap:1.1rem;font-size:14.5px;overflow-x:auto}.hd-cta{font-size:14px}
.ft-tb{grid-template-columns:minmax(0,1fr)}.ft-tb>*{margin:0;padding:.7rem 0;box-shadow:inset 0 -1px 0 var(--line)}.ft-tb>*:last-child{box-shadow:none}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*,*::before,*::after{animation:none!important;transition:none!important}}
"##;

const CSS: &str = r##"
h1,h2,h3,p,ol,ul,dl,dd,fieldset,figure{margin:0}ol,ul{padding:0;list-style:none}fieldset{border:0;padding:0;min-width:0}
button,select,input{font:inherit;color:inherit}[hidden]{display:none!important}html:not(.js) .js{display:none!important}html.js .nojs{display:none!important}
.gl{width:10px;height:10px;flex:none;fill:currentColor}.gl .h{fill:none;stroke:currentColor;stroke-width:1.4}
main{max-width:var(--max);margin:0 auto;padding:0 var(--m)}
main>section{padding-top:var(--sec)}
h1{font-weight:760;font-size:clamp(34px,4.6vw,76px);letter-spacing:-.052em;line-height:.92;max-width:19ch;margin:1.1rem 0 0 -.03em;overflow-wrap:anywhere;text-wrap:balance;animation:rise .9s var(--ex) .06s both}
h3{font-weight:700;font-size:clamp(22px,1.9vw,29px);letter-spacing:-.03em;line-height:1.1;margin:2.4rem 0 1rem}
.note{color:var(--ink-2);font-size:16px;max-width:41em}.lbl+.note{margin:-.6rem 0 2rem}
.lede{color:var(--ink-2);font-size:clamp(17px,.36vw + 12px,20px);line-height:1.45;max-width:38em;margin-top:clamp(1.4rem,3.5vh,2.2rem);animation:rise .9s var(--ex) .12s both}
.hero,.top{display:flex;flex-direction:column;padding-top:clamp(1.6rem,9vh,5.5rem)}
.jump{display:flex;gap:.6rem 1.4rem;flex-wrap:wrap;margin-top:1.6rem;font-size:15px;font-weight:500}.jump a{padding-bottom:2px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1.5px no-repeat}.jump a:hover{color:var(--sig-d)}
.dial{position:relative;margin-top:clamp(96px,17vh,190px);height:230px}
.ticks i{position:absolute;bottom:34px;width:1px;height:10px;background:var(--line)}.ticks i.big{height:22px;background:rgb(11 11 11/.45)}
.labs span{position:absolute;bottom:0;transform:translateX(-50%);color:var(--mute);font:400 12px/1.4 var(--mono)}
.dial .n{position:absolute;bottom:34px;width:2px;color:var(--ink);background:linear-gradient(to top,rgb(11 11 11/.85),rgb(11 11 11/.1));transform-origin:bottom;animation:needle .9s var(--ex) both;animation-delay:calc(var(--i)*24ms + .2s)}
.dial .n.lead{width:3px;color:var(--sig);background:linear-gradient(to top,var(--sig),rgb(238 59 23/.12))}
.dial .n svg{position:absolute;top:-14px;left:50%;width:11px;height:11px;transform:translateX(-50%)}
.dial .n>span{position:absolute;top:-36px;left:50%;transform:translateX(-50%);white-space:nowrap;font:500 12px var(--mono);color:var(--ink)}
.dial .n.lead>span{font:780 clamp(64px,9.4vw,168px)/.8 var(--sans);top:auto;bottom:calc(100% + 26px);left:auto;right:-.06em;transform:none;letter-spacing:-.055em;color:var(--ink);animation:rise .5s var(--e) both;animation-delay:calc(var(--i)*24ms + .2s + .64s)}
.hls{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:0 var(--g);align-items:start}
.hl{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);column-gap:var(--g);row-gap:.8rem;grid-column:7/-1;padding:.9rem 0 1.8rem;box-shadow:inset 0 1px 0 var(--line)}
.hl .lab{grid-column:1/-1}.hl p{align-self:end}
.hl.lead{grid-column:1/span 6;grid-row:1/span 3;display:flex;flex-direction:column;gap:1.4rem;padding-right:var(--g)}.hl.lead:only-child{grid-column:1/-1}
.hl.lead p{align-self:auto;max-width:30em}.hl.lead .fig{font-size:clamp(88px,10.4vw,188px);letter-spacing:-.058em;line-height:.8}
.fig{font-weight:700;font-size:clamp(40px,3.6vw,62px);letter-spacing:-.05em;line-height:.86}
.fig small{display:block;margin-top:.7rem;font:400 12px/1.4 var(--mono);letter-spacing:0;color:var(--mute)}
.hl p{color:var(--ink-2);font-size:15px;max-width:30em}
.filters{display:grid;gap:10px;margin-bottom:1.6rem}.fr{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.pill{position:relative;display:inline-flex}.pill input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:pointer}
.pill span,select,button{display:inline-flex;align-items:center;min-height:38px;padding:0 14px;border:0;border-radius:0;font-size:14px;font-weight:500;line-height:1.2;background:var(--paper);color:var(--ink-2);box-shadow:inset 0 0 0 1px var(--line);cursor:pointer;transition:background-color 150ms var(--e),color 150ms var(--e),box-shadow 150ms var(--e),scale 140ms var(--e)}
.pill:hover span,select:hover,button:hover{color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}.pill:active span,button:active{scale:.97}
.pill input:checked+span{background:var(--ink);color:var(--paper);box-shadow:none}.pill input:focus-visible+span{outline:2px solid var(--sig);outline-offset:3px}
.sel{position:relative;display:inline-flex;max-width:100%}select{-webkit-appearance:none;appearance:none;padding-right:38px;max-width:100%;text-overflow:ellipsis}
.sel::after{content:"";position:absolute;right:16px;top:50%;width:6px;height:6px;border-right:1.3px solid var(--ink);border-bottom:1.3px solid var(--ink);transform:translateY(-70%) rotate(45deg);pointer-events:none}
.count{font:400 12px var(--mono);color:var(--mute);margin-left:8px}
.tabs{gap:0 clamp(16px,2.2vw,32px);flex-wrap:nowrap;box-shadow:inset 0 -1px 0 var(--line)}
.tab{position:relative;display:inline-flex;min-width:0}.tab input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:pointer}
.tab span{display:inline-flex;align-items:baseline;gap:8px;min-height:48px;padding:13px 0 12px;font-size:clamp(15px,.3vw + 13.8px,18px);font-weight:500;letter-spacing:-.01em;color:var(--ink-2);white-space:nowrap;box-shadow:inset 0 0 0 var(--ink);transition:color 150ms var(--e),box-shadow 220ms var(--e)}
.tab span em{font:400 12px var(--mono);font-style:normal;color:var(--mute);letter-spacing:0}
.tab:hover span{color:var(--ink)}.tab input:checked+span{color:var(--ink);box-shadow:inset 0 -2px 0 var(--ink)}.tab input:checked+span em{color:var(--ink)}
.tab input:focus-visible+span{outline:2px solid var(--sig);outline-offset:3px}
.about{font-size:15px;margin:.2rem 0 .4rem}
.colh{font-size:clamp(20px,1vw + 14px,26px);font-weight:500;letter-spacing:-.02em;margin:clamp(2.4rem,6vh,3.6rem) 0 .6rem}.colh+.note{margin-bottom:1.6rem}
#none{margin-top:1.4rem}
.badge.t{color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.rows{position:relative;box-shadow:inset 0 1.5px 0 var(--ink)}
.rows>li{display:grid;grid-template-columns:34px minmax(0,1.5fr) minmax(0,1.1fr) 120px minmax(0,.9fr) auto;gap:20px;align-items:center;padding:20px 0;box-shadow:inset 0 -1px 0 var(--line)}
.rows>li.ghost{position:absolute;left:0;right:0;pointer-events:none}
.motion-ready .rows>li.rv:not(.in) .ln i{transform:scaleX(0)!important}
.rows>li.fail{grid-template-columns:minmax(0,1.5fr) minmax(0,1.5fr) auto}
.rk{font:400 12px var(--mono);color:var(--sig-d)}
.who b{display:block;font-weight:600;font-size:18px;letter-spacing:-.015em;overflow-wrap:anywhere}
.meta{display:flex;gap:7px;align-items:center;font:400 12px/1.5 var(--mono);color:var(--mute);margin-top:4px;overflow-wrap:anywhere}.meta a{color:var(--ink);background:linear-gradient(var(--line),var(--line)) 0 100%/100% 1px no-repeat}.meta a:hover{color:var(--sig-d)}.m2{display:block}
.tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:10px}
.badge{display:inline-block;font:400 11.5px/1.3 var(--mono);padding:4px 8px;color:var(--ink-2);box-shadow:inset 0 0 0 1px var(--line);white-space:nowrap;flex:none}
.badge.g{color:var(--ink);box-shadow:inset 0 0 0 1.3px var(--ink)}.badge.g::before{content:"✓ "}
.badge.w,.badge.c{color:var(--ink)}.badge.w::before{content:"! ";color:var(--sig-d)}.badge.c{box-shadow:inset 0 0 0 1.3px var(--sig-d)}
.badge.d{color:var(--sig-d);box-shadow:inset 0 0 0 1px var(--sig-d)}
.ln{height:8px;background:var(--tint-2);overflow:hidden}.ln i{display:block;height:100%;background:var(--ink);transform-origin:left;transition:transform .8s var(--ex) .1s}
li.lead .ln i{background:var(--sig)}
.v{text-align:right}.vn{display:block;font-weight:700;font-size:30px;letter-spacing:-.045em;line-height:1}.vu{display:block;font:400 11.5px var(--mono);color:var(--mute);margin-top:7px}
.x{font:400 12px/1.75 var(--mono);color:var(--ink-2)}
.act{display:flex;flex-direction:column;align-items:flex-end;gap:5px;font:400 12px/1.5 var(--mono);color:var(--mute);white-space:nowrap}.act a{color:var(--ink);background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}.act a:hover{color:var(--sig-d)}
.pick{display:inline-flex;align-items:center;gap:8px;min-height:28px;cursor:pointer}.pick:has(:disabled){opacity:.35;cursor:default}
input[type=checkbox]{width:16px;height:16px;margin:0;flex:none;accent-color:var(--ink)}
.cmpbar{position:fixed;z-index:9;left:50%;bottom:max(var(--g),env(safe-area-inset-bottom));transform:translateX(-50%);opacity:0;translate:0 16px;transition:opacity 240ms var(--e),translate 240ms var(--e);display:flex;gap:8px;align-items:center;padding:.5rem .5rem .5rem 1.1rem;font-size:14px;background:var(--paper);box-shadow:inset 0 0 0 1.5px var(--ink),0 22px 44px -28px rgb(11 11 11/.45);width:max-content;max-width:calc(100vw - 2*var(--m))}
.cmpbar.on{opacity:1;translate:none}.cmpbar:not(.on){transition-duration:160ms}.cmpbar span{margin-right:10px;min-width:0}.btn[aria-disabled]{background:var(--tint);color:var(--mute);cursor:default}.btn[aria-disabled] i{background:var(--tint-2);color:var(--mute)}
.add{display:grid;grid-template-columns:minmax(0,7fr) minmax(0,5fr);gap:var(--g);align-items:start}
.steps{counter-reset:s}.steps li{counter-increment:s;display:grid;grid-template-columns:3.2rem minmax(0,1fr);align-items:baseline;padding:1.1rem 0;box-shadow:inset 0 1px 0 var(--line);color:var(--ink-2);font-size:16px}.steps li:first-child{padding-top:.2rem;box-shadow:none}
.steps li::before{content:"0" counter(s);font:400 12px var(--mono);color:var(--sig-d)}.steps b{color:var(--ink);font-weight:600}.steps p{max-width:40em}.steps code,.aside code{white-space:nowrap}
.aside{display:grid;gap:1.6rem;padding:clamp(1.4rem,2.6vw,2.4rem);background:var(--tint)}.aside p{color:var(--ink);font-size:15.5px;margin-top:.5rem}
.add+.note{margin-top:1.6rem;font-size:15px;color:var(--mute)}
.mh{font-weight:700;font-size:clamp(30px,3.4vw,52px);letter-spacing:-.045em;line-height:1;margin:0}.mh+.note{margin:.6rem 0 2rem;color:var(--mute);font:400 12px var(--mono)}
.facts{margin-top:2.4rem;box-shadow:inset 0 0 0 1px var(--ink)}.facts .lab{padding:.8rem 1.1rem;box-shadow:inset 0 -1px 0 var(--ink)}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);font-size:15px}
dt{font:400 12px/1.9 var(--mono);color:var(--mute);padding:.55rem 1.1rem;box-shadow:inset 0 -1px 0 var(--line)}
dd{font-weight:500;overflow-wrap:anywhere;padding:.55rem 1.1rem;box-shadow:inset 0 -1px 0 var(--line)}dt:last-of-type,dd:last-of-type{box-shadow:none}
.card{margin-top:2.4rem;padding-top:.9rem;box-shadow:inset 0 1.5px 0 var(--ink)}
.card h3{margin:0 0 .4rem}.sub{color:var(--mute);font-size:14px}.card .note{margin-top:.8rem;font-size:14px}
#pick{display:grid;justify-items:start;gap:.6rem}#out>.sub{margin-top:2rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:0 var(--g)}
.picks{justify-self:stretch;margin-top:6px}.picks label{display:flex;align-items:center;gap:12px;min-height:46px;padding:8px 0;font-size:15px;box-shadow:inset 0 1px 0 var(--line);cursor:pointer}
.key li{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 0;font-size:15px}.key i{width:22px;height:8px;flex:none}
.key a{padding-bottom:1px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}.key a:hover{color:var(--sig-d)}
.lt{display:grid;place-items:center;width:24px;height:24px;flex:none;box-shadow:inset 0 0 0 1.3px var(--ink);font:500 11.5px/1 var(--mono)}
.bars{margin-top:16px}.bg{margin-top:16px}.bg:first-child{margin-top:0}.bc{font:400 12px var(--mono);color:var(--mute);margin-bottom:6px}
.br{display:grid;grid-template-columns:24px minmax(0,1fr);gap:10px;align-items:center;min-height:22px}.bk{font:500 12px var(--mono);color:var(--ink-2)}.bk b{font-weight:500}
.bt{display:flex;align-items:center;gap:8px;min-width:0}.bar{display:block;flex:none;height:8px;min-width:2px;transform-origin:0 50%}.bv{font:400 12px var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
.o0{background:var(--ink)}.o1{background:rgb(11 11 11/.62)}.o2{background:rgb(11 11 11/.4)}.o3{background:rgb(11 11 11/.24)}
details{margin-top:18px}summary{display:inline-flex;align-items:center;min-height:32px;font-size:14px;font-weight:500;cursor:pointer;list-style:none;padding-bottom:1px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}summary::-webkit-details-marker{display:none}
.wrap{overflow-x:auto;margin-top:12px}table{width:100%;border-collapse:collapse;font:400 13px/1.3 var(--mono);font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:10px 12px 10px 0;box-shadow:inset 0 -1px 0 var(--line);overflow-wrap:anywhere}th{font-weight:400;font-size:12px;color:var(--ink)}
tr:first-child th{box-shadow:inset 0 1.5px 0 var(--ink),inset 0 -1px 0 var(--ink)}tr+tr th{font:500 14.5px/1.3 var(--sans)}
td.n,th.n{text-align:right}tr.diff th,tr.diff td{background:var(--tint)}th .badge{margin-left:6px;padding:2px 6px}
@media(max-width:1100px){.rows>li{grid-template-columns:minmax(0,1fr) auto;gap:10px 16px;padding:18px 0}.rk{display:none}.who{grid-column:1;grid-row:1}.v{grid-column:2;grid-row:1}.ln{grid-column:1/3;grid-row:2}.x{grid-column:1/3;grid-row:3}.act{grid-column:1/3;grid-row:4;flex-direction:row;align-items:center;gap:16px;flex-wrap:wrap}
.rows>li.fail{grid-template-columns:minmax(0,1fr)}.rows>li.fail>*{grid-column:1;grid-row:auto}}
@media(max-width:767px){.hls{grid-template-columns:minmax(0,1fr);row-gap:0}.hl,.hl.lead{grid-column:1/-1;grid-row:auto}.hl.lead{padding:.9rem 0 2.4rem}
.dial{height:190px;margin-top:clamp(84px,13vh,120px)}.dial .n>span{display:none}.dial .n.lead>span{display:block}.labs span:nth-child(even){display:none}
.add{grid-template-columns:minmax(0,1fr)}dl{grid-template-columns:minmax(0,1fr)}dt{padding-bottom:0;box-shadow:none}
.wrap table,.wrap tr,.wrap th,.wrap td{display:block}.wrap tr:first-child{display:none}.wrap tr{padding:10px 0;box-shadow:inset 0 -1px 0 var(--line)}.wrap th,.wrap td{box-shadow:none;padding:2px 0;text-align:left}.wrap td{display:flex;gap:12px}.wrap td::before{content:attr(data-l);font:500 12px/1.7 var(--mono);color:var(--mute);min-width:16px}
.cmpbar{flex-wrap:wrap;justify-content:flex-end}.cmpbar span{flex-basis:100%;margin:0 0 4px}}
@media(max-width:560px){.eyebrow .dt{display:none}}
.ra{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);margin-top:clamp(56px,10vh,120px);animation:rise .9s var(--ex) .17s both}
.ra-top{grid-column:1/-1;grid-row:1;display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);row-gap:12px;align-items:end;padding-bottom:20px;box-shadow:inset 0 -1.5px 0 var(--ink)}
.ra-clock{grid-column:1/span 5;grid-row:1/span 2;display:flex;align-items:baseline;gap:.9rem}
.ra-d{font:780 clamp(72px,9.2vw,164px)/.78 var(--sans);letter-spacing:-.05em;white-space:nowrap}
.ra-d b{display:inline-block;width:.6em;text-align:center;font-weight:inherit}.ra-d i{font-style:normal;color:var(--sig);margin:0 -.04em}
.ra-clock small{font:400 12px/1.4 var(--mono);color:var(--mute)}
.ra-sets{grid-column:6/-1;grid-row:1;display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end}
.ra-go{grid-column:6/-1;grid-row:2;justify-self:end;min-width:9.5rem;justify-content:space-between}.ra-go svg{display:block}
.ra-set{display:contents}
.ra-lanes{grid-column:1/-1;grid-row:2}
.ra-l{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);row-gap:12px;align-items:start;padding:20px 0 14px}
.ra-who{grid-column:1/span 3}.ra-who b{display:block;font-weight:680;font-size:18px;line-height:1.15;letter-spacing:-.02em;overflow-wrap:anywhere}
.ra-m{display:flex;align-items:center;flex-wrap:wrap;gap:7px;margin-top:6px;font:400 12px/1.4 var(--mono);color:var(--ink-2)}
.ra-out{grid-column:4/span 6;height:calc(3*1.6*13px);overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end;font:400 13px/1.6 var(--mono);color:var(--ink-2);-webkit-mask-image:linear-gradient(to bottom,transparent,#000 46%);mask-image:linear-gradient(to bottom,transparent,#000 46%)}
.ra-out p{white-space:pre-wrap}
.ra-c{display:inline-block;width:.6em;height:1.1em;margin-left:1px;vertical-align:-.2em;background:var(--ink)}.ra-l.lead .ra-c{background:var(--sig)}
.ra-l.done .ra-c{opacity:0;transition:opacity .5s var(--e)}
.ra-st{grid-column:10/-1;text-align:right}
.ra-f{font:740 clamp(30px,2.7vw,46px)/.86 var(--sans);letter-spacing:-.045em}
.ra-f small{display:block;margin-top:7px;font:400 11px/1.3 var(--mono);letter-spacing:0;color:var(--mute)}
.ra-s{margin-top:10px;font:400 12px/1.4 var(--mono);color:var(--ink-2);white-space:nowrap}.ra-l.done .ra-s{color:var(--ink)}.ra-l.lead.done .ra-s{color:var(--sig-d)}
.ra-tr{grid-column:1/-1;position:relative;height:5px}
.ra-w{position:absolute;left:0;top:1px;height:3px;width:calc(var(--a)*100%);background:repeating-linear-gradient(90deg,var(--ink) 0 1.5px,transparent 1.5px 5px);transform-origin:0 50%}
.ra-r{position:absolute;top:0;height:5px;left:calc(var(--a)*100%);width:calc(var(--b)*100%);background:var(--ink);transform-origin:0 50%}.ra-l.lead .ra-r{background:var(--sig)}
.ra-ax{grid-column:1/-1;grid-row:3;position:relative;height:38px;margin-top:30px;container-type:inline-size}
.ra-ax::before{content:"";position:absolute;left:0;right:0;top:0;height:1.5px;background:var(--ink)}
.ra-ax svg{position:absolute;left:0;top:0;width:100%;height:12px;overflow:visible}.ra-ax path{fill:none;stroke:var(--ink);stroke-width:1;vector-effect:non-scaling-stroke}
.ra-al span{position:absolute;top:19px;transform:translateX(-50%);font:400 11px/1 var(--mono);color:var(--mute);white-space:nowrap}.ra-al span:first-child{transform:none}.ra-al span:last-child{transform:translateX(-100%)}
.ra-mk{position:absolute;left:0;bottom:calc(100% + 3px);width:0;height:11px;transform:translateX(calc(var(--p,0)*100cqw))}
.ra-mk::before{content:"";position:absolute;left:-6px;top:0;width:12px;height:11px;background:var(--sig);clip-path:polygon(0 0,100% 0,50% 100%)}
.ra-cap{grid-column:1/span 6;grid-row:4;margin-top:6px;font:400 12px/1.6 var(--mono);color:var(--mute);max-width:62ch}
.ra-sum{grid-column:8/-1;grid-row:4;margin-top:6px;font-size:16px;line-height:1.5;transition:opacity .5s var(--e),translate .7s var(--ex)}
.ra.live .ra-sum{opacity:0;translate:0 8px}
@keyframes blink{50%{opacity:0}}
@media(prefers-reduced-motion:no-preference){.ra-l.wait .ra-c{animation:blink 1.06s steps(1) infinite}}
@media(max-width:767px){.ra-top{grid-template-columns:minmax(0,1fr) auto;row-gap:16px}.ra-clock{grid-column:1;grid-row:1;flex-direction:column;align-items:flex-start;gap:8px}.ra-d{font-size:76px}
.ra-go{grid-column:2;grid-row:1;align-self:end;min-width:0}
.ra-sets{grid-column:1/-1;grid-row:2;flex-wrap:nowrap;justify-content:flex-start;overflow-x:auto;scrollbar-width:none;margin-inline:calc(-1*var(--m));padding-inline:var(--m)}.ra-sets::-webkit-scrollbar{display:none}.ra-sets .pill{flex:none}
.ra-l{grid-template-columns:minmax(0,1fr) auto;row-gap:10px;padding:18px 0 12px}.ra-who{grid-column:1}.ra-st{grid-column:2;grid-row:1}.ra-out{grid-column:1/-1;height:calc(3*1.6*12px);font-size:12px}.ra-f{font-size:30px}
.ra-cap,.ra-sum{grid-column:1/-1}.ra-sum{grid-row:4}.ra-cap{grid-row:5;margin-top:14px}}
"##;

/// The landing page: the statement, then one entry for each section, laid out as lapla.si lists
/// its research reports.
const LANDING: &str = r##"
.home{padding-top:clamp(1.6rem,9vh,5.5rem)}
h1.poster{font-weight:800;font-size:clamp(52px,9.2vw,176px);line-height:.86;letter-spacing:-.055em;max-width:11ch;margin:1.1rem 0 0 -.04em}
.home-t{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);align-items:start;margin-top:clamp(1.8rem,5vh,3rem)}
.home-t .rule{grid-column:1/span 4;grid-row:1;max-width:24em;padding-top:.8rem;box-shadow:inset 0 1.5px 0 var(--ink);font:400 12px/1.5 var(--mono);color:var(--ink-2)}
.home-t .lede{grid-column:8/-1;grid-row:1;margin:0;max-width:30em}
.secs .lbl{margin-bottom:0}
.item{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:var(--g);row-gap:.9rem;padding:clamp(1.8rem,4.5vh,2.8rem) 0;box-shadow:inset 0 -1px 0 var(--line)}
.item-n{grid-column:1;grid-row:1;padding-top:.6rem;font:400 12px var(--mono);color:var(--sig-d)}
.item-h{grid-column:2/span 7;grid-row:1;margin:0;font-weight:760;font-size:clamp(52px,6.4vw,112px);line-height:.86;letter-spacing:-.055em;transition:color 140ms var(--e)}
.item:hover .item-h{color:var(--sig-d)}
.item-t{grid-column:2/span 6;grid-row:2;max-width:36em;color:var(--ink-2)}
.item-meta{grid-column:2/span 7;grid-row:3;justify-self:start;display:flex;margin-top:.5rem;box-shadow:inset 0 0 0 1px var(--ink);font:400 12px var(--mono)}
.item-meta span{padding:.45rem .8rem;box-shadow:inset -1px 0 0 var(--ink)}.item-meta span:last-child{box-shadow:none}
.item-key{grid-column:10/-1;grid-row:1/span 2;display:grid;align-content:start;gap:.75rem;padding-top:.25rem}
.item-key .fig{font-size:clamp(56px,5.6vw,96px);letter-spacing:-.055em}.item-key>span{max-width:22em;font:400 12px/1.45 var(--mono);color:var(--mute)}
.item-go{grid-column:10/-1;grid-row:3;align-self:end;justify-self:start;display:inline-flex;align-items:center;gap:.8rem;font-size:15px;font-weight:560}
.item-go i{display:grid;place-items:center;width:34px;height:34px;flex:none;background:var(--sig);color:var(--paper);transition:transform 380ms var(--e)}
.item:hover .item-go i{transform:translate(3px,-2px)}.item:active .item-go i{transform:scale(.95)}
.item-dial{grid-column:2/-1;grid-row:4}.item-dial .dial{margin-top:2.4rem;height:180px}.item-dial .dial .n.lead>span{display:none}
.secs+.note{margin-top:1.2rem;font-size:14px;color:var(--mute)}
.nw{white-space:nowrap}
@media(max-width:767px){.home-t .rule,.home-t .lede{grid-column:1/-1}.home-t .lede{grid-row:1;margin-bottom:1.6rem}.home-t .rule{grid-row:2}
.item>*{grid-column:1/-1!important;grid-row:auto!important}.item-n{padding-top:0}.item-key{margin-top:1rem}.item-dial .dial{height:160px;margin-top:2rem}}
@media(max-width:560px){.item-meta .dt{display:none}}
"##;

/// A run's report as published on the site: the report's own layout in the site's paper, ink and
/// type. Channels are told apart by lightness and named in each legend.
const REPORT_SKIN: &str = r##"
:root{--page:#fff;--surface:#fff;--ink:#0b0b0b;--ink2:#3b3b3b;--rule:rgb(11 11 11/.13);--s-rocm:#0b0b0b;--s-vulkan:#8a8a85;--warn:#c42d0b;--crit:#c42d0b;--good:#0b0b0b}
body{font-size:16px}
main{counter-reset:sec;max-width:var(--max);padding:clamp(1.6rem,9vh,5.5rem) var(--m) 0}
h1+.sub{max-width:52em}
h1{font-weight:760;font-size:clamp(36px,5.4vw,84px);letter-spacing:-.052em;line-height:.92;margin:1.1rem 0 1rem -.03em;text-wrap:balance;animation:rise .9s var(--ex) .06s both}
h2{counter-increment:sec;display:flex;gap:.8rem;margin:var(--sec) 0 1.4rem;padding-top:.55rem;box-shadow:inset 0 1.5px 0 var(--ink);font:400 12px/1.45 var(--mono);color:var(--ink-2)}
h2::before{content:counter(sec,decimal-leading-zero);color:var(--sig-d)}
h3{font-weight:700;font-size:19px;letter-spacing:-.02em;margin:0 0 .3rem}
.sub{color:var(--ink2);font-size:15px;max-width:46em}h2+.sub{margin:-.4rem 0 1rem}
.card{background:none;border:0;border-radius:0;padding:.9rem 0 0;margin:1.6rem 0 0;box-shadow:inset 0 1px 0 var(--rule)}
.grid{gap:0 var(--g)}.tiles{gap:1.6rem var(--g);margin-top:2.4rem}.tiles .card{margin:0}
h2+.card{box-shadow:none;padding-top:0}.wrap+.sub{margin-top:1rem}
.tile>span:first-child{font:400 12px/1.5 var(--mono);color:var(--ink2)}
.tile b{font-weight:700;font-size:clamp(40px,3.8vw,60px);letter-spacing:-.05em;line-height:.9;margin:.8rem 0 .7rem;font-variant-numeric:normal}
.tile b small{font:400 12px var(--mono)!important;letter-spacing:0;color:#6f6f6f;margin-left:6px}.tile span{font-size:14px}
th{font:400 12px/1.4 var(--mono);color:var(--ink);padding:.6rem 12px .6rem 0;vertical-align:bottom}
td{font:400 13px/1.3 var(--mono);padding:.6rem 12px .6rem 0}
th,td{border-bottom:0;box-shadow:inset 0 -1px 0 var(--rule)}tr:first-child th{box-shadow:inset 0 1.5px 0 var(--ink),inset 0 -1px 0 var(--ink)}td:first-child{font:500 14px/1.3 var(--sans)}
svg text{font-family:var(--mono);font-size:11px}
.legend{font:400 12px/1.6 var(--mono);flex-wrap:wrap}.legend i{width:16px;height:8px;border-radius:0;vertical-align:middle}
details{margin-top:14px}summary{display:inline-flex;align-items:center;min-height:32px;font-size:14px;font-weight:500;color:var(--ink);list-style:none;padding-bottom:1px;background:linear-gradient(var(--ink),var(--ink)) 0 100%/100% 1px no-repeat}summary::-webkit-details-marker{display:none}
.badge{font:400 11.5px/1.4 var(--mono);border:0;border-radius:0;box-shadow:inset 0 0 0 1px var(--rule);padding:3px 8px;white-space:normal}
"##;

/// Reveal on scroll, as lapla.si's main.js does: a block marked `rv` rises into place when it comes
/// into view, at most eight at a time 40 ms apart; the dial's needles wait until the dial is seen.
/// Without scripts or with reduced motion everything is simply there.
const JS_REVEAL: &str = r##"(function(){var d=document,r=d.documentElement;r.classList.add('motion-ready');
var els=[].slice.call(d.querySelectorAll('.rv,.dial'));
if(!('IntersectionObserver' in window)){els.forEach(function(e){e.classList.add('in')});return}
var io=new IntersectionObserver(function(es){es.filter(function(e){return e.isIntersecting}).sort(function(a,b){return a.boundingClientRect.top-b.boundingClientRect.top||a.boundingClientRect.left-b.boundingClientRect.left}).forEach(function(e,i){var t=e.target;t.style.transitionDelay=Math.min(i,8)*40+'ms';t.classList.add('in');t.addEventListener('transitionend',function(){t.style.transitionDelay=''},{once:true});io.unobserve(t)})},{rootMargin:'0px 0px -8% 0px'});
els.forEach(function(e){io.observe(e)})})();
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
var f=d.getElementById('f'),lists=q(d,'ol.rows[data-col]');if(!f||!lists.length)return;
d.documentElement.classList.add('js');
var list=lists[0],items=q(list,'li'),count=d.getElementById('count'),empty=d.getElementById('empty'),none=d.getElementById('none'),abouts=q(f,'[data-about]'),cmp=d.getElementById('cmp'),cmpt=d.getElementById('cmpt'),go=d.getElementById('cmpgo'),boxes=q(d,'input.pk'),E=f.elements;
var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches||!list.animate;
var M={tps:{dir:-1,u:'tokens/s'},ttft:{dir:1,u:'s to first word'},peak:{dir:-1,u:'tokens/s in total'}};
var KEYS=['col','model','backend','gpu','sort'];
function at(e,k){return e.getAttribute('data-'+k)||''}
function nm(e,k){var v=parseFloat(at(e,k));return isFinite(v)?v:null}
function apply(move){
// The two columns are two lists; the filters apply to the one shown.
var col=E.col.value||'fixed',next=lists.filter(function(l){return at(l,'col')===col})[0]||lists[0],switched=next!==list;
if(switched){move=false;list=next;items=q(list,'li').filter(function(e){return!e.classList.contains('ghost')})}
lists.forEach(function(l){l.hidden=l!==list});abouts.forEach(function(p){p.hidden=at(p,'about')!==col});
var model=E.model.value,backend=E.backend.value,gpu=E.gpu.value,sort=E.sort.value,key=M[sort]?sort:'tps',m=M[key],vis=[],max=0,was=null;
var lr=null;if(move&&!still){list.classList.add('still');lr=list.getBoundingClientRect();was=items.map(function(e){return e.hidden?null:e.getBoundingClientRect()})}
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
if(switched&&!still&&vis.length)list.animate([{opacity:0,transform:'translateY(10px)'},{opacity:1,transform:'none'}],{duration:360,easing:'cubic-bezier(.16,1,.3,1)'});
if(none)none.hidden=!(items.length===0&&at(none,'none')===col);
// A column with no result has nothing to filter.
q(f,'.fr').forEach(function(r){if(!r.classList.contains('tabs'))r.hidden=items.length===0});
empty.hidden=vis.length>0||items.length===0;
count.textContent=vis.length===items.length?'':vis.length+' of '+items.length+' shown';
if(was){var H=window.innerHeight,off=function(o){return!o||o.bottom<0||o.top>H};
// A row that leaves fades where it stood while the others move; one that arrives from out of view
// rises the last few pixels into place, so no frame shows an empty list.
items.forEach(function(e,i){var o=was[i];if(!e.hidden||off(o))return;var g=e.cloneNode(true);g.hidden=false;g.classList.add('ghost','in');g.setAttribute('aria-hidden','true');g.inert=true;
q(g,'input').forEach(function(x){x.disabled=true;x.removeAttribute('name')});g.style.top=(o.top-lr.top)+'px';list.appendChild(g);
g.animate([{opacity:1,transform:'none'},{opacity:0,transform:'translateY(-8px)'}],{duration:220,easing:'cubic-bezier(.4,0,1,1)',fill:'forwards'}).finished.then(function(){g.remove()},function(){g.remove()})});
items.forEach(function(e,i){if(e.hidden)return;var b=e.getBoundingClientRect(),o=was[i],from=off(o);
if((b.bottom<0||b.top>H)&&from)return;
var dy=from?16:o.top-b.top;if(!from&&!dy)return;
e.animate([{transform:'translateY('+dy+'px)',opacity:from?0:1},{transform:'none',opacity:1}],{duration:from?440:520,delay:from?170:0,fill:'backwards',easing:'cubic-bezier(.16,1,.3,1)'})})}
}
function set(k,v){var c=E[k],i;if(c.options){for(i=0;i<c.options.length;i++)if(c.options[i].value===v)c.selectedIndex=i}else q(f,'input[name="'+k+'"]').forEach(function(r){if(r.value===v)r.checked=true})}
function save(){
var p=[];KEYS.forEach(function(k){var v=E[k].value;if(v&&!(k==='sort'&&v==='tps')&&!(k==='col'&&v==='fixed'))p.push(k+'='+encodeURIComponent(v))});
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
show(on.length>0);
cmpt.textContent=on.length+' selected'+(on.length<2?'. Pick two to four of the same model.':' · '+model);
if(on.length>=2){go.setAttribute('href','compare.html#r='+on.map(function(b){return encodeURIComponent(b.value)}).join(','));go.removeAttribute('aria-disabled')}
else{go.removeAttribute('href');go.setAttribute('aria-disabled','true')}
}
function show(v){clearTimeout(show.t);if(v){var was=cmp.hidden;cmp.hidden=false;if(was)requestAnimationFrame(function(){requestAnimationFrame(function(){cmp.classList.add('on')})});else cmp.classList.add('on')}
else if(!cmp.hidden){cmp.classList.remove('on');show.t=setTimeout(function(){cmp.hidden=true},still?0:160)}}
f.addEventListener('submit',function(e){e.preventDefault()});
f.addEventListener('change',function(){apply(true);save()});
d.getElementById('reset').addEventListener('click',function(){var c=E.col.value;f.reset();set('col',c);apply(true);save()});
d.getElementById('cmpx').addEventListener('click',function(){boxes.forEach(function(b){b.checked=false});picked()});
boxes.forEach(function(b){b.addEventListener('change',picked)});
window.addEventListener('hashchange',function(){if(location.hash.indexOf('=')>=0){f.reset();load();apply(true)}});
load();apply(false);picked();
})();"##;

/// The replay at the top of the board. It plays once the lanes are in view, pauses while they are
/// out of view or the tab is hidden, and replays on request. The words come from the first lane,
/// cut into pieces the size of a token as the test of `RACE_REPLY` does.
const JS_RACE: &str = r##"(function(){
var fg=d.querySelector('.ra');if(!fg)return;
d.documentElement.classList.add('js');
var sets=q(fg,'.ra-set'),dial=fg.querySelector('.ra-d'),go=fg.querySelector('.ra-go'),pills=q(fg,'.ra-sets input'),N=256,TOK=[];
var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches||!window.requestAnimationFrame;
var src=fg.querySelector('.ra-tx');
((src&&src.textContent)||'').replace(/\s?[A-Za-z]+|\s?\d|\s?[^\sA-Za-z\d]/g,function(m){var sp=m.charAt(0)===' '?' ':'',w=sp?m.slice(1):m,i,k,n;
if(/^[A-Za-z]{7,}$/.test(w)){k=Math.ceil(w.length/5);n=Math.ceil(w.length/k);for(i=0;i<w.length;i+=n)TOK.push((i?'':sp)+w.slice(i,i+n))}else TOK.push(m);return m});
var ICON={Play:'<svg width=12 height=12 viewBox="0 0 12 12" aria-hidden=true><path fill=currentColor d="M2.5 1.2v9.6L10.6 6z"/></svg>',
Pause:'<svg width=12 height=12 viewBox="0 0 12 12" aria-hidden=true><path fill=currentColor d="M2.2 1.2h2.8v9.6H2.2zM7 1.2h2.8v9.6H7z"/></svg>',
Replay:go.lastElementChild.innerHTML};
var lanes=[],T=1,Tend=0,mk=null,acc=0,t0=0,raf=0,run=false,done=false,auto=false,shown='';
function label(s){go.firstElementChild.textContent=s;go.lastElementChild.innerHTML=ICON[s==='Resume'?'Play':s]}
function clock(t){var s=t.toFixed(1);if(s===shown)return;shown=s;dial.innerHTML=s.split('').map(function(c){return c==='.'?'<i>.</i>':'<b>'+c+'</b>'}).join('')}
function use(k){sets.forEach(function(s,i){s.hidden=i!==k});var c=sets[k];T=+c.getAttribute('data-t');mk=c.querySelector('.ra-mk');
lanes=q(c,'.ra-l').map(function(e){var ft=+e.getAttribute('data-ft'),v=+e.getAttribute('data-tps');return{e:e,ft:ft,v:v,end:ft+(N-1)/v,tx:e.querySelector('.ra-tx'),w:e.querySelector('.ra-w'),r:e.querySelector('.ra-r'),s:e.querySelector('.ra-s'),n:-1,say:''}});
Tend=Math.max.apply(null,lanes.map(function(l){return l.end}))}
function render(t,idle){clock(t);lanes.forEach(function(l){var n=t<l.ft?0:Math.min(N,Math.floor((t-l.ft)*l.v)+1),say;
if(n!==l.n){l.tx.textContent=TOK.slice(0,n).join('');l.n=n}
l.w.style.transform='scaleX('+(l.ft>0?Math.min(1,t/l.ft):1).toFixed(4)+')';
l.r.style.transform='scaleX('+(t<=l.ft?0:Math.min(1,(t-l.ft)/(l.end-l.ft))).toFixed(4)+')';
say=idle?'first word after '+l.ft.toFixed(2)+' s':t<l.ft?'reading the prompt':n<N?'writing · '+n+' of '+N:'done at '+l.end.toFixed(1)+' s';
if(say!==l.say){l.s.textContent=say;l.say=say;l.e.classList.toggle('wait',!idle&&t<l.ft);l.e.classList.toggle('done',n>=N)}});
if(mk)mk.style.setProperty('--p',(Math.min(t,T)/T).toFixed(4))}
function frame(now){var t=Math.min(acc+(now-t0)/1000,Tend);render(t);
if(t>=Tend){run=false;done=true;raf=0;label('Replay');fg.classList.remove('live');return}raf=requestAnimationFrame(frame)}
function play(){if(done){acc=0;done=false}fg.classList.add('live');run=true;auto=false;t0=performance.now();label('Pause');cancelAnimationFrame(raf);raf=requestAnimationFrame(frame)}
function pause(){if(!run)return;acc+=(performance.now()-t0)/1000;run=false;cancelAnimationFrame(raf);raf=0;label('Resume')}
function stop(){if(raf)cancelAnimationFrame(raf);raf=0;acc=0;run=false;done=false;auto=false}
go.addEventListener('click',function(){if(run)pause();else play()});
pills.forEach(function(p){p.addEventListener('change',function(){var k=+p.value,old=fg.querySelector('.ra-set:not([hidden]) .ra-lanes'),a;stop();
function swap(){use(k);if(still){render(Tend);done=true;fg.classList.remove('live');label('Replay');return}
render(0,true);fg.classList.add('live');label('Play');var c=sets[k].querySelector('.ra-lanes');
if(c.animate)c.animate([{opacity:0,transform:'translateY(10px)'},{opacity:1,transform:'none'}],{duration:420,easing:'cubic-bezier(.16,1,.3,1)'});setTimeout(function(){if(!run&&!done&&!acc)play()},380)}
if(still||!old||!old.animate){swap();return}
a=old.animate([{opacity:1},{opacity:0}],{duration:160,easing:'cubic-bezier(.4,0,1,1)',fill:'forwards'});
a.onfinish=function(){swap();a.cancel()}})});
d.addEventListener('visibilitychange',function(){if(d.hidden&&run){pause();auto=true}else if(!d.hidden&&auto)play()});
use(0);
if(still){done=true;return}
render(0,true);fg.classList.add('live');label('Play');
if(!('IntersectionObserver' in window)){setTimeout(play,600);return}
var seen=false;new IntersectionObserver(function(es){var v=es[0].isIntersecting;
if(v&&!seen){seen=true;setTimeout(function(){if(!run&&!done&&!acc)play()},600)}
else if(!v&&run){pause();auto=true}else if(v&&auto)play()},{threshold:.25}).observe(fg);
})();
"##;

const JS_COMPARE: &str = r##"(function(){
var src=d.getElementById('arena-data'),out=d.getElementById('out'),pm=d.getElementById('pm'),pl=d.getElementById('pl'),ph=d.getElementById('ph');if(!src||!out)return;
var rows=[];try{rows=JSON.parse(src.textContent).rows||[]}catch(e){}
d.documentElement.classList.add('js');
var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches||!out.animate;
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
sel.forEach(function(r,i){var v=vals[ci][i],row=barRow(L[i],'',shade(i),v,max,L[i]+' · '+name(r)+', '+c.label+': '+(v==null?'no measurement':fmt(v)+' '+unit)),b=row.querySelector('.bar');if(b)b.setAttribute('data-k',title+'|'+c.k+'|'+r.id);g.appendChild(row)});box.appendChild(g)});
card.appendChild(box);
var det=el('details');det.appendChild(el('summary',null,'Table'));
det.appendChild(table(['Request'].concat(sel.map(function(r,i){return L[i]})),cats.map(function(c,ci){return[c.label].concat(vals[ci].map(function(v){return v==null?'–':fmt(v)}))})));
card.appendChild(det);return card}
function keys(field,cmpf){var k=[];sel.forEach(function(r){Object.keys(r[field]||{}).forEach(function(x){if(k.indexOf(x)<0)k.push(x)})});return k.sort(cmpf)}
function render(){
var prev=Object.create(null);q(out,'.bar[data-k]').forEach(function(b){prev[b.getAttribute('data-k')]=b.getBoundingClientRect().width});
draw();if(still)return;var n=0;
q(out,'.bar[data-k]').forEach(function(b){var w=b.getBoundingClientRect().width,p=prev[b.getAttribute('data-k')];if(!(w>0))return;var from=p==null?0:p/w;if(Math.abs(from-1)<.01)return;
b.animate([{transform:'scaleX('+from.toFixed(4)+')'},{transform:'none'}],{duration:p==null?480:360,delay:p==null?Math.min(n++,8)*20:0,fill:'backwards',easing:'cubic-bezier(.16,1,.3,1)'})})}
function draw(){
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_page_says_the_project_is_not_amds() {
        let f = footer("n", "data.json");
        assert!(f.contains("<p class=ft-legal>amd-ai-bench is an independent project. It is not made, endorsed or supported by AMD."), "{f}");
        assert!(crate::report::render(&json!({"gpu_label": "g", "cells": [], "probe": {}})).contains(crate::report::INDEPENDENT));
    }

    #[test]
    fn least_power_compares_readings_of_one_kind() {
        let r = |backend: &str, w: f64, scope: &str| json!({"model": "m", "backend": backend, "tokens_per_second": 40.0, "mean_power_w": w, "power_scope": scope});
        // A discrete card's own 60 W is not less than a whole chip's 90 W: package readings win.
        let h = highlights(&[r("vulkan", 90.0, "package"), r("rocm", 60.0, "card"), r("cpu", 95.0, "package")], &[]);
        assert!(h.contains(">90<small>watts") && h.contains("CPU, GPU and the rest of the chip together"), "{h}");
        let h = highlights(&[r("rocm", 60.0, "card"), r("vulkan", 75.0, "unknown")], &[]);
        assert!(h.contains(">60<small>watts") && h.contains("graphics card's own power reading"), "{h}");
    }

    #[test]
    fn the_replay_writes_a_whole_reply_and_names_who_finished_first() {
        // The page's cut: a word with the space before it, a digit or a mark; a word of seven
        // letters or more is split into pieces of at most five.
        let b = RACE_REPLY.as_bytes();
        let (mut i, mut n) = (0, 0);
        while i < b.len() {
            if b[i] == b' ' {
                i += 1;
            }
            if i < b.len() && b[i].is_ascii_alphabetic() {
                let w = i;
                while i < b.len() && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let len = i - w;
                n += if len >= 7 { len.div_ceil(len.div_ceil(len.div_ceil(5))) } else { 1 };
            } else if i < b.len() {
                i += 1;
                n += 1;
            }
        }
        assert_eq!(n, RACE_TOKENS);
        assert!(JS_RACE.contains(&format!("N={RACE_TOKENS},")));

        let r = |id: &str, model: &str, backend: &str, tps: f64, ft: f64| json!({"id": id, "model": model, "backend": backend, "gpu": "Radeon <X>", "tokens_per_second": tps, "first_token_seconds": ft});
        let rows = [r("a", "big", "vulkan", 10.81, 8.2), r("b", "big", "rocm", 10.79, 7.05), r("c", "small", "rocm", 40.0, 1.7), r("d", "none", "rocm", 30.0, f64::NAN)];
        let mut sorted: Vec<&Value> = rows.iter().collect();
        sorted.sort_by(by_speed);
        let h = race(&sorted);
        // Two lanes first (one per model; the result without a first-word time is left out), then
        // the larger model's two engines, where ROCm finishes first for starting sooner.
        assert_eq!(h.matches("class=ra-set ").count(), 2);
        assert!(h.contains("First to finish: small on llama.cpp with ROCm, at 8.1 s. The last lane finished at 31.8 s."), "{h}");
        assert!(h.contains("First to finish: big on llama.cpp with ROCm, at 30.7 s."), "{h}");
        assert!(h.contains("<span>Each model&#39;s fastest</span>") && h.contains("value=\"1\"><span>big</span>"));
        assert!(h.contains(RACE_REPLY) && h.matches(RACE_REPLY).count() == 2, "only the lanes shown first carry the words");
        assert!(!h.contains("Radeon <X>") && !h.contains("Radeon &lt;X&gt;"), "one GPU: lanes do not repeat it");
        assert_eq!(race(&[]), "");
    }
}
