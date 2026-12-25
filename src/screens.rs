//! Full-screen pages around a run: the summary once it has finished, and the share card.
//!
//! Everything here is built from the finished result document, so the page, the card and the
//! Markdown table can never disagree with report.html.

use crate::report::backend_label;
use crate::ui::{self, bar, boxed, clean, hjoin, pad, Ramp};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

const SITE: &str = "ezcook.de/amd-ai-bench";
const HEADLINE: &str = "2048/256";

/// One measured model on one engine, reduced to what the pages show.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub model: String,
    pub backend: String,
    pub ok: bool,
    pub tps: Option<f64>,
    pub first: Option<f64>,
    pub watts: Option<f64>,
    pub per_watt: Option<f64>,
    pub score: Option<f64>,
    pub vram: Option<f64>,
    pub best_total: Option<(u64, f64)>,
    pub levels: Vec<(u64, f64)>,
    pub placement: String,
}

pub fn rows(doc: &Value) -> Vec<Row> {
    doc["cells"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            let single = &c["single"][HEADLINE];
            let mut levels: Vec<(u64, f64)> = c["concurrency"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.parse().ok()?, v["aggregate"]["output_token_throughput"].as_f64()?))).collect();
            levels.sort_by_key(|l| l.0);
            let verdict = c["evidence"]["verdict"].as_str().unwrap_or("");
            let share = c["evidence"]["placement"]["gpu_share"].as_f64();
            Row {
                model: c["model"].as_str().unwrap_or("").to_string(),
                backend: c["backend"].as_str().unwrap_or("").to_string(),
                ok: c["status"] == "complete",
                tps: single["output_token_throughput_per_user"]["median"].as_f64(),
                first: single["time_to_first_token"]["median"].as_f64(),
                watts: c["efficiency"]["mean_power_w"].as_f64(),
                per_watt: c["efficiency"]["tokens_per_second_per_watt"].as_f64(),
                score: c["score"].as_f64(),
                vram: c["memory"]["vram_used_peak_gib"].as_f64(),
                best_total: levels.iter().cloned().fold(None, |m: Option<(u64, f64)>, l| if m.is_some_and(|x| x.1 >= l.1) { m } else { Some(l) }),
                levels,
                placement: match (verdict, share) {
                    ("full_offload", _) => "fully on the GPU".into(),
                    ("full_offload_with_caveats", _) => "on the GPU, with caveats".into(),
                    (_, Some(s)) if s >= 0.999 => "engine says all on GPU".into(),
                    (_, Some(s)) => format!("engine says {:.0}% on GPU", s * 100.0),
                    (v, _) => v.replace('_', " "),
                },
            }
        })
        .collect()
}

/// Sentences the data supports. A difference under 3% is not called a difference.
pub fn findings(rows: &[Row]) -> Vec<(u8, String)> {
    let mut out = Vec::new();
    let mut models: Vec<&str> = rows.iter().map(|r| r.model.as_str()).collect();
    models.dedup();
    for model in models {
        let mut mine: Vec<&Row> = rows.iter().filter(|r| r.model == model && r.ok && r.tps.is_some()).collect();
        mine.sort_by(|a, b| b.tps.partial_cmp(&a.tps).unwrap_or(std::cmp::Ordering::Equal));
        if let [a, b, ..] = mine[..] {
            let gain = (a.tps.unwrap() / b.tps.unwrap() - 1.0) * 100.0;
            if gain >= 3.0 {
                out.push((0, format!("{} is {gain:.0}% faster than {} on {model}", backend_label(&a.backend), backend_label(&b.backend))));
            } else {
                out.push((0, format!("{} and {} are within {:.0}% on {model}", backend_label(&a.backend), backend_label(&b.backend), gain.ceil().max(1.0))));
            }
        }
        let mut eff: Vec<&Row> = mine.iter().cloned().filter(|r| r.per_watt.is_some()).collect();
        eff.sort_by(|a, b| b.per_watt.partial_cmp(&a.per_watt).unwrap_or(std::cmp::Ordering::Equal));
        if let [a, b, ..] = eff[..] {
            let gain = (a.per_watt.unwrap() / b.per_watt.unwrap() - 1.0) * 100.0;
            if gain >= 3.0 {
                out.push((0, format!("{} gives {gain:.0}% more tokens per watt on {model}", backend_label(&a.backend))));
            }
        }
        if let Some(r) = mine.first() {
            // The first level after which more users add under 5% is where sharing stops paying.
            if let Some(w) = r.levels.windows(2).find(|w| w[1].1 < w[0].1 * 1.05) {
                out.push((0, if w[0].0 == 1 { format!("a second user at once adds nothing on {}", backend_label(&r.backend)) } else { format!("more than {} users at once add nothing on {}", w[0].0, backend_label(&r.backend)) }));
            } else if let (Some(one), Some(best)) = (r.levels.first(), r.best_total) {
                if best.0 > one.0 {
                    out.push((0, format!("{} users together get {:.1}x the output of one on {}", best.0, best.1 / one.1, backend_label(&r.backend))));
                }
            }
        }
    }
    for r in rows.iter().filter(|r| !r.ok) {
        out.push((1, format!("{} on {} did not finish", r.model, backend_label(&r.backend))));
    }
    out.truncate(6);
    out
}

fn num(v: Option<f64>, digits: usize, unit: &str) -> String {
    v.map_or("–".to_string(), |v| format!("{v:.digits$}{unit}"))
}

fn ramp_of(backend: &str) -> &'static Ramp {
    let b = backend.to_lowercase();
    if b.contains("npu") {
        &ui::COOL
    } else if b.contains("rocm") {
        &[(0x7a, 0x1a, 0x1a), (0xf0, 0x52, 0x4f), (0xff, 0xa0, 0x9a)]
    } else if b.contains("cpu") {
        &ui::GREEN
    } else {
        &ui::ORANGE
    }
}

/// The table as Markdown, for a post or an issue.
pub fn markdown(doc: &Value) -> String {
    let mut s = format!("**{}** · amd-ai-bench {}\n\n| Model | Engine | Tokens/s | First token | Power | Tokens/s per W | Score |\n|---|---|---:|---:|---:|---:|---:|\n", doc["gpu_label"].as_str().unwrap_or(""), doc["tool_version"].as_str().unwrap_or(""));
    for r in rows(doc) {
        let _ = writeln!(s, "| {} | {} | {} | {} | {} | {} | {} |", r.model, backend_label(&r.backend), num(r.tps, 1, ""), num(r.first, 2, " s"), num(r.watts, 0, " W"), num(r.per_watt, 2, ""), num(r.score, 0, ""));
    }
    s.push_str("\nOne user, 2,048 tokens in, 256 out. Power is the chip's own package reading, not outlet power.\n");
    s
}

/// The summary page for a terminal `w` columns wide.
/// A few characters for the steps rail when an extra test ends: its one number.
pub fn brief(name: &str, v: &Value) -> String {
    let largest = |v: &Value| v["sizes"].as_object().and_then(|m| m.iter().filter_map(|(k, e)| Some((k.parse::<u64>().ok()?, e))).max_by_key(|x| x.0).map(|(k, e)| (k, e.clone())));
    let text = match name {
        "quality" => v["overall"]["correct"].as_u64().zip(v["overall"]["items"].as_u64()).map(|(c, n)| format!("{c}/{n}")),
        "sustained" => v["retention"].as_f64().map(|r| format!("{:.0}% kept", r * 100.0)),
        "context" => largest(v).and_then(|(k, e)| Some(format!("{}k {:.1}s", k / 1024, e["cold"]["time_to_first_token"]["median"].as_f64()?))),
        "conversation" => v["turns"].as_array().and_then(|t| t.last()).and_then(|t| Some(format!("{:.2} s", t["time_to_first_token"]["median"].as_f64()?))),
        "shapes" => v["shapes"]["short"]["levels"].as_object().and_then(|m| m.values().filter_map(|l| l["aggregate"]["output_token_throughput"].as_f64()).reduce(f64::max)).map(|t| format!("{t:.1} short")),
        "replay" => v["scenarios"][0]["requests_per_minute"].as_f64().map(|r| format!("{r:.1}/min")),
        "llamabench" => v["results"]["tg128"]["tokens_per_second"].as_f64().map(|t| format!("{t:.1}")),
        "sweep" => v["fastest_generation"]["generate_tokens_per_second"].as_f64().map(|t| format!("{t:.1} best")),
        _ => None,
    };
    text.unwrap_or_else(|| "done".into())
}

/// What the extra tests found, one plain sentence each, for the summary page.
pub fn extras(doc: &Value) -> Vec<(u8, String)> {
    let mut out = Vec::new();
    let cells: Vec<&Value> = doc["cells"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let many = cells.len() > 1;
    for c in cells {
        let on = if many { format!(" on {}", backend_label(c["backend"].as_str().unwrap_or(""))) } else { String::new() };
        if let Some((right, n)) = c["quality"]["overall"]["correct"].as_u64().zip(c["quality"]["overall"]["items"].as_u64()) {
            out.push((0, format!("{right} of {n} graded questions answered right{on}")));
        }
        if let Some((read, write)) = c["phases"]["read_prompt"]["soc_power_mean_w"].as_f64().zip(c["phases"]["write_reply"]["soc_power_mean_w"].as_f64()) {
            out.push((0, format!("draws {read:.0} W reading a prompt and {write:.0} W writing the reply{on}")));
        }
        if let Some(kept) = c["sustained"]["retention"].as_f64() {
            let minutes = c["sustained"]["seconds"].as_u64().unwrap_or(0) / 60;
            out.push((if kept >= 0.95 { 0 } else { 1 }, format!("kept {:.0}% of its speed over {minutes} minutes of non-stop writing{on}", (kept * 100.0).min(100.0))));
        }
        let sizes = c["context"]["sizes"].as_object().and_then(|m| m.iter().filter_map(|(k, e)| Some((k.parse::<u64>().ok()?, e))).max_by_key(|x| x.0));
        if let Some((cold, warm)) = sizes.and_then(|(_, e)| e["cold"]["time_to_first_token"]["median"].as_f64().zip(e["cached"]["time_to_first_token"]["median"].as_f64())) {
            let k = sizes.map_or(0, |s| s.0 / 1024);
            // A second send that waits about as long as the first was read again from the start.
            let follow = sizes.and_then(|(_, e)| e["follow_up"]["time_to_first_token"]["median"].as_f64());
            if let Some(f) = follow.filter(|f| *f < cold * crate::endpoint::REUSED_BELOW && warm >= cold * crate::endpoint::REUSED_BELOW) {
                out.push((1, format!("an input of {k}k tokens waits {cold:.1} s for the first word and {warm:.1} s when sent again unchanged, but {f:.2} s for a follow-up question{on}")));
            } else if warm >= cold * crate::endpoint::REUSED_BELOW {
                out.push((1, format!("an input of {k}k tokens waits {cold:.1} s for the first word, and {warm:.1} s when sent again: nothing is reused{on}")));
            } else {
                out.push((0, format!("an input of {k}k tokens waits {cold:.1} s for the first word, {warm:.2} s once it is cached{on}")));
            }
        }
        // The highest level every shape reached: what the requests look like decides the total.
        let by = &c["concurrency_shapes"]["shapes"];
        let top = by["short"]["levels"].as_object().and_then(|m| m.keys().filter_map(|k| k.parse::<u64>().ok()).max());
        let total = |v: &Value| v["aggregate"]["output_token_throughput"].as_f64();
        if let Some((n, short, shared)) = top.and_then(|n| Some((n, total(&by["short"]["levels"][n.to_string()])?, total(&by["shared"]["levels"][n.to_string()])?))) {
            let long = total(&c["concurrency"][n.to_string()]).map_or(String::new(), |l| format!(", {l:.0} with a new long prompt each time"));
            let kept = by["shared"]["levels"][n.to_string()]["kept_tokens_per_request"].as_f64().zip(by["shared"]["input_tokens"].as_f64()).map_or(String::new(), |(k, i)| format!(" ({k:.0} of {i:.0} tokens kept)"));
            let system = total(&by["system"]["levels"][n.to_string()]).map_or(String::new(), |s| {
                let kept = by["system"]["levels"][n.to_string()]["kept_tokens_per_request"].as_f64().map_or(String::new(), |k| format!(" ({k:.0} kept)"));
                format!(", {s:.0} with that start as the system message{kept}")
            });
            out.push((1, format!("{n} at once write {short:.0} tokens/s in total with short prompts{long}, {shared:.0} when the long prompts share their start{kept}{system}{on}")));
        }
        if let Some(t) = c["conversation"]["turns"].as_array().filter(|t| t.len() > 1) {
            if let Some((a, b)) = t[0]["time_to_first_token"]["median"].as_f64().zip(t[t.len() - 1]["time_to_first_token"]["median"].as_f64()) {
                out.push((0, format!("in a {}-turn chat the wait goes from {a:.2} s to {b:.2} s{on}", t.len())));
            }
        }
    }
    out
}

/// The embedding test's results, one line per model and engine. The header line comes first.
fn embedding_rows(doc: &Value, name_w: usize) -> Vec<String> {
    let entries: Vec<&Value> = doc["embeddings"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let speed = |e: &Value, size: &str, batch: &str| e["workloads"][size]["batches"][batch]["input_tokens_per_second"].as_f64();
    let top = entries.iter().filter_map(|e| speed(e, "passage", "8")).fold(1.0, f64::max);
    let mut out = vec![format!("{{d:{}{}{}{}{}}}", pad("model · engine", name_w + 2), pad("tokens/s, paragraphs x8", 26), pad("texts/s", 9), pad("short x32", 11), "long x1")];
    for e in entries {
        let backend = e["backend"].as_str().unwrap_or("");
        let label = pad(&format!("{} · {}", clean(e["model"].as_str().unwrap_or("")), channel(backend)), name_w + 2);
        if e["status"] != "complete" {
            out.push(format!("{label}{{r:did not finish}}"));
            continue;
        }
        out.push(format!(
            "{label}{} {{b:{:>6}}}   {}{}{}",
            bar(speed(e, "passage", "8").unwrap_or(0.0) / top, 16, ramp_of(backend), '█', ' '),
            num(speed(e, "passage", "8"), 0, ""),
            pad(&num(e["workloads"]["passage"]["batches"]["8"]["texts_per_second"].as_f64(), 1, ""), 9),
            pad(&num(speed(e, "short", "32"), 0, ""), 11),
            num(speed(e, "long", "1"), 0, "")
        ));
    }
    out
}

/// How an image engine reaches the hardware, as a reader says it.
fn channel(backend: &str) -> String {
    match backend {
        "rocm" => "ROCm".into(),
        "vulkan" => "Vulkan".into(),
        other => clean(other),
    }
}

/// The image test's results, one line per model and engine. The header line comes first.
fn picture_rows(doc: &Value, name_w: usize) -> Vec<String> {
    let entries: Vec<&Value> = doc["image_generation"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let each = |e: &Value| e["seconds_per_image"]["median"].as_f64();
    let slowest = entries.iter().filter_map(|e| each(e)).fold(0.1, f64::max);
    let mut out = vec![format!("{{d:{}{}{}{}{}{}}}", pad("model · reached through", name_w + 2), pad("seconds each", 24), pad("steps/s", 9), pad("first", 9), pad("power", 8), "energy each")];
    for e in entries {
        let backend = e["backend"].as_str().unwrap_or("");
        let label = pad(&format!("{} · {}", clean(e["model"].as_str().unwrap_or("")), channel(backend)), name_w + 2);
        if e["status"] != "complete" {
            out.push(format!("{label}{{r:did not finish}}"));
            continue;
        }
        out.push(format!(
            "{label}{} {{b:{:>5}}}  {}{}{}{}",
            bar(each(e).unwrap_or(0.0) / slowest, 16, ramp_of(backend), '█', ' '),
            num(each(e), 2, ""),
            pad(&num(e["steps_per_second"]["median"].as_f64(), 2, ""), 9),
            pad(&num(e["first_image_seconds"].as_f64(), 1, " s"), 9),
            pad(&num(e["energy"]["mean_power_w"].as_f64(), 0, " W"), 8),
            num(e["energy"]["joules_per_image"].as_f64(), 0, " J")
        ));
    }
    out
}

pub fn summary(doc: &Value, folder: &str, w: usize, copied: bool) -> Vec<String> {
    let w = w.clamp(80, 116);
    let rows = rows(doc);
    let top = rows.iter().filter_map(|r| r.tps).fold(1.0, f64::max);
    let images: Vec<&Value> = doc["image_generation"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let vectors_all: Vec<&Value> = doc["embeddings"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let done = rows.iter().filter(|r| r.ok).count() + images.iter().chain(vectors_all.iter()).filter(|e| e["status"] == "complete").count();
    let mut out = vec![pad(&format!(" {{r:◆}} {{b:amd-ai-bench}}  {{g:finished}}  {{b:{}}}  {{d:{} of {} cells complete · run {}}}", clean(doc["gpu_label"].as_str().unwrap_or("")), done, rows.len() + images.len() + vectors_all.len(), clean(doc["run_id"].as_str().unwrap_or(""))), w)];
    let name_w = w.saturating_sub(86).clamp(18, 28);
    let barw = 16;
    let mut table = vec![format!("{{d:{}{}{}{}{}{}{}}}", pad("model · engine", name_w + 2), pad("tokens/s", barw + 8), pad("first", 9), pad("power", 8), pad("per W", 7), pad("score", 7), "where it ran")];
    let mut last = "";
    for r in &rows {
        if r.model != last {
            table.push(format!("{{b:{}}}", clean(&r.model)));
            last = &r.model;
        }
        let label = pad(&format!("  {}", clean(&backend_label(&r.backend))), name_w + 2);
        if !r.ok {
            table.push(format!("{label}{{r:did not finish}}"));
            continue;
        }
        table.push(format!(
            "{label}{} {{b:{:>5}}}  {}{}{}{}{{d:{}}}",
            bar(r.tps.unwrap_or(0.0) / top, barw, ramp_of(&r.backend), '█', ' '),
            num(r.tps, 1, ""),
            pad(&num(r.first, 2, " s"), 9),
            pad(&num(r.watts, 0, " W"), 8),
            pad(&num(r.per_watt, 2, ""), 7),
            pad(&num(r.score, 0, ""), 7),
            clean(&r.placement)
        ));
    }
    let h = table.len();
    if !rows.is_empty() {
        out.extend(boxed(" tokens per second · one user, 2,048 in, 256 out ", "", table, w, h));
    }
    let vectors = embedding_rows(doc, name_w);
    if vectors.len() > 1 {
        let h = vectors.len();
        out.extend(boxed(" embeddings · input tokens per second ", "", vectors, w, h));
    }
    let pictures = picture_rows(doc, name_w);
    if pictures.len() > 1 {
        let h = pictures.len();
        out.extend(boxed(" pictures · seconds each, same prompt and seeds ", "", pictures, w, h));
    }
    let mut found = findings(&rows);
    found.extend(extras(doc));
    found.truncate(7);
    // Pictures: name the quicker engine when the gap is real.
    let mut timed: Vec<(f64, &str)> = images.iter().filter(|e| e["status"] == "complete").filter_map(|e| Some((e["seconds_per_image"]["median"].as_f64()?, e["backend"].as_str()?))).collect();
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if let [(fast, a), (slow, b), ..] = timed[..] {
        if slow / fast >= 1.03 {
            found.push((0, format!("pictures: {} takes {fast:.1} s each, {:.0}% less time than {}", channel(a), (1.0 - fast / slow) * 100.0, channel(b))));
        }
    }
    // A finding longer than its box goes on to a second line; it is never cut.
    let room = (w * 58 / 100).saturating_sub(6).max(20);
    let mut say: Vec<String> = Vec::new();
    for (k, t) in found {
        let mut line = String::new();
        let mut first = true;
        for word in clean(&t).split(' ') {
            if !line.is_empty() && line.chars().count() + 1 + word.chars().count() > room {
                say.push(format!("{} {line}", if first { ["{g:●}", "{y:●}"][k as usize % 2] } else { " " }));
                first = false;
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        say.push(format!("{} {line}", if first { ["{g:●}", "{y:●}"][k as usize % 2] } else { " " }));
    }
    let files = vec![
        "{b:report.html}   {d:the full report}".to_string(),
        "{b:card.svg}      {d:1200 × 675, for a post}".to_string(),
        format!("{{b:table.md}}      {{d:{}}}", if copied { "copied to the clipboard" } else { "press c to copy" }),
        "{b:result.json}   {d:every number}".to_string(),
        format!("{{d:in {}}}", clean(folder)),
    ];
    let rh = say.len().max(files.len());
    let lw = w * 58 / 100;
    out.extend(hjoin(boxed(" worth saying out loud ", "", say, lw, rh), boxed(" your files ", "", files, w - lw, rh)));
    out.push(pad(" {k: o } {d:open the report}  {k: c } {d:copy the table}  {k: k } {d:show the card}  {k: s } {d:how to submit}  {k: q } {d:quit}", w));
    out
}

/// The share card as terminal lines.
pub fn card_lines(doc: &Value, with_site: bool) -> Vec<String> {
    let rows = rows(doc);
    let Some(model) = rows.iter().find(|r| r.ok).map(|r| r.model.clone()) else { return vec!["{d:nothing finished, so there is no card}".into()] };
    let mine: Vec<&Row> = rows.iter().filter(|r| r.model == model && r.ok).collect();
    let top = mine.iter().filter_map(|r| r.tps).fold(1.0, f64::max);
    let best = mine.iter().max_by(|a, b| a.tps.partial_cmp(&b.tps).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    let mut l = vec![format!("{{b:{}}}", clean(doc["gpu_label"].as_str().unwrap_or(""))), format!("{{d:{}}}", clean(&model)), String::new()];
    for r in &mine {
        l.push(format!("{} {} {{b:{}}} {{d:tokens/s}}", pad(&clean(&backend_label(&r.backend)), 22), bar(r.tps.unwrap_or(0.0) / top, 26, ramp_of(&r.backend), '█', ' '), num(r.tps, 1, "")));
    }
    l.push(String::new());
    l.push(format!("{{d:first token}} {{b:{}}}   {{d:best total}} {{b:{}}}   {{d:VRAM}} {{b:{}}}   {{d:per watt}} {{b:{}}}", num(best.first, 1, " s"), num(best.best_total.map(|b| b.1), 0, " t/s"), num(best.vram, 1, " GiB"), num(best.per_watt, 2, "")));
    l.push(String::new());
    l.push(format!("{{d:amd-ai-bench · run {}{}}}", clean(doc["run_id"].as_str().unwrap_or("")).chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect::<String>(), if with_site { format!(" · compare at {SITE}") } else { String::new() }));
    let h = l.len();
    boxed("", "", l, 76, h)
}

// ---------------------------------------------------------------- the plan, before a run

/// One selectable line of the plan page: a model, an engine or a test.
#[derive(Clone, Debug, Default)]
pub struct Item {
    pub name: String,
    /// Size for a model, version for an engine.
    pub detail: String,
    /// Where it comes from: pinned, your file, Hugging Face, built in, your build, found on :11434.
    pub source: String,
    /// A second line under the name, for a path-free hint such as "to fetch" or "not running".
    pub note: String,
    pub on: bool,
    /// Cannot be chosen (does not fit, not running).
    pub blocked: bool,
    /// Brought by the user rather than pinned by the tool.
    pub yours: bool,
}

/// What one model on one engine will do.
#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Run { seconds: u64, yours: bool },
    /// The engine is a running server that does not host this model.
    NotLoaded,
    Skip(String),
}

#[derive(Clone, Debug, Default)]
pub struct PlanView {
    pub machine: String,
    pub checks: Vec<(u8, String)>,
    pub models: Vec<Item>,
    pub engines: Vec<Item>,
    pub tests: Vec<Item>,
    /// `slots[model][engine]` for the items that are switched on, in order.
    pub slots: Vec<Vec<Slot>>,
    pub preset: String,
    /// 0 models, 1 engines, 2 tests; and the row inside it.
    pub cursor: (usize, usize),
    /// An open input line: its title, what was typed, and the lines of feedback under it.
    pub input: Option<(String, String, Vec<String>)>,
    pub command: String,
}

fn span(secs: u64) -> String {
    if secs >= 3600 {
        format!("{} h {} min", secs / 3600, secs / 60 % 60)
    } else if secs >= 90 {
        format!("{} min", (secs + 30) / 60)
    } else {
        format!("{secs} s")
    }
}

fn item_lines(items: &[Item], active: bool, row: usize, w: usize, name_w: usize) -> Vec<String> {
    let mut out = Vec::new();
    for (i, it) in items.iter().enumerate() {
        let here = active && i == row;
        let mark = match (it.blocked, it.on) {
            (true, _) => "{d:[–]}",
            (_, true) => "{g:[x]}",
            _ => "{d:[ ]}",
        };
        let body = format!("{} {}", pad(&clean(&it.name), name_w), pad(&clean(&it.detail), 9));
        let source = if it.yours { format!("{{c:{}}}", clean(&it.source)) } else { format!("{{d:{}}}", clean(&it.source)) };
        let line = if it.on && !it.blocked { format!("{mark} {{b:{body}}} {source}") } else { format!("{mark} {{d:{body}}} {source}") };
        out.push(format!("{}{}", if here { "{y:›}" } else { " " }, pad(&line, w - 1)));
        if !it.note.is_empty() {
            out.push(format!("      {{d:{}}}", clean(&it.note)));
        }
    }
    out
}

/// The page shown before a run starts: what will run, on what, and for how long.
pub fn plan(v: &PlanView, w: usize, now_hm: (u32, u32)) -> Vec<String> {
    let w = w.clamp(100, 116);
    let half = w / 2;
    let checks: Vec<String> = v.checks.iter().map(|(k, t)| format!("{} {}", ["{g:✓}", "{y:!}", "{r:✗}"][(*k as usize).min(2)], clean(t))).collect();
    let mut out = vec![pad(&format!(" {{r:◆}} {{b:amd-ai-bench}}  {{b:{}}}   {}", clean(&v.machine), checks.join("   ")), w), String::new()];
    let mut left = item_lines(&v.models, v.cursor.0 == 0, v.cursor.1, half - 4, 26);
    let mut right = item_lines(&v.engines, v.cursor.0 == 1, v.cursor.1, w - half - 4, 26);
    left.extend([String::new(), "{k: a } {b:add a model}  {d:a .gguf file, or hf:owner/repo:QUANT}".to_string()]);
    right.extend([String::new(), "{k: e } {b:add an engine}  {d:a llama.cpp folder, or an address}".to_string()]);
    let h = left.len().max(right.len());
    out.extend(hjoin(boxed(" models · what to run ", "", left, half, h), boxed(" engines · what runs it ", "", right, w - half, h)));

    let models: Vec<&Item> = v.models.iter().filter(|m| m.on && !m.blocked).collect();
    let engines: Vec<&Item> = v.engines.iter().filter(|e| e.on && !e.blocked).collect();
    let col = ((w - 4 - 27 - 8) / engines.len().max(1)).clamp(12, 22);
    let mut body = vec![format!("{{d:{}{}}}", pad("", 27), engines.iter().map(|e| pad(&clean(&e.name).replace(" · ", "·"), col)).collect::<String>())];
    let (mut total, mut cells, mut unloaded) = (0u64, 0usize, false);
    for (mi, m) in models.iter().enumerate() {
        let mut line = format!("{{b:{}}}", pad(&clean(&m.name), 26) + " ");
        let mut secs = 0;
        for ei in 0..engines.len() {
            let cell = match v.slots.get(mi).and_then(|r| r.get(ei)) {
                Some(Slot::Run { seconds, yours }) => {
                    secs += seconds;
                    cells += 1;
                    if *yours { "{c:● yours}".to_string() } else { "{g:● pinned}".to_string() }
                }
                Some(Slot::NotLoaded) => {
                    unloaded = true;
                    "{y:○ not loaded}".to_string()
                }
                Some(Slot::Skip(why)) => format!("{{d:– {}}}", clean(why)),
                None => "{d:–}".to_string(),
            };
            line.push_str(&pad(&cell, col));
        }
        total += secs;
        line.push_str(&format!("{{d:{:>7}}}", span(secs)));
        body.push(line);
    }
    body.push(String::new());
    body.push("{g:● pinned}  {d:fixed files, anyone can rerun it exactly}   {c:● yours}  {d:your model or engine}   {d:both are ranked}".to_string());
    if unloaded {
        body.push("{y:○ not loaded}  {d:that server does not host this model; load it there, or leave the pair out}".to_string());
    }
    body.push(String::new());
    let tests: Vec<String> = v.tests.iter().enumerate().map(|(i, t)| {
        let here = v.cursor == (2, i);
        format!("{}{} {}", if here { "{y:›}" } else { "" }, if t.on { "{g:[x]}" } else { "{d:[ ]}" }, if t.on { clean(&t.name) } else { format!("{{d:{}}}", clean(&t.name)) })
    }).collect();
    // Two rows, so every test stays visible at 100 columns.
    let split = tests.len().div_ceil(2);
    body.push(format!("{{d:tests}}  {}", tests[..split].join("  ")));
    body.push(format!("       {}", tests[split..].join("  ")));
    let end = (now_hm.0 as u64 * 60 + now_hm.1 as u64 + (total + 59) / 60) % 1440;
    body.push(if cells == 0 {
        "{y:nothing to run yet: switch on a model and an engine}".to_string()
    } else {
        format!("{{b:{cells} cell{} · about {} · done around {:02}:{:02}}}   {{d:{} preset; estimates, not promises}}", if cells == 1 { "" } else { "s" }, span(total), end / 60, end % 60, clean(&v.preset))
    });
    if !v.command.is_empty() {
        body.push("{d:same thing without this page:}".to_string());
        let c: Vec<char> = clean(&v.command).chars().collect();
        body.extend(c.chunks(w - 6).take(3).map(|l| format!("{{d:  {}}}", l.iter().collect::<String>())));
    }
    let h = body.len();
    out.extend(boxed(&format!(" plan · {} model{} × {} engine{} ", models.len(), if models.len() == 1 { "" } else { "s" }, engines.len(), if engines.len() == 1 { "" } else { "s" }), "", body, w, h));
    match &v.input {
        Some((title, typed, feedback)) => {
            let mut l = vec![format!("{{y:›}} {{b:{}}}{{y:▌}}", clean(typed))];
            l.extend(feedback.iter().cloned());
            let h = l.len();
            out.extend(boxed(&format!(" {title} "), "enter to add · esc to cancel", l, w, h));
        }
        None => out.push(pad(" {k: enter } {d:start}  {k: space } {d:toggle}  {k: tab } {d:next list}  {k: ↑↓ } {d:move}  {k: a } {d:add model}  {k: e } {d:add engine}  {k: p } {d:preset}  {k: q } {d:quit}", w)),
    }
    out
}

fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// The share card as a 1200 by 675 SVG. Text only, no embedded fonts or scripts.
pub fn card_svg(doc: &Value, with_site: bool) -> String {
    let rows = rows(doc);
    let mine: Vec<&Row> = rows.iter().filter(|r| r.ok && r.tps.is_some()).take(5).collect();
    // One model: it is the subtitle. Several: each bar names its own.
    let one_model = mine.windows(2).all(|w| w[0].model == w[1].model);
    let model = if one_model { mine.first().map(|r| r.model.clone()).unwrap_or_default() } else { "tokens per second, one user".to_string() };
    let name = |r: &Row| if one_model { backend_label(&r.backend) } else { format!("{} · {}", r.model, backend_label(&r.backend)) };
    let top = mine.iter().filter_map(|r| r.tps).fold(1.0, f64::max);
    let best = mine.iter().max_by(|a, b| a.tps.partial_cmp(&b.tps).unwrap_or(std::cmp::Ordering::Equal));
    let mut s = String::from(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" width="1200" height="675" font-family="ui-monospace,Menlo,Consolas,'DejaVu Sans Mono',monospace"><rect width="1200" height="675" fill="#0d1014"/><rect width="1200" height="8" fill="#c8102e"/>"##);
    let _ = write!(s, r##"<text x="64" y="96" fill="#f3f5f7" font-size="44" font-weight="700">{}</text><text x="64" y="140" fill="#8f9aaa" font-size="26">{}</text>"##, xml(doc["gpu_label"].as_str().unwrap_or("")), xml(&model));
    let step = if mine.len() > 3 { 64.0 } else { 92.0 };
    for (i, r) in mine.iter().enumerate() {
        let y = 200.0 + i as f64 * step;
        let (c0, c1) = match ramp_of(&r.backend) {
            x if std::ptr::eq(x, &ui::COOL) => ("#1d6fb8", "#9bdcff"),
            x if std::ptr::eq(x, &ui::GREEN) => ("#1e7a45", "#3fb950"),
            x if std::ptr::eq(x, &ui::ORANGE) => ("#b8501c", "#ffb27d"),
            _ => ("#a82424", "#ff8f8a"),
        };
        let width = (r.tps.unwrap_or(0.0) / top * 860.0).max(4.0);
        let _ = write!(
            s,
            r##"<defs><linearGradient id="g{i}"><stop offset="0" stop-color="{c0}"/><stop offset="1" stop-color="{c1}"/></linearGradient></defs><text x="64" y="{:.0}" fill="#c9d1d9" font-size="22">{}</text><rect x="64" y="{:.0}" width="{width:.0}" height="26" rx="4" fill="url(#g{i})"/><text x="{:.0}" y="{:.0}" fill="#f3f5f7" font-size="34" font-weight="700">{}</text><text x="{:.0}" y="{:.0}" fill="#8f9aaa" font-size="20">tokens/s</text>"##,
            y,
            xml(&name(r)),
            y + 12.0,
            80.0 + width,
            y + 36.0,
            num(r.tps, 1, ""),
            80.0 + width + 22.0 * num(r.tps, 1, "").len() as f64 + 8.0,
            y + 35.0
        );
    }
    if let Some(b) = best {
        let stats = [("first token", num(b.first, 1, " s")), ("best total", num(b.best_total.map(|x| x.1), 0, " t/s")), ("VRAM", num(b.vram, 1, " GiB")), ("power", num(b.watts, 0, " W")), ("per watt", num(b.per_watt, 2, ""))];
        for (i, (k, v)) in stats.iter().enumerate() {
            let x = 64 + i * 220;
            let _ = write!(s, r##"<text x="{x}" y="540" fill="#8f9aaa" font-size="20">{k}</text><text x="{x}" y="578" fill="#f3f5f7" font-size="32" font-weight="700">{}</text>"##, xml(v));
        }
    }
    let _ = write!(s, r##"<text x="64" y="636" fill="#5d6673" font-size="18">amd-ai-bench {} · one user, 2,048 in, 256 out · package power</text>{}</svg>"##, xml(doc["tool_version"].as_str().unwrap_or("")), if with_site { format!(r##"<text x="1136" y="636" fill="#8f9aaa" font-size="18" text-anchor="end">{SITE}</text>"##) } else { String::new() });
    s
}

/// Write card.svg and table.md next to the report. Tries to make card.png with a browser if one is installed.
pub fn write_files(doc: &Value, out: &Path, with_site: bool) -> std::io::Result<()> {
    std::fs::write(out.join("card.svg"), card_svg(doc, with_site))?;
    std::fs::write(out.join("table.md"), markdown(doc))
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            s.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    s
}

/// Stay on the summary until the user leaves. Does nothing when there is no terminal to read keys from.
pub fn show_summary(doc: &Value, out: &Path, with_site: bool) {
    ui::unpublish();
    if !ui::interactive() {
        return;
    }
    let folder = out.file_name().map_or(String::new(), |n| format!(".../{}", n.to_string_lossy()));
    let (mut copied, mut extra): (bool, Vec<String>) = (false, Vec::new());
    loop {
        let mut lines = summary(doc, &folder, ui::dims().0, copied);
        lines.extend(extra.iter().cloned());
        ui::page(Some(lines));
        match ui::key(Duration::from_secs(3600)) {
            Some(b'o') => {
                let _ = std::process::Command::new("xdg-open").arg(out.join("report.html")).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
                extra = vec![format!(" {{d:asked the desktop to open report.html; over ssh, copy the folder instead}}")];
            }
            Some(b'c') => {
                // OSC 52: the terminal itself puts the text on the clipboard, also over ssh.
                eprint!("\x1b]52;c;{}\x07", base64(markdown(doc).as_bytes()));
                copied = true;
            }
            Some(b'k') => extra = card_lines(doc, with_site),
            Some(b's') => extra = vec![format!(" {{d:run}} {{b:aab submit {}}} {{d:to check this run and write its arena file; nothing is uploaded}}", clean(&out.display().to_string()))],
            Some(b'q') | Some(b'\n') | Some(b'\r') | Some(27) | None => break,
            _ => {}
        }
    }
    ui::page(None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cell(model: &str, backend: &str, tps: f64, watts: f64, levels: &[(u64, f64)]) -> Value {
        let conc: serde_json::Map<String, Value> = levels.iter().map(|(n, v)| (n.to_string(), json!({"aggregate": {"output_token_throughput": v}}))).collect();
        json!({"model": model, "backend": backend, "status": "complete", "score": 100.0, "single": {"2048/256": {"output_token_throughput_per_user": {"median": tps}, "time_to_first_token": {"median": 1.8}}},
            "efficiency": {"mean_power_w": watts, "tokens_per_second_per_watt": tps / watts}, "memory": {"vram_used_peak_gib": 22.7}, "concurrency": conc, "evidence": {"verdict": "full_offload_with_caveats"}})
    }

    fn doc() -> Value {
        json!({"gpu_label": "Radeon 8050S (gfx1151, 96 GiB)", "run_id": "20261222T162433Z-0dec", "tool_version": "0.2.0", "cells": [
            cell("qwen4-35b-a3b-q4", "vulkan", 47.4, 108.0, &[(1, 36.0), (4, 62.0), (8, 71.0)]),
            cell("qwen4-35b-a3b-q4", "rocm", 44.4, 113.0, &[(1, 35.0), (4, 60.0), (8, 61.0)]),
            cell("qwen4-35b-a3b-q4", "ollama-rocm", 44.0, 113.0, &[]),
            {"model": "big", "backend": "vulkan", "status": "failed", "single": {}, "concurrency": {}, "evidence": {}},
        ]})
    }

    #[test]
    fn the_extra_tests_get_a_number_and_a_sentence() {
        let cell = json!({"backend": "vulkan", "quality": {"overall": {"correct": 148, "items": 150}}, "sustained": {"retention": 1.0015, "seconds": 180},
            "context": {"sizes": {"512": {"cold": {"time_to_first_token": {"median": 0.5}}, "cached": {"time_to_first_token": {"median": 0.05}}}, "8192": {"cold": {"time_to_first_token": {"median": 6.91}}, "cached": {"time_to_first_token": {"median": 0.056}}}}},
            "conversation": {"turns": [{"time_to_first_token": {"median": 0.69}}, {"time_to_first_token": {"median": 0.6}}]}});
        assert_eq!(brief("quality", &cell["quality"]), "148/150");
        assert_eq!(brief("sustained", &cell["sustained"]), "100% kept");
        assert_eq!(brief("context", &cell["context"]), "8k 6.9s");
        assert_eq!(brief("conversation", &cell["conversation"]), "0.60 s");
        assert_eq!(brief("openloop", &json!({})), "done");
        let reread = json!({"context": {"sizes": {"32768": {"cold": {"time_to_first_token": {"median": 88.0}}, "cached": {"time_to_first_token": {"median": 87.1}}}}}});
        assert_eq!(extras(&json!({"cells": [reread]})), [(1, "an input of 32k tokens waits 88.0 s for the first word, and 87.1 s when sent again: nothing is reused".to_string())]);
        let longer = json!({"context": {"sizes": {"32768": {"cold": {"time_to_first_token": {"median": 88.0}}, "cached": {"time_to_first_token": {"median": 87.1}}, "follow_up": {"time_to_first_token": {"median": 0.9}}}}}});
        assert_eq!(extras(&json!({"cells": [longer]}))[0].1, "an input of 32k tokens waits 88.0 s for the first word and 87.1 s when sent again unchanged, but 0.90 s for a follow-up question");
        let said: Vec<String> = extras(&json!({"cells": [cell]})).into_iter().map(|x| x.1).collect();
        assert_eq!(said, ["148 of 150 graded questions answered right", "kept 100% of its speed over 3 minutes of non-stop writing", "an input of 8k tokens waits 6.9 s for the first word, 0.06 s once it is cached", "in a 2-turn chat the wait goes from 0.69 s to 0.60 s"]);
    }

    #[test]
    fn findings_name_a_winner_only_when_the_gap_is_real() {
        let f: Vec<String> = findings(&rows(&doc())).into_iter().map(|x| x.1).collect();
        assert!(f.iter().any(|l| l.contains("Vulkan is 7% faster than") && l.contains("ROCm")), "{f:?}");
        assert!(f.iter().any(|l| l.contains("more tokens per watt")), "{f:?}");
        assert!(f.iter().any(|l| l.contains("8 users together get 2.0x")), "{f:?}");
        assert!(f.iter().any(|l| l.contains("big") && l.contains("did not finish")), "{f:?}");
        let close = json!({"cells": [cell("m", "vulkan", 45.0, 100.0, &[]), cell("m", "rocm", 44.5, 100.0, &[])]});
        let f = findings(&rows(&close));
        assert!(f[0].1.contains("within 2%") && !f.iter().any(|l| l.1.contains("faster")), "{f:?}");
        // A load level that adds under 5% is called out as the point where sharing stops paying.
        let flat = json!({"cells": [cell("m", "rocm", 44.0, 100.0, &[(1, 35.0), (4, 60.0), (8, 61.0)])]});
        assert!(findings(&rows(&flat)).iter().any(|l| l.1.contains("more than 4 users at once add nothing")));
        let level = |t: f64| json!({"aggregate": {"output_token_throughput": t}, "kept_tokens_per_request": 900.0});
        let shaped = json!({"cells": [{"model": "m", "backend": "vulkan", "status": "complete", "concurrency": {"8": {"aggregate": {"output_token_throughput": 80.0}}},
            "concurrency_shapes": {"shapes": {"short": {"input_tokens": 60.0, "levels": {"1": level(40.0), "8": level(200.0)}}, "shared": {"input_tokens": 2050.0, "levels": {"1": level(38.0), "8": level(130.0)}}}}}]});
        assert!(extras(&shaped).iter().any(|l| l.1 == "8 at once write 200 tokens/s in total with short prompts, 80 with a new long prompt each time, 130 when the long prompts share their start (900 of 2050 tokens kept)"), "{:?}", extras(&shaped));
        let mut with_system = shaped.clone();
        with_system["cells"][0]["concurrency_shapes"]["shapes"]["system"] = json!({"input_tokens": 2060.0, "levels": {"1": level(39.0), "8": level(150.0)}});
        assert!(extras(&with_system).iter().any(|l| l.1.ends_with("130 when the long prompts share their start (900 of 2050 tokens kept), 150 with that start as the system message (900 kept)")), "{:?}", extras(&with_system));
        let serial = json!({"cells": [cell("m", "ollama", 44.0, 100.0, &[(1, 33.6), (4, 21.0)])]});
        assert!(findings(&rows(&serial)).iter().any(|l| l.1.contains("a second user at once adds nothing on ollama")));
    }

    #[test]
    fn summary_and_card_fit_their_width_and_the_files_say_the_same_numbers() {
        let d = doc();
        for w in [80, 100, 116, 160] {
            let want = w.clamp(80, 116);
            for l in summary(&d, "…/run", w, false) {
                assert_eq!(ui::vis(&l), want, "{l}");
            }
        }
        assert!(card_lines(&d, true).iter().all(|l| ui::vis(l) == 76));
        assert!(card_lines(&d, true).join("").contains(SITE) && !card_lines(&d, false).join("").contains(SITE));
        let svg = card_svg(&d, false);
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>") && svg.contains("47.4") && svg.contains("ollama · ROCm") && !svg.contains(SITE));
        assert!(card_svg(&d, true).contains(SITE));
        let md = markdown(&d);
        assert!(md.contains("| qwen4-35b-a3b-q4 | llama.cpp · Vulkan | 47.4 | 1.80 s | 108 W | 0.44 | 100 |"), "{md}");
        assert!(md.contains("| big | llama.cpp · Vulkan | – |"));
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
    }
    #[test]
    fn the_plan_page_fits_its_width_totals_the_time_and_explains_gaps() {
        let item = |n: &str, d: &str, s: &str, on: bool, yours: bool| Item { name: n.into(), detail: d.into(), source: s.into(), on, yours, ..Default::default() };
        let mut v = PlanView {
            machine: "Radeon 8050S (gfx1151, 96 GiB)".into(),
            checks: vec![(0, "GPU idle".into()), (1, "governor is powersave".into())],
            models: vec![item("qwen4-35b-a3b-q4", "32.8 GiB", "pinned", true, false), item("my-finetune-q5", "11.2 GiB", "your file", true, true), item("qwen4-35b-a3b-q8", "55.9 GiB", "pinned", false, false)],
            engines: vec![item("llama.cpp · Vulkan", "b13304", "built in", true, false), item("ollama · ROCm", "0.40.25", "on :11434", true, true), Item { name: "lm studio".into(), source: "not running".into(), blocked: true, ..Default::default() }],
            tests: vec![item("speed", "", "", true, false), item("several users", "", "", true, false), item("soak", "", "", false, false)],
            slots: vec![vec![Slot::Run { seconds: 200, yours: false }, Slot::Run { seconds: 190, yours: true }], vec![Slot::Run { seconds: 150, yours: true }, Slot::NotLoaded]],
            preset: "quick".into(),
            cursor: (0, 1),
            ..Default::default()
        };
        for w in [100, 116, 150] {
            let p = plan(&v, w, (23, 58));
            assert!(p.iter().all(|l| ui::vis(l) == w.clamp(100, 116) || l.is_empty()), "{w}");
        }
        let all = plan(&v, 116, (23, 58)).join("\n");
        // 540 seconds over three cells, starting at 23:58, ends after midnight.
        assert!(all.contains("3 cells · about 9 min · done around 00:07"), "{all}");
        assert!(all.contains("not loaded") && all.contains("that server does not host this model"));
        assert!(all.contains("2 models × 2 engines") && all.contains("[–]"));
        v.input = Some(("add a model".into(), "~/m.gguf".into(), vec!["{g:✓} GGUF · 11.2 GiB".into()]));
        let all = plan(&v, 116, (1, 0)).join("\n");
        assert!(all.contains("esc to cancel") && all.contains("~/m.gguf") && !all.contains("toggle"));
        v.models.iter_mut().for_each(|m| m.on = false);
        assert!(plan(&v, 116, (1, 0)).join("\n").contains("nothing to run yet"));
        assert_eq!((span(45), span(200), span(4000)), ("45 s".to_string(), "3 min".to_string(), "1 h 6 min".to_string()));
    }
}
