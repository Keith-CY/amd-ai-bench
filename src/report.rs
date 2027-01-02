//! Self-contained HTML report built from result.json. No scripts, no external assets.
//!
//! Backends keep a fixed colour wherever they appear: ROCm is series 1, Vulkan is series 2.
//! Every chart has a table view, value labels in text ink and a native hover title per bar.

use serde_json::Value;
use std::fmt::Write;

pub(crate) fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

pub(crate) fn fmt(v: f64) -> String {
    if v >= 100.0 { format!("{v:.0}") } else if v >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") }
}

pub const CSS: &str = r#"
:root{--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--rule:#e4e4e4;--s-rocm:#257de0;--s-vulkan:#f47230;--warn:#fbb315;--crit:#dc3c3d;--good:#0aac23}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--rule:#333;--s-rocm:#338ced;--s-vulkan:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 18px 60px}h1{font-size:26px;margin:0 0 4px;text-wrap:balance}h2{font-size:18px;margin:34px 0 10px}h3{font-size:15px;margin:0 0 2px}
.sub{color:var(--ink2);margin:0}.card{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:16px 18px;margin:12px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}.tile b{display:block;font-size:30px;line-height:1.15;font-variant-numeric:tabular-nums}.tile span{color:var(--ink2);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:12px}svg{display:block;width:100%;height:auto}svg text{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}svg .t2{fill:var(--ink2)}
.legend{display:flex;gap:16px;color:var(--ink2);font-size:13px;margin:4px 0 8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.rocm{fill:var(--s-rocm);background:var(--s-rocm)}.vulkan{fill:var(--s-vulkan);background:var(--s-vulkan)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--rule);vertical-align:top}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
details{margin-top:8px}summary{cursor:pointer;color:var(--ink2);font-size:13px}.wrap{overflow-x:auto}
.badge{display:inline-block;white-space:nowrap;border-radius:999px;padding:1px 9px;font-size:12px;border:1px solid var(--rule)}.badge.w::before{content:"▲ ";color:var(--warn)}.badge.c::before{content:"✕ ";color:var(--crit)}.badge.g::before{content:"✓ ";color:var(--good)}
code{font:12px ui-monospace,Menlo,monospace}footer{color:var(--ink2);font-size:13px;margin-top:30px}
"#;

/// Horizontal grouped bars: one group per category, one bar per backend. Missing values leave a gap.
fn bars(categories: &[String], series: &[(String, Vec<Option<f64>>)], unit: &str) -> String {
    bars_as(categories, series, unit, &fmt)
}

/// The same bars with the caller's number format, for values that are counts.
fn bars_as(categories: &[String], series: &[(String, Vec<Option<f64>>)], unit: &str, fmt: &dyn Fn(f64) -> String) -> String {
    let max = series.iter().flat_map(|(_, v)| v.iter().flatten()).fold(0.0f64, |m, v| m.max(*v));
    if max <= 0.0 {
        return "<p class=sub>No valid measurement.</p>".into();
    }
    let (left, right, bar, gap, pad) = (92.0, 70.0, 16.0, 2.0, 14.0);
    let width = 460.0;
    let group = series.len() as f64 * (bar + gap) - gap;
    let height = categories.len() as f64 * (group + pad) + 4.0;
    let scale = (width - left - right) / max;
    let mut s = format!("<svg viewBox=\"0 0 {width} {height}\" role=\"img\">");
    for (ci, cat) in categories.iter().enumerate() {
        let y0 = ci as f64 * (group + pad) + 2.0;
        let _ = write!(s, "<text class=\"t2\" x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>", left - 10.0, y0 + group / 2.0 + 4.0, esc(cat));
        for (si, (name, values)) in series.iter().enumerate() {
            let Some(v) = values.get(ci).copied().flatten() else { continue };
            let y = y0 + si as f64 * (bar + gap);
            let w = (v * scale).max(1.0);
            let r = 4.0f64.min(w / 2.0);
            // Square at the baseline, rounded at the data end.
            let _ = write!(
                s,
                "<path class=\"{cls}\" d=\"M{left},{y} h{h} a{r},{r} 0 0 1 {r},{r} v{v2} a{r},{r} 0 0 1 -{r},{r} h-{h} z\"><title>{t}</title></path><text x=\"{tx}\" y=\"{ty}\">{label}</text>",
                cls = esc(&name.to_lowercase()),
                h = w - r,
                v2 = bar - 2.0 * r,
                t = esc(&format!("{name}, {cat}: {} {unit}", fmt(v))),
                tx = left + w + 6.0,
                ty = y + bar / 2.0 + 4.0,
                label = fmt(v),
            );
        }
    }
    s.push_str("</svg>");
    s
}

pub(crate) fn legend(names: &[String]) -> String {
    let mut s = String::from("<div class=legend>");
    for n in names {
        let _ = write!(s, "<span><i class=\"{}\"></i>{}</span>", esc(&n.to_lowercase()), esc(n));
    }
    s + "</div>"
}

/// Said wherever the tool's pages go: the name has AMD in it, the project does not belong to AMD.
pub const INDEPENDENT: &str = "amd-ai-bench is an independent project. It is not made, endorsed or supported by AMD. AMD, Radeon, Ryzen and ROCm are trademarks of Advanced Micro Devices, Inc.";

pub(crate) fn table(head: &[&str], rows: &[Vec<String>], numeric_from: usize) -> String {
    let mut s = String::from("<div class=wrap><table><tr>");
    for (i, h) in head.iter().enumerate() {
        let _ = write!(s, "<th{}>{}</th>", if i >= numeric_from { " class=n" } else { "" }, esc(h));
    }
    s.push_str("</tr>");
    for row in rows {
        s.push_str("<tr>");
        for (i, c) in row.iter().enumerate() {
            let _ = write!(s, "<td{}>{}</td>", if i >= numeric_from { " class=n" } else { "" }, c);
        }
        s.push_str("</tr>");
    }
    s + "</table></div>"
}

fn median(v: &Value) -> Option<f64> {
    v["median"].as_f64()
}

/// A backend label is an engine and, when known, the channel it uses to reach the hardware.
/// The two built-in backends are llama.cpp on ROCm and on Vulkan; a server the user started is
/// named `engine` or `engine-channel`.
pub(crate) fn split_backend(b: &str) -> (String, Option<&'static str>) {
    let nice = |c: &str| match c {
        "rocm" => Some("ROCm"),
        "vulkan" => Some("Vulkan"),
        "cpu" => Some("CPU"),
        "npu" => Some("NPU"),
        "native" => Some("Native"),
        _ => None,
    };
    if let Some(c) = nice(b).filter(|_| b != "native") {
        return ("llama.cpp".into(), Some(c));
    }
    // A llama.cpp build the user brought: `llamacpp-b13990-vulkan` reads as llama.cpp b13990.
    let own = |e: &str| match e.strip_prefix("llamacpp-") {
        Some(build) if build.len() > 1 && build.starts_with('b') && build[1..].bytes().all(|d| d.is_ascii_digit()) => format!("llama.cpp {build}"),
        Some("own") => "llama.cpp, own build".to_string(),
        _ => e.to_string(),
    };
    match b.rsplit_once('-').and_then(|(e, c)| nice(c).filter(|_| !e.is_empty()).map(|c| (e, c))) {
        Some((e, c)) => (own(e), Some(c)),
        None => (if b.is_empty() { "?".into() } else { b.to_string() }, None),
    }
}

/// Engine and channel, for places that list results of several engines side by side.
pub(crate) fn backend_label(b: &str) -> String {
    match split_backend(b) {
        (e, Some(c)) => format!("{e} · {c}"),
        (e, None) => e,
    }
}

/// The name inside one report. Its header already names the built-in engine, so the two
/// built-in backends are just their channel; anything else is engine and channel.
pub(crate) fn backend_name(b: &str) -> String {
    match b {
        "rocm" => "ROCm".into(),
        "vulkan" => "Vulkan".into(),
        other => backend_label(other),
    }
}

/// One chart card: grouped bars, legend and the same numbers as a table.
pub(crate) fn chart(title: &str, note: &str, unit: &str, cats: &[String], series: &[(String, Vec<Option<f64>>)]) -> String {
    let names: Vec<String> = series.iter().map(|s| s.0.clone()).collect();
    let mut head = vec!["Request"];
    head.extend(names.iter().map(|s| s.as_str()));
    let rows: Vec<Vec<String>> = cats
        .iter()
        .enumerate()
        .map(|(i, c)| std::iter::once(esc(c)).chain(series.iter().map(|s| s.1.get(i).copied().flatten().map_or("–".into(), fmt))).collect())
        .collect();
    format!(
        "<div class=card><h3>{}</h3><p class=sub>{}</p>{}{}<details><summary>Table</summary>{}</details></div>",
        esc(title),
        esc(note),
        if names.len() > 1 { legend(&names) } else { String::new() },
        bars(cats, series, unit),
        table(&head, &rows, 1)
    )
}

/// Embedding entries: speed charts per model, then one table with the checks and the placement.
/// Charts show only entries that completed, which includes passing the sanity check.
fn image_generation(doc: &Value) -> String {
    let entries = doc["image_generation"].as_array().cloned().unwrap_or_default();
    if entries.is_empty() {
        return String::new();
    }
    let id = &entries.iter().find(|e| e["identity"].is_object()).map(|e| e["identity"].clone()).unwrap_or(Value::Null);
    let mut h = format!(
        "<h2>Image generation</h2><p class=sub>{} draws one warm-up image and then {} timed ones in a single process: {}×{} pixels, {} steps, sampler {}, guidance {}. Only the seed changes between images. Times are the engine's own, for the whole image (prompt encoding, sampling and decoding). The first image also loads the weights.</p><div class=card>",
        esc(id["engine"].as_str().unwrap_or("The engine")),
        id["images"].as_u64().unwrap_or(0),
        id["width"].as_u64().unwrap_or(0),
        id["height"].as_u64().unwrap_or(0),
        id["steps"].as_u64().unwrap_or(0),
        esc(id["sampler"].as_str().unwrap_or("?")),
        id["guidance"].as_f64().unwrap_or(0.0),
    );
    let f = |v: &Value, digits: usize| v.as_f64().map_or("–".to_string(), |x| format!("{x:.digits$}"));
    let rows: Vec<Vec<String>> = entries
        .iter()
        .map(|e| {
            let done = e["status"] == "complete";
            vec![
                esc(e["model_name"].as_str().or(e["model"].as_str()).unwrap_or("?")),
                esc(&backend_name(e["backend"].as_str().unwrap_or(""))),
                if done { "complete".to_string() } else { format!("failed: {}", esc(e["detail"].as_str().unwrap_or("?"))) },
                f(&e["seconds_per_image"]["median"], 2),
                f(&e["seconds_per_image"]["max"], 2),
                f(&e["steps_per_second"]["median"], 2),
                f(&e["images_per_minute"], 1),
                f(&e["first_image_seconds"], 2),
                f(&e["memory"]["vram_used_peak_gib"], 1),
                f(&e["energy"]["mean_power_w"], 0),
                f(&e["energy"]["joules_per_image"], 0),
            ]
        })
        .collect();
    h.push_str(&table(&["Model", "Backend", "Status", "Seconds per image", "Slowest", "Steps/s", "Images per minute", "First image, s", "Peak VRAM, GiB", "Power, W", "Joules per image"], &rows, 3));
    h.push_str("</div><div class=grid>");
    for e in entries.iter().filter(|e| e["status"] == "complete") {
        if let Some(img) = e["images"].as_array().and_then(|a| a.iter().find(|i| i["warmup"] == false)) {
            let _ = write!(h, "<div class=card><h3>{} on {}</h3><img src=\"{}\" alt=\"Image drawn on {}, seed {}\" width=256 height=256 loading=lazy><p class=sub>Seed {}. \"{}\"</p></div>", esc(e["model_name"].as_str().unwrap_or("?")), esc(&backend_name(e["backend"].as_str().unwrap_or(""))), esc(img["file"].as_str().unwrap_or("")), esc(&backend_name(e["backend"].as_str().unwrap_or(""))), img["seed"], img["seed"], esc(id["prompt"].as_str().unwrap_or("")));
        }
    }
    h.push_str("</div>");
    h
}

fn embeddings(doc: &Value) -> String {
    let entries = doc["embeddings"].as_array().cloned().unwrap_or_default();
    if entries.is_empty() {
        return String::new();
    }
    let mut models: Vec<String> = Vec::new();
    for e in &entries {
        let m = e["model"].as_str().unwrap_or("?").to_string();
        if !models.contains(&m) {
            models.push(m);
        }
    }
    let mut h = String::from("<h2>Embeddings</h2><p class=sub>Texts per request: 1, 8 or 32, one request at a time. Short texts are about 32 tokens, passages about 256, long texts sit just under the model limit. Token counts come from the server. A backend is timed only after its vectors pass the checks in the table below.</p><div class=grid>");
    let sizes = ["short", "passage", "long"];
    let batches = ["1", "8", "32"];
    for m in &models {
        let mine: Vec<&Value> = entries.iter().filter(|e| e["model"] == m.as_str() && e["status"] == "complete").collect();
        if mine.is_empty() {
            continue;
        }
        let cats: Vec<String> = sizes.iter().flat_map(|s| batches.iter().map(move |b| format!("{s} ×{b}"))).collect();
        let pick = |f: &dyn Fn(&Value) -> Option<f64>| -> Vec<(String, Vec<Option<f64>>)> {
            mine.iter().map(|e| (backend_name(e["backend"].as_str().unwrap_or("")), sizes.iter().flat_map(|s| batches.iter().map(move |b| (s, b))).map(|(s, b)| f(&e["workloads"][*s]["batches"][*b])).collect())).collect()
        };
        let long = mine[0]["workloads"]["long"]["target_tokens"].as_u64().map_or(String::new(), |t| format!(" Long texts: {t} tokens."));
        h.push_str(&chart(&format!("{m}: input speed"), &format!("Input tokens embedded per second. Higher is better.{long}"), "tokens/s", &cats, &pick(&|v| v["input_tokens_per_second"].as_f64())));
        h.push_str(&chart(&format!("{m}: texts per second"), "Higher is better.", "texts/s", &cats, &pick(&|v| v["texts_per_second"].as_f64())));
        h.push_str(&chart(&format!("{m}: time per request"), "Median milliseconds from sending a request to its last byte. Lower is better.", "ms", &cats, &pick(&|v| median(&v["request_latency"]).map(|s| s * 1000.0))));
    }
    h.push_str("</div><div class=card>");
    let num = |v: &Value, places: usize| v.as_f64().map_or("–".into(), |x| format!("{x:.places$}"));
    let rows: Vec<Vec<String>> = entries
        .iter()
        .map(|e| {
            let (sanity, proof) = (&e["sanity"], &e["evidence"]);
            let result = if e["status"] == "complete" {
                "<span class=\"badge g\">checks passed</span>".to_string()
            } else {
                format!("<span class=\"badge c\">{}</span>", esc(e["failure"].as_str().unwrap_or("failed")))
            };
            let other = doc["embedding_backend_agreement"].as_array().into_iter().flatten().find(|a| a["model"] == e["model"] && a["backends"].as_array().is_some_and(|b| b.contains(&e["backend"])));
            let bad: Vec<String> = sizes
                .iter()
                .flat_map(|s| batches.iter().map(move |b| (s, b)))
                .flat_map(|(s, b)| e["workloads"][*s]["batches"][*b]["failures"].as_object().into_iter().flatten().map(move |(k, n)| format!("{s} ×{b}: {n} {}", esc(k))))
                .collect();
            vec![
                esc(e["model"].as_str().unwrap_or("")),
                backend_name(e["backend"].as_str().unwrap_or("")),
                result,
                sanity["dimensions_seen"].as_array().map_or("–".into(), |d| d.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
                num(&sanity["repeat_cosine"], 5),
                sanity["pairs"]["ordered_fraction"].as_f64().map_or("–".into(), |f| format!("{:.0}%", f * 100.0)),
                other.map_or("–".into(), |a| num(&a["probe_cosine"], 5)),
                esc(proof["verdict"].as_str().unwrap_or("–")),
                match (proof["layers_on_gpu"].as_u64(), proof["layers_total"].as_u64()) { (Some(a), Some(b)) => format!("{a}/{b}"), _ => "–".into() },
                e["memory"]["vram_used_peak_gib"].as_f64().map_or("–".into(), fmt),
                if bad.is_empty() { e["failed_requests"].as_u64().map_or("–".into(), |n| n.to_string()) } else { bad.join("<br>") },
                format!("<code>{}</code>", esc(&sanity["probe_sha256"].as_str().unwrap_or("").chars().take(12).collect::<String>())),
                esc(e["detail"].as_str().unwrap_or("")),
            ]
        })
        .collect();
    h.push_str(&table(&["Model", "Backend", "Result", "Dimension", "Same text twice, cosine", "Paraphrases above unrelated", "Cosine to other backend", "Placement", "Layers", "Peak VRAM, GiB", "Failed requests", "Probe vector hash", "Detail"], &rows, 99));
    h.push_str("<p class=sub>Checks: expected dimension, finite unit-length vectors, the same text embedded twice and inside a batch, and 12 paraphrase pairs scored against 12 unrelated pairs. The hash covers the vector of one fixed sentence rounded to four decimals.</p></div>");
    h
}

/// When a run started. Until method 2 `started_utc` was written as the run finished; the run id
/// begins with the time the run was asked for, which is used for those runs instead.
pub fn started(doc: &Value) -> String {
    let stored = doc["started_utc"].as_str().unwrap_or("").to_string();
    if doc["method_version"].as_u64().is_some() {
        return stored;
    }
    let id: Vec<char> = doc["run_id"].as_str().unwrap_or("").chars().take(16).collect();
    let digits = |r: std::ops::Range<usize>| id.get(r).is_some_and(|c| c.iter().all(|c| c.is_ascii_digit()));
    if id.len() == 16 && digits(0..8) && id[8] == 'T' && digits(9..15) && id[15] == 'Z' {
        let p = |r: std::ops::Range<usize>| id[r].iter().collect::<String>();
        return format!("{}-{}-{}T{}:{}:{}Z", p(0..4), p(4..6), p(6..8), p(9..11), p(11..13), p(13..15));
    }
    stored
}

pub fn render(doc: &Value) -> String {
    let cells = doc["cells"].as_array().cloned().unwrap_or_default();
    let mut models: Vec<String> = Vec::new();
    for c in &cells {
        let m = c["model"].as_str().unwrap_or("?").to_string();
        if !models.contains(&m) {
            models.push(m);
        }
    }
    let gpu = doc["gpu_label"].as_str().unwrap_or("AMD GPU");
    let mut h = format!("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>{} · amd-ai-bench</title><style>{CSS}</style><main>", esc(gpu));
    let _ = write!(
        h,
        "<h1>{}</h1><p class=sub>{} · {} preset · llama.cpp {} · amd-ai-bench {} · run <code>{}</code></p>",
        esc(gpu),
        esc(&started(doc)),
        esc(doc["preset"].as_str().unwrap_or("")),
        esc(doc["engine_tag"].as_str().unwrap_or("")),
        esc(doc["tool_version"].as_str().unwrap_or("")),
        esc(doc["run_id"].as_str().unwrap_or(""))
    );

    // Headline tiles: the fastest valid backend per model at the 2,048 / 256 request.
    h.push_str("<div class=tiles>");
    for m in &models {
        let best = cells
            .iter()
            .filter(|c| c["model"] == m.as_str())
            .filter_map(|c| Some((median(&c["single"]["2048/256"]["output_token_throughput_per_user"])?, c)))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((tps, c)) = best {
            let ttft = median(&c["single"]["2048/256"]["time_to_first_token"]).map_or("–".into(), fmt);
            let _ = write!(
                h,
                "<div class=\"card tile\"><span>{}</span><b>{} <small style=\"font-size:14px;font-weight:400\">tokens/s</small></b><span>{} · first token after {} s · 2,048 in / 256 out</span></div>",
                esc(m),
                fmt(tps),
                backend_name(c["backend"].as_str().unwrap_or("")),
                ttft
            );
        }
    }
    h.push_str("</div>");

    // One row per model and backend: the score, the ranked speed and what it cost in power.
    let glance: Vec<Vec<String>> = cells
        .iter()
        .filter(|c| c["status"] == "complete")
        .map(|c| {
            let t = &c["single"]["2048/256"];
            let e = &c["efficiency"];
            let n = |v: Option<f64>| v.map_or("–".to_string(), fmt);
            vec![
                esc(c["model"].as_str().unwrap_or("?")),
                esc(&backend_name(c["backend"].as_str().unwrap_or(""))),
                crate::score::cell(c).map_or("–".into(), |v| format!("<b>{v:.0}</b>")),
                n(median(&t["output_token_throughput_per_user"])),
                n(median(&t["time_to_first_token"])),
                n(c["memory"]["vram_used_peak_gib"].as_f64()),
                n(e["mean_power_w"].as_f64()),
                n(e["tokens_per_second_per_watt"].as_f64()),
                n(e["joules_per_output_token"].as_f64()),
            ]
        })
        .collect();
    if !glance.is_empty() {
        h.push_str("<h2>At a glance</h2><div class=card>");
        h.push_str(&table(&["Model", "Backend", "Score", "Tokens/s", "First token, s", "Peak VRAM, GiB", "Power, W", "Tokens/s per watt", "Joules per token"], &glance, 2));
        let _ = write!(
            h,
            "<p class=sub>Score: 100 is a Radeon 8050S running Qwen3-8B Q4 on ROCm ({} tokens/s generated, {} prompt tokens/s read, {} tokens/s with eight users); it is the geometric mean of those three speeds against that machine, over the ones measured. Eight users that failed count as half the most served to fewer users. Compare scores of the same model. Power is the mean during the one-user test. {} Joules per token counts the time spent reading prompts too.</p></div>",
            crate::score::REFERENCE_GENERATE,
            crate::score::REFERENCE_READ,
            crate::score::REFERENCE_EIGHT_USERS,
            crate::sensors::power_words(crate::sensors::power_scope(doc)).2
        );
    }

    let before_chat = h.len();
    h.push_str("<h2>One user</h2><p class=sub>Fixed-length requests, one at a time, prompt cache off. Median of the valid repetitions. Input counts include the chat template.</p><div class=grid>");
    for m in &models {
        let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str()).collect();
        let mut tiers: Vec<String> = Vec::new();
        for c in &mine {
            for k in c["single"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default() {
                if !tiers.contains(&k) {
                    tiers.push(k);
                }
            }
        }
        tiers.sort_by_key(|t| t.split('/').map(|x| x.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>());
        let pick = |field: &str| -> Vec<(String, Vec<Option<f64>>)> {
            mine.iter().map(|c| (backend_name(c["backend"].as_str().unwrap_or("")), tiers.iter().map(|t| median(&c["single"][t][field])).collect())).collect()
        };
        h.push_str(&chart(&format!("{m}: generation speed"), "Tokens per second after the first token. Higher is better.", "tokens/s", &tiers, &pick("output_token_throughput_per_user")));
        h.push_str(&chart(&format!("{m}: wait for the first token"), "Seconds from sending the request. Lower is better.", "s", &tiers, &pick("time_to_first_token")));
    }
    h.push_str("</div>");

    // Settings scan: one row per setting, per model and backend.
    let scan: Vec<Vec<String>> = cells
        .iter()
        .filter(|c| c["sweep"]["status"] == "complete")
        .flat_map(|c| {
            c["sweep"]["settings"].as_array().cloned().unwrap_or_default().into_iter().map(move |s| {
                let n = |v: &Value| v.as_f64().map_or("–".to_string(), fmt);
                let place = if s["gpu_layers"].as_i64().unwrap_or(0) > 0 { "GPU" } else { "CPU only" };
                vec![esc(c["model"].as_str().unwrap_or("?")), esc(&backend_name(c["backend"].as_str().unwrap_or(""))), place.to_string(), s["threads"].to_string(), s["batch"].to_string(), n(&s["read_tokens_per_second"]), n(&s["generate_tokens_per_second"])]
            })
        })
        .collect();
    if !scan.is_empty() {
        h.push_str("<h2>Settings scan</h2><div class=card>");
        h.push_str(&table(&["Model", "Backend", "Runs on", "Threads", "Batch", "Reading, tokens/s", "Generating, tokens/s"], &scan, 3));
        h.push_str("<p class=sub>The engine's own benchmark, 512 tokens read and 128 generated. Every other test in this report uses 8 threads and a batch of 2,048. A CPU-only row, when there is one, is the baseline the GPU is being compared with.</p>");
        for c in cells.iter().filter(|c| c["sweep"]["cpu_baseline"]["status"].as_str().is_some_and(|s| s != "complete")) {
            let _ = write!(h, "<p class=sub>{} on {}: no CPU-only baseline, {}.</p>", esc(c["model"].as_str().unwrap_or("?")), esc(&backend_name(c["backend"].as_str().unwrap_or(""))), esc(c["sweep"]["cpu_baseline"]["reason"].as_str().unwrap_or("not run")));
        }
        h.push_str("</div>");
    }

    // How much the repetitions of the ranked request differed. Old results carry no percentiles.
    let spread: Vec<Vec<String>> = cells
        .iter()
        .filter(|c| c["status"] == "complete")
        .flat_map(|c| {
            [("Tokens/s", "output_token_throughput_per_user"), ("First token, s", "time_to_first_token"), ("Whole request, s", "request_latency")].into_iter().filter_map(move |(label, field)| {
                let s = &c["single"]["2048/256"][field];
                let n = |k: &str| s[k].as_f64().map_or("–".to_string(), fmt);
                s["p95"].is_number().then(|| vec![esc(c["model"].as_str().unwrap_or("?")), esc(&backend_name(c["backend"].as_str().unwrap_or(""))), label.to_string(), s["n"].to_string(), n("min"), n("median"), n("p90"), n("p95"), n("p99"), n("max")])
            })
        })
        .collect();
    if !spread.is_empty() {
        h.push_str("<h2>Spread between repetitions</h2><div class=card>");
        h.push_str(&table(&["Model", "Backend", "Measure", "Requests", "Lowest", "Median", "90th", "95th", "99th", "Highest"], &spread, 3));
        h.push_str("<p class=sub>The 2,048 / 256 request, one user. Percentiles are by nearest rank. With fewer than 100 requests they sit at or next to the extreme value: read them as about the worst seen, not as an estimate of the tail.</p></div>");
    }

    if cells.iter().any(|c| c["concurrency"].as_object().is_some_and(|o| !o.is_empty())) {
        h.push_str("<h2>Several users at once</h2><p class=sub>Each client sends its next 2,048 / 256 request as soon as the last one finishes. One server slot per client.</p><div class=grid>");
        for m in &models {
            let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str()).collect();
            let mut levels: Vec<u64> = mine.iter().flat_map(|c| c["concurrency"].as_object().map(|o| o.keys().filter_map(|k| k.parse().ok()).collect::<Vec<u64>>()).unwrap_or_default()).collect();
            levels.sort();
            levels.dedup();
            let cats: Vec<String> = levels.iter().map(|l| format!("{l} client{}", if *l == 1 { "" } else { "s" })).collect();
            let pick = |f: &dyn Fn(&str, &Value) -> Option<f64>| -> Vec<(String, Vec<Option<f64>>)> {
                mine.iter().map(|c| (backend_name(c["backend"].as_str().unwrap_or("")), levels.iter().map(|l| f(&l.to_string(), &c["concurrency"][l.to_string()])).collect())).collect()
            };
            h.push_str(&chart(&format!("{m}: total output"), "Tokens per second summed over all clients. Higher is better.", "tokens/s", &cats, &pick(&|k, v| crate::load::total(k, v))));
            h.push_str(&chart(&format!("{m}: speed each user sees"), "Median tokens per second per client. Higher is better.", "tokens/s", &cats, &pick(&|k, v| crate::load::total(k, v).and(median(&v["aggregate"]["output_token_throughput_per_user"])))));
            let short: Vec<String> = mine.iter().flat_map(|c| levels.iter().filter(|l| crate::load::too_few(&l.to_string(), &c["concurrency"][l.to_string()])).map(|l| format!("{} with {l}", backend_name(c["backend"].as_str().unwrap_or(""))))).collect();
            if !short.is_empty() {
                let _ = write!(h, "<p class=sub>{}: too few requests ended inside the measured window to give a total for {}; those points are left out.</p>", esc(m), esc(&short.join(", ")));
            }
        }
        h.push_str("</div>");
    }

    if cells.iter().any(|c| c["context"]["status"] == "complete") {
        h.push_str("<h2>Long inputs</h2><p class=sub>Seconds until the first token for one request of the given input size. Cold prefills the whole input; cached repeats it with the prefix cache on, which is what a follow-up question costs.</p><div class=grid>");
        for m in &models {
            let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str() && c["context"]["status"] == "complete").collect();
            let mut sizes: Vec<u64> = mine.iter().flat_map(|c| c["context"]["sizes"].as_object().map(|o| o.keys().filter_map(|k| k.parse().ok()).collect::<Vec<u64>>()).unwrap_or_default()).collect();
            sizes.sort();
            sizes.dedup();
            if sizes.is_empty() {
                continue;
            }
            let cats: Vec<String> = sizes.iter().map(|s| if *s >= 1024 { format!("{}K tokens", s / 1024) } else { format!("{s} tokens") }).collect();
            let pick = |kind: &str| -> Vec<(String, Vec<Option<f64>>)> {
                mine.iter().map(|c| (backend_name(c["backend"].as_str().unwrap_or("")), sizes.iter().map(|z| median(&c["context"]["sizes"][z.to_string()][kind]["time_to_first_token"])).collect())).collect()
            };
            h.push_str(&chart(&format!("{m}: first token, cold"), "Lower is better.", "s", &cats, &pick("cold")));
            h.push_str(&chart(&format!("{m}: first token, cached prefix"), "Lower is better.", "s", &cats, &pick("cached")));
        }
        h.push_str("</div>");
    }

    h.push_str(&crate::openloop::section(&cells, &models));
    h.push_str(&crate::conversation::section(&cells, &models));
    h.push_str(&crate::replay::section(&cells, &models));
    h.push_str(&crate::quant::section(&cells));
    h.push_str(&quality_section(&cells, &models));

    let extras: Vec<&Value> = cells.iter().filter(|c| c["sustained"].is_object() || c["llamabench"].is_object()).collect();
    if !extras.is_empty() {
        h.push_str("<h2>Sustained load and engine-native speed</h2><p class=sub>Sustained: continuous generation at a 2,048-token prompt; the last minute compared with the first thirty seconds. llama-bench: the engine's own benchmark without HTTP or a chat template, in tokens per second.</p><div class=card>");
        let f = |v: &Value| v.as_f64().map_or("–".into(), fmt);
        let rows: Vec<Vec<String>> = extras
            .iter()
            .map(|c| {
                let (su, lb) = (&c["sustained"], &c["llamabench"]["results"]);
                let kept = match su["retention"].as_f64() {
                    Some(r) => format!("{:.1}% <span class=\"badge {}\">{}</span>", r * 100.0, if r >= 0.95 { "g" } else { "w" }, esc(su["verdict"].as_str().unwrap_or(""))),
                    None => su["failure"].as_str().map_or("–".into(), |x| format!("<span class=\"badge c\">{}</span>", esc(x))),
                };
                vec![
                    esc(c["model"].as_str().unwrap_or("")),
                    backend_name(c["backend"].as_str().unwrap_or("")),
                    f(&su["initial_tokens_per_second"]),
                    f(&su["steady_tokens_per_second"]),
                    kept,
                    f(&su["sensors"]["gpu_temp_peak_c"]),
                    f(&su["sensors"]["soc_power_peak_w"]),
                    f(&lb["pp512"]["tokens_per_second"]),
                    f(&lb["pp4096"]["tokens_per_second"]),
                    f(&lb["tg128"]["tokens_per_second"]),
                    f(&lb["tg128_d4096"]["tokens_per_second"]),
                ]
            })
            .collect();
        h.push_str(&table(&["Model", "Backend", "Start, t/s", "End, t/s", "Speed kept", "Peak GPU °C", &format!("Peak {} W", crate::sensors::power_words(crate::sensors::power_scope(doc)).1), "Prefill 512", "Prefill 4,096", "Generate 128", "Generate 128 at depth 4,096"], &rows, 2));
        h.push_str("</div>");
    }

    // A run without chat models has nothing to show in the sections above.
    if cells.is_empty() {
        h.truncate(before_chat);
    }
    h.push_str(&embeddings(doc));
    h.push_str(&image_generation(doc));
    let before_engine = h.len();

    h.push_str("<h2>What the engine actually did</h2><p class=sub>Read from the server log of each cell. A requested setting is not proof of an effective one.</p><div class=card>");
    let rows: Vec<Vec<String>> = cells
        .iter()
        .map(|c| {
            let e = &c["evidence"];
            let status = c["status"].as_str().unwrap_or("");
            let badge = if status != "complete" {
                format!("<span class=\"badge c\">{}</span>", esc(c["failure"].as_str().unwrap_or("failed")))
            } else if e["verdict"] == "full_offload" {
                "<span class=\"badge g\">all layers on GPU</span>".into()
            } else if e["verdict"] == "full_offload_with_caveats" {
                "<span class=\"badge w\">on GPU, with caveats</span>".into()
            } else if e["verdict"] == crate::endpoint::VERDICT {
                format!("<span class=badge>run by {}</span>", esc(&[e["engine"].as_str().unwrap_or("your server"), e["engine_version"].as_str().unwrap_or("")].join(" ")))
            } else {
                format!("<span class=badge>{}</span>", esc(e["verdict"].as_str().unwrap_or("unknown")))
            };
            let mut buffers = e["model_buffer_mib"].as_object().map(|o| o.iter().map(|(k, v)| format!("{} {:.1} GiB", esc(k), v.as_f64().unwrap_or(0.0) / 1024.0)).collect::<Vec<_>>().join("<br>")).unwrap_or_default();
            // Scratch memory of a gigabyte or more is weights copied for an operation the device lacks.
            for (k, v) in e["compute_buffer_mib"].as_object().into_iter().flatten().filter(|(_, v)| v.as_f64().unwrap_or(0.0) >= 1024.0) {
                buffers.push_str(&format!("<br>{} scratch {:.1} GiB", esc(k), v.as_f64().unwrap_or(0.0) / 1024.0));
            }
            let mut caveats: Vec<String> = e["fused_ops"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).filter(|m| m.contains("disabled") || m.contains("device CPU")).map(esc).collect();
            if let Some(m) = c["tensors_on_gpu"].as_object() {
                caveats.insert(0, format!("On the GPU by request: <code>{}</code>, {} tensor{}, {:.1} GiB{}", esc(m["pattern"].as_str().unwrap_or("")), m["tensors"], if m["tensors"] == 1 { "" } else { "s" }, m["mib"].as_f64().unwrap_or(0.0) / 1024.0, e["load_mode"].as_str().map_or(String::new(), |l| format!(", weights read with load mode {}", esc(l)))));
            }
            let detail = if status != "complete" { esc(c["detail"].as_str().unwrap_or("")) } else { caveats.join("<br>") };
            vec![
                esc(c["model"].as_str().unwrap_or("")),
                backend_name(c["backend"].as_str().unwrap_or("")),
                badge,
                match (e["layers_on_gpu"].as_u64(), e["layers_total"].as_u64()) { (Some(a), Some(b)) => format!("{a}/{b}"), _ => "–".into() },
                buffers,
                c["memory"]["vram_used_peak_gib"].as_f64().map_or("–".into(), fmt),
                c["memory"]["mem_available_min_gib"].as_f64().map_or("–".into(), fmt),
                detail,
                format!("<code>{}</code>", esc(c["digest"].as_str().unwrap_or(""))),
            ]
        })
        .collect();
    h.push_str(&table(&["Model", "Backend", "Placement", "Layers", "Model buffers", "Peak VRAM, GiB", "Least free RAM, GiB", "Disabled or on CPU", "Cell"], &rows, 99));
    h.push_str(&phases_table(doc, &cells));
    h.push_str(&machine_table(&cells));
    h.push_str(&energy_table(doc, &cells));
    h.push_str("</div>");
    if cells.is_empty() {
        h.truncate(before_engine);
    }

    let p = &doc["probe"];
    let g = &p["gpus"][0];
    let gib = |v: &Value| v.as_f64().map_or("–".into(), |b| format!("{:.1} GiB", b / (1u64 << 30) as f64));
    let s = |v: &Value| v.as_str().map(esc).unwrap_or_else(|| "–".into());
    let list = |v: &Value| v.as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).filter(|t| !t.is_empty()).map(|t| esc(&t)).unwrap_or_else(|| "–".into());
    let facts = vec![
        vec!["System".into(), format!("{} {} · BIOS {} ({})", s(&p["system"]["vendor"]), s(&p["system"]["product"]), s(&p["system"]["bios_version"]), s(&p["system"]["bios_date"]))],
        vec!["OS and kernel".into(), format!("{} · {}", s(&p["system"]["os"]), s(&p["system"]["kernel"]))],
        vec!["CPU".into(), format!("{} · {} cores / {} threads · microcode {}", s(&p["cpu"]["model"]), p["cpu"]["cores"], p["cpu"]["logical"], s(&p["cpu"]["microcode"]))],
        vec!["CPU power policy".into(), format!("driver {} · governor {} · preference {} · platform profile {}", list(&p["cpu"]["scaling_driver"]), list(&p["cpu"]["governor"]), list(&p["cpu"]["energy_performance_preference"]), s(&p["system"]["platform_profile"]))],
        vec!["Graphics memory".into(), format!("dedicated {} · shared (GTT) {} · system RAM {:.1} GiB", gib(&g["vram_total_bytes"]), gib(&g["gtt_total_bytes"]), p["memory"]["MemTotal"].as_f64().unwrap_or(0.0) / 1048576.0)],
        vec!["GPU".into(), format!("PCI {} rev {} · driver {} · VBIOS {} · compute target {}", s(&g["pci_device"]), s(&g["pci_revision"]), s(&g["driver"]), s(&g["vbios_version"]), p["kfd_nodes"][0]["gfx_target_version"])],
        vec!["Graphics stack".into(), format!("Mesa {} · linux-firmware {}", s(&p["software"]["mesa_package"]), s(&p["software"]["linux_firmware_package"]))],
        vec!["Power reading".into(), format!("{}{} There is no outlet meter.", crate::sensors::power_words(crate::sensors::power_scope(doc)).2, doc["power"]["card"].as_str().map_or(String::new(), |c| format!(" Read from {}{}.", esc(c), doc["power"]["reading"].as_str().map_or(String::new(), |r| format!(", {}", esc(r))))))],
    ];
    h.push_str("<h2>This machine</h2><div class=card>");
    h.push_str(&table(&["", ""], &facts, 99));
    h.push_str("</div>");
    let _ = write!(h, "<footer>Speeds are timed by the client and follow the metric definitions of NVIDIA AIPerf 0.15. Fewer than 100 samples are shown as a median, never as a percentile. Full records: <code>result.json</code>, <code>requests.jsonl</code>. {INDEPENDENT}</footer></main></html>");
    h
}

/// Output-quality check: correct answers per category for each backend, and whether two backends
/// that ran the same model graded the same questions the same way. Counts only: with about 30
/// questions per category a percentage would suggest a precision that is not there.
/// What the machine was doing while a model loaded, read prompts and wrote replies.
fn phases_table(doc: &Value, cells: &[Value]) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in cells {
        for (key, name) in [("load", "Loading the model"), ("read_prompt", "Reading prompts"), ("write_reply", "Writing replies")] {
            let p = &c["phases"][key];
            if !p.is_object() {
                continue;
            }
            let n = |k: &str| p[k].as_f64().map_or("–".into(), fmt);
            let count = |k: &str| p[k].as_f64().map_or("–".into(), |v| format!("{v:.0}"));
            rows.push(vec![esc(c["model"].as_str().unwrap_or("")), backend_name(c["backend"].as_str().unwrap_or("")), name.into(), n("seconds"), n("gpu_busy_mean_percent"), n("soc_power_mean_w"), n("vram_used_peak_gib"), n("gtt_used_peak_gib"), n("mem_available_min_gib"), count("major_faults"), count("swapped_out_pages")]);
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    format!("<h3>By phase</h3><p class=sub>One-user test only. {} Faults read from disk and pages swapped out are for the whole machine.</p>{}",
        crate::sensors::power_words(crate::sensors::power_scope(doc)).2,
        table(&["Model", "Backend", "Phase", "Seconds", "GPU busy, %", &format!("{}, W", crate::sensors::power_words(crate::sensors::power_scope(doc)).0), "Peak VRAM, GiB", "Peak shared (GTT), GiB", "Least free RAM, GiB", "Faults read from disk", "Pages swapped out"], &rows, 3))
}

/// The phases of a cell as stored: loading, reading, writing, then each level of users.
fn phase_names(c: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = [("load", "Loading the model"), ("read_prompt", "Reading prompts"), ("write_reply", "Writing replies")].iter().map(|(k, n)| (k.to_string(), n.to_string())).collect();
    let mut levels: Vec<u64> = c["phases"].as_object().into_iter().flatten().filter_map(|(k, _)| k.strip_prefix("users_")?.parse().ok()).collect();
    levels.sort_unstable();
    out.extend(levels.into_iter().map(|n| (format!("users_{n}"), format!("{n} user{}", if n == 1 { "" } else { "s" }))));
    out.retain(|(k, _)| c["phases"][k].is_object());
    out
}

/// What the engine server and the machine did in each phase: CPU time, where the server's
/// threads ran, time spent waiting, and the server's memory. Older results have none of it.
fn machine_table(cells: &[Value]) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in cells {
        for (key, name) in phase_names(c) {
            let p = &c["phases"][&key];
            if p["cpu_busy_cores"].is_null() && p["server_cpu_cores"].is_null() {
                continue;
            }
            let n = |k: &str| p[k].as_f64().map_or("–".into(), fmt);
            let pair = |a: &str, b: &str| match (p[a].as_f64(), p[b].as_f64()) {
                (None, None) => "–".to_string(),
                (x, y) => format!("{} / {}", x.map_or("–".into(), fmt), y.map_or("–".into(), fmt)),
            };
            let memory = match ["server_anon_peak_gib", "server_shmem_peak_gib", "server_file_peak_gib"].map(|k| p[k].as_f64()) {
                [None, None, None] => "–".to_string(),
                v => v.map(|x| x.map_or("–".into(), fmt)).join(" / "),
            };
            let ccd = p["server_cpu_share_by_l3"].as_array().map_or("–".into(), |v| v.iter().filter_map(|x| x.as_f64()).map(|x| format!("{:.0}", x * 100.0)).collect::<Vec<_>>().join(" / "));
            rows.push(vec![esc(c["model"].as_str().unwrap_or("")), backend_name(c["backend"].as_str().unwrap_or("")), name, n("server_cpu_cores"), n("server_busy_threads_mean"), n("cpu_busy_cores"), ccd, n("pressure_cpu_some_percent"), pair("pressure_memory_some_percent", "pressure_memory_full_percent"), pair("pressure_io_some_percent", "pressure_io_full_percent"), memory, n("server_swap_peak_gib")]);
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    format!("<h3>What the machine was doing</h3><p class=sub>Cores are CPU time per second: 1 is one core kept busy. A busy thread ran at least half of each quarter second. The cache groups are the CPU's last-level caches, on a Ryzen its CCDs, in order of their first CPU. Waiting is the share of time some task, or every task (after the slash), was held up for CPU, memory or storage (Linux pressure stall information). Server memory is its own memory, the shared memory it holds (ROCm keeps its pinned host buffers there) and the file pages it maps.</p>{}",
        table(&["Model", "Backend", "Phase", "Server CPU, cores", "Busy server threads", "Machine CPU, cores", "Server CPU by cache group, %", "Waiting on CPU, %", "Waiting on memory, %", "Waiting on storage, %", "Server memory, own / shared / file, GiB", "Server swap, GiB"], &rows, 3))
}

/// Energy per token while reading prompts, while writing replies and at each level of users,
/// from the power reading (package or card, see `sensors::power_words`), in all and above what
/// the machine used at rest.
fn energy_table(doc: &Value, cells: &[Value]) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in cells {
        let mut parts: Vec<(String, &Value, &str)> = Vec::new();
        let by = &c["efficiency"]["by_phase"];
        let tier = by["tier"].as_str().unwrap_or("");
        let prompt = tier.split('/').next().and_then(|t| t.parse::<u64>().ok()).map_or(String::new(), |t| format!(" of {}", group(t)));
        parts.push((format!("Reading prompts{prompt} tokens"), &by["read_prompt"], "input"));
        parts.push(("Writing replies, one user".into(), &by["write_reply"], "output"));
        let mut levels: Vec<(u64, &Value)> = c["concurrency"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.parse().ok()?, &v["energy"]))).collect();
        levels.sort_by_key(|l| l.0);
        for (n, e) in levels {
            parts.push((format!("{n} user{}", if n == 1 { "" } else { "s" }), e, "output"));
        }
        for (name, e, per) in parts {
            if !e.is_object() {
                continue;
            }
            let n = |k: &str| e[k].as_f64().map_or("–".into(), fmt);
            // A prompt token costs hundredths of a joule: three decimals keep two figures.
            let j = |k: &str| e[k].as_f64().map_or("–".into(), |v| if v < 1.0 { format!("{v:.3}") } else { fmt(v) });
            rows.push(vec![esc(c["model"].as_str().unwrap_or("")), backend_name(c["backend"].as_str().unwrap_or("")), name, n("seconds"), n("mean_power_w"), j(&format!("joules_per_{per}_token")), j(&format!("joules_per_{per}_token_above_idle"))]);
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    let scope = crate::sensors::power_scope(doc);
    let (heading, _, sentence) = crate::sensors::power_words(scope);
    let what = match scope { "package" => "the package used", "card" => "the card used", _ => "the power reading was" };
    let rest = doc["idle"]["mean_power_w"].as_f64().map_or("The machine was not read at rest, so nothing is given above it.".to_string(), |w| format!("At rest before the first cell {what} {w:.1} W."));
    format!("<h3>Energy by phase</h3><p class=sub>{sentence} Readings are joined with straight lines. Reading prompts is per prompt token, the rest per reply token. Levels of users count the reply tokens written inside their window. {rest}</p>{}",
        table(&["Model", "Backend", "Phase", "Seconds", &format!("{heading}, W"), "Joules per token", "Above rest, J per token"], &rows, 3))
}

/// 2048 as 2,048.
fn group(n: u64) -> String {
    let s = n.to_string();
    s.as_bytes().rchunks(3).rev().map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join(",")
}

fn quality_section(cells: &[Value], models: &[String]) -> String {
    use crate::quality::{agreement, CATEGORIES};
    if !cells.iter().any(|c| c["quality"].is_object()) {
        return String::new();
    }
    let label = |c: &str| match c {
        "knowledge" => "Knowledge".to_string(),
        "maths" => "Maths".into(),
        "logic" => "Logic".into(),
        "code" => "Code reading".into(),
        "tool" => "Tool calls".into(),
        other => other.to_string(),
    };
    let mut h = String::from("<h2>Output quality check</h2><p class=sub>A fixed set of easy questions with one right answer each, asked at temperature 0 with a fixed seed and graded by strict rules. It does not rank models. It shows whether a backend, driver or quantization changes what the same model answers. A gap of one or two questions is not evidence of a difference: one changed token can flip a question.</p><div class=grid>");
    for m in models {
        let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str() && c["quality"].is_object()).collect();
        if mine.is_empty() {
            continue;
        }
        // Cells with any graded reply are charted. A run cut short keeps its counts and gets a badge.
        let graded: Vec<&Value> = mine.iter().copied().filter(|c| c["quality"]["overall"]["items"].as_u64().is_some_and(|n| n > 0)).collect();
        let _ = write!(h, "<div class=card><h3>{}: correct answers</h3><p class=sub>Questions answered correctly in each category. Higher is better.</p>", esc(m));
        let names: Vec<String> = graded.iter().map(|c| backend_name(c["backend"].as_str().unwrap_or(""))).collect();
        if !graded.is_empty() {
            let cats: Vec<String> = CATEGORIES.iter().map(|c| label(c)).collect();
            let series: Vec<(String, Vec<Option<f64>>)> = graded.iter().zip(&names).map(|(c, n)| (n.clone(), CATEGORIES.iter().map(|k| c["quality"]["categories"][k]["correct"].as_f64()).collect())).collect();
            if names.len() > 1 {
                h.push_str(&legend(&names));
            }
            // A lone chart in a full-width card would be scaled to twice the size of the others.
            let _ = write!(h, "<div style=\"max-width:470px\">{}</div>", bars_as(&cats, &series, "correct", &|v| format!("{v:.0}")));
            let score = |v: &Value| {
                let n = |k: &str| v[k].as_u64().unwrap_or(0);
                let mut s = format!("{}/{}", n("correct"), n("items"));
                for (k, word) in [("unparseable", "unparseable"), ("request_failed", "failed")] {
                    if n(k) > 0 {
                        let _ = write!(s, "<br><span class=sub>{} {word}</span>", n(k));
                    }
                }
                s
            };
            let mut rows: Vec<Vec<String>> = CATEGORIES.iter().map(|k| std::iter::once(label(k)).chain(graded.iter().map(|c| score(&c["quality"]["categories"][k]))).collect()).collect();
            rows.push(std::iter::once("All questions".to_string()).chain(graded.iter().map(|c| score(&c["quality"]["overall"]))).collect());
            let mut head = vec!["Category"];
            head.extend(names.iter().map(|s| s.as_str()));
            let _ = write!(h, "<details open><summary>Table</summary>{}</details>", table(&head, &rows, 1));
        }
        for c in &mine {
            let q = &c["quality"];
            if q["status"] != "complete" {
                let _ = write!(h, "<p class=sub>{}: <span class=\"badge c\">{}</span> {}</p>", backend_name(c["backend"].as_str().unwrap_or("")), esc(q["failure"].as_str().unwrap_or("failed")), esc(q["detail"].as_str().unwrap_or("")));
            }
        }
        let complete: Vec<&Value> = graded.iter().copied().filter(|c| c["quality"]["status"] == "complete").collect();
        for (i, a) in complete.iter().enumerate() {
            for b in &complete[i + 1..] {
                let (na, nb) = (backend_name(a["backend"].as_str().unwrap_or("")), backend_name(b["backend"].as_str().unwrap_or("")));
                let Some(x) = agreement(&a["quality"], &b["quality"]) else {
                    let _ = write!(h, "<p class=sub>{na} and {nb} ran different question sets, so they are not compared.</p>");
                    continue;
                };
                let (sa, sb) = (a["quality"]["overall"]["correct"].as_i64().unwrap_or(0), b["quality"]["overall"]["correct"].as_i64().unwrap_or(0));
                let gap = match (sa - sb).abs() {
                    0 => "The totals are equal.".to_string(),
                    d @ 1..=2 => format!("The totals are {d} apart, too few to call a difference."),
                    d => format!("The totals are {d} apart. Rerun before reading this as damage, and look at which questions changed."),
                };
                let differing = x.outcome_differs.len();
                let badge = if differing == 0 { "g" } else { "w" };
                let ids = if differing == 0 { String::new() } else { format!(" (<code>{}</code>{})", x.outcome_differs.iter().take(12).map(|s| esc(s)).collect::<Vec<_>>().join("</code>, <code>"), if differing > 12 { ", …" } else { "" }) };
                let _ = write!(
                    h,
                    "<p class=sub><span class=\"badge {badge}\">{na} vs {nb}: {differing} of {} questions graded differently</span>{ids}. The reply text differed on {} questions. {gap}</p>",
                    x.compared, x.text_differs
                );
            }
        }
        if let Some(set) = mine.iter().find_map(|c| c["quality"]["set"]["sha256"].as_str().map(|s| (c["quality"]["set"]["version"].as_str().unwrap_or(""), s))) {
            let _ = write!(h, "<p class=sub>Question set {} <code>{}</code>. Replies are stored as hashes only.</p>", esc(set.0), esc(&set.1.chars().take(16).collect::<String>()));
        }
        h.push_str("</div>");
    }
    h + "</div>"
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_backend_label_splits_into_engine_and_channel() {
        assert_eq!(backend_label("rocm"), "llama.cpp · ROCm");
        assert_eq!(backend_label("ollama-rocm"), "ollama · ROCm");
        assert_eq!(backend_label("fastflowlm-npu"), "fastflowlm · NPU");
        assert_eq!(split_backend("openai-compatible"), ("openai-compatible".to_string(), None));
        // A build the user brought names its build number; the pinned ids read as before.
        assert_eq!(backend_label("llamacpp-b13990-vulkan"), "llama.cpp b13990 · Vulkan");
        assert_eq!((backend_name("llamacpp-b13990-rocm"), backend_label("llamacpp-own-cpu")), ("llama.cpp b13990 · ROCm".to_string(), "llama.cpp, own build · CPU".to_string()));
        assert_eq!((backend_label("vulkan"), backend_label("llamacpp-bx-vulkan")), ("llama.cpp · Vulkan".to_string(), "llamacpp-bx · Vulkan".to_string()));
        assert_eq!((backend_name("rocm"), backend_name("ollama-rocm"), backend_label("")), ("ROCm".to_string(), "ollama · ROCm".to_string(), "?".to_string()));
    }

    #[test]
    fn renders_cells_and_failures() {
        let cell = |backend: &str, tps: f64| json!({"model": "m<1>", "backend": backend, "status": "complete", "digest": "abc", "evidence": {"verdict": "full_offload_with_caveats", "layers_on_gpu": 3, "layers_total": 3, "model_buffer_mib": {"ROCm0": 2048.0}, "fused_ops": ["X set to disabled"]},
            "single": {"2048/256": {"output_token_throughput_per_user": {"median": tps}, "time_to_first_token": {"median": 1.5}}}, "concurrency": {"4": {"aggregate": {"output_token_throughput": 90.0, "output_token_throughput_per_user": {"median": 22.0}}}}, "memory": {}});
        let failed = json!({"model": "m<1>", "backend": "vulkan", "status": "failed", "failure": "out_of_memory", "detail": "boom", "evidence": {}, "single": {}, "concurrency": {}});
        let html = render(&json!({"gpu_label": "Radeon <test>", "cells": [cell("rocm", 44.5), failed], "probe": {}}));
        assert!(html.contains("Radeon &lt;test&gt;") && !html.contains("<test>"));
        assert!(html.contains("44.5") && html.contains("out_of_memory") && html.contains("X set to disabled"));
        assert!(html.contains("class=\"rocm\"") && html.contains("4 clients"));
        assert!(!html.contains("<script"));
        assert!(!html.contains("Embeddings") && !html.contains("Output quality check"));
        // A placement asked for, and weights copied to the host for an operation, are both shown.
        let mut moved = cell("rocm", 4.6);
        moved["tensors_on_gpu"] = json!({"pattern": "per_layer<x>", "tensors": 1, "mib": 10987.0, "names": ["per_layer_token_embd.weight"]});
        moved["evidence"]["compute_buffer_mib"] = json!({"ROCm0": 208.6, "ROCm_Host": 11032.0});
        moved["evidence"]["load_mode"] = json!("none");
        let html = render(&json!({"gpu_label": "g", "cells": [moved], "probe": {}}));
        assert!(html.contains("On the GPU by request: <code>per_layer&lt;x&gt;</code>, 1 tensor, 10.7 GiB, weights read with load mode none"));
        assert!(html.contains("ROCm_Host scratch 10.8 GiB") && !html.contains("ROCm0 scratch"));
    }

    #[test]
    fn the_machine_and_energy_tables_appear_only_for_results_that_have_them() {
        let phases = json!({"read_prompt": {"seconds": 4.0, "server_cpu_cores": 1.02, "cpu_busy_cores": 1.4, "server_busy_threads_mean": 1.0, "server_cpu_share_by_l3": [0.97, 0.03], "pressure_cpu_some_percent": 0.5, "pressure_memory_some_percent": 0.0, "pressure_memory_full_percent": 0.0, "server_anon_peak_gib": 0.6, "server_shmem_peak_gib": 13.4, "server_file_peak_gib": 0.4},
            "users_4": {"seconds": 40.0, "server_cpu_cores": 1.1, "cpu_busy_cores": 1.5}, "users_8": {"seconds": 41.0, "cpu_busy_cores": 1.6}});
        let cell = json!({"model": "m", "backend": "rocm", "status": "complete", "single": {}, "evidence": {}, "memory": {}, "phases": phases,
            "efficiency": {"status": "complete", "by_phase": {"tier": "2048/256", "read_prompt": {"seconds": 4.0, "mean_power_w": 98.0, "joules_per_input_token": 0.0957, "joules_per_input_token_above_idle": 0.0811}, "write_reply": {"seconds": 11.0, "mean_power_w": 88.0, "joules_per_output_token": 1.89}}},
            "concurrency": {"8": {"energy": {"seconds": 41.0, "mean_power_w": 104.0, "joules_per_output_token": 1.5}}, "4": {"energy": {"seconds": 40.0, "mean_power_w": 101.0, "joules_per_output_token": 1.9}}}});
        let html = render(&json!({"gpu_label": "g", "cells": [cell.clone()], "idle": {"mean_power_w": 12.34}, "power": {"scope": "package", "card": "card1", "reading": "power1_average"}, "probe": {}}));
        for want in ["What the machine was doing", "97 / 3", "0.60 / 13.4 / 0.40", "Energy by phase", "Reading prompts of 2,048 tokens", "0.096", "0.081", "1.89", "At rest before the first cell the package used 12.3 W", "Package power, W", "Read from card1, power1_average"] {
            assert!(html.contains(want), "{want}");
        }
        // A discrete card reports only itself, and the report says so wherever it shows watts.
        let card = render(&json!({"gpu_label": "g", "cells": [cell.clone()], "idle": {"mean_power_w": 30.0}, "power": {"scope": "card", "card": "card0", "reading": "power1_input"}, "probe": {}}));
        for want in ["the card used 30.0 W", "Card power, W", "the CPU and the rest of the machine are not counted"] {
            assert!(card.contains(want), "{want}");
        }
        assert!(!card.contains("Package power"));
        // Runs from before the tool said so: a GPU without memory of its own is integrated.
        let earlier = render(&json!({"gpu_label": "g", "cells": [cell], "idle": {"mean_power_w": 9.0}, "probe": {"kfd_nodes": [{"local_mem_size_bytes": 0}]}}));
        assert!(earlier.contains("the package used 9.0 W"));
        // Levels in order of users.
        assert!(html.find(">4 users<").unwrap() < html.find(">8 users<").unwrap());
        let old = json!({"model": "m", "backend": "rocm", "status": "complete", "single": {}, "evidence": {}, "memory": {}, "phases": {"read_prompt": {"seconds": 4.0, "gpu_busy_mean_percent": 90.0}}, "efficiency": {"status": "complete", "mean_power_w": 90.0}});
        let html = render(&json!({"gpu_label": "g", "cells": [old], "probe": {}}));
        assert!(!html.contains("What the machine was doing") && !html.contains("Energy by phase"));
        assert_eq!((group(2048), group(512), group(1234567)), ("2,048".to_string(), "512".to_string(), "1,234,567".to_string()));
    }

    #[test]
    fn renders_embeddings_with_failures_escaped() {
        let row = |tps: f64| json!({"status": "complete", "input_tokens_per_second": tps, "texts_per_second": tps / 32.0, "request_latency": {"median": 0.004}, "failures": {}});
        let good = json!({"model": "e<1>", "backend": "rocm", "status": "complete", "failed_requests": 2, "evidence": {"verdict": "full_offload", "layers_on_gpu": 12, "layers_total": 12}, "memory": {"vram_used_peak_gib": 1.5},
            "sanity": {"dimensions_seen": [768], "repeat_cosine": 1.0, "pairs": {"ordered_fraction": 0.9792}, "probe_sha256": "0123456789abcdef0123"},
            "workloads": {"short": {"batches": {"1": row(5120.0), "8": {"status": "failed", "failure": "http_error", "failures": {"http_<error>": 2}}}}, "long": {"target_tokens": 2016, "batches": {"32": row(9000.0)}}}});
        let bad = json!({"model": "e<1>", "backend": "vulkan", "status": "failed", "failure": "sanity_failed", "detail": "failed checks: <pairs_ordered>", "evidence": {}, "workloads": {}, "sanity": {"repeat_cosine": 0.5}});
        let html = render(&json!({"gpu_label": "g", "cells": [], "probe": {}, "embeddings": [good, bad], "embedding_backend_agreement": [{"model": "e<1>", "backends": ["rocm", "vulkan"], "probe_cosine": 0.99987}]}));
        assert!(html.contains("<h2>Embeddings</h2>") && html.contains("e&lt;1&gt;: input speed") && !html.contains("e<1>"));
        assert!(html.contains("5120") && html.contains("short ×1") && html.contains("4.00") && html.contains("Long texts: 2016 tokens."));
        assert!(html.contains("98%") && html.contains("0.99987") && html.contains("12/12") && html.contains("<code>0123456789ab</code>"));
        assert!(html.contains("sanity_failed") && html.contains("&lt;pairs_ordered&gt;") && html.contains("short ×8: 2 http_&lt;error&gt;"));
        assert!(html.contains("class=\"rocm\"") && !html.contains("class=\"vulkan\"") && !html.contains("<script"));
    }

    #[test]
    fn quality_shows_counts_and_agreement() {
        let quality = |tool: u64, flipped: &str| {
            let tally = |correct: u64, items: u64| json!({"items": items, "correct": correct, "wrong": items - correct, "unparseable": 0, "request_failed": 0});
            let mut cats = serde_json::Map::new();
            for c in crate::quality::CATEGORIES {
                cats.insert(c.into(), tally(if c == "tool" { tool } else { 29 }, 30));
            }
            cats["maths"] = json!({"items": 30, "correct": 29, "wrong": 0, "unparseable": 1, "request_failed": 0});
            let questions: Vec<Value> = ["a-1", "a-2", "<b>"].iter().map(|id| json!({"id": id, "outcome": if *id == flipped { "wrong" } else { "correct" }, "reply_sha256": format!("{id}{flipped}")})).collect();
            json!({"status": "complete", "set": {"version": "v1", "sha256": "ab".repeat(32), "items": 150}, "overall": tally(116 + tool, 150), "categories": cats, "questions": questions})
        };
        let cell = |backend: &str, q: Value| json!({"model": "m<1>", "backend": backend, "status": "complete", "evidence": {}, "single": {}, "concurrency": {}, "quality": q});
        let html = render(&json!({"gpu_label": "gpu", "probe": {}, "cells": [cell("rocm", quality(27, "")), cell("vulkan", quality(26, "<b>"))]}));
        assert!(html.contains("Output quality check") && html.contains("m&lt;1&gt;: correct answers"));
        assert!(html.contains("<td class=n>27/30</td>") && html.contains("<td class=n>26/30</td>") && html.contains("143/150") && html.contains("1 unparseable"));
        let section = html.split("Output quality check").nth(1).unwrap().split("<h2>").next().unwrap();
        assert!(section.contains(">27</text>") && section.contains("ROCm, Tool calls: 27 correct") && !section.contains(">27.0<") && !section.contains('%'), "counts, not decimals");
        assert!(html.contains("ROCm vs Vulkan: 1 of 3 questions graded differently") && html.contains("<code>&lt;b&gt;</code>") && !html.contains("<b>"));
        assert!(html.contains("The totals are 1 apart, too few to call a difference."));
        assert!(html.contains("class=\"rocm\"") && html.contains("class=\"vulkan\"") && !html.contains("<script"));

        let same = render(&json!({"cells": [cell("rocm", quality(27, "")), cell("vulkan", quality(27, ""))], "probe": {}}));
        assert!(same.contains("badge g\">ROCm vs Vulkan: 0 of 3 questions graded differently") && same.contains("The totals are equal."));
        let far = render(&json!({"cells": [cell("rocm", quality(27, "")), cell("vulkan", quality(20, ""))], "probe": {}}));
        assert!(far.contains("The totals are 7 apart. Rerun before reading this as damage"));
        let broken = json!({"status": "failed", "failure": "request_failures", "detail": "5 requests in a row failed"});
        let lone = render(&json!({"cells": [cell("rocm", quality(27, "")), cell("vulkan", broken)], "probe": {}}));
        assert!(lone.contains("badge c\">request_failures") && !lone.contains("graded differently"));
    }
}
