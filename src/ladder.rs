//! Ladder: rank replay results kept in a folder, one board per request file.
//!
//! Results of `--replay` only compare within the same request file, so the page groups them by
//! the file's checksum. Within a group there is one row per machine, model and engine (the
//! newest run wins), ranked by requests a minute when sent one at a time. The page is a single
//! file with no outside resources, so it can be kept in a private repository and opened locally.

use crate::report::{backend_label, esc, fmt};
use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
struct Row {
    machine: String,
    gpu: String,
    model: String,
    engine: String,
    date: String,
    started: String,
    tool: String,
    scenarios: Vec<Value>,
    runs: usize,
}

#[derive(Debug, Default)]
struct Group {
    name: Option<String>,
    requests: u64,
    rows: Vec<Row>,
}

fn find(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if depth < 8 && p.file_name().is_some_and(|n| n != "logs" && n != ".git") {
                find(&p, out, depth + 1);
            }
        } else if p.extension().is_some_and(|e| e == "json") {
            out.push(p);
        }
    }
}

/// A label for the request file, given with `--replay-name`. Kept short and plain.
pub fn valid_name(s: &str) -> Result<String, String> {
    if !s.is_empty() && s.len() <= 40 && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        Ok(s.to_string())
    } else {
        Err("a name is 1 to 40 letters, digits, dots, dashes or underscores".into())
    }
}

fn pattern(s: &Value) -> (u64, u64) {
    (s["concurrency"].as_u64().unwrap_or(1), s["gap_seconds"].as_f64().unwrap_or(0.0).round() as u64)
}

fn pattern_name(p: (u64, u64)) -> String {
    let base = if p.0 == 1 { "one at a time".to_string() } else { format!("{} at a time", p.0) };
    if p.1 > 0 { format!("{base}, {}s apart", p.1) } else { base }
}

fn collect(docs: &[Value]) -> BTreeMap<String, Group> {
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    for d in docs.iter().filter(|d| d["schema"].as_str().is_some_and(|s| s.ends_with("/result/1"))) {
        let sys = &d["probe"]["system"];
        let machine = [sys["vendor"].as_str(), sys["product"].as_str()].into_iter().flatten().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
        let started = d["started_utc"].as_str().unwrap_or("").to_string();
        for c in d["cells"].as_array().into_iter().flatten() {
            let r = &c["replay"];
            let (Some(sha), Some(sc)) = (r["file_sha256"].as_str(), r["scenarios"].as_array().filter(|s| !s.is_empty())) else { continue };
            let g = groups.entry(sha.to_string()).or_default();
            g.requests = r["requests"].as_u64().unwrap_or(0);
            if let Some(n) = r["name"].as_str().and_then(|n| valid_name(n).ok()) {
                g.name = Some(n);
            }
            let row = Row {
                machine: if machine.is_empty() { "unknown machine".into() } else { machine.clone() },
                gpu: d["gpu_label"].as_str().unwrap_or("").to_string(),
                model: c["model"].as_str().unwrap_or("").to_string(),
                engine: backend_label(c["backend"].as_str().unwrap_or("")),
                date: started.get(..10).unwrap_or("").to_string(),
                started: started.clone(),
                tool: d["tool_version"].as_str().unwrap_or("").to_string(),
                scenarios: sc.clone(),
                runs: 1,
            };
            // One row per machine, model and engine: the newest run is shown.
            match g.rows.iter_mut().find(|x| x.machine == row.machine && x.gpu == row.gpu && x.model == row.model && x.engine == row.engine) {
                Some(old) => {
                    let runs = old.runs + 1;
                    if row.started >= old.started {
                        *old = row;
                    }
                    old.runs = runs;
                }
                None => g.rows.push(row),
            }
        }
    }
    for g in groups.values_mut() {
        g.rows.sort_by(|a, b| lead(b).total_cmp(&lead(a)));
    }
    groups
}

fn scenario<'a>(r: &'a Row, p: (u64, u64)) -> Option<&'a Value> {
    r.scenarios.iter().find(|s| pattern(s) == p)
}

/// What a row is ranked by: requests a minute in its first pattern.
fn lead(r: &Row) -> f64 {
    r.scenarios.first().and_then(|s| s["requests_per_minute"].as_f64()).unwrap_or(0.0)
}

fn patterns(g: &Group) -> Vec<(u64, u64)> {
    let mut all: Vec<(u64, u64)> = Vec::new();
    for s in g.rows.iter().flat_map(|r| r.scenarios.iter()) {
        if !all.contains(&pattern(s)) {
            all.push(pattern(s));
        }
    }
    all
}

fn title(sha: &str, g: &Group) -> String {
    g.name.clone().unwrap_or_else(|| format!("requests {}", sha.get(..12).unwrap_or(sha)))
}

fn html(groups: &BTreeMap<String, Group>) -> String {
    let results: usize = groups.values().map(|g| g.rows.len()).sum();
    let mut h = format!("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>Replay ladder</title><style>{CSS}</style><main><p class=tag>amd-ai-bench · replay ladder</p><h1>{} result{} over {} request file{}</h1><p class=sub>Each board ranks the results for one request file, by requests a minute when the requests are sent one after another. Figures from different files are never compared. The request files and the replies are not here: results hold sizes, times and reply checksums only.</p>", results, if results == 1 { "" } else { "s" }, groups.len(), if groups.len() == 1 { "" } else { "s" });
    if groups.is_empty() {
        h.push_str("<p class=sub>No replay results were found in this folder.</p>");
    }
    for (sha, g) in groups {
        let pats = patterns(g);
        let best = g.rows.first().map(lead).unwrap_or(0.0).max(1e-9);
        let machines = g.rows.iter().map(|r| (&r.machine, &r.gpu)).collect::<std::collections::BTreeSet<_>>().len();
        h.push_str(&format!("<section><h2>{}</h2><p class=sub>{} requests · checksum <code>{}</code> · {} result{} · {} machine{}</p><div class=wrap><table><thead><tr><th>#</th><th>Machine</th><th>Model</th><th>Engine</th>", esc(&title(sha, g)), g.requests, esc(sha.get(..16).unwrap_or(sha)), g.rows.len(), if g.rows.len() == 1 { "" } else { "s" }, machines, if machines == 1 { "" } else { "s" }));
        for p in &pats {
            h.push_str(&format!("<th class=n colspan=3>{}</th>", esc(&pattern_name(*p))));
        }
        h.push_str("<th>Date</th></tr><tr class=u><th></th><th></th><th></th><th></th>");
        for _ in &pats {
            h.push_str("<th class=n>requests / min</th><th class=n>first word, s</th><th class=n>tokens / s</th>");
        }
        h.push_str("<th></th></tr></thead><tbody>");
        for (i, r) in g.rows.iter().enumerate() {
            h.push_str(&format!("<tr><td class=rk>{}</td><td><b>{}</b><small>{}</small></td><td>{}</td><td>{}</td>", i + 1, esc(&r.machine), esc(&r.gpu), esc(&r.model), esc(&r.engine)));
            for (k, p) in pats.iter().enumerate() {
                match scenario(r, *p) {
                    Some(s) => {
                        let rpm = s["requests_per_minute"].as_f64().unwrap_or(0.0);
                        let failed = s["failed"].as_u64().unwrap_or(0);
                        let bar = if k == 0 { format!("<i style=\"width:{:.1}%\"></i>", (rpm / best * 100.0).clamp(0.0, 100.0)) } else { String::new() };
                        h.push_str(&format!("<td class=\"n v\">{bar}<b>{}</b>{}</td><td class=n>{}</td><td class=n>{}</td>", fmt(rpm), if failed > 0 { format!("<small class=bad>{failed} failed</small>") } else { String::new() }, s["time_to_first_token"]["median"].as_f64().map_or("–".into(), |x| format!("{x:.2}")), s["output_tokens_per_second"].as_f64().map_or("–".into(), fmt)));
                    }
                    None => h.push_str("<td class=n>–</td><td class=n>–</td><td class=n>–</td>"),
                }
            }
            h.push_str(&format!("<td>{}<small>aab {}{}</small></td></tr>", esc(&r.date), esc(&r.tool), if r.runs > 1 { format!(" · newest of {}", r.runs) } else { String::new() }));
        }
        h.push_str("</tbody></table></div></section>");
    }
    h.push_str("</main></html>");
    h
}

fn markdown(groups: &BTreeMap<String, Group>) -> String {
    let mut m = String::from("# Replay ladder\n");
    for (sha, g) in groups {
        let pats = patterns(g);
        m.push_str(&format!("\n## {}\n\n{} requests, checksum `{}`.\n\n| # | Machine | Model | Engine |", title(sha, g), g.requests, sha.get(..16).unwrap_or(sha)));
        for p in &pats {
            m.push_str(&format!(" {}: requests/min | first word, s | tokens/s |", pattern_name(*p)));
        }
        m.push_str(" Date |\n|---|---|---|---|");
        m.push_str(&"---:|---:|---:|".repeat(pats.len()));
        m.push_str("---|\n");
        let cell = |s: &str| s.replace('|', "/");
        for (i, r) in g.rows.iter().enumerate() {
            m.push_str(&format!("| {} | {} | {} | {} |", i + 1, cell(&r.machine), cell(&r.model), cell(&r.engine)));
            for p in &pats {
                match scenario(r, *p) {
                    Some(s) => m.push_str(&format!(" {} | {} | {} |", s["requests_per_minute"].as_f64().map_or("–".into(), fmt), s["time_to_first_token"]["median"].as_f64().map_or("–".into(), |x| format!("{x:.2}")), s["output_tokens_per_second"].as_f64().map_or("–".into(), fmt))),
                    None => m.push_str(" – | – | – |"),
                }
            }
            m.push_str(&format!(" {} |\n", r.date));
        }
    }
    m
}

/// Read every result under `folder` and write the page to `out` and a table beside it.
/// Returns (boards, rows).
pub fn build(folder: &Path, out: &Path) -> Result<(usize, usize)> {
    let mut files = Vec::new();
    find(folder, &mut files, 0);
    let docs: Vec<Value> = files.iter().filter_map(|p| fs::read_to_string(p).ok()).filter_map(|t| serde_json::from_str(&t).ok()).collect();
    let groups = collect(&docs);
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    fs::write(out, html(&groups)).with_context(|| format!("cannot write {}", out.display()))?;
    fs::write(out.with_extension("md"), markdown(&groups))?;
    Ok((groups.len(), groups.values().map(|g| g.rows.len()).sum()))
}

const CSS: &str = "
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#050505;color:#f4f1ea;font:15px/1.55 ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif}
main{max-width:1560px;margin:0 auto;padding:56px 28px 96px}
.tag{font:12px/1 ui-monospace,Menlo,monospace;letter-spacing:.14em;text-transform:uppercase;color:#ffb224;margin:0 0 18px}
h1{font-size:40px;line-height:1.1;letter-spacing:-.02em;margin:0 0 14px;font-weight:600}
h2{font-size:22px;margin:0 0 4px;font-weight:600}
.sub{color:#8d8a83;max-width:760px;margin:0 0 20px}
code{font:13px ui-monospace,Menlo,monospace;color:#f4f1ea}
section{margin-top:44px;background:#0c0c0c;border:1px solid #1d1d1d;border-radius:18px;padding:26px 26px 10px}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{font:11px/1.3 ui-monospace,Menlo,monospace;letter-spacing:.08em;text-transform:uppercase;color:#8d8a83;text-align:left;padding:8px 10px;white-space:nowrap}
tr.u th{letter-spacing:0;text-transform:none;padding-top:0;border-bottom:1px solid #1d1d1d}
td{padding:14px 10px;border-bottom:1px solid #161616;vertical-align:top;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}
.n{text-align:right}th.n[colspan]{text-align:center;border-left:1px solid #1d1d1d}
td small{display:block;color:#8d8a83;font-size:12px}
.rk{font:13px ui-monospace,Menlo,monospace;color:#8d8a83}
tbody tr:first-child .rk{color:#ffb224}
.v{position:relative;min-width:120px}.v b{font-size:17px}
.v i{position:absolute;left:10px;bottom:8px;height:2px;background:#ffb224;border-radius:2px;max-width:calc(100% - 20px)}
.bad{color:#ff6a3d}
";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn doc(product: &str, started: &str, cells: Value) -> Value {
        json!({"schema": "radeon-bench/result/1", "started_utc": started, "tool_version": "0.3.2", "gpu_label": "Radeon <8050S>", "probe": {"system": {"vendor": "GEEKOM", "product": product}}, "cells": cells})
    }

    fn cell(backend: &str, sha: &str, name: Option<&str>, rpm: f64) -> Value {
        let mut r = json!({"status": "complete", "requests": 12, "file_sha256": sha, "scenarios": [
            {"concurrency": 1, "gap_seconds": 0.0, "completed": 12, "failed": 0, "requests_per_minute": rpm, "output_tokens_per_second": 38.0, "time_to_first_token": {"median": 0.22}},
            {"concurrency": 4, "gap_seconds": 0.0, "completed": 11, "failed": 1, "requests_per_minute": rpm * 1.8, "output_tokens_per_second": 70.0, "time_to_first_token": {"median": 0.7}}]});
        if let Some(n) = name {
            r["name"] = json!(n);
        }
        json!({"model": "m|1", "backend": backend, "status": "complete", "replay": r})
    }

    #[test]
    fn results_are_grouped_by_request_file_and_ranked_within_it() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let docs = vec![
            doc("A9", "2026-12-20T00:00:00Z", json!([cell("rocm", &a, Some("mail-samples"), 30.0), cell("vulkan", &a, None, 33.0)])),
            // A newer run of the same machine, model and engine replaces the older one.
            doc("A9", "2026-12-22T00:00:00Z", json!([cell("rocm", &a, None, 35.0)])),
            doc("B7", "2026-12-21T00:00:00Z", json!([cell("rocm", &b, None, 99.0), {"model": "x", "backend": "rocm", "status": "complete"}])),
            json!({"schema": "something/else", "cells": [cell("rocm", &a, None, 500.0)]}),
        ];
        let g = collect(&docs);
        assert_eq!(g.len(), 2);
        let first = &g[&a];
        assert_eq!(first.name.as_deref(), Some("mail-samples"));
        assert_eq!(first.rows.iter().map(|r| (r.engine.as_str(), lead(r), r.runs)).collect::<Vec<_>>(), vec![("llama.cpp · ROCm", 35.0, 2), ("llama.cpp · Vulkan", 33.0, 1)]);
        assert_eq!(first.rows[0].date, "2026-12-22");
        assert_eq!(patterns(first), vec![(1, 0), (4, 0)]);
        let page = html(&g);
        assert!(page.contains("mail-samples") && page.contains("requests bbbbbbbbbbbb") && page.contains("newest of 2") && page.contains("1 failed"));
        assert!(page.contains("Radeon &lt;8050S&gt;") && !page.contains("<8050S>") && !page.contains("http"));
        let md = markdown(&g);
        assert!(md.contains("## mail-samples") && md.contains("| 1 | GEEKOM A9 | m/1 | llama.cpp · ROCm | 35"));
        assert!(html(&BTreeMap::new()).contains("No replay results"));
    }

    #[test]
    fn a_request_file_name_is_short_and_plain() {
        assert!(valid_name("mail-samples_v1.2").is_ok());
        for bad in ["", "a b", "名字", "x/y", &"n".repeat(41)] {
            assert!(valid_name(bad).is_err(), "{bad}");
        }
    }
}
