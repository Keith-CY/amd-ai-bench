//! Arena: turn submitted results into a static leaderboard site.
//!
//! A submission is a run's result.json plus a digest of its request records. Results are
//! self-reported: the site says so, and a submission is listed as verified only when its file
//! name appears in `verified.txt` kept by the maintainers.

use crate::{engine, registry, report};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::fs;
use std::path::Path;

pub const SCHEMA: &str = "radeon-bench/submission/1";
/// The request every leaderboard row is ranked on. Both presets measure it.
pub const RANKED_TIER: &str = "2048/256";
const MIN_REQUESTS: u64 = 3;

/// Build submission.json for a finished run folder. Nothing is uploaded.
pub fn prepare(folder: &Path) -> Result<std::path::PathBuf> {
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(folder.join("result.json"))?)?;
    let requests = folder.join("requests.jsonl");
    doc["submission"] = json!({
        "schema": SCHEMA,
        "requests_sha256": engine::sha256_file(&requests)?,
        "request_count": fs::read_to_string(&requests)?.lines().count(),
    });
    validate(&doc)?;
    let out = folder.join("submission.json");
    fs::write(&out, serde_json::to_string_pretty(&doc)?)?;
    Ok(out)
}

/// Reject anything the leaderboard could not show honestly.
pub fn validate(doc: &Value) -> Result<()> {
    if doc["submission"]["schema"] != SCHEMA || doc["schema"] != "radeon-bench/result/1" {
        bail!("not a radeon-bench submission");
    }
    if doc["engine_tag"].as_str() != Some(registry::engine().source_tag.as_str()) {
        bail!("engine {} is not the pinned release", doc["engine_tag"]);
    }
    if doc["gpu_label"].as_str().map_or(true, str::is_empty) || doc["probe"]["gpus"][0]["pci_device"].is_null() {
        bail!("the hardware description is missing");
    }
    let hex = |v: &Value, n: usize| v.as_str().is_some_and(|s| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit()));
    if !hex(&doc["submission"]["requests_sha256"], 64) {
        bail!("the request record digest is missing");
    }
    let cells = doc["cells"].as_array().filter(|c| !c.is_empty()).context("no cells")?;
    for c in cells {
        let name = format!("{} on {}", c["model"].as_str().unwrap_or("?"), c["backend"].as_str().unwrap_or("?"));
        if registry::model(c["model"].as_str().unwrap_or(""))?.is_embedding() {
            bail!("{name}: an embedding model cannot be a chat cell");
        }
        if c["status"] == "failed" {
            if c["failure"].as_str().map_or(true, str::is_empty) {
                bail!("{name}: a failed cell must say why");
            }
            continue;
        }
        if !hex(&c["digest"], 16) || c["evidence"]["verdict"].as_str().map_or(true, str::is_empty) {
            bail!("{name}: cell digest or placement evidence is missing");
        }
        if c["evidence"]["verdict"] == "unexpected_fallback" {
            bail!("{name}: the model was not on the GPU");
        }
        let tier = &c["single"][RANKED_TIER];
        if tier["request_count"].as_u64().unwrap_or(0) < MIN_REQUESTS || tier["output_token_throughput_per_user"]["median"].as_f64().map_or(true, |v| !(v > 0.0 && v < 100_000.0)) {
            bail!("{name}: needs at least {MIN_REQUESTS} valid {RANKED_TIER} requests");
        }
    }
    Ok(())
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn num(v: &Value) -> String {
    v.as_f64().map_or("–".into(), |x| if x >= 100.0 { format!("{x:.0}") } else { format!("{x:.1}") })
}

/// Read every *.json in `input`, write index.html, data.json and one report page per run.
pub fn build(input: &Path, output: &Path) -> Result<(usize, Vec<String>)> {
    fs::create_dir_all(output.join("runs"))?;
    let verified: Vec<String> = fs::read_to_string(input.join("verified.txt")).unwrap_or_default().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    let mut files: Vec<_> = fs::read_dir(input)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    let (mut rows, mut failed, mut rejected, mut accepted) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    for path in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let doc = fs::read_to_string(&path).map_err(anyhow::Error::from).and_then(|t| Ok(serde_json::from_str::<Value>(&t)?)).and_then(|d| validate(&d).map(|_| d));
        let doc = match doc {
            Ok(d) => d,
            Err(e) => {
                rejected.push(format!("{name}: {e}"));
                continue;
            }
        };
        accepted += 1;
        // The page name comes from the run id, reduced to safe characters, never from user text.
        let page: String = doc["run_id"].as_str().unwrap_or("run").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(40).collect();
        fs::write(output.join("runs").join(format!("{page}.html")), report::render(&doc))?;
        for c in doc["cells"].as_array().into_iter().flatten() {
            let common = json!({
                "gpu": doc["gpu_label"], "system": format!("{} {}", doc["probe"]["system"]["vendor"].as_str().unwrap_or(""), doc["probe"]["system"]["product"].as_str().unwrap_or("")).trim().to_string(),
                "kernel": doc["probe"]["system"]["kernel"], "model": c["model"], "backend": c["backend"], "date": doc["started_utc"].as_str().map(|d| d.chars().take(10).collect::<String>()),
                "page": format!("runs/{page}.html"), "verified": verified.contains(&name), "preset": doc["preset"],
            });
            let mut row = common.clone();
            if c["status"] == "failed" {
                row["failure"] = c["failure"].clone();
                failed.push(row);
                continue;
            }
            let t = &c["single"][RANKED_TIER];
            row["tokens_per_second"] = t["output_token_throughput_per_user"]["median"].clone();
            row["first_token_seconds"] = t["time_to_first_token"]["median"].clone();
            row["samples"] = t["request_count"].clone();
            row["placement"] = c["evidence"]["verdict"].clone();
            row["digest"] = c["digest"].clone();
            let best = c["concurrency"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((v["aggregate"]["output_token_throughput"].as_f64()?, k.clone()))).max_by(|a, b| a.0.total_cmp(&b.0));
            row["peak_total_tokens_per_second"] = json!(best.as_ref().map(|b| b.0));
            row["peak_total_clients"] = json!(best.map(|b| b.1));
            rows.push(row);
        }
    }
    let mut by_model: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in &rows {
        by_model.entry(r["model"].as_str().unwrap_or("?").to_string()).or_default().push(r);
    }
    let mut h = format!("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>Radeon Arena</title><style>{}</style><main><h1>Radeon Arena</h1><p class=sub>Local AI speed on AMD Radeon and Ryzen AI systems, measured with radeon-bench on llama.cpp {}. {accepted} run{} · ranked on one user sending 2,048 tokens and receiving 256.</p><p class=sub>Results are self-reported unless marked verified. Every row links to its full report, including what the engine actually placed on the GPU.</p>", report::CSS, esc(&registry::engine().source_tag), if accepted == 1 { "" } else { "s" });
    for (model, list) in &mut by_model {
        list.sort_by(|a, b| b["tokens_per_second"].as_f64().unwrap_or(0.0).total_cmp(&a["tokens_per_second"].as_f64().unwrap_or(0.0)));
        let _ = write!(h, "<h2>{}</h2><div class=card><div class=wrap><table><tr><th>#</th><th>GPU</th><th>System</th><th>Backend</th><th class=n>Tokens/s</th><th class=n>First token, s</th><th class=n>Peak total tokens/s</th><th>Placement</th><th>Date</th><th>Report</th></tr>", esc(model));
        for (i, r) in list.iter().enumerate() {
            let s = |k: &str| esc(r[k].as_str().unwrap_or(""));
            let placement = match r["placement"].as_str() {
                Some("full_offload") => "<span class=\"badge g\">all on GPU</span>".to_string(),
                Some("full_offload_with_caveats") => "<span class=\"badge w\">with caveats</span>".to_string(),
                other => format!("<span class=badge>{}</span>", esc(other.unwrap_or("unknown"))),
            };
            let peak = match (r["peak_total_tokens_per_second"].as_f64(), r["peak_total_clients"].as_str()) {
                (Some(v), Some(k)) => format!("{} <span class=sub>at {k}</span>", num(&json!(v))),
                _ => "–".into(),
            };
            let _ = write!(
                h,
                "<tr><td>{}</td><td>{}{}</td><td>{}<br><span class=sub>{}</span></td><td>{}</td><td class=n><b>{}</b></td><td class=n>{}</td><td class=n>{}</td><td>{}</td><td>{}</td><td><a href=\"{}\">open</a></td></tr>",
                i + 1,
                s("gpu"),
                if r["verified"] == true { " <span class=\"badge g\">verified</span>" } else { "" },
                s("system"),
                s("kernel"),
                match r["backend"].as_str() { Some("rocm") => "ROCm", Some("vulkan") => "Vulkan", _ => "?" },
                num(&r["tokens_per_second"]),
                num(&r["first_token_seconds"]),
                peak,
                placement,
                s("date"),
                s("page"),
            );
        }
        h.push_str("</table></div></div>");
    }
    if !failed.is_empty() {
        h.push_str("<h2>Could not run</h2><p class=sub>Combinations that were tried and failed. They are part of the record.</p><div class=card><div class=wrap><table><tr><th>GPU</th><th>Model</th><th>Backend</th><th>Reason</th><th>Date</th><th>Report</th></tr>");
        for r in &failed {
            let s = |k: &str| esc(r[k].as_str().unwrap_or(""));
            let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge c\">{}</span></td><td>{}</td><td><a href=\"{}\">open</a></td></tr>", s("gpu"), s("model"), s("backend"), s("failure"), s("date"), s("page"));
        }
        h.push_str("</table></div></div>");
    }
    h.push_str("<footer>Add a result: run <code>radeon-bench run</code>, then <code>radeon-bench submit &lt;run folder&gt;</code> and send the submission.json it writes.</footer></main></html>");
    fs::write(output.join("index.html"), h)?;
    fs::write(output.join("data.json"), serde_json::to_string_pretty(&json!({"ranked_tier": RANKED_TIER, "rows": rows, "failed": failed}))?)?;
    Ok((accepted, rejected))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tps: f64) -> Value {
        json!({
            "schema": "radeon-bench/result/1", "run_id": "20261221T000000Z-abcd/../x", "engine_tag": registry::engine().source_tag, "gpu_label": "Radeon <8050S>", "started_utc": "2026-12-21T00:00:00Z", "preset": "quick",
            "probe": {"gpus": [{"pci_device": "0x1586"}], "system": {"vendor": "V", "product": "P", "kernel": "7.0"}},
            "submission": {"schema": SCHEMA, "requests_sha256": "a".repeat(64), "request_count": 9},
            "cells": [
                {"model": "qwen3-8b-q4", "backend": "rocm", "status": "complete", "digest": "0123456789abcdef", "evidence": {"verdict": "full_offload"},
                 "single": {"2048/256": {"request_count": 3, "output_token_throughput_per_user": {"median": tps}, "time_to_first_token": {"median": 1.7}}},
                 "concurrency": {"1": {"aggregate": {"output_token_throughput": 30.0}}, "8": {"aggregate": {"output_token_throughput": 120.0}}}},
                {"model": "qwen3-8b-q4", "backend": "vulkan", "status": "failed", "failure": "out_of_memory", "single": {}, "concurrency": {}, "evidence": {}}
            ]
        })
    }

    #[test]
    fn validation_rejects_what_the_board_cannot_show() {
        assert!(validate(&sample(40.0)).is_ok());
        let mut few = sample(40.0);
        few["cells"][0]["single"]["2048/256"]["request_count"] = json!(2);
        assert!(validate(&few).is_err());
        let mut other = sample(40.0);
        other["engine_tag"] = json!("b1");
        assert!(validate(&other).is_err());
        let mut cpu = sample(40.0);
        cpu["cells"][0]["evidence"]["verdict"] = json!("unexpected_fallback");
        assert!(validate(&cpu).is_err());
        let mut silent = sample(40.0);
        silent["cells"][1]["failure"] = json!("");
        assert!(validate(&silent).is_err());
        assert!(validate(&sample(f64::NAN)).is_err());
    }

    #[test]
    fn site_ranks_lists_failures_and_escapes() {
        let dir = std::env::temp_dir().join(format!("rb-arena-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        fs::write(input.join("a.json"), sample(40.0).to_string()).unwrap();
        let mut fast = sample(55.5);
        fast["run_id"] = json!("fast");
        fs::write(input.join("b.json"), fast.to_string()).unwrap();
        fs::write(input.join("bad.json"), "{}").unwrap();
        fs::write(input.join("verified.txt"), "b.json\n").unwrap();
        let (accepted, rejected) = build(&input, &output).unwrap();
        assert_eq!((accepted, rejected.len()), (2, 1));
        let html = fs::read_to_string(output.join("index.html")).unwrap();
        assert!(html.find("55.5").unwrap() < html.find("40.0").unwrap(), "faster run ranks first");
        assert!(html.contains("out_of_memory") && html.contains("120 <span class=sub>at 8") && html.matches("verified</span>").count() == 1);
        assert!(html.contains("Radeon &lt;8050S&gt;") && !html.contains("<8050S>"));
        assert!(output.join("runs/20261221T000000Z-abcdx.html").is_file(), "page name is reduced to safe characters");
        let _ = fs::remove_dir_all(dir);
    }
}
