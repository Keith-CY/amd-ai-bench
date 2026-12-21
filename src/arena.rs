//! Arena: turn submitted results into a static leaderboard site.
//!
//! A submission is a run's result.json plus a digest of its request records. Results are
//! self-reported: the site says so, and a submission is listed as verified only when its file
//! name appears in `verified.txt` kept by the maintainers.

use crate::{engine, registry, report};
#[path = "arena_site.rs"]
mod site;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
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

/// Median numbers of every request size and client count of a cell, for the compare view.
fn measurements(c: &Value) -> (Value, Value) {
    let mut tiers = serde_json::Map::new();
    for (k, t) in c["single"].as_object().into_iter().flatten() {
        tiers.insert(k.clone(), json!({"tokens_per_second": t["output_token_throughput_per_user"]["median"], "first_token_seconds": t["time_to_first_token"]["median"], "samples": t["request_count"]}));
    }
    let mut levels = serde_json::Map::new();
    for (k, v) in c["concurrency"].as_object().into_iter().flatten() {
        let a = &v["aggregate"];
        levels.insert(k.clone(), json!({"total_tokens_per_second": a["output_token_throughput"], "per_user_tokens_per_second": a["output_token_throughput_per_user"]["median"], "first_token_seconds": a["time_to_first_token"]["median"]}));
    }
    (Value::Object(tiers), Value::Object(levels))
}

/// The facts of a machine and a cell that explain a difference between two rows, as display text.
fn facts(doc: &Value, c: &Value) -> Value {
    let (p, e) = (&doc["probe"], &c["evidence"]);
    let (sys, g, sw) = (&p["system"], &p["gpus"][0], &p["software"]);
    let s = |v: &Value| v.as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_string);
    let join = |parts: &[Option<String>]| Some(parts.iter().flatten().cloned().collect::<Vec<_>>().join(" · ")).filter(|t| !t.is_empty());
    let gib = |v: &Value| v.as_f64().map(|b| format!("{:.1} GiB", b / (1u64 << 30) as f64));
    let list = |v: &Value| Some(v.as_array().into_iter().flatten().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")).filter(|t| !t.is_empty());
    let caveats: Vec<&str> = e["fused_ops"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).filter(|m| m.contains("disabled") || m.contains("device CPU")).collect();
    json!({
        "system": join(&[s(&sys["vendor"]), s(&sys["product"])]).map(|t| t.replace(" · ", " ")),
        "bios": join(&[s(&sys["bios_version"]), s(&sys["bios_date"])]),
        "os": s(&sys["os"]),
        "kernel": s(&sys["kernel"]),
        "cpu": join(&[s(&p["cpu"]["model"]), p["cpu"]["cores"].as_u64().map(|n| format!("{n} cores")), s(&p["cpu"]["microcode"]).map(|m| format!("microcode {m}"))]),
        "power": join(&[list(&p["cpu"]["scaling_driver"]).map(|x| format!("driver {x}")), list(&p["cpu"]["governor"]).map(|x| format!("governor {x}")), list(&p["cpu"]["energy_performance_preference"]).map(|x| format!("preference {x}")), s(&sys["platform_profile"]).map(|x| format!("profile {x}"))]),
        "memory": join(&[gib(&g["vram_total_bytes"]).map(|x| format!("dedicated {x}")), gib(&g["gtt_total_bytes"]).map(|x| format!("shared (GTT) {x}")), p["memory"]["MemTotal"].as_f64().map(|k| format!("system RAM {:.1} GiB", k / 1048576.0))]),
        "mesa": s(&sw["mesa_package"]),
        "linux_firmware": s(&sw["linux_firmware_package"]),
        "gpu_driver": join(&[s(&g["driver"]), s(&g["pci_device"]).map(|x| format!("PCI {x}")), s(&g["vbios_version"]).map(|x| format!("VBIOS {x}"))]),
        "engine": s(&doc["engine_tag"]).map(|t| format!("llama.cpp {t}")),
        "preset": s(&doc["preset"]),
        "placement": s(&e["verdict"]).map(|v| v.replace('_', " ")),
        "layers": match (e["layers_on_gpu"].as_u64(), e["layers_total"].as_u64()) { (Some(a), Some(b)) => Some(format!("{a}/{b}")), _ => None },
        "model_buffers": e["model_buffer_mib"].as_object().map(|o| o.iter().map(|(k, v)| format!("{k} {:.1} GiB", v.as_f64().unwrap_or(0.0) / 1024.0)).collect::<Vec<_>>().join(" · ")).filter(|t| !t.is_empty()),
        "peak_vram": c["memory"]["vram_used_peak_gib"].as_f64().map(|v| format!("{v:.1} GiB")),
        "least_free_ram": c["memory"]["mem_available_min_gib"].as_f64().map(|v| format!("{v:.1} GiB")),
        "caveats": Some(caveats.join(" · ")).filter(|t| !t.is_empty()),
        "digest": s(&c["digest"]),
    })
}

fn safe(s: &str, max: usize) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(max).collect()
}

/// Read every *.json in `input`, write index.html, machines.html, compare.html, data.json and one
/// report page per run.
pub fn build(input: &Path, output: &Path) -> Result<(usize, Vec<String>)> {
    fs::create_dir_all(output.join("runs"))?;
    let verified: Vec<String> = fs::read_to_string(input.join("verified.txt")).unwrap_or_default().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    let mut files: Vec<_> = fs::read_dir(input)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    let (mut rows, mut failed, mut rejected, mut accepted) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    let (mut pages, mut ids) = (BTreeSet::new(), BTreeSet::new());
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
        // Two submissions with the same run id get separate pages.
        let base = Some(safe(doc["run_id"].as_str().unwrap_or(""), 40)).filter(|b| !b.is_empty()).unwrap_or_else(|| "run".into());
        let page = (1..).map(|n| if n == 1 { base.clone() } else { format!("{base}-{n}") }).find(|p| pages.insert(p.clone())).unwrap_or_default();
        fs::write(output.join("runs").join(format!("{page}.html")), site::report_page(&report::render(&doc)))?;
        let system = format!("{} {}", doc["probe"]["system"]["vendor"].as_str().unwrap_or(""), doc["probe"]["system"]["product"].as_str().unwrap_or("")).trim().to_string();
        // Results are grouped by GPU label and system model. The id is a digest, so it is safe in a link.
        let machine: String = Sha256::digest(format!("{}\n{system}", doc["gpu_label"].as_str().unwrap_or(""))).iter().take(5).fold("m-".to_string(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        });
        for c in doc["cells"].as_array().into_iter().flatten() {
            let common = json!({
                "gpu": doc["gpu_label"], "system": system,
                "kernel": doc["probe"]["system"]["kernel"], "model": c["model"], "backend": c["backend"], "date": doc["started_utc"].as_str().map(|d| d.chars().take(10).collect::<String>()),
                "page": format!("runs/{page}.html"), "verified": verified.contains(&name), "preset": doc["preset"], "machine": machine,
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
            // What the compare view selects by, and what it shows.
            let id = format!("{page}.{}.{}", safe(c["model"].as_str().unwrap_or(""), 40), safe(c["backend"].as_str().unwrap_or(""), 12));
            row["id"] = json!((1..).map(|n| if n == 1 { id.clone() } else { format!("{id}.{n}") }).find(|i| ids.insert(i.clone())));
            let (tiers, levels) = measurements(c);
            row["tiers"] = tiers;
            row["concurrency"] = levels;
            row["facts"] = facts(&doc, c);
            rows.push(row);
        }
    }
    fs::write(output.join("index.html"), site::index(&rows, &failed, accepted))?;
    fs::write(output.join("machines.html"), site::machines(&rows, &failed))?;
    fs::write(output.join("compare.html"), site::compare(&rows))?;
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

    #[test]
    fn hostile_text_cannot_leave_markup_or_script_data() {
        let dir = std::env::temp_dir().join(format!("rb-arena-x-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        let mut doc = sample(40.0);
        doc["gpu_label"] = json!("</script><img src=x onerror=alert(1)>");
        doc["probe"]["system"]["product"] = json!("</script><script>alert(2)</script>");
        fs::write(input.join("a.json"), doc.to_string()).unwrap();
        assert_eq!(build(&input, &output).unwrap().0, 1);
        for page in ["index.html", "machines.html", "compare.html"] {
            let html = fs::read_to_string(output.join(page)).unwrap();
            assert!(!html.contains("<img src=x") && !html.contains("alert(2)</script>") && !html.contains("<script>alert"), "{page}");
            assert!(html.contains("onerror") && html.matches("<script").count() <= 3, "{page}: text is kept, as text");
        }
        let _ = fs::remove_dir_all(dir);
    }
}
