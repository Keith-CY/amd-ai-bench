//! Arena: turn submitted results into a static leaderboard site.
//!
//! A submission is a run's result.json plus a digest of its request records. Results are
//! self-reported: the site says so, and a submission is listed as verified only when its file
//! name appears in `verified.txt` kept by the maintainers.

use crate::{engine, registry, report};
#[path = "arena_site.rs"]
mod site;
pub use site::SECTION;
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

/// Write the submission file for a finished run folder. Nothing is uploaded.
pub fn prepare(folder: &Path) -> Result<std::path::PathBuf> {
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(folder.join("result.json")).with_context(|| format!("no result.json in {}", folder.display()))?)?;
    let requests = folder.join("requests.jsonl");
    let lines = fs::read_to_string(&requests).with_context(|| format!("no requests.jsonl in {}", folder.display()))?.lines().count();
    doc["submission"] = json!({
        "schema": SCHEMA,
        "requests_sha256": engine::sha256_file(&requests)?,
        "request_count": lines,
    });
    validate(&doc)?;
    let out = folder.join(file_name(&doc));
    fs::write(&out, serde_json::to_string_pretty(&doc)?)?;
    Ok(out)
}

/// The only file name the arena accepts for a submission: run id, then the GPU, both reduced to
/// safe characters. Nobody picks a name by hand, and one run can be submitted once.
pub fn file_name(doc: &Value) -> String {
    let safe = |s: &str, cap: usize| -> String {
        let mut out = String::new();
        for c in s.chars() {
            if c.is_ascii_alphanumeric() {
                out.push(c.to_ascii_lowercase());
            } else if !out.ends_with('-') && !out.is_empty() {
                out.push('-');
            }
        }
        out.trim_end_matches('-').chars().take(cap).collect()
    };
    format!("{}-{}.json", safe(doc["run_id"].as_str().unwrap_or("run"), 40), safe(doc["gpu_label"].as_str().unwrap_or("gpu"), 40))
}

/// Name of the optional per-request records that go with a submission file.
pub fn records_name(submission: &str) -> String {
    format!("{}.requests.jsonl", submission.trim_end_matches(".json"))
}

/// Check optional request records against a submission: same digest, and the ranked medians can
/// be recomputed from them. Records from before cells were labelled cannot be recomputed.
fn reproduce(doc: &Value, records: &Path) -> Result<()> {
    if doc["submission"]["requests_sha256"].as_str() != Some(engine::sha256_file(records)?.as_str()) {
        bail!("the request records are not the ones the submission was made from");
    }
    let rows: Vec<Value> = fs::read_to_string(records).with_context(|| format!("cannot read {}", records.display()))?.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<std::result::Result<_, _>>()?;
    for c in doc["cells"].as_array().into_iter().flatten().filter(|c| c["status"] != "failed") {
        let label = format!("{}/{}", c["model"].as_str().unwrap_or(""), c["backend"].as_str().unwrap_or(""));
        let mut v: Vec<f64> = rows.iter().filter(|r| r["cell"] == label.as_str() && r["tier"] == RANKED_TIER && r["ok"] == true && r["warmup"] != true && r["concurrency"].is_null()).filter_map(|r| r["output_token_throughput_per_user"].as_f64()).collect();
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            bail!("{label}: the request records have no labelled {RANKED_TIER} requests");
        }
        let median = if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 };
        let stated = c["single"][RANKED_TIER]["output_token_throughput_per_user"]["median"].as_f64().unwrap_or(f64::NAN);
        if !((median - stated).abs() <= stated.abs() * 1e-6) {
            bail!("{label}: the records give {median:.3} tokens/s, the submission says {stated:.3}");
        }
    }
    Ok(())
}

/// Reject anything the leaderboard could not show honestly.
pub fn validate(doc: &Value) -> Result<()> {
    if doc["submission"]["schema"] != SCHEMA || doc["schema"] != "radeon-bench/result/1" {
        bail!("not an amd-ai-bench submission");
    }
    // A cell with a model file or an engine build the user brought is ranked like the others.
    // It cannot be recomputed from the pinned registry, so it is listed under its own name.
    let own_model = |c: &Value| !c["identity"]["model_source"].is_null();
    let own_engine = |c: &Value| c["engine_source"] == "user" || c["identity"]["engine_source"] == "user";
    let all_own_engine = doc["cells"].as_array().is_some_and(|cells| cells.iter().filter(|c| c["identity"]["kind"] != "endpoint").all(own_engine) && cells.iter().any(own_engine));
    // Any release that was pinned at some time: results stay valid when a newer one is pinned.
    let pinned = registry::engine_tagged(doc["engine_tag"].as_str().unwrap_or(""));
    if !all_own_engine && pinned.is_none() {
        bail!("engine {} is not a release this version of amd-ai-bench knows; a newer version may", doc["engine_tag"]);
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
        // A cell measured on a server the user started: any model on any engine. It is ranked
        // like the others. What is checked is what can be: it ran on this machine, the engine and
        // model are named, and the ranked request is the same one.
        let external = c["identity"]["kind"] == "endpoint";
        if external {
            let named = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 120);
            if !named(&c["model"]) || !named(&c["backend"]) || c["identity"]["loopback"] != true {
                bail!("{name}: a result from your own server must name its model and engine and be measured on this machine");
            }
            if registry::engine().builds.contains_key(c["backend"].as_str().unwrap_or("")) {
                bail!("{name}: that engine name is taken by the built-in backends");
            }
        } else if !own_model(c) && registry::model(c["model"].as_str().unwrap_or(""))?.is_embedding() {
            bail!("{name}: an embedding model cannot be a chat cell");
        }
        // Drafting and changed settings are ranked in a column of their own; see `column`.
        if c["status"] == "failed" {
            if c["failure"].as_str().map_or(true, str::is_empty) {
                bail!("{name}: a failed cell must say why");
            }
            continue;
        }
        if external {
            let tier = &c["single"][RANKED_TIER];
            if !hex(&c["digest"], 16) || tier["request_count"].as_u64().unwrap_or(0) < MIN_REQUESTS || tier["output_token_throughput_per_user"]["median"].as_f64().map_or(true, |v| !(v > 0.0 && v < 100_000.0)) {
                bail!("{name}: needs at least {MIN_REQUESTS} valid {RANKED_TIER} requests");
            }
            continue;
        }
        if !hex(&c["digest"], 16) || c["evidence"]["verdict"].as_str().map_or(true, str::is_empty) {
            bail!("{name}: cell digest or placement evidence is missing");
        }
        if c["evidence"]["verdict"] == "unexpected_fallback" {
            bail!("{name}: the model was not on the GPU");
        }
        if own_model(c) || own_engine(c) {
            let named = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 120);
            let tier = &c["single"][RANKED_TIER];
            if !named(&c["model"]) || !named(&c["backend"]) || (own_model(c) && c["identity"]["weights_bytes"].as_array().map_or(true, |w| w.is_empty() || w.iter().any(|b| b.as_u64().unwrap_or(0) == 0))) {
                bail!("{name}: a result with your own model or engine must name both and carry the size of the model file");
            }
            if own_engine(c) && !c["backend"].as_str().unwrap_or("").starts_with("llamacpp-") {
                bail!("{name}: a build of your own is filed under llamacpp-<build>-<channel>");
            }
            if tier["request_count"].as_u64().unwrap_or(0) < MIN_REQUESTS || tier["output_token_throughput_per_user"]["median"].as_f64().map_or(true, |v| !(v > 0.0 && v < 100_000.0)) {
                bail!("{name}: needs at least {MIN_REQUESTS} valid {RANKED_TIER} requests");
            }
            continue;
        }
        // The board compares machines, so every row must be the same request against the same
        // settings. The digest is recomputed from the pinned registry and the default settings,
        // with only what the tuned column allows taken from the cell: drafting, tensors put on
        // the GPU and another ROCm distribution.
        let s = &c["identity"]["server"];
        let mut params = registry::ServerParams { tensors_on_gpu: s["tensors_on_gpu"].as_str().map(String::from), ..Default::default() };
        if s["draft"].is_object() {
            params.draft = Some(serde_json::from_value(s["draft"].clone()).with_context(|| format!("{name}: the drafting file is not described"))?);
            params.speculation = s["speculation"].as_str().unwrap_or("").to_string();
        }
        let eng = pinned.clone().context("no pinned release to check this cell against")?;
        let mut expected = registry::identity_on(&eng, c["identity"]["gpu"].as_str().unwrap_or(""), c["backend"].as_str().unwrap_or(""), c["model"].as_str().unwrap_or(""), &params)?;
        expected.rocm_runtime = c["identity"]["rocm_runtime"].as_str().map(String::from);
        if c["digest"].as_str() != Some(registry::digest(&expected).as_str()) {
            bail!("{name}: not measured with the default settings and pinned files");
        }
        let tier = &c["single"][RANKED_TIER];
        if tier["request_count"].as_u64().unwrap_or(0) < MIN_REQUESTS || tier["output_token_throughput_per_user"]["median"].as_f64().map_or(true, |v| !(v > 0.0 && v < 100_000.0)) {
            bail!("{name}: needs at least {MIN_REQUESTS} valid {RANKED_TIER} requests");
        }
    }
    Ok(())
}

/// The column of the board a cell is ranked in: `fixed`, the configuration every machine runs
/// alike with nothing drafted, or `tuned`, the fastest a machine reached with drafting or with
/// settings changed from it. Loom drafts unless its package or the run says it does not.
pub fn column(c: &Value) -> &'static str {
    if tuning(c).is_empty() {
        "fixed"
    } else {
        "tuned"
    }
}

/// What a cell changed from the fixed configuration, in a few words each; empty for none.
pub fn tuning(c: &Value) -> Vec<String> {
    let (id, s, e) = (&c["identity"], &c["identity"]["server"], &c["evidence"]);
    let mut out = Vec::new();
    let kept = e["draft_accepted_share"].as_f64().map_or(String::new(), |k| format!(", {:.0}% kept", k * 100.0));
    if s["draft"].is_object() {
        out.push(format!("MTP drafting{kept}"));
    } else if c["backend"].as_str().unwrap_or("").starts_with("loom") {
        let depth = s["draft_depth"].as_u64().or_else(|| s["package"]["card_draft_depth"].as_u64());
        match depth {
            Some(0) => {}
            Some(d) => out.push(format!("drafting up to {d} tokens{kept}")),
            None => out.push(format!("Loom's own drafting{kept}")),
        }
    } else if e["drafted_tokens"].as_u64().is_some_and(|n| n > 0) {
        out.push(format!("drafting{kept}"));
    }
    if let Some(p) = c["tensors_on_gpu"]["pattern"].as_str().or(s["tensors_on_gpu"].as_str()) {
        out.push(format!("tensors {p} on the GPU"));
    }
    if let Some(r) = id["rocm_runtime"].as_str() {
        out.push(format!("ROCm {}", r.split(' ').next().unwrap_or(r)));
    }
    out
}

/// Median numbers of every request size and client count of a cell, for the compare view.
fn measurements(c: &Value) -> (Value, Value) {
    let mut tiers = serde_json::Map::new();
    for (k, t) in c["single"].as_object().into_iter().flatten() {
        tiers.insert(k.clone(), json!({"tokens_per_second": t["output_token_throughput_per_user"]["median"], "first_token_seconds": t["time_to_first_token"]["median"], "samples": t["request_count"]}));
    }
    let mut levels = serde_json::Map::new();
    for (k, v) in c["concurrency"].as_object().into_iter().flatten() {
        // A level with too few requests has no numbers to compare.
        let a = if crate::load::total(k, v).is_some() { &v["aggregate"] } else { &Value::Null };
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
    let mut caveats: Vec<String> = e["fused_ops"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).filter(|m| m.contains("disabled") || m.contains("device CPU")).map(str::to_string).collect();
    if let Some(why) = crate::score::note(c) {
        caveats.push(why);
    }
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
        "engine": if c["identity"]["kind"] == "endpoint" { join(&[s(&c["identity"]["engine"]), s(&c["identity"]["engine_version"])]).map(|t| t.replace(" · ", " ")) } else { s(&doc["engine_tag"]).map(|t| format!("llama.cpp {t}")) },
        "preset": s(&doc["preset"]),
        "placement": s(&e["verdict"]).filter(|v| v != crate::endpoint::VERDICT).map(|v| v.replace('_', " ")),
        "layers": match (e["layers_on_gpu"].as_u64(), e["layers_total"].as_u64()) { (Some(a), Some(b)) => Some(format!("{a}/{b}")), _ => None },
        "model_buffers": e["model_buffer_mib"].as_object().map(|o| o.iter().map(|(k, v)| format!("{k} {:.1} GiB", v.as_f64().unwrap_or(0.0) / 1024.0)).collect::<Vec<_>>().join(" · ")).filter(|t| !t.is_empty()),
        "peak_vram": c["memory"]["vram_used_peak_gib"].as_f64().map(|v| format!("{v:.1} GiB")),
        "least_free_ram": c["memory"]["mem_available_min_gib"].as_f64().map(|v| format!("{v:.1} GiB")),
        "caveats": Some(caveats.join(" · ")).filter(|t| !t.is_empty()),
        "digest": s(&c["digest"]),
        "score": crate::score::cell(c).map(|v| format!("{v:.0}")),
        "efficiency": match (c["efficiency"]["tokens_per_second_per_watt"].as_f64(), c["efficiency"]["mean_power_w"].as_f64()) { (Some(e), Some(w)) => Some(format!("{e:.2} tokens/s per watt at {w:.0} W, {}", crate::sensors::power_words(crate::sensors::power_scope(doc)).0.to_lowercase())), _ => None },
    })
}

fn safe(s: &str, max: usize) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(max).collect()
}

/// Mark results far from what the same machine, model and backend usually gives. With fewer than
/// three results there is no "usual", so nothing is marked. A mark asks for a second look; it
/// does not remove the row.
fn flag_outliers(rows: &mut [Value]) {
    const MIN_GROUP: usize = 3;
    const TOLERANCE: f64 = 0.25;
    let key = |r: &Value| format!("{}|{}|{}|{}|{}", r["gpu"], r["system"], r["model"], r["backend"], r["column"]);
    let mut groups: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    for r in rows.iter() {
        if let Some(v) = r["tokens_per_second"].as_f64() {
            groups.entry(key(r)).or_default().push(v);
        }
    }
    for r in rows.iter_mut() {
        let Some(group) = groups.get(&key(r)).filter(|g| g.len() >= MIN_GROUP) else { continue };
        let mut g = group.clone();
        g.sort_by(f64::total_cmp);
        let median = if g.len() % 2 == 1 { g[g.len() / 2] } else { (g[g.len() / 2 - 1] + g[g.len() / 2]) / 2.0 };
        if r["tokens_per_second"].as_f64().is_some_and(|v| (v - median).abs() > median * TOLERANCE) {
            r["review"] = json!(true);
        }
    }
}

/// Read every *.json in `input` and write the site to `output`: the board in its section folder
/// (index.html, machines.html, compare.html, data.json and one report page per run), the landing
/// page at the top, and a page at each address the board had before it moved into its folder,
/// which sends the reader on.
pub fn build(input: &Path, output: &Path) -> Result<(usize, Vec<String>)> {
    let root = output;
    let output = &output.join(site::SECTION);
    fs::create_dir_all(output.join("runs"))?;
    let verified: Vec<String> = fs::read_to_string(input.join("verified.txt")).unwrap_or_default().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    let mut files: Vec<_> = fs::read_dir(input).with_context(|| format!("cannot read the folder {}", input.display()))?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    let (mut rows, mut failed, mut rejected, mut accepted) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    let (mut pages, mut ids) = (BTreeSet::new(), BTreeSet::new());
    let mut run_ids: BTreeSet<String> = BTreeSet::new();
    for path in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let doc = fs::read_to_string(&path).map_err(anyhow::Error::from).and_then(|t| Ok(serde_json::from_str::<Value>(&t)?)).and_then(|d| validate(&d).map(|_| d));
        let checked = doc.and_then(|d| {
            if name != file_name(&d) {
                bail!("the file must keep the name amd-ai-bench gave it, {}", file_name(&d));
            }
            if !run_ids.insert(d["run_id"].as_str().unwrap_or("").to_string()) {
                bail!("this run is already on the board");
            }
            let records = input.join(records_name(&name));
            let reproducible = records.is_file();
            if reproducible {
                reproduce(&d, &records)?;
            }
            Ok((d, reproducible))
        });
        let (doc, reproducible) = match checked {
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
                "kernel": doc["probe"]["system"]["kernel"], "model": c["model"], "backend": c["backend"], "date": Some(report::started(&doc).chars().take(10).collect::<String>()).filter(|d| d.len() == 10),
                "page": format!("runs/{page}.html"), "verified": verified.contains(&name), "reproducible": reproducible, "preset": doc["preset"], "machine": machine,
            });
            let mut row = common.clone();
            row["column"] = json!(column(c));
            let changed = tuning(c);
            if !changed.is_empty() {
                row["tuning"] = json!(changed);
            }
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
            row["gpu_share"] = c["evidence"]["placement"]["gpu_share"].clone();
            row["digest"] = c["digest"].clone();
            // Computed here, so results from before the score existed get one by the same rule.
            row["score"] = json!(crate::score::cell(c));
            row["tokens_per_second_per_watt"] = c["efficiency"]["tokens_per_second_per_watt"].clone();
            row["mean_power_w"] = c["efficiency"]["mean_power_w"].clone();
            // Package power of a chip with integrated graphics and a discrete card's own power are
            // different quantities; the board never ranks one against the other.
            row["power_scope"] = json!(crate::sensors::power_scope(&doc));
            let best = c["concurrency"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((crate::load::total(k, v)?, k.clone()))).max_by(|a, b| a.0.total_cmp(&b.0));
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
    flag_outliers(&mut rows);
    fs::create_dir_all(output.join("fonts"))?;
    for (name, bytes) in site::FILES {
        fs::write(output.join(name), bytes)?;
    }
    fs::write(output.join("index.html"), site::index(&rows, &failed, accepted))?;
    fs::write(output.join("machines.html"), site::machines(&rows, &failed))?;
    fs::write(output.join("compare.html"), site::compare(&rows))?;
    let data = serde_json::to_string_pretty(&json!({"ranked_tier": RANKED_TIER, "rows": rows, "failed": failed}))?;
    fs::write(output.join("data.json"), &data)?;
    fs::write(root.join("index.html"), site::landing(&rows))?;
    // The board was at the top of the site until it moved into its folder. Links to it still work.
    fs::write(root.join("data.json"), &data)?;
    fs::create_dir_all(root.join("runs"))?;
    fs::create_dir_all(root.join("interference"))?;
    for page in ["machines.html", "compare.html"] {
        fs::write(root.join(page), site::moved(&format!("{}/{page}", site::SECTION)))?;
    }
    fs::write(root.join("interference/index.html"), site::moved(&format!("../{}/interference/", site::SECTION)))?;
    for page in &pages {
        fs::write(root.join("runs").join(format!("{page}.html")), site::moved(&format!("../{}/runs/{page}.html", site::SECTION)))?;
    }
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
                {"model": "qwen3-8b-q4", "backend": "rocm", "status": "complete", "identity": {"gpu": "g"}, "digest": registry::digest(&registry::identity("g", "rocm", "qwen3-8b-q4", &registry::ServerParams::default()).unwrap()), "evidence": {"verdict": "full_offload"},
                 "single": {"2048/256": {"request_count": 3, "output_token_throughput_per_user": {"median": tps}, "time_to_first_token": {"median": 1.7}}},
                 "concurrency": {"1": {"aggregate": {"output_token_throughput": 30.0}}, "8": {"aggregate": {"output_token_throughput": 120.0}}}},
                {"model": "qwen3-8b-q4", "backend": "vulkan", "status": "failed", "failure": "out_of_memory", "single": {}, "concurrency": {}, "evidence": {}}
            ]
        })
    }

    #[test]
    fn published_submissions_keep_validating() {
        // Files on the arena exactly as they were submitted, made by 0.2.0 and 0.3.8: built-in
        // engines, a server of one's own, Loom and a model file of one's own. A change to the
        // format or to the registry that rejects one of them rejects every earlier submission.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/submissions");
        let mut n = 0;
        for e in fs::read_dir(&dir).expect("tests/submissions").flatten() {
            let p = e.path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if !name.ends_with(".json") {
                continue;
            }
            let doc: Value = serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap();
            validate(&doc).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(file_name(&doc), name);
            let records = dir.join(records_name(&name));
            if records.is_file() {
                reproduce(&doc, &records).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            }
            n += 1;
        }
        assert!(n >= 4, "{n} submissions");
        // A release that was never pinned is refused by name.
        let mut doc: Value = serde_json::from_str(&fs::read_to_string(dir.join("20261221t080921z-eca1-radeon-8050s-gfx1151-96-gib.json")).unwrap()).unwrap();
        doc["engine_tag"] = json!("b1");
        assert!(validate(&doc).unwrap_err().to_string().contains("not a release this version of amd-ai-bench knows"));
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
    fn a_result_from_the_users_own_server_is_ranked() {
        let mut own = sample(40.0);
        own["cells"] = json!([{
            "model": "brand-new-model:latest", "backend": "ollama", "status": "complete", "digest": "0123456789abcdef",
            "identity": {"kind": "endpoint", "engine": "ollama", "engine_version": "0.9.9", "model": "brand-new-model:latest", "loopback": true},
            "evidence": {"verdict": crate::endpoint::VERDICT, "engine": "ollama"},
            "single": {"2048/256": {"request_count": 3, "output_token_throughput_per_user": {"median": 55.0}, "time_to_first_token": {"median": 1.1}}}, "concurrency": {}
        }]);
        assert!(validate(&own).is_ok(), "{:?}", validate(&own));
        let mut remote = own.clone();
        remote["cells"][0]["identity"]["loopback"] = json!(false);
        assert!(validate(&remote).is_err());
        let mut posing = own.clone();
        posing["cells"][0]["backend"] = json!("rocm");
        assert!(validate(&posing).is_err());
        let mut few = own.clone();
        few["cells"][0]["single"]["2048/256"]["request_count"] = json!(1);
        assert!(validate(&few).is_err());

        let dir = std::env::temp_dir().join(format!("rb-arena-own-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        fs::write(input.join(file_name(&own)), own.to_string()).unwrap();
        let (accepted, rejected) = build(&input, &output).unwrap();
        assert_eq!((accepted, rejected.len()), (1, 0), "{rejected:?}");
        let index = fs::read_to_string(output.join("amd/index.html")).unwrap();
        assert!(index.contains("brand-new-model:latest") && index.contains("55.0"));
        assert!(!index.to_lowercase().contains("unverified") && !index.contains("external_engine"));
        // Two columns: the fixed configuration, ranked, and the fastest reachable, empty here.
        assert!(index.contains("<ol class=rows id=rows data-col=fixed>") && index.contains("<ol class=rows id=rows-t data-col=tuned></ol>") && index.contains("Nothing here yet."));
        let data = fs::read_to_string(output.join("amd/data.json")).unwrap();
        assert!(data.contains("ollama 0.9.9"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn site_ranks_lists_failures_and_escapes() {
        let dir = std::env::temp_dir().join(format!("rb-arena-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        let put = |doc: &Value| {
            let name = file_name(doc);
            fs::write(input.join(&name), doc.to_string()).unwrap();
            name
        };
        put(&sample(40.0));
        let mut fast = sample(55.5);
        fast["run_id"] = json!("fast");
        let fast_name = put(&fast);
        fs::write(input.join("bad.json"), "{}").unwrap();
        fs::write(input.join("renamed.json"), fast.to_string()).unwrap();
        fs::write(input.join("verified.txt"), format!("{fast_name}\n")).unwrap();
        let (accepted, rejected) = build(&input, &output).unwrap();
        assert_eq!((accepted, rejected.len()), (2, 2));
        assert!(rejected.iter().any(|r| r.starts_with("renamed.json") && r.contains("must keep the name")), "{rejected:?}");
        let html = fs::read_to_string(output.join("amd/index.html")).unwrap();
        assert!(html.find("55.5").unwrap() < html.find("40.0").unwrap(), "faster run ranks first");
        assert!(html.contains("out_of_memory") && html.contains("120 t/s with 8 users") && html.matches("verified</span>").count() == 1);
        assert!(html.contains("Radeon &lt;8050S&gt;") && !html.contains("<8050S>"));
        assert!(output.join("amd/runs/20261221T000000Z-abcdx.html").is_file(), "page name is reduced to safe characters");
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
        fs::write(input.join(file_name(&doc)), doc.to_string()).unwrap();
        assert_eq!(build(&input, &output).unwrap().0, 1);
        for page in ["index.html", "amd/index.html", "amd/machines.html", "amd/compare.html"] {
            let html = fs::read_to_string(output.join(page)).unwrap();
            assert!(!html.contains("<img src=x") && !html.contains("alert(2)</script>") && !html.contains("<script>alert"), "{page}");
            assert!(html.contains("onerror") && html.matches("<script").count() <= 3, "{page}: text is kept, as text");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn the_board_sits_below_the_landing_page_and_old_addresses_lead_to_it() {
        let dir = std::env::temp_dir().join(format!("rb-arena-l-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        let doc = sample(40.0);
        fs::write(input.join(file_name(&doc)), doc.to_string()).unwrap();
        assert_eq!(build(&input, &output).unwrap().0, 1);
        let landing = fs::read_to_string(output.join("index.html")).unwrap();
        assert!(landing.contains("<title>Lapla Arena</title>") && landing.contains("href=\"amd/index.html\"") && landing.contains("40.0"));
        assert!(landing.contains("url(amd/fonts/schibsted-grotesk.woff2)") && output.join("amd/fonts/schibsted-grotesk.woff2").is_file());
        let board = fs::read_to_string(output.join("amd/index.html")).unwrap();
        assert!(board.contains("href=\"../index.html\"") && board.contains("url(fonts/schibsted-grotesk.woff2)"), "the board leads back to the landing page");
        let page = fs::read_dir(output.join("amd/runs")).unwrap().next().unwrap().unwrap().file_name().into_string().unwrap();
        let report = fs::read_to_string(output.join("amd/runs").join(&page)).unwrap();
        assert!(report.contains("url(../fonts/schibsted-grotesk.woff2)") && report.contains("href=\"../compare.html\"") && !report.contains("<script"));
        for (old, new) in [("machines.html", "amd/machines.html"), ("compare.html", "amd/compare.html"), ("interference/index.html", "../amd/interference/"), (&format!("runs/{page}"), &format!("../amd/runs/{page}"))] {
            let html = fs::read_to_string(output.join(old)).unwrap();
            assert!(html.contains(&format!("url={new}\"")) && html.contains(&format!("location.replace(\"{new}\"+location.hash)")), "{old}");
        }
        assert_eq!(fs::read(output.join("data.json")).unwrap(), fs::read(output.join("amd/data.json")).unwrap());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn names_are_generated_and_settings_must_be_the_defaults() {
        assert_eq!(file_name(&sample(40.0)), "20261221t000000z-abcd-x-radeon-8050s.json");
        assert_eq!(records_name("a-b.json"), "a-b.requests.jsonl");
        let mut tuned = sample(40.0);
        let other = registry::ServerParams { batch: 4096, ..Default::default() };
        tuned["cells"][0]["digest"] = json!(registry::digest(&registry::identity("g", "rocm", "qwen3-8b-q4", &other).unwrap()));
        assert!(validate(&tuned).unwrap_err().to_string().contains("default settings"));
        // Drafting, tensors put on the GPU and another ROCm distribution are accepted when the
        // digest shows nothing else changed, and ranked in the tuned column.
        let draft = registry::Draft { name: "mtp.gguf".into(), size: 1, sha256: "c".repeat(64), path: Default::default() };
        let params = registry::ServerParams { speculation: "draft-mtp".into(), draft: Some(draft.clone()), tensors_on_gpu: Some("x".into()), ..Default::default() };
        let mut id = registry::identity("g", "rocm", "qwen3-8b-q4", &params).unwrap();
        id.rocm_runtime = Some("runtime-mine 0123".into());
        let mut drafted = sample(40.0);
        drafted["cells"][0]["identity"] = json!(id);
        drafted["cells"][0]["digest"] = json!(registry::digest(&id));
        drafted["cells"][0]["evidence"]["draft_accepted_share"] = json!(0.48);
        validate(&drafted).unwrap();
        let c = &drafted["cells"][0];
        assert_eq!((column(c), tuning(c)), ("tuned", vec!["MTP drafting, 48% kept".to_string(), "tensors x on the GPU".into(), "ROCm runtime-mine".into()]));
        assert_eq!(column(&sample(40.0)["cells"][0]), "fixed");
        // Anything else changed alongside is still refused.
        let mut both = drafted.clone();
        both["cells"][0]["digest"] = json!(registry::digest(&registry::identity("g", "rocm", "qwen3-8b-q4", &registry::ServerParams { batch: 4096, ..params.clone() }).unwrap()));
        assert!(validate(&both).unwrap_err().to_string().contains("default settings"));
        // Loom drafts unless its package or the run says it does not.
        let loom = |server: Value| json!({"backend": "loom-native", "identity": {"kind": "endpoint", "server": server}, "evidence": {}});
        assert_eq!(tuning(&loom(json!({}))), ["Loom's own drafting"]);
        assert_eq!(column(&loom(json!({"package": {"card_draft_depth": 0}}))), "fixed");
        assert_eq!(column(&loom(json!({"draft_depth": 0, "package": {"card_draft_depth": 2}}))), "fixed");
        assert_eq!(tuning(&loom(json!({"package": {"card_draft_depth": 2}}))), ["drafting up to 2 tokens"]);
        // Another server that says it drafted.
        assert_eq!(tuning(&json!({"backend": "vllm", "identity": {}, "evidence": {"drafted_tokens": 900, "draft_accepted_share": 0.61}})), ["drafting, 61% kept"]);
    }

    #[test]
    fn records_make_a_run_reproducible_or_get_it_rejected() {
        let dir = std::env::temp_dir().join(format!("rb-arena-r-{}", std::process::id()));
        let (input, output) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&input).unwrap();
        let line = |cell: &str, tps: f64, warmup: bool| json!({"cell": cell, "tier": RANKED_TIER, "ok": true, "warmup": warmup, "concurrency": null, "output_token_throughput_per_user": tps}).to_string();
        let records = [line("qwen3-8b-q4/rocm", 39.0, false), line("qwen3-8b-q4/rocm", 40.0, false), line("qwen3-8b-q4/rocm", 44.0, false), line("qwen3-8b-q4/rocm", 99.0, true), line("other/rocm", 1.0, false)].join("\n");
        let submit = |run: &str, tps: f64, text: &str| {
            let mut doc = sample(tps);
            doc["run_id"] = json!(run);
            let file = input.join(records_name(&file_name(&doc)));
            fs::write(&file, text).unwrap();
            doc["submission"]["requests_sha256"] = json!(engine::sha256_file(&file).unwrap());
            fs::write(input.join(file_name(&doc)), doc.to_string()).unwrap();
        };
        submit("honest", 40.0, &records);
        submit("edited", 55.0, &format!("{records}\n"));
        let mut swapped = sample(40.0);
        swapped["run_id"] = json!("swapped");
        fs::write(input.join(records_name(&file_name(&swapped))), &records).unwrap();
        fs::write(input.join(file_name(&swapped)), swapped.to_string()).unwrap();
        let (accepted, rejected) = build(&input, &output).unwrap();
        assert_eq!(accepted, 1, "{rejected:?}");
        assert!(rejected.iter().any(|r| r.contains("edited") && r.contains("the submission says 55")) && rejected.iter().any(|r| r.contains("swapped") && r.contains("not the ones")), "{rejected:?}");
        let html = fs::read_to_string(output.join("amd/index.html")).unwrap();
        assert_eq!(html.matches("reproducible</span>").count(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_result_far_from_its_group_is_marked_not_removed() {
        let row = |tps: f64| json!({"gpu": "g", "system": "s", "model": "m", "backend": "rocm", "tokens_per_second": tps});
        let mut rows = vec![row(40.0), row(41.0), row(39.0), row(70.0)];
        flag_outliers(&mut rows);
        assert_eq!(rows.iter().map(|r| r["review"] == true).collect::<Vec<_>>(), [false, false, false, true]);
        let mut few = vec![row(40.0), row(70.0)];
        flag_outliers(&mut few);
        assert!(few.iter().all(|r| r["review"].is_null()));
    }
}
