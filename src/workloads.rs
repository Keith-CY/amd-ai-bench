//! Opt-in tests beyond the single-user and concurrency core: long inputs with and without a
//! cached prefix, a sustained-load soak, and the engine's own llama-bench.

use crate::client::{self, Record};
use crate::engine::fail;
use crate::registry::{ServerParams, THREADS};
use crate::{ask, ask_cached, exact_prompt, metrics, sensors, start, template_overhead, Ctx};
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::process::Command;
use std::time::{Duration, Instant};

pub const CONTEXT_SIZES: [u64; 6] = [512, 2048, 8192, 32768, 65536, 131072];
pub const CONTEXT_OUTPUT: u64 = 128;

fn trained_context(port: u16) -> Option<u64> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();
    let doc: Value = agent.get(&format!("http://127.0.0.1:{port}/v1/models")).call().ok()?.into_json().ok()?;
    doc["data"][0]["meta"]["n_ctx_train"].as_u64()
}

/// Long inputs: a cold request that prefills everything, then the same prompt again with the
/// prefix cache on. The gap between the two first-token times is what a follow-up question saves.
pub fn context(ctx: &Ctx, tag: &str, max_input: u64, records: &mut Vec<Record>) -> Result<Value> {
    // A first, small launch tells us how long a prompt this model was trained to accept.
    let native = {
        let (server, _) = start(ctx, &format!("{tag}-ctxprobe"), &ServerParams::default())?;
        trained_context(server.port)
    };
    let cap = max_input.min(native.map_or(32768, |n| n.saturating_sub(CONTEXT_OUTPUT + 64)));
    let sizes: Vec<u64> = CONTEXT_SIZES.iter().copied().filter(|&s| s <= cap).collect();
    let largest = *sizes.last().context("no context size fits this model")?;
    let params = ServerParams { slot_context: (largest + CONTEXT_OUTPUT + 256) as u32, prompt_cache: true, ..Default::default() };
    let (server, proof) = start(ctx, &format!("{tag}-context"), &params)?;
    let port = server.port;
    let overhead = template_overhead(port)?;
    let mut out = Map::new();
    let origin = Instant::now();
    let name = |s: u64| if s < 1024 { format!("{s} in") } else { format!("{}k in", s / 1024) };
    crate::ui::board("long input", "cold / cached", &sizes.iter().map(|s| name(*s)).collect::<Vec<_>>());
    for size in sizes {
        crate::ui::board_row(&name(size), None, "", 1);
        let prompt = exact_prompt(port, size, overhead, 0)?;
        let mut cold: Vec<Record> = (0..2).map(|_| client::judge(ask(port, &prompt, CONTEXT_OUTPUT, Some(0), origin), size, CONTEXT_OUTPUT)).collect();
        ask_cached(port, &prompt, 1, origin); // fills the cache; excluded from results
        let mut warm: Vec<Record> = (0..2).map(|_| client::judge_cached(ask_cached(port, &prompt, CONTEXT_OUTPUT, origin), size, CONTEXT_OUTPUT)).collect();
        let c = metrics::aggregate(&cold.iter().collect::<Vec<_>>());
        let w = metrics::aggregate(&warm.iter().collect::<Vec<_>>());
        crate::say!("  {tag} context {size}: first token cold {:.2} s, cached {:.2} s", c.time_to_first_token.median.unwrap_or(f64::NAN), w.time_to_first_token.median.unwrap_or(f64::NAN));
        let (cold_s, warm_s) = (c.time_to_first_token.median.unwrap_or(f64::NAN), w.time_to_first_token.median.unwrap_or(f64::NAN));
        // The bar is the share of the cold wait that is left once the prompt is cached.
        crate::ui::board_row(&name(size), Some(warm_s / cold_s), &format!("{cold_s:.1}s / {warm_s:.2}s"), if cold_s.is_nan() { 3 } else { 2 });
        out.insert(size.to_string(), json!({"cold": c, "cached": w, "cached_tokens": warm.iter().filter_map(|r| r.server_cache_n).max()}));
        for (list, label) in [(&mut cold, "cold"), (&mut warm, "cached")] {
            for r in list.iter_mut() {
                r.tier = Some(format!("context-{label}-{size}/{CONTEXT_OUTPUT}"));
            }
        }
        records.extend(cold);
        records.extend(warm);
    }
    Ok(json!({"status": "complete", "trained_context": native, "slot_context": proof.slot_context, "output_tokens": CONTEXT_OUTPUT, "sizes": out}))
}

/// Continuous generation at a 2,048-token prompt. Compares the last minute with the first
/// thirty seconds to show throttling, and reports the temperatures seen on the way.
pub fn sustained(ctx: &Ctx, tag: &str, duration: Duration) -> Result<Value> {
    let (server, _) = start(ctx, &format!("{tag}-sustained"), &ServerParams::default())?;
    let port = server.port;
    let prompt = exact_prompt(port, 2048, template_overhead(port)?, 0)?;
    let recorder = sensors::record(Duration::from_secs(1));
    let origin = Instant::now();
    let mut samples: Vec<(f64, f64)> = Vec::new(); // (end time, tokens per second)
    let mut failures = 0u32;
    crate::ui::board("soak", "speed kept", &["start".to_string(), "now".to_string(), "kept".to_string(), "requests".to_string()]);
    crate::ui::timed(duration);
    while origin.elapsed() < duration {
        let r = client::judge(ask(port, &prompt, 256, Some(0), origin), 2048, 256);
        match (r.ok, r.end, r.output_token_throughput_per_user) {
            (true, Some(end), Some(tps)) => samples.push((end, tps)),
            _ => failures += 1,
        }
        // Live: the first thirty seconds against the last five requests.
        let early: Vec<f64> = samples.iter().filter(|s| s.0 <= 30.0).map(|s| s.1).collect();
        let late: Vec<f64> = samples.iter().rev().take(5).map(|s| s.1).collect();
        if !early.is_empty() {
            let (a, b) = (early.iter().sum::<f64>() / early.len() as f64, late.iter().sum::<f64>() / late.len() as f64);
            crate::ui::board_row("start", Some(1.0), &format!("{a:.1} t/s"), 2);
            crate::ui::board_row("now", Some(b / a), &format!("{b:.1} t/s"), 1);
            crate::ui::board_row("kept", Some(b / a), &format!("{:.0}%", b / a * 100.0), if b / a >= 0.85 { 2 } else { 3 });
        }
        crate::ui::board_row("requests", None, &format!("{} ok, {failures} bad", samples.len()), 2);
        if failures > 5 {
            return fail("unsupported", "too many failed requests during the soak");
        }
    }
    let rows = recorder.finish();
    let window = 10.0;
    let count = (duration.as_secs_f64() / window).ceil() as usize;
    let means: Vec<Option<f64>> = (0..count)
        .map(|i| {
            let v: Vec<f64> = samples.iter().filter(|s| (s.0 / window) as usize == i).map(|s| s.1).collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        })
        .collect();
    let filled: Vec<f64> = means.iter().flatten().copied().collect();
    if filled.len() < 9 {
        return fail("untested", "the soak was too short to compare start and end");
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (initial, steady) = (mean(&filled[..3]), mean(&filled[filled.len() - 6..]));
    let retention = steady / initial;
    let verdict = if retention >= 0.95 { "stable" } else if retention >= 0.85 { "mild slowdown" } else { "slowdown" };
    crate::say!("  {tag} sustained: {initial:.1} → {steady:.1} tokens/s ({:.1}% kept, {verdict})", retention * 100.0);
    Ok(json!({
        "status": "complete",
        "seconds": duration.as_secs(),
        "requests": samples.len(),
        "failed_requests": failures,
        "initial_tokens_per_second": initial,
        "steady_tokens_per_second": steady,
        "retention": retention,
        "verdict": verdict,
        "window_seconds": window,
        "window_tokens_per_second": means,
        "sensors": sensors::extremes(&rows),
    }))
}

/// Turn llama-bench rows into one entry per setting: threads, batch, layers on the GPU, and the
/// reading and generating speeds measured with it.
pub fn sweep_rows(rows: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for row in rows {
        let key = json!({"threads": row["n_threads"], "batch": row["n_batch"], "gpu_layers": row["n_gpu_layers"]});
        let field = match (row["n_prompt"].as_u64().unwrap_or(0), row["n_gen"].as_u64().unwrap_or(0)) {
            (p, 0) if p > 0 => "read_tokens_per_second",
            (0, n) if n > 0 => "generate_tokens_per_second",
            _ => continue,
        };
        let at = match out.iter().position(|e| e["threads"] == key["threads"] && e["batch"] == key["batch"] && e["gpu_layers"] == key["gpu_layers"]) {
            Some(i) => i,
            None => {
                out.push(key);
                out.len() - 1
            }
        };
        out[at][field] = row["avg_ts"].clone();
    }
    out
}

/// Settings scan with llama.cpp's own benchmark: the same model at several thread counts and
/// batch sizes on the GPU, and once on the CPU alone as a baseline. The default settings are
/// what every other test uses; this shows what moving them would change on this machine.
pub fn sweep(ctx: &Ctx, tag: &str) -> Result<Value> {
    let bench = ctx.exe.with_file_name("llama-bench");
    if !bench.is_file() {
        return fail("unsupported", "the engine release has no llama-bench");
    }
    let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
    let threads: Vec<String> = [4usize, 8, 12, 16].iter().filter(|t| **t <= cores).map(|t| t.to_string()).collect();
    let mut settings: Vec<Value> = Vec::new();
    let mut cpu_baseline = json!({"status": "complete"});
    // On the CPU alone the weights sit in system memory. A model larger than what is free there
    // cannot run that way, so the baseline is skipped instead of crashing the engine.
    let weights_bytes: u64 = {
        let first = ctx.weights.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let stem = first.split("-00001-of-").next().unwrap_or("").to_string();
        let parts: u64 = ctx.weights.parent().into_iter().flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten()).filter(|e| first.contains("-00001-of-") && e.file_name().to_string_lossy().starts_with(&stem)).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum();
        if parts > 0 { parts } else { std::fs::metadata(ctx.weights).map(|m| m.len()).unwrap_or(0) }
    };
    let free_bytes: u64 = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| t.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())).map_or(u64::MAX, |kb| kb * 1024);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let thread_list = threads.join(",");
    crate::ui::board("settings scan", "writing, t/s", &["GPU scan".to_string(), "CPU scan".to_string()]);
    let eight = THREADS.to_string();
    for (label, extra) in [("gpu", vec!["-dev", ctx.device, "-ngl", "999", "-t", &thread_list, "-b", "512,2048", "-p", "512", "-n", "128", "-r", "3"]), ("cpu", vec!["-ngl", "0", "-t", &eight, "-b", "2048", "-p", "512", "-n", "64", "-r", "2"])] {
        if label == "cpu" && weights_bytes as f64 > free_bytes as f64 * 0.8 {
            cpu_baseline = json!({"status": "skipped", "reason": format!("the weights are {:.1} GiB and {:.1} GiB of system memory is free", gib(weights_bytes), gib(free_bytes))});
            crate::ui::board_row("CPU scan", None, "skipped", 2);
            continue;
        }
        crate::ui::board_row(if label == "gpu" { "GPU scan" } else { "CPU scan" }, None, "", 1);
        let placed = if label == "gpu" { placement(ctx) } else { Vec::new() };
        let run = Command::new(&bench).env_clear().envs(ctx.env.iter().cloned()).current_dir(bench.parent().unwrap_or(std::path::Path::new("/"))).arg("-m").arg(ctx.weights).args(["-fa", "1", "-o", "json"]).args(&extra).args(&placed).output()?;
        let stdout = String::from_utf8_lossy(&run.stdout).to_string();
        std::fs::write(ctx.logs.join(format!("{tag}-sweep-{label}.log")), format!("{stdout}\n{}", String::from_utf8_lossy(&run.stderr)))?;
        let rows = run.status.success().then(|| stdout.find('[').and_then(|start| serde_json::Deserializer::from_str(&stdout[start..]).into_iter::<Vec<Value>>().next()?.ok())).flatten();
        match (label, rows) {
            (_, Some(rows)) => {
                let found = sweep_rows(&rows);
                let top = found.iter().filter_map(|s| s["generate_tokens_per_second"].as_f64()).fold(0.1, f64::max);
                crate::ui::board_row(if label == "gpu" { "GPU scan" } else { "CPU scan" }, Some(1.0), &format!("{} settings", found.len()), 2);
                for s in &found {
                    let v = s["generate_tokens_per_second"].as_f64().unwrap_or(0.0);
                    crate::ui::board_row(&format!("{}{}t b{}", if label == "cpu" { "c" } else { "" }, s["threads"], s["batch"]), Some(v / top), &format!("{v:.1}"), 2);
                }
                settings.extend(found)
            }
            // The scan on the GPU is the test; without it there is nothing to report.
            ("gpu", None) => return fail("unsupported", format!("llama-bench exited with {}", run.status)),
            (_, None) => cpu_baseline = json!({"status": "failed", "reason": format!("llama-bench exited with {}", run.status)}),
        }
    }
    let best = settings.iter().filter(|s| s["gpu_layers"].as_i64().unwrap_or(0) > 0).filter_map(|s| Some((s["generate_tokens_per_second"].as_f64()?, s))).max_by(|a, b| a.0.total_cmp(&b.0)).map(|b| b.1.clone());
    crate::say!("  {tag} settings scan: {} settings, fastest generation with {} threads and batch {}", settings.len(), best.as_ref().map_or(Value::Null, |b| b["threads"].clone()), best.as_ref().map_or(Value::Null, |b| b["batch"].clone()));
    Ok(json!({"status": "complete", "default": {"threads": THREADS, "batch": ServerParams::default().batch}, "settings": settings, "fastest_generation": best, "cpu_baseline": cpu_baseline}))
}

/// `--tensors-on-gpu` for llama-bench, which takes the same pattern as the server.
fn placement(ctx: &Ctx) -> Vec<String> {
    ctx.tensors_on_gpu.map_or(Vec::new(), |p| vec!["-ot".into(), format!("{p}={}", ctx.device)])
}

/// llama.cpp's own benchmark: no HTTP, no chat template. Prefill at 512 and 4,096 tokens,
/// generation of 128 tokens at depth 0 and 4,096, five repetitions each.
pub fn llamabench(ctx: &Ctx, tag: &str) -> Result<Value> {
    let bench = ctx.exe.with_file_name("llama-bench");
    if !bench.is_file() {
        return fail("unsupported", "the engine release has no llama-bench");
    }
    let base = ServerParams::default();
    let mut out = Map::new();
    crate::ui::board("engine bench", "tokens/s", &["empty".to_string(), "4k deep".to_string()]);
    for (label, extra) in [("flat", ["-p", "512,4096", "-n", "128", "-d", "0"]), ("depth", ["-p", "0", "-n", "128", "-d", "4096"])] {
        let stage = if label == "flat" { "empty" } else { "4k deep" };
        crate::ui::board_row(stage, None, "", 1);
        let run = Command::new(&bench)
            .env_clear()
            .envs(ctx.env.iter().cloned())
            .current_dir(bench.parent().unwrap_or(std::path::Path::new("/")))
            .arg("-m")
            .arg(ctx.weights)
            .args(["-dev", ctx.device, "-ngl", "999", "-t", &THREADS.to_string(), "-b", &base.batch.to_string(), "-ub", &base.ubatch.to_string(), "-fa", "1", "-ctk", &base.kv_type_k, "-ctv", &base.kv_type_v, "-r", "5", "-o", "json"])
            .args(extra)
            .args(placement(ctx))
            .output()?;
        let stdout = String::from_utf8_lossy(&run.stdout).to_string();
        std::fs::write(ctx.logs.join(format!("{tag}-llamabench-{label}.log")), format!("{stdout}\n{}", String::from_utf8_lossy(&run.stderr)))?;
        if !run.status.success() {
            return fail("unsupported", format!("llama-bench exited with {}", run.status));
        }
        crate::ui::board_row(stage, Some(1.0), "done", 2);
        let start = stdout.find('[').context("no JSON in llama-bench output")?;
        let rows: Vec<Value> = serde_json::Deserializer::from_str(&stdout[start..]).into_iter::<Vec<Value>>().next().context("empty llama-bench output")??;
        for row in rows {
            let (p, n, d) = (row["n_prompt"].as_u64().unwrap_or(0), row["n_gen"].as_u64().unwrap_or(0), row["n_depth"].as_u64().unwrap_or(0));
            let name = match (p, n, d) {
                (p, 0, 0) if p > 0 => format!("pp{p}"),
                (0, n, 0) if n > 0 => format!("tg{n}"),
                (0, n, d) if n > 0 => format!("tg{n}_d{d}"),
                _ => continue,
            };
            if row["n_gpu_layers"].as_i64().unwrap_or(0) == 0 {
                return fail("unexpected_fallback", "llama-bench reported no GPU layers");
            }
            crate::ui::board_row(&name, None, &format!("{:.1}", row["avg_ts"].as_f64().unwrap_or(0.0)), 2);
            out.insert(name, json!({"tokens_per_second": row["avg_ts"], "stddev": row["stddev_ts"]}));
        }
    }
    crate::say!("  {tag} llama-bench: {}", out.iter().map(|(k, v)| format!("{k} {:.1}", v["tokens_per_second"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", "));
    Ok(json!({"status": "complete", "repetitions": 5, "results": out}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_rows_pair_reading_and_generating_per_setting() {
        let rows = vec![
            json!({"n_threads": 8, "n_batch": 2048, "n_gpu_layers": 999, "n_prompt": 512, "n_gen": 0, "avg_ts": 1200.0}),
            json!({"n_threads": 8, "n_batch": 2048, "n_gpu_layers": 999, "n_prompt": 0, "n_gen": 128, "avg_ts": 44.0}),
            json!({"n_threads": 4, "n_batch": 2048, "n_gpu_layers": 999, "n_prompt": 0, "n_gen": 128, "avg_ts": 43.0}),
            json!({"n_threads": 8, "n_batch": 2048, "n_gpu_layers": 0, "n_prompt": 512, "n_gen": 0, "avg_ts": 60.0}),
        ];
        let out = sweep_rows(&rows);
        assert_eq!(out.len(), 3);
        assert_eq!((out[0]["read_tokens_per_second"].as_f64(), out[0]["generate_tokens_per_second"].as_f64()), (Some(1200.0), Some(44.0)));
        assert!(out[1]["read_tokens_per_second"].is_null() && out[2]["gpu_layers"] == 0);
    }
}
