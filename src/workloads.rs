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

const CONTEXT_SIZES: [u64; 6] = [512, 2048, 8192, 32768, 65536, 131072];
const CONTEXT_OUTPUT: u64 = 128;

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
    for size in sizes {
        let prompt = exact_prompt(port, size, overhead, 0)?;
        let mut cold: Vec<Record> = (0..2).map(|_| client::judge(ask(port, &prompt, CONTEXT_OUTPUT, Some(0), origin), size, CONTEXT_OUTPUT)).collect();
        ask_cached(port, &prompt, 1, origin); // fills the cache; excluded from results
        let mut warm: Vec<Record> = (0..2).map(|_| client::judge_cached(ask_cached(port, &prompt, CONTEXT_OUTPUT, origin), size, CONTEXT_OUTPUT)).collect();
        let c = metrics::aggregate(&cold.iter().collect::<Vec<_>>());
        let w = metrics::aggregate(&warm.iter().collect::<Vec<_>>());
        eprintln!("  {tag} context {size}: first token cold {:.2} s, cached {:.2} s", c.time_to_first_token.median.unwrap_or(f64::NAN), w.time_to_first_token.median.unwrap_or(f64::NAN));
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
    while origin.elapsed() < duration {
        let r = client::judge(ask(port, &prompt, 256, Some(0), origin), 2048, 256);
        match (r.ok, r.end, r.output_token_throughput_per_user) {
            (true, Some(end), Some(tps)) => samples.push((end, tps)),
            _ => failures += 1,
        }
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
    eprintln!("  {tag} sustained: {initial:.1} → {steady:.1} tokens/s ({:.1}% kept, {verdict})", retention * 100.0);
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

/// llama.cpp's own benchmark: no HTTP, no chat template. Prefill at 512 and 4,096 tokens,
/// generation of 128 tokens at depth 0 and 4,096, five repetitions each.
pub fn llamabench(ctx: &Ctx, tag: &str) -> Result<Value> {
    let bench = ctx.exe.with_file_name("llama-bench");
    if !bench.is_file() {
        return fail("unsupported", "the engine release has no llama-bench");
    }
    let base = ServerParams::default();
    let mut out = Map::new();
    for (label, extra) in [("flat", ["-p", "512,4096", "-n", "128", "-d", "0"]), ("depth", ["-p", "0", "-n", "128", "-d", "4096"])] {
        let run = Command::new(&bench)
            .env_clear()
            .envs(ctx.env.iter().cloned())
            .current_dir(bench.parent().unwrap_or(std::path::Path::new("/")))
            .arg("-m")
            .arg(ctx.weights)
            .args(["-dev", ctx.device, "-ngl", "999", "-t", &THREADS.to_string(), "-b", &base.batch.to_string(), "-ub", &base.ubatch.to_string(), "-fa", "1", "-ctk", &base.kv_type_k, "-ctv", &base.kv_type_v, "-r", "5", "-o", "json"])
            .args(extra)
            .output()?;
        let stdout = String::from_utf8_lossy(&run.stdout).to_string();
        std::fs::write(ctx.logs.join(format!("{tag}-llamabench-{label}.log")), format!("{stdout}\n{}", String::from_utf8_lossy(&run.stderr)))?;
        if !run.status.success() {
            return fail("unsupported", format!("llama-bench exited with {}", run.status));
        }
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
            out.insert(name, json!({"tokens_per_second": row["avg_ts"], "stddev": row["stddev_ts"]}));
        }
    }
    eprintln!("  {tag} llama-bench: {}", out.iter().map(|(k, v)| format!("{k} {:.1}", v["tokens_per_second"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", "));
    Ok(json!({"status": "complete", "repetitions": 5, "results": out}))
}
