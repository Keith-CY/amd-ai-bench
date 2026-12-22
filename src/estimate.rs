//! How long a run will take, worked out before it starts.
//!
//! Part of every step is fixed by the plan and known to the second: the length of each
//! concurrency level and its warm-up, the soak, the number of requests and their sizes. The rest
//! depends on how fast this machine loads the weights, reads a prompt and writes tokens. Those
//! three come from an earlier run of the same model on the same backend when there is one, and
//! from these assumptions otherwise:
//!
//! - loading takes one second per 2.5 GiB of weights, and never less than ten seconds;
//! - a prompt is read at 1,000 tokens per second;
//! - text is written at 45 tokens per second;
//! - a download arrives at 25 MB per second.
//!
//! The figure is for one cell: one model on one backend. A run is the sum of its cells.

use crate::{conversation, engine, openloop, registry, workloads, Preset, CONCURRENCY_REQUEST};
use serde::Serialize;
use serde_json::Value;

pub const LOAD_GIB_PER_SECOND: f64 = 2.5;
pub const LOAD_FLOOR_SECONDS: f64 = 10.0;
pub const PROMPT_TOKENS_PER_SECOND: f64 = 1000.0;
pub const GENERATION_TOKENS_PER_SECOND: f64 = 45.0;
pub const DOWNLOAD_BYTES_PER_SECOND: f64 = 25e6;
/// Newest run folders looked at for measured speeds, and the largest result file read.
const RUNS_READ: usize = 20;
const RESULT_BYTES: u64 = 8 << 20;

/// The speeds an estimate is built on.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Rates {
    pub generation_tokens_per_second: f64,
    pub prompt_tokens_per_second: f64,
    /// Seconds to load the weights; from the size of the weights when not measured.
    pub load_seconds: Option<f64>,
    /// Whether these come from an earlier run of this model on this backend.
    pub measured: bool,
}

impl Default for Rates {
    fn default() -> Self {
        Self { generation_tokens_per_second: GENERATION_TOKENS_PER_SECOND, prompt_tokens_per_second: PROMPT_TOKENS_PER_SECOND, load_seconds: None, measured: false }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct Step {
    /// The step as the dashboard names it: load, speed, several users, …
    pub name: String,
    pub seconds: f64,
    /// The part of `seconds` that the plan fixes with a timer.
    pub fixed_seconds: f64,
}

#[derive(Serialize, Clone, Debug)]
pub struct Estimate {
    /// One model on one backend, downloads not included.
    pub cell_seconds: f64,
    pub steps: Vec<Step>,
    /// Fetching weights that are not on this machine yet. Once per model, not per cell.
    pub download_seconds: f64,
    pub rates: Rates,
    /// Seconds assumed for each load of the weights.
    pub load_seconds: f64,
}

/// Speeds from the newest finished run of this model on this backend, if there is one. Missing,
/// old or unreadable folders are passed over.
pub fn measured(model: &str, backend: &str) -> Option<Rates> {
    let mut runs: Vec<std::path::PathBuf> = std::fs::read_dir(engine::home().join("runs")).ok()?.flatten().map(|e| e.path()).collect();
    runs.sort();
    runs.iter().rev().take(RUNS_READ).find_map(|run| {
        let file = run.join("result.json");
        if std::fs::metadata(&file).ok()?.len() > RESULT_BYTES {
            return None;
        }
        rates_from(&serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?, model, backend)
    })
}

/// The speeds one result document holds for a model and backend.
pub fn rates_from(doc: &Value, model: &str, backend: &str) -> Option<Rates> {
    let cell = doc["cells"].as_array()?.iter().find(|c| c["model"] == model && c["backend"] == backend && c["status"] == "complete")?;
    let (inp, out) = CONCURRENCY_REQUEST;
    let tier = &cell["single"][format!("{inp}/{out}")];
    let generation = tier["output_token_throughput_per_user"]["median"].as_f64().filter(|v| *v > 0.0)?;
    // Without a cached prefix, the wait for the first token is the time to read the prompt.
    let prompt = tier["time_to_first_token"]["median"].as_f64().filter(|v| *v > 0.0).map_or(PROMPT_TOKENS_PER_SECOND, |t| inp as f64 / t);
    Some(Rates { generation_tokens_per_second: generation, prompt_tokens_per_second: prompt, load_seconds: cell["startup_seconds"].as_f64().filter(|v| *v > 0.0), measured: true })
}

/// Estimate one cell. `tests` is the `--tests` list, `concurrency` is false with
/// `--no-concurrency`, `download_bytes` is what still has to be fetched (0 when staged).
pub fn estimate(preset: Preset, tests: &[String], concurrency: bool, max_context: u64, weights_gib: f64, download_bytes: u64, rates: &Rates) -> Estimate {
    let plan = preset.plan();
    let (g, p) = (rates.generation_tokens_per_second.max(0.1), rates.prompt_tokens_per_second.max(1.0));
    let load = rates.load_seconds.unwrap_or_else(|| (weights_gib / LOAD_GIB_PER_SECOND).max(LOAD_FLOOR_SECONDS));
    let request = |input: u64, output: u64| input as f64 / p + output as f64 / g;
    let has = |t: &str| tests.iter().any(|x| x == t);
    let wanted = |t: &str| has(t) || preset == Preset::Standard;
    let mut steps: Vec<Step> = Vec::new();
    let mut add = |name: &str, seconds: f64, fixed: f64| steps.push(Step { name: name.into(), seconds: (seconds * 10.0).round() / 10.0, fixed_seconds: fixed });
    // Sizing a prompt is one request that reads it and writes a single token.
    let sized = |tokens: u64| request(64, 1) + request(tokens, 1);

    add("load", load, 0.0);
    let mut sizes: Vec<u64> = plan.tiers.iter().map(|t| t.0).collect();
    sizes.dedup();
    let rounds: f64 = plan.tiers.iter().map(|&(i, o)| request(i, o)).sum::<f64>() * plan.reps as f64;
    add("speed", request(64, 1) + request(512, 1) + 2.0 * request(512, 32) + sizes.iter().map(|&s| request(s, 1)).sum::<f64>() + rounds, 0.0);
    let (inp, out) = CONCURRENCY_REQUEST;
    if concurrency {
        // Each level restarts the server, runs for its fixed time, and lets the last requests end.
        let timer = (plan.level_duration + plan.level_warmup).as_secs_f64();
        let levels = plan.levels.len() as f64;
        add("several users", levels * (load + sized(inp) + timer + request(inp, out) / 2.0), levels * timer);
    }
    if wanted("llamabench") {
        add("engine bench", 2.0 * load + 5.0 * (512.0 / p + 4096.0 / p + 128.0 / g) + 5.0 * request(4096, 128), 0.0);
    }
    if has("sweep") {
        // Up to four thread counts by two batch sizes on the GPU, then once on the CPU, taken as
        // ten times slower at reading and five times slower at writing.
        add("settings scan", 2.0 * load + 8.0 * 3.0 * request(512, 128) + 2.0 * (5120.0 / p + 320.0 / g), 0.0);
    }
    if wanted("context") {
        let o = workloads::CONTEXT_OUTPUT;
        let per_size = |s: u64| request(s, 1) + 2.0 * request(s, o) + request(s, 1) + 2.0 * request(0, o);
        add("long input", 2.0 * load + request(64, 1) + workloads::CONTEXT_SIZES.iter().filter(|&&s| s <= max_context).map(|&s| per_size(s)).sum::<f64>(), 0.0);
    }
    if has("quality") {
        // 150 questions, taken as 300 tokens in and 120 out on average.
        add("quality", load + 150.0 * request(300, 120), 0.0);
    }
    if wanted("sustained") {
        let soak = if preset == Preset::Quick { 180.0 } else { 600.0 };
        add("soak", load + sized(inp) + soak + request(inp, out) / 2.0, soak);
    }
    if has("conversation") {
        add("chat", load + request(64, 1) + (conversation::CONVERSATIONS * conversation::TURNS) as f64 * request(conversation::USER_TOKENS, conversation::OUTPUT_TOKENS), 0.0);
    }
    if has("openloop") {
        // Each arrival rate gets a window of so many request times, between one and ten minutes.
        let window = ((if preset == Preset::Quick { 24.0 } else { 60.0 }) * request(inp, out)).clamp(60.0, 600.0);
        let rates = openloop::MULTIPLIERS.len() as f64;
        add("open loop", rates * (load + window) + window / 2.0, 0.0);
    }
    let cell_seconds = (steps.iter().map(|s| s.seconds).sum::<f64>()).round();
    Estimate { cell_seconds, steps, download_seconds: (download_bytes as f64 / DOWNLOAD_BYTES_PER_SECOND).round(), rates: rates.clone(), load_seconds: (load * 10.0).round() / 10.0 }
}

/// Estimate one cell of a model the registry knows, pinned or brought by the user, using measured
/// speeds from an earlier run when this machine has one.
pub fn for_cell(preset: Preset, tests: &[String], concurrency: bool, max_context: u64, model_id: &str, backend: &str, download_bytes: u64) -> anyhow::Result<Estimate> {
    let weights_gib = registry::model(model_id)?.weights_gib();
    Ok(estimate(preset, tests, concurrency, max_context, weights_gib, download_bytes, &measured(model_id, backend).unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step<'a>(e: &'a Estimate, name: &str) -> &'a Step {
        e.steps.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("no step {name}"))
    }

    /// The reference: Qwen4-35B-A3B Q4, 32.8 GiB, quick preset, three concurrency levels.
    #[test]
    fn the_quick_reference_run() {
        let e = estimate(Preset::Quick, &[], true, 32768, 32.8, 0, &Rates::default());
        assert_eq!(e.steps.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["load", "speed", "several users"]);
        // Loading matches what was measured on that machine: 13 s each time.
        assert!((e.load_seconds - 13.1).abs() < 0.05, "{}", e.load_seconds);
        // The plan's own timers: three levels of 40 s after a 12 s warm-up.
        assert_eq!(step(&e, "several users").fixed_seconds, 156.0);
        // Four loads and those timers are 208 s before a single request of the speed step is
        // counted, so no honest figure is below that. With the assumed speeds the cell comes to
        // about five minutes, which is the "about ten minutes per model" of the quick preset
        // over its two backends.
        let floor = 4.0 * e.load_seconds + 156.0;
        assert!(e.cell_seconds > floor && (290.0..=325.0).contains(&e.cell_seconds), "{}", e.cell_seconds);
        assert!((e.steps.iter().map(|s| s.seconds).sum::<f64>() - e.cell_seconds).abs() < 1.0);
        assert_eq!((e.download_seconds, e.rates.measured), (0.0, false));
    }

    #[test]
    fn steps_follow_the_tests_chosen() {
        let quick = estimate(Preset::Quick, &[], true, 32768, 5.0, 0, &Rates::default());
        // A small model still takes the ten seconds every load is given.
        assert_eq!(quick.load_seconds, 10.0);
        let alone = estimate(Preset::Quick, &[], false, 32768, 5.0, 2_500_000_000, &Rates::default());
        assert_eq!((alone.steps.len(), alone.download_seconds), (2, 100.0));
        assert!(alone.cell_seconds < quick.cell_seconds);
        let tests: Vec<String> = ["sustained", "quality", "sweep", "conversation", "openloop"].iter().map(|s| s.to_string()).collect();
        let more = estimate(Preset::Quick, &tests, true, 32768, 5.0, 0, &Rates::default());
        assert_eq!(more.steps.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["load", "speed", "several users", "settings scan", "quality", "soak", "chat", "open loop"]);
        assert_eq!(step(&more, "soak").fixed_seconds, 180.0);
        // The standard preset brings the engine bench, long inputs and the ten-minute soak with it.
        let standard = estimate(Preset::Standard, &[], true, 32768, 5.0, 0, &Rates::default());
        assert_eq!(standard.steps.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["load", "speed", "several users", "engine bench", "long input", "soak"]);
        assert_eq!((step(&standard, "several users").fixed_seconds, step(&standard, "soak").fixed_seconds), (6.0 * 240.0, 600.0));
        assert!(estimate(Preset::Standard, &[], true, 8192, 5.0, 0, &Rates::default()).cell_seconds < standard.cell_seconds);
        assert!(serde_json::to_value(&standard).unwrap()["steps"][0]["seconds"].is_number());
    }

    #[test]
    fn measured_speeds_replace_the_assumptions() {
        let doc = json!({"cells": [
            {"model": "m", "backend": "rocm", "status": "failed"},
            {"model": "m", "backend": "vulkan", "status": "complete", "startup_seconds": 13.0, "single": {"2048/256": {"output_token_throughput_per_user": {"median": 72.5}, "time_to_first_token": {"median": 1.024}}}},
        ]});
        let r = rates_from(&doc, "m", "vulkan").unwrap();
        assert_eq!(r, Rates { generation_tokens_per_second: 72.5, prompt_tokens_per_second: 2000.0, load_seconds: Some(13.0), measured: true });
        assert!(rates_from(&doc, "m", "rocm").is_none() && rates_from(&doc, "other", "vulkan").is_none() && rates_from(&json!({"cells": "old"}), "m", "vulkan").is_none());
        let (fast, assumed) = (estimate(Preset::Quick, &[], true, 32768, 32.8, 0, &r), estimate(Preset::Quick, &[], true, 32768, 32.8, 0, &Rates::default()));
        assert!(fast.cell_seconds < assumed.cell_seconds && fast.load_seconds == 13.0 && fast.rates.measured);
        // A machine with no earlier run of this model falls back without an error.
        assert!(measured("no-such-model-anywhere", "vulkan").is_none());
    }
}
