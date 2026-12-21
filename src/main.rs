//! radeon-bench: local AI benchmark for AMD Radeon and Ryzen AI systems on Linux.

mod arena;
mod client;
mod conversation;
mod embed;
mod engine;
mod load;
mod metrics;
mod openloop;
mod plot;
mod quant;
mod quality;
mod registry;
mod report;
mod runtime;
mod sensors;
mod sysinfo;
mod workloads;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use client::Record;
use registry::ServerParams;
use serde_json::{json, Map, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const ARENA_REPO: &str = "https://github.com/Keith-CY/radeon-bench";

#[derive(Parser)]
#[command(version, about = "Local AI benchmark for AMD Radeon and Ryzen AI systems on Linux")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Describe this machine: firmware, kernel, memory split, GPU, sensors
    Probe,
    /// List the pinned models and whether each fits this GPU
    Models,
    /// Benchmark and write an HTML report
    Run(RunArgs),
    /// Rebuild report.html from a finished run folder
    Report { folder: PathBuf },
    /// Check a finished run and write its submission file for the arena. Uploads nothing
    Submit { folder: PathBuf },
    /// Build the static arena site from a folder of submission files
    Arena {
        submissions: PathBuf,
        site: PathBuf,
        /// Exit with an error when any submission is rejected
        #[arg(long)]
        strict: bool,
    },
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Preset {
    /// About ten minutes per model: three request sizes, three rounds, three concurrency levels
    Quick,
    /// Four request sizes, five rounds, concurrency 1 to 32 for three minutes each
    Standard,
}

#[derive(Parser)]
struct RunArgs {
    #[arg(long, value_enum, default_value = "quick")]
    preset: Preset,
    /// Model ids from `models`, comma separated. `quant` stands for the two precisions of the
    /// same model, compared side by side in the report. Default: chosen for this GPU
    #[arg(long, value_delimiter = ',')]
    models: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "rocm,vulkan")]
    backends: Vec<String>,
    /// Folder with already downloaded archives or weights; repeatable
    #[arg(long)]
    search: Vec<PathBuf>,
    /// Extracted ROCm distribution. Default: a runtime-* folder near a search path, else the
    /// pinned one for this GPU is downloaded and verified
    #[arg(long)]
    rocm_runtime: Option<PathBuf>,
    /// Extra lock file shared with other GPU jobs; repeatable
    #[arg(long)]
    lock: Vec<PathBuf>,
    /// Fail instead of downloading
    #[arg(long)]
    offline: bool,
    /// Skip the concurrency scan
    #[arg(long)]
    no_concurrency: bool,
    /// Extra tests, comma separated: context (long inputs, cold and cached), sustained (ten-minute
    /// soak), llamabench (the engine's own benchmark), openloop (requests arriving at fixed
    /// rates), conversation (one growing chat with the prefix cache). The standard preset runs
    /// the first three; the others run only when named: embed (embedding models, see
    /// --embed-models) and quality (150 graded questions, to compare answers across backends)
    #[arg(long, value_delimiter = ',')]
    tests: Vec<String>,
    /// Embedding model ids for `--tests embed`, comma separated. Default: every embedding model
    #[arg(long, value_delimiter = ',')]
    embed_models: Vec<String>,
    /// With `--tests embed`: skip the chat models and measure embeddings only
    #[arg(long)]
    embed_only: bool,
    /// Largest input for the context test, in tokens
    #[arg(long, default_value_t = 32768)]
    max_context: u64,
    /// Output folder. Default: a new folder under ~/radeon-bench/runs
    #[arg(long)]
    out: Option<PathBuf>,
}

struct Plan {
    tiers: Vec<(u64, u64)>,
    reps: u32,
    levels: Vec<u32>,
    level_duration: Duration,
    level_warmup: Duration,
}

impl Preset {
    fn plan(self) -> Plan {
        match self {
            Preset::Quick => Plan { tiers: vec![(512, 128), (2048, 256), (8192, 128)], reps: 3, levels: vec![1, 4, 8], level_duration: Duration::from_secs(40), level_warmup: Duration::from_secs(12) },
            Preset::Standard => Plan { tiers: vec![(512, 128), (2048, 256), (2048, 1024), (16384, 128)], reps: 5, levels: vec![1, 2, 4, 8, 16, 32], level_duration: Duration::from_secs(180), level_warmup: Duration::from_secs(60) },
        }
    }
    fn name(self) -> &'static str {
        if self == Preset::Quick { "quick" } else { "standard" }
    }
}

const CONCURRENCY_REQUEST: (u64, u64) = (2048, 256);
const WORDS: [&str; 12] = ["alpha", "bench", "median", "sample", "token", "vector", "result", "record", "window", "buffer", "latency", "queue"];

/// Text that the server tokenizer counts as exactly `tokens` tokens, before the chat template.
fn filler(port: u16, tokens: u64, salt: u64) -> Result<String> {
    let text: Vec<String> = (0..tokens).map(|i| format!("{} {}", WORDS[((i + salt) % 12) as usize], (i * 7919 + salt) % 10000)).collect();
    let t = Duration::from_secs(300);
    let ids = client::post_json(port, "/tokenize", &json!({"content": text.join(" ")}), t)?;
    let ids: Vec<Value> = ids["tokens"].as_array().context("tokenize reply")?.iter().take(tokens as usize).cloned().collect();
    if (ids.len() as u64) < tokens {
        bail!("could not build a prompt of {tokens} tokens");
    }
    let out = client::post_json(port, "/detokenize", &json!({"tokens": ids}), t)?;
    Ok(out["content"].as_str().context("detokenize reply")?.to_string())
}

fn ask(port: u16, prompt: &str, limit: u64, slot: Option<u32>, origin: Instant) -> Record {
    client::stream_chat(port, &client::chat_payload(prompt, limit as u32, slot, false), Duration::from_secs(3600), origin)
}

fn ask_cached(port: u16, prompt: &str, limit: u64, origin: Instant) -> Record {
    client::stream_chat(port, &client::chat_payload(prompt, limit as u32, Some(0), true), Duration::from_secs(3600), origin)
}

/// A prompt whose length after the chat template is exactly `target` tokens.
fn exact_prompt(port: u16, target: u64, overhead: i64, salt: u64) -> Result<String> {
    let mut size = target as i64 - overhead;
    for _ in 0..6 {
        let prompt = filler(port, size.max(1) as u64, salt)?;
        match ask(port, &prompt, 1, Some(0), Instant::now()).input_sequence_length {
            Some(got) if got == target => return Ok(prompt),
            Some(got) => size -= got as i64 - target as i64,
            None => break,
        }
    }
    engine::fail("untested", format!("could not build a prompt of exactly {target} tokens"))
}

fn template_overhead(port: u16) -> Result<i64> {
    let probe = ask(port, &filler(port, 64, 0)?, 1, Some(0), Instant::now());
    match probe.input_sequence_length {
        Some(n) if probe.ok => Ok(n as i64 - 64),
        _ => engine::fail("unsupported", format!("probe request failed: {}", probe.failure.unwrap_or_default())),
    }
}

struct Ctx<'a> {
    exe: &'a Path,
    env: &'a [(String, String)],
    device: &'a str,
    weights: &'a Path,
    logs: &'a Path,
}

fn start(ctx: &Ctx, tag: &str, params: &ServerParams) -> Result<(engine::Server, engine::Evidence)> {
    let port = engine::free_port()?;
    let args = registry::server_args(ctx.weights, ctx.device, port, params)?;
    let server = engine::launch(ctx.exe, &args, ctx.env, &ctx.logs.join(format!("{tag}.log")), port, Duration::from_secs(900))?;
    let proof = engine::evidence(&server.log_text(), ctx.device);
    match proof.verdict.as_str() {
        "unexpected_fallback" => engine::fail("unexpected_fallback", "the model is not fully on the GPU"),
        "out_of_memory" => engine::fail("out_of_memory", "the engine reported an allocation failure"),
        _ => Ok((server, proof)),
    }
}

/// Measure one model on one backend. Returns the cell document and its request records.
fn measure(ctx: &Ctx, plan: &Plan, gpu: &str, backend: &str, model_id: &str, concurrency: bool, records: &mut Vec<Record>) -> Result<Value> {
    let tag = format!("{model_id}-{backend}");
    let base = ServerParams::default();
    let id = registry::identity(gpu, backend, model_id, &base)?;
    let mut cell = json!({"digest": registry::digest(&id), "identity": id});
    let recorder = sensors::record(Duration::from_secs(1));
    let outcome = (|| -> Result<()> {
        let (server, proof) = start(ctx, &tag, &base)?;
        cell["startup_seconds"] = json!(server.startup_seconds);
        cell["evidence"] = serde_json::to_value(&proof)?;
        let port = server.port;
        let overhead = template_overhead(port)?;
        let warm = exact_prompt(port, 512, overhead, 5)?;
        for _ in 0..2 {
            ask(port, &warm, 32, Some(0), Instant::now()); // warm-up on a different prompt, never recorded
        }
        let mut sizes: Vec<u64> = plan.tiers.iter().map(|t| t.0).collect();
        sizes.dedup();
        let prompts: Vec<(u64, String)> = sizes.iter().map(|&s| Ok((s, exact_prompt(port, s, overhead, 0)?))).collect::<Result<_>>()?;
        let origin = Instant::now();
        let mut mine: Vec<Record> = Vec::new();
        for rep in 1..=plan.reps {
            let shift = (rep as usize - 1) % plan.tiers.len();
            // Rotate so no request size always runs first.
            for &(inp, out) in plan.tiers[shift..].iter().chain(&plan.tiers[..shift]) {
                let prompt = &prompts.iter().find(|p| p.0 == inp).expect("prompt built").1;
                let mut r = client::judge(ask(port, prompt, out, Some(0), origin), inp, out);
                r.tier = Some(format!("{inp}/{out}"));
                r.rep = Some(rep);
                eprintln!("  {tag} round {rep} {inp}/{out}: {}", r.output_token_throughput_per_user.filter(|_| r.ok).map_or(r.failure.clone().unwrap_or_default(), |t| format!("{t:.1} tokens/s")));
                mine.push(r);
            }
        }
        let mut single = Map::new();
        for &(inp, out) in &plan.tiers {
            let tier = format!("{inp}/{out}");
            let rows: Vec<&Record> = mine.iter().filter(|r| r.tier.as_deref() == Some(&tier)).collect();
            single.insert(tier, serde_json::to_value(metrics::aggregate(&rows))?);
        }
        cell["single"] = Value::Object(single);
        records.extend(mine);
        drop(server);

        let mut levels = Map::new();
        if concurrency {
            let (inp, out) = CONCURRENCY_REQUEST;
            for &level in &plan.levels {
                let params = ServerParams { slots: level, slot_context: 4096, ..Default::default() };
                let level_id = registry::identity(gpu, backend, model_id, &params)?;
                let mut entry = json!({"digest": registry::digest(&level_id), "status": "complete"});
                let run = (|| -> Result<Vec<Record>> {
                    let (server, _) = start(ctx, &format!("{tag}-c{level}"), &params)?;
                    let prompt = exact_prompt(server.port, inp, template_overhead(server.port)?, 0)?;
                    let port = server.port;
                    Ok(load::closed_loop(|_, origin| client::judge(ask(port, &prompt, out, None, origin), inp, out), level, plan.level_duration, plan.level_warmup))
                })();
                match run {
                    Ok(rows) => {
                        let refs: Vec<&Record> = rows.iter().collect();
                        let agg = metrics::aggregate(&refs);
                        eprintln!("  {tag} {level} client(s): {:.1} tokens/s in total", agg.output_token_throughput.unwrap_or(0.0));
                        entry["aggregate"] = serde_json::to_value(&agg)?;
                        entry["interactive_good_fraction"] = json!(metrics::good_fraction(&refs, &metrics::INTERACTIVE));
                        records.extend(rows.into_iter().map(|mut r| {
                            r.tier = Some(format!("{inp}/{out}"));
                            r
                        }));
                        levels.insert(level.to_string(), entry);
                    }
                    Err(e) => {
                        // More clients need more memory, so the scan stops at the first failure.
                        let kind = e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind);
                        entry["status"] = json!("failed");
                        entry["failure"] = json!(kind);
                        entry["detail"] = json!(e.to_string());
                        levels.insert(level.to_string(), entry);
                        break;
                    }
                }
            }
        }
        cell["concurrency"] = Value::Object(levels);
        Ok(())
    })();
    cell["memory"] = sensors::extremes(&recorder.finish());
    match outcome {
        Ok(()) => cell["status"] = json!("complete"),
        Err(e) => {
            cell["status"] = json!("failed");
            cell["failure"] = json!(e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind));
            cell["detail"] = json!(e.to_string());
        }
    }
    Ok(cell)
}

fn tag_of(model: &str, backend: &str) -> String {
    format!("{model}-{backend}")
}

fn utc_now() -> String {
    std::process::Command::new("date").args(["-u", "+%Y-%m-%dT%H:%M:%SZ"]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

fn vram_gib(probe: &Value) -> Option<f64> {
    probe["gpus"][0]["vram_total_bytes"].as_f64().map(|b| b / (1u64 << 30) as f64)
}

fn staged(id: &str, model: &registry::Model, search: &[PathBuf]) -> bool {
    model.files.iter().all(|f| {
        let rel = f.path.clone().unwrap_or_default();
        let base = Path::new(&rel).file_name().map(PathBuf::from).unwrap_or_default();
        std::iter::once(engine::home().join("models").join(id).join(&rel)).chain(search.iter().flat_map(|s| [s.join(&rel), s.join(&base)])).any(|p| p.is_file())
    })
}

/// The small model always runs. A larger one joins only if it is already on disk and fits.
fn default_models(probe: &Value, search: &[PathBuf]) -> Vec<String> {
    let mut out = vec!["qwen3-8b-q4".to_string()];
    let limit = vram_gib(probe).unwrap_or(0.0) * 0.8;
    for id in ["qwen4-35b-a3b-q4", "qwen3-32b-q4"] {
        if let Ok(m) = registry::model(id) {
            if m.weights_gib() <= limit && staged(id, &m, search) {
                out.push(id.to_string());
                break;
            }
        }
    }
    out
}

fn run(a: RunArgs) -> Result<()> {
    let probe = sysinfo::probe();
    if probe["gpus"].as_array().map_or(true, |g| g.is_empty()) {
        bail!("no AMD GPU found under /sys/class/drm; this tool runs on Linux with the amdgpu driver");
    }
    let gpu = sysinfo::gpu_label(&probe);
    let plan = a.preset.plan();
    let embed_wanted = a.tests.iter().any(|t| t == "embed");
    if a.embed_only && !embed_wanted {
        bail!("--embed-only needs --tests embed");
    }
    let embed_models = if embed_wanted { embed::resolve_models(&a.embed_models)? } else { Vec::new() };
    let models = if a.embed_only {
        Vec::new()
    } else if a.models.is_empty() {
        default_models(&probe, &a.search)
    } else {
        registry::expand_models(&a.models)
    };
    for m in &models {
        if registry::model(m)?.is_embedding() {
            bail!("{m} is an embedding model; run it with --tests embed --embed-models {m}");
        }
    }
    let run_id = format!("{}-{:04x}", utc_now().replace([':', '-'], ""), std::process::id() & 0xffff);
    let out = a.out.clone().unwrap_or_else(|| engine::home().join("runs").join(&run_id));
    fs::create_dir_all(out.join("logs"))?;
    eprintln!("{gpu}\nModels: {}\nBackends: {}\nOutput: {}", models.join(", "), a.backends.join(", "), out.display());

    let _locks = engine::exclusive(&a.lock)?;
    let eng = registry::engine();
    let mut cells: Vec<Value> = Vec::new();
    let mut records: Vec<Record> = Vec::new();
    for model_id in &models {
        for backend in &a.backends {
            eprintln!("\n{model_id} on {backend}");
            let before = records.len();
            let prepared = (|| -> Result<Value> {
                let build = eng.builds.get(backend).with_context(|| format!("unknown backend {backend}"))?;
                let exe = engine::engine_binary(&eng, build, &a.search, a.offline)?;
                let mut rocm = engine::rocm_runtime(a.rocm_runtime.as_deref(), &a.search);
                if rocm.is_none() && backend == "rocm" && a.rocm_runtime.is_none() {
                    rocm = Some(runtime::fetch_rocm(&probe, &a.search, a.offline)?);
                }
                let env = engine::runtime_env(&exe, backend, rocm.as_deref())?;
                let device = engine::choose_device(&engine::list_devices(&exe, &env)?, &build.device_prefix)?;
                let weights = engine::model_files(model_id, &registry::model(model_id)?, &a.search, a.offline)?;
                let ctx = Ctx { exe: &exe, env: &env, device: &device, weights: &weights, logs: &out.join("logs") };
                let first = records.len();
                let measured = measure(&ctx, &plan, &gpu, backend, model_id, !a.no_concurrency, &mut records);
                for r in &mut records[first..] {
                    r.cell = Some(format!("{model_id}/{backend}"));
                }
                let mut cell = measured?;
                if cell["status"] == "complete" {
                    let wanted = |t: &str| a.tests.iter().any(|x| x == t) || a.preset == Preset::Standard;
                    // Each extra test reports its own failure and never invalidates the cell.
                    let mut extra = |name: &str, result: Result<Value>| {
                        cell[name] = result.unwrap_or_else(|e| json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string()}));
                    };
                    if wanted("llamabench") {
                        extra("llamabench", workloads::llamabench(&ctx, &tag_of(model_id, backend)));
                    }
                    if wanted("context") {
                        extra("context", workloads::context(&ctx, &tag_of(model_id, backend), a.max_context, &mut records));
                    }
                    if a.tests.iter().any(|t| t == "quality") {
                        extra("quality", quality::run(&ctx, &tag_of(model_id, backend)));
                    }
                    if wanted("sustained") {
                        let secs = if a.preset == Preset::Quick { 180 } else { 600 };
                        extra("sustained", workloads::sustained(&ctx, &tag_of(model_id, backend), Duration::from_secs(secs)));
                    }
                    // Opt-in only: neither joins the standard preset until checked on hardware.
                    if a.tests.iter().any(|t| t == "conversation") {
                        extra("conversation", conversation::conversation(&ctx, &tag_of(model_id, backend), &mut records));
                    }
                }
                if a.tests.iter().any(|t| t == "openloop") && cell["status"] == "complete" {
                    let lengths = if a.preset == Preset::Quick { 24.0 } else { 60.0 };
                    cell["openloop"] = openloop::openloop(&ctx, &tag_of(model_id, backend), &cell, lengths, &mut records)
                        .unwrap_or_else(|e| json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string()}));
                }
                Ok(cell)
            })();
            let mut cell = prepared.unwrap_or_else(|e| {
                // A cell that cannot run is a result. It is never replaced by another backend.
                eprintln!("  not measured: {e}");
                json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string(), "single": {}, "concurrency": {}, "evidence": {}})
            });
            cell["model"] = json!(model_id);
            cell["model_info"] = quant::describe(model_id);
            cell["backend"] = json!(backend);
            cell["request_records"] = json!([before, records.len()]);
            cells.push(cell);
        }
    }
    let embeddings = if embed_wanted {
        let plan = if a.preset == Preset::Quick { embed::Plan::quick() } else { embed::Plan::standard() };
        embed::run(&embed::Block { models: &embed_models, backends: &a.backends, search: &a.search, rocm_runtime: a.rocm_runtime.as_deref(), offline: a.offline, gpu: &gpu, logs: &out.join("logs"), plan })
    } else {
        Vec::new()
    };
    let mut doc = json!({
        "schema": "radeon-bench/result/1",
        "run_id": run_id,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "preset": a.preset.name(),
        "started_utc": utc_now(),
        "engine_tag": eng.source_tag,
        "gpu_label": gpu,
        "cells": cells,
        "energy": {"status": "untested", "reason": "no outlet power meter"},
        "probe": probe,
    });
    if embed_wanted {
        doc["embedding_backend_agreement"] = embed::agreement(&embeddings);
        doc["embeddings"] = json!(embeddings);
    }
    let mut f = fs::File::create(out.join("requests.jsonl"))?;
    for r in &records {
        writeln!(f, "{}", serde_json::to_string(r)?)?;
    }
    fs::write(out.join("result.json"), serde_json::to_string_pretty(&doc)?)?;
    fs::write(out.join("report.html"), report::render(&doc))?;
    eprintln!("\nReport: {}", out.join("report.html").display());
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Cmd::Probe => println!("{}", serde_json::to_string_pretty(&sysinfo::probe())?),
        Cmd::Models => {
            let probe = sysinfo::probe();
            let vram = vram_gib(&probe);
            for (id, m) in registry::models() {
                let fit = match vram {
                    Some(v) if m.weights_gib() > v => "too large",
                    Some(v) if m.weights_gib() > 0.8 * v => "tight",
                    Some(_) => "fits",
                    None => "unknown",
                };
                println!("{id:28} {:6.1} GiB  {:10}  {fit:9}  {}", m.weights_gib(), m.quantization, m.role);
            }
        }
        Cmd::Run(a) => run(a)?,
        Cmd::Report { folder } => {
            let doc: Value = serde_json::from_str(&fs::read_to_string(folder.join("result.json"))?)?;
            fs::write(folder.join("report.html"), report::render(&doc))?;
            println!("{}", folder.join("report.html").display());
        }
        Cmd::Submit { folder } => {
            let file = arena::prepare(&folder)?;
            let name = file.file_name().unwrap_or_default().to_string_lossy().to_string();
            println!("{}", file.display());
            eprintln!("\nChecked. Nothing was uploaded. It holds the machine model, BIOS, kernel and driver versions and the");
            eprintln!("measurements; no host name, serial number or user name. Read it before sending if you like.\n");
            eprintln!("To add it to the arena, open a pull request against the arena-data branch that adds");
            eprintln!("  submissions/{name}");
            eprintln!("Keep the file name. In a browser:");
            eprintln!("  {ARENA_REPO}/upload/arena-data/submissions");
            eprintln!("\nOptional, to have the result marked reproducible: also add the per-request records as");
            eprintln!("  submissions/{}   (a copy of {})", arena::records_name(&name), folder.join("requests.jsonl").display());
        }
        Cmd::Arena { submissions, site, strict } => {
            let (accepted, rejected) = arena::build(&submissions, &site)?;
            for r in &rejected {
                eprintln!("rejected {r}");
            }
            println!("{accepted} run(s) published to {}", site.join("index.html").display());
            if strict && !rejected.is_empty() {
                bail!("{} submission(s) rejected", rejected.len());
            }
        }
    }
    Ok(())
}
