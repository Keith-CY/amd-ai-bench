//! amd-ai-bench: local AI benchmark for AMD Radeon and Ryzen AI systems on Linux.

mod arena;
mod client;
mod compare;
mod conversation;
mod custom;
mod discover;
mod embed;
mod image;
mod endpoint;
mod engine;
mod estimate;
mod gguf;
mod load;
mod loom;
mod metrics;
mod openloop;
mod pair;
mod replay;
mod planner;
mod plot;
mod quant;
mod quality;
mod registry;
mod report;
mod runtime;
mod score;
mod screens;
mod sensors;
mod sysinfo;
mod ui;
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

const ARENA_REPO: &str = "https://github.com/Keith-CY/amd-ai-bench";

#[derive(Parser)]
#[command(name = "aab", version, about = "Local AI benchmark for AMD Radeon and Ryzen AI systems on Linux. An independent project, not made, endorsed or supported by AMD")]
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
    /// Look for inference servers already running on this machine, on the usual ports
    Engines,
    /// Benchmark and write an HTML report
    Run(RunArgs),
    /// Preview the live dashboard with made-up numbers; needs no GPU
    Demo {
        #[arg(long, default_value = "panel")]
        theme: String,
        #[arg(long, default_value_t = 20)]
        seconds: u64,
    },
    /// One line about the run in progress on this machine
    Status,
    /// Follow the run in progress from another terminal, read-only
    Watch,
    /// Show only the GPU counters, with no benchmark
    Top,
    /// Rebuild report.html from a finished run folder
    Report { folder: PathBuf },
    /// Show the summary page of a finished run again, and rewrite its card.svg and table.md
    Summary { folder: PathBuf },
    /// Compare two finished runs, before and after a change: what clearly changed
    Compare {
        before: PathBuf,
        after: PathBuf,
        /// Smallest change that is called one, in percent
        #[arg(long, default_value_t = compare::FLOOR * 100.0)]
        floor: f64,
    },
    /// Two servers you started on this machine, for example one on the GPU and one on the NPU:
    /// each alone, each beside a memory load, and both at once
    Pair {
        /// Address of the first server, for example http://localhost:18080/v1
        first: String,
        /// Address of the second server
        second: String,
        /// Names for the two, comma separated
        #[arg(long, value_delimiter = ',', default_value = "first,second")]
        names: Vec<String>,
        /// Model on the first and on the second server, comma separated. Default: the one each has loaded
        #[arg(long, value_delimiter = ',')]
        models: Vec<String>,
        /// Sizes of the memory load, in threads, comma separated; 0 for none
        #[arg(long, value_delimiter = ',', default_value = "1,2,4")]
        memory_load: Vec<u32>,
        /// Tokens in each request's prompt
        #[arg(long, default_value_t = pair::INPUT)]
        input: u64,
        /// Requests per point
        #[arg(long, default_value_t = 3)]
        reps: u32,
        /// Extra lock file shared with other GPU jobs; repeatable
        #[arg(long)]
        lock: Vec<PathBuf>,
        /// Where to write pair.json and pair.md. Default: a new folder under the runs folder
        #[arg(long)]
        out: Option<PathBuf>,
    },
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
    /// Live dashboard: auto shows it when this is a terminal of at least 80 by 22, on forces it, off prints lines
    #[arg(long, default_value = "auto")]
    ui: String,
    /// Dashboard look: panel, quiet or score. Press t while running to switch
    #[arg(long, default_value = "panel")]
    theme: String,
    /// Do not show the text the model is writing
    #[arg(long)]
    no_live_text: bool,
    /// Start at once: skip the page that shows the plan and lets you change it
    #[arg(long)]
    yes: bool,
    /// Also measure the model a local server is hosting, after the built-in engines; repeatable
    #[arg(long)]
    also_endpoint: Vec<String>,
    #[arg(skip)]
    chosen_on_page: bool,
    /// Model ids from `models`, comma separated. `quant` stands for the two precisions of the
    /// same model, compared side by side in the report. Default: chosen for this GPU
    #[arg(long, value_delimiter = ',')]
    models: Vec<String>,
    /// Your own model for the built-in engine; repeatable. A .gguf file (the first part of a
    /// split model), hf:<owner>/<repo>:<QUANT> or hf:<owner>/<repo>/<file.gguf>. The result
    /// records its file name, size and SHA-256, never its folder
    #[arg(long, value_name = "SPEC")]
    model: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "rocm,vulkan")]
    backends: Vec<String>,
    /// Your own llama.cpp build instead of the pinned one: a folder that holds llama-server and,
    /// for the engine's own benchmark, llama-bench. Needs --engine-backend
    #[arg(long, value_name = "DIR")]
    engine_dir: Option<PathBuf>,
    /// With --engine-dir: how that build reaches the hardware. Its results are filed under
    /// llamacpp-b<build>-<this>, apart from the pinned backends
    #[arg(long, value_parser = ["vulkan", "rocm", "cpu"])]
    engine_backend: Option<String>,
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
    /// Put the tensors whose name matches this pattern on the GPU, by llama.cpp's --override-tensor,
    /// e.g. per_layer_token_embd for the n-gram table that Qwen4-Exp models otherwise keep in system
    /// memory. The model must have a tensor that matches. Results are filed apart from the fixed
    /// configuration, and the arena ranks them in its fastest reachable column
    #[arg(long, value_name = "PATTERN")]
    tensors_on_gpu: Option<String>,
    /// Draft tokens with this multi-token prediction head, by llama.cpp's --spec-type draft-mtp: a
    /// GGUF file with only the model's MTP layers, such as the mtp-*.gguf published beside a model.
    /// The cell records the file's name, size and checksum and how many drafted tokens were kept.
    /// Results are filed apart from the fixed configuration, and the arena ranks them in its fastest
    /// reachable column
    #[arg(long, value_name = "FILE")]
    draft_mtp: Option<PathBuf>,
    /// Extra tests, comma separated: context (long inputs, sent a first time and again), sustained (ten-minute
    /// soak), llamabench (the engine's own benchmark), openloop (requests arriving at fixed
    /// rates), conversation (one growing chat with the prefix cache). The standard preset runs
    /// the first three; the others run only when named: embed (embedding models, see
    /// --embed-models), quality (150 graded questions, to compare answers across backends) and
    /// sweep (the engine's benchmark at several thread counts and batch sizes, and on the CPU alone),
    /// image (image generation with stable-diffusion.cpp, see --image-only);
    /// shapes (with --endpoint: the concurrency levels again with a short prompt, and with a long
    /// prompt whose start is the same every time, in the user message and as the system message,
    /// next to the usual new long prompt)
    #[arg(long, value_delimiter = ',')]
    tests: Vec<String>,
    /// Embedding model ids for `--tests embed`, comma separated. Default: every embedding model
    #[arg(long, value_delimiter = ',')]
    embed_models: Vec<String>,
    /// With `--tests embed`: skip the chat models and measure embeddings only
    #[arg(long)]
    embed_only: bool,
    /// With `--tests image`: skip the chat models and measure image generation only
    #[arg(long)]
    image_only: bool,
    /// Largest input for the context test, in tokens
    #[arg(long, default_value_t = 32768)]
    max_context: u64,
    /// Output folder. Default: a new folder under ~/amd-ai-bench/runs
    #[arg(long)]
    out: Option<PathBuf>,
    /// For `--tests openloop`: how requests are spaced. poisson (random gaps, the default),
    /// constant (evenly spaced) or ramp (climbs from nothing to twice the rate)
    #[arg(long, value_parser = openloop::Arrival::parse, default_value = "poisson")]
    arrival: openloop::Arrival,
    /// For `--tests openloop`: replay your own arrival times instead of the rate ladder. A text
    /// file with one number of seconds per line
    #[arg(long, value_name = "FILE")]
    trace: Option<PathBuf>,
    /// Replay your own requests: a file with one chat-completions request body per line, as your
    /// application sent it. They are sent unchanged and timed. Only sizes, times and a checksum
    /// of each reply are kept; the requests and replies are not stored or shown
    #[arg(long, value_name = "FILE")]
    replay: Option<PathBuf>,
    /// With --replay: a short name for the request file, kept in the result. The file's own
    /// name and place are never recorded
    #[arg(long, value_name = "NAME", value_parser = replay::valid_name)]
    replay_name: Option<String>,
    /// With --replay: how many requests to send at a time, one pass over the file for each
    #[arg(long, value_name = "N,N", default_value = "1,4")]
    replay_concurrency: String,
    /// With --replay: seconds to pause between requests, one pass for each
    #[arg(long, value_name = "S,S", default_value = "0")]
    replay_gap: String,
    /// With --replay: use only the first so many requests of the file
    #[arg(long, value_name = "N")]
    replay_limit: Option<usize>,
    /// What counts as fast enough, in seconds: first token, gap between tokens, whole request.
    /// Default 3,0.08,25
    #[arg(long, value_parser = metrics::parse_slo, value_name = "A,B,C")]
    standard: Option<metrics::Slo>,
    /// Measure a server you already started instead of the built-in engine: any model on any
    /// engine that speaks the OpenAI protocol on this machine, for example
    /// http://localhost:11434/v1 (Ollama), :1234/v1 (LM Studio) or :8000/v1 (vLLM)
    #[arg(long, value_name = "URL")]
    endpoint: Option<String>,
    /// With --endpoint: the model to ask for. Needed when the server lists more than one
    #[arg(long, value_name = "NAME")]
    endpoint_model: Option<String>,
    /// With --endpoint: the engine name to show, when the tool cannot tell which engine it is
    #[arg(long, value_name = "NAME")]
    endpoint_name: Option<String>,
    /// With --endpoint: how that server reaches the hardware, when you know it: rocm, vulkan,
    /// cpu, npu, or native for an engine with its own AMD driver. It is added to the backend
    /// name, e.g. ollama-rocm
    #[arg(long, value_parser = ["rocm", "vulkan", "cpu", "npu", "native"])]
    endpoint_channel: Option<String>,
    /// Start AMD's Loom server on this model package (a folder loom-fetch installed) and measure
    /// it like --endpoint. The result also records the Loom release, the package's checksums and
    /// the server options
    #[arg(long, value_name = "DIR")]
    loom: Option<PathBuf>,
    /// With --loom: the loom-serve to start. Default: loom-serve on the PATH, else the newest in an
    /// engines/loom-* folder of the tool's home
    #[arg(long, value_name = "FILE")]
    loom_serve: Option<PathBuf>,
    /// With --loom: one more option for loom-serve, as it takes it, for example
    /// --loom-arg=--wait_mode=blocking or --loom-arg=--memory_bytes=83000000000; repeatable.
    /// Without a --device the server runs on the AMD GPU (--device=amdgpu)
    #[arg(long, value_name = "OPTION", allow_hyphen_values = true)]
    loom_arg: Vec<String>,
    /// With --loom: draft at most this many tokens after each one, in place of the model card's own
    /// setting; 0 drafts nothing. The tool starts the server on a deployment document that refers to
    /// the package's card
    #[arg(long, value_name = "N", requires = "loom")]
    loom_draft_depth: Option<u32>,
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
    /// `--tensors-on-gpu`, given to every server and benchmark of the cell.
    tensors_on_gpu: Option<&'a str>,
    /// `--draft-mtp`, given to every server of the cell.
    draft: Option<&'a registry::Draft>,
    /// The ROCm distribution the engine loads, for a ROCm build.
    rocm: Option<&'a Path>,
}

/// The identity of a server of this cell: the pinned files, its settings, and a ROCm
/// distribution other than the pinned one.
fn identify(ctx: &Ctx, gpu: &str, backend: &str, model_id: &str, params: &ServerParams) -> Result<registry::Identity> {
    let mut id = registry::identity(gpu, backend, model_id, params)?;
    id.rocm_runtime = engine::rocm_identity(ctx.rocm);
    Ok(id)
}

/// The settings a server of this cell runs with: drafting, when asked for, is part of them.
fn drafting(ctx: &Ctx, params: ServerParams) -> ServerParams {
    match ctx.draft {
        Some(d) => ServerParams { speculation: "draft-mtp".into(), draft: Some(d.clone()), ..params },
        None => params,
    }
}

fn start(ctx: &Ctx, tag: &str, params: &ServerParams) -> Result<(engine::Server, engine::Evidence)> {
    let port = engine::free_port()?;
    let params = drafting(ctx, ServerParams { tensors_on_gpu: ctx.tensors_on_gpu.map(String::from), ..params.clone() });
    let args = registry::server_args(ctx.weights, ctx.device, port, &params)?;
    let server = engine::launch(ctx.exe, &args, ctx.env, &ctx.logs.join(format!("{tag}.log")), port, Duration::from_secs(900))?;
    let mut proof = engine::evidence(&server.log_text(), ctx.device);
    // A build that runs on the CPU was asked to keep every layer there; that is no fallback.
    if ctx.device == "none" && proof.verdict != "out_of_memory" {
        proof.verdict = "cpu_only".into();
    }
    match proof.verdict.as_str() {
        "unexpected_fallback" => engine::fail("unexpected_fallback", "the model is not fully on the GPU"),
        "out_of_memory" => engine::fail("out_of_memory", "the engine reported an allocation failure"),
        _ => Ok((server, proof)),
    }
}

/// Measure one model on one backend. Returns the cell document and its request records.
fn measure(ctx: &Ctx, plan: &Plan, gpu: &str, backend: &str, model_id: &str, concurrency: bool, records: &mut Vec<Record>) -> Result<Value> {
    let tag = format!("{model_id}-{backend}");
    let base = drafting(ctx, ServerParams { tensors_on_gpu: ctx.tensors_on_gpu.map(String::from), ..Default::default() });
    let id = identify(ctx, gpu, backend, model_id, &base)?;
    let mut cell = json!({"digest": registry::digest(&id), "identity": id});
    if let Some(dir) = ctx.rocm {
        cell["rocm_runtime"] = engine::rocm_facts(dir);
    }
    let recorder = sensors::record(sensors::INTERVAL);
    let recording = Instant::now();
    let mut track = sensors::Track::default();
    let outcome = (|| -> Result<()> {
        ui::step("load");
        let loading = recording.elapsed().as_secs_f64();
        let (server, proof) = start(ctx, &tag, &base)?;
        track.span("load", vec![(loading, recording.elapsed().as_secs_f64())]);
        ui::result(&format!("{:.0} s", server.startup_seconds), true);
        ui::engine(engine_facts(&proof));
        ui::step("speed");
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
        let began = recording.elapsed().as_secs_f64();
        let mut mine: Vec<Record> = Vec::new();
        for rep in 1..=plan.reps {
            let shift = (rep as usize - 1) % plan.tiers.len();
            // Rotate so no request size always runs first.
            for &(inp, out) in plan.tiers[shift..].iter().chain(&plan.tiers[..shift]) {
                let prompt = &prompts.iter().find(|p| p.0 == inp).expect("prompt built").1;
                let mut r = client::judge(ask(port, prompt, out, Some(0), origin), inp, out);
                r.tier = Some(format!("{inp}/{out}"));
                r.rep = Some(rep);
                say!("  {tag} round {rep} {inp}/{out}: {}", r.output_token_throughput_per_user.filter(|_| r.ok).map_or(r.failure.clone().unwrap_or_default(), |t| format!("{t:.1} tokens/s")));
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
        endpoint::note_drafts(&mut cell, &mine.iter().filter(|r| r.ok).collect::<Vec<_>>());
        ui::result(&cell["single"]["2048/256"]["output_token_throughput_per_user"]["median"].as_f64().map_or(String::new(), |t| format!("{t:.1}")), true);
        track.single(&mine, began, recording.elapsed().as_secs_f64());
        records.extend(mine);
        drop(server);

        let mut levels = Map::new();
        if concurrency {
            let (inp, out) = CONCURRENCY_REQUEST;
            ui::step("several users");
            ui::parts(plan.levels.len());
            let mut best = 0f64;
            for &level in &plan.levels {
                let row = format!("{level} user{}", if level == 1 { "" } else { "s" });
                ui::sub(&row, "");
                let params = ServerParams { slots: level, slot_context: 4096, ..Default::default() };
                let level_id = identify(ctx, gpu, backend, model_id, &drafting(ctx, params.clone()))?;
                let mut entry = json!({"digest": registry::digest(&level_id), "status": "complete"});
                let run = (|| -> Result<(load::Level, f64)> {
                    let (server, _) = start(ctx, &format!("{tag}-c{level}"), &params)?;
                    let prompt = exact_prompt(server.port, inp, template_overhead(server.port)?, 0)?;
                    let port = server.port;
                    ui::users(level as usize);
                    ui::timed(plan.level_duration + plan.level_warmup);
                    let began = recording.elapsed().as_secs_f64();
                    Ok((load::closed_loop(|_, origin| client::judge(ask(port, &prompt, out, None, origin), inp, out), level, plan.level_duration, plan.level_warmup), began))
                })();
                match run {
                    Ok((measured, began)) => {
                        track.level(level, began, &measured);
                        let got = measured.entry();
                        let users = level.to_string();
                        say!("  {tag} {level} client(s): {} tokens/s in total{}", load::brief(&users, &got), got["detail"].as_str().map_or(String::new(), |d| format!(" ({d})")));
                        best = best.max(load::total(&users, &got).unwrap_or(0.0));
                        ui::sub(&row, &load::brief(&users, &got));
                        for (k, v) in got.as_object().into_iter().flatten() {
                            entry[k] = v.clone();
                        }
                        records.extend(measured.rows.into_iter().map(|mut r| {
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
                        ui::sub(&row, "failed");
                        break;
                    }
                }
            }
            ui::users(1);
            ui::result(&format!("{best:.1}"), true);
        }
        cell["concurrency"] = Value::Object(levels);
        Ok(())
    })();
    let samples = recorder.finish();
    track.write(&mut cell, &samples);
    sensors::save(&samples, &ctx.logs.join(format!("{tag}-sensors.jsonl")));
    cell["score"] = json!(score::cell(&cell));
    if let Some(why) = score::note(&cell) {
        cell["score_note"] = json!(why);
    }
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

/// What the engine log proved, for the dashboard.
fn engine_facts(p: &engine::Evidence) -> Vec<(u8, String)> {
    let mut out = Vec::new();
    if let (Some(on), Some(total)) = (p.layers_on_gpu, p.layers_total) {
        out.push((if on == total { 0 } else { 2 }, format!("{on} of {total} layers on the GPU")));
    }
    if let (Some(slots), Some(ctx)) = (p.slots, p.slot_context) {
        out.push((0, format!("{ctx}-token window, {slots} slot{}", if slots == 1 { "" } else { "s" })));
    }
    if p.feature_on_cpu {
        out.push((1, "one feature ran on the CPU".into()));
    }
    if p.feature_disabled {
        out.push((1, "one feature was turned off".into()));
    }
    for (k, v) in p.compute_buffer_mib.iter().filter(|(_, v)| **v >= 1024.0) {
        out.push((1, format!("{:.1} GiB scratch on {k}", v / 1024.0)));
    }
    out.push((if p.verdict.contains("caveat") { 1 } else { 0 }, p.verdict.replace('_', " ")));
    out
}

/// The tensors of the model that `--tensors-on-gpu` matches, as stored with the cell: how many,
/// their size and up to eight names. A pattern that matches nothing is refused before loading.
fn tensors_on_gpu(pattern: &str, weights: &Path) -> Result<Value> {
    let re = regex::Regex::new(pattern)?;
    let all = gguf::tensors(weights)?;
    let matched: Vec<&gguf::Tensor> = all.iter().filter(|t| re.is_match(&t.name)).collect();
    if matched.is_empty() {
        return engine::fail("unsupported", format!("--tensors-on-gpu {pattern}: no tensor of this model matches"));
    }
    let mib = matched.iter().map(|t| t.bytes).sum::<u64>() as f64 / (1u64 << 20) as f64;
    say!("  On the GPU by request: {} tensor{}, {:.0} MiB ({}{})", matched.len(), if matched.len() == 1 { "" } else { "s" }, mib, matched.iter().take(3).map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "), if matched.len() > 3 { ", ..." } else { "" });
    Ok(json!({"pattern": pattern, "tensors": matched.len(), "mib": (mib * 10.0).round() / 10.0, "names": matched.iter().take(8).map(|t| &t.name).collect::<Vec<_>>()}))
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

/// What the machine uses before anything is measured; the energy figures also give the share
/// above it.
fn at_rest() -> Value {
    say!("Reading the machine at rest for {} s", sensors::IDLE.as_secs());
    let idle = sensors::idle(sensors::IDLE);
    if let Some(w) = idle["mean_power_w"].as_f64() {
        say!("  At rest: {w:.1} W package power");
    }
    idle
}

/// Write the result, the request records and the report of a finished run.
fn finish(out: &Path, doc: &Value, records: &[Record]) -> Result<()> {
    let mut f = fs::File::create(out.join("requests.jsonl"))?;
    for r in records {
        writeln!(f, "{}", serde_json::to_string(r)?)?;
    }
    fs::write(out.join("result.json"), serde_json::to_string_pretty(doc)?)?;
    fs::write(out.join("report.html"), report::render(doc))?;
    let with_site = std::env::var_os("AMD_AI_BENCH_CARD_NO_URL").is_none();
    screens::write_files(doc, out, with_site)?;
    say!("\nReport: {}", out.join("report.html").display());
    say!("Card:   {}", out.join("card.svg").display());
    screens::show_summary(doc, out, with_site);
    ui::finish();
    Ok(())
}

/// Measure a server the user started. One cell: the model it hosts, on the engine it is.
fn run_endpoint(a: &RunArgs, url: &str, probe: Value, gpu: String) -> Result<()> {
    if !a.models.is_empty() || a.embed_only || a.image_only {
        bail!("--endpoint measures the model the server is hosting; pick it with --endpoint-model, not --models");
    }
    if !a.model.is_empty() || a.engine_dir.is_some() || a.engine_backend.is_some() || a.tensors_on_gpu.is_some() {
        bail!("--model, --engine-dir and --tensors-on-gpu are for the built-in runner; --endpoint measures a server that is already running");
    }
    let mut target = endpoint::discover(url, a.endpoint_model.as_deref(), a.endpoint_name.as_deref())?;
    if let Some(c) = a.endpoint_channel.as_deref().filter(|c| !target.engine.ends_with(&format!("-{c}"))) {
        target.engine = format!("{}-{c}", target.engine);
    }
    let run_id = format!("{}-{:04x}", utc_now().replace([':', '-'], ""), std::process::id() & 0xffff);
    let out = a.out.clone().unwrap_or_else(|| engine::home().join("runs").join(&run_id));
    fs::create_dir_all(out.join("logs"))?;
    let _locks = engine::exclusive(&a.lock)?;
    let started = utc_now();
    measure_target(a, &target, probe, gpu, &out, run_id, started, Value::Null)
}

/// Start loom-serve on a package, measure it as one endpoint cell, and stop it.
fn run_loom(a: &RunArgs, dir: &Path, probe: Value, gpu: String) -> Result<()> {
    if a.endpoint.is_some() || !a.also_endpoint.is_empty() {
        bail!("--loom starts its own server; it does not go with --endpoint or --also-endpoint");
    }
    if !a.models.is_empty() || a.embed_only || a.image_only || !a.model.is_empty() || a.engine_dir.is_some() || a.engine_backend.is_some() || a.tensors_on_gpu.is_some() || a.draft_mtp.is_some() {
        bail!("--models, --model, --engine-dir, --tensors-on-gpu and --draft-mtp are for the built-in runner; --loom measures the model in the package");
    }
    // Checked before waiting for the locks.
    loom::package(dir)?;
    loom::devices_file(&loom::options(&a.loom_arg)?)?;
    if let Some(depth) = a.loom_draft_depth {
        loom::deployment("check", Path::new("model.json"), depth)?;
    }
    let exe = loom::find_serve(a.loom_serve.as_deref())?;
    let run_id = format!("{}-{:04x}", utc_now().replace([':', '-'], ""), std::process::id() & 0xffff);
    let out = a.out.clone().unwrap_or_else(|| engine::home().join("runs").join(&run_id));
    fs::create_dir_all(out.join("logs"))?;
    let _locks = engine::exclusive(&a.lock)?;
    let started = utc_now();
    let (_server, target, extra) = loom::start(dir, &exe, &a.loom_arg, a.loom_draft_depth, &out.join("logs"))?;
    measure_target(a, &target, probe, gpu, &out, run_id, started, extra)
}

/// Measure one server as the only cell of a run and write the result. `extra` is added to the
/// cell's evidence: what the tool saw of a server it started.
#[allow(clippy::too_many_arguments)]
fn measure_target(a: &RunArgs, target: &endpoint::Target, probe: Value, gpu: String, out: &Path, run_id: String, started: String, extra: Value) -> Result<()> {
    client::set_profile(target.profile.clone());
    let unsupported: Vec<&String> = a.tests.iter().filter(|t| !["quality", "context", "shapes"].contains(&t.as_str())).collect();
    if !unsupported.is_empty() {
        say!("With --endpoint these tests are not run yet: {}", unsupported.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "));
    }
    say!("{gpu}\nModel: {} on {}{}\nOutput: {}", target.shown(), target.engine, target.version.as_ref().map(|v| format!(" {v}")).unwrap_or_default(), out.display());
    ui::start(&a.ui, ui::Theme::parse(&a.theme).context("--theme is panel, quiet or score")?, !a.no_live_text);
    let idle = at_rest();
    let mut records: Vec<Record> = Vec::new();
    let before = records.len();
    let mut cell = endpoint::measure(target, &a.preset.plan(), &gpu, !a.no_concurrency, a.tests.iter().any(|t| t == "quality"), (a.tests.iter().any(|t| t == "context") || a.preset == Preset::Standard).then_some(a.max_context), a.tests.iter().any(|t| t == "shapes"), &out.join("logs"), &mut records);
    cell["request_records"] = json!([before, records.len()]);
    if let Some(extra) = extra.as_object() {
        for (k, v) in extra.iter().filter(|(_, v)| !v.is_null()) {
            cell["evidence"][k] = v.clone();
        }
    }
    let doc = json!({
        "schema": "radeon-bench/result/1",
        "run_id": run_id,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "method_version": load::METHOD,
        "preset": a.preset.name(),
        "started_utc": started,
        "engine_tag": registry::engine().source_tag,
        "gpu_label": gpu,
        "cells": [cell],
        "idle": idle,
        "power": sensors::power_source(),
        "energy": {"status": "untested", "reason": "no outlet power meter"},
        "probe": probe,
    });
    finish(out, &doc, &records)
}

/// Measure the model a running server hosts, as one more cell of this run.
fn endpoint_cell(a: &RunArgs, url: &str, gpu: &str, out: &Path, index: usize, total: usize, records: &mut Vec<Record>) -> Result<Value> {
    let target = endpoint::discover(url, None, None).or_else(|_| {
        // Several models listed: take the one in memory.
        let found = discover::describe_url(url)?;
        endpoint::discover(url, found.loaded.as_deref(), None)
    })?;
    say!("\n{} on {}", target.shown(), target.engine);
    client::set_profile(target.profile.clone());
    let before = records.len();
    let mut cell = endpoint::measure_as(&target, &a.preset.plan(), gpu, !a.no_concurrency, a.tests.iter().any(|t| t == "quality"), (a.tests.iter().any(|t| t == "context") || a.preset == Preset::Standard).then_some(a.max_context), a.tests.iter().any(|t| t == "shapes"), &out.join("logs"), records, (index, total));
    client::set_profile(client::Profile::default());
    cell["request_records"] = json!([before, records.len()]);
    Ok(cell)
}

fn run(mut a: RunArgs) -> Result<()> {
    let probe = sysinfo::probe();
    if probe["gpus"].as_array().map_or(true, |g| g.is_empty()) {
        bail!("no AMD GPU found under /sys/class/drm; this tool runs on Linux with the amdgpu driver");
    }
    let gpu = sysinfo::gpu_label(&probe);
    if let Some(slo) = a.standard {
        metrics::set_standard(slo);
    }
    let trace = match &a.trace {
        Some(path) => Some(openloop::read_trace(&fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?).map_err(anyhow::Error::msg)?),
        None => None,
    };
    openloop::set_options(openloop::Options { arrival: a.arrival, trace });
    if let Some(path) = &a.replay {
        // Errors name the line that is wrong, never what it says.
        let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let requests = replay::read(&String::from_utf8_lossy(&bytes), a.replay_limit).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let concurrency = replay::parse_list::<u32>(&a.replay_concurrency, "--replay-concurrency").map_err(anyhow::Error::msg)?;
        let gaps = replay::parse_list::<f64>(&a.replay_gap, "--replay-gap").map_err(anyhow::Error::msg)?;
        say!("Replay: {} requests, {} passes. Replies are not stored or shown.", requests.len(), concurrency.len() * gaps.len());
        replay::set_options(replay::Options { requests, sha256: replay::file_sha256(&bytes), concurrency, gaps, name: a.replay_name.clone() });
    }
    if let Some(dir) = a.loom.clone() {
        return run_loom(&a, &dir, probe, gpu);
    }
    if let Some(url) = a.endpoint.clone() {
        return run_endpoint(&a, &url, probe, gpu);
    }
    // The plan page, when there is a terminal to show it on and nothing asked to skip it.
    let theme = ui::Theme::parse(&a.theme).context("--theme is panel, quiet or score")?;
    if !a.yes && !a.embed_only && !a.image_only && a.ui != "off" && ui::start(&a.ui, theme, !a.no_live_text) && ui::interactive() {
        let defaults = default_models(&probe, &a.search);
        if !planner::choose(&mut a, &probe, &gpu, &defaults)? {
            return Ok(());
        }
    }
    let plan = a.preset.plan();
    let embed_wanted = a.tests.iter().any(|t| t == "embed");
    if a.embed_only && !embed_wanted {
        bail!("--embed-only needs --tests embed");
    }
    let embed_models = if embed_wanted { embed::resolve_models(&a.embed_models)? } else { Vec::new() };
    let image_wanted = a.tests.iter().any(|t| t == "image");
    if a.image_only && !image_wanted {
        bail!("--image-only needs --tests image");
    }
    // A build the user brought takes the place of the pinned backends for this run.
    let own_engine = match (&a.engine_dir, &a.engine_backend) {
        (Some(dir), Some(channel)) => Some(engine::describe_dir(dir, channel, engine::rocm_runtime(a.rocm_runtime.as_deref(), &a.search).as_deref())?),
        (Some(_), None) => bail!("--engine-dir needs --engine-backend vulkan, rocm or cpu: the tool cannot tell how your build reaches the hardware"),
        (None, Some(_)) => bail!("--engine-backend goes with --engine-dir"),
        (None, None) => None,
    };
    if let Some(p) = &a.tensors_on_gpu {
        regex::Regex::new(p).with_context(|| format!("--tensors-on-gpu {p} is not a pattern this tool can check"))?;
        if embed_wanted || image_wanted {
            bail!("--tensors-on-gpu applies to the chat tests only");
        }
    }
    let draft = match &a.draft_mtp {
        Some(file) => {
            if embed_wanted || image_wanted {
                bail!("--draft-mtp applies to the chat tests only");
            }
            let size = fs::metadata(file).with_context(|| format!("--draft-mtp {}: no such file", file.display()))?.len();
            let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            say!("Checking the drafting file {name}");
            Some(registry::Draft { name, size, sha256: engine::sha256_file(file)?, path: file.clone() })
        }
        None => None,
    };
    if own_engine.is_some() && (embed_wanted || image_wanted) {
        bail!("--engine-dir runs the chat tests only; embed and image use the pinned builds");
    }
    let backends: Vec<String> = match &own_engine {
        Some(e) => {
            say!("Engine: your llama.cpp {}, filed under {}{}", e.version, e.backend, if e.has_bench { "" } else { " (no llama-bench beside it)" });
            registry::set_user_engine(e.clone());
            vec![e.backend.clone()]
        }
        None => a.backends.clone(),
    };
    let mut own_models: Vec<String> = Vec::new();
    for spec in &a.model {
        let m = custom::register(spec, a.offline, vram_gib(&probe))?;
        say!("Model: {} ({:.1} GiB, {}{})", m.id, m.weights_gib, m.quantization.as_deref().unwrap_or("precision unknown"), m.context_length.map(|c| format!(", trained for {c} tokens")).unwrap_or_default());
        if !own_models.contains(&m.id) {
            own_models.push(m.id);
        }
    }
    let models = if a.embed_only || a.image_only {
        if !own_models.is_empty() {
            bail!("--model is a chat model; it does not go with --embed-only or --image-only");
        }
        Vec::new()
    } else if a.models.is_empty() && own_models.is_empty() && !a.chosen_on_page {
        default_models(&probe, &a.search)
    } else {
        let mut all = registry::expand_models(&a.models);
        all.extend(own_models.into_iter().filter(|m| !a.models.contains(m)));
        all
    };
    for m in &models {
        if registry::model(m)?.is_embedding() {
            bail!("{m} is an embedding model; run it with --tests embed --embed-models {m}");
        }
    }
    let run_id = format!("{}-{:04x}", utc_now().replace([':', '-'], ""), std::process::id() & 0xffff);
    let out = a.out.clone().unwrap_or_else(|| engine::home().join("runs").join(&run_id));
    fs::create_dir_all(out.join("logs"))?;
    say!("{gpu}\nModels: {}\nBackends: {}\nOutput: {}", models.join(", "), backends.join(", "), out.display());
    // How long the chat cells will take, from the plan and from earlier runs where there are any.
    let (mut seconds, mut download) = (0.0, 0.0);
    for m in &models {
        let missing: u64 = registry::model(m).ok().filter(|x| x.user.is_none() && !staged(m, x, &a.search)).map_or(0, |x| x.files.iter().map(|f| f.size).sum());
        for b in &backends {
            let e = estimate::for_cell(a.preset, &a.tests, !a.no_concurrency, a.max_context, m, b, missing)?;
            seconds += e.cell_seconds;
            download = e.download_seconds.max(download);
        }
    }
    if seconds > 0.0 {
        say!("Estimated time: about {:.0} min{}", (seconds / 60.0).ceil(), if download > 0.0 { format!(", after about {:.0} min of downloads", (download / 60.0).ceil()) } else { String::new() });
    }

    let _locks = engine::exclusive(&a.lock)?;
    let started = utc_now();
    ui::start(&a.ui, ui::Theme::parse(&a.theme).context("--theme is panel, quiet or score")?, !a.no_live_text);
    let idle = at_rest();
    let eng = registry::engine();
    let mut cells: Vec<Value> = Vec::new();
    let mut records: Vec<Record> = Vec::new();
    let wanted_std = |t: &str| a.tests.iter().any(|x| x == t) || a.preset == Preset::Standard;
    let has = |t: &str| a.tests.iter().any(|x| x == t);
    // The engine's own benchmark is a second program; a folder the user gave may not hold it.
    let bench = own_engine.as_ref().map_or(true, |e| e.has_bench);
    let mut step_names = vec!["load", "speed"];
    for (on, name) in [(!a.no_concurrency, "several users"), (wanted_std("llamabench") && bench, "engine bench"), (has("sweep") && bench, "settings scan"), (wanted_std("context"), "long input"), (has("quality"), "quality"), (wanted_std("sustained"), "soak"), (has("conversation"), "chat"), (replay::options().is_some(), "replay"), (has("openloop"), "open loop")] {
        if on {
            step_names.push(name);
        }
    }
    let total_cells = models.len() * backends.len() + a.also_endpoint.len();
    let mut cell_index = 0;
    'cells: for model_id in &models {
        for backend in &backends {
            if ui::stop_requested() {
                say!("Stopped before {model_id} on {backend}: q was pressed");
                break 'cells;
            }
            cell_index += 1;
            ui::cell(cell_index, total_cells, model_id, &report::backend_label(backend), &step_names);
            if let Ok(e) = estimate::for_cell(a.preset, &a.tests, !a.no_concurrency, a.max_context, model_id, backend, 0) {
                ui::weights(&e.steps.iter().map(|s| (s.name.clone(), s.seconds)).collect::<Vec<_>>());
            }
            say!("\n{model_id} on {backend}");
            let before = records.len();
            let prepared = (|| -> Result<Value> {
                // `channel` is how the build reaches the hardware; for a pinned build it is the backend.
                let (exe, channel, prefix) = match registry::user_engine(backend) {
                    Some(e) => (e.exe.clone(), e.channel.clone(), engine::device_prefix(&e.channel).to_string()),
                    None => {
                        let build = eng.builds.get(backend).with_context(|| format!("unknown backend {backend}"))?;
                        (engine::engine_binary(&eng, build, &a.search, a.offline)?, backend.clone(), build.device_prefix.clone())
                    }
                };
                let mut rocm = engine::rocm_runtime(a.rocm_runtime.as_deref(), &a.search);
                if rocm.is_none() && channel == "rocm" && a.rocm_runtime.is_none() {
                    rocm = Some(runtime::fetch_rocm(&probe, &a.search, a.offline)?);
                }
                let env = engine::runtime_env(&exe, &channel, rocm.as_deref())?;
                // On the CPU there is no device to pick: the engine is told to use none.
                let device = if channel == "cpu" { "none".to_string() } else { engine::choose_device(&engine::list_devices(&exe, &env)?, &prefix)? };
                let weights = engine::model_files(model_id, &registry::model(model_id)?, &a.search, a.offline)?;
                let moved = match &a.tensors_on_gpu {
                    Some(pattern) => Some(tensors_on_gpu(pattern, &weights)?),
                    None => None,
                };
                let ctx = Ctx { exe: &exe, env: &env, device: &device, weights: &weights, logs: &out.join("logs"), tensors_on_gpu: a.tensors_on_gpu.as_deref(), draft: draft.as_ref(), rocm: rocm.as_deref().filter(|_| channel == "rocm") };
                let first = records.len();
                let measured = measure(&ctx, &plan, &gpu, backend, model_id, !a.no_concurrency, &mut records);
                for r in &mut records[first..] {
                    r.cell = Some(format!("{model_id}/{backend}"));
                }
                let mut cell = measured?;
                if let Some(m) = moved {
                    cell["tensors_on_gpu"] = m;
                }
                if cell["status"] == "complete" {
                    let wanted = |t: &str| a.tests.iter().any(|x| x == t) || a.preset == Preset::Standard;
                    // Each extra test reports its own failure and never invalidates the cell.
                    let mut extra = |name: &str, result: Result<Value>| {
                        ui::result(&result.as_ref().map_or("failed".to_string(), |v| screens::brief(name, v)), result.is_ok());
                        cell[name] = result.unwrap_or_else(|e| json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string()}));
                    };
                    if wanted("llamabench") && bench {
                        ui::step("engine bench");
                        extra("llamabench", workloads::llamabench(&ctx, &tag_of(model_id, backend)));
                    }
                    if a.tests.iter().any(|t| t == "sweep") && bench {
                        ui::step("settings scan");
                        extra("sweep", workloads::sweep(&ctx, &tag_of(model_id, backend)));
                    }
                    if wanted("context") {
                        ui::step("long input");
                        extra("context", workloads::context(&ctx, &tag_of(model_id, backend), a.max_context, &mut records));
                    }
                    if a.tests.iter().any(|t| t == "quality") {
                        ui::step("quality");
                        extra("quality", quality::run(&ctx, &tag_of(model_id, backend)));
                    }
                    if wanted("sustained") {
                        let secs = if a.preset == Preset::Quick { 180 } else { 600 };
                        ui::step("soak");
                        extra("sustained", workloads::sustained(&ctx, &tag_of(model_id, backend), Duration::from_secs(secs)));
                    }
                    // Opt-in only: neither joins the standard preset until checked on hardware.
                    if a.tests.iter().any(|t| t == "conversation") {
                        ui::step("chat");
                        extra("conversation", conversation::conversation(&ctx, &tag_of(model_id, backend), &mut records));
                    }
                    if replay::options().is_some() {
                        ui::step("replay");
                        extra("replay", replay::replay(&ctx, &tag_of(model_id, backend), &mut records));
                    }
                    if !bench {
                        for name in ["llamabench", "sweep"].into_iter().filter(|n| if *n == "sweep" { a.tests.iter().any(|t| t == "sweep") } else { wanted("llamabench") }) {
                            say!("  {name} skipped: the engine folder has no llama-bench");
                            cell[name] = json!({"status": "skipped", "reason": "the engine folder has no llama-bench"});
                        }
                    }
                }
                if a.tests.iter().any(|t| t == "openloop") && cell["status"] == "complete" {
                    let lengths = if a.preset == Preset::Quick { 24.0 } else { 60.0 };
                    ui::step("open loop");
                    cell["openloop"] = openloop::openloop(&ctx, &tag_of(model_id, backend), &cell, lengths, &mut records)
                        .unwrap_or_else(|e| json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string()}));
                }
                Ok(cell)
            })();
            let mut cell = prepared.unwrap_or_else(|e| {
                // A cell that cannot run is a result. It is never replaced by another backend.
                say!("  not measured: {e}");
                json!({"status": "failed", "failure": e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind), "detail": e.to_string(), "single": {}, "concurrency": {}, "evidence": {}})
            });
            cell["model"] = json!(model_id);
            cell["model_info"] = quant::describe(model_id);
            cell["backend"] = json!(backend);
            if let Some(e) = registry::user_engine(backend) {
                // Version and checksum of the user's build. Its folder is not recorded.
                cell["engine_source"] = json!("user");
                cell["engine"] = serde_json::to_value(&e)?;
            }
            // Every request of this cell carries its label, the later tests included.
            for r in &mut records[before..] {
                r.cell.get_or_insert_with(|| format!("{model_id}/{backend}"));
            }
            cell["request_records"] = json!([before, records.len()]);
            cells.push(cell);
        }
    }
    // Servers the user started are measured last. Their model stays in memory during the earlier
    // cells, so it takes graphics memory from them, though no compute while it is idle.
    for url in &a.also_endpoint {
        if ui::stop_requested() {
            break;
        }
        cell_index += 1;
        match endpoint_cell(&a, url, &gpu, &out, cell_index, total_cells, &mut records) {
            Ok(cell) => cells.push(cell),
            Err(e) => say!("  {url} not measured: {e}"),
        }
    }
    let embeddings = if embed_wanted {
        let plan = if a.preset == Preset::Quick { embed::Plan::quick() } else { embed::Plan::standard() };
        embed::run(&embed::Block { models: &embed_models, backends: &backends, search: &a.search, rocm_runtime: a.rocm_runtime.as_deref(), offline: a.offline, gpu: &gpu, logs: &out.join("logs"), plan })
    } else {
        Vec::new()
    };
    let images = if image_wanted {
        let plan = if a.preset == Preset::Quick { image::Plan::quick() } else { image::Plan::standard() };
        image::run(&image::Block { backends: &backends, search: &a.search, rocm_runtime: a.rocm_runtime.as_deref(), offline: a.offline, gpu: &gpu, out: &out, plan })
    } else {
        Vec::new()
    };
    let mut doc = json!({
        "schema": "radeon-bench/result/1",
        "run_id": run_id,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "method_version": load::METHOD,
        "preset": a.preset.name(),
        "started_utc": started,
        "engine_tag": own_engine.as_ref().map_or(eng.source_tag.clone(), |e| format!("llama.cpp {}", e.version)),
        "gpu_label": gpu,
        "cells": cells,
        "idle": idle,
        "power": sensors::power_source(),
        "energy": {"status": "untested", "reason": "no outlet power meter"},
        "probe": probe,
    });
    if embed_wanted {
        doc["embedding_backend_agreement"] = embed::agreement(&embeddings);
        doc["embeddings"] = json!(embeddings);
    }
    if image_wanted {
        doc["image_generation"] = json!(images);
    }
    finish(&out, &doc, &records)
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Cmd::Demo { theme, seconds } => {
            ui::start("on", ui::Theme::parse(&theme).context("--theme is panel, quiet or score")?, true);
            ui::demo(seconds);
            ui::finish();
        }
        Cmd::Status => println!("{}", ui::status_line()),
        Cmd::Watch => ui::watch(),
        Cmd::Top => ui::top(),
        Cmd::Probe => println!("{}", serde_json::to_string_pretty(&sysinfo::probe())?),
        Cmd::Models => {
            let probe = sysinfo::probe();
            let vram = vram_gib(&probe);
            for m in registry::listing(vram) {
                println!("{:28} {:6.1} GiB  {:10}  {:9}  {}", m.id, m.weights_gib, m.quantization, m.fit, m.role);
            }
        }
        Cmd::Engines => {
            // SAFETY: isatty only inspects the file descriptor.
            let dim = unsafe { libc::isatty(1) } == 1;
            for line in discover::lines(&discover::scan(&discover::PORTS), dim) {
                println!("{line}");
            }
        }
        Cmd::Run(a) => {
            let outcome = run(a);
            // Always hand the terminal back, also when the run failed half way.
            ui::finish();
            outcome?
        }
        Cmd::Report { folder } => {
            let doc: Value = serde_json::from_str(&fs::read_to_string(folder.join("result.json")).with_context(|| format!("no result.json in {}", folder.display()))?)?;
            fs::write(folder.join("report.html"), report::render(&doc))?;
            println!("{}", folder.join("report.html").display());
        }
        Cmd::Pair { first, second, names, models, memory_load, input, reps, lock, out } => {
            if names.len() != 2 || names[0] == names[1] {
                bail!("--names takes two different names");
            }
            let a = endpoint::discover(&first, models.first().map(|s| s.as_str()), None)?;
            let b = endpoint::discover(&second, models.get(1).map(|s| s.as_str()), None)?;
            let out = out.unwrap_or_else(|| engine::home().join("runs").join(format!("pair-{}", utc_now().replace([':', '-'], ""))));
            fs::create_dir_all(&out)?;
            let _locks = engine::exclusive(&lock)?;
            println!("{}: {} on {}\n{}: {} on {}", names[0], a.shown(), a.engine, names[1], b.shown(), b.engine);
            let loads: Vec<u32> = memory_load.into_iter().filter(|&k| k > 0).collect();
            let started = utc_now();
            let mut doc = pair::run(&a, &b, (&names[0], &names[1]), &loads, input, reps)?;
            doc["tool"] = json!({"name": env!("CARGO_PKG_NAME"), "version": env!("CARGO_PKG_VERSION")});
            doc["started_utc"] = json!(started);
            fs::write(out.join("pair.json"), serde_json::to_string_pretty(&doc)?)?;
            let table = pair::table(&doc);
            fs::write(out.join("pair.md"), &table)?;
            print!("\n{table}");
            println!("\n{}", out.join("pair.json").display());
        }
        Cmd::Compare { before, after, floor } => {
            let read = |f: &PathBuf| -> Result<Value> { Ok(serde_json::from_str(&fs::read_to_string(f.join("result.json")).with_context(|| format!("no result.json in {}", f.display()))?)?) };
            let (b, a) = (read(&before)?, read(&after)?);
            let lines = compare::lines(&b, &a, floor / 100.0);
            if lines.is_empty() {
                bail!("the two runs share no model on the same backend");
            }
            print!("{}", compare::table(&lines));
            let changes = compare::changes(&b, &a);
            if !changes.is_empty() {
                println!("\nAlso different between the two runs:");
                for c in changes {
                    println!("- {c}");
                }
            }
        }
        Cmd::Summary { folder } => {
            let doc: Value = serde_json::from_str(&fs::read_to_string(folder.join("result.json")).context("no result.json in that folder")?)?;
            let with_site = std::env::var_os("AMD_AI_BENCH_CARD_NO_URL").is_none();
            screens::write_files(&doc, &folder, with_site)?;
            ui::start("auto", ui::Theme::Panel, false);
            screens::show_summary(&doc, &folder, with_site);
            ui::finish();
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
            println!("{accepted} run(s) published to {}", site.join(arena::SECTION).join("index.html").display());
            if strict && !rejected.is_empty() {
                bail!("{} submission(s) rejected", rejected.len());
            }
        }
    }
    Ok(())
}
