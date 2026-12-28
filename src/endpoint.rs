//! Measure a server the user already started: Ollama, LM Studio, vLLM, a self-built llama.cpp,
//! anything that speaks the OpenAI chat-completions protocol on this machine.
//!
//! The tool cannot ask such a server to tokenize, so prompts are sized by two small probe
//! requests and the token count the server reports back. A request counts when its input is
//! within `INPUT_TOLERANCE` of the target and its output is exactly the asked length. Every
//! prompt starts with a different line, so a server that reuses a cached prefix has none to reuse.
//!
//! Only a loopback address is accepted: the result is filed under this machine's hardware, so
//! the model has to run on it.

use crate::client::{self, Profile, Record};
use crate::registry::{SEED, TEMPERATURE};
use crate::{engine, load, metrics, quality, sensors, Plan, CONCURRENCY_REQUEST};
use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{Duration, Instant};

/// How far the input length may be from the target and still count.
pub const INPUT_TOLERANCE: f64 = 0.02;
/// What a cell measured this way carries as its placement verdict: the engine is not ours to inspect.
pub const VERDICT: &str = "external_engine";
const WORDS: [&str; 12] = ["alpha", "bench", "median", "sample", "token", "vector", "result", "record", "window", "buffer", "latency", "queue"];
const TASK: &str = "\n\nIgnore the list above. Write a very long story about a lighthouse keeper and the ships that pass. Keep writing; do not stop and do not summarise.";

#[derive(Clone, Debug)]
pub struct Target {
    pub port: u16,
    pub profile: Profile,
    /// Short engine name shown as the backend: ollama, vllm, lmstudio, llama.cpp, openai-compatible.
    pub engine: String,
    pub version: Option<String>,
    pub model: String,
    /// How the tool started the server, when it did (`--loom`): part of what was measured.
    pub server: Option<Value>,
}

impl Target {
    /// The model's name as it is recorded and shown. Some servers name a model by the path of
    /// its file; only the file's name is kept, so no folder of this machine ends up in a result.
    pub fn shown(&self) -> String {
        let m = self.model.strip_suffix(":latest").unwrap_or(&self.model);
        if m.starts_with('/') || m.starts_with('~') || m.contains('\\') {
            return m.rsplit(['/', '\\']).next().unwrap_or(m).to_string();
        }
        m.to_string()
    }
}

/// Split `http://localhost:11434/v1` into a port and a path prefix. Loopback only.
pub fn parse(url: &str) -> Result<(u16, String)> {
    let rest = url.trim().strip_prefix("http://").with_context(|| format!("{url}: the address must start with http://"))?;
    let (authority, path) = rest.split_once('/').map_or((rest, ""), |(a, p)| (a, p));
    let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
        let (h, p) = v6.split_once(']').context("bad address")?;
        (h, p.strip_prefix(':'))
    } else {
        authority.rsplit_once(':').map_or((authority, None), |(h, p)| (h, Some(p)))
    };
    if !matches!(host, "localhost" | "127.0.0.1" | "::1") {
        bail!("{host}: only a server on this machine can be measured (localhost or 127.0.0.1), because the result is filed under this machine's hardware");
    }
    let port: u16 = port.map_or(Ok(80), str::parse).with_context(|| format!("{url}: bad port"))?;
    let path = path.trim_matches('/');
    Ok((port, if path.is_empty() { "/v1".to_string() } else { format!("/{path}") }))
}

fn get(port: u16, path: &str) -> Option<Value> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();
    agent.get(&format!("http://127.0.0.1:{port}{path}")).call().ok()?.into_json().ok()
}

/// What Ollama says about a loaded model: how much of it sits in graphics memory, the context
/// it was loaded with and the precision of the weights. `None` when the model is not loaded.
pub fn ollama_facts(ps: &Value, model: &str) -> Option<Value> {
    let m = ps["models"].as_array()?.iter().find(|m| m["name"] == model || m["model"] == model || m["name"].as_str().is_some_and(|n| n.strip_suffix(":latest") == Some(model)))?;
    let (size, vram) = (m["size"].as_f64()?, m["size_vram"].as_f64().unwrap_or(0.0));
    Some(json!({
        "loaded_bytes": size,
        "gpu_bytes": vram,
        "gpu_share": (size > 0.0).then(|| (vram / size * 1000.0).round() / 1000.0),
        "context_tokens": m["context_length"].as_u64(),
        "quantization": m["details"]["quantization_level"],
        "parameter_size": m["details"]["parameter_size"],
        "format": m["details"]["format"],
        "runner": m["runner"],
    }))
}

/// Name the engine from the addresses each one is known to answer. A guess the user can override.
fn identify(port: u16, prefix: &str) -> (String, Option<String>) {
    let text = |v: &Value| v.as_str().map(str::to_string);
    if let Some(v) = get(port, "/props").filter(|v| v["default_generation_settings"].is_object() || v["build_info"].is_string()) {
        return ("llama.cpp".into(), text(&v["build_info"]));
    }
    if let Some(v) = get(port, "/api/version").filter(|v| v["version"].is_string()) {
        return ("ollama".into(), text(&v["version"]));
    }
    if get(port, "/api/v0/models").is_some_and(|v| v["data"].is_array()) {
        return ("lmstudio".into(), None);
    }
    if let Some(v) = get(port, "/version").filter(|v| v["version"].is_string()) {
        return ("vllm".into(), text(&v["version"]));
    }
    if let Some(v) = get(port, "/v1/status").filter(|v| loom_status(v).is_some()) {
        return (loom_status(&v).unwrap_or_default(), None);
    }
    if prefix.starts_with("/api/v1") {
        return ("lemonade".into(), None);
    }
    ("openai-compatible".into(), None)
}

/// AMD's Loom server (`loom-serve`) marks every model in its status with a `loom` object and
/// lists the devices it serves from. Its own AMD driver reaches the graphics chip without ROCm
/// or Vulkan, which is a channel of its own: `native`. `None` when the status is not Loom's.
pub fn loom_status(status: &Value) -> Option<String> {
    status["data"].as_array()?.iter().find(|m| m["loom"].is_object())?;
    let device = &status["server"]["resources"]["devices"][0];
    let channel = match device["id"].as_str().unwrap_or_default() {
        "rdna" | "cdna" | "amdgpu" => "-native",
        "xdna" => "-npu",
        "vulkan" => "-vulkan",
        "task" => "-cpu",
        _ => "",
    };
    Some(format!("loom{channel}"))
}

/// The entries of the server's model list. Some servers list their whole catalogue; only what
/// is installed can be asked for.
fn entries(port: u16, prefix: &str) -> Vec<Value> {
    get(port, &format!("{prefix}/models")).and_then(|v| v["data"].as_array().cloned()).unwrap_or_default().into_iter().filter(|m| m["installed"] != false).collect()
}

/// The models a server offers, by the name to ask for.
pub fn listed(url: &str) -> Result<Vec<String>> {
    let (port, prefix) = parse(url)?;
    Ok(entries(port, &prefix).iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect())
}

/// The model a server has in memory right now, where the engine says so: Ollama and LM Studio
/// list what is loaded, and a llama.cpp server hosts exactly one.
pub fn loaded(url: &str, engine: &str, models: &[String]) -> Option<String> {
    let (port, _) = parse(url).ok()?;
    let text = |v: &Value| v.as_str().map(str::to_string);
    if engine.starts_with("ollama") || engine.starts_with("fastflowlm") {
        return get(port, "/api/ps").and_then(|v| text(&v["models"][0]["name"]));
    }
    if engine.starts_with("lmstudio") {
        return get(port, "/api/v0/models").and_then(|v| v["data"].as_array()?.iter().find(|m| m["state"] == "loaded").and_then(|m| text(&m["id"])));
    }
    match models {
        [only] if engine.starts_with("llama.cpp") => Some(only.clone()),
        _ => None,
    }
}

/// Find out what is listening: which model to ask for and which engine it is.
pub fn discover(url: &str, model: Option<&str>, name: Option<&str>) -> Result<Target> {
    let (port, prefix) = parse(url)?;
    let entries = entries(port, &prefix);
    let listed: Vec<String> = entries.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect();
    let model = match (model, listed.as_slice()) {
        (Some(m), _) => m.to_string(),
        (None, [only]) => only.clone(),
        (None, []) => bail!("nothing answered at {url}/models; start the server first, or name the model with --endpoint-model"),
        (None, many) => bail!("the server lists {} models; pick one with --endpoint-model: {}", many.len(), many.join(", ")),
    };
    let (mut engine, version) = identify(port, &prefix);
    // FastFlowLM answers the Ollama version route too. Its model list says who it is and whether
    // the model runs on the NPU, which is a different thing to rank than the GPU.
    if let Some(entry) = entries.iter().find(|m| m["id"] == model.as_str()) {
        if entry["owned_by"] == "FastFlowLM" {
            engine = "fastflowlm".into();
        }
        if entry["device"] == "npu" {
            engine.push_str("-npu");
        }
        // FastFlowLM's GPU path is hip-ep, which sits on the ROCm runtime.
        if entry["device"] == "gpu" && engine == "fastflowlm" {
            engine.push_str("-rocm");
        }
    }
    // FastFlowLM 1.0.17 and Loom honour these two: without them the model thinks before it
    // answers and a reply stops where the model ends it, so replies are not of the asked length.
    let keep = if engine.starts_with("fastflowlm") || engine.starts_with("loom") { vec!["ignore_eos", "chat_template_kwargs"] } else { Vec::new() };
    let engine = name.map_or(engine, |n| n.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')).take(24).collect::<String>().to_lowercase());
    if engine.is_empty() {
        bail!("--endpoint-name needs letters or digits");
    }
    let generic = engine != "llama.cpp";
    Ok(Target { port, profile: Profile { prefix, model: Some(model.clone()), generic, keep }, engine, version, model, server: None })
}

/// `pairs` word-and-number pairs behind a first line no other request shares.
pub fn text(pairs: u64, salt: u64) -> String {
    let list: Vec<String> = (0..pairs).map(|i| format!("{} {}", WORDS[((i + salt) % 12) as usize], 1000 + (i * 7919 + salt) % 9000)).collect();
    format!("Session {}.\n{}{TASK}", 10_000 + salt % 90_000, list.join(" "))
}

fn payload(t: &Target, prompt: &str, max_tokens: u64, cache: bool) -> Value {
    client::adapt(&t.profile, json!({
        "messages": [{"role": "user", "content": prompt}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "cache_prompt": cache,
        "ignore_eos": true,
        "chat_template_kwargs": {"enable_thinking": false},
    }))
}

pub fn ask(t: &Target, prompt: &str, max_tokens: u64, origin: Instant) -> Record {
    client::stream_text_at(&client::chat_url(t.port, &t.profile), &payload(t, prompt, max_tokens, false), Duration::from_secs(3600), origin).0
}

/// A request the server may answer from what it kept of an earlier one. Also returns the reply.
fn ask_again(t: &Target, prompt: &str, max_tokens: u64, origin: Instant) -> (Record, String) {
    client::stream_text_at(&client::chat_url(t.port, &t.profile), &payload(t, prompt, max_tokens, true), Duration::from_secs(3600), origin)
}

const FOLLOW_UP: &str = "Go on with the story for a few more sentences.";

/// The next turn of the same chat: the prompt, the reply it got, and one more question.
fn ask_follow_up(t: &Target, prompt: &str, reply: &str, max_tokens: u64, origin: Instant) -> Record {
    let mut body = payload(t, prompt, max_tokens, true);
    body["messages"] = json!([{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}, {"role": "user", "content": FOLLOW_UP}]);
    client::stream_text_at(&client::chat_url(t.port, &t.profile), &body, Duration::from_secs(3600), origin).0
}

/// A request whose shared start is the system message and whose own part is the user message.
fn ask_after_system(t: &Target, system: &str, prompt: &str, max_tokens: u64, origin: Instant) -> Record {
    let mut body = payload(t, prompt, max_tokens, true);
    body["messages"] = json!([{"role": "system", "content": system}, {"role": "user", "content": prompt}]);
    client::stream_text_at(&client::chat_url(t.port, &t.profile), &body, Duration::from_secs(3600), origin).0
}

/// Input tokens as a straight line in the number of pairs, from two small probes.
#[derive(Clone, Copy, Debug)]
pub struct Sizing {
    fixed: f64,
    per_pair: f64,
}

impl Sizing {
    pub fn pairs_for(&self, tokens: u64) -> u64 {
        ((tokens as f64 - self.fixed) / self.per_pair).round().max(1.0) as u64
    }
}

pub fn calibrate(t: &Target) -> Result<Sizing> {
    let count = |pairs: u64| -> Result<f64> {
        let r = ask(t, &text(pairs, 1), 1, Instant::now());
        match r.input_sequence_length {
            Some(n) if n > 0 => Ok(n as f64),
            _ => engine::fail("unsupported", format!("the server did not report token counts ({}); it must support stream_options.include_usage", r.failure.unwrap_or_else(|| "no usage block".into()))),
        }
    };
    let (small, large) = (count(100)?, count(300)?);
    let per_pair = (large - small) / 200.0;
    if !(per_pair > 0.5) {
        return engine::fail("unsupported", "the reported input length does not grow with the prompt");
    }
    Ok(Sizing { fixed: small - 100.0 * per_pair, per_pair })
}

/// The same rule as the built-in engine, except that the input may be `INPUT_TOLERANCE` off.
pub fn judge(mut r: Record, input: u64, output: u64) -> Record {
    if !r.ok {
        return r;
    }
    let near = |got: u64| (got as f64 - input as f64).abs() <= input as f64 * INPUT_TOLERANCE;
    let problem = match (r.input_sequence_length, r.output_sequence_length) {
        (None, _) | (_, None) => Some("no_token_counts"),
        (_, Some(o)) if o != output || r.finish_reason.as_deref() != Some("length") => Some("truncated"),
        (Some(i), _) if !near(i) => Some("input_length_mismatch"),
        // A cold read must not be served from a saved prompt. A shared chat-template prefix is fine.
        _ if r.server_cache_n.is_some_and(|n| n * 20 > input) => Some("cached_input"),
        _ => None,
    };
    if let Some(p) = problem {
        r.ok = false;
        r.failure = Some(p.into());
    }
    r
}

/// The rule for a long input: the wait for the first token is what is measured, so a reply that
/// ends before the asked length still counts, and so does one served from a kept prompt.
pub fn judge_long(mut r: Record, input: u64) -> Record {
    if !r.ok {
        return r;
    }
    let near = |got: u64| (got as f64 - input as f64).abs() <= input as f64 * INPUT_TOLERANCE;
    let problem = match (r.input_sequence_length, r.output_sequence_length) {
        (None, _) | (_, None) => Some("no_token_counts"),
        (_, Some(0)) => Some("truncated"),
        (Some(i), _) if !near(i) => Some("input_length_mismatch"),
        _ => None,
    };
    if let Some(p) = problem {
        r.ok = false;
        r.failure = Some(p.into());
    }
    r
}

/// An "again" wait under this share of the first wait means the server reused what it had read.
pub const REUSED_BELOW: f64 = 0.2;

/// A server that drafts tokens (an MTP head) writes faster the more of them it keeps: record how
/// many it drafted and what share it kept, when it says.
pub fn note_drafts(cell: &mut Value, ok: &[&Record]) {
    let (drafted, accepted) = ok.iter().fold((0u64, 0u64), |(d, a), r| (d + r.server_draft_n.unwrap_or(0), a + r.server_draft_accepted.unwrap_or(0)));
    if drafted > 0 {
        cell["evidence"]["drafted_tokens"] = json!(drafted);
        cell["evidence"]["draft_accepted_share"] = json!((accepted as f64 / drafted as f64 * 1000.0).round() / 1000.0);
    }
}

/// One long input per size, sent a first time, then again unchanged, then as the start of a chat
/// that goes on for one more turn. A server we did not start cannot be told to forget a prompt,
/// so every first send uses a prompt no request has used before. The second send and the
/// follow-up show whether the server reuses what it read: an engine may reuse a saved prompt
/// only when the new one is longer, so the two are told apart.
/// Sizes go up until one does not fit: the first size whose first sends all fail ends the test.
fn long_input(t: &Target, sizing: &Sizing, context: Option<u64>, cap: u64, tag: &str, label: &str, records: &mut Vec<Record>) -> Value {
    let out_tokens = crate::workloads::CONTEXT_OUTPUT;
    let sizes: Vec<u64> = crate::workloads::CONTEXT_SIZES.iter().copied().filter(|&s| s <= cap && context.is_none_or(|c| s + out_tokens + 64 <= c)).collect();
    let name = |s: u64| if s < 1024 { format!("{s} in") } else { format!("{}k in", s / 1024) };
    crate::ui::board("long input", "first / again / follow-up", &sizes.iter().map(|s| name(*s)).collect::<Vec<_>>());
    let origin = Instant::now();
    let mut out = Map::new();
    let mut stopped = Value::Null;
    for (n, &size) in sizes.iter().enumerate() {
        crate::ui::board_row(&name(size), None, "", 1);
        let pairs = sizing.pairs_for(size);
        let (mut cold, mut again, mut follow): (Vec<Record>, Vec<Record>, Vec<Record>) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..2u64 {
            let prompt = text(pairs, 5_000_000 + size * 10 + k);
            let (first, reply) = ask_again(t, &prompt, out_tokens, origin);
            let first = judge_long(first, size);
            let fine = first.ok;
            cold.push(first);
            if fine {
                again.push(judge_long(ask_again(t, &prompt, out_tokens, origin).0, size));
                // The follow-up is longer than the prompt by the reply and the question.
                let mut f = ask_follow_up(t, &prompt, &reply, out_tokens, origin);
                if f.ok && (f.input_sequence_length.is_none_or(|n| (n as f64) < size as f64 * (1.0 - INPUT_TOLERANCE)) || f.output_sequence_length.unwrap_or(0) == 0) {
                    f.ok = false;
                    f.failure = Some("no_token_counts".into());
                }
                follow.push(f);
            }
        }
        let c = metrics::aggregate(&cold.iter().collect::<Vec<_>>());
        let w = metrics::aggregate(&again.iter().collect::<Vec<_>>());
        let f = metrics::aggregate(&follow.iter().collect::<Vec<_>>());
        let (cold_s, again_s, follow_s) = (c.time_to_first_token.median, w.time_to_first_token.median, f.time_to_first_token.median);
        for (list, kind) in [(&mut cold, "cold"), (&mut again, "cached"), (&mut follow, "followup")] {
            for r in list.iter_mut() {
                r.tier = Some(format!("context-{kind}-{size}/{out_tokens}"));
                r.cell = Some(label.to_string());
            }
        }
        let failure = cold.iter().find_map(|r| r.failure.clone());
        let cached_tokens = again.iter().filter_map(|r| r.server_cache_n).max();
        let follow_cached = follow.iter().filter_map(|r| r.server_cache_n).max();
        records.extend(cold);
        records.extend(again);
        records.extend(follow);
        let Some(cold_s) = cold_s else {
            let why = failure.unwrap_or_else(|| "no answer".into());
            crate::say!("  {tag} context {size}: not answered ({why}); larger inputs are not tried");
            crate::ui::board_row(&name(size), None, "did not fit", 3);
            stopped = json!({"size": size, "reason": why, "not_tried": sizes[n + 1..]});
            break;
        };
        let share = again_s.map(|a| a / cold_s);
        let follow_share = follow_s.map(|a| a / cold_s);
        let shown = |v: Option<f64>| v.map_or("-".to_string(), |a| format!("{a:.2}s"));
        crate::say!("  {tag} context {size}: first token {cold_s:.2} s, sent again {}, follow-up {}", shown(again_s), shown(follow_s));
        crate::ui::board_row(&name(size), share, &format!("{cold_s:.1}s / {} / {}", shown(again_s), shown(follow_s)), 2);
        out.insert(size.to_string(), json!({"cold": c, "cached": w, "follow_up": f, "cached_tokens": cached_tokens, "follow_up_cached_tokens": follow_cached,
            "again_share_of_first": share, "reused": share.map(|x| x < REUSED_BELOW), "follow_up_share_of_first": follow_share, "follow_up_reused": follow_share.map(|x| x < REUSED_BELOW)}));
    }
    if out.is_empty() {
        return json!({"status": "failed", "failure": "untested", "detail": stopped["reason"], "stopped": stopped});
    }
    // The verdict is read at the largest size that was answered: small inputs are quick either way.
    let largest = sizes.iter().rev().find_map(|s| out.get(&s.to_string())).cloned().unwrap_or(Value::Null);
    let mut v = json!({"status": "complete", "output_tokens": out_tokens, "sizes": out, "second_send_reuses_the_first": largest["reused"], "follow_up_reuses_the_first": largest["follow_up_reused"], "prompts_per_size": 2});
    if !stopped.is_null() {
        v["stopped"] = stopped;
    }
    v
}

pub fn identity(t: &Target, gpu: &str) -> Value {
    let mut id = json!({
        "kind": "endpoint", "gpu": gpu, "engine": t.engine, "engine_version": t.version, "model": t.shown(),
        "loopback": true, "temperature": TEMPERATURE, "seed": SEED, "input_tolerance": INPUT_TOLERANCE,
    });
    // Other options make another cell; a server the user started has none recorded.
    if let Some(server) = &t.server {
        id["server"] = server.clone();
    }
    id
}

pub fn digest(id: &Value) -> String {
    Sha256::digest(serde_json::to_vec(id).expect("identity serializes")).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// Tokens in the short request, and in the part of a shared-start request that is new each time.
const SHAPE_SHORT: u64 = 64;

/// For the shape test only the reply has to be the asked length: the prompt's size is reported
/// as it was counted, and a prompt partly served from what the server kept is the point.
fn judge_shape(mut r: Record, output: u64) -> Record {
    if !r.ok {
        return r;
    }
    let problem = match (r.input_sequence_length, r.output_sequence_length) {
        (None, _) | (_, None) => Some("no_token_counts"),
        (_, Some(o)) if o != output || r.finish_reason.as_deref() != Some("length") => Some("truncated"),
        _ => None,
    };
    if let Some(p) = problem {
        r.ok = false;
        r.failure = Some(p.into());
    }
    r
}

/// Total speed with several requests at once depends on what the requests look like: reading a
/// prompt cannot be shared between requests the way writing replies can. The concurrency scan
/// sends a new long prompt every time; this sends three more shapes at the same levels: a short
/// prompt, a long one whose start is the same every time and may be kept by the server, and the
/// same long one with the shared start as the system message. A model with state-space layers can
/// only go on from a state the server saved; llama-server saves one where each user message
/// starts, so only the last shape lets it go on right after the shared start.
fn shapes(t: &Target, sizing: &Sizing, plan: &Plan, label: &str, tag: &str, records: &mut Vec<Record>) -> Value {
    let (long, out) = CONCURRENCY_REQUEST;
    let start = text(sizing.pairs_for(long.saturating_sub(SHAPE_SHORT)), 7);
    let tail = ((SHAPE_SHORT as f64 / sizing.per_pair).round() as u64).max(1);
    let mut done = Map::new();
    crate::ui::parts(plan.levels.len() * 3);
    for name in ["short", "shared", "system"] {
        let prompt = |salt: u64| match name {
            "short" => text(sizing.pairs_for(SHAPE_SHORT), salt),
            "shared" => format!("{start}\n\n{}", text(tail, salt)),
            _ => text(tail, salt),
        };
        let send = |salt: u64, origin: Instant| judge_shape(match name {
            "short" => ask(t, &prompt(salt), out, origin),
            "shared" => ask_again(t, &prompt(salt), out, origin).0,
            _ => ask_after_system(t, &start, &prompt(salt), out, origin),
        }, out);
        if name != "short" {
            send(5, Instant::now()); // so that the shared start has been read once; never recorded
        }
        let (mut levels, mut seen) = (Map::new(), Vec::new());
        for &level in &plan.levels {
            let row = format!("{name} {level}");
            crate::ui::sub(&row, "");
            crate::ui::users(level as usize);
            crate::ui::timed(plan.level_duration + plan.level_warmup);
            let base = match name { "short" => 2_000_000, "shared" => 3_000_000, _ => 4_000_000 } + level as u64 * 100_000;
            let rows = load::closed_loop(|i, origin| send(base + i as u64, origin), level, plan.level_duration, plan.level_warmup);
            let refs: Vec<&Record> = rows.iter().collect();
            let agg = metrics::aggregate(&refs);
            let ok = || rows.iter().filter(|r| r.ok && !r.warmup);
            let kept = metrics::summary(ok().map(|r| r.server_cache_n.map(|n| n as f64))).median;
            seen.extend(ok().filter_map(|r| r.input_sequence_length.map(|n| n as f64)));
            let total = agg.output_token_throughput.unwrap_or(0.0);
            crate::say!("  {tag} {name} prompt, {level} client(s): {total:.1} tokens/s in total{}", kept.map_or(String::new(), |k| format!(", {k:.0} tokens kept per request")));
            crate::ui::sub(&row, &format!("{total:.1}"));
            levels.insert(level.to_string(), json!({"aggregate": agg, "kept_tokens_per_request": kept}));
            records.extend(rows.into_iter().map(|mut r| {
                r.tier = Some(format!("shape-{name}/{out}"));
                r.cell = Some(label.to_string());
                r
            }));
        }
        done.insert(name.into(), json!({"input_tokens": metrics::summary(seen.into_iter().map(Some)).median, "levels": levels}));
    }
    crate::ui::users(1);
    json!({"status": "complete", "output_tokens": out, "long_input_tokens": long, "shapes": done})
}

/// Measure the model the server is hosting. Returns the cell; request records go to `records`.
/// `long` turns the long-input test on and is the largest input it may try.
#[allow(clippy::too_many_arguments)]
pub fn measure(t: &Target, plan: &Plan, gpu: &str, concurrency: bool, with_quality: bool, long: Option<u64>, by_shape: bool, logs: &Path, records: &mut Vec<Record>) -> Value {
    measure_as(t, plan, gpu, concurrency, with_quality, long, by_shape, logs, records, (1, 1))
}

/// `measure`, as cell `place.0` of `place.1` in a run that has other cells too.
#[allow(clippy::too_many_arguments)]
pub fn measure_as(t: &Target, plan: &Plan, gpu: &str, concurrency: bool, with_quality: bool, long: Option<u64>, by_shape: bool, logs: &Path, records: &mut Vec<Record>, place: (usize, usize)) -> Value {
    let tag = format!("{}-{}", t.shown(), t.engine);
    let id = identity(t, gpu);
    // Ollama adds `:latest` when no tag is given; the same model is listed under one name.
    let shown = &t.shown();
    let mut cell = json!({"digest": digest(&id), "identity": id, "evidence": {"verdict": VERDICT, "engine": t.engine, "engine_version": t.version}, "model": shown, "backend": t.engine});
    let label = format!("{shown}/{}", t.engine);
    let recorder = sensors::record(sensors::INTERVAL);
    let recording = Instant::now();
    let mut window: Option<(f64, f64, u64)> = None;
    let mut spans: Vec<(&str, Vec<(f64, f64)>)> = Vec::new();
    let mut steps = vec!["size prompts", "speed"];
    if concurrency {
        steps.push("several users");
    }
    if long.is_some() {
        steps.push("long input");
    }
    if with_quality {
        steps.push("quality");
    }
    if crate::replay::options().is_some() {
        steps.push("replay");
    }
    crate::ui::cell(place.0, place.1, shown, &crate::report::backend_label(&t.engine), &steps);
    let outcome = (|| -> Result<()> {
        crate::ui::step("size prompts");
        let sizing = calibrate(t)?;
        crate::ui::result("done", true);
        crate::ui::step("speed");
        // Engine-specific facts, read once the model is loaded.
        let facts = t.engine.starts_with("ollama").then(|| get(t.port, "/api/ps").and_then(|ps| ollama_facts(&ps, &t.model))).flatten();
        let context = facts.as_ref().and_then(|f| f["context_tokens"].as_u64());
        let mut shown_facts = vec![(1u8, "your server, its own word".to_string())];
        if let Some(f) = facts {
            if let Some(share) = f["gpu_share"].as_f64() {
                shown_facts.push((if share >= 0.999 { 0 } else { 1 }, format!("engine says {:.0}% on GPU", share * 100.0)));
            }
            if let Some(c) = context {
                shown_facts.push((0, format!("{c}-token window loaded")));
            }
            cell["evidence"]["placement"] = f;
        }
        crate::ui::engine(shown_facts);
        for i in 0..2 {
            ask(t, &text(sizing.pairs_for(512), 90 + i), 32, Instant::now()); // warm-up, never recorded
        }
        let origin = Instant::now();
        let began = recording.elapsed().as_secs_f64();
        let mut mine: Vec<Record> = Vec::new();
        let mut salt = 100u64;
        let mut skipped: Vec<Value> = Vec::new();
        for rep in 1..=plan.reps {
            let shift = (rep as usize - 1) % plan.tiers.len();
            for &(inp, out) in plan.tiers[shift..].iter().chain(&plan.tiers[..shift]) {
                // A size that does not fit the context the server loaded is left out, not failed.
                if context.is_some_and(|c| inp + out + 64 > c) {
                    if rep == 1 {
                        crate::say!("  {tag} {inp}/{out}: skipped, the server loaded the model with a context of {} tokens", context.unwrap_or(0));
                        skipped.push(json!({"tier": format!("{inp}/{out}"), "reason": format!("the server loaded the model with a context of {} tokens", context.unwrap_or(0))}));
                    }
                    continue;
                }
                salt += 1;
                let mut r = judge(ask(t, &text(sizing.pairs_for(inp), salt), out, origin), inp, out);
                r.tier = Some(format!("{inp}/{out}"));
                r.rep = Some(rep);
                r.cell = Some(label.clone());
                crate::say!("  {tag} round {rep} {inp}/{out}: {}", r.output_token_throughput_per_user.filter(|_| r.ok).map_or(r.failure.clone().unwrap_or_default(), |v| format!("{v:.1} tokens/s")));
                mine.push(r);
            }
        }
        let (read, write) = sensors::request_spans(&mine, began);
        spans.extend([("read_prompt", read), ("write_reply", write)]);
        let mut single = Map::new();
        for &(inp, out) in &plan.tiers {
            let tier = format!("{inp}/{out}");
            let rows: Vec<&Record> = mine.iter().filter(|r| r.tier.as_deref() == Some(&tier)).collect();
            single.insert(tier, serde_json::to_value(metrics::aggregate(&rows))?);
        }
        single.retain(|_, v| v["request_count"].as_u64().unwrap_or(0) + v["error_request_count"].as_u64().unwrap_or(0) > 0);
        cell["single"] = Value::Object(single);
        crate::ui::result(&cell["single"]["2048/256"]["output_token_throughput_per_user"]["median"].as_f64().map_or(String::new(), |v| format!("{v:.1}")), true);
        if !skipped.is_empty() {
            cell["skipped_tiers"] = json!(skipped);
        }
        // What this engine told us about itself, next to what the client timed.
        let ok: Vec<&Record> = mine.iter().filter(|r| r.ok).collect();
        let median = |f: fn(&Record) -> Option<f64>| metrics::summary(ok.iter().map(|r| f(r))).median;
        cell["evidence"]["reports_cached_tokens"] = json!(ok.iter().any(|r| r.server_cache_n.is_some()));
        cell["evidence"]["largest_cached_tokens"] = json!(ok.iter().filter_map(|r| r.server_cache_n).max());
        cell["evidence"]["engine_generate_tokens_per_second"] = json!(median(|r| r.server_decode_tps));
        cell["evidence"]["engine_read_tokens_per_second"] = json!(median(|r| r.server_prefill_tps));
        note_drafts(&mut cell, &ok);
        window = Some((began, recording.elapsed().as_secs_f64(), mine.iter().filter(|r| r.ok).filter_map(|r| r.output_sequence_length).sum()));
        records.extend(mine);

        let mut levels = Map::new();
        let mut best = 0f64;
        if concurrency {
            let (inp, out) = CONCURRENCY_REQUEST;
            let pairs = sizing.pairs_for(inp);
            crate::ui::step("several users");
            crate::ui::parts(plan.levels.len());
            for &level in &plan.levels {
                let row = format!("{level} user{}", if level == 1 { "" } else { "s" });
                crate::ui::sub(&row, "");
                crate::ui::users(level as usize);
                crate::ui::timed(plan.level_duration + plan.level_warmup);
                let rows = load::closed_loop(|i, origin| judge(ask(t, &text(pairs, 1000 + level as u64 * 100_000 + i as u64), out, origin), inp, out), level, plan.level_duration, plan.level_warmup);
                let refs: Vec<&Record> = rows.iter().collect();
                let agg = metrics::aggregate(&refs);
                crate::say!("  {tag} {level} client(s): {:.1} tokens/s in total", agg.output_token_throughput.unwrap_or(0.0));
                best = best.max(agg.output_token_throughput.unwrap_or(0.0));
                crate::ui::sub(&row, &format!("{:.1}", agg.output_token_throughput.unwrap_or(0.0)));
                let mut entry = load::outcome(&rows);
                entry["aggregate"] = serde_json::to_value(&agg).unwrap_or(Value::Null);
                entry["interactive_good_fraction"] = json!(metrics::good_fraction(&refs, &metrics::standard()));
                levels.insert(level.to_string(), entry);
                records.extend(rows.into_iter().map(|mut r| {
                    r.tier = Some(format!("{inp}/{out}"));
                    r.cell = Some(label.clone());
                    r
                }));
            }
        }
        cell["concurrency"] = Value::Object(levels);
        if concurrency {
            crate::ui::users(1);
            crate::ui::result(&format!("{best:.1}"), true);
        }
        if by_shape {
            crate::ui::step("request shapes");
            let v = shapes(t, &sizing, plan, &label, &tag, records);
            crate::ui::result(&crate::screens::brief("shapes", &v), true);
            cell["concurrency_shapes"] = v;
        }
        if let Some(cap) = long {
            crate::ui::step("long input");
            let from = recording.elapsed().as_secs_f64();
            let at = records.len();
            let v = long_input(t, &sizing, context, cap, &tag, &label, records);
            let (read, write) = sensors::request_spans(&records[at..], from);
            spans.extend([("long_input_read", read), ("long_input_write", write)]);
            crate::ui::result(&crate::screens::brief("context", &v), v["status"] == "complete");
            cell["context"] = v;
        }
        if with_quality {
            crate::ui::step("quality");
            let safe: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).take(60).collect();
            let q = quality::run_on(t.port, &quality::bank(), Some(&logs.join(format!("{safe}-quality-replies.jsonl"))), Duration::from_secs(300));
            let o = &q["overall"];
            crate::say!("  {tag} quality: {}/{} correct, {} wrong, {} unparseable, {} failed requests", o["correct"], o["items"], o["wrong"], o["unparseable"], o["request_failed"]);
            crate::ui::result(&format!("{}/{}", o["correct"], o["items"]), true);
            cell["quality"] = q;
        }
        if let Some(o) = crate::replay::options() {
            crate::ui::step("replay");
            let r = crate::replay::run_at(&client::chat_url(t.port, &t.profile), &t.profile, o, records);
            crate::ui::result(&crate::screens::brief("replay", &r), r["status"] == "complete");
            cell["replay"] = r;
        }
        Ok(())
    })();
    let samples = recorder.finish();
    cell["memory"] = sensors::extremes(&samples);
    cell["phases"] = sensors::phases(&samples, &spans);
    let safe: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).take(60).collect();
    sensors::save(&samples, &logs.join(format!("{safe}-sensors.jsonl")));
    if let Some((from, to, tokens)) = window {
        cell["efficiency"] = sensors::efficiency(&samples, (from, to), tokens, cell["single"]["2048/256"]["output_token_throughput_per_user"]["median"].as_f64());
    }
    cell["score"] = json!(crate::score::cell(&cell));
    if let Some((_, why)) = crate::score::failed_eight(&cell) {
        cell["score_note"] = json!(why);
    }
    match outcome {
        Ok(()) => cell["status"] = json!("complete"),
        Err(e) => {
            crate::say!("  not measured: {e}");
            cell["status"] = json!("failed");
            cell["failure"] = json!(e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind));
            cell["detail"] = json!(e.to_string());
            for k in ["single", "concurrency"] {
                if cell[k].is_null() {
                    cell[k] = json!({});
                }
            }
        }
    }
    cell
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loom_is_named_from_its_status() {
        // The shape `loom-serve` 0.3.0 answers at /v1/status on a Radeon 8050S.
        let status = json!({"object": "list", "data": [{"id": "Qwen/Qwen4-35B-A3B", "owned_by": "local", "loom": {"kind": "text", "endpoint": "/v1/chat/completions"}}],
            "server": {"resources": {"devices": [{"key": "device", "id": "rdna", "name": "AMD Radeon 8050S Graphics", "driver": "amd"}]}}});
        assert_eq!(loom_status(&status).as_deref(), Some("loom-native"));
        let unknown = json!({"data": [{"id": "m", "loom": {}}], "server": {"resources": {"devices": [{"id": "something-new"}]}}});
        assert_eq!(loom_status(&unknown).as_deref(), Some("loom"));
        assert_eq!(loom_status(&json!({"data": [{"id": "m"}]})), None);
    }
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    /// A stand-in for a generic server: one model, three tokens per word, rejects llama.cpp-only
    /// fields, and answers `max_tokens` chunks.
    fn fake() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { break };
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(s.try_clone().unwrap());
                    let (mut first, mut length) = (String::new(), 0usize);
                    reader.read_line(&mut first).unwrap();
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap() == 0 || h == "\r\n" {
                            break;
                        }
                        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                            length = v.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0u8; length];
                    reader.read_exact(&mut body).unwrap();
                    if first.starts_with("GET /v1/models") {
                        let b = json!({"data": [{"id": "new-model:latest"}]}).to_string();
                        s.write_all(format!("HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).as_bytes()).unwrap();
                        return;
                    }
                    if first.starts_with("GET /api/version") {
                        let b = json!({"version": "0.9.9"}).to_string();
                        s.write_all(format!("HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).as_bytes()).unwrap();
                        return;
                    }
                    if !first.starts_with("POST /v1/chat/completions") {
                        s.write_all(b"HTTP/1.0 404 X\r\nContent-Length: 0\r\n\r\n").unwrap();
                        return;
                    }
                    let req: Value = serde_json::from_slice(&body).unwrap();
                    if req.get("ignore_eos").is_some() || req.get("id_slot").is_some() || req["model"] != "new-model:latest" {
                        s.write_all(b"HTTP/1.0 400 X\r\nContent-Length: 0\r\n\r\n").unwrap();
                        return;
                    }
                    let prompt = req["messages"][0]["content"].as_str().unwrap();
                    let (input, n) = (prompt.split_whitespace().count() * 3 / 2 + 9, req["max_tokens"].as_u64().unwrap());
                    s.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").unwrap();
                    // Every prompt takes the same time to read. Long enough that a send which the
                    // machine happens to delay is not taken for a later one being reused.
                    std::thread::sleep(Duration::from_millis(10));
                    for _ in 0..n {
                        s.write_all(format!("data: {}\n\n", json!({"choices": [{"delta": {"content": "x"}}]})).as_bytes()).unwrap();
                        s.flush().unwrap();
                        std::thread::sleep(Duration::from_micros(300));
                    }
                    s.write_all(format!("data: {}\n\n", json!({"choices": [{"delta": {}, "finish_reason": "length"}]})).as_bytes()).unwrap();
                    s.write_all(format!("data: {}\n\ndata: [DONE]\n\n", json!({"choices": [], "usage": {"prompt_tokens": input, "completion_tokens": n}})).as_bytes()).unwrap();
                });
            }
        });
        port
    }

    #[test]
    fn reads_how_much_of_an_ollama_model_is_on_the_gpu() {
        let ps = json!({"models": [{"name": "qwen4:latest", "model": "qwen4:latest", "size": 2000.0, "size_vram": 1500.0, "context_length": 8192, "details": {"quantization_level": "Q4_K_M", "parameter_size": "35B", "format": "gguf"}}]});
        let f = ollama_facts(&ps, "qwen4").unwrap();
        assert_eq!((f["gpu_share"].as_f64(), f["context_tokens"].as_u64(), f["quantization"].as_str()), (Some(0.75), Some(8192), Some("Q4_K_M")));
        assert!(ollama_facts(&ps, "other").is_none());
    }

    #[test]
    fn a_request_answered_from_a_saved_prompt_does_not_count() {
        let base = Record { ok: true, input_sequence_length: Some(2050), output_sequence_length: Some(256), finish_reason: Some("length".into()), ..Record::default() };
        let cold = judge(Record { server_cache_n: Some(13), ..base.clone() }, 2048, 256);
        assert!(cold.ok);
        let warm = judge(Record { server_cache_n: Some(1900), ..base }, 2048, 256);
        assert_eq!((warm.ok, warm.failure.as_deref()), (false, Some("cached_input")));
    }

    #[test]
    fn a_catalogue_entry_that_is_not_installed_is_not_offered() {
        let entries = [json!({"id": "a", "installed": false}), json!({"id": "b", "installed": true}), json!({"id": "c"})];
        let kept: Vec<&str> = entries.iter().filter(|m| m["installed"] != false).filter_map(|m| m["id"].as_str()).collect();
        assert_eq!(kept, ["b", "c"]);
    }

    #[test]
    fn only_this_machine_is_accepted() {
        assert_eq!(parse("http://localhost:11434/v1").unwrap(), (11434, "/v1".to_string()));
        assert_eq!(parse("http://127.0.0.1:8000").unwrap(), (8000, "/v1".to_string()));
        assert_eq!(parse("http://[::1]:8000/api/v1/").unwrap(), (8000, "/api/v1".to_string()));
        assert!(parse("http://192.168.1.20:8000/v1").is_err());
        assert!(parse("https://api.example.com/v1").is_err());
        assert!(parse("localhost:8000").is_err());
    }

    #[test]
    fn a_generic_server_is_found_sized_and_measured() {
        let port = fake();
        let t = discover(&format!("http://127.0.0.1:{port}/v1"), None, None).unwrap();
        assert_eq!((t.engine.as_str(), t.version.as_deref(), t.model.as_str(), t.profile.generic), ("ollama", Some("0.9.9"), "new-model:latest", true));
        assert_eq!(t.shown(), "new-model");
        let by_path = Target { model: "/home/someone/models/Q4/My-Model-Q4_K_M.gguf".into(), ..t.clone() };
        assert_eq!(by_path.shown(), "My-Model-Q4_K_M.gguf");
        assert_eq!(Target { model: "owner/repo:Q4".into(), ..t.clone() }.shown(), "owner/repo:Q4");
        let plan = Plan { tiers: vec![(512, 16), (2048, 32)], reps: 3, levels: vec![2], level_duration: Duration::from_millis(300), level_warmup: Duration::from_millis(50) };
        let mut records = Vec::new();
        let cell = measure(&t, &plan, "Radeon Test", true, false, Some(2048), true, Path::new("/nonexistent"), &mut records);
        // Two more request shapes at the same levels; the stand-in reports nothing kept.
        let by = &cell["concurrency_shapes"]["shapes"];
        assert!(["short", "shared", "system"].iter().all(|s| by[s]["levels"]["2"]["aggregate"]["request_count"].as_u64().unwrap() > 0), "{by}");
        assert!(by["short"]["input_tokens"].as_f64().unwrap() < 200.0 && by["shared"]["input_tokens"].as_f64().unwrap() > 1800.0, "{by}");
        // The stand-in counts the first message only: for the last shape that is the shared start.
        assert!(by["system"]["input_tokens"].as_f64().unwrap() > 1700.0, "{by}");
        assert!(by["shared"]["levels"]["2"]["kept_tokens_per_request"].is_null());
        // The stand-in reads every prompt in the same time, so a second send is not seen as reused.
        let long = &cell["context"];
        assert_eq!((long["status"].as_str(), long["second_send_reuses_the_first"].as_bool()), (Some("complete"), Some(false)));
        assert_eq!(long["sizes"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()), Some(vec!["2048".to_string(), "512".to_string()]));
        assert_eq!((long["sizes"]["2048"]["cached"]["request_count"].as_u64(), long["sizes"]["2048"]["follow_up"]["request_count"].as_u64(), long["follow_up_reuses_the_first"].as_bool()), (Some(2), Some(2), Some(false)));
        assert_eq!(cell["status"], "complete", "{}", cell["detail"]);
        assert_eq!((cell["backend"].as_str(), cell["evidence"]["verdict"].as_str()), (Some("ollama"), Some(VERDICT)));
        let tier = &cell["single"]["2048/32"];
        assert_eq!((tier["request_count"].as_u64(), tier["error_request_count"].as_u64()), (Some(3), Some(0)));
        assert!(cell["concurrency"]["2"]["aggregate"]["request_count"].as_u64().unwrap() > 0);
        assert!(records.iter().all(|r| r.cell.as_deref() == Some("new-model/ollama")));
        // Every measured prompt starts differently, so no cached prefix can be reused.
        let named = discover(&format!("http://127.0.0.1:{port}/v1"), Some("new-model:latest"), Some("My Engine!")).unwrap();
        assert_eq!(named.engine, "myengine");
        assert_ne!(text(10, 1).lines().next(), text(10, 2).lines().next());
    }

    #[test]
    fn a_long_input_counts_when_the_reply_ends_early_or_the_prompt_was_kept() {
        let base = Record { ok: true, input_sequence_length: Some(32300), output_sequence_length: Some(77), finish_reason: Some("stop".into()), ..Default::default() };
        assert!(judge_long(base.clone(), 32768).ok);
        assert!(judge_long(Record { server_cache_n: Some(32000), ..base.clone() }, 32768).ok);
        assert_eq!(judge_long(Record { output_sequence_length: Some(0), ..base.clone() }, 32768).failure.as_deref(), Some("truncated"));
        assert_eq!(judge_long(Record { input_sequence_length: Some(30000), ..base }, 32768).failure.as_deref(), Some("input_length_mismatch"));
    }

    #[test]
    fn requests_off_target_do_not_count() {
        let base = Record { ok: true, input_sequence_length: Some(2048), output_sequence_length: Some(256), finish_reason: Some("length".into()), ..Default::default() };
        assert!(judge(base.clone(), 2048, 256).ok);
        assert!(judge(Record { input_sequence_length: Some(2080), ..base.clone() }, 2048, 256).ok);
        assert_eq!(judge(Record { input_sequence_length: Some(2100), ..base.clone() }, 2048, 256).failure.as_deref(), Some("input_length_mismatch"));
        assert_eq!(judge(Record { finish_reason: Some("stop".into()), output_sequence_length: Some(200), ..base.clone() }, 2048, 256).failure.as_deref(), Some("truncated"));
        assert_eq!(judge(Record { output_sequence_length: None, ..base }, 2048, 256).failure.as_deref(), Some("no_token_counts"));
    }
}
