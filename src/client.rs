//! Streaming chat client with client-side timing against an OpenAI-compatible server.
//!
//! Metric names and formulas follow NVIDIA AIPerf v0.15. Durations are seconds on one
//! monotonic clock. Token counts come from the server `usage` block. A chunk is not a token,
//! so chunk gaps are reported separately. Reply text is never stored, only its SHA-256.

use crate::registry::{SEED, TEMPERATURE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader};
use std::sync::RwLock;
use std::time::{Duration, Instant};

/// How requests are shaped for the server being measured. The default is the llama.cpp server
/// this tool starts itself. `generic` drops the fields only llama.cpp understands, for a server
/// the user started (Ollama, LM Studio, vLLM and others).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    /// Path in front of `/chat/completions`, `/v1` for nearly every server.
    pub prefix: String,
    /// Model name to send. Servers that host several models need it.
    pub model: Option<String>,
    pub generic: bool,
    /// llama.cpp fields a generic server is known to understand all the same; they are sent.
    pub keep: Vec<&'static str>,
}

impl Default for Profile {
    fn default() -> Self {
        Profile { prefix: "/v1".into(), model: None, generic: false, keep: Vec::new() }
    }
}

static PROFILE: RwLock<Option<Profile>> = RwLock::new(None);

/// Set before the requests to a server the run did not start; set again for the next server,
/// and back to the default after the last.
pub fn set_profile(p: Profile) {
    *PROFILE.write().unwrap_or_else(|e| e.into_inner()) = Some(p);
}

pub fn profile() -> Profile {
    PROFILE.read().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Fields only the llama.cpp server understands. Some servers reject unknown fields.
const LLAMA_ONLY: [&str; 4] = ["cache_prompt", "ignore_eos", "chat_template_kwargs", "id_slot"];

/// Shape a request body for a profile: add the model name, drop what the server would not know.
pub fn adapt(p: &Profile, mut body: Value) -> Value {
    if let Some(m) = &p.model {
        body["model"] = json!(m);
    }
    if p.generic {
        if let Some(o) = body.as_object_mut() {
            for k in LLAMA_ONLY.iter().filter(|k| !p.keep.contains(k)) {
                o.remove(*k);
            }
        }
    }
    body
}

pub fn chat_url(port: u16, p: &Profile) -> String {
    format!("http://127.0.0.1:{port}{}/chat/completions", p.prefix)
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Record {
    pub ok: bool,
    pub failure: Option<String>,
    pub warmup: bool,
    /// `model/backend` of the cell the request belongs to; set when the run collects it.
    #[serde(default)]
    pub cell: Option<String>,
    pub tier: Option<String>,
    pub concurrency: Option<u32>,
    pub rep: Option<u32>,
    /// Seconds since the start of the measurement window.
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub http_status: Option<u16>,
    pub finish_reason: Option<String>,
    pub chunks: u32,
    pub reasoning_chunks: u32,
    pub input_sequence_length: Option<u64>,
    pub output_sequence_length: Option<u64>,
    pub time_to_first_token: Option<f64>,
    pub time_to_first_output_token: Option<f64>,
    pub time_to_second_token: Option<f64>,
    pub request_latency: Option<f64>,
    pub inter_token_latency: Option<f64>,
    pub output_token_throughput_per_user: Option<f64>,
    pub inter_chunk_latency_max: Option<f64>,
    pub text_sha256: Option<String>,
    pub server_prompt_n: Option<u64>,
    pub server_cache_n: Option<u64>,
    pub server_prefill_tps: Option<f64>,
    pub server_decode_tps: Option<f64>,
    /// Speculative decoding, where the server reports it (Loom): tokens a drafter proposed and
    /// how many of them the model accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_draft_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_draft_accepted: Option<u64>,
    /// Open-loop load only: when the request was due, on the same clock as `start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled: Option<f64>,
}

pub fn chat_payload(prompt: &str, max_tokens: u32, slot: Option<u32>, cache: bool) -> Value {
    conversation_payload(&[json!({"role": "user", "content": prompt})], max_tokens, slot, cache)
}

/// The same fixed request settings for a whole message history, oldest message first.
pub fn conversation_payload(messages: &[Value], max_tokens: u32, slot: Option<u32>, cache: bool) -> Value {
    let mut p = json!({
        "messages": messages,
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "cache_prompt": cache,
        "ignore_eos": true,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(s) = slot {
        p["id_slot"] = json!(s);
    }
    adapt(&profile(), p)
}

pub fn post_json(port: u16, path: &str, body: &Value, timeout: Duration) -> anyhow::Result<Value> {
    let url = format!("http://127.0.0.1:{port}{path}");
    Ok(ureq::AgentBuilder::new().timeout(timeout).build().post(&url).send_json(body)?.into_json()?)
}

/// Send one request and return a record. A failed request is a record, never an error.
/// `origin` is the instant that `start` and `end` are measured from.
pub fn stream_chat(port: u16, payload: &Value, timeout: Duration, origin: Instant) -> Record {
    stream_chat_text(port, payload, timeout, origin).0
}

/// Like `stream_chat`, and also hands back the reply text so a conversation can continue.
/// The text stays in memory; it is never written to a result file.
pub fn stream_chat_text(port: u16, payload: &Value, timeout: Duration, origin: Instant) -> (Record, String) {
    stream_text_at(&chat_url(port, &profile()), payload, timeout, origin)
}

/// The same, against an explicit chat-completions address.
pub fn stream_text_at(url: &str, payload: &Value, timeout: Duration, origin: Instant) -> (Record, String) {
    crate::ui::request_begin(payload["max_tokens"].as_u64().unwrap_or(0) as u32);
    let out = stream_inner(url, payload, timeout, origin);
    crate::ui::request_end(out.0.failure.is_none());
    out
}

fn stream_inner(url: &str, payload: &Value, timeout: Duration, origin: Instant) -> (Record, String) {
    let mut r = Record::default();
    let mut text = String::new();
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout_read(timeout).build();
    let start = Instant::now();
    r.start = Some(start.duration_since(origin).as_secs_f64());
    let deadline = start + timeout;
    let mut marks: Vec<f64> = Vec::new();
    let mut first_output: Option<f64> = None;
    let mut hasher = Sha256::new();
    let mut any_text = false;
    let response = match agent.post(url).send_json(payload) {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, _)) => {
            r.http_status = Some(code);
            r.failure = Some("http_error".into());
            r.end = Some(origin.elapsed().as_secs_f64());
            return (r, text);
        }
        Err(_) => {
            r.failure = Some("connection_error".into());
            r.end = Some(origin.elapsed().as_secs_f64());
            return (r, text);
        }
    };
    r.http_status = Some(response.status());
    let mut reader = BufReader::new(response.into_reader());
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                let timed_out = matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock);
                r.failure = Some(if timed_out { "request_timeout" } else { "connection_error" }.into());
                break;
            }
        }
        let stamp = start.elapsed().as_secs_f64();
        if Instant::now() > deadline {
            r.failure = Some("request_timeout".into());
            break;
        }
        let Some(body) = line.trim().strip_prefix("data:") else { continue };
        let body = body.trim();
        if body == "[DONE]" {
            break;
        }
        let Ok(event) = serde_json::from_str::<Value>(body) else {
            r.failure = Some("bad_stream".into());
            break;
        };
        if let Some(u) = event.get("usage").filter(|u| u.is_object()) {
            r.input_sequence_length = u["prompt_tokens"].as_u64();
            r.output_sequence_length = u["completion_tokens"].as_u64();
            // Engines other than llama.cpp put their own view in the usage block: the cached
            // count is the OpenAI field, the two speeds are FastFlowLM's.
            if let Some(n) = u["prompt_tokens_details"]["cached_tokens"].as_u64() {
                r.server_cache_n = Some(n);
                r.server_prompt_n = r.input_sequence_length.map(|i| i.saturating_sub(n));
            }
            if let Some(v) = u["prefill_speed_tps"].as_f64() {
                r.server_prefill_tps = Some(v);
            }
            if let Some(v) = u["decoding_speed_tps"].as_f64() {
                r.server_decode_tps = Some(v);
            }
        }
        if let Some(t) = event.get("timings").filter(|t| t.is_object()) {
            // Engine-side view, kept only as a cross-check of the client-side numbers.
            r.server_prompt_n = t["prompt_n"].as_u64();
            r.server_cache_n = t["cache_n"].as_u64();
            r.server_prefill_tps = t["prompt_per_second"].as_f64();
            r.server_decode_tps = t["predicted_per_second"].as_f64();
            r.server_draft_n = t["draft_n"].as_u64();
            r.server_draft_accepted = t["draft_n_accepted"].as_u64();
        }
        for choice in event["choices"].as_array().into_iter().flatten() {
            let delta = &choice["delta"];
            let content = delta["content"].as_str().unwrap_or("");
            let reasoning = delta["reasoning_content"].as_str().or(delta["reasoning"].as_str()).unwrap_or("");
            if !content.is_empty() || !reasoning.is_empty() {
                marks.push(stamp);
                crate::ui::chunk(if content.is_empty() { reasoning } else { content });
                if content.is_empty() {
                    r.reasoning_chunks += 1;
                }
            }
            if !content.is_empty() {
                first_output.get_or_insert(stamp);
                hasher.update(content.as_bytes());
                text.push_str(content);
                any_text = true;
            }
            // A reply that calls a tool carries no text; its call is the output.
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let (name, arguments) = (call["function"]["name"].as_str().unwrap_or(""), call["function"]["arguments"].as_str().unwrap_or(""));
                if !name.is_empty() || !arguments.is_empty() {
                    if content.is_empty() && reasoning.is_empty() {
                        marks.push(stamp);
                    }
                    first_output.get_or_insert(stamp);
                    hasher.update(name.as_bytes());
                    hasher.update(arguments.as_bytes());
                    any_text = true;
                }
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                r.finish_reason = Some(f.to_string());
            }
        }
    }
    r.end = Some(origin.elapsed().as_secs_f64());
    r.chunks = marks.len() as u32;
    if any_text {
        r.text_sha256 = Some(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect());
    }
    if let (Some(&first), Some(&last)) = (marks.first(), marks.last()) {
        r.time_to_first_token = Some(first);
        r.request_latency = Some(last);
        r.time_to_first_output_token = first_output;
        r.time_to_second_token = marks.get(1).map(|second| second - first);
        r.inter_chunk_latency_max = marks.windows(2).map(|w| w[1] - w[0]).fold(None, |m: Option<f64>, g| Some(m.map_or(g, |x| x.max(g))));
        if let Some(osl) = r.output_sequence_length.filter(|&n| n >= 2 && last > first) {
            let itl = (last - first) / (osl - 1) as f64;
            r.inter_token_latency = Some(itl);
            r.output_token_throughput_per_user = Some(1.0 / itl);
        }
    }
    if r.failure.is_none() {
        if marks.is_empty() {
            r.failure = Some("empty_reply".into());
        } else if r.finish_reason.is_none() {
            r.failure = Some("bad_stream".into());
        } else {
            r.ok = true;
        }
    }
    (r, text)
}

/// Turn a transport-level success into a protocol-level one, or name why it is not.
pub fn judge(mut r: Record, input: u64, output: u64) -> Record {
    if !r.ok {
        return r;
    }
    let problem = if r.server_cache_n.unwrap_or(0) > 0 {
        Some("cache_contamination")
    } else if r.output_sequence_length != Some(output) || r.finish_reason.as_deref() != Some("length") {
        Some("truncated")
    } else if r.input_sequence_length != Some(input) || r.server_prompt_n.is_some_and(|n| n != input) {
        Some("input_length_mismatch")
    } else {
        None
    };
    if let Some(p) = problem {
        r.ok = false;
        r.failure = Some(p.into());
    }
    r
}

/// Check a request that is meant to reuse a cached prefix: most of the input must be a cache hit.
pub fn judge_cached(mut r: Record, input: u64, output: u64) -> Record {
    if !r.ok {
        return r;
    }
    let problem = if r.output_sequence_length != Some(output) {
        Some("truncated")
    } else if r.input_sequence_length != Some(input) {
        Some("input_length_mismatch")
    } else if r.server_cache_n.unwrap_or(0) * 10 < input * 9 {
        Some("cache_not_used")
    } else {
        None
    };
    if let Some(p) = problem {
        r.ok = false;
        r.failure = Some(p.into());
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// One-shot scripted server: empty role chunk, optional reasoning chunk, n content chunks, usage.
    fn fake(n: usize, think: bool, status: u16) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 8192];
            let mut seen = Vec::new();
            while !seen.windows(4).any(|w| w == b"\r\n\r\n") || !seen.ends_with(b"}") {
                let k = s.read(&mut buf).unwrap();
                if k == 0 {
                    break;
                }
                seen.extend_from_slice(&buf[..k]);
            }
            if status != 200 {
                s.write_all(format!("HTTP/1.0 {status} X\r\nContent-Length: 0\r\n\r\n").as_bytes()).unwrap();
                return;
            }
            s.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").unwrap();
            let mut send = |v: Value| {
                s.write_all(format!("data: {v}\n\n").as_bytes()).unwrap();
                s.flush().unwrap();
                std::thread::sleep(Duration::from_millis(20));
            };
            send(json!({"choices": [{"delta": {"role": "assistant", "content": ""}}]}));
            std::thread::sleep(Duration::from_millis(40));
            if think {
                send(json!({"choices": [{"delta": {"reasoning_content": "hm"}}]}));
            }
            for _ in 0..n {
                send(json!({"choices": [{"delta": {"content": "x"}}]}));
            }
            send(json!({"choices": [{"delta": {}, "finish_reason": "length"}]}));
            send(json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n + think as usize}, "timings": {"prompt_n": 7, "cache_n": 0, "predicted_per_second": 50.0, "draft_n": 6, "draft_n_accepted": 4}}));
            s.write_all(b"data: [DONE]\n\n").unwrap();
        });
        port
    }

    fn ask(port: u16) -> Record {
        stream_chat(port, &chat_payload("hi", 5, None, false), Duration::from_secs(5), Instant::now())
    }

    #[test]
    fn a_generic_server_gets_only_the_llama_fields_it_is_known_to_understand() {
        let body = json!({"messages": [], "cache_prompt": false, "ignore_eos": true, "chat_template_kwargs": {"enable_thinking": false}, "id_slot": 0});
        let plain = adapt(&Profile { generic: true, ..Profile::default() }, body.clone());
        assert_eq!(plain.as_object().unwrap().keys().collect::<Vec<_>>(), ["messages"]);
        let known = adapt(&Profile { generic: true, keep: vec!["ignore_eos", "chat_template_kwargs"], ..Profile::default() }, body);
        assert_eq!(known.as_object().unwrap().keys().collect::<Vec<_>>(), ["chat_template_kwargs", "ignore_eos", "messages"]);
    }

    #[test]
    fn metrics_follow_aiperf() {
        let r = ask(fake(5, false, 200));
        assert!(r.ok, "{:?}", r.failure);
        assert_eq!((r.chunks, r.output_sequence_length, r.input_sequence_length), (5, Some(5), Some(7)));
        let (ttft, latency) = (r.time_to_first_token.unwrap(), r.request_latency.unwrap());
        assert!(ttft >= 0.04, "the empty role chunk is not a token");
        assert!((r.inter_token_latency.unwrap() - (latency - ttft) / 4.0).abs() < 1e-9);
        assert_eq!(r.time_to_first_output_token, r.time_to_first_token);
        assert_eq!(r.text_sha256.as_ref().unwrap().len(), 64);
        assert_eq!((r.server_draft_n, r.server_draft_accepted), (Some(6), Some(4)));
        assert!(judge(r.clone(), 7, 5).ok);
        assert_eq!(judge(r.clone(), 8, 5).failure.as_deref(), Some("input_length_mismatch"));
        assert_eq!(judge(r, 7, 6).failure.as_deref(), Some("truncated"));
    }

    #[test]
    fn reasoning_counts_for_first_token_only() {
        let r = ask(fake(3, true, 200));
        assert_eq!((r.chunks, r.reasoning_chunks), (4, 1));
        assert!(r.time_to_first_output_token.unwrap() > r.time_to_first_token.unwrap());
    }

    #[test]
    fn failures_are_records() {
        assert_eq!(ask(fake(1, false, 500)).failure.as_deref(), Some("http_error"));
        assert_eq!(ask(1).failure.as_deref(), Some("connection_error"));
    }
}
