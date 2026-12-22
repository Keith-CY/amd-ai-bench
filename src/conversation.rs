//! Multi-turn conversation: one chat that grows turn by turn with the prefix cache on.
//!
//! Every turn adds a user message of fixed size and asks for a reply of fixed length, so the
//! only thing that changes is how deep the context is. Per turn the test reports the wait for
//! the first token, how many input tokens the engine had to prefill against how many it reused
//! from the cache, and the decode speed. Reply text is fed back as the assistant message and
//! kept in memory only.

use crate::client::{self, Record};
use crate::engine::fail;
use crate::registry::ServerParams;
use crate::report::{backend_name, esc, fmt, table};
use crate::{filler, metrics, plot, start, Ctx};
use anyhow::Result;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub const TURNS: u32 = 12;
pub const CONVERSATIONS: u32 = 2;
/// Tokens in each user message, before the chat template.
pub const USER_TOKENS: u64 = 512;
pub const OUTPUT_TOKENS: u64 = 128;

/// Name what is wrong with a turn that the transport called a success.
fn judge_turn(mut r: Record, turn: u32, previous_input: Option<u64>, output: u64) -> Record {
    if !r.ok {
        return r;
    }
    let problem = if r.output_sequence_length != Some(output) || r.finish_reason.as_deref() != Some("length") {
        Some("truncated")
    } else if r.input_sequence_length.is_none() || r.input_sequence_length <= previous_input {
        Some("input_length_mismatch")
    } else if turn > 1 && r.server_cache_n.unwrap_or(0) == 0 {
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

/// Run the conversations against a live server. A turn the engine answered wrongly is recorded
/// as failed and the chat goes on; a turn without a reply ends the test, and its reason is
/// returned. Records are appended either way.
fn converse(port: u16, conversations: u32, turns: u32, output: u64, user_text: &dyn Fn(u32, u32) -> Result<String>, rows: &mut Vec<Record>) -> Result<Option<String>> {
    let origin = Instant::now();
    crate::ui::board("chat", "wait at each turn", &(1..=turns).map(|t| format!("turn {t}")).collect::<Vec<_>>());
    let mut slowest = 0.1f64;
    for conversation in 1..=conversations {
        let mut messages: Vec<Value> = Vec::new();
        let mut previous_input = None;
        for turn in 1..=turns {
            messages.push(json!({"role": "user", "content": user_text(conversation, turn)?}));
            let payload = client::conversation_payload(&messages, output as u32, Some(0), true);
            let (raw, reply) = client::stream_chat_text(port, &payload, Duration::from_secs(3600), origin);
            let answered = raw.ok && !reply.is_empty();
            let mut r = judge_turn(raw, turn, previous_input, output);
            if let Some(wait) = r.time_to_first_token {
                slowest = slowest.max(wait);
                crate::ui::board_row(&format!("turn {turn}"), Some(wait / slowest), &format!("{wait:.2}s {:.1}k", r.input_sequence_length.unwrap_or(0) as f64 / 1000.0), if conversation == conversations { 2 } else { 1 });
            }
            if r.ok && reply.is_empty() {
                r.ok = false;
                r.failure = Some("empty_reply".into());
            }
            r.tier = Some(format!("conversation-turn-{turn}"));
            r.rep = Some(conversation);
            previous_input = r.input_sequence_length.or(previous_input);
            let reason = r.failure.clone();
            rows.push(r);
            if !answered {
                return Ok(Some(reason.unwrap_or_else(|| "unknown".into())));
            }
            messages.push(json!({"role": "assistant", "content": reply}));
        }
    }
    Ok(None)
}

/// Per-turn figures over the conversations. Failed turns are counted, never averaged in.
fn per_turn(rows: &[Record], turns: u32) -> Vec<Value> {
    (1..=turns)
        .filter_map(|turn| {
            let tier = format!("conversation-turn-{turn}");
            let mine: Vec<&Record> = rows.iter().filter(|r| r.tier.as_deref() == Some(&tier)).collect();
            if mine.is_empty() {
                return None;
            }
            let agg = metrics::aggregate(&mine);
            let median = |f: &dyn Fn(&Record) -> Option<u64>| metrics::summary(mine.iter().filter(|r| r.ok).map(|r| f(r).map(|n| n as f64))).median;
            Some(json!({
                "turn": turn,
                "completed": agg.request_count,
                "failed": agg.error_request_count,
                "failures": agg.failures,
                "context_tokens": median(&|r| r.input_sequence_length),
                "prefilled_tokens": median(&|r| r.server_prompt_n),
                "reused_tokens": median(&|r| r.server_cache_n),
                "time_to_first_token": agg.time_to_first_token,
                "decode_tokens_per_second": agg.output_token_throughput_per_user,
                "server_prefill_tokens_per_second": agg.server_prefill_tokens_per_second,
            }))
        })
        .collect()
}

pub fn conversation(ctx: &Ctx, tag: &str, records: &mut Vec<Record>) -> Result<Value> {
    // Room for every turn plus the chat template around each message.
    let slot_context = (TURNS as u64 * (USER_TOKENS + OUTPUT_TOKENS + 64) + 512) as u32;
    let params = ServerParams { slot_context, prompt_cache: true, ..Default::default() };
    let (server, proof) = start(ctx, &format!("{tag}-conversation"), &params)?;
    let port = server.port;
    let mut rows: Vec<Record> = Vec::new();
    let user_text = |conversation: u32, turn: u32| filler(port, USER_TOKENS, conversation as u64 * 1000 + turn as u64);
    let stopped = converse(port, CONVERSATIONS, TURNS, OUTPUT_TOKENS, &user_text, &mut rows);
    let turns = per_turn(&rows, TURNS);
    records.extend(rows);
    let mut out = json!({
        "status": "complete",
        "conversations": CONVERSATIONS,
        "turns_planned": TURNS,
        "user_tokens": USER_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "slot_context": proof.slot_context,
        "turns": turns,
    });
    match stopped {
        Ok(None) => {
            if let (Some(first), Some(last)) = (out["turns"].get(0), out["turns"].as_array().and_then(|t| t.last())) {
                crate::say!(
                    "  {tag} conversation: first token {:.2} s at turn 1, {:.2} s at turn {} ({} tokens deep, {} reused)",
                    first["time_to_first_token"]["median"].as_f64().unwrap_or(f64::NAN),
                    last["time_to_first_token"]["median"].as_f64().unwrap_or(f64::NAN),
                    last["turn"],
                    last["context_tokens"],
                    last["reused_tokens"]
                );
            }
        }
        Ok(Some(reason)) => {
            // The chat cannot continue without a reply. Turns measured so far are kept.
            out["status"] = json!("failed");
            out["failure"] = json!(reason);
            out["detail"] = json!("a turn got no reply, so the conversation stopped there");
        }
        Err(e) if out["turns"].as_array().is_some_and(|t| !t.is_empty()) => {
            out["status"] = json!("failed");
            out["failure"] = json!("untested");
            out["detail"] = json!(e.to_string());
        }
        Err(e) => return fail("untested", format!("could not build a user turn: {e}")),
    }
    Ok(out)
}

/// Report section. Empty when no cell ran the test.
pub fn section(cells: &[Value], models: &[String]) -> String {
    if !cells.iter().any(|c| c["conversation"].is_object()) {
        return String::new();
    }
    let mut h = String::from("<h2>A conversation that keeps growing</h2><p class=sub>One chat, prefix cache on. Each turn adds a user message of the same size and asks for a reply of the same length, so only the depth of the context changes. With a working cache the engine prefills just the new part of the input and the wait for the first token stays flat.</p>");
    let failed = |v: &Value| format!("<span class=\"badge c\">{}</span>", esc(v["failure"].as_str().unwrap_or("failed")));
    for m in models {
        let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str() && c["conversation"]["turns"].as_array().is_some_and(|t| !t.is_empty())).collect();
        if mine.is_empty() {
            continue;
        }
        let last = mine.iter().flat_map(|c| c["conversation"]["turns"].as_array().into_iter().flatten()).filter_map(|t| t["turn"].as_u64()).max().unwrap_or(0);
        let xs: Vec<f64> = (1..=last).map(|t| t as f64).collect();
        let pick = |field: &str| -> Vec<(String, Vec<Option<f64>>)> {
            mine.iter()
                .map(|c| {
                    let turns = c["conversation"]["turns"].as_array().cloned().unwrap_or_default();
                    (backend_name(c["backend"].as_str().unwrap_or("")), (1..=last).map(|n| turns.iter().find(|t| t["turn"] == n).and_then(|t| t[field]["median"].as_f64())).collect())
                })
                .collect()
        };
        h.push_str("<div class=grid>");
        h.push_str(&plot::line_chart(&format!("{m}: wait for the first token, by turn"), "Median seconds from sending the turn. Lower is better.", "Turn", "", "s", &xs, &pick("time_to_first_token")));
        h.push_str(&plot::line_chart(&format!("{m}: generation speed, by turn"), "Median tokens per second after the first token. Higher is better.", "Turn", "", "tokens/s", &xs, &pick("decode_tokens_per_second")));
        h.push_str("</div>");
    }
    let whole = |v: &Value| v.as_f64().map_or("–".into(), |x| format!("{x:.0}"));
    let num = |v: &Value| v.as_f64().map_or("–".into(), fmt);
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in cells.iter().filter(|c| c["conversation"].is_object()) {
        let (v, model, backend) = (&c["conversation"], esc(c["model"].as_str().unwrap_or("")), esc(&backend_name(c["backend"].as_str().unwrap_or(""))));
        for t in v["turns"].as_array().into_iter().flatten() {
            let reasons = t["failures"].as_object().map(|f| f.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")).unwrap_or_default();
            rows.push(vec![
                model.clone(),
                backend.clone(),
                t["turn"].to_string(),
                whole(&t["context_tokens"]),
                whole(&t["prefilled_tokens"]),
                whole(&t["reused_tokens"]),
                num(&t["time_to_first_token"]["median"]),
                num(&t["decode_tokens_per_second"]["median"]),
                num(&t["server_prefill_tokens_per_second"]["median"]),
                if reasons.is_empty() { "0".into() } else { format!("{} <span class=\"badge c\">{}</span>", t["failed"], esc(&reasons)) },
            ]);
        }
        if v["status"] != "complete" {
            let at = v["turns"].as_array().map_or(0, |t| t.len());
            rows.push(vec![model, backend, format!("stopped after {at}"), failed(v), esc(v["detail"].as_str().unwrap_or(""))]);
        }
    }
    h.push_str("<div class=card><p class=sub>Token counts are the engine's own: input tokens it prefilled for the turn and input tokens it took from the cache. Medians over the conversations run.</p>");
    h.push_str(&table(&["Model", "Backend", "Turn", "Input tokens", "Newly prefilled", "Reused from cache", "First token, s", "Generation, tokens/s", "Prefill, tokens/s", "Failed"], &rows, 2));
    h.push_str("</div>");
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Scripted chat server for `requests` requests. It counts 100 input tokens per message and
    /// reports everything before the newest user message as cached, unless `cache` is off.
    /// Request number `broken` (from 1) is answered with HTTP 500.
    fn fake(requests: usize, output: u64, cache: bool, broken: usize) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for number in 1..=requests {
                let (mut s, _) = listener.accept().unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 8192];
                let body = loop {
                    let k = s.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..k]);
                    let text = String::from_utf8_lossy(&seen).to_string();
                    if let Some((head, body)) = text.split_once("\r\n\r\n") {
                        let length: usize = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap();
                        if body.len() >= length {
                            break body.to_string();
                        }
                    }
                    assert!(k > 0, "request ended early");
                };
                if number == broken {
                    s.write_all(b"HTTP/1.0 500 X\r\nContent-Length: 0\r\n\r\n").unwrap();
                    continue;
                }
                let request: Value = serde_json::from_str(&body).unwrap();
                let messages = request["messages"].as_array().unwrap();
                assert!(request["cache_prompt"] == true && request["id_slot"] == 0);
                assert!(messages.iter().enumerate().all(|(i, m)| m["role"] == if i % 2 == 0 { "user" } else { "assistant" }), "roles must alternate");
                let input = 100 * messages.len() as u64;
                let cached = if cache { input - 100 - if messages.len() > 1 { 100 } else { 0 } } else { 0 };
                s.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").unwrap();
                let mut send = |v: Value| s.write_all(format!("data: {v}\n\n").as_bytes()).unwrap();
                for _ in 0..output {
                    send(json!({"choices": [{"delta": {"content": format!("r{number} ")}}]}));
                }
                send(json!({"choices": [{"delta": {}, "finish_reason": "length"}]}));
                send(json!({"choices": [], "usage": {"prompt_tokens": input, "completion_tokens": output}, "timings": {"prompt_n": input - cached, "cache_n": cached, "prompt_per_second": 900.0, "predicted_per_second": 50.0}}));
                s.write_all(b"data: [DONE]\n\n").unwrap();
            }
        });
        port
    }

    fn user(conversation: u32, turn: u32) -> Result<String> {
        Ok(format!("c{conversation} t{turn}"))
    }

    #[test]
    fn history_grows_and_cache_reuse_is_reported() {
        let mut rows = Vec::new();
        assert_eq!(converse(fake(6, 4, true, 0), 2, 3, 4, &user, &mut rows).unwrap(), None);
        assert_eq!(rows.len(), 6);
        assert!(rows.iter().all(|r| r.ok), "{:?}", rows.iter().map(|r| r.failure.clone()).collect::<Vec<_>>());
        assert_eq!(rows.iter().map(|r| r.input_sequence_length.unwrap()).collect::<Vec<_>>(), [100, 300, 500, 100, 300, 500]);
        assert_eq!((rows[5].tier.as_deref(), rows[5].rep), (Some("conversation-turn-3"), Some(2)));
        let turns = per_turn(&rows, 3);
        assert_eq!(turns.len(), 3);
        assert_eq!((turns[2]["context_tokens"].as_f64(), turns[2]["prefilled_tokens"].as_f64(), turns[2]["reused_tokens"].as_f64()), (Some(500.0), Some(200.0), Some(300.0)));
        assert_eq!((turns[0]["reused_tokens"].as_f64(), turns[0]["completed"].as_u64()), (Some(0.0), Some(2)));
        assert!(turns[1]["time_to_first_token"]["median"].is_number() && turns[1]["time_to_first_token"]["tail_samples_short"] == true);
    }

    #[test]
    fn a_cold_cache_is_a_named_failure_and_the_chat_goes_on() {
        let mut rows = Vec::new();
        assert_eq!(converse(fake(3, 4, false, 0), 1, 3, 4, &user, &mut rows).unwrap(), None);
        assert_eq!(rows.iter().map(|r| r.failure.as_deref()).collect::<Vec<_>>(), [None, Some("cache_not_used"), Some("cache_not_used")]);
        let turns = per_turn(&rows, 3);
        assert_eq!((turns[1]["failed"].as_u64(), turns[1]["failures"]["cache_not_used"].as_u64(), turns[1]["completed"].as_u64()), (Some(1), Some(1), Some(0)));
        assert!(turns[1]["time_to_first_token"]["median"].is_null(), "failed turns are not averaged in");
    }

    #[test]
    fn a_turn_without_a_reply_stops_the_test() {
        let mut rows = Vec::new();
        assert_eq!(converse(fake(2, 4, true, 2), 2, 3, 4, &user, &mut rows).unwrap().as_deref(), Some("http_error"));
        assert_eq!(rows.len(), 2);
        assert_eq!(per_turn(&rows, 3).len(), 2);
        // A reply of the wrong length is named too.
        let mut short = Vec::new();
        converse(fake(1, 3, true, 0), 1, 1, 4, &user, &mut short).unwrap();
        assert_eq!(short[0].failure.as_deref(), Some("truncated"));
    }

    #[test]
    fn section_lists_turns_and_failures() {
        let mut rows = Vec::new();
        converse(fake(3, 4, true, 0), 1, 3, 4, &user, &mut rows).unwrap();
        let good = json!({"model": "m<1>", "backend": "rocm", "conversation": {"status": "complete", "turns": per_turn(&rows, 3)}});
        let bad = json!({"model": "m<1>", "backend": "vulkan", "conversation": {"status": "failed", "failure": "http_error", "detail": "no <reply>", "turns": per_turn(&rows[..1], 3)}});
        let html = section(&[good, bad], &["m<1>".to_string()]);
        assert!(html.contains("m&lt;1&gt;: wait for the first token, by turn") && !html.contains("m<1>") && !html.contains("<reply>"));
        assert!(html.contains("<td class=n>500</td><td class=n>200</td><td class=n>300</td>"));
        assert!(html.contains("stopped after 1") && html.contains("http_error") && !html.contains("<script"));
        assert_eq!(section(&[json!({"model": "m", "backend": "rocm"})], &["m".to_string()]), "");
    }
}
