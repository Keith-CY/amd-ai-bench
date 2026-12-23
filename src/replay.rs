//! Replay: send your own recorded requests to the engine and time them.
//!
//! The file holds one chat-completions request body per line, as an application sent it. The
//! requests go out unchanged except that streaming is turned on and the model name is the one
//! being measured. They are sent one after another, several at a time, and with a pause between
//! them, so the same file shows the pace of a real application under each pattern.
//!
//! Nothing a request or a reply says is kept: results hold sizes, times and a checksum of each
//! reply, and the dashboard does not show the reply text while this test runs.

use crate::client::{self, Profile, Record};
use crate::engine::fail;
use crate::registry::ServerParams;
use crate::report::{backend_name, esc, fmt, table};
use crate::{metrics, start, Ctx};
use anyhow::Result;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Longest wait for one reply.
const TIMEOUT: Duration = Duration::from_secs(900);
/// Output budget assumed for a request that names none, when sizing the context.
const DEFAULT_OUTPUT: u64 = 1024;

#[derive(Clone, Debug)]
pub struct Options {
    pub requests: Vec<Value>,
    /// Checksum of the file as given. The file's name and place are not recorded.
    pub sha256: String,
    pub concurrency: Vec<u32>,
    pub gaps: Vec<f64>,
    /// A label the user chose for the file, kept in the result.
    pub name: Option<String>,
}

static OPTIONS: OnceLock<Options> = OnceLock::new();

pub fn set_options(o: Options) {
    let _ = OPTIONS.set(o);
}

pub fn options() -> Option<&'static Options> {
    OPTIONS.get()
}

/// Parse a request file: one JSON object with `messages` per line; blank lines are skipped.
/// Streaming is turned on and the recorded model name dropped. Errors name the line only.
pub fn read(text: &str, limit: Option<usize>) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        if limit.is_some_and(|n| out.len() >= n) {
            break;
        }
        let mut v: Value = serde_json::from_str(line).map_err(|_| format!("line {} is not JSON", i + 1))?;
        if !v["messages"].as_array().is_some_and(|m| !m.is_empty()) {
            return Err(format!("line {} has no messages; each line must be a chat-completions request body", i + 1));
        }
        let o = v.as_object_mut().expect("has messages");
        o.remove("model");
        o.insert("stream".into(), json!(true));
        o.insert("stream_options".into(), json!({"include_usage": true}));
        out.push(v);
    }
    if out.is_empty() {
        return Err("the file holds no requests".into());
    }
    Ok(out)
}

pub fn file_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Comma-separated numbers for `--replay-concurrency` and `--replay-gap`.
pub fn parse_list<T: std::str::FromStr + PartialOrd + Default>(text: &str, what: &str) -> Result<Vec<T>, String> {
    let v: Result<Vec<T>, _> = text.split(',').map(|s| s.trim().parse::<T>()).collect();
    v.ok().filter(|v| !v.is_empty() && v.iter().all(|x| *x >= T::default())).ok_or_else(|| format!("{what} takes numbers separated by commas"))
}

/// An upper bound on the tokens a request needs: two bytes a token is generous for any script.
fn context_needed(r: &Value) -> u64 {
    let body = r["messages"].to_string().len() + r.get("tools").map_or(0, |t| t.to_string().len()) + r.get("response_format").map_or(0, |t| t.to_string().len());
    let out = r["max_tokens"].as_u64().or(r["max_completion_tokens"].as_u64()).unwrap_or(DEFAULT_OUTPUT);
    body as u64 / 2 + out + 256
}

fn slot_context(requests: &[Value]) -> u32 {
    let most = requests.iter().map(context_needed).max().unwrap_or(0).max(4096);
    (most.div_ceil(1024) * 1024).min(262_144) as u32
}

fn label(c: u32, gap: f64) -> String {
    let base = if c == 1 { "one at a time".to_string() } else { format!("{c} at a time") };
    if gap > 0.0 { format!("{base}, {gap:.0}s apart") } else { base }
}

/// The same, short enough for a row of the dashboard.
fn short(c: u32, gap: f64) -> String {
    if gap > 0.0 { format!("{c} +{gap:.0}s") } else { format!("{c} at once") }
}

/// One pass over the file. Returns the records in file order and the seconds spent sending
/// (pauses left out).
fn pass(url: &str, profile: &Profile, requests: &[Value], c: u32, gap: f64, row: &str) -> (Vec<Record>, f64) {
    let origin = Instant::now();
    let mut rows: Vec<Record> = Vec::with_capacity(requests.len());
    let mut paused = 0.0;
    for (b, batch) in requests.chunks(c.max(1) as usize).enumerate() {
        if b > 0 && gap > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(gap));
            paused += gap;
        }
        let got: Vec<Record> = std::thread::scope(|s| {
            let handles: Vec<_> = batch.iter().map(|r| s.spawn(move || client::stream_text_at(url, &client::adapt(profile, r.clone()), TIMEOUT, origin).0)).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Record { failure: Some("client_error".into()), ..Default::default() })).collect()
        });
        rows.extend(got);
        crate::ui::board_row(row, None, &format!("{}/{}", rows.len(), requests.len()), 1);
    }
    (rows, (origin.elapsed().as_secs_f64() - paused).max(1e-9))
}

fn summarise(rows: &[Record], c: u32, gap: f64, seconds: f64, first: Option<&[Option<String>]>) -> Value {
    let refs: Vec<&Record> = rows.iter().collect();
    let agg = metrics::aggregate(&refs);
    let sum = |f: &dyn Fn(&Record) -> Option<u64>| rows.iter().filter(|r| r.ok).filter_map(|r| f(r)).sum::<u64>();
    let answers: Vec<Option<String>> = rows.iter().map(|r| r.text_sha256.clone().filter(|_| r.ok)).collect();
    let output = sum(&|r| r.output_sequence_length);
    json!({
        "concurrency": c,
        "gap_seconds": gap,
        "completed": agg.request_count,
        "failed": agg.error_request_count,
        "failures": agg.failures,
        "seconds": (seconds * 100.0).round() / 100.0,
        "requests_per_minute": agg.request_count as f64 * 60.0 / seconds,
        "output_tokens_per_second": output as f64 / seconds,
        "input_tokens": sum(&|r| r.input_sequence_length),
        "output_tokens": output,
        "reused_tokens": sum(&|r| r.server_cache_n),
        "time_to_first_token": agg.time_to_first_token,
        "request_latency": agg.request_latency,
        "decode_tokens_per_second": agg.output_token_throughput_per_user,
        "same_answers_as_first": first.map(|f| same(f, &answers)),
        "answers": answers,
    })
}

/// How many replies are identical, character for character, among requests both sides answered.
fn same(a: &[Option<String>], b: &[Option<String>]) -> Value {
    let both: Vec<(&String, &String)> = a.iter().zip(b).filter_map(|(x, y)| Some((x.as_ref()?, y.as_ref()?))).collect();
    json!({"same": both.iter().filter(|(x, y)| x == y).count(), "of": both.len()})
}

/// Run every pattern against a chat-completions address. Records are appended, labelled by pattern.
pub fn run_at(url: &str, profile: &Profile, o: &Options, records: &mut Vec<Record>) -> Value {
    let patterns: Vec<(u32, f64)> = o.concurrency.iter().flat_map(|&c| o.gaps.iter().map(move |&g| (c.max(1), g))).collect();
    let labels: Vec<String> = patterns.iter().map(|&(c, g)| label(c, g)).collect();
    let rows_shown: Vec<String> = patterns.iter().map(|&(c, g)| short(c, g)).collect();
    crate::ui::private_text(true);
    crate::ui::board("replay", "requests a minute", &rows_shown);
    // One small request first, so the first timed one does not pay for the engine waking up.
    let hello = client::adapt(profile, json!({"messages": [{"role": "user", "content": "Hello"}], "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 4}));
    let _ = client::stream_text_at(url, &hello, TIMEOUT, Instant::now());
    let mut scenarios: Vec<Value> = Vec::new();
    let mut first: Option<Vec<Option<String>>> = None;
    let mut best = 0.0f64;
    for ((&(c, gap), name), shown) in patterns.iter().zip(&labels).zip(&rows_shown) {
        let (mut rows, seconds) = pass(url, profile, &o.requests, c, gap, shown);
        for (i, r) in rows.iter_mut().enumerate() {
            r.tier = Some(format!("replay-c{c}-g{gap:.0}"));
            r.concurrency = Some(c);
            r.rep = Some(i as u32 + 1);
        }
        let s = summarise(&rows, c, gap, seconds, first.as_deref());
        if first.is_none() {
            first = Some(rows.iter().map(|r| r.text_sha256.clone().filter(|_| r.ok)).collect());
        }
        let rpm = s["requests_per_minute"].as_f64().unwrap_or(0.0);
        best = best.max(rpm);
        crate::ui::board_row(shown, Some(if best > 0.0 { rpm / best } else { 0.0 }), &format!("{rpm:.1}/min"), 2);
        crate::say!("  replay, {name}: {} of {} answered, {rpm:.1} a minute, first word {} s, {} tokens/s in all", s["completed"], o.requests.len(), s["time_to_first_token"]["median"].as_f64().map_or("–".into(), |x| format!("{x:.2}")), s["output_tokens_per_second"].as_f64().map_or("–".into(), |x| format!("{x:.1}")));
        records.extend(rows);
        scenarios.push(s);
    }
    crate::ui::private_text(false);
    let answered = scenarios.first().and_then(|s| s["completed"].as_u64()).unwrap_or(0);
    let mut out = json!({"status": "complete", "requests": o.requests.len(), "file_sha256": o.sha256, "scenarios": scenarios});
    if let Some(n) = &o.name {
        out["name"] = json!(n);
    }
    if answered == 0 {
        out["status"] = json!("failed");
        out["failure"] = json!("no_reply");
        out["detail"] = json!("no request of the file was answered");
    }
    out
}

/// Replay on the built-in engine: one server with a slot per simultaneous request.
pub fn replay(ctx: &Ctx, tag: &str, records: &mut Vec<Record>) -> Result<Value> {
    let Some(o) = options() else { return fail("untested", "no request file was given") };
    let slots = o.concurrency.iter().copied().max().unwrap_or(1).max(1);
    let params = ServerParams { slots, slot_context: slot_context(&o.requests), prompt_cache: true, jinja: o.requests.iter().any(|r| r.get("tools").is_some()), ..Default::default() };
    let (server, proof) = start(ctx, &format!("{tag}-replay"), &params)?;
    crate::ui::engine(crate::engine_facts(&proof));
    let profile = client::profile();
    let mut out = run_at(&client::chat_url(server.port, &profile), &profile, o, records);
    out["slot_context"] = json!(proof.slot_context);
    out["slots"] = json!(slots);
    Ok(out)
}

/// Report section. Empty when no cell ran the test.
pub fn section(cells: &[Value], models: &[String]) -> String {
    let ran: Vec<&Value> = cells.iter().filter(|c| c["replay"].is_object()).collect();
    let Some(any) = ran.first() else { return String::new() };
    let mut h = format!(
        "<h2>Your own requests, replayed</h2><p class=sub>{} requests from a file you gave (checksum <code>{}</code>), sent unchanged with streaming on. Requests a minute and tokens a second count the time spent sending, pauses left out. The file and the replies are not stored: only sizes, times and a checksum of each reply. These figures describe this file; compare them with each other, not with the fixed tests above.</p>",
        any["replay"]["requests"],
        esc(any["replay"]["file_sha256"].as_str().unwrap_or("").get(..16).unwrap_or(""))
    );
    let num = |v: &Value| v.as_f64().map_or("–".into(), fmt);
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in &ran {
        let (v, model, backend) = (&c["replay"], esc(c["model"].as_str().unwrap_or("")), esc(&backend_name(c["backend"].as_str().unwrap_or(""))));
        if v["scenarios"].as_array().map_or(true, |s| s.is_empty()) {
            rows.push(vec![model, backend, format!("<span class=\"badge c\">{}</span>", esc(v["failure"].as_str().unwrap_or("failed"))), String::new(), String::new(), String::new(), String::new(), String::new(), String::new(), String::new(), String::new()]);
            continue;
        }
        for s in v["scenarios"].as_array().into_iter().flatten() {
            let reasons = s["failures"].as_object().map(|f| f.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")).unwrap_or_default();
            rows.push(vec![
                model.clone(),
                backend.clone(),
                esc(&label(s["concurrency"].as_u64().unwrap_or(1) as u32, s["gap_seconds"].as_f64().unwrap_or(0.0))),
                format!("{}{}", s["completed"], if s["failed"].as_u64().unwrap_or(0) > 0 { format!(" <span class=\"badge c\">{} failed: {}</span>", s["failed"], esc(&reasons)) } else { String::new() }),
                num(&s["requests_per_minute"]),
                num(&s["output_tokens_per_second"]),
                num(&s["time_to_first_token"]["median"]),
                num(&s["request_latency"]["median"]),
                num(&s["decode_tokens_per_second"]["median"]),
                s["reused_tokens"].as_u64().zip(s["input_tokens"].as_u64()).map_or("–".into(), |(r, i)| format!("{r} of {i}")),
                if s["same_answers_as_first"].is_object() { format!("{} of {}", s["same_answers_as_first"]["same"], s["same_answers_as_first"]["of"]) } else { "–".into() },
            ]);
        }
    }
    h.push_str(&table(&["Model", "Engine", "Pattern", "Answered", "Requests / min", "Tokens / s, all", "First word, s", "Whole reply, s", "Tokens / s, one reply", "Input reused", "Same reply as first pattern"], &rows, 3));
    // The same model on two engines: are the replies the same text?
    let mut pairs: Vec<String> = Vec::new();
    let answers = |c: &Value| -> Vec<Option<String>> { c["replay"]["scenarios"][0]["answers"].as_array().map(|a| a.iter().map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default() };
    for m in models {
        let mine: Vec<&&Value> = ran.iter().filter(|c| c["model"] == m.as_str() && c["replay"]["scenarios"][0].is_object()).collect();
        for (i, a) in mine.iter().enumerate() {
            for b in &mine[i + 1..] {
                let s = same(&answers(a), &answers(b));
                pairs.push(format!("<li>{}: {} and {} gave the same reply to {} of {} requests both answered.</li>", esc(m), esc(&backend_name(a["backend"].as_str().unwrap_or(""))), esc(&backend_name(b["backend"].as_str().unwrap_or(""))), s["same"], s["of"]));
            }
        }
    }
    if !pairs.is_empty() {
        h.push_str(&format!("<p class=sub>Replies compared between engines, first pattern, character for character:</p><ul>{}</ul>", pairs.join("")));
    }
    h
}

/// A label for the request file, given with `--replay-name`. Kept short and plain.
pub fn valid_name(s: &str) -> Result<String, String> {
    if !s.is_empty() && s.len() <= 40 && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        Ok(s.to_string())
    } else {
        Err("a name is 1 to 40 letters, digits, dots, dashes or underscores".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_file_is_read_line_by_line_and_made_to_stream() {
        let text = "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"temperature\":0}\n\n{\"messages\":[{\"role\":\"user\",\"content\":\"b\"}],\"stream\":false}\n";
        let r = read(text, None).unwrap();
        assert_eq!(r.len(), 2);
        assert!(r[0].get("model").is_none() && r[0]["temperature"] == 0);
        assert!(r.iter().all(|v| v["stream"] == true && v["stream_options"]["include_usage"] == true));
        assert_eq!(read(text, Some(1)).unwrap().len(), 1);
        // An error names the line, never its content.
        let e = read("{\"messages\":[]}\n", None).unwrap_err();
        assert!(e.contains("line 1") && !e.contains("messages\":"));
        assert!(read("secret text\n", None).unwrap_err() == "line 1 is not JSON");
        assert!(read("\n", None).is_err());
    }

    #[test]
    fn lists_and_context_are_sized() {
        assert_eq!(parse_list::<u32>("1, 4", "x").unwrap(), vec![1, 4]);
        assert_eq!(parse_list::<f64>("0,10", "x").unwrap(), vec![0.0, 10.0]);
        assert!(parse_list::<u32>("a", "x").is_err() && parse_list::<f64>("-1", "x").is_err());
        let small = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100});
        assert_eq!(slot_context(&[small]), 4096);
        let big = json!({"messages": [{"role": "user", "content": "x".repeat(40_000)}], "max_tokens": 2000});
        let c = slot_context(&[big]);
        assert!(c >= 22_000 && c % 1024 == 0);
        assert_eq!(label(1, 0.0), "one at a time");
        assert_eq!(label(4, 10.0), "4 at a time, 10s apart");
        assert!(short(1, 0.0).len() <= 9 && short(16, 10.0).len() <= 9);
    }

    #[test]
    fn a_pass_is_summed_without_keeping_any_text() {
        let rec = |ok: bool, sha: &str, out: u64| Record { ok, failure: (!ok).then(|| "http_error".to_string()), start: Some(0.0), end: Some(1.0), time_to_first_token: Some(0.2), request_latency: Some(1.0), input_sequence_length: Some(100), output_sequence_length: Some(out), server_cache_n: Some(40), text_sha256: Some(sha.into()), ..Default::default() };
        let rows = vec![rec(true, "aa", 30), rec(true, "bb", 30), rec(false, "cc", 0)];
        let first = vec![Some("aa".to_string()), Some("zz".to_string()), Some("cc".to_string())];
        let s = summarise(&rows, 2, 0.0, 30.0, Some(&first));
        assert_eq!((s["completed"].as_u64(), s["failed"].as_u64()), (Some(2), Some(1)));
        assert_eq!(s["requests_per_minute"], 4.0);
        assert_eq!(s["output_tokens_per_second"], 2.0);
        assert_eq!((s["input_tokens"].as_u64(), s["reused_tokens"].as_u64()), (Some(200), Some(80)));
        // The failed request has no answer to compare.
        assert_eq!(s["answers"], json!(["aa", "bb", null]));
        assert_eq!(s["same_answers_as_first"], json!({"same": 1, "of": 2}));
        let cell = |backend: &str, a: Value| json!({"model": "m", "backend": backend, "replay": {"status": "complete", "requests": 3, "file_sha256": "0123456789abcdef0123", "scenarios": [a]}});
        let html = section(&[cell("rocm", s.clone()), cell("vulkan", s)], &["m".to_string()]);
        assert!(html.contains("0123456789abcdef") && !html.contains("0123456789abcdef0"));
        assert!(html.contains("gave the same reply to 2 of 2") && html.contains("1 failed: http_error") && html.contains("80 of 200"));
        assert!(section(&[json!({"model": "m"})], &[]).is_empty());
    }
}
