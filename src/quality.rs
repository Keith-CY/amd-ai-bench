//! Output-quality check (`--tests quality`): does this backend, quantization and driver change
//! what the model answers?
//!
//! This is not a measure of how capable a model is. The embedded question set is easy on purpose
//! and graded by strict string rules, so that the same model gives the same outcomes on ROCm and
//! on Vulkan and a Q4 / Q8 difference shows as a count of questions.
//!
//! Protocol. One non-streaming request per question, in file order, on slot 0, with the sampling
//! used everywhere else in this tool (temperature 0, fixed seed, thinking off) and the prompt
//! cache off. The instruction for the question's kind is followed by the question in one user
//! message. Only `message.content` and `message.tool_calls` of the reply are graded.
//!
//! Extraction, for every kind except `tool`. Asterisks are removed from each line (so `**Answer:**`
//! reads as `Answer:`) and lines are trimmed. The reply must contain exactly one line that starts
//! with `Answer:` (ASCII case ignored), and that line must be the last non-empty line. Anything
//! else, including an answer line in the middle, two answer lines or an empty value, is
//! `unparseable`. The value after the colon is then read by kind:
//!
//! * `choice`: one letter A to D, case ignored, optionally in parentheses or followed by one
//!   full stop. `B) Paris`, `A or B` and `E` are unparseable.
//! * `number`: an optional sign, digits and an optional decimal fraction, optionally followed by
//!   one full stop; U+2212 counts as a minus sign. Compared as a decimal, so `12.0` equals `12`.
//!   Units, separators and words are unparseable.
//! * `text`: one pair of surrounding quotes or backticks and one trailing full stop are dropped,
//!   whitespace is collapsed and case is ignored. Correct when it equals an accepted answer.
//! * `exact`: one pair of surrounding quotes or backticks is dropped. Compared byte for byte.
//!
//! `tool`: the request carries OpenAI-style `tools`. The reply must hold exactly one tool call
//! whose arguments are a JSON object (or a string that parses to one); otherwise `unparseable`.
//! It is `correct` when the function name matches and the arguments have exactly the expected
//! keys with equal values (numbers numerically, strings after trimming, booleans as is).
//!
//! Model-written code is never executed. Reply text never enters result.json, only its SHA-256.
//! The raw replies go to a local log next to the server logs for debugging.

use crate::registry::{ServerParams, SEED, TEMPERATURE};
use crate::{start, Ctx};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

const BANK: &str = include_str!("../data/quality/v1.json");
pub const CATEGORIES: [&str; 5] = ["knowledge", "maths", "logic", "code", "tool"];
/// `auto` leaves the choice between text and a tool call to the model, as a client would.
const TOOL_CHOICE: &str = "auto";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// A dead server would otherwise cost one timeout per remaining question.
const MAX_CONSECUTIVE_FAILURES: usize = 5;

#[derive(Deserialize, Clone, Debug)]
pub struct Kind {
    pub max_tokens: u32,
    pub instruction: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Expect {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Key {
    One(String),
    Any(Vec<String>),
}

#[derive(Deserialize, Clone, Debug)]
pub struct Item {
    pub id: String,
    pub category: String,
    pub kind: String,
    pub prompt: String,
    #[serde(default)]
    pub choices: Vec<String>,
    pub answer: Option<Key>,
    pub toolset: Option<String>,
    pub expect: Option<Expect>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Bank {
    pub version: String,
    pub categories: BTreeMap<String, usize>,
    pub kinds: BTreeMap<String, Kind>,
    pub toolsets: BTreeMap<String, Value>,
    pub items: Vec<Item>,
}

pub fn bank() -> Bank {
    serde_json::from_str(BANK).expect("data/quality/v1.json")
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn bank_sha256() -> String {
    hex(BANK.as_bytes())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    Correct,
    Wrong,
    Unparseable,
    RequestFailed,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Outcome::Correct => "correct",
            Outcome::Wrong => "wrong",
            Outcome::Unparseable => "unparseable",
            Outcome::RequestFailed => "request_failed",
        }
    }
}

/// The value of the single, final `Answer:` line, or nothing.
pub fn extract(reply: &str) -> Option<String> {
    let lines: Vec<String> = reply.lines().map(|l| l.replace('*', "").trim().to_string()).filter(|l| !l.is_empty()).collect();
    let value = |l: &str| l.get(..7).filter(|p| p.eq_ignore_ascii_case("answer:")).map(|_| l[7..].trim().to_string());
    if lines.iter().filter(|l| value(l).is_some()).count() != 1 {
        return None;
    }
    value(lines.last()?).filter(|v| !v.is_empty())
}

fn unwrap_pair(s: &str) -> &str {
    for q in ['`', '"', '\''] {
        if let Some(inner) = s.strip_prefix(q).and_then(|r| r.strip_suffix(q)) {
            return inner.trim();
        }
    }
    s
}

fn choice_letter(v: &str) -> Option<char> {
    let v = v.strip_suffix('.').unwrap_or(v);
    let v = v.strip_prefix('(').and_then(|r| r.strip_suffix(')')).unwrap_or(v);
    let mut chars = v.chars();
    let c = chars.next()?.to_ascii_uppercase();
    (chars.next().is_none() && ('A'..='D').contains(&c)).then_some(c)
}

/// Canonical decimal: no plus sign, no leading zeros, no trailing fraction zeros.
fn decimal(v: &str) -> Option<String> {
    let v = v.replace('\u{2212}', "-");
    let v = v.strip_suffix('.').unwrap_or(&v);
    let (negative, body) = match v.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, v.strip_prefix('+').unwrap_or(v)),
    };
    let (whole, fraction) = body.split_once('.').unwrap_or((body, ""));
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || (body.contains('.') && !digits(fraction)) {
        return None;
    }
    let whole = whole.trim_start_matches('0');
    let fraction = fraction.trim_end_matches('0');
    let mut out = if whole.is_empty() { "0".to_string() } else { whole.to_string() };
    if !fraction.is_empty() {
        out = format!("{out}.{fraction}");
    }
    Some(if negative && out != "0" { format!("-{out}") } else { out })
}

fn loose(v: &str) -> String {
    let v = unwrap_pair(v);
    let v = v.strip_suffix('.').unwrap_or(v);
    unwrap_pair(v).split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Grade a text reply against an item of kind choice, number, text or exact.
pub fn grade_text(item: &Item, reply: &str) -> Outcome {
    let (Some(value), Some(key)) = (extract(reply), &item.answer) else { return Outcome::Unparseable };
    let keys: Vec<&str> = match key {
        Key::One(k) => vec![k.as_str()],
        Key::Any(list) => list.iter().map(String::as_str).collect(),
    };
    let verdict = |hit: bool| if hit { Outcome::Correct } else { Outcome::Wrong };
    match item.kind.as_str() {
        "choice" => choice_letter(&value).map_or(Outcome::Unparseable, |c| verdict(keys.iter().any(|k| k.chars().eq([c])))),
        "number" => decimal(&value).map_or(Outcome::Unparseable, |n| verdict(keys.iter().any(|k| decimal(k).as_deref() == Some(n.as_str())))),
        "text" => match loose(&value) {
            v if v.is_empty() => Outcome::Unparseable,
            v => verdict(keys.iter().any(|k| loose(k) == v)),
        },
        "exact" => verdict(keys.contains(&unwrap_pair(&value))),
        _ => Outcome::Unparseable,
    }
}

fn same_argument(want: &Value, got: &Value) -> bool {
    match (want, got) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::String(a), Value::String(b)) => a.trim() == b.trim(),
        (Value::Bool(a), Value::Bool(b)) => a == b,
        _ => false,
    }
}

/// Name and raw arguments of each tool call in an assistant message. Both the OpenAI shape
/// (`function.name`, `function.arguments`) and a flat `name` / `arguments` are read.
fn tool_calls(message: &Value) -> Vec<(String, Value)> {
    let part = |call: &Value, field: &str| if call["function"].is_object() { call["function"][field].clone() } else { call[field].clone() };
    message["tool_calls"].as_array().into_iter().flatten().map(|c| (part(c, "name").as_str().unwrap_or("").to_string(), part(c, "arguments"))).collect()
}

pub fn grade_tool(item: &Item, message: &Value) -> Outcome {
    let (calls, Some(expect)) = (tool_calls(message), &item.expect) else { return Outcome::Unparseable };
    let [(name, raw)] = calls.as_slice() else { return Outcome::Unparseable };
    let parsed = match raw {
        Value::String(text) => serde_json::from_str::<Value>(text).ok(),
        other => Some(other.clone()),
    };
    let Some(Value::Object(args)) = parsed else { return Outcome::Unparseable };
    let equal = args.len() == expect.arguments.len() && expect.arguments.iter().all(|(k, want)| args.get(k).is_some_and(|got| same_argument(want, got)));
    if name == &expect.name && equal { Outcome::Correct } else { Outcome::Wrong }
}

/// The request for one item. Sampling matches `client::chat_payload`, without `ignore_eos`.
pub fn payload(bank: &Bank, item: &Item) -> Result<Value> {
    let kind = bank.kinds.get(&item.kind).with_context(|| format!("{}: unknown kind {}", item.id, item.kind))?;
    let mut question = item.prompt.clone();
    for (letter, text) in ["A", "B", "C", "D"].iter().zip(&item.choices) {
        question.push_str(&format!("\n{letter}. {text}"));
    }
    let mut p = json!({
        "messages": [{"role": "user", "content": format!("{}\n\n{question}", kind.instruction)}],
        "stream": false,
        "max_tokens": kind.max_tokens,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "cache_prompt": false,
        "id_slot": 0,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(set) = &item.toolset {
        p["tools"] = bank.toolsets.get(set).with_context(|| format!("{}: unknown toolset {set}", item.id))?.clone();
        p["tool_choice"] = json!(TOOL_CHOICE);
        p["parallel_tool_calls"] = json!(false);
    }
    Ok(crate::client::adapt(&crate::client::profile(), p))
}

/// One request. The error is the named reason recorded for the question.
fn send(port: u16, body: &Value, timeout: Duration) -> std::result::Result<Value, &'static str> {
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(timeout).build();
    let begin = Instant::now();
    let response = match agent.post(&crate::client::chat_url(port, &crate::client::profile())).send_json(body) {
        Ok(r) => r,
        Err(ureq::Error::Status(..)) => return Err("http_error"),
        Err(_) if begin.elapsed() >= timeout => return Err("request_timeout"),
        Err(_) => return Err("connection_error"),
    };
    let doc: Value = match response.into_json() {
        Ok(d) => d,
        Err(_) if begin.elapsed() >= timeout => return Err("request_timeout"),
        Err(_) => return Err("bad_response"),
    };
    if doc["choices"][0]["message"].is_object() { Ok(doc) } else { Err("bad_response") }
}

/// Ask every question on a running server and grade the replies. Never fails: a request that
/// does not come back is counted under its reason and the question is not asked again.
pub fn run_on(port: u16, bank: &Bank, raw_log: Option<&Path>, timeout: Duration) -> Value {
    let mut log = raw_log.and_then(|p| std::fs::File::create(p).ok());
    let mut questions: Vec<Value> = Vec::new();
    let mut streak = 0usize;
    let mut aborted = false;
    let mut truncated = 0usize;
    let mut live: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    crate::ui::board("quality", "correct of asked", &bank.categories.keys().cloned().collect::<Vec<_>>());
    for item in &bank.items {
        let mut row = json!({"id": item.id, "category": item.category});
        let reply = if aborted { Err("skipped_after_repeated_failures") } else { payload(bank, item).map_err(|_| "bad_item").and_then(|p| send(port, &p, timeout)) };
        let outcome = match &reply {
            Err(reason) => {
                row["failure"] = json!(reason);
                streak += 1;
                aborted |= streak >= MAX_CONSECUTIVE_FAILURES;
                Outcome::RequestFailed
            }
            Ok(doc) => {
                streak = 0;
                let message = &doc["choices"][0]["message"];
                let text = message["content"].as_str().unwrap_or("");
                // Call ids are random, so only names and arguments are hashed.
                let calls: String = tool_calls(message).iter().map(|(n, a)| format!("\n{n}\n{}", a.as_str().map_or_else(|| a.to_string(), str::to_string))).collect();
                row["reply_sha256"] = json!(hex(format!("{text}{calls}").as_bytes()));
                truncated += (doc["choices"][0]["finish_reason"] == "length") as usize;
                let outcome = if item.kind == "tool" { grade_tool(item, message) } else { grade_text(item, text) };
                if let Some(f) = log.as_mut() {
                    let _ = writeln!(f, "{}", json!({"id": item.id, "outcome": outcome.name(), "finish_reason": doc["choices"][0]["finish_reason"], "message": message}));
                }
                outcome
            }
        };
        row["outcome"] = json!(outcome.name());
        let seen = live.entry(item.category.clone()).or_default();
        seen.1 += 1;
        seen.0 += usize::from(outcome.name() == Outcome::Correct.name());
        let whole = bank.items.iter().filter(|i| i.category == item.category).count();
        crate::ui::board_row(&item.category, Some(seen.0 as f64 / seen.1 as f64), &format!("{} of {}", seen.0, seen.1), if seen.1 >= whole { 2 } else { 1 });
        questions.push(row);
    }
    let tally = |category: Option<&str>| {
        let mine: Vec<&Value> = questions.iter().filter(|q| category.map_or(true, |c| q["category"] == c)).collect();
        let count = |o: Outcome| mine.iter().filter(|q| q["outcome"] == o.name()).count();
        json!({"items": mine.len(), "correct": count(Outcome::Correct), "wrong": count(Outcome::Wrong), "unparseable": count(Outcome::Unparseable), "request_failed": count(Outcome::RequestFailed)})
    };
    let categories: Map<String, Value> = bank.categories.keys().map(|c| (c.clone(), tally(Some(c)))).collect();
    let overall = tally(None);
    let mut failures: BTreeMap<String, usize> = BTreeMap::new();
    for q in &questions {
        if let Some(reason) = q["failure"].as_str() {
            *failures.entry(reason.to_string()).or_default() += 1;
        }
    }
    let mut out = json!({
        "status": "complete",
        "set": {"version": bank.version, "sha256": bank_sha256(), "items": bank.items.len()},
        "sampling": {"temperature": TEMPERATURE, "seed": SEED, "thinking": false, "stream": false, "tool_choice": TOOL_CHOICE},
        "score": overall["correct"].as_f64().unwrap_or(0.0) / (bank.items.len().max(1) as f64),
        "overall": overall,
        "categories": categories,
        "request_failures": failures,
        "truncated_replies": truncated,
        "questions": questions,
    });
    if aborted {
        out["status"] = json!("failed");
        out["failure"] = json!("request_failures");
        out["detail"] = json!(format!("{MAX_CONSECUTIVE_FAILURES} requests in a row failed; the remaining questions were not asked"));
    }
    out
}

/// Launch the server for this cell and run the whole set. `--jinja` is passed explicitly because
/// tool calls go through the model's chat template; it is the default at the pinned release.
pub fn run(ctx: &Ctx, tag: &str) -> Result<Value> {
    let bank = bank();
    let params = ServerParams { jinja: true, ..Default::default() };
    let (server, _) = start(ctx, &format!("{tag}-quality"), &params)?;
    let mut out = run_on(server.port, &bank, Some(&ctx.logs.join(format!("{tag}-quality-replies.jsonl"))), REQUEST_TIMEOUT);
    out["launch_flags"] = json!(["--jinja"]);
    let o = &out["overall"];
    crate::say!("  {tag} quality: {}/{} correct, {} wrong, {} unparseable, {} failed requests", o["correct"], o["items"], o["wrong"], o["unparseable"], o["request_failed"]);
    Ok(out)
}

pub struct Agreement {
    pub compared: usize,
    /// Ids of the questions graded differently by the two backends.
    pub outcome_differs: Vec<String>,
    /// Questions where both replied and the reply text was not byte-identical.
    pub text_differs: usize,
}

/// Compare the per-question outcomes of two cells that ran the same set. Nothing when the sets differ.
pub fn agreement(a: &Value, b: &Value) -> Option<Agreement> {
    if a["set"]["sha256"].as_str()? != b["set"]["sha256"].as_str()? {
        return None;
    }
    let theirs: BTreeMap<&str, &Value> = b["questions"].as_array()?.iter().filter_map(|q| Some((q["id"].as_str()?, q))).collect();
    let mut out = Agreement { compared: 0, outcome_differs: Vec::new(), text_differs: 0 };
    for q in a["questions"].as_array()? {
        let Some(other) = q["id"].as_str().and_then(|id| theirs.get(id)) else { continue };
        out.compared += 1;
        if q["outcome"] != other["outcome"] {
            out.outcome_differs.push(q["id"].as_str().unwrap_or("").to_string());
        }
        if q["reply_sha256"].is_string() && other["reply_sha256"].is_string() && q["reply_sha256"] != other["reply_sha256"] {
            out.text_differs += 1;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::Read;
    use std::net::TcpListener;

    fn item(kind: &str, answer: Value) -> Item {
        serde_json::from_value(json!({"id": "t", "category": "logic", "kind": kind, "prompt": "?", "answer": answer})).unwrap()
    }

    #[test]
    fn extraction_needs_one_final_answer_line() {
        assert_eq!(extract("Answer: B").as_deref(), Some("B"));
        assert_eq!(extract("17 × 23 = 340 + 51\n\n**Answer:** 391\n\n").as_deref(), Some("391"));
        assert_eq!(extract("  answer:   cara  ").as_deref(), Some("cara"));
        // Adversarial replies: every one of these is unparseable.
        for bad in [
            "",
            "B",
            "The answer is B",
            "Answer B",
            "Answer:",
            "Answer: A\nAnswer: B",
            "Answer: A\nOn reflection it is B.\nAnswer: B",
            "Answer: B\nBecause Tokyo is the capital.",
            "I think Answer: B",
            "Final Answer: B",
            "Antwort: B",
        ] {
            assert_eq!(extract(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn choices_are_one_letter() {
        let it = item("choice", json!("B"));
        for good in ["Answer: B", "Answer: b", "Answer: (B)", "Answer: B.", "**Answer: B**"] {
            assert_eq!(grade_text(&it, good), Outcome::Correct, "{good}");
        }
        assert_eq!(grade_text(&it, "Answer: C"), Outcome::Wrong);
        for bad in ["Answer: B) Tokyo", "Answer: A or B", "Answer: A, B", "Answer: E", "Answer: Tokyo", "Answer: BB", "Answer: A\nAnswer: B", "B"] {
            assert_eq!(grade_text(&it, bad), Outcome::Unparseable, "{bad}");
        }
    }

    #[test]
    fn numbers_compare_as_decimals() {
        let it = item("number", json!("12"));
        for good in ["Answer: 12", "Answer: 12.0", "Answer: 12.", "Answer: +12", "Answer: 012", "8 × 1.5 = 12\nAnswer: 12.00"] {
            assert_eq!(grade_text(&it, good), Outcome::Correct, "{good}");
        }
        assert_eq!(grade_text(&it, "Answer: 13"), Outcome::Wrong);
        assert_eq!(grade_text(&it, "Answer: 1.2"), Outcome::Wrong);
        for bad in ["Answer: 12 km", "Answer: twelve", "Answer: 1,200", "Answer: $12", "Answer: 12/1", "Answer: 1e1", "Answer: .5", "Answer: 12..", "Answer: -"] {
            assert_eq!(grade_text(&it, bad), Outcome::Unparseable, "{bad}");
        }
        assert_eq!(grade_text(&item("number", json!("-25")), "Answer: \u{2212}25"), Outcome::Correct);
        assert_eq!(grade_text(&item("number", json!("3.75")), "Answer: 3.750"), Outcome::Correct);
        assert_eq!(grade_text(&item("number", json!("3.75")), "Answer: 3.57"), Outcome::Wrong);
        assert_eq!(decimal("-0.0").as_deref(), Some("0"));
    }

    #[test]
    fn text_is_loose_and_exact_is_not() {
        let word = item("text", json!(["wednesday"]));
        for good in ["Answer: Wednesday", "Answer: wednesday.", "Answer: \"Wednesday\"", "Tuesday is today.\nAnswer:  WEDNESDAY"] {
            assert_eq!(grade_text(&word, good), Outcome::Correct, "{good}");
        }
        assert_eq!(grade_text(&word, "Answer: Thursday"), Outcome::Wrong);
        assert_eq!(grade_text(&word, "Answer: Wednesday, I think"), Outcome::Wrong);
        assert_eq!(grade_text(&word, "Answer: \"\""), Outcome::Unparseable);
        let printed = item("exact", json!("RAD"));
        assert_eq!(grade_text(&printed, "Answer: RAD"), Outcome::Correct);
        assert_eq!(grade_text(&printed, "Answer: `RAD`"), Outcome::Correct);
        assert_eq!(grade_text(&printed, "Answer: rad"), Outcome::Wrong);
        assert_eq!(grade_text(&printed, "Answer: RAD."), Outcome::Wrong);
        assert_eq!(grade_text(&printed, "RAD"), Outcome::Unparseable);
    }

    fn tool_item() -> Item {
        serde_json::from_value(json!({"id": "t", "category": "tool", "kind": "tool", "prompt": "?", "toolset": "home",
            "expect": {"name": "set_thermostat", "arguments": {"room": "bedroom", "celsius": 21}}}))
        .unwrap()
    }

    fn call(name: &str, arguments: Value) -> Value {
        json!({"id": "call_x", "type": "function", "function": {"name": name, "arguments": arguments}})
    }

    #[test]
    fn tool_calls_are_checked_by_name_and_arguments() {
        let it = tool_item();
        let msg = |calls: Value| json!({"role": "assistant", "content": null, "tool_calls": calls});
        let good = "{\"room\": \"bedroom\", \"celsius\": 21}";
        assert_eq!(grade_tool(&it, &msg(json!([call("set_thermostat", json!(good))]))), Outcome::Correct);
        assert_eq!(grade_tool(&it, &msg(json!([call("set_thermostat", json!({"celsius": 21.0, "room": " bedroom "}))]))), Outcome::Correct);
        assert_eq!(grade_tool(&it, &msg(json!([{"name": "set_thermostat", "arguments": good}]))), Outcome::Correct, "flat shape");
        for wrong in [
            call("set_light", json!(good)),
            call("set_thermostat", json!({"room": "kitchen", "celsius": 21})),
            call("set_thermostat", json!({"room": "bedroom", "celsius": "21"})),
            call("set_thermostat", json!({"room": "Bedroom", "celsius": 21})),
            call("set_thermostat", json!({"room": "bedroom"})),
            call("set_thermostat", json!({"room": "bedroom", "celsius": 21, "fan": true})),
        ] {
            assert_eq!(grade_tool(&it, &msg(json!([wrong.clone()]))), Outcome::Wrong, "{wrong}");
        }
        for unparseable in [
            json!({"role": "assistant", "content": "I set the bedroom to 21."}),
            msg(json!([])),
            msg(json!([call("set_thermostat", json!(good)), call("set_thermostat", json!(good))])),
            msg(json!([call("set_thermostat", json!("{\"room\": \"bedroom\", "))])),
            msg(json!([call("set_thermostat", json!("[21]"))])),
            msg(json!([call("set_thermostat", Value::Null)])),
        ] {
            assert_eq!(grade_tool(&it, &unparseable), Outcome::Unparseable, "{unparseable}");
        }
    }

    #[test]
    fn bank_is_well_formed() {
        let b = bank();
        assert_eq!((b.version.as_str(), b.items.len(), bank_sha256().len()), ("v1", 150, 64));
        assert_eq!(b.categories.keys().map(String::as_str).collect::<BTreeSet<_>>(), CATEGORIES.into_iter().collect());
        for c in CATEGORIES {
            assert_eq!(b.categories[c], 30, "documented count for {c}");
            assert_eq!(b.items.iter().filter(|i| i.category == c).count(), 30, "items in {c}");
        }
        assert_eq!(b.items.iter().map(|i| i.id.as_str()).collect::<BTreeSet<_>>().len(), 150, "ids are unique");
        assert_eq!(b.items.iter().map(|i| i.prompt.as_str()).collect::<BTreeSet<_>>().len(), 150, "prompts are unique");
        let doc: Value = serde_json::from_str(BANK).unwrap();
        assert!(doc["provenance"].as_str().unwrap().contains("written for radeon-bench") && doc["licence"].as_str().unwrap().starts_with("MIT"));
        for it in &b.items {
            let id = &it.id;
            assert!(id.starts_with(&format!("{}-", it.category)) && b.kinds.contains_key(&it.kind), "{id}");
            assert!(payload(&b, it).is_ok(), "{id}");
            if it.kind == "tool" {
                // The key must name a tool of the item's toolset and fill exactly its parameters.
                let expect = it.expect.as_ref().unwrap_or_else(|| panic!("{id} has no key"));
                let tools = b.toolsets[it.toolset.as_ref().unwrap()].as_array().unwrap();
                assert!(tools.len() >= 4, "{id}");
                let spec = tools.iter().find(|t| t["function"]["name"] == expect.name.as_str()).unwrap_or_else(|| panic!("{id}: unknown tool"));
                let props = spec["function"]["parameters"]["properties"].as_object().unwrap();
                assert_eq!(props.keys().collect::<Vec<_>>(), expect.arguments.keys().collect::<Vec<_>>(), "{id}");
                for (k, v) in &expect.arguments {
                    assert!(props[k]["enum"].as_array().map_or(true, |e| e.contains(v)), "{id} {k}");
                }
                let perfect = json!({"tool_calls": [call(&expect.name, json!(Value::Object(expect.arguments.clone()).to_string()))]});
                assert_eq!(grade_tool(it, &perfect), Outcome::Correct, "{id}");
                continue;
            }
            assert!(it.toolset.is_none() && it.expect.is_none(), "{id}");
            let keys = match it.answer.clone().unwrap_or_else(|| panic!("{id} has no key")) {
                Key::One(k) => vec![k],
                Key::Any(list) => list,
            };
            assert!(!keys.is_empty() && keys.iter().all(|k| !k.is_empty() && !k.contains('*') && !k.contains('\n') && k.trim() == k), "{id}");
            match it.kind.as_str() {
                "choice" => {
                    assert_eq!(it.choices.len(), 4, "{id}");
                    assert_eq!(it.choices.iter().collect::<BTreeSet<_>>().len(), 4, "{id}: options are distinct");
                    assert!(matches!(keys[0].as_str(), "A" | "B" | "C" | "D"), "{id}");
                }
                "number" => assert_eq!(decimal(&keys[0]).as_deref(), Some(keys[0].as_str()), "{id}: key is canonical"),
                "text" => assert!(keys.iter().all(|k| &loose(k) == k), "{id}: keys are normalised"),
                "exact" => assert!(!keys[0].ends_with('.') && unwrap_pair(&keys[0]) == keys[0], "{id}"),
                other => panic!("{id}: kind {other}"),
            }
            assert!(it.kind == "choice" || it.choices.is_empty(), "{id}");
            // The key written in the required format is graded correct by its own grader.
            assert_eq!(grade_text(it, &format!("Answer: {}", keys[0])), Outcome::Correct, "{id}");
        }
        let letters = |l: &str| b.items.iter().filter(|i| matches!(&i.answer, Some(Key::One(k)) if k == l) && i.kind == "choice").count();
        assert!(["A", "B", "C", "D"].iter().all(|l| letters(l) >= 7), "answer letters are balanced");
    }

    /// In-process stand-in for llama-server: answers each request from the bank's own key, except
    /// for the ids listed in `script`. Serves until the test process ends.
    fn fake(script: Vec<(&'static str, &'static str)>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let b = bank();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut s = stream.unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 8192];
                let body = loop {
                    let k = s.read(&mut buf).unwrap();
                    assert!(k > 0, "request ended early");
                    seen.extend_from_slice(&buf[..k]);
                    let Some(split) = seen.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    let head = String::from_utf8_lossy(&seen[..split]).to_ascii_lowercase();
                    let length: usize = head.lines().find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap();
                    if seen.len() >= split + 4 + length {
                        break seen[split + 4..].to_vec();
                    }
                };
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!((&request["temperature"], &request["seed"], &request["stream"]), (&json!(0.0), &json!(8050), &json!(false)));
                assert_eq!(request["chat_template_kwargs"]["enable_thinking"], false);
                assert!(request.get("ignore_eos").is_none());
                let content = request["messages"][0]["content"].as_str().unwrap();
                let it = b.items.iter().find(|i| content.contains(&i.prompt)).expect("a question from the bank");
                assert_eq!(request["tools"].is_array(), it.kind == "tool", "{}", it.id);
                assert_eq!(request["max_tokens"], b.kinds[&it.kind].max_tokens);
                let key = match &it.answer {
                    Some(Key::One(k)) => k.clone(),
                    Some(Key::Any(list)) => list[0].clone(),
                    None => String::new(),
                };
                let mode = script.iter().find(|(id, _)| *id == it.id).map_or("right", |(_, m)| m);
                let message = match (mode, &it.expect) {
                    ("http500", _) => {
                        s.write_all(b"HTTP/1.0 500 X\r\nContent-Length: 0\r\n\r\n").unwrap();
                        continue;
                    }
                    ("garbage", _) => {
                        s.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n{\"choices\": [").unwrap();
                        continue;
                    }
                    ("wrong", Some(e)) => json!({"role": "assistant", "content": null, "tool_calls": [call(&format!("{}_x", e.name), json!("{}"))]}),
                    ("wrong", None) if it.kind == "choice" => json!({"role": "assistant", "content": if key == "A" { "Answer: B" } else { "Answer: A" }}),
                    ("wrong", None) => json!({"role": "assistant", "content": "Answer: 987654"}),
                    ("unparseable", _) => json!({"role": "assistant", "content": format!("It is {key}, or maybe not.")}),
                    (_, Some(e)) => json!({"role": "assistant", "content": null, "tool_calls": [call(&e.name, json!(Value::Object(e.arguments.clone()).to_string()))]}),
                    (_, None) => json!({"role": "assistant", "content": format!("Short working.\nAnswer: {key}")}),
                };
                let reply = json!({"choices": [{"index": 0, "finish_reason": if it.kind == "tool" { "tool_calls" } else { "stop" }, "message": message}], "usage": {"prompt_tokens": 9, "completion_tokens": 5}}).to_string();
                s.write_all(format!("HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{reply}", reply.len()).as_bytes()).unwrap();
            }
        });
        port
    }

    #[test]
    fn end_to_end_against_a_fake_server() {
        let b = bank();
        let t = Duration::from_secs(10);
        let log = std::env::temp_dir().join(format!("amd-ai-bench-quality-{}.jsonl", std::process::id()));
        let clean = run_on(fake(vec![]), &b, Some(&log), t);
        assert_eq!((clean["status"].as_str(), clean["overall"]["correct"].as_u64(), clean["score"].as_f64()), (Some("complete"), Some(150), Some(1.0)));
        assert_eq!(clean["set"], json!({"version": "v1", "sha256": bank_sha256(), "items": 150}));
        assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 150, "raw replies stay in the local log");
        let _ = std::fs::remove_file(&log);
        // The result holds hashes, never the replies.
        let q = &clean["questions"][0];
        assert_eq!((q["id"].as_str(), q["outcome"].as_str(), q["reply_sha256"].as_str().map(str::len)), (Some("knowledge-01"), Some("correct"), Some(64)));
        assert!(!clean.to_string().contains("Short working") && q.get("message").is_none());

        let script = vec![("knowledge-02", "wrong"), ("maths-03", "unparseable"), ("logic-04", "http500"), ("code-05", "garbage"), ("code-27", "wrong"), ("tool-06", "wrong"), ("tool-07", "unparseable")];
        let mixed = run_on(fake(script), &b, None, t);
        assert_eq!(mixed["status"], "complete");
        assert_eq!(mixed["overall"], json!({"items": 150, "correct": 143, "wrong": 3, "unparseable": 2, "request_failed": 2}));
        assert_eq!(mixed["categories"]["code"], json!({"items": 30, "correct": 28, "wrong": 1, "unparseable": 0, "request_failed": 1}));
        assert_eq!(mixed["categories"]["tool"], json!({"items": 30, "correct": 28, "wrong": 1, "unparseable": 1, "request_failed": 0}));
        assert_eq!(mixed["request_failures"], json!({"bad_response": 1, "http_error": 1}));
        let failed = mixed["questions"].as_array().unwrap().iter().find(|q| q["id"] == "logic-04").unwrap();
        assert_eq!((failed["outcome"].as_str(), failed["failure"].as_str(), failed.get("reply_sha256")), (Some("request_failed"), Some("http_error"), None));

        let a = agreement(&clean, &mixed).unwrap();
        assert_eq!((a.compared, a.outcome_differs.len(), a.text_differs), (150, 7, 5));
        assert!(a.outcome_differs.contains(&"tool-07".to_string()));
        assert_eq!(agreement(&clean, &clean).unwrap().outcome_differs.len(), 0);
        let mut other = clean.clone();
        other["set"]["sha256"] = json!("0".repeat(64));
        assert!(agreement(&clean, &other).is_none(), "different sets are not compared");
    }

    #[test]
    fn a_dead_server_is_reported_not_retried() {
        let dead = run_on(1, &bank(), None, Duration::from_secs(5));
        assert_eq!((dead["status"].as_str(), dead["failure"].as_str()), (Some("failed"), Some("request_failures")));
        assert_eq!(dead["overall"]["request_failed"], 150);
        assert_eq!(dead["request_failures"], json!({"connection_error": 5, "skipped_after_repeated_failures": 145}));
    }
}
