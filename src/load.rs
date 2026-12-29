//! Closed-loop load: each of N workers sends its next request as soon as the previous one ends.
//!
//! A level is counted in a window that opens once the load has settled and stays open until
//! enough has happened in it:
//! - the workers start one after another over the first half of the warm-up, so that they do
//!   not all read their prompts at the same moment;
//! - the warm-up ends at its planned time, or when N requests have finished if that is later:
//!   by then each user has, on average, been through one request;
//! - the window lasts its planned time and until N more requests have finished inside it, but
//!   the whole level never takes more than `STRETCH` times its plan. A level that runs out of
//!   time first has too few requests to give a total, and says so;
//! - the total counts every reply token written inside the window, by requests that started
//!   before it or ended after it too, taking each reply as written evenly from its first token
//!   to its end.
//!
//! Results written before this method (`METHOD` 1) opened the window at a fixed time, counted
//! only the requests that started in it, and took no minimum.

use crate::client::Record;
use crate::metrics;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How levels are counted; stored with every run as `method_version`.
pub const METHOD: u32 = 2;

/// The longest a level may take, as a multiple of its planned warm-up and window.
pub const STRETCH: u32 = 2;

/// Failed requests in a row, across all workers, after which a level stops: a server that
/// turns every request away answers at once, and the workers would otherwise send thousands.
pub fn failures_to_stop(concurrency: u32) -> u32 {
    (2 * concurrency).max(10)
}

/// How long a worker waits after a failed request before it sends the next one.
const AFTER_FAILURE: Duration = Duration::from_millis(200);

/// One level of closed-loop load: its requests and the window its totals are counted in.
#[derive(Debug, Clone)]
pub struct Level {
    pub rows: Vec<Record>,
    pub concurrency: u32,
    /// Seconds since the level began.
    pub from: f64,
    pub to: f64,
    /// The level ran out of time before N requests had finished inside the window.
    pub cut_short: bool,
    /// The longest the level was allowed to take, in seconds.
    pub limit: f64,
    /// The level stopped after `failures_to_stop` failed requests in a row.
    pub gave_up: bool,
}

/// When the warm-up and the window end, from the end times of the requests that succeeded so
/// far, in order. Nothing while that is not known yet.
fn bounds(ends: &[f64], n: usize, warmup: f64, duration: f64) -> (Option<f64>, Option<f64>) {
    let n = n.max(1);
    let warm = (ends.len() >= n).then(|| warmup.max(ends[n - 1]));
    let to = warm.and_then(|w| {
        let after: Vec<f64> = ends.iter().copied().filter(|e| *e > w).collect();
        (after.len() >= n).then(|| (w + duration).max(after[n - 1]))
    });
    (warm, to)
}

/// Run `concurrency` workers until the window has closed (see the module notes). Requests in
/// flight when it closes finish. `send` receives the request index and the instant that record
/// times are measured from. The level stops early after `failures_to_stop` failed requests in a
/// row.
pub fn closed_loop<F>(send: F, concurrency: u32, duration: Duration, warmup: Duration) -> Level
where
    F: Fn(u32, Instant) -> Record + Sync,
{
    let origin = Instant::now();
    let (n, w, d) = (concurrency.max(1) as usize, warmup.as_secs_f64(), duration.as_secs_f64());
    let limit = (w + d) * STRETCH as f64;
    let counter = AtomicU32::new(0);
    let in_a_row = AtomicU32::new(0);
    let stopped = AtomicBool::new(false);
    let records = Mutex::new(Vec::new());
    let ends: Mutex<Vec<f64>> = Mutex::new(Vec::new());
    let quit_at: Mutex<Option<f64>> = Mutex::new(None);
    std::thread::scope(|scope| {
        let (send, counter, records, in_a_row, stopped, ends, quit_at) = (&send, &counter, &records, &in_a_row, &stopped, &ends, &quit_at);
        for worker in 0..concurrency {
            scope.spawn(move || {
                crate::ui::set_slot(worker as usize);
                std::thread::sleep(warmup.mul_f64(worker as f64 / (2.0 * n as f64)));
                loop {
                    let now = origin.elapsed().as_secs_f64();
                    let closed = bounds(&ends.lock().unwrap(), n, w, d).1.is_some_and(|to| now >= to);
                    if closed || now >= limit || stopped.load(Ordering::SeqCst) {
                        let mut q = quit_at.lock().unwrap();
                        *q = Some(q.map_or(now, |t| t.min(now)));
                        break;
                    }
                    let index = counter.fetch_add(1, Ordering::SeqCst);
                    let mut r = send(index, origin);
                    r.concurrency = Some(concurrency);
                    let ok = r.ok;
                    if let (true, Some(end)) = (ok, r.end) {
                        let mut e = ends.lock().unwrap();
                        let at = e.partition_point(|x| *x <= end);
                        e.insert(at, end);
                    }
                    records.lock().unwrap().push((index, r));
                    if ok {
                        in_a_row.store(0, Ordering::SeqCst);
                    } else {
                        if in_a_row.fetch_add(1, Ordering::SeqCst) + 1 >= failures_to_stop(concurrency) {
                            stopped.store(true, Ordering::SeqCst);
                        }
                        std::thread::sleep(AFTER_FAILURE);
                    }
                }
            });
        }
    });
    let (warm, to) = bounds(&ends.into_inner().unwrap(), n, w, d);
    let from = warm.unwrap_or(w);
    let quit = quit_at.into_inner().unwrap().unwrap_or(limit);
    let mut rows = records.into_inner().unwrap();
    rows.sort_by_key(|(i, _)| *i);
    let rows: Vec<Record> = rows
        .into_iter()
        .map(|(_, mut r)| {
            r.warmup = r.start.map_or(true, |s| s < from);
            r
        })
        .collect();
    Level { rows, concurrency, from, to: to.unwrap_or(quit).max(from), cut_short: to.is_none(), limit, gave_up: stopped.into_inner() }
}

impl Level {
    /// Requests that succeeded and ended inside the window.
    pub fn finished(&self) -> usize {
        self.rows.iter().filter(|r| r.ok && r.end.is_some_and(|e| e > self.from && e <= self.to)).count()
    }

    /// Reply tokens written inside the window, each reply taken as written evenly from its first
    /// token to its end.
    pub fn tokens(&self) -> f64 {
        written(&self.rows, self.from, self.to)
    }

    /// The level as stored with a cell: its status, the usual aggregate of the requests that
    /// started inside the window with the totals counted over the window, and the window.
    pub fn entry(&self) -> Value {
        let refs: Vec<&Record> = self.rows.iter().collect();
        let mut agg = metrics::aggregate(&refs);
        let (span, finished, tokens) = (self.to - self.from, self.finished(), self.tokens());
        let rate = (span > 0.0).then(|| tokens / span);
        agg.benchmark_duration = (span > 0.0).then_some(span);
        agg.request_throughput = (span > 0.0).then(|| finished as f64 / span);
        agg.output_token_throughput = rate;
        let mut e = outcome(&self.rows);
        if e["status"] == "complete" && (self.cut_short || finished < self.concurrency.max(1) as usize) {
            agg.output_token_throughput = None;
            let users = self.concurrency;
            let why = if self.gave_up { format!("the level stopped after {} failed requests in a row", failures_to_stop(users)) } else { format!("the level stopped at its limit of {:.0} s", self.limit) };
            e = json!({"status": "insufficient", "detail": format!(
                "{finished} request{} ended inside the window, fewer than the {users} user{}: {why}",
                if finished == 1 { "" } else { "s" }, if users == 1 { "" } else { "s" })});
        }
        let round = |x: f64, k: f64| (x * k).round() / k;
        e["window"] = json!({"from": round(self.from, 1000.0), "to": round(self.to, 1000.0), "finished": finished, "output_tokens": round(tokens, 10.0), "tokens_per_second": rate.map(|r| round(r, 1000.0))});
        e["aggregate"] = serde_json::to_value(&agg).unwrap_or(Value::Null);
        e["interactive_good_fraction"] = json!(metrics::good_fraction(&refs, &metrics::standard()));
        e
    }
}

/// Reply tokens of the successful requests written between `from` and `to`.
pub fn written(rows: &[Record], from: f64, to: f64) -> f64 {
    let mut total = 0.0;
    for r in rows.iter().filter(|r| r.ok) {
        let (Some(start), Some(end), Some(n)) = (r.start, r.end, r.output_sequence_length) else { continue };
        let first = start + r.time_to_first_token.unwrap_or(0.0).max(0.0);
        total += if end <= first {
            if first > from && first <= to { n as f64 } else { 0.0 }
        } else {
            n as f64 * ((end.min(to) - first.max(from)).max(0.0) / (end - first))
        };
    }
    total
}

/// The total tokens per second of a stored level, or nothing when it is not a result: the level
/// failed, or fewer requests than users ended inside its window. A level written before method
/// 2 has no window; the requests that started inside its window stand in for those that ended.
pub fn total(users: &str, level: &Value) -> Option<f64> {
    if too_few(users, level) || level["status"] == "failed" {
        return None;
    }
    level["aggregate"]["output_token_throughput"].as_f64().filter(|v| v.is_finite() && *v > 0.0)
}

/// A stored level in a few words, for the terminal: its total, "too few" or "failed".
pub fn brief(users: &str, level: &Value) -> String {
    match total(users, level) {
        Some(t) => format!("{t:.1}"),
        None if too_few(users, level) => "too few".into(),
        None if level["status"] == "failed" => "failed".into(),
        None => "-".into(),
    }
}

/// A level that ran, but with too few requests to give a total.
pub fn too_few(users: &str, level: &Value) -> bool {
    if level["status"] == "insufficient" {
        return true;
    }
    let Ok(n) = users.parse::<u64>() else { return false };
    if level["status"] == "failed" || level["aggregate"].is_null() {
        return false;
    }
    level["window"]["finished"].as_u64().or_else(|| level["aggregate"]["request_count"].as_u64()).is_some_and(|k| k < n)
}

/// The status of a level from its requests: failed, with the most common failure, when not
/// one request succeeded.
pub fn outcome(rows: &[Record]) -> Value {
    if rows.iter().any(|r| r.ok) || rows.is_empty() {
        return json!({"status": "complete"});
    }
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for r in rows {
        *kinds.entry(r.failure.as_deref().unwrap_or("unknown")).or_default() += 1;
    }
    let kind = kinds.iter().max_by_key(|(_, n)| **n).map_or("unknown", |(k, _)| *k);
    let status = rows.iter().find_map(|r| r.http_status).map_or(String::new(), |s| format!(" (HTTP {s})"));
    json!({"status": "failed", "failure": kind, "detail": format!("all {} requests failed{status}", rows.len())})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_server_that_turns_every_request_away_stops_the_level() {
        let sent = AtomicU32::new(0);
        let send = |_i: u32, origin: Instant| {
            sent.fetch_add(1, Ordering::SeqCst);
            let start = origin.elapsed().as_secs_f64();
            Record { ok: false, failure: Some("http_error".into()), http_status: Some(503), start: Some(start), end: Some(start), ..Default::default() }
        };
        let begin = Instant::now();
        let level = closed_loop(send, 8, Duration::from_secs(30), Duration::from_millis(80));
        assert!(begin.elapsed() < Duration::from_secs(5), "the level should stop early");
        let n = sent.load(Ordering::SeqCst);
        assert!(n >= failures_to_stop(8) && n <= failures_to_stop(8) + 8, "sent {n}");
        assert_eq!(level.rows.len() as u32, n);
        let o = level.entry();
        assert_eq!((o["status"].as_str(), o["failure"].as_str()), (Some("failed"), Some("http_error")));
        assert!(o["detail"].as_str().unwrap().contains("HTTP 503"));
        let mut mixed = level.rows.clone();
        mixed.push(Record { ok: true, ..Default::default() });
        assert_eq!(outcome(&mixed)["status"], "complete");
    }

    /// A stand-in server whose requests take `secs` each, writing `tokens` after a quarter of it.
    fn server(secs: f64, tokens: u64) -> impl Fn(u32, Instant) -> Record + Sync {
        move |_i: u32, origin: Instant| {
            let start = origin.elapsed().as_secs_f64();
            std::thread::sleep(Duration::from_secs_f64(secs));
            Record { ok: true, start: Some(start), end: Some(origin.elapsed().as_secs_f64()), time_to_first_token: Some(secs / 4.0), output_sequence_length: Some(tokens), ..Default::default() }
        }
    }

    #[test]
    fn the_window_opens_after_every_user_has_finished_once() {
        let level = closed_loop(server(0.05, 10), 3, Duration::from_millis(300), Duration::from_millis(120));
        assert!(level.rows.len() >= 15, "three workers should overlap, got {}", level.rows.len());
        assert!(level.rows.iter().any(|r| r.warmup) && level.rows.iter().any(|r| !r.warmup));
        assert!(level.rows.iter().all(|r| r.concurrency == Some(3)));
        assert!(!level.cut_short && level.from >= 0.12 && level.to >= level.from + 0.3, "{} {}", level.from, level.to);
        // The workers did not start at once.
        let mut starts: Vec<f64> = level.rows.iter().take(3).filter_map(|r| r.start).collect();
        starts.sort_by(f64::total_cmp);
        assert!(starts[2] - starts[0] >= 0.03, "{starts:?}");
        // Three workers writing 10 tokens every 0.05 s give about 600 tokens/s.
        let e = level.entry();
        assert_eq!(e["status"], "complete");
        let rate = e["aggregate"]["output_token_throughput"].as_f64().unwrap();
        assert!((rate - 600.0).abs() < 120.0, "{rate}");
        assert!(e["window"]["finished"].as_u64().unwrap() >= 3);
        assert_eq!(total("3", &e), Some(rate));
    }

    #[test]
    fn a_request_longer_than_the_level_leaves_it_with_too_few() {
        // Each request takes 0.5 s; the plan is 0.05 + 0.1 s, so the level may take 0.3 s.
        let begin = Instant::now();
        let level = closed_loop(server(0.5, 100), 4, Duration::from_millis(100), Duration::from_millis(50));
        assert!(begin.elapsed() < Duration::from_millis(1500), "{:?}", begin.elapsed());
        assert!(level.cut_short);
        let e = level.entry();
        assert_eq!(e["status"], "insufficient", "{e}");
        assert!(e["aggregate"]["output_token_throughput"].is_null());
        assert!(e["detail"].as_str().unwrap().contains("fewer than the 4 users"), "{e}");
        assert_eq!(total("4", &e), None);
        assert!(too_few("4", &e));
    }

    #[test]
    fn tokens_are_counted_where_they_were_written() {
        let r = |start: f64, first: f64, end: f64, n: u64| Record { ok: true, start: Some(start), end: Some(end), time_to_first_token: Some(first), output_sequence_length: Some(n), ..Default::default() };
        // Written evenly from 2 s to 12 s: half of it falls between 7 and 20.
        assert_eq!(written(&[r(0.0, 2.0, 12.0, 100)], 7.0, 20.0), 50.0);
        // Started before the window and ended after it: the part inside.
        assert_eq!(written(&[r(0.0, 0.0, 40.0, 400)], 10.0, 30.0), 200.0);
        // Failed requests write nothing that counts.
        assert_eq!(written(&[Record { ok: false, ..r(0.0, 0.0, 4.0, 40) }], 0.0, 10.0), 0.0);
    }

    #[test]
    fn levels_written_before_the_window_are_read_by_their_requests() {
        let old = |n: u64| json!({"status": "complete", "aggregate": {"request_count": n, "output_token_throughput": 14.0}});
        // Three requests for sixteen users is not a total; sixty-four is.
        assert!(too_few("16", &old(3)) && total("16", &old(3)).is_none());
        assert_eq!(total("32", &old(64)), Some(14.0));
        assert!(too_few("32", &old(0)));
        assert!(!too_few("8", &json!({"status": "failed", "failure": "out_of_memory"})));
        assert_eq!(total("8", &json!({"status": "failed", "aggregate": {"request_count": 20, "output_token_throughput": 9.0}})), None);
    }
}
