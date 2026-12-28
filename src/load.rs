//! Closed-loop load: each of N workers sends its next request as soon as the previous one ends.

use crate::client::Record;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Failed requests in a row, across all workers, after which a level stops: a server that
/// turns every request away answers at once, and the workers would otherwise send thousands.
pub fn failures_to_stop(concurrency: u32) -> u32 {
    (2 * concurrency).max(10)
}

/// How long a worker waits after a failed request before it sends the next one.
const AFTER_FAILURE: Duration = Duration::from_millis(200);

/// Run `concurrency` workers for warmup + duration. Requests in flight at the end finish.
/// `send` receives the request index and the instant that record times are measured from.
/// The level stops early after `failures_to_stop` failed requests in a row.
pub fn closed_loop<F>(send: F, concurrency: u32, duration: Duration, warmup: Duration) -> Vec<Record>
where
    F: Fn(u32, Instant) -> Record + Sync,
{
    let origin = Instant::now();
    let stop_at = origin + warmup + duration;
    let counter = AtomicU32::new(0);
    let in_a_row = AtomicU32::new(0);
    let stopped = AtomicBool::new(false);
    let records = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let (send, counter, records, in_a_row, stopped) = (&send, &counter, &records, &in_a_row, &stopped);
        for worker in 0..concurrency {
            scope.spawn(move || {
                crate::ui::set_slot(worker as usize);
                while Instant::now() < stop_at && !stopped.load(Ordering::SeqCst) {
                    let index = counter.fetch_add(1, Ordering::SeqCst);
                    let mut r = send(index, origin);
                    r.warmup = r.start.map_or(true, |s| s < warmup.as_secs_f64());
                    r.concurrency = Some(concurrency);
                    let ok = r.ok;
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
    let mut rows = records.into_inner().unwrap();
    rows.sort_by_key(|(i, _)| *i);
    rows.into_iter().map(|(_, r)| r).collect()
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
        let rows = closed_loop(send, 8, Duration::from_secs(30), Duration::from_secs(1));
        assert!(begin.elapsed() < Duration::from_secs(5), "the level should stop early");
        let n = sent.load(Ordering::SeqCst);
        assert!(n >= failures_to_stop(8) && n <= failures_to_stop(8) + 8, "sent {n}");
        assert_eq!(rows.len() as u32, n);
        let o = outcome(&rows);
        assert_eq!((o["status"].as_str(), o["failure"].as_str()), (Some("failed"), Some("http_error")));
        assert!(o["detail"].as_str().unwrap().contains("HTTP 503"));
        let mut mixed = rows.clone();
        mixed.push(Record { ok: true, ..Default::default() });
        assert_eq!(outcome(&mixed)["status"], "complete");
    }

    #[test]
    fn workers_overlap_and_warmup_is_flagged() {
        let send = |_i: u32, origin: Instant| {
            let start = origin.elapsed().as_secs_f64();
            std::thread::sleep(Duration::from_millis(50));
            Record { ok: true, start: Some(start), end: Some(origin.elapsed().as_secs_f64()), ..Default::default() }
        };
        let rows = closed_loop(send, 3, Duration::from_millis(300), Duration::from_millis(120));
        assert!(rows.len() >= 15, "three workers should overlap, got {}", rows.len());
        assert!(rows.iter().any(|r| r.warmup) && rows.iter().any(|r| !r.warmup));
        assert!(rows.iter().all(|r| r.concurrency == Some(3)));
    }
}
