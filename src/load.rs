//! Closed-loop load: each of N workers sends its next request as soon as the previous one ends.

use crate::client::Record;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Run `concurrency` workers for warmup + duration. Requests in flight at the end finish.
/// `send` receives the request index and the instant that record times are measured from.
pub fn closed_loop<F>(send: F, concurrency: u32, duration: Duration, warmup: Duration) -> Vec<Record>
where
    F: Fn(u32, Instant) -> Record + Sync,
{
    let origin = Instant::now();
    let stop_at = origin + warmup + duration;
    let counter = AtomicU32::new(0);
    let records = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let (send, counter, records) = (&send, &counter, &records);
        for worker in 0..concurrency {
            scope.spawn(move || {
                crate::ui::set_slot(worker as usize);
                while Instant::now() < stop_at {
                    let index = counter.fetch_add(1, Ordering::SeqCst);
                    let mut r = send(index, origin);
                    r.warmup = r.start.map_or(true, |s| s < warmup.as_secs_f64());
                    r.concurrency = Some(concurrency);
                    records.lock().unwrap().push((index, r));
                }
            });
        }
    });
    let mut rows = records.into_inner().unwrap();
    rows.sort_by_key(|(i, _)| *i);
    rows.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
