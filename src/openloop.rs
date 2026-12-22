//! Open-loop load: requests leave at pre-generated Poisson arrival times whether or not earlier
//! ones have finished, so a saturated server shows up as a growing backlog instead of a
//! politely slowed client. Rates are multiples of what this cell served with one closed-loop
//! client, so "1×" means the same thing on a fast and on a slow machine.

use crate::client::{self, Record};
use crate::engine::{self, fail};
use crate::registry::{self, ServerParams, SEED};
use crate::report::{backend_name, chart, esc, fmt, table};
use crate::{ask, exact_prompt, metrics, plot, start, template_overhead, Ctx, CONCURRENCY_REQUEST};
use anyhow::Result;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Arrival rates as multiples of the single-client request rate.
pub const MULTIPLIERS: [f64; 4] = [0.25, 0.5, 1.0, 1.5];
/// Number of equal slices of the arrival window in the backlog series.
pub const BACKLOG_SLICES: usize = 30;
const MIN_SECONDS: f64 = 60.0;
const MAX_SECONDS: f64 = 600.0;

/// SplitMix64. Small, well known and enough for an arrival schedule; no dependency needed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1) with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Arrival offsets in seconds for a Poisson process of `rate` per second, fixed by the seed.
pub fn poisson_arrivals(rate: f64, duration: f64, seed: u64) -> Vec<f64> {
    let mut out = Vec::new();
    if !(rate > 0.0 && duration > 0.0 && rate.is_finite() && duration.is_finite()) {
        return out;
    }
    let (mut rng, mut t) = (Rng(seed), 0.0);
    loop {
        t += -(1.0 - rng.unit()).ln() / rate;
        if t >= duration {
            return out;
        }
        out.push(t);
    }
}

/// How requests are spaced in time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arrival {
    /// Random gaps with a steady average, as independent users produce. The default.
    Poisson,
    /// Evenly spaced, as a scheduled job produces.
    Constant,
    /// Starts from nothing and climbs steadily to twice the named rate, so the average is the
    /// named rate and the point where the machine falls behind shows inside one window.
    Ramp,
}

impl Arrival {
    pub fn name(self) -> &'static str {
        match self {
            Arrival::Poisson => "poisson",
            Arrival::Constant => "constant",
            Arrival::Ramp => "ramp",
        }
    }
    pub fn parse(s: &str) -> Result<Arrival, String> {
        match s {
            "poisson" => Ok(Arrival::Poisson),
            "constant" => Ok(Arrival::Constant),
            "ramp" => Ok(Arrival::Ramp),
            other => Err(format!("{other}: choose poisson, constant or ramp")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub arrival: Arrival,
    /// Arrival offsets in seconds read from the user's file. Replaces the rate ladder.
    pub trace: Option<Vec<f64>>,
}

static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();

pub fn set_options(o: Options) {
    let _ = OPTIONS.set(o);
}

pub fn options() -> Options {
    OPTIONS.get().cloned().unwrap_or(Options { arrival: Arrival::Poisson, trace: None })
}

/// Read arrival offsets, one number of seconds per line; blank lines and `#` comments are skipped.
pub fn read_trace(text: &str) -> Result<Vec<f64>, String> {
    let mut v: Vec<f64> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let t: f64 = line.split([',', ' ', '\t']).next().unwrap_or("").parse().map_err(|_| format!("{line}: not a number of seconds"))?;
        if !(t >= 0.0 && t.is_finite()) {
            return Err(format!("{line}: an arrival time cannot be negative"));
        }
        v.push(t);
    }
    if v.len() < 2 {
        return Err("a trace needs at least two arrival times".into());
    }
    v.sort_by(f64::total_cmp);
    if v[v.len() - 1] > 3600.0 || v.len() > 5000 {
        return Err("a trace may run for at most an hour and hold at most 5,000 requests".into());
    }
    Ok(v)
}

/// Arrival offsets for a pattern with an average of `rate` per second over `duration`.
pub fn arrivals(kind: Arrival, rate: f64, duration: f64, seed: u64) -> Vec<f64> {
    if !(rate > 0.0 && duration > 0.0 && rate.is_finite() && duration.is_finite()) {
        return Vec::new();
    }
    match kind {
        Arrival::Poisson => poisson_arrivals(rate, duration, seed),
        Arrival::Constant => (0..).map(|k| (k as f64 + 0.5) / rate).take_while(|t| *t < duration).collect(),
        // Rate 2·rate·t/duration: the k-th arrival is where its integral reaches k + 0.5.
        Arrival::Ramp => (0..).map(|k| ((k as f64 + 0.5) * duration / rate).sqrt()).take_while(|t| *t < duration).collect(),
    }
}

/// Send one request per arrival offset, each on its own thread at its due time, then wait up
/// to `drain` for the stragglers. A request still running after that is recorded as a
/// `request_timeout`, never dropped. `send` receives the index and the instant times count from.
pub fn open_loop<F>(send: F, arrivals: &[f64], drain: Duration) -> Vec<Record>
where
    F: Fn(u32, Instant) -> Record + Send + Sync + 'static,
{
    let send = Arc::new(send);
    let origin = Instant::now() + Duration::from_millis(50);
    let (tx, rx) = mpsc::channel::<(usize, Record)>();
    let mut rows: Vec<Option<Record>> = vec![None; arrivals.len()];
    for (index, offset) in arrivals.iter().enumerate() {
        let due = origin + Duration::from_secs_f64(*offset);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        let (send, tx) = (Arc::clone(&send), tx.clone());
        let spawned = std::thread::Builder::new().spawn(move || {
            let _ = tx.send((index, send(index as u32, origin)));
        });
        if spawned.is_err() {
            // The load generator, not the server, ran out of room. Recorded under its own name.
            rows[index] = Some(Record { failure: Some("client_overload".into()), ..Default::default() });
        }
    }
    drop(tx);
    let give_up = Instant::now() + drain;
    while let Ok((index, record)) = rx.recv_timeout(give_up.saturating_duration_since(Instant::now())) {
        rows[index] = Some(record);
    }
    rows.into_iter()
        .zip(arrivals)
        .map(|(row, offset)| {
            let mut r = row.unwrap_or_else(|| Record { failure: Some("request_timeout".into()), ..Default::default() });
            r.scheduled = Some(*offset);
            r
        })
        .collect()
}

/// Mean number of requests that have arrived but not finished, per equal slice of the arrival
/// window. Growth across slices means arrivals outpace service. Unfinished requests stay pending.
pub fn backlog(records: &[Record], duration: f64, parts: usize) -> Vec<f64> {
    let spans: Vec<(f64, f64)> = records.iter().filter_map(|r| Some((r.scheduled.or(r.start)?, r.end.unwrap_or(f64::INFINITY)))).collect();
    let step = duration / parts as f64;
    (0..parts)
        .map(|i| {
            let (lo, hi) = (i as f64 * step, (i + 1) as f64 * step);
            spans.iter().map(|(begin, end)| (hi.min(*end) - lo.max(*begin)).max(0.0)).sum::<f64>() / step
        })
        .collect()
}

/// Requests per second one closed-loop client completed in this cell, and where the number came
/// from. Without a concurrency scan, the median single-user latency of the same request stands in.
pub fn base_rate(cell: &Value) -> Option<(f64, &'static str)> {
    let positive = |v: Option<f64>| v.filter(|x| x.is_finite() && *x > 0.0);
    if let Some(rate) = positive(cell["concurrency"]["1"]["aggregate"]["request_throughput"].as_f64()) {
        return Some((rate, "closed loop, one client"));
    }
    let tier = format!("{}/{}", CONCURRENCY_REQUEST.0, CONCURRENCY_REQUEST.1);
    positive(cell["single"][&tier]["request_latency"]["median"].as_f64()).map(|latency| (1.0 / latency, "single-user median latency"))
}

/// Summarise one arrival rate. Every scheduled request is in the denominators.
fn summarise(rows: &[Record], multiplier: f64, rate: f64, seconds: f64, seed: u64) -> Value {
    let refs: Vec<&Record> = rows.iter().collect();
    let agg = metrics::aggregate(&refs);
    let good = refs.iter().filter(|r| metrics::meets(r, &metrics::standard())).count();
    let series = backlog(rows, seconds, BACKLOG_SLICES);
    let thirds = backlog(rows, seconds, 3);
    let lag = rows.iter().filter_map(|r| Some(r.start? - r.scheduled?)).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |y| y.max(x))));
    json!({
        "status": "complete",
        "multiplier": multiplier,
        "requests_per_second": rate,
        "seconds": seconds,
        "seed": seed,
        "scheduled": rows.len(),
        "completed": agg.request_count,
        "failed": agg.error_request_count,
        "failures": agg.failures,
        "unfinished_at_drain": rows.iter().filter(|r| r.end.is_none()).count(),
        "interactive_good_fraction": metrics::good_fraction(&refs, &metrics::standard()),
        "good_requests_per_second": good as f64 / seconds,
        "send_lag_max_seconds": lag,
        "backlog": {"slice_seconds": seconds / BACKLOG_SLICES as f64, "mean_in_flight": series},
        "backlog_thirds": thirds,
        // Arrivals outpace service when the last third holds clearly more than the first.
        "backlog_growing": thirds[2] >= thirds[0] + 1.0 && thirds[2] >= thirds[1],
        "aggregate": agg,
    })
}

fn key(multiplier: f64) -> String {
    format!("{multiplier}x")
}

/// Run every arrival rate against a one-slot server. `service_times` sets the length of each
/// arrival window in units of the single-client request time, between one and ten minutes.
pub fn openloop(ctx: &Ctx, tag: &str, cell: &Value, service_times: f64, records: &mut Vec<Record>) -> Result<Value> {
    let Some((base, basis)) = base_rate(cell) else {
        return fail("untested", "no single-client request rate was measured for this cell");
    };
    let (inp, out) = CONCURRENCY_REQUEST;
    let seconds = (service_times / base).clamp(MIN_SECONDS, MAX_SECONDS);
    let drain = Duration::from_secs_f64(seconds / 2.0 + 60.0);
    let params = ServerParams { slots: 1, slot_context: 4096, ..Default::default() };
    let id = registry::identity(cell["identity"]["gpu"].as_str().unwrap_or(""), cell["identity"]["backend"].as_str().unwrap_or(""), cell["identity"]["model"].as_str().unwrap_or(""), &params);
    let mut rates = Map::new();
    let mut live: Option<(engine::Server, Arc<String>)> = None;
    let mut measured = 0;
    let opts = options();
    // A trace is one fixed schedule; otherwise each multiple of the measured rate gets its own.
    let ladder: Vec<(String, f64, f64, f64, Vec<f64>)> = match &opts.trace {
        Some(t) => {
            let span = t[t.len() - 1] + 1.0;
            vec![("trace".to_string(), t.len() as f64 / span / base, t.len() as f64 / span, span, t.clone())]
        }
        None => MULTIPLIERS.iter().enumerate().map(|(i, m)| (key(*m), *m, base * m, seconds, arrivals(opts.arrival, base * m, seconds, SEED + i as u64))).collect(),
    };
    crate::ui::board("open loop", "answered in time", &ladder.iter().map(|l| l.0.clone()).collect::<Vec<_>>());
    for (i, (name, multiplier, rate, seconds, arrivals)) in ladder.iter().enumerate() {
        crate::ui::board_row(name, None, &format!("{:.2} req/s", rate), 1);
        let (rate, seconds) = (*rate, *seconds);
        let seed = SEED + i as u64;
        let run = (|| -> Result<Vec<Record>> {
            if live.is_none() {
                let (server, _) = start(ctx, &format!("{tag}-openloop-{name}"), &params)?;
                let prompt = exact_prompt(server.port, inp, template_overhead(server.port)?, 0)?;
                live = Some((server, Arc::new(prompt)));
            }
            let (server, prompt) = live.as_ref().expect("server started");
            let (port, prompt) = (server.port, Arc::clone(prompt));
            Ok(open_loop(move |_, origin| client::judge(ask(port, &prompt, out, None, origin), inp, out), arrivals, drain))
        })();
        match run {
            Ok(rows) => {
                let entry = summarise(&rows, *multiplier, rate, seconds, seed);
                let good = entry["interactive_good_fraction"].as_f64().unwrap_or(0.0);
                crate::ui::board_row(name, Some(good), &format!("{:.0}%, {:.0} queued", good * 100.0, entry["backlog_thirds"][2].as_f64().unwrap_or(0.0)), if good >= 0.5 { 2 } else { 3 });
                crate::say!(
                    "  {tag} open loop {}: {} of {} completed, {:.0}% within the interactive standard, backlog {:.1} → {:.1}",
                    name,
                    entry["completed"],
                    rows.len(),
                    entry["interactive_good_fraction"].as_f64().unwrap_or(0.0) * 100.0,
                    entry["backlog_thirds"][0].as_f64().unwrap_or(0.0),
                    entry["backlog_thirds"][2].as_f64().unwrap_or(0.0)
                );
                // Requests still queued in the server would leak into the next rate, so the
                // server is replaced whenever one was left behind.
                if rows.iter().any(|r| r.end.is_none()) {
                    live = None;
                }
                records.extend(rows.into_iter().map(|mut r| {
                    r.tier = Some(format!("openloop-{name}-{inp}/{out}"));
                    r
                }));
                rates.insert(name.clone(), entry);
                measured += 1;
            }
            Err(e) => {
                // A rate that cannot run is a result. Higher rates are not attempted after it.
                let kind = e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind);
                if measured == 0 {
                    return Err(e);
                }
                rates.insert(name.clone(), json!({"status": "failed", "failure": kind, "detail": e.to_string(), "multiplier": multiplier, "requests_per_second": rate}));
                break;
            }
        }
    }
    Ok(json!({
        "status": "complete",
        "digest": id.ok().map(|i| registry::digest(&i)),
        "request": format!("{inp}/{out}"),
        "base_requests_per_second": base,
        "base_from": basis,
        "seconds_per_rate": seconds,
        "drain_seconds": drain.as_secs_f64(),
        "standard": metrics::standard(),
        "arrival": options().arrival.name(),
        "rates": rates,
    }))
}

/// Report section. Empty when no cell ran the test.
pub fn section(cells: &[Value], models: &[String]) -> String {
    if !cells.iter().any(|c| c["openloop"].is_object()) {
        return String::new();
    }
    let slo = metrics::INTERACTIVE;
    let mut h = format!(
        "<h2>Requests arriving on their own schedule</h2><p class=sub>Open loop: 2,048 / 256 requests arrive at random (Poisson) times at a fixed average rate and are sent on time whether or not earlier ones have finished. One server slot. 1× is the rate this backend served with a single client sending back to back, so rates above 1× cannot be kept up with. Good means first output token within {} s, at most {:.0} ms between tokens and done within {:.0} s; failed and unfinished requests count as not good.</p>",
        fmt(slo.time_to_first_output_token),
        slo.inter_token_latency * 1000.0,
        slo.request_latency
    );
    for m in models {
        let mine: Vec<&Value> = cells.iter().filter(|c| c["model"] == m.as_str() && c["openloop"].is_object()).collect();
        if mine.is_empty() {
            continue;
        }
        let cats: Vec<String> = MULTIPLIERS.iter().map(|x| format!("{x}×")).collect();
        let pick = |f: &dyn Fn(&Value) -> Option<f64>| -> Vec<(String, Vec<Option<f64>>)> {
            mine.iter().map(|c| (backend_name(c["backend"].as_str().unwrap_or("")), MULTIPLIERS.iter().map(|x| f(&c["openloop"]["rates"][key(*x)])).collect())).collect()
        };
        h.push_str("<div class=grid>");
        h.push_str(&chart(&format!("{m}: requests that stayed interactive"), "Percent of all scheduled requests. Higher is better.", "%", &cats, &pick(&|v| v["interactive_good_fraction"].as_f64().map(|x| x * 100.0))));
        h.push_str(&chart(&format!("{m}: wait for the first token"), "Median seconds over completed requests, queueing included. Lower is better.", "s", &cats, &pick(&|v| v["aggregate"]["time_to_first_token"]["median"].as_f64())));
        let xs: Vec<f64> = (0..BACKLOG_SLICES).map(|i| ((i as f64 + 0.5) * 100.0 / BACKLOG_SLICES as f64).round()).collect();
        for x in MULTIPLIERS {
            let series: Vec<(String, Vec<Option<f64>>)> = mine
                .iter()
                .map(|c| {
                    let got: Vec<Option<f64>> = c["openloop"]["rates"][key(x)]["backlog"]["mean_in_flight"].as_array().map(|a| a.iter().map(|v| v.as_f64()).collect()).unwrap_or_default();
                    (backend_name(c["backend"].as_str().unwrap_or("")), (0..BACKLOG_SLICES).map(|i| got.get(i).copied().flatten()).collect())
                })
                .collect();
            h.push_str(&plot::line_chart(&format!("{m}: backlog at {x}×"), "Requests that have arrived and not finished, averaged per slice of the arrival window. A line that keeps climbing means the server is saturated.", "Window", "%", "requests", &xs, &series));
        }
        h.push_str("</div>");
    }
    let num = |v: &Value| v.as_f64().map_or("–".into(), fmt);
    let mut rows: Vec<Vec<String>> = Vec::new();
    for c in cells.iter().filter(|c| c["openloop"].is_object()) {
        let (o, model, backend) = (&c["openloop"], esc(c["model"].as_str().unwrap_or("")), backend_name(c["backend"].as_str().unwrap_or("")));
        let failed = |v: &Value| format!("<span class=\"badge c\">{}</span>", esc(v["failure"].as_str().unwrap_or("failed")));
        if o["status"] != "complete" {
            rows.push(vec![model, esc(&backend), failed(o), esc(o["detail"].as_str().unwrap_or(""))]);
            continue;
        }
        for x in MULTIPLIERS {
            let r = &o["rates"][key(x)];
            if !r.is_object() {
                continue;
            }
            let mut row = vec![model.clone(), esc(&backend), format!("{x}×"), num(&r["requests_per_second"])];
            if r["status"] != "complete" {
                row.push(failed(r));
                row.push(esc(r["detail"].as_str().unwrap_or("")));
                rows.push(row);
                continue;
            }
            let reasons: BTreeMap<String, u64> = r["failures"].as_object().map(|f| f.iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0))).collect()).unwrap_or_default();
            let failures = if reasons.is_empty() { "0".to_string() } else { format!("{} <span class=\"badge c\">{}</span>", r["failed"], esc(&reasons.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "))) };
            let trend = if r["backlog_growing"] == true { "<span class=\"badge w\">growing</span>" } else { "<span class=\"badge g\">steady</span>" };
            row.extend([
                r["scheduled"].to_string(),
                r["completed"].to_string(),
                failures,
                r["interactive_good_fraction"].as_f64().map_or("–".into(), |g| format!("{:.0}%", g * 100.0)),
                num(&r["aggregate"]["time_to_first_token"]["median"]),
                num(&r["aggregate"]["request_latency"]["median"]),
                format!("{} → {} → {} {trend}", num(&r["backlog_thirds"][0]), num(&r["backlog_thirds"][1]), num(&r["backlog_thirds"][2])),
            ]);
            rows.push(row);
        }
    }
    h.push_str("<div class=card>");
    h.push_str(&table(&["Model", "Backend", "Load", "Requests/s", "Sent", "Completed", "Failed", "Interactive", "First token, s", "Whole request, s", "Mean backlog by third of the window"], &rows, 3));
    h.push_str("</div>");
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pattern_averages_the_named_rate() {
        for kind in [Arrival::Poisson, Arrival::Constant, Arrival::Ramp] {
            let v = arrivals(kind, 2.0, 500.0, 7);
            assert!((v.len() as f64 - 1000.0).abs() < 100.0, "{kind:?} gave {}", v.len());
            assert!(v.windows(2).all(|w| w[1] >= w[0]) && v.iter().all(|t| (0.0..500.0).contains(t)));
            assert_eq!(Arrival::parse(kind.name()), Ok(kind));
        }
        let even = arrivals(Arrival::Constant, 2.0, 10.0, 0);
        assert!(even.windows(2).all(|w| (w[1] - w[0] - 0.5).abs() < 1e-9));
        // A ramp puts about a quarter of its requests in the first half.
        let ramp = arrivals(Arrival::Ramp, 2.0, 500.0, 0);
        let early = ramp.iter().filter(|t| **t < 250.0).count() as f64 / ramp.len() as f64;
        assert!((early - 0.25).abs() < 0.02, "{early}");
        assert!(arrivals(Arrival::Ramp, 0.0, 10.0, 0).is_empty() && Arrival::parse("burst").is_err());
    }

    #[test]
    fn a_trace_is_sorted_and_bounded() {
        assert_eq!(read_trace("# my log\n3.5\n0\n\n1.25, extra\n").unwrap(), vec![0.0, 1.25, 3.5]);
        assert!(read_trace("1\n").is_err() && read_trace("1\nx\n").is_err() && read_trace("-1\n2\n").is_err() && read_trace("0\n4000\n").is_err());
    }

    #[test]
    fn arrivals_are_seeded_and_poisson() {
        let a = poisson_arrivals(5.0, 400.0, 8050);
        assert_eq!(a, poisson_arrivals(5.0, 400.0, 8050));
        assert_ne!(a, poisson_arrivals(5.0, 400.0, 8051));
        assert!(a.windows(2).all(|w| w[0] < w[1]) && a.iter().all(|t| (0.0..400.0).contains(t)));
        // 2,000 expected arrivals with a standard deviation of about 45.
        assert!((1800..2200).contains(&a.len()), "{}", a.len());
        let gaps: Vec<f64> = a.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let var = gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64;
        // Exponential gaps: the standard deviation equals the mean.
        assert!((mean - 0.2).abs() < 0.02 && (var.sqrt() / mean - 1.0).abs() < 0.1, "{mean} {var}");
        assert!(poisson_arrivals(0.0, 10.0, 1).is_empty() && poisson_arrivals(1.0, f64::NAN, 1).is_empty());
    }

    #[test]
    fn requests_leave_on_schedule_and_stragglers_fail() {
        // Each request takes 150 ms, arrivals are 50 ms apart: an on-time sender must overlap them.
        let send = |i: u32, origin: Instant| {
            let start = origin.elapsed().as_secs_f64();
            std::thread::sleep(Duration::from_millis(if i == 3 { 5000 } else { 150 }));
            Record { ok: true, start: Some(start), end: Some(origin.elapsed().as_secs_f64()), ..Default::default() }
        };
        let arrivals = [0.0, 0.05, 0.10, 0.15];
        let begin = Instant::now();
        let rows = open_loop(send, &arrivals, Duration::from_millis(600));
        assert!(begin.elapsed() < Duration::from_secs(3), "the drain limit must bound the wait");
        assert_eq!(rows.len(), 4);
        for (r, due) in rows.iter().zip(arrivals).take(3) {
            assert!(r.ok && r.scheduled == Some(due));
            let lag = r.start.unwrap() - due;
            assert!((0.0..0.1).contains(&lag), "sent {lag} s late");
        }
        assert!(rows[2].start.unwrap() < rows[0].end.unwrap(), "requests must overlap");
        assert_eq!((rows[3].ok, rows[3].failure.as_deref(), rows[3].end), (false, Some("request_timeout"), None));
        // The unfinished request stays in the backlog to the end of the window.
        let series = backlog(&rows, 1.0, 4);
        assert!(series[3] >= 0.99 && series[0] > series[3], "{series:?}");
    }

    #[test]
    fn backlog_counts_overlap_per_slice() {
        let span = |scheduled: f64, end: Option<f64>| Record { ok: end.is_some(), scheduled: Some(scheduled), start: Some(scheduled), end, ..Default::default() };
        let rows = [span(0.0, Some(3.0)), span(1.0, Some(2.0)), span(4.0, None)];
        let got = backlog(&rows, 6.0, 3);
        assert_eq!(got, vec![1.5, 0.5, 1.0]);
    }

    fn record(scheduled: f64, latency: Option<f64>) -> Record {
        match latency {
            Some(l) => Record { ok: true, scheduled: Some(scheduled), start: Some(scheduled), end: Some(scheduled + l), output_sequence_length: Some(256), time_to_first_token: Some(0.5), time_to_first_output_token: Some(0.5), inter_token_latency: Some(0.02), request_latency: Some(l), ..Default::default() },
            None => Record { failure: Some("request_timeout".into()), scheduled: Some(scheduled), ..Default::default() },
        }
    }

    #[test]
    fn summary_keeps_failures_and_flags_saturation() {
        // Latency grows with arrival order, as on a server that cannot keep up; the last two never finish.
        let rows: Vec<Record> = (0..12).map(|i| record(i as f64 * 5.0, (i < 10).then_some(5.0 + i as f64 * 4.0))).collect();
        let s = summarise(&rows, 1.5, 0.2, 60.0, 7);
        assert_eq!((s["scheduled"].as_u64(), s["completed"].as_u64(), s["failed"].as_u64(), s["unfinished_at_drain"].as_u64()), (Some(12), Some(10), Some(2), Some(2)));
        assert_eq!(s["failures"]["request_timeout"], 2);
        // Latencies of 5..25 s pass the 25 s limit for the first six requests only.
        assert_eq!(s["interactive_good_fraction"].as_f64(), Some(0.5));
        assert_eq!(s["backlog"]["mean_in_flight"].as_array().unwrap().len(), BACKLOG_SLICES);
        assert_eq!(s["backlog_growing"], true);
        assert!(s["aggregate"]["request_latency"]["tail_samples_short"] == true, "ten samples are marked as few");
        let calm: Vec<Record> = (0..12).map(|i| record(i as f64 * 5.0, Some(2.0))).collect();
        assert_eq!(summarise(&calm, 0.25, 0.2, 60.0, 7)["backlog_growing"], false);
    }

    #[test]
    fn rate_comes_from_the_cell() {
        let both = json!({"concurrency": {"1": {"aggregate": {"request_throughput": 0.2}}}, "single": {"2048/256": {"request_latency": {"median": 4.0}}}});
        assert_eq!(base_rate(&both), Some((0.2, "closed loop, one client")));
        let single = json!({"concurrency": {}, "single": {"2048/256": {"request_latency": {"median": 4.0}}}});
        assert_eq!(base_rate(&single), Some((0.25, "single-user median latency")));
        assert_eq!(base_rate(&json!({"concurrency": {"1": {"status": "failed"}}, "single": {}})), None);
    }

    #[test]
    fn section_shows_rates_failures_and_backlog() {
        let rows: Vec<Record> = (0..12).map(|i| record(i as f64 * 5.0, (i < 10).then_some(5.0 + i as f64 * 4.0))).collect();
        let ok = json!({"model": "m<1>", "backend": "rocm", "openloop": {"status": "complete", "rates": {"1.5x": summarise(&rows, 1.5, 0.2, 60.0, 7), "0.25x": {"status": "failed", "failure": "out_of_memory", "detail": "boom <x>", "requests_per_second": 0.03}}}});
        let bad = json!({"model": "m<1>", "backend": "vulkan", "openloop": {"status": "failed", "failure": "untested", "detail": "no rate"}});
        let html = section(&[ok, bad], &["m<1>".to_string()]);
        assert!(html.contains("m&lt;1&gt;: backlog at 1.5×") && !html.contains("m<1>") && !html.contains("<x>"));
        assert!(html.contains("request_timeout 2") && html.contains("growing") && html.contains("out_of_memory") && html.contains("no rate"));
        assert!(html.contains("50%") && !html.contains("<script"));
        assert_eq!(section(&[json!({"model": "m", "backend": "rocm"})], &["m".to_string()]), "");
    }
}
