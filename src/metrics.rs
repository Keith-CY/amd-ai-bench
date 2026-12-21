//! Aggregation rules. Small samples get a median and a range, never an invented tail.
//! Names follow NVIDIA AIPerf v0.15 so numbers line up with results taken with that tool.

use crate::client::Record;
use serde::Serialize;

pub const P95_MIN_SAMPLES: usize = 100;
pub const P99_MIN_SAMPLES: usize = 1000;

#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub median: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
}

fn rank(sorted: &[f64], q: f64) -> f64 {
    let i = ((q * sorted.len() as f64).ceil() as usize).max(1) - 1;
    sorted[i.min(sorted.len() - 1)]
}

pub fn summary(values: impl IntoIterator<Item = Option<f64>>) -> Summary {
    let mut v: Vec<f64> = values.into_iter().flatten().filter(|x| x.is_finite()).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() {
        return Summary::default();
    }
    let n = v.len();
    let median = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    Summary {
        n,
        median: Some(median),
        min: Some(v[0]),
        max: Some(v[n - 1]),
        p95: (n >= P95_MIN_SAMPLES).then(|| rank(&v, 0.95)),
        p99: (n >= P99_MIN_SAMPLES).then(|| rank(&v, 0.99)),
    }
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Aggregate {
    pub request_count: usize,
    pub error_request_count: usize,
    pub failures: std::collections::BTreeMap<String, usize>,
    pub benchmark_duration: Option<f64>,
    pub request_throughput: Option<f64>,
    pub output_token_throughput: Option<f64>,
    pub time_to_first_token: Summary,
    pub inter_token_latency: Summary,
    pub request_latency: Summary,
    pub output_token_throughput_per_user: Summary,
    pub server_prefill_tokens_per_second: Summary,
    pub server_decode_tokens_per_second: Summary,
}

/// Aggregate the measured (non-warm-up) records. Failures stay in the counts.
pub fn aggregate(records: &[&Record]) -> Aggregate {
    let rows: Vec<&&Record> = records.iter().filter(|r| !r.warmup).collect();
    let valid: Vec<&&Record> = rows.iter().copied().filter(|r| r.ok).collect();
    let mut out = Aggregate { request_count: valid.len(), error_request_count: rows.len() - valid.len(), ..Default::default() };
    for r in rows.iter().filter(|r| !r.ok) {
        *out.failures.entry(r.failure.clone().unwrap_or_else(|| "unknown".into())).or_default() += 1;
    }
    let first = rows.iter().filter_map(|r| r.start).fold(f64::INFINITY, f64::min);
    let last = valid.iter().filter_map(|r| r.end).fold(f64::NEG_INFINITY, f64::max);
    if first.is_finite() && last.is_finite() && last > first {
        let d = last - first;
        out.benchmark_duration = Some(d);
        out.request_throughput = Some(valid.len() as f64 / d);
        out.output_token_throughput = Some(valid.iter().map(|r| r.output_sequence_length.unwrap_or(0) as f64).sum::<f64>() / d);
    }
    out.time_to_first_token = summary(valid.iter().map(|r| r.time_to_first_token));
    out.inter_token_latency = summary(valid.iter().map(|r| r.inter_token_latency));
    out.request_latency = summary(valid.iter().map(|r| r.request_latency));
    out.output_token_throughput_per_user = summary(valid.iter().map(|r| r.output_token_throughput_per_user));
    out.server_prefill_tokens_per_second = summary(valid.iter().map(|r| r.server_prefill_tps));
    out.server_decode_tokens_per_second = summary(valid.iter().map(|r| r.server_decode_tps));
    out
}

/// Upper bounds in seconds that a request must meet to count as good.
#[derive(Serialize, Clone, Copy, Debug)]
pub struct Slo {
    pub time_to_first_output_token: f64,
    pub inter_token_latency: f64,
    pub request_latency: f64,
}

/// Example interactive standard for a 2,048 / 256 request. A product assumption, not a finding.
pub const INTERACTIVE: Slo = Slo { time_to_first_output_token: 3.0, inter_token_latency: 0.080, request_latency: 25.0 };

pub fn meets(r: &Record, slo: &Slo) -> bool {
    r.ok && matches!((r.time_to_first_output_token, r.inter_token_latency, r.request_latency),
        (Some(a), Some(b), Some(c)) if a <= slo.time_to_first_output_token && b <= slo.inter_token_latency && c <= slo.request_latency)
}

/// Share of measured requests, failures included, that met the standard.
pub fn good_fraction(records: &[&Record], slo: &Slo) -> Option<f64> {
    let rows: Vec<&&Record> = records.iter().filter(|r| !r.warmup).collect();
    (!rows.is_empty()).then(|| rows.iter().filter(|r| meets(r, slo)).count() as f64 / rows.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_need_samples() {
        assert_eq!(summary(Vec::<Option<f64>>::new()), Summary::default());
        assert!(summary((0..99).map(|x| Some(x as f64))).p95.is_none());
        let s = summary((1..=100).map(|x| Some(x as f64)));
        assert_eq!((s.p95, s.median, s.p99), (Some(95.0), Some(50.5), None));
        assert_eq!(summary((1..=1000).map(|x| Some(x as f64))).p99, Some(990.0));
    }

    #[test]
    fn failures_stay_in_the_denominator() {
        let good = Record { ok: true, start: Some(0.0), end: Some(2.0), output_sequence_length: Some(10), time_to_first_output_token: Some(0.5), inter_token_latency: Some(0.02), request_latency: Some(2.0), ..Default::default() };
        let bad = Record { ok: false, failure: Some("request_timeout".into()), start: Some(1.0), ..Default::default() };
        let warm = Record { warmup: true, ..good.clone() };
        let rows = [&good, &bad, &warm];
        let agg = aggregate(&rows);
        assert_eq!((agg.request_count, agg.error_request_count), (1, 1));
        assert_eq!(agg.failures["request_timeout"], 1);
        assert_eq!(agg.output_token_throughput, Some(5.0));
        assert_eq!(good_fraction(&rows, &INTERACTIVE), Some(0.5));
    }
}
