//! Two engines on one chip: how much each slows down when the other works, and how much of that
//! is memory. An APU's CPU, GPU and NPU share one memory bus, one power budget and one cooler.
//!
//! Each engine is measured alone, then beside a memory load of growing size (threads that copy
//! a block far larger than the caches), then both engines at once. The memory load reports its
//! own copy rate, so the same point also says how much memory traffic the engine takes away.
//! Both servers are ones the user started; this module starts and stops only its own threads.

use crate::client::Record;
use crate::endpoint::{self, Sizing, Target};
use crate::sensors;
use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One copy moves this much; far beyond the last-level cache, so every pass goes to memory.
const BLOCK: usize = 256 << 20;
/// Tokens in each request's prompt unless the caller asks for another size, and tokens in each reply.
pub const INPUT: u64 = 2048;
const OUTPUT: u64 = 128;

/// Threads copying memory until dropped. `gb_per_s` is the traffic since the last call, read plus write.
pub struct MemoryLoad {
    stop: Arc<AtomicBool>,
    bytes: Arc<AtomicU64>,
    since: Instant,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl MemoryLoad {
    pub fn start(threads: u32) -> Self {
        let (stop, bytes) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let handles = (0..threads).map(|i| {
            let (stop, bytes) = (stop.clone(), bytes.clone());
            std::thread::spawn(move || {
                let src = vec![0xA5u8.wrapping_add(i as u8); BLOCK];
                let mut dst = vec![0u8; BLOCK];
                while !stop.load(Relaxed) {
                    dst.copy_from_slice(&src);
                    std::hint::black_box(&mut dst);
                    bytes.fetch_add(2 * BLOCK as u64, Relaxed);
                }
            })
        }).collect();
        MemoryLoad { stop, bytes, since: Instant::now(), threads: handles }
    }

    pub fn gb_per_s(&mut self) -> f64 {
        let n = self.bytes.swap(0, Relaxed) as f64;
        let dt = self.since.elapsed().as_secs_f64();
        self.since = Instant::now();
        n / dt / 1e9
    }
}

impl Drop for MemoryLoad {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

struct Side<'a> {
    name: String,
    target: &'a Target,
    sizing: Sizing,
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(|a, b| a.total_cmp(b));
    (!v.is_empty()).then(|| if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 })
}

/// Reading and writing speed over the requests that counted.
fn speeds(rows: &[Record]) -> Value {
    let ok: Vec<&Record> = rows.iter().filter(|r| r.ok).collect();
    let read = median(ok.iter().filter_map(|r| Some(r.input_sequence_length? as f64 / r.time_to_first_token?)).collect());
    let write = median(ok.iter().filter_map(|r| r.output_token_throughput_per_user).collect());
    json!({"requests": ok.len(), "failed": rows.len() - ok.len(), "read_tokens_per_second": read, "write_tokens_per_second": write})
}

/// `reps` requests on every side at the same time, each side one request after another.
fn together(sides: &[&Side], input: u64, reps: u32, salt: u64, origin: Instant) -> Vec<Vec<Record>> {
    std::thread::scope(|s| {
        let handles: Vec<_> = sides.iter().enumerate().map(|(n, side)| {
            s.spawn(move || (0..reps).map(|k| {
                let prompt = endpoint::text(side.sizing.pairs_for(input), salt + n as u64 * 1000 + k as u64);
                endpoint::judge(endpoint::ask(side.target, &prompt, OUTPUT, origin), input, OUTPUT)
            }).collect::<Vec<Record>>())
        }).collect();
        handles.into_iter().map(|h| h.join().expect("request thread")).collect()
    })
}

/// Both sides at once. Each keeps sending until both have finished `reps` requests, so the
/// slower side's requests overlap the other for their whole length.
fn both(sides: &[Side; 2], input: u64, reps: u32, salt: u64, origin: Instant) -> Vec<Vec<Record>> {
    let done = [AtomicU64::new(0), AtomicU64::new(0)];
    std::thread::scope(|s| {
        let handles: Vec<_> = sides.iter().enumerate().map(|(n, side)| {
            let done = &done;
            s.spawn(move || {
                let mut rows = Vec::new();
                while (done[0].load(Relaxed).min(done[1].load(Relaxed)) < reps as u64) && rows.len() < reps as usize * 40 {
                    let prompt = endpoint::text(side.sizing.pairs_for(input), salt + n as u64 * 100_000 + rows.len() as u64);
                    rows.push(endpoint::judge(endpoint::ask(side.target, &prompt, OUTPUT, origin), input, OUTPUT));
                    done[n].fetch_add(1, Relaxed);
                }
                rows
            })
        }).collect();
        handles.into_iter().map(|h| h.join().expect("request thread")).collect()
    })
}

/// What is left of `alone` at this point, as a share.
fn kept(point: &Value, alone: &Value, key: &str) -> Option<f64> {
    Some(((point[key].as_f64()? / alone[key].as_f64()?) * 1000.0).round() / 1000.0)
}

/// Measure the two servers alone, beside each memory load, and together.
pub fn run(a: &Target, b: &Target, names: (&str, &str), loads: &[u32], input: u64, reps: u32) -> Result<Value> {
    if a.port == b.port {
        bail!("the two addresses are the same server");
    }
    let sides = [Side { name: names.0.into(), target: a, sizing: endpoint::calibrate(a)? }, Side { name: names.1.into(), target: b, sizing: endpoint::calibrate(b)? }];
    let recorder = sensors::record(sensors::INTERVAL);
    let origin = Instant::now();
    let mut spans: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
    let mut salt = 7_000_000u64;
    let mut out = Map::new();
    // The memory load by itself: the traffic it reaches with nothing else running.
    let mut free = Map::new();
    for &k in loads {
        let mut load = MemoryLoad::start(k);
        std::thread::sleep(Duration::from_secs(3));
        load.gb_per_s();
        std::thread::sleep(Duration::from_secs(5));
        let rate = load.gb_per_s();
        crate::say!("  memory load, {k} thread(s), nothing else running: {rate:.1} GB/s");
        free.insert(k.to_string(), json!((rate * 10.0).round() / 10.0));
    }
    for side in &sides {
        for r in together(&[side], input, 1, salt, origin) {
            drop(r); // warm-up, never recorded
        }
        salt += 10_000;
        let mut mine = Map::new();
        let mut alone = Value::Null;
        for &k in std::iter::once(&0).chain(loads) {
            let mut load = (k > 0).then(|| MemoryLoad::start(k));
            if load.is_some() {
                std::thread::sleep(Duration::from_secs(3));
            }
            if let Some(l) = load.as_mut() {
                l.gb_per_s();
            }
            let from = origin.elapsed().as_secs_f64();
            let rows = together(&[side], input, reps, salt, origin).remove(0);
            salt += 10_000;
            let rate = load.as_mut().map(|l| l.gb_per_s());
            drop(load);
            let mut v = speeds(&rows);
            let label = if k == 0 { "alone".to_string() } else { format!("memory_load_{k}") };
            spans.push((format!("{}:{label}", side.name), vec![(from, origin.elapsed().as_secs_f64())]));
            if k == 0 {
                alone = v.clone();
            } else {
                v["read_kept"] = json!(kept(&v, &alone, "read_tokens_per_second"));
                v["write_kept"] = json!(kept(&v, &alone, "write_tokens_per_second"));
                v["memory_load_gb_per_s"] = json!(rate.map(|r| (r * 10.0).round() / 10.0));
                v["memory_load_kept"] = json!(rate.zip(free[&k.to_string()].as_f64()).map(|(r, f)| ((r / f) * 1000.0).round() / 1000.0));
            }
            crate::say!("  {} {label}: reads {} tokens/s, writes {} tokens/s{}", side.name, v["read_tokens_per_second"].as_f64().map_or("-".into(), |x| format!("{x:.0}")), v["write_tokens_per_second"].as_f64().map_or("-".into(), |x| format!("{x:.1}")),
                rate.map_or(String::new(), |r| format!("; the memory load keeps {r:.1} GB/s")));
            mine.insert(label, v);
        }
        out.insert(side.name.clone(), Value::Object(mine));
    }
    let from = origin.elapsed().as_secs_f64();
    let rows = both(&sides, input, reps, salt, origin);
    spans.push(("together".into(), vec![(from, origin.elapsed().as_secs_f64())]));
    let mut pair = Map::new();
    for (side, mine) in sides.iter().zip(&rows) {
        // Only requests that ran entirely while the other side was working count.
        let other: Vec<&Record> = rows.iter().filter(|list| !std::ptr::eq(*list, mine)).flatten().filter(|r| r.ok).collect();
        let (lo, hi) = (other.iter().filter_map(|r| r.start).fold(f64::INFINITY, f64::min), other.iter().filter_map(|r| r.end).fold(f64::NEG_INFINITY, f64::max));
        let overlapped: Vec<Record> = mine.iter().filter(|r| r.start.is_some_and(|s| s >= lo) && r.end.is_some_and(|e| e <= hi)).cloned().collect();
        let used = if overlapped.iter().any(|r| r.ok) { overlapped } else { mine.clone() };
        let mut v = speeds(&used);
        let alone = &out[&side.name]["alone"];
        v["read_kept"] = json!(kept(&v, alone, "read_tokens_per_second"));
        v["write_kept"] = json!(kept(&v, alone, "write_tokens_per_second"));
        crate::say!("  {} beside the other engine: reads {} tokens/s, writes {} tokens/s ({} of its own speed kept)", side.name, v["read_tokens_per_second"].as_f64().map_or("-".into(), |x| format!("{x:.0}")),
            v["write_tokens_per_second"].as_f64().map_or("-".into(), |x| format!("{x:.1}")), v["write_kept"].as_f64().map_or("-".into(), |x| format!("{:.0}%", x * 100.0)));
        pair.insert(side.name.clone(), v);
    }
    out.insert("together".into(), Value::Object(pair));
    let samples = recorder.finish();
    let named: Vec<(&str, Vec<(f64, f64)>)> = spans.iter().map(|(n, s)| (n.as_str(), s.clone())).collect();
    Ok(json!({
        "request": {"input_tokens": input, "output_tokens": OUTPUT, "requests_per_point": reps},
        "engines": {names.0: {"engine": a.engine, "version": a.version, "model": a.shown()}, names.1: {"engine": b.engine, "version": b.version, "model": b.shown()}},
        "memory_load_alone_gb_per_s": free,
        "points": out,
        "sensors": sensors::phases(&samples, &named),
    }))
}

/// A Markdown table of the points, one row per engine and condition.
pub fn table(doc: &Value) -> String {
    let mut s = String::from("| engine | condition | reads (tokens/s) | writes (tokens/s) | reading kept | writing kept | memory load (GB/s) |\n|---|---|---:|---:|---:|---:|---:|\n");
    let pct = |v: &Value| v.as_f64().map_or("–".to_string(), |x| format!("{:.0}%", x * 100.0));
    let num = |v: &Value, d: usize| v.as_f64().map_or("–".to_string(), |x| format!("{x:.d$}"));
    let Some(points) = doc["points"].as_object() else { return s };
    for (name, conds) in points.iter().filter(|(k, _)| k.as_str() != "together") {
        let mut keys: Vec<&String> = conds.as_object().map(|m| m.keys().collect()).unwrap_or_default();
        keys.sort_by_key(|k| k.rsplit('_').next().and_then(|n| n.parse::<u32>().ok()).unwrap_or(0));
        for k in keys {
            let v = &conds[k];
            let label = if k == "alone" { "alone".to_string() } else { format!("beside {} memory thread(s)", k.rsplit('_').next().unwrap_or("")) };
            s.push_str(&format!("| {name} | {label} | {} | {} | {} | {} | {} |\n", num(&v["read_tokens_per_second"], 0), num(&v["write_tokens_per_second"], 1), pct(&v["read_kept"]), pct(&v["write_kept"]), num(&v["memory_load_gb_per_s"], 1)));
        }
        let v = &points["together"][name];
        s.push_str(&format!("| {name} | beside the other engine | {} | {} | {} | {} | – |\n", num(&v["read_tokens_per_second"], 0), num(&v["write_tokens_per_second"], 1), pct(&v["read_kept"]), pct(&v["write_kept"])));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_memory_load_reports_traffic_and_stops() {
        let mut load = MemoryLoad::start(1);
        let began = Instant::now();
        while load.bytes.load(Relaxed) == 0 && began.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(load.gb_per_s() > 0.0);
        drop(load);
    }

    #[test]
    fn the_table_lists_each_engine_alone_loaded_and_beside_the_other() {
        let doc = json!({"points": {
            "gpu": {"alone": {"read_tokens_per_second": 1100.0, "write_tokens_per_second": 44.0}, "memory_load_4": {"read_tokens_per_second": 900.0, "write_tokens_per_second": 39.6, "read_kept": 0.818, "write_kept": 0.9, "memory_load_gb_per_s": 21.5}},
            "together": {"gpu": {"read_tokens_per_second": 1000.0, "write_tokens_per_second": 40.0, "read_kept": 0.909, "write_kept": 0.909}}}});
        let t = table(&doc);
        assert!(t.contains("| gpu | alone | 1100 | 44.0 | – | – | – |"), "{t}");
        assert!(t.contains("| gpu | beside 4 memory thread(s) | 900 | 39.6 | 82% | 90% | 21.5 |"), "{t}");
        assert!(t.contains("| gpu | beside the other engine | 1000 | 40.0 | 91% | 91% | – |"), "{t}");
        assert_eq!(kept(&json!({"x": 30.0}), &json!({"x": 40.0}), "x"), Some(0.75));
    }
}
