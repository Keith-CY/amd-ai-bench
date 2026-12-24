//! AMD device counters as a time series. Read-only; changes no power setting.
//!
//! The amdgpu power reading on an APU is package power, not GPU power and not outlet power.

use serde_json::{json, Map, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn read_int(path: &PathBuf) -> Option<i64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// (name with unit, file) for every counter this host exposes.
pub fn sources() -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for entry in fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let dev = entry.path().join("device");
        let is_card = name.strip_prefix("card").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
        if !is_card || fs::read_to_string(dev.join("vendor")).map(|v| v.trim() != "0x1002").unwrap_or(true) {
            continue;
        }
        for (file, key) in [("mem_info_vram_used", "vram_used_bytes"), ("mem_info_gtt_used", "gtt_used_bytes"), ("gpu_busy_percent", "gpu_busy_percent")] {
            if dev.join(file).is_file() {
                out.push((key.to_string(), dev.join(file)));
            }
        }
    }
    for entry in fs::read_dir("/sys/class/hwmon").into_iter().flatten().flatten() {
        let chip = fs::read_to_string(entry.path().join("name")).unwrap_or_default().trim().to_string();
        let wanted: &[(&str, &str)] = match chip.as_str() {
            "amdgpu" => &[("power1_average", "soc_power_uw"), ("temp1_input", "gpu_temp_mc"), ("freq1_input", "gpu_clock_hz")],
            "k10temp" => &[("temp1_input", "cpu_temp_mc")],
            _ => &[],
        };
        for (file, key) in wanted {
            if entry.path().join(file).is_file() {
                out.push((key.to_string(), entry.path().join(file)));
            }
        }
    }
    out.sort();
    out
}

pub fn sample(sources: &[(String, PathBuf)], t: f64) -> Value {
    let mut row = Map::new();
    row.insert("t".into(), json!((t * 1000.0).round() / 1000.0));
    for (key, path) in sources {
        if let Some(v) = read_int(path) {
            row.insert(key.clone(), json!(v));
        }
    }
    if let Ok(text) = fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(k), Some(v)) = (parts.next(), parts.next().and_then(|v| v.parse::<i64>().ok())) {
                if matches!(k, "MemAvailable:" | "SwapFree:" | "Cached:") {
                    row.insert(format!("{}_bytes", k.trim_end_matches(':').to_lowercase()), json!(v * 1024));
                }
            }
        }
    }
    // Running totals since boot: pages read back from disk on a fault, pages swapped in and out.
    if let Ok(text) = fs::read_to_string("/proc/vmstat") {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(' ').and_then(|(k, v)| Some((k, v.trim().parse::<i64>().ok()?))) {
                if matches!(k, "pgmajfault" | "pswpin" | "pswpout") {
                    row.insert(k.to_string(), json!(v));
                }
            }
        }
    }
    Value::Object(row)
}

/// How often a measured run reads the counters. A request's reading of its prompt can be over
/// in a second, so once a second would miss it.
pub const INTERVAL: Duration = Duration::from_millis(250);

pub struct Recorder {
    stop: Arc<AtomicBool>,
    rows: Arc<Mutex<Vec<Value>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Sample every `interval` until `finish` is called.
pub fn record(interval: Duration) -> Recorder {
    let stop = Arc::new(AtomicBool::new(false));
    let rows = Arc::new(Mutex::new(Vec::new()));
    let (s, r) = (stop.clone(), rows.clone());
    let handle = std::thread::spawn(move || {
        let (src, origin) = (sources(), Instant::now());
        while !s.load(Ordering::Relaxed) {
            r.lock().unwrap().push(sample(&src, origin.elapsed().as_secs_f64()));
            std::thread::sleep(interval);
        }
    });
    Recorder { stop, rows, handle: Some(handle) }
}

impl Recorder {
    pub fn finish(mut self) -> Vec<Value> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        std::mem::take(&mut *self.rows.lock().unwrap())
    }
}

/// Mean of one counter over the samples taken between `from` and `to` seconds of the recording.
pub fn mean_between(rows: &[Value], key: &str, from: f64, to: f64) -> Option<f64> {
    let v: Vec<f64> = rows.iter().filter(|r| r["t"].as_f64().is_some_and(|t| t >= from && t <= to)).filter_map(|r| r[key].as_f64()).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// Energy use of the one-user test, from the power the chip itself reports.
///
/// On an AMD APU the amdgpu reading is the whole package (CPU and GPU), read four times a second.
/// It is not outlet power: the screen, memory, storage and power-supply losses are not in it.
/// `output_tokens` and `tokens_per_second` come from the requests sent inside the window.
pub fn efficiency(rows: &[Value], window: (f64, f64), output_tokens: u64, tokens_per_second: Option<f64>) -> Value {
    let Some(watts) = mean_between(rows, "soc_power_uw", window.0, window.1).map(|uw| uw / 1e6).filter(|w| *w > 0.0) else {
        return json!({"status": "untested", "reason": "this machine exposes no package power reading"});
    };
    let seconds = window.1 - window.0;
    let round = |v: f64, k: f64| (v * k).round() / k;
    json!({
        "status": "complete",
        "basis": "package power reported by the chip during the one-user test, read four times a second; not outlet power",
        "mean_power_w": round(watts, 10.0),
        "seconds": round(seconds, 10.0),
        "output_tokens": output_tokens,
        "energy_wh": round(watts * seconds / 3600.0, 1000.0),
        "joules_per_output_token": (output_tokens > 0).then(|| round(watts * seconds / output_tokens as f64, 100.0)),
        "tokens_per_second_per_watt": tokens_per_second.map(|t| round(t / watts, 1000.0)),
    })
}

/// Extremes over a recording. Sampled, so short spikes can be missed.
pub fn extremes(rows: &[Value]) -> Value {
    let pick = |key: &str, max: bool| {
        let it = rows.iter().filter_map(|r| r[key].as_f64());
        if max { it.fold(None, |m: Option<f64>, v| Some(m.map_or(v, |x| x.max(v)))) } else { it.fold(None, |m: Option<f64>, v| Some(m.map_or(v, |x| x.min(v)))) }
    };
    let gib = |v: Option<f64>| v.map(|b| (b / (1u64 << 30) as f64 * 100.0).round() / 100.0);
    json!({
        "samples": rows.len(),
        "vram_used_peak_gib": gib(pick("vram_used_bytes", true)),
        "gtt_used_peak_gib": gib(pick("gtt_used_bytes", true)),
        "mem_available_min_gib": gib(pick("memavailable_bytes", false)),
        "swap_free_min_gib": gib(pick("swapfree_bytes", false)),
        "soc_power_peak_w": pick("soc_power_uw", true).map(|v| (v / 1e5).round() / 10.0),
        "gpu_temp_peak_c": pick("gpu_temp_mc", true).map(|v| v / 1000.0),
        "cpu_temp_peak_c": pick("cpu_temp_mc", true).map(|v| v / 1000.0),
    })
}

/// When each request was reading its prompt and when it was writing its reply, as seconds of
/// the recording. `offset` is when the requests' own clock started.
pub fn request_spans(records: &[crate::client::Record], offset: f64) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
    let (mut read, mut write) = (Vec::new(), Vec::new());
    for r in records.iter().filter(|r| r.ok) {
        if let (Some(start), Some(end), Some(first)) = (r.start, r.end, r.time_to_first_token) {
            read.push((offset + start, offset + start + first));
            write.push((offset + start + first, offset + end));
        }
    }
    (read, write)
}

/// What the machine was doing in each phase of a run: loading the model, reading prompts,
/// writing replies. A phase is a list of time spans; counters that only grow are read as the
/// change across each span, the others as a mean or an extreme over the samples inside.
pub fn phases(rows: &[Value], phases: &[(&str, Vec<(f64, f64)>)]) -> Value {
    let at = |key: &str, t: f64| rows.iter().take_while(|r| r["t"].as_f64().is_some_and(|x| x <= t)).filter_map(|r| r[key].as_f64()).last();
    let mut out = Map::new();
    for (name, spans) in phases {
        let spans: Vec<(f64, f64)> = spans.iter().copied().filter(|s| s.1 > s.0).collect();
        if spans.is_empty() {
            continue;
        }
        let inside: Vec<&Value> = rows.iter().filter(|r| r["t"].as_f64().is_some_and(|t| spans.iter().any(|s| t >= s.0 && t <= s.1))).collect();
        let values = |key: &str| inside.iter().filter_map(|r| r[key].as_f64()).collect::<Vec<f64>>();
        let mean = |key: &str| Some(values(key)).filter(|v| !v.is_empty()).map(|v| v.iter().sum::<f64>() / v.len() as f64);
        let peak = |key: &str| values(key).into_iter().reduce(f64::max);
        let low = |key: &str| values(key).into_iter().reduce(f64::min);
        let change = |key: &str| spans.iter().map(|s| Some(at(key, s.1)? - at(key, s.0)?)).sum::<Option<f64>>();
        let gib = |v: Option<f64>| v.map(|b| (b / (1u64 << 30) as f64 * 100.0).round() / 100.0);
        let one = |v: Option<f64>| v.map(|x| (x * 10.0).round() / 10.0);
        out.insert(name.to_string(), json!({
            "seconds": one(Some(spans.iter().map(|s| s.1 - s.0).sum())),
            "spans": spans.len(),
            "samples": inside.len(),
            "gpu_busy_mean_percent": one(mean("gpu_busy_percent")),
            "soc_power_mean_w": one(mean("soc_power_uw").map(|v| v / 1e6)),
            "vram_used_peak_gib": gib(peak("vram_used_bytes")),
            "gtt_used_peak_gib": gib(peak("gtt_used_bytes")),
            "mem_available_min_gib": gib(low("memavailable_bytes")),
            "page_cache_change_gib": gib(change("cached_bytes")),
            "vram_change_gib": gib(change("vram_used_bytes")),
            "gtt_change_gib": gib(change("gtt_used_bytes")),
            "major_faults": change("pgmajfault"),
            "swapped_in_pages": change("pswpin"),
            "swapped_out_pages": change("pswpout"),
        }));
    }
    Value::Object(out)
}

/// Keep the whole recording beside the logs, one sample a line.
pub fn save(rows: &[Value], path: &std::path::Path) {
    let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
    let _ = fs::write(path, text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_read_growing_counters_as_a_change_and_the_rest_inside_the_spans() {
        let rows: Vec<Value> = (0..=10).map(|t| json!({"t": t as f64, "gpu_busy_percent": if t < 4 { 0 } else { 100 }, "vram_used_bytes": (t.min(4) as i64) << 30, "pgmajfault": 100 + 10 * t.min(4)})).collect();
        let p = phases(&rows, &[("load", vec![(0.0, 4.0)]), ("write", vec![(5.0, 7.0), (8.0, 10.0)]), ("none", vec![])]);
        assert_eq!((p["load"]["major_faults"].as_f64(), p["load"]["vram_change_gib"].as_f64(), p["load"]["vram_used_peak_gib"].as_f64()), (Some(40.0), Some(4.0), Some(4.0)));
        assert_eq!((p["write"]["major_faults"].as_f64(), p["write"]["gpu_busy_mean_percent"].as_f64(), p["write"]["seconds"].as_f64(), p["write"]["spans"].as_u64()), (Some(0.0), Some(100.0), Some(4.0), Some(2)));
        assert!(p.get("none").is_none());
    }

    #[test]
    fn efficiency_uses_only_the_window_and_says_when_power_is_missing() {
        let rows: Vec<Value> = (0..10).map(|t| json!({"t": t as f64, "soc_power_uw": if (2..=6).contains(&t) { 80_000_000 } else { 10_000_000 }})).collect();
        assert_eq!(mean_between(&rows, "soc_power_uw", 2.0, 6.0), Some(80_000_000.0));
        let e = efficiency(&rows, (2.0, 6.0), 160, Some(40.0));
        assert_eq!((e["mean_power_w"].as_f64(), e["joules_per_output_token"].as_f64(), e["tokens_per_second_per_watt"].as_f64()), (Some(80.0), Some(2.0), Some(0.5)));
        assert_eq!(efficiency(&[json!({"t": 1.0})], (0.0, 5.0), 10, Some(1.0))["status"], "untested");
    }
}
