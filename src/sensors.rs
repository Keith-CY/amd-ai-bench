//! AMD device counters as a time series. Read-only; changes no power setting.
//!
//! The amdgpu power reading on an APU is package power, not GPU power and not outlet power; on a
//! discrete card it is the card's own. `power_source` records which, and `power_words` names it.
//!
//! A measured run also follows the engine server it started: the CPU time of its threads and on
//! which last-level cache (on a Ryzen, which CCD) they ran, its memory, and how long the machine
//! waited on CPU, memory and storage (Linux pressure stall information). None of it needs root.

use crate::client::Record;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn read_int(path: &PathBuf) -> Option<i64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// (name with unit, file) for every counter this host exposes. The GPU counters come from one
/// card, the one `sysinfo::measured_card` picks, so two AMD cards never write over each other.
/// `soc_power_uw` is that card's power reading, whatever it covers: see `power_source`.
pub fn sources() -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    if let Some((_, dev, _)) = crate::sysinfo::measured_card() {
        for (file, key) in [("mem_info_vram_used", "vram_used_bytes"), ("mem_info_gtt_used", "gtt_used_bytes"), ("gpu_busy_percent", "gpu_busy_percent")] {
            if dev.join(file).is_file() {
                out.push((key.to_string(), dev.join(file)));
            }
        }
        if let Some(hwmon) = card_hwmon(&dev) {
            if let Some(file) = power_file(&hwmon) {
                out.push(("soc_power_uw".to_string(), hwmon.join(file)));
            }
            for (file, key) in [("temp1_input", "gpu_temp_mc"), ("freq1_input", "gpu_clock_hz")] {
                if hwmon.join(file).is_file() {
                    out.push((key.to_string(), hwmon.join(file)));
                }
            }
        }
    }
    for entry in fs::read_dir("/sys/class/hwmon").into_iter().flatten().flatten() {
        if fs::read_to_string(entry.path().join("name")).unwrap_or_default().trim() == "k10temp" && entry.path().join("temp1_input").is_file() {
            out.push(("cpu_temp_mc".to_string(), entry.path().join("temp1_input")));
        }
    }
    out.sort();
    out.dedup_by(|a, b| a.0 == b.0);
    out
}

/// The amdgpu sensor folder of a card.
fn card_hwmon(dev: &std::path::Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(dev.join("hwmon")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| fs::read_to_string(p.join("name")).is_ok_and(|n| n.trim() == "amdgpu")).collect();
    found.sort();
    found.into_iter().next()
}

/// The power file of an amdgpu sensor folder: the average where the driver gives one, otherwise
/// the current reading (newer kernels give some discrete cards only that).
fn power_file(hwmon: &std::path::Path) -> Option<&'static str> {
    ["power1_average", "power1_input"].into_iter().find(|f| hwmon.join(f).is_file())
}

/// What the power reading of this machine covers, for the run's record: `package` on a chip with
/// integrated graphics (CPU, GPU and the rest of the chip), `card` on a discrete card (the card
/// alone), `unknown` when the ROCm kernel interface does not say.
pub fn power_source() -> Value {
    match crate::sysinfo::measured_card() {
        Some((card, dev, integrated)) => json!({
            "scope": match integrated { Some(true) => "package", Some(false) => "card", None => "unknown" },
            "card": card,
            "reading": card_hwmon(&dev).and_then(|h| power_file(&h)),
        }),
        None => json!({"scope": "unknown", "card": null, "reading": null}),
    }
}

/// What the power figures of a run cover: "package", "card" or "unknown". Runs recorded before the
/// tool said so are read from the probe: no memory of its own in the ROCm kernel interface means
/// integrated graphics.
pub fn power_scope(doc: &Value) -> &'static str {
    match doc["power"]["scope"].as_str() {
        Some("package") => "package",
        Some("card") => "card",
        Some(_) => "unknown",
        None => match doc["probe"]["kfd_nodes"][0]["local_mem_size_bytes"].as_i64() {
            Some(0) => "package",
            Some(_) => "card",
            None => "unknown",
        },
    }
}

/// How to name power figures of a scope: a column heading, a short word after a number of watts,
/// and the sentence that says what is counted.
pub fn power_words(scope: &str) -> (&'static str, &'static str, &'static str) {
    match scope {
        "package" => ("Package power", "package", "Package power as the chip reports it: CPU, GPU and the rest of the chip together, not outlet power."),
        "card" => ("Card power", "card", "The graphics card's own power reading: the CPU and the rest of the machine are not counted, so it cannot be set against the package power of a chip with integrated graphics."),
        _ => ("GPU power reading", "GPU reading", "The graphics driver's power reading; whether it covers the whole chip or only the graphics card is not known."),
    }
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

static WATCHED: AtomicU32 = AtomicU32::new(0);

/// Follow `pid` and the processes it starts in every recording from now on. The engine servers
/// this tool starts are followed while they run.
pub fn watch(pid: u32) {
    WATCHED.store(pid, Ordering::SeqCst);
}

/// Stop following `pid`, unless another process is followed by now.
pub fn unwatch(pid: u32) {
    let _ = WATCHED.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
}

pub fn watched() -> u32 {
    WATCHED.load(Ordering::SeqCst)
}

/// The process listening on a local TCP port, when it belongs to this user: a server the user
/// started can be followed too.
pub fn listening(port: u16) -> Option<u32> {
    let want = format!("{port:04X}");
    let mut inodes = HashSet::new();
    for file in ["/proc/net/tcp", "/proc/net/tcp6"] {
        for line in fs::read_to_string(file).unwrap_or_default().lines().skip(1) {
            let f: Vec<&str> = line.split_whitespace().collect();
            // local address, state 0A (listening), inode
            if f.len() > 9 && f[3] == "0A" && f[1].rsplit(':').next() == Some(want.as_str()) {
                inodes.insert(format!("socket:[{}]", f[9]));
            }
        }
    }
    if inodes.is_empty() {
        return None;
    }
    for entry in fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        let Ok(fds) = fs::read_dir(entry.path().join("fd")) else { continue };
        if fds.flatten().any(|fd| fs::read_link(fd.path()).is_ok_and(|l| inodes.contains(l.to_string_lossy().as_ref()))) {
            return Some(pid);
        }
    }
    None
}

/// `total=` of the `some` and `full` lines of a /proc/pressure file, in microseconds.
fn pressure_totals(text: &str) -> (Option<i64>, Option<i64>) {
    let total = |kind: &str| text.lines().find(|l| l.starts_with(kind)).and_then(|l| l.split_whitespace().find_map(|f| f.strip_prefix("total="))).and_then(|v| v.parse().ok());
    (total("some "), total("full "))
}

/// Busy ticks and all ticks of every CPU together, from /proc/stat, and how many CPUs it lists.
fn cpu_ticks(text: &str) -> Option<(i64, i64, usize)> {
    let v: Vec<i64> = text.lines().next()?.strip_prefix("cpu ")?.split_whitespace().filter_map(|x| x.parse().ok()).collect();
    let at = |i: usize| v.get(i).copied().unwrap_or(0);
    if v.len() < 4 {
        return None;
    }
    // user nice system idle iowait irq softirq steal; time spent running guests is inside user.
    let busy = at(0) + at(1) + at(2) + at(5) + at(6) + at(7);
    let cpus = text.lines().filter(|l| l.starts_with("cpu") && l.as_bytes().get(3).is_some_and(|b| b.is_ascii_digit())).count();
    Some((busy, busy + at(3) + at(4), cpus))
}

/// From a /proc/<pid>/stat or task stat line: the parent, user and system ticks together, and
/// the CPU it last ran on. The command name is in parentheses and may hold either.
fn proc_stat(text: &str) -> Option<(u32, i64, Option<usize>)> {
    let f: Vec<&str> = text[text.rfind(')')? + 1..].split_whitespace().collect();
    // f[0] is field 3 of proc(5), the state.
    let field = |n: usize| f.get(n - 3).and_then(|v| v.parse::<i64>().ok());
    Some((field(4)? as u32, field(14)? + field(15)?, field(39).map(|c| c as usize)))
}

/// A number from /proc/<pid>/status: the kB fields are given in bytes.
fn status_value(text: &str, key: &str) -> Option<i64> {
    let line = text.lines().find_map(|l| l.strip_prefix(key))?;
    let mut parts = line.split_whitespace();
    let v: i64 = parts.next()?.parse().ok()?;
    Some(if parts.next() == Some("kB") { v * 1024 } else { v })
}

/// CPUs from a list such as `0-5,12-17`.
fn cpu_list(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    out.extend(a..=b);
                }
            }
            None => out.extend(part.parse::<usize>().ok()),
        }
    }
    out
}

/// The last-level cache each CPU shares, numbered in order of their first CPU: on a Ryzen with
/// two CCDs, 0 and 1. Empty where the machine does not say.
fn l3_groups() -> HashMap<usize, usize> {
    let mut lists: Vec<Vec<usize>> = Vec::new();
    for entry in fs::read_dir("/sys/devices/system/cpu").into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.strip_prefix("cpu").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
            continue;
        }
        for index in fs::read_dir(entry.path().join("cache")).into_iter().flatten().flatten() {
            if fs::read_to_string(index.path().join("level")).is_ok_and(|l| l.trim() == "3") {
                let list = cpu_list(&fs::read_to_string(index.path().join("shared_cpu_list")).unwrap_or_default());
                if !list.is_empty() && !lists.contains(&list) {
                    lists.push(list);
                }
            }
        }
    }
    lists.sort_by_key(|l| l.iter().min().copied());
    lists.iter().enumerate().flat_map(|(i, l)| l.iter().map(move |c| (*c, i))).collect()
}

/// What the recorder knows between samples about the process it follows.
struct Follow {
    l3: HashMap<usize, usize>,
    groups: usize,
    pid: u32,
    family: Vec<u32>,
    family_at: u64,
    samples: u64,
    threads: HashMap<u32, i64>,
    ticks: i64,
    by_l3: Vec<i64>,
    last_all: Option<i64>,
}

impl Follow {
    fn new() -> Self {
        let l3 = l3_groups();
        let groups = l3.values().max().map_or(0, |m| m + 1);
        Follow { l3, groups, pid: 0, family: Vec::new(), family_at: 0, samples: 0, threads: HashMap::new(), ticks: 0, by_l3: vec![0; groups], last_all: None }
    }

    /// The followed process and every process it started, found from the parents in /proc.
    fn family(root: u32) -> Vec<u32> {
        let mut parent: Vec<(u32, u32)> = Vec::new();
        for entry in fs::read_dir("/proc").into_iter().flatten().flatten() {
            let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
            if let Some((ppid, _, _)) = fs::read_to_string(entry.path().join("stat")).ok().as_deref().and_then(proc_stat) {
                parent.push((pid, ppid));
            }
        }
        let mut out = vec![root];
        let mut i = 0;
        while i < out.len() {
            let p = out[i];
            out.extend(parent.iter().filter(|(_, pp)| *pp == p).map(|(c, _)| *c));
            i += 1;
        }
        out
    }

    fn add(&mut self, row: &mut Map<String, Value>) {
        for (file, name, full) in [("cpu", "cpu", false), ("memory", "memory", true), ("io", "io", true)] {
            if let Ok(text) = fs::read_to_string(format!("/proc/pressure/{file}")) {
                let (some, all) = pressure_totals(&text);
                row.extend(some.map(|v| (format!("psi_{name}_some_us"), json!(v))));
                row.extend(all.filter(|_| full).map(|v| (format!("psi_{name}_full_us"), json!(v))));
            }
        }
        let mut per_cpu = None;
        if let Some((busy, all, cpus)) = fs::read_to_string("/proc/stat").ok().as_deref().and_then(cpu_ticks) {
            row.insert("cpu_busy_ticks".into(), json!(busy));
            row.insert("cpu_all_ticks".into(), json!(all));
            row.insert("cpus".into(), json!(cpus));
            per_cpu = self.last_all.map(|last| (all - last) as f64 / cpus.max(1) as f64);
            self.last_all = Some(all);
        }
        let pid = watched();
        if pid != self.pid {
            *self = Follow { l3: std::mem::take(&mut self.l3), groups: self.groups, pid, family: vec![pid], family_at: 0, samples: 0, threads: HashMap::new(), ticks: 0, by_l3: vec![0; self.groups], last_all: self.last_all };
        }
        if pid == 0 || fs::metadata(format!("/proc/{pid}")).is_err() {
            return;
        }
        // Processes the server starts are looked for once a second.
        if self.samples >= self.family_at {
            self.family = Self::family(pid);
            self.family_at = self.samples + 4;
        }
        // The first sample of a process is the baseline: a server the user started may have run
        // for hours before.
        let first = self.samples == 0;
        self.samples += 1;
        let (mut busy_threads, mut seen) = (0, HashSet::new());
        let mut memory: [i64; 5] = [0; 5];
        for p in &self.family {
            let Ok(status) = fs::read_to_string(format!("/proc/{p}/status")) else { continue };
            for (i, key) in ["RssAnon:", "RssFile:", "RssShmem:", "VmSwap:", "Threads:"].iter().enumerate() {
                memory[i] += status_value(&status, key).unwrap_or(0);
            }
            for task in fs::read_dir(format!("/proc/{p}/task")).into_iter().flatten().flatten() {
                let Some(tid) = task.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
                let Some((_, ticks, cpu)) = fs::read_to_string(task.path().join("stat")).ok().as_deref().and_then(proc_stat) else { continue };
                let gained = if first { 0 } else { (ticks - self.threads.get(&tid).copied().unwrap_or(0)).max(0) };
                self.threads.insert(tid, ticks);
                seen.insert(tid);
                self.ticks += gained;
                if let Some(g) = cpu.and_then(|c| self.l3.get(&c)) {
                    self.by_l3[*g] += gained;
                }
                // A thread that ran for half the time since the last sample or more counts as busy.
                if per_cpu.is_some_and(|t| t > 0.0 && gained as f64 >= 0.5 * t) {
                    busy_threads += 1;
                }
            }
        }
        self.threads.retain(|tid, _| seen.contains(tid));
        row.insert("server_pid".into(), json!(pid));
        row.insert("server_cpu_ticks".into(), json!(self.ticks));
        for (i, key) in ["server_anon_bytes", "server_file_bytes", "server_shmem_bytes", "server_swap_bytes", "server_threads"].iter().enumerate() {
            row.insert(key.to_string(), json!(memory[i]));
        }
        if per_cpu.is_some() {
            row.insert("server_busy_threads".into(), json!(busy_threads));
        }
        if self.groups > 1 {
            for (g, t) in self.by_l3.iter().enumerate() {
                row.insert(format!("server_l3_{g}_ticks"), json!(t));
            }
        }
    }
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
        // The clock starts after the slow setup, so the first reading is taken at its start.
        let (src, mut follow) = (sources(), Follow::new());
        let origin = Instant::now();
        while !s.load(Ordering::Relaxed) {
            let mut row = sample(&src, origin.elapsed().as_secs_f64());
            if let Value::Object(m) = &mut row {
                follow.add(m);
            }
            r.lock().unwrap().push(row);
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
        "server_anon_peak_gib": gib(pick("server_anon_bytes", true)),
        "server_shmem_peak_gib": gib(pick("server_shmem_bytes", true)),
        "server_swap_peak_gib": gib(pick("server_swap_bytes", true)),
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
    // A counter at a moment: the last reading before it, or, for a span that starts before the
    // first reading (loading starts as the recording does), the first one within a second.
    let at = |key: &str, t: f64| {
        rows.iter().take_while(|r| r["t"].as_f64().is_some_and(|x| x <= t)).filter_map(|r| r[key].as_f64()).last()
            .or_else(|| rows.iter().take_while(|r| r["t"].as_f64().is_some_and(|x| x <= t + 1.0)).find_map(|r| r[key].as_f64()))
    };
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
        let seconds: f64 = spans.iter().map(|s| s.1 - s.0).sum();
        let cpus = rows.iter().find_map(|r| r["cpus"].as_f64());
        let all = change("cpu_all_ticks").filter(|t| *t > 0.0);
        // The server's counters start again with each server; a span in which one started
        // counts that server's ticks from zero.
        let server = |key: &str| {
            spans.iter().map(|s| {
                let before = rows.iter().take_while(|r| r["t"].as_f64().is_some_and(|x| x <= s.0)).last();
                let after = rows.iter().take_while(|r| r["t"].as_f64().is_some_and(|x| x <= s.1)).filter(|r| r["server_pid"].is_u64()).last()?;
                let end = after[key].as_f64()?;
                Some(match before.filter(|b| b["server_pid"] == after["server_pid"]) {
                    Some(b) => end - b[key].as_f64().unwrap_or(end),
                    None => end,
                })
            }).sum::<Option<f64>>()
        };
        let cores = |ticks: Option<f64>| Some(ticks? / all? * cpus?).map(|v| (v * 100.0).round() / 100.0);
        let pressure = |key: &str| change(key).filter(|_| seconds > 0.0).map(|us| (us / 1e6 / seconds * 1000.0).round() / 10.0);
        let server_ticks = server("server_cpu_ticks");
        let groups = rows.iter().filter_map(|r| r.as_object()).flat_map(|r| r.keys().filter_map(|k| k.strip_prefix("server_l3_")?.strip_suffix("_ticks")?.parse::<usize>().ok())).max().map_or(0, |m| m + 1);
        let by_l3: Option<Vec<f64>> = (groups > 1).then(|| (0..groups).map(|g| server(&format!("server_l3_{g}_ticks")).unwrap_or(0.0)).collect()).filter(|v: &Vec<f64>| v.iter().sum::<f64>() > 0.0);
        out.insert(name.to_string(), json!({
            "seconds": one(Some(seconds)),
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
            "cpu_busy_cores": cores(change("cpu_busy_ticks")),
            "server_cpu_cores": cores(server_ticks),
            "server_busy_threads_mean": one(mean("server_busy_threads")),
            "server_cpu_share_by_l3": by_l3.map(|v| { let t: f64 = v.iter().sum(); v.iter().map(|x| (x / t * 1000.0).round() / 1000.0).collect::<Vec<f64>>() }),
            "server_anon_peak_gib": gib(peak("server_anon_bytes")),
            "server_shmem_peak_gib": gib(peak("server_shmem_bytes")),
            "server_file_peak_gib": gib(peak("server_file_bytes")),
            "server_swap_peak_gib": gib(peak("server_swap_bytes")),
            "pressure_cpu_some_percent": pressure("psi_cpu_some_us"),
            "pressure_memory_some_percent": pressure("psi_memory_some_us"),
            "pressure_memory_full_percent": pressure("psi_memory_full_us"),
            "pressure_io_some_percent": pressure("psi_io_some_us"),
            "pressure_io_full_percent": pressure("psi_io_full_us"),
        }));
    }
    Value::Object(out)
}

/// Joules the package used between two moments of the recording, from its power readings
/// joined by straight lines. Nothing when there is no reading within a second of the span.
pub fn joules_between(rows: &[Value], from: f64, to: f64) -> Option<f64> {
    let pts: Vec<(f64, f64)> = rows.iter().filter_map(|r| Some((r["t"].as_f64()?, r["soc_power_uw"].as_f64()? / 1e6))).collect();
    if to <= from || !pts.iter().any(|p| p.0 >= from - 1.0 && p.0 <= to + 1.0) {
        return None;
    }
    let at = |t: f64| {
        let i = pts.partition_point(|p| p.0 < t);
        match (i.checked_sub(1).map(|j| pts[j]), pts.get(i)) {
            (Some(a), Some(b)) if b.0 > a.0 => a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0),
            (Some(a), _) => a.1,
            (None, Some(b)) => b.1,
            (None, None) => 0.0,
        }
    };
    let mut ts = vec![from];
    ts.extend(pts.iter().map(|p| p.0).filter(|t| *t > from && *t < to));
    ts.push(to);
    Some(ts.windows(2).map(|w| (at(w[0]) + at(w[1])) / 2.0 * (w[1] - w[0])).sum())
}

/// How long the machine is read at rest before the first cell; the first second is left out.
pub const IDLE: Duration = Duration::from_secs(6);

static IDLE_W: Mutex<Option<f64>> = Mutex::new(None);

/// Package power with nothing measured, as read before the first cell of this run.
pub fn idle_power() -> Option<f64> {
    *IDLE_W.lock().unwrap()
}

/// What the machine uses before anything is measured: package power, GPU use and busy CPU cores
/// over `span`, leaving out its first second. The energy figures of the run also give the share
/// above it. With a server the user started, its model is loaded and waiting.
pub fn idle(span: Duration) -> Value {
    let recorder = record(INTERVAL);
    std::thread::sleep(span);
    let rows: Vec<Value> = recorder.finish().into_iter().filter(|r| r["t"].as_f64().is_some_and(|t| t >= 1.0)).collect();
    let end = rows.last().and_then(|r| r["t"].as_f64()).unwrap_or(0.0);
    let watts = mean_between(&rows, "soc_power_uw", 1.0, end).map(|uw| uw / 1e6).filter(|w| *w > 0.0);
    *IDLE_W.lock().unwrap() = watts;
    let Some(watts) = watts else {
        return json!({"status": "untested", "reason": "this machine exposes no package power reading"});
    };
    let p = phases(&rows, &[("idle", vec![(rows.first().and_then(|r| r["t"].as_f64()).unwrap_or(1.0), end)])]);
    json!({
        "status": "complete",
        "basis": "package power reported by the chip before the first cell, nothing measured yet; not outlet power",
        "seconds": ((end - 1.0) * 10.0).round() / 10.0,
        "mean_power_w": (watts * 10.0).round() / 10.0,
        "gpu_busy_mean_percent": p["idle"]["gpu_busy_mean_percent"],
        "cpu_busy_cores": p["idle"]["cpu_busy_cores"],
    })
}

/// Energy over a list of spans: seconds, mean power, and joules per token, in all and above
/// the idle power of the run.
fn energy_of(rows: &[Value], spans: &[(f64, f64)], tokens: f64, per: &str, idle: Option<f64>) -> Option<Value> {
    let seconds: f64 = spans.iter().map(|s| s.1 - s.0).filter(|d| *d > 0.0).sum();
    let joules = spans.iter().filter(|s| s.1 > s.0).map(|s| joules_between(rows, s.0, s.1)).sum::<Option<f64>>()?;
    if seconds <= 0.0 || joules <= 0.0 {
        return None;
    }
    let round = |v: f64, k: f64| (v * k).round() / k;
    let per_token = |j: f64| (tokens > 0.0).then(|| round(j / tokens, 10000.0));
    let mut v = json!({"seconds": round(seconds, 10.0), "mean_power_w": round(joules / seconds, 10.0), "tokens": round(tokens, 10.0)});
    v[format!("joules_per_{per}_token")] = json!(per_token(joules));
    v[format!("joules_per_{per}_token_above_idle")] = json!(idle.and_then(|w| per_token((joules - w * seconds).max(0.0))));
    Some(v)
}

/// Requests of one size, as their reading and writing spans and the tokens each read and wrote.
pub struct Headline {
    pub tier: String,
    pub read: Vec<(f64, f64)>,
    pub write: Vec<(f64, f64)>,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// What a cell's recording is cut into, collected while the cell runs.
#[derive(Default)]
pub struct Track {
    pub spans: Vec<(String, Vec<(f64, f64)>)>,
    /// The one-user test: when it began and ended on the recording's clock, and the reply
    /// tokens of its requests.
    pub window: Option<(f64, f64, u64)>,
    pub headline: Option<Headline>,
    /// Each level of users: its name, its window on the recording's clock and the reply tokens
    /// written inside it.
    pub levels: Vec<(String, f64, f64, f64)>,
}

/// The request size the board ranks.
pub const HEADLINE: &str = "2048/256";

impl Track {
    pub fn span(&mut self, name: &str, spans: Vec<(f64, f64)>) {
        self.spans.push((name.to_string(), spans));
    }

    /// The one-user test, whose request clock started at `began` seconds of the recording and
    /// which ended at `ended`.
    pub fn single(&mut self, records: &[Record], began: f64, ended: f64) {
        let (read, write) = request_spans(records, began);
        self.span("read_prompt", read);
        self.span("write_reply", write);
        self.window = Some((began, ended, records.iter().filter(|r| r.ok).filter_map(|r| r.output_sequence_length).sum()));
        let mine: Vec<Record> = records.iter().filter(|r| r.ok && r.tier.as_deref() == Some(HEADLINE)).cloned().collect();
        if !mine.is_empty() {
            let (read, write) = request_spans(&mine, began);
            self.headline = Some(Headline {
                tier: HEADLINE.into(),
                read,
                write,
                input_tokens: mine.iter().filter_map(|r| r.server_prompt_n.or(r.input_sequence_length)).sum(),
                output_tokens: mine.iter().filter_map(|r| r.output_sequence_length).sum(),
            });
        }
    }

    /// A level of users whose clock started at `began` seconds of the recording.
    pub fn level(&mut self, users: u32, began: f64, level: &crate::load::Level) {
        let (from, to) = (began + level.from, began + level.to);
        self.span(&format!("users_{users}"), vec![(from, to)]);
        self.levels.push((users.to_string(), from, to, level.tokens()));
    }

    /// Write what the recording says into the cell: extremes, phases, energy of the one-user
    /// test with reading and writing apart, and the energy of each level of users.
    pub fn write(&self, cell: &mut Value, samples: &[Value]) {
        let idle = idle_power();
        cell["memory"] = extremes(samples);
        let named: Vec<(&str, Vec<(f64, f64)>)> = self.spans.iter().map(|(n, s)| (n.as_str(), s.clone())).collect();
        cell["phases"] = phases(samples, &named);
        if let Some((from, to, tokens)) = self.window {
            cell["efficiency"] = efficiency(samples, (from, to), tokens, cell["single"][HEADLINE]["output_token_throughput_per_user"]["median"].as_f64());
            if let (true, Some(h)) = (cell["efficiency"]["status"] == "complete", &self.headline) {
                cell["efficiency"]["idle_power_w"] = json!(idle.map(|w| (w * 10.0).round() / 10.0));
                cell["efficiency"]["by_phase"] = json!({
                    "tier": h.tier,
                    "read_prompt": energy_of(samples, &h.read, h.input_tokens as f64, "input", idle),
                    "write_reply": energy_of(samples, &h.write, h.output_tokens as f64, "output", idle),
                });
            }
        }
        for (users, from, to, tokens) in &self.levels {
            if cell["concurrency"][users].is_object() {
                if let Some(e) = energy_of(samples, &[(*from, *to)], *tokens, "output", idle) {
                    cell["concurrency"][users]["energy"] = e;
                }
            }
        }
    }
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
        // Loading starts a moment before the first reading.
        let late: Vec<Value> = rows.iter().map(|r| { let mut r = r.clone(); r["t"] = json!(r["t"].as_f64().unwrap() + 0.001); r }).collect();
        assert_eq!(phases(&late, &[("load", vec![(0.0, 4.5)])])["load"]["major_faults"].as_f64(), Some(40.0));
    }

    #[test]
    fn efficiency_uses_only_the_window_and_says_when_power_is_missing() {
        let rows: Vec<Value> = (0..10).map(|t| json!({"t": t as f64, "soc_power_uw": if (2..=6).contains(&t) { 80_000_000 } else { 10_000_000 }})).collect();
        assert_eq!(mean_between(&rows, "soc_power_uw", 2.0, 6.0), Some(80_000_000.0));
        let e = efficiency(&rows, (2.0, 6.0), 160, Some(40.0));
        assert_eq!((e["mean_power_w"].as_f64(), e["joules_per_output_token"].as_f64(), e["tokens_per_second_per_watt"].as_f64()), (Some(80.0), Some(2.0), Some(0.5)));
        assert_eq!(efficiency(&[json!({"t": 1.0})], (0.0, 5.0), 10, Some(1.0))["status"], "untested");
    }

    #[test]
    fn proc_files_are_read_as_the_kernel_writes_them() {
        let psi = "some avg10=1.50 avg60=0.20 avg300=0.05 total=123456\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=789\n";
        assert_eq!(pressure_totals(psi), (Some(123456), Some(789)));
        assert_eq!(pressure_totals("some avg10=0.00 avg60=0.00 avg300=0.00 total=5\n"), (Some(5), None));
        let stat = "cpu  100 5 50 1000 20 3 2 1 7 0\ncpu0 50 2 25 500 10 1 1 0 0 0\ncpu1 50 3 25 500 10 2 1 1 0 0\nintr 1 2\n";
        // busy = user + nice + system + irq + softirq + steal; all adds idle and iowait.
        assert_eq!(cpu_ticks(stat), Some((161, 1181, 2)));
        // A command name may hold spaces and parentheses.
        let line = "4242 (llama (srv) x) S 4200 4242 4200 0 -1 4194560 1 0 0 0 1500 250 0 0 20 0 30 0 100 1 1 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 13 0 0 0 0 0";
        assert_eq!(proc_stat(line), Some((4200, 1750, Some(13))));
        let status = "Name:\tllama-server\nThreads:\t31\nRssAnon:\t  2048 kB\nVmSwap:\t     0 kB\n";
        assert_eq!((status_value(status, "RssAnon:"), status_value(status, "Threads:"), status_value(status, "VmSwap:"), status_value(status, "RssFile:")), (Some(2 << 20), Some(31), Some(0), None));
        assert_eq!(cpu_list("0-5,12-17\n"), vec![0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]);
        assert_eq!(cpu_list("3"), vec![3]);
    }

    #[test]
    fn energy_joins_the_power_readings_with_straight_lines() {
        let rows: Vec<Value> = [(0.0, 10.0), (1.0, 10.0), (2.0, 30.0), (3.0, 30.0)].iter().map(|(t, w)| json!({"t": t, "soc_power_uw": w * 1e6})).collect();
        // 10 W for a second, then a ramp to 30 W over the next.
        assert_eq!(joules_between(&rows, 0.0, 2.0), Some(30.0));
        // Half a second inside the ramp: from 15 to 25 W.
        assert_eq!(joules_between(&rows, 1.25, 1.75), Some(10.0));
        assert_eq!(joules_between(&rows, 9.0, 10.0), None);
        let e = energy_of(&rows, &[(0.0, 1.0), (2.0, 3.0)], 20.0, "output", Some(5.0)).unwrap();
        assert_eq!((e["seconds"].as_f64(), e["mean_power_w"].as_f64(), e["joules_per_output_token"].as_f64(), e["joules_per_output_token_above_idle"].as_f64()), (Some(2.0), Some(20.0), Some(2.0), Some(1.5)));
        assert!(energy_of(&rows, &[(0.0, 1.0)], 10.0, "input", None).unwrap()["joules_per_input_token_above_idle"].is_null());
    }

    #[test]
    fn the_server_counters_start_again_with_each_server() {
        // Two CPUs at 100 ticks a second each; the first server uses one core, the second half
        // a core, all of it on the second cache group, while the machine waits on memory a
        // tenth of the time.
        let rows: Vec<Value> = (0..=20).map(|t| {
            let (pid, ticks) = if t <= 10 { (11, 100 * t) } else { (22, 50 * (t - 10)) };
            json!({"t": t as f64, "cpus": 2, "cpu_all_ticks": 200 * t, "cpu_busy_ticks": 150 * t, "psi_memory_some_us": 100_000 * t,
                "server_pid": pid, "server_cpu_ticks": ticks, "server_l3_0_ticks": 0, "server_l3_1_ticks": ticks, "server_anon_bytes": (pid as i64) << 30, "server_shmem_bytes": 3i64 << 30, "server_busy_threads": pid / 11})
        }).collect();
        let p = phases(&rows, &[("first", vec![(2.0, 8.0)]), ("second", vec![(10.0, 20.0)]), ("both", vec![(4.0, 6.0), (14.0, 16.0)])]);
        assert_eq!((p["first"]["server_cpu_cores"].as_f64(), p["first"]["cpu_busy_cores"].as_f64()), (Some(1.0), Some(1.5)));
        // The second server started inside the span: its ticks count from zero.
        assert_eq!(p["second"]["server_cpu_cores"].as_f64(), Some(0.5));
        assert_eq!(p["both"]["server_cpu_cores"].as_f64(), Some(0.75));
        assert_eq!(p["second"]["server_cpu_share_by_l3"], json!([0.0, 1.0]));
        // The sample at 10 s, the first server's last, falls inside the second span too.
        assert_eq!((p["first"]["pressure_memory_some_percent"].as_f64(), p["first"]["server_anon_peak_gib"].as_f64(), p["second"]["server_busy_threads_mean"].as_f64()), (Some(10.0), Some(11.0), Some(1.9)));
        assert!(p["first"]["pressure_io_some_percent"].is_null());
        assert_eq!(p["first"]["server_shmem_peak_gib"].as_f64(), Some(3.0));
    }

    #[test]
    fn a_track_splits_the_energy_of_the_headline_requests_and_of_each_level() {
        let rows: Vec<Value> = (0..=40).map(|t| json!({"t": t as f64, "soc_power_uw": if t < 20 { 50e6 } else { 100e6 }})).collect();
        let req = |tier: &str, start: f64, first: f64, end: f64, inp: u64, out: u64| Record { ok: true, tier: Some(tier.into()), start: Some(start), end: Some(end), time_to_first_token: Some(first), input_sequence_length: Some(inp), output_sequence_length: Some(out), ..Default::default() };
        let mut track = Track::default();
        // The requests' clock starts at 2 s. The two headline requests read for 2 s each and
        // write for 4 s and 2 s, all at 50 W.
        track.single(&[req(HEADLINE, 0.0, 2.0, 6.0, 2048, 256), req("512/128", 6.0, 1.0, 9.0, 512, 128), req(HEADLINE, 9.0, 2.0, 13.0, 2048, 256)], 2.0, 16.0);
        let level = crate::load::Level { rows: vec![req("2048/256", 0.0, 0.0, 10.0, 2048, 500)], concurrency: 4, from: 2.0, to: 12.0, cut_short: false, limit: 104.0, gave_up: false };
        track.level(4, 20.0, &level);
        let mut cell = json!({"single": {HEADLINE: {"output_token_throughput_per_user": {"median": 64.0}}}, "concurrency": {"4": {"status": "complete"}}});
        track.write(&mut cell, &rows);
        let e = &cell["efficiency"];
        assert_eq!((e["output_tokens"].as_u64(), e["by_phase"]["tier"].as_str()), (Some(640), Some(HEADLINE)));
        assert_eq!((e["by_phase"]["read_prompt"]["seconds"].as_f64(), e["by_phase"]["read_prompt"]["joules_per_input_token"].as_f64()), (Some(4.0), Some(0.0488)));
        assert_eq!(e["by_phase"]["write_reply"]["joules_per_output_token"].as_f64(), Some(0.5859));
        // 400 of the 500 reply tokens fall in the level's window, 10 s at 100 W.
        assert_eq!((cell["concurrency"]["4"]["energy"]["tokens"].as_f64(), cell["concurrency"]["4"]["energy"]["joules_per_output_token"].as_f64()), (Some(400.0), Some(2.5)));
        assert!(cell["phases"]["users_4"].is_object() && cell["phases"]["read_prompt"]["spans"] == 3);
    }
}
