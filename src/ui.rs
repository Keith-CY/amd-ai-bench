//! Live terminal dashboard.
//!
//! Built to stay out of the measurement: the request path only touches a few atomics, and a
//! single thread redraws four times a second, sending only the rows that changed. When the
//! dashboard is off (output is not a terminal, the window is too small, or `--ui off`), every
//! call here is a no-op apart from `line`, which prints the progress text as before.
//!
//! The live tokens-per-second figure counts stream chunks and is only an on-screen estimate.
//! Results are computed from the request records, never from anything in this file.

use crate::sensors;
use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const SLOTS: usize = 64;
#[allow(clippy::declare_interior_mutable_const)]
const ZERO32: AtomicU32 = AtomicU32::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ZERO8: AtomicU8 = AtomicU8::new(0);

static ACTIVE: AtomicBool = AtomicBool::new(false);
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SLOT_CHUNKS: [AtomicU32; SLOTS] = [ZERO32; SLOTS];
static SLOT_TARGET: [AtomicU32; SLOTS] = [ZERO32; SLOTS];
/// 0 idle, 1 waiting for the first token, 2 writing.
static SLOT_STATE: [AtomicU8; SLOTS] = [ZERO8; SLOTS];
static SHOW_TEXT: AtomicBool = AtomicBool::new(true);
/// Set while a test sends the user's own requests: reply text is not shown, whatever the toggle says.
static PRIVATE_TEXT: AtomicBool = AtomicBool::new(false);

pub fn private_text(on: bool) {
    PRIVATE_TEXT.store(on, Relaxed);
    if let Ok(mut t) = TEXT.lock() {
        t.clear();
    }
}
static STOP_AFTER_CELL: AtomicBool = AtomicBool::new(false);
static QUIT: AtomicBool = AtomicBool::new(false);
/// Only a real run publishes its state for `status` and `watch`; a viewer must never overwrite it.
static PUBLISH: AtomicBool = AtomicBool::new(false);
static THEME: AtomicU8 = AtomicU8::new(0);
static TEXT: Mutex<String> = Mutex::new(String::new());
static STATE: Mutex<Option<State>> = Mutex::new(None);
static TERMIOS: OnceLock<libc::termios> = OnceLock::new();
static THREAD: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
/// A full-screen page (plan before the run, summary after it) that replaces the live frame.
static PAGE: Mutex<Option<Vec<String>>> = Mutex::new(None);
static KEYS: Mutex<VecDeque<u8>> = Mutex::new(VecDeque::new());

thread_local! {
    static SLOT: Cell<usize> = const { Cell::new(0) };
}

const RESTORE: &[u8] = b"\x1b[?2026l\x1b[0m\x1b[?25h\x1b[?1049l";

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Theme {
    Panel,
    Quiet,
    Score,
}

impl Theme {
    pub fn parse(s: &str) -> Option<Theme> {
        match s {
            "panel" => Some(Theme::Panel),
            "quiet" => Some(Theme::Quiet),
            "score" | "scoreboard" => Some(Theme::Score),
            _ => None,
        }
    }
    fn from_u8(v: u8) -> Theme {
        [Theme::Panel, Theme::Quiet, Theme::Score][v as usize % 3]
    }
}

#[derive(Clone, Default)]
struct Step {
    name: String,
    /// 0 to do, 1 running, 2 done, 3 failed.
    state: u8,
    result: String,
    subs: Vec<(String, String, u8)>,
    /// How many rows the step will have, when known; makes the overall progress honest.
    parts: usize,
    /// Expected share of the cell's time; 1 when nothing better is known.
    weight: f64,
}

#[derive(Default)]
struct State {
    model: String,
    backend: String,
    cell: (usize, usize),
    steps: Vec<Step>,
    engine: Vec<(u8, String)>,
    events: VecDeque<String>,
    log: Vec<String>,
    timed: Option<(Instant, Duration)>,
    users: usize,
    started: Option<Instant>,
    /// One live tokens-per-second sample a second.
    hist: VecDeque<f64>,
    tps: f64,
    sensors: Sensors,
    snapshot: Option<PathBuf>,
    /// Set while an image test runs: the panel shows pictures and denoising steps, not users and tokens.
    image: Option<Image>,
    /// The cell runs on the NPU: the panel shows what the NPU reports, with the GPU beside it.
    npu: bool,
    npu_name: String,
    /// Set by a test that has its own rows to show in place of the users: sizes, rates, turns.
    board: Option<Board>,
}

#[derive(Default, Clone)]
struct Board {
    title: String,
    note: String,
    /// Label, bar from 0 to 1 when there is one, value, and 0 waiting, 1 running, 2 done, 3 failed.
    rows: Vec<(String, Option<f64>, String, u8)>,
}

#[derive(Default, Clone)]
struct Image {
    /// Pictures asked for, the warm-up one included.
    total: usize,
    /// Seconds each finished picture took.
    times: Vec<f64>,
    step: u32,
    steps: u32,
    rate: f64,
    note: String,
    prompt: String,
}

#[derive(Default, Clone)]
struct Sensors {
    busy: Option<f64>,
    vram_used: Option<f64>,
    vram_total: Option<f64>,
    temp: Option<f64>,
    power: Option<f64>,
    /// Share of the last second the NPU was powered on.
    npu_awake: Option<f64>,
}

// ---------------------------------------------------------------- request path (hot)

/// Name the dashboard row the calling thread reports to. Worker `i` of a load test calls this once.
pub fn set_slot(i: usize) {
    SLOT.with(|s| s.set(i.min(SLOTS - 1)));
}

pub fn request_begin(max_tokens: u32) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let i = SLOT.with(|s| s.get());
    SLOT_CHUNKS[i].store(0, Relaxed);
    SLOT_TARGET[i].store(max_tokens, Relaxed);
    SLOT_STATE[i].store(1, Relaxed);
    if i == 0 && SHOW_TEXT.load(Relaxed) {
        if let Ok(mut t) = TEXT.try_lock() {
            t.clear();
        }
    }
}

/// One stream chunk arrived. Two relaxed atomic updates; the text copy only for the first row.
#[inline]
pub fn chunk(text: &str) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let i = SLOT.with(|s| s.get());
    CHUNKS.fetch_add(1, Relaxed);
    SLOT_CHUNKS[i].fetch_add(1, Relaxed);
    SLOT_STATE[i].store(2, Relaxed);
    if i == 0 && SHOW_TEXT.load(Relaxed) && !PRIVATE_TEXT.load(Relaxed) {
        if let Ok(mut t) = TEXT.try_lock() {
            t.push_str(text);
            if t.len() > 2048 {
                let cut = t.len() - 1024;
                let cut = (cut..t.len()).find(|&c| t.is_char_boundary(c)).unwrap_or(0);
                t.drain(..cut);
            }
        }
    }
}

pub fn request_end(ok: bool) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    SLOT_STATE[SLOT.with(|s| s.get())].store(0, Relaxed);
    DONE.fetch_add(1, Relaxed);
    if !ok {
        FAILED.fetch_add(1, Relaxed);
    }
}

// ---------------------------------------------------------------- coarse events

fn with(f: impl FnOnce(&mut State)) {
    if ACTIVE.load(Relaxed) {
        if let Some(s) = STATE.lock().unwrap().as_mut() {
            f(s);
        }
    }
}

/// Progress text. Printed as a line when the dashboard is off, shown under "latest" when it is on.
pub fn line(text: String) {
    if !ACTIVE.load(Relaxed) {
        eprintln!("{text}");
        return;
    }
    with(|s| {
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            s.log.push(l.to_string());
            // The header already names the model and engine; drop that prefix from the feed.
            let short = l.strip_prefix(s.model.as_str()).and_then(|r| r.split_once(' ')).map_or(l, |x| x.1);
            s.events.push_front(short.to_string());
            s.events.truncate(16);
        }
    });
}

#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { $crate::ui::line(format!($($t)*)) };
}

pub fn cell(index: usize, total: usize, model: &str, backend: &str, steps: &[&str]) {
    PUBLISH.store(true, Relaxed);
    with(|s| {
        s.model = model.to_string();
        s.backend = backend.to_string();
        if s.cell.0 == 0 {
            // The clock starts with the first cell, not with the plan page before it.
            s.started = Some(Instant::now());
        }
        s.cell = (index, total);
        s.steps = steps.iter().map(|n| Step { name: n.to_string(), weight: 1.0, ..Default::default() }).collect();
        s.engine.clear();
        s.hist.clear();
        s.timed = None;
        s.users = 1;
        s.image = None;
        s.board = None;
        s.npu = backend.to_lowercase().contains("npu");
    });
}

/// Give the running test its own rows in place of the users. `labels` are shown as waiting.
pub fn board(title: &str, note: &str, labels: &[String]) {
    // The note shares the box's top edge with the title; one that does not fit is left out.
    let note = if title.chars().count() + note.chars().count() <= 26 { note } else { "" };
    with(|s| s.board = Some(Board { title: title.to_string(), note: note.to_string(), rows: labels.iter().map(|l| (l.clone(), None, String::new(), 0)).collect() }));
}

/// Set one row of the board, adding it when the label is new. `state` is 1 running, 2 done, 3 failed.
pub fn board_row(label: &str, frac: Option<f64>, value: &str, state: u8) {
    with(|s| {
        if let Some(b) = s.board.as_mut() {
            let row = (label.to_string(), frac.map(|f| f.clamp(0.0, 1.0)), value.to_string(), state);
            match b.rows.iter_mut().find(|r| r.0 == label) {
                Some(r) => *r = row,
                None => b.rows.push(row),
            }
        }
    });
}

/// Where an image test stands. `times` holds the seconds of each finished picture, `step` of
/// `steps` is the denoising step of the one being drawn, `rate` its steps per second.
pub fn image(total: usize, times: &[f64], step: u32, steps: u32, rate: f64, note: &str, prompt: &str) {
    with(|s| s.image = Some(Image { total, times: times.to_vec(), step, steps, rate, note: note.to_string(), prompt: prompt.to_string() }));
}

/// Start a step. The one that was running is marked done.
pub fn step(name: &str) {
    with(|s| {
        s.board = None;
        for st in &mut s.steps {
            if st.state == 1 {
                st.state = 2;
            }
        }
        match s.steps.iter_mut().find(|st| st.name == name) {
            Some(st) => st.state = 1,
            None => s.steps.push(Step { name: name.to_string(), state: 1, weight: 1.0, ..Default::default() }),
        }
        s.timed = None;
        s.users = 1;
    });
}

/// Finish the running step with its headline figure, or mark it failed.
pub fn result(text: &str, ok: bool) {
    with(|s| {
        if let Some(st) = s.steps.iter_mut().find(|st| st.state == 1) {
            st.result = text.to_string();
            st.state = if ok { 2 } else { 3 };
            for sub in &mut st.subs {
                if sub.2 == 1 {
                    sub.2 = if ok { 2 } else { 3 };
                }
            }
        }
        s.timed = None;
    });
}

/// A row under the running step (one load level, one input size). Empty value means "running now".
pub fn sub(label: &str, value: &str) {
    with(|s| {
        if let Some(st) = s.steps.iter_mut().find(|st| st.state == 1) {
            let state = if value.is_empty() { 1 } else { 2 };
            match st.subs.iter_mut().find(|x| x.0 == label) {
                Some(x) => (x.1, x.2) = (value.to_string(), state),
                None => st.subs.push((label.to_string(), value.to_string(), state)),
            }
        }
    });
}

/// Expected seconds of each step of the current cell, by name, so progress follows time, not step count.
pub fn weights(seconds: &[(String, f64)]) {
    with(|s| {
        for st in &mut s.steps {
            if let Some((_, w)) = seconds.iter().find(|(n, _)| *n == st.name) {
                st.weight = w.max(0.1);
            }
        }
    });
}

/// The running step will have this many rows (load levels, input sizes).
pub fn parts(n: usize) {
    with(|s| {
        if let Some(st) = s.steps.iter_mut().find(|st| st.state == 1) {
            st.parts = n;
        }
    });
}

/// The running step lasts this long from now; draws its progress bar.
pub fn timed(d: Duration) {
    with(|s| s.timed = Some((Instant::now(), d)));
}

pub fn users(n: usize) {
    with(|s| s.users = n.clamp(1, SLOTS));
    for i in 0..SLOTS {
        SLOT_STATE[i].store(0, Relaxed);
    }
}

/// Facts about what the engine did: (0 good, 1 caution, 2 bad, text).
pub fn engine(facts: Vec<(u8, String)>) {
    with(|s| s.engine = facts);
}

/// True once the user pressed `q`: finish the current cell, then stop.
pub fn stop_requested() -> bool {
    STOP_AFTER_CELL.load(Relaxed)
}

// ---------------------------------------------------------------- terminal

fn size() -> Option<(usize, usize)> {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    if unsafe { libc::ioctl(2, libc::TIOCGWINSZ, &mut ws) } == 0 && ws.ws_col > 0 {
        return Some((ws.ws_col as usize, ws.ws_row as usize));
    }
    None
}

extern "C" fn on_signal(sig: libc::c_int) {
    // Only async-signal-safe calls: put the terminal back, then die of the same signal.
    unsafe {
        libc::write(2, RESTORE.as_ptr() as *const libc::c_void, RESTORE.len());
        if let Some(t) = TERMIOS.get() {
            libc::tcsetattr(0, libc::TCSANOW, t);
        }
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

fn restore_terminal() {
    let _ = std::io::stderr().write_all(RESTORE);
    if let Some(t) = TERMIOS.get() {
        unsafe { libc::tcsetattr(0, libc::TCSANOW, t) };
    }
}

/// Turn the dashboard on if the terminal can show it. `mode` is auto, on or off.
/// With `on` and no terminal, frames are still built (for the snapshot file) at 120 by 40.
pub fn start(mode: &str, theme: Theme, show_text: bool) -> bool {
    let tty = unsafe { libc::isatty(2) } == 1;
    let dumb = std::env::var("TERM").map_or(true, |t| t == "dumb");
    let big_enough = size().is_some_and(|(c, r)| (c >= 80 && r >= 22) || (c >= 60 && r >= 30));
    let on = match mode {
        "off" => false,
        "on" => true,
        _ => tty && !dumb && big_enough,
    };
    if !on || ACTIVE.swap(true, Relaxed) {
        return on;
    }
    THEME.store(theme as u8, Relaxed);
    SHOW_TEXT.store(show_text, Relaxed);
    QUIT.store(false, Relaxed);
    *STATE.lock().unwrap() = Some(State { started: Some(Instant::now()), users: 1, snapshot: std::env::var_os("AMD_AI_BENCH_UI_SNAPSHOT").map(PathBuf::from), ..Default::default() });
    if tty {
        unsafe {
            let mut t: libc::termios = std::mem::zeroed();
            // Under `timeout`, or after `&`, this process is not the terminal's foreground job. Changing
            // the terminal's mode or reading keys from there would suspend it, so it only draws.
            let foreground = libc::tcgetpgrp(0) == libc::getpgrp();
            libc::signal(libc::SIGTTOU, libc::SIG_IGN);
            if foreground && libc::isatty(0) == 1 && libc::tcgetattr(0, &mut t) == 0 {
                let _ = TERMIOS.set(t);
                // Keys arrive one at a time and are not echoed. Ctrl-C still raises SIGINT.
                t.c_lflag &= !(libc::ICANON | libc::ECHO);
                t.c_cc[libc::VMIN] = 1;
                t.c_cc[libc::VTIME] = 0;
                libc::tcsetattr(0, libc::TCSANOW, &t);
                std::thread::spawn(keys);
            }
            libc::signal(libc::SIGINT, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
            libc::signal(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        }
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            hook(info);
        }));
        let _ = std::io::stderr().write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J");
    }
    *THREAD.lock().unwrap() = Some(std::thread::spawn(move || draw_loop(tty)));
    true
}

/// Leave the dashboard and print everything that was reported, so it stays in the scrollback.
pub fn finish() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    QUIT.store(true, Relaxed);
    if let Some(h) = THREAD.lock().unwrap().take() {
        let _ = h.join();
    }
    ACTIVE.store(false, Relaxed);
    if unsafe { libc::isatty(2) } == 1 {
        restore_terminal();
    }
    if let Some(s) = STATE.lock().unwrap().take() {
        for l in s.log {
            eprintln!("{l}");
        }
    }
}

/// True when the dashboard is drawing on a real terminal and can take keys.
pub fn interactive() -> bool {
    ACTIVE.load(Relaxed) && TERMIOS.get().is_some()
}

/// Show a full-screen page instead of the live frame; `None` goes back to the live frame.
pub fn page(lines: Option<Vec<String>>) {
    if lines.is_none() {
        KEYS.lock().unwrap().clear();
    }
    *PAGE.lock().unwrap() = lines;
}

/// Next key pressed while a page is shown. Waits up to `wait`.
pub fn key(wait: Duration) -> Option<u8> {
    let until = Instant::now() + wait;
    loop {
        if let Some(k) = KEYS.lock().unwrap().pop_front() {
            return Some(k);
        }
        if Instant::now() >= until || !ACTIVE.load(Relaxed) {
            return None;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

/// Terminal width and height the pages should be laid out for.
pub fn dims() -> (usize, usize) {
    size().unwrap_or((120, 40))
}

fn keys() {
    let mut b = [0u8; 1];
    while !QUIT.load(Relaxed) && unsafe { libc::read(0, b.as_mut_ptr() as *mut libc::c_void, 1) } == 1 {
        if PAGE.lock().unwrap().is_some() {
            KEYS.lock().unwrap().push_back(b[0]);
            continue;
        }
        match b[0] {
            b'q' => {
                STOP_AFTER_CELL.store(true, Relaxed);
                line("Stopping after this cell (q pressed)".into());
            }
            b'o' => {
                SHOW_TEXT.fetch_xor(true, Relaxed);
            }
            b't' => {
                THEME.store((THEME.load(Relaxed) + 1) % 3, Relaxed);
            }
            _ => {}
        }
    }
}

fn draw_loop(tty: bool) {
    let sources = sensors::sources();
    let vram_total = sources.iter().find(|(k, _)| k == "vram_used_bytes").and_then(|(_, p)| std::fs::read_to_string(p.with_file_name("mem_info_vram_total")).ok()).and_then(|t| t.trim().parse::<f64>().ok());
    let truecolor = std::env::var("COLORTERM").is_ok_and(|c| c.contains("truecolor") || c.contains("24bit")) || !tty;
    let color = std::env::var_os("NO_COLOR").is_none();
    let mut prev: Vec<String> = Vec::new();
    let mut prev_dims = (0, 0, 9u8);
    let mut ticks: VecDeque<(Instant, u64)> = VecDeque::new();
    // Sensors, the speed history and the files for other terminals move once a second; the frame
    // itself is drawn ten times a second, so replies and progress bars move smoothly on screen
    // and in recordings.
    let mut next_second = Instant::now();
    let mut out = String::new();
    // The NPU has no load counter. Its driver does say how long it has been powered, which shows
    // whether it is in use at all.
    let npu_dir = (0..4).map(|i| PathBuf::from(format!("/sys/class/accel/accel{i}/device"))).find(|p| p.join("vbnv").exists());
    let read = |p: PathBuf| std::fs::read_to_string(p).ok().map(|t| t.trim().to_string());
    if let Some(d) = &npu_dir {
        let name = format!("{} · firmware {}", read(d.join("vbnv")).unwrap_or_default(), read(d.join("fw_version")).unwrap_or_else(|| "unknown".into()));
        with(|s| s.npu_name = name);
    }
    let mut npu_last: Option<(Instant, f64)> = None;
    loop {
        let quitting = QUIT.load(Relaxed);
        let now = Instant::now();
        ticks.push_back((now, CHUNKS.load(Relaxed)));
        // The live speed is what was written over about the last second.
        while ticks.len() > 2 && ticks.get(1).is_some_and(|t| now.duration_since(t.0) >= Duration::from_secs(1)) {
            ticks.pop_front();
        }
        let second = now >= next_second;
        if second {
            next_second = (next_second + Duration::from_secs(1)).max(now);
        }
        let (cols, rows) = if tty { size().unwrap_or((120, 40)) } else { (120, 40) };
        let theme = Theme::from_u8(THEME.load(Relaxed));
        let frame = {
            let mut guard = STATE.lock().unwrap();
            let Some(s) = guard.as_mut() else { break };
            if let (Some(a), Some(b)) = (ticks.front(), ticks.back()) {
                let dt = b.0.duration_since(a.0).as_secs_f64();
                s.tps = if dt > 0.2 { (b.1 - a.1) as f64 / dt } else { 0.0 };
            }
            if let Some(im) = &s.image {
                s.tps = im.rate;
            }
            if second {
                s.hist.push_back(s.tps);
                let awake = npu_dir.as_ref().and_then(|d| read(d.join("power/runtime_active_time"))).and_then(|t| t.parse::<f64>().ok()).map(|ms| (now, ms));
                let npu_awake = awake.zip(npu_last).map(|((t1, a1), (t0, a0))| ((a1 - a0) / (t1.duration_since(t0).as_secs_f64() * 1000.0).max(1.0)).clamp(0.0, 1.0));
                npu_last = awake;
                while s.hist.len() > 240 {
                    s.hist.pop_front();
                }
                let v = sensors::sample(&sources, 0.0);
                s.sensors = Sensors {
                    busy: v["gpu_busy_percent"].as_f64(),
                    vram_used: v["vram_used_bytes"].as_f64(),
                    vram_total,
                    temp: v["gpu_temp_mc"].as_f64().map(|t| t / 1000.0),
                    power: v["soc_power_uw"].as_f64().map(|p| p / 1e6),
                    npu_awake,
                };
            }
            let page = PAGE.lock().unwrap().clone();
            let lines = match page {
                Some(mut p) => {
                    p.truncate(rows.saturating_sub(1));
                    p
                }
                None => frame(s, theme, cols, rows.saturating_sub(1)),
            };
            if second {
                if let Some(p) = &s.snapshot {
                    let _ = std::fs::write(p, lines.join("\n"));
                }
                // Once a second, for `status` and `watch` in another terminal: one small file each.
                if PUBLISH.load(Relaxed) {
                let dir = crate::engine::home();
                let now_step = s.steps.iter().find(|x| x.state == 1).map_or("", |x| x.name.as_str());
                let status = serde_json::json!({"pid": std::process::id(), "model": s.model, "engine": s.backend, "cell": s.cell.0, "cells": s.cell.1, "step": now_step,
                    "elapsed_seconds": s.started.map_or(0, |t| t.elapsed().as_secs()), "percent": (overall(s) * 100.0).round(), "tokens_per_second": (s.tps * 10.0).round() / 10.0, "failed": FAILED.load(Relaxed)});
                let _ = std::fs::write(dir.join("live.json"), status.to_string());
                let _ = std::fs::write(dir.join("live.frame"), frame(s, theme, 120, 40).join("\n"));
                }
            }
            lines
        };
        if tty {
            out.clear();
            out.push_str("\x1b[?2026h");
            let dims = (cols, rows, theme as u8);
            if dims != prev_dims {
                out.push_str("\x1b[2J");
                prev.clear();
                prev_dims = dims;
            }
            for (i, l) in frame.iter().enumerate().take(rows) {
                if prev.get(i) != Some(l) {
                    let _ = write!(out, "\x1b[{};1H", i + 1);
                    paint(l, color, truecolor, &mut out);
                    out.push_str("\x1b[0m\x1b[K");
                }
            }
            for i in frame.len()..prev.len().min(rows) {
                let _ = write!(out, "\x1b[{};1H\x1b[K", i + 1);
            }
            out.push_str("\x1b[?2026l");
            if out.len() > 16 {
                let _ = std::io::stderr().write_all(out.as_bytes());
            }
            prev = frame;
        }
        if quitting {
            break;
        }
        // A page reacts to keys, so it redraws sooner. Without a terminal nothing is drawn, so the
        // loop only needs its once-a-second work.
        std::thread::sleep(Duration::from_millis(if PAGE.lock().unwrap().is_some() { 60 } else if tty { 100 } else { 250 }));
    }
}

// ---------------------------------------------------------------- drawing
//
// Lines are built in a small markup, `{class:text}`, where class is one letter or `#rrggbb`.
// Text from outside (model names, generated text) goes through `clean` first.

pub(crate) fn clean(s: &str) -> String {
    s.chars().map(|c| if c == '{' || c == '}' || c.is_control() || (c as u32) >= 0x250 { ' ' } else { c }).collect()
}

fn spans(l: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut rest = l;
    while let Some(a) = rest.find('{') {
        if a > 0 {
            out.push(("", &rest[..a]));
        }
        let Some(colon) = rest[a..].find(':') else { break };
        let Some(end) = rest[a..].find('}') else { break };
        out.push((&rest[a + 1..a + colon], &rest[a + colon + 1..a + end]));
        rest = &rest[a + end + 1..];
    }
    if !rest.is_empty() {
        out.push(("", rest));
    }
    out
}

pub(crate) fn vis(l: &str) -> usize {
    spans(l).iter().map(|(_, t)| t.chars().count()).sum()
}

/// Pad to `w` columns, or cut to fit.
pub(crate) fn pad(l: &str, w: usize) -> String {
    let n = vis(l);
    if n <= w {
        return format!("{l}{}", " ".repeat(w - n));
    }
    let mut out = String::new();
    let mut left = w;
    for (class, text) in spans(l) {
        if left == 0 {
            break;
        }
        let t: String = text.chars().take(left).collect();
        left -= t.chars().count();
        if class.is_empty() {
            out.push_str(&t);
        } else {
            let _ = write!(out, "{{{class}:{t}}}");
        }
    }
    out
}

fn paint(l: &str, color: bool, truecolor: bool, out: &mut String) {
    for (class, text) in spans(l) {
        if !color || class.is_empty() {
            if color {
                out.push_str("\x1b[0m");
            }
            out.push_str(text);
            continue;
        }
        let code = match class {
            "d" => "\x1b[0;90m",
            "b" => "\x1b[0;1;97m",
            "g" => "\x1b[0;32m",
            "y" => "\x1b[0;33m",
            "r" => "\x1b[0;31m",
            "o" => "\x1b[0;38;5;208m",
            "c" => "\x1b[0;36m",
            "k" => "\x1b[0;7m",
            "R" => "\x1b[0;1;97;41m",
            _ => "",
        };
        if !code.is_empty() {
            out.push_str(code);
        } else if let Some((r, g, b)) = hex(class) {
            if truecolor {
                let _ = write!(out, "\x1b[0;38;2;{r};{g};{b}m");
            } else {
                // The 6x6x6 colour cube every 256-colour terminal has.
                let q = |v: u8| (v as u16 * 5 / 255) as u8;
                let _ = write!(out, "\x1b[0;38;5;{}m", 16 + 36 * q(r) + 6 * q(g) + q(b));
            }
        }
        out.push_str(text);
    }
}

fn hex(c: &str) -> Option<(u8, u8, u8)> {
    let h = c.strip_prefix('#').filter(|h| h.len() == 6)?;
    let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    Some((p(0)?, p(2)?, p(4)?))
}

pub(crate) type Ramp = [(u8, u8, u8); 3];
pub(crate) const ORANGE: Ramp = [(0x7a, 0x34, 0x10), (0xf4, 0x72, 0x30), (0xff, 0xb2, 0x7d)];
pub(crate) const HEAT: Ramp = [(0x2f, 0xbf, 0x71), (0xd6, 0xc2, 0x1a), (0xf0, 0x52, 0x4f)];
pub(crate) const COOL: Ramp = [(0x1d, 0x6f, 0xb8), (0x4a, 0xa8, 0xd8), (0x9b, 0xdc, 0xff)];
pub(crate) const GREEN: Ramp = [(0x1e, 0x7a, 0x45), (0x2f, 0x9c, 0x4a), (0x3f, 0xb9, 0x50)];

fn ramp(r: &Ramp, t: f64) -> String {
    let t = t.clamp(0.0, 1.0) * 2.0;
    let i = (t as usize).min(1);
    let f = t - i as f64;
    let m = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * f).round() as u8;
    format!("#{:02x}{:02x}{:02x}", m(r[i].0, r[i + 1].0), m(r[i].1, r[i + 1].1), m(r[i].2, r[i + 1].2))
}

pub(crate) fn bar(frac: f64, w: usize, r: &Ramp, full: char, empty: char) -> String {
    let n = ((frac.clamp(0.0, 1.0) * w as f64).round() as usize).min(w);
    let mut s = String::new();
    for i in 0..n {
        let _ = write!(s, "{{{}:{full}}}", ramp(r, i as f64 / (w.max(2) - 1) as f64));
    }
    if n < w {
        let _ = write!(s, "{{d:{}}}", empty.to_string().repeat(w - n));
    }
    s
}

/// Filled area chart in braille: two samples across and four dots down per character.
fn braille(vals: &[f64], w: usize, h: usize, lo: f64, hi: f64, r: &Ramp) -> Vec<String> {
    let px = (h * 4) as f64;
    let from = vals.len().saturating_sub(w * 2);
    let offset = w * 2 - (vals.len() - from);
    let height = |i: usize| -> usize {
        if i < offset {
            return 0;
        }
        (((vals[from + i - offset] - lo) / (hi - lo).max(1e-9) * px).round().clamp(0.0, px)) as usize
    };
    const L: [u32; 4] = [0x40, 0x04, 0x02, 0x01];
    const R: [u32; 4] = [0x80, 0x20, 0x10, 0x08];
    (0..h)
        .map(|row| {
            let base = (h - 1 - row) * 4;
            let mut s = String::new();
            for c in 0..w {
                let mut bits = 0;
                for (k, col) in [(0, L), (1, R)] {
                    let v = height(c * 2 + k);
                    for (d, bit) in col.iter().enumerate() {
                        if v > base + d {
                            bits |= bit;
                        }
                    }
                }
                s.push(char::from_u32(0x2800 + bits).unwrap_or(' '));
            }
            format!("{{{}:{s}}}", ramp(r, 1.0 - row as f64 / (h.max(2) - 1) as f64))
        })
        .collect()
}

pub(crate) fn boxed(title: &str, right: &str, lines: Vec<String>, w: usize, h: usize) -> Vec<String> {
    let extra = if right.is_empty() { 0 } else { right.chars().count() + 2 };
    let fill = w.saturating_sub(3 + title.chars().count() + extra);
    let mut out = vec![format!("{{d:╭─}}{{d:{title}}}{{d:{}}}{}{{d:╮}}", "─".repeat(fill), if right.is_empty() { String::new() } else { format!("{{d: {right} }}") })];
    for i in 0..h {
        out.push(format!("{{d:│}} {} {{d:│}}", pad(lines.get(i).map_or("", |l| l.as_str()), w - 4)));
    }
    out.push(format!("{{d:╰{}╯}}", "─".repeat(w - 2)));
    out
}

pub(crate) fn hjoin(a: Vec<String>, b: Vec<String>) -> Vec<String> {
    a.into_iter().zip(b).map(|(x, y)| x + &y).collect()
}

pub(crate) fn clock(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

const DIGITS: [(char, [&str; 3]); 12] = [
    ('0', ["█▀█", "█ █", "▀▀▀"]),
    ('1', ["▄█ ", " █ ", "▀▀▀"]),
    ('2', ["▀▀█", "█▀▀", "▀▀▀"]),
    ('3', ["▀▀█", " ▀█", "▀▀▀"]),
    ('4', ["█ █", "▀▀█", "  ▀"]),
    ('5', ["█▀▀", "▀▀█", "▀▀▀"]),
    ('6', ["█▀▀", "█▀█", "▀▀▀"]),
    ('7', ["▀▀█", "  █", "  ▀"]),
    ('8', ["█▀█", "█▀█", "▀▀▀"]),
    ('9', ["█▀█", "▀▀█", "▀▀▀"]),
    ('.', [" ", " ", "▀"]),
    (' ', [" ", " ", " "]),
];

pub(crate) fn big(text: &str, class: &str) -> [String; 3] {
    std::array::from_fn(|row| {
        let s: Vec<&str> = text.chars().filter_map(|c| DIGITS.iter().find(|d| d.0 == c).map(|d| d.1[row])).collect();
        format!("{{{class}:{}}}", s.join(" "))
    })
}

fn slot_view(i: usize) -> (u8, u32, u32) {
    (SLOT_STATE[i].load(Relaxed), SLOT_CHUNKS[i].load(Relaxed), SLOT_TARGET[i].load(Relaxed).max(1))
}

fn step_progress(s: &State) -> Option<(f64, String)> {
    if let Some(im) = &s.image {
        let done = im.times.len() as f64 + if im.times.len() < im.total { im.step as f64 / im.steps.max(1) as f64 } else { 0.0 };
        return Some(((done / im.total.max(1) as f64).min(1.0), format!("image {}/{}", (im.times.len() + 1).min(im.total), im.total)));
    }
    if let (Some(b), None) = (&s.board, s.timed) {
        let done = b.rows.iter().filter(|r| r.3 >= 2).count();
        return (!b.rows.is_empty()).then(|| (done as f64 / b.rows.len() as f64, format!("{done}/{}", b.rows.len())));
    }
    let (at, d) = s.timed?;
    let e = at.elapsed().min(d);
    Some((e.as_secs_f64() / d.as_secs_f64().max(0.001), format!("{}/{}", clock(e.as_secs()), clock(d.as_secs()))))
}

/// Share of the whole run that is done, from cells and steps. Coarse on purpose.
fn overall(s: &State) -> f64 {
    let steps = s.steps.iter().map(|x| x.weight).sum::<f64>().max(1e-9);
    let running = s.steps.iter().find(|x| x.state == 1).map_or(0.0, |st| {
        let part = step_progress(s).map_or(0.3, |p| p.0.min(0.95));
        match st.parts {
            0 => part,
            n => ((st.subs.iter().filter(|x| x.2 >= 2).count() as f64 + part) / n as f64).min(0.98),
        }
    });
    let done = s.steps.iter().filter(|x| x.state >= 2).map(|x| x.weight).sum::<f64>() + running * s.steps.iter().find(|x| x.state == 1).map_or(0.0, |x| x.weight);
    ((s.cell.0.saturating_sub(1)) as f64 + done / steps) / s.cell.1.max(1) as f64
}

fn rail(s: &State, h: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = 0;
    for st in &s.steps {
        let name = clean(&st.name);
        match st.state {
            1 => {
                current = lines.len();
                lines.push(format!("{{y:●}} {{b:{name}}}"));
            }
            2 => lines.push(format!("{{g:✓}} {{d:{}}} {{b:{}}}", pad(&name, 14), clean(&st.result))),
            3 => lines.push(format!("{{r:✗}} {{d:{}}} {{r:{}}}", pad(&name, 14), clean(&st.result))),
            _ => lines.push(format!("{{d:○ {name}}}")),
        }
        let edge = if st.state == 1 { "y" } else { "d" };
        for (label, value, state) in &st.subs {
            let (label, value) = (clean(label), clean(value));
            lines.push(match state {
                1 => format!("{{{edge}:│}}  {{b:{}}} {{y:◀}}", pad(&label, 11)),
                _ => format!("{{{edge}:│}}  {{d:{}}} {value}", pad(&label, 11)),
            });
        }
    }
    // Keep the running step in view when the list is longer than the box.
    let room = h.saturating_sub(2);
    let first = if lines.len() <= room { 0 } else { current.saturating_sub(room / 3).min(lines.len() - room) };
    let mut out: Vec<String> = lines.into_iter().skip(first).take(room).collect();
    out.resize(room + 1, String::new());
    out.push(match step_progress(s) {
        Some((f, t)) => format!("{} {{d:{t}}}", bar(f, 24usize.saturating_sub(t.len() + 1).max(4), &ORANGE, '━', '━')),
        None => String::new(),
    });
    out
}

fn header(s: &State, w: usize, banner: bool) -> String {
    let elapsed = s.started.map_or(0, |t| t.elapsed().as_secs());
    let done = overall(s);
    let left = if done > 0.03 { format!("about {} left", clock((elapsed as f64 * (1.0 - done) / done) as u64)) } else { "estimating".to_string() };
    let (model, backend) = (clean(&s.model), clean(&s.backend));
    if banner {
        let l = format!("  AMD-AI-BENCH    {}    {}    CELL {} OF {}", model.to_uppercase(), backend.to_uppercase(), s.cell.0, s.cell.1);
        let r = format!("{}  {:.0}%  ", clock(elapsed), done * 100.0);
        return format!("{{R:{}{}}}", pad(&l, w.saturating_sub(r.len())), r);
    }
    let r = format!("{{d:cell {} of {}}}  {{d:elapsed}} {{b:{}}}  {{d:{left}}}  {} {{b:{:.0}%}}", s.cell.0, s.cell.1, clock(elapsed), bar(done, 10, &GREEN, '━', '━'), done * 100.0);
    let l = format!(" {{r:◆}} {{b:amd-ai-bench}}  {{b:{model}}} {{d:on}} {{o:{backend}}}");
    format!("{} {r} ", pad(&l, w.saturating_sub(vis(&r) + 2)))
}

fn gpu_lines(s: &State, w: usize) -> Vec<String> {
    let x = &s.sensors;
    let row = |label: &str, frac: Option<f64>, r: &Ramp, text: String| match frac {
        Some(f) => format!("{{d:{label}}} {} {text}", bar(f, w, r, '█', '░')),
        None => format!("{{d:{label} {} not reported}}", "·".repeat(w)),
    };
    vec![
        row("busy ", x.busy.map(|b| b / 100.0), &HEAT, format!("{{b:{:>3.0}%}}", x.busy.unwrap_or(0.0))),
        row("vram ", x.vram_used.zip(x.vram_total).map(|(u, t)| u / t), &COOL, format!("{{b:{:.1}}}{{d:/{:.0} GiB}}", x.vram_used.unwrap_or(0.0) / 1073741824.0, x.vram_total.unwrap_or(0.0) / 1073741824.0)),
        row("temp ", x.temp.map(|t| t / 100.0), &HEAT, format!("{{b:{:>3.0}°C}}", x.temp.unwrap_or(0.0))),
        row("power", x.power.map(|p| p / 140.0), &HEAT, format!("{{b:{:>3.0} W}}", x.power.unwrap_or(0.0))),
    ]
}

/// What the NPU says about itself, with the GPU's load beside it: on an NPU run the GPU stays idle.
fn npu_lines(s: &State, w: usize) -> Vec<String> {
    let x = &s.sensors;
    let row = |label: &str, frac: Option<f64>, r: &Ramp, text: String| match frac {
        Some(f) => format!("{{d:{label}}} {} {text}", bar(f, w, r, '█', '░')),
        None => format!("{{d:{label} {} not reported}}", "·".repeat(w)),
    };
    vec![
        format!("{{d:chip }} {{b:{}}}", if s.npu_name.is_empty() { "not reported".to_string() } else { clean(&s.npu_name) }),
        row("awake", x.npu_awake, &COOL, format!("{{b:{:>3.0}%}}", x.npu_awake.unwrap_or(0.0) * 100.0)),
        row("gpu  ", x.busy.map(|b| b / 100.0), &HEAT, format!("{{b:{:>3.0}%}} {{d:should stay idle}}", x.busy.unwrap_or(0.0))),
        row("power", x.power.map(|p| p / 140.0), &HEAT, format!("{{b:{:>3.0} W}}", x.power.unwrap_or(0.0))),
    ]
}

/// The rows a test asked for, keeping the running one in view.
fn board_rows(b: &Board, n: usize, bw: usize) -> Vec<String> {
    let at = b.rows.iter().position(|r| r.3 == 1).or_else(|| b.rows.iter().rposition(|r| r.3 >= 2)).unwrap_or(0);
    let first = (at + 2).saturating_sub(n).min(b.rows.len().saturating_sub(n));
    b.rows
        .iter()
        .skip(first)
        .take(n)
        .map(|(label, frac, value, state)| {
            let (label, value) = (pad(&clean(label), 9), clean(value));
            let ramp = if *state == 3 { &HEAT } else { &ORANGE };
            let bar = bar(frac.unwrap_or(0.0), bw, ramp, '━', '╌');
            match state {
                1 => format!("{{b:{label}}} {bar} {}", if value.is_empty() { "{y:running}".to_string() } else { format!("{{y:{value}}}") }),
                2 => format!("{{d:{label}}} {bar} {{b:{value}}}"),
                3 => format!("{{d:{label}}} {bar} {{r:{value}}}"),
                _ => format!("{{d:{label}}} {bar} {{d:waiting}}"),
            }
        })
        .collect()
}

/// One row per picture: how long it took, or how far the one being drawn has got.
fn image_rows(im: &Image, n: usize, bw: usize) -> Vec<String> {
    let first = (im.times.len() + 1).saturating_sub(n).min(im.total.saturating_sub(n));
    (first..im.total.min(first + n))
        .map(|i| {
            let name = if i == 0 { "warm".to_string() } else { format!("{i:>4}") };
            match im.times.get(i) {
                Some(t) => format!("{{d:{name}}} {} {{b:{t:>5.1} s}}", bar(1.0, bw, &GREEN, '━', '╌')),
                None if i == im.times.len() => format!("{{b:{name}}} {} {{y:{:>2}}}{{d:/{}}}", bar(im.step as f64 / im.steps.max(1) as f64, bw, &ORANGE, '━', '╌'), im.step, im.steps),
                None => format!("{{d:{name}}} {} {{d:waiting}}", bar(0.0, bw, &ORANGE, '━', '╌')),
            }
        })
        .collect()
}

fn engine_lines(s: &State) -> Vec<String> {
    s.engine.iter().map(|(k, t)| format!("{} {}", ["{g:✓}", "{y:!}", "{r:✗}"][(*k as usize).min(2)], clean(t))).collect()
}

fn text_lines(w: usize, n: usize) -> Vec<String> {
    let t = TEXT.try_lock().map(|t| clean(&t)).unwrap_or_default();
    let t: Vec<char> = t.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
    let keep = w * n - 1;
    let tail = &t[t.len().saturating_sub(keep)..];
    let mut out: Vec<String> = tail.chunks(w).map(|c| c.iter().collect()).collect();
    if let Some(last) = out.last_mut() {
        last.push_str("{y:▌}");
    }
    out
}

fn summary(s: &State) -> String {
    if let Some(im) = &s.image {
        let best = im.times.iter().skip(1).cloned().fold(f64::NAN, f64::min);
        let best = if best.is_nan() { String::new() } else { format!("  {{d:best}} {{b:{best:.1} s}}") };
        return format!("{{b:{:.2}}} {{d:steps/s}}  {{d:done}} {{b:{}}}{{d:/{}}}{best}", im.rate, im.times.len(), im.total);
    }
    let per = if s.users > 1 { format!("  {{b:{:.1}}} {{d:per user}}", s.tps / s.users as f64) } else { String::new() };
    format!("{{b:{:.1}}} {{d:tokens/s}}{per}  {{d:done}} {{b:{}}}  {{d:failed}} {}", s.tps, DONE.load(Relaxed), match FAILED.load(Relaxed) {
        0 => "{g:0}".to_string(),
        n => format!("{{r:{n}}}"),
    })
}

fn scale(s: &State) -> (f64, f64) {
    let hi = s.hist.iter().cloned().fold(1.0, f64::max);
    let hi = (hi * 1.1 / 5.0).ceil() * 5.0;
    (0.0, hi)
}

fn keys_line(w: usize) -> String {
    pad(" {k: q } {d:stop after this cell}  {k: o } {d:show or hide text}  {k: t } {d:theme}  {k: ctrl-c } {d:stop now}", w)
}

fn frame(s: &State, theme: Theme, cols: usize, rows: usize) -> Vec<String> {
    let mut f = match theme {
        Theme::Panel if cols >= 116 && rows >= 19 => panel(s, cols, rows),
        // An upright or narrow window gets the same boxes stacked, not a cut-off wide layout.
        Theme::Panel if cols >= 60 && rows >= 30 => tall(s, cols.min(100), rows),
        Theme::Score if cols >= 100 => score(s, cols.min(232), rows),
        _ => quiet(s, cols.min(232)),
    };
    f.truncate(rows);
    f
}

/// One row per simulated user, `n` at most.
fn user_rows(s: &State, n: usize, bw: usize) -> Vec<String> {
    let n = n.max(2);
    let shown = s.users.min(n);
    let mut users: Vec<String> = (0..shown)
        .map(|i| {
            let (state, n, target) = slot_view(i);
            let tail = match state {
                1 => "  {y:reading}".to_string(),
                2 => format!("  {{b:{n:>4}}}{{d:/{target}}}"),
                _ => "  {d:idle}".to_string(),
            };
            format!("{{d:{}}} {}{tail}", i + 1, bar(if state == 2 { n as f64 / target as f64 } else { 0.0 }, bw, &ORANGE, '━', '╌'))
        })
        .collect();
    if s.users > n {
        users[n - 1] = format!("{{d:and {} more, {} of them writing}}", s.users - (n - 1), (n - 1..s.users).filter(|&i| slot_view(i).0 == 2).count());
    }
    users
}

/// The panel for a narrow or upright window: the same boxes, one under another.
fn tall(s: &State, w: usize, rows: usize) -> Vec<String> {
    let elapsed = s.started.map_or(0, |t| t.elapsed().as_secs());
    let done = overall(s);
    let left = if done > 0.03 { format!("about {} left", clock((elapsed as f64 * (1.0 - done) / done) as u64)) } else { "estimating".to_string() };
    let mut out = vec![
        pad(&format!(" {{r:◆}} {{b:amd-ai-bench}}  {{b:{}}} {{d:on}} {{o:{}}}", clean(&s.model), clean(&s.backend)), w),
        pad(&format!(" {{d:cell {} of {}  elapsed}} {{b:{}}}  {{d:{left}}}  {} {{b:{:.0}%}}", s.cell.0, s.cell.1, clock(elapsed), bar(done, 10, &GREEN, '━', '━'), done * 100.0), w),
    ];
    let (lo, hi) = scale(s);
    let hist: Vec<f64> = s.hist.iter().cloned().collect();
    let cw = w.saturating_sub(8);
    let mut chart: Vec<String> = braille(&hist[hist.len().saturating_sub(cw * 2)..], cw, 5, lo, hi, &ORANGE).into_iter().enumerate().map(|(i, r)| format!("{{d:{}}}{r}", match i {
        0 => format!("{hi:>3.0}"),
        4 => format!("{lo:>3.0}"),
        _ => "   ".into(),
    })).collect();
    chart.push(summary(s));
    let lines: usize = s.steps.iter().map(|x| 1 + x.subs.len()).sum();
    let sh = (lines + 2).clamp(4, if rows >= 44 { 10 } else if rows >= 34 { 6 } else { 4 });
    let n = s.steps.iter().position(|x| x.state == 1).map_or(String::new(), |i| format!("{} of {}", i + 1, s.steps.len()));
    out.extend(boxed(" steps ", &n, rail(s, sh), w, sh));
    out.extend(boxed(if s.image.is_some() { " denoising steps per second, live " } else { " tokens per second, live " }, "", chart, w, 6));
    let keep = if rows >= 40 { 8 } else { 4 };
    match &s.image {
        Some(im) => {
            let r = image_rows(im, keep, 18);
            let h = r.len();
            out.extend(boxed(" pictures ", &clean(&im.note), r, w, h));
        }
        None if s.board.is_some() => {
            let b = s.board.as_ref().expect("checked");
            let r = board_rows(b, keep, 8);
            let h = r.len().max(1);
            out.extend(boxed(&format!(" {} ", clean(&b.title)), &clean(&b.note), r, w, h));
        }
        None => {
            let mut r = user_rows(s, 8, 18);
            if r.len() > keep {
                r.truncate(keep - 1);
                r.push(format!("{{d:and {} more}}", s.users - (keep - 1)));
            }
            let h = r.len();
            out.extend(boxed(&if s.users == 1 { " 1 user ".to_string() } else { format!(" {} users ", s.users) }, "", r, w, h));
        }
    }
    let bw = w.saturating_sub(36).clamp(8, 24);
    match s.npu {
        true => out.extend(boxed(" npu ", "awake = powered on", npu_lines(s, bw.min(18)), w, 4)),
        false => out.extend(boxed(" gpu ", "", gpu_lines(s, bw), w, 4)),
    }
    // What is left of the window goes to the engine's facts, then to the text.
    let facts = engine_lines(s);
    if !facts.is_empty() && out.len() + facts.len() + 3 <= rows {
        let h = facts.len();
        out.extend(boxed(" engine ", "", facts, w, h));
    }
    if out.len() + 6 <= rows {
        let tw = w.saturating_sub(4).max(10);
        match &s.image {
            Some(im) => {
                let p: Vec<char> = clean(&im.prompt).chars().collect();
                out.extend(boxed(" the prompt ", "", p.chunks(tw).take(3).map(|c| c.iter().collect()).collect(), w, 3));
            }
            None => out.extend(boxed(" what user 1 is reading ", "", if SHOW_TEXT.load(Relaxed) { text_lines(tw, 3) } else { vec!["{d:hidden, press o to show}".into()] }, w, 3)),
        }
    }
    out.truncate(rows.saturating_sub(1));
    out.push(pad(" {k: q } {d:stop after cell}  {k: o } {d:text}  {k: t } {d:theme}  {k: ctrl-c } {d:stop}", w));
    out
}

fn panel(s: &State, cols: usize, rows: usize) -> Vec<String> {
    // Up to about 130 columns the layout is the fixed 116-column one. A larger window is filled:
    // a longer and taller chart, wider bars, more rows of users, events and text.
    let w = if cols >= 132 { cols.min(232) } else { 116 };
    let grow = w - 116;
    // Extra height follows extra width, so a tall narrow window is not stretched.
    let more = rows.saturating_sub(24).min(grow / 3);
    let (left, right_w) = (28 + grow / 8, 36 + grow * 3 / 10);
    let mid = w - left - right_w;
    let top = 8 + more * 6 / 10;
    let low = 3 + more - more * 6 / 10;
    let (cw, chh) = (mid - 8, top - 1);
    let span = format!("last {} s", cw * 2);
    let mut out = vec![header(s, w, false)];
    let (lo, hi) = scale(s);
    let hist: Vec<f64> = s.hist.iter().cloned().collect();
    let ch = braille(&hist, cw, chh, lo, hi, &ORANGE);
    let mut chart: Vec<String> = ch.into_iter().enumerate().map(|(i, r)| format!("{{d:{}}}{r}", match i {
        0 => format!("{hi:>3.0}"),
        i if i == chh - 1 => format!("{lo:>3.0}"),
        i if chh >= 11 && i == chh / 2 => format!("{:>3.0}", (hi + lo) / 2.0),
        _ => "   ".into(),
    })).collect();
    chart.push(summary(s));
    let users = user_rows(s, top, right_w - 18);
    let title = if s.users == 1 { " 1 user ".to_string() } else { format!(" {} users ", s.users) };
    let right = match (&s.image, &s.board) {
        (Some(im), _) => hjoin(boxed(" denoising steps per second, live ", &span, chart, mid, top), boxed(" pictures ", &clean(&im.note), image_rows(im, top, right_w - 18), right_w, top)),
        (None, Some(b)) => hjoin(boxed(" tokens per second, live ", &span, chart, mid, top), boxed(&format!(" {} ", clean(&b.title)), &clean(&b.note), board_rows(b, top, right_w - 28), right_w, top)),
        (None, None) => hjoin(boxed(" tokens per second, live ", &span, chart, mid, top), boxed(&title, "", users, right_w, top)),
    };
    let lower = match s.npu {
        true => hjoin(boxed(" npu ", "awake = powered on, not load", npu_lines(s, mid - 34), mid, 4), boxed(" engine ", "", engine_lines(s), right_w, 4)),
        false => hjoin(boxed(" gpu ", "", gpu_lines(s, mid - 28), mid, 4), boxed(" engine ", "", engine_lines(s), right_w, 4)),
    };
    let right: Vec<String> = right.into_iter().chain(lower).collect();
    let n = s.steps.iter().position(|x| x.state == 1).map_or(String::new(), |i| format!("{} of {}", i + 1, s.steps.len()));
    out.extend(hjoin(boxed(" steps ", &n, rail(s, top + 6), left, top + 6), right));
    if rows >= 24 {
        let lw = w * 60 / 116;
        let events: Vec<String> = s.events.iter().take(low).map(|e| clean(e)).collect();
        let left = match &s.image {
            Some(im) => {
                let p: Vec<char> = clean(&im.prompt).chars().collect();
                boxed(" the prompt, the same for every picture ", "", p.chunks(lw - 4).take(low).map(|c| c.iter().collect()).collect(), lw, low)
            }
            None => boxed(" what user 1 is reading ", "", if SHOW_TEXT.load(Relaxed) { text_lines(lw - 4, low) } else { vec!["{d:hidden, press o to show}".into()] }, lw, low),
        };
        out.extend(hjoin(left, boxed(" latest ", "", events, w - lw, low)));
    }
    out.push(keys_line(w));
    out
}

fn quiet(s: &State, w: usize) -> Vec<String> {
    let elapsed = s.started.map_or(0, |t| t.elapsed().as_secs());
    let now = s.steps.iter().find(|x| x.state == 1);
    let digits = big(&format!("{:.1}", s.tps), "b");
    let spark: String = s.hist.iter().rev().take(w.saturating_sub(50)).rev().map(|v| [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][((v / scale(s).1 * 8.0).round() as usize).min(8)]).collect();
    let dots: Vec<String> = (0..s.users.min(16))
        .map(|i| {
            let (state, n, target) = slot_view(i);
            let k = if state == 2 { (n as usize * 6 / target as usize).min(6) } else { 0 };
            format!("{{o:{}}}{{d:{}}}", "●".repeat(k), "○".repeat(6 - k))
        })
        .collect();
    let x = &s.sensors;
    let opt = |v: Option<f64>, unit: &str, k: f64| v.map_or("{d:–}".to_string(), |v| format!("{{b:{:.0}{unit}}}", v / k));
    let progress = step_progress(s).map_or(String::new(), |(f, t)| format!("   {{o:{}}}{{d:{}}}  {{d:{t}}}", "━".repeat((f * 30.0) as usize), "━".repeat(30 - (f * 30.0) as usize)));
    let steps: Vec<String> = s.steps.iter().map(|st| match st.state {
        1 => format!("{{y:●}} {{b:{}}}", clean(&st.name)),
        2 => format!("{{g:✓}} {} {{b:{}}}", clean(&st.name), clean(&st.result)),
        3 => format!("{{r:✗}} {}", clean(&st.name)),
        _ => format!("{{d:○ {}}}", clean(&st.name)),
    }).collect();
    let mut out = vec![
        String::new(),
        format!("  {{b:amd-ai-bench}}   {{d:cell {} of {} · {} elapsed · {:.0}%}}", s.cell.0, s.cell.1, clock(elapsed), overall(s) * 100.0),
        String::new(),
        format!("  {{d:NOW}}      {{b:{}}}   {{d:{}}}", clean(&s.model), clean(&s.backend)),
        format!("  {{d:TEST}}     {}{progress}", now.map_or("starting".to_string(), |n| clean(&n.name))),
        String::new(),
        format!("  {}   {{d:{}, live}}", digits[0], if s.image.is_some() { "denoising steps per second" } else { "tokens per second" }),
        format!("  {}   {{o:{spark}}}", digits[1]),
        format!("  {}   {{d:{} done · {} failed}}", digits[2], DONE.load(Relaxed), FAILED.load(Relaxed)),
        String::new(),
        format!("  {{d:USERS}}    {}", dots.join("  ")),
        String::new(),
        format!("  {{d:GPU}}      {} {{d:busy}}   {} {{d:of}} {} {{d:VRAM}}   {}   {}", opt(x.busy, " %", 1.0), opt(x.vram_used, " GiB", 1073741824.0), opt(x.vram_total, " GiB", 1073741824.0), opt(x.temp, " °C", 1.0), opt(x.power, " W", 1.0)),
        format!("  {{d:ENGINE}}   {}", engine_lines(s).join("  {d:·}  ")),
        format!("  {{d:STEPS}}    {}", steps.join("   ")),
        format!("  {{d:LATEST}}   {}", s.events.front().map_or(String::new(), |e| clean(e))),
        String::new(),
        "  {d:q stop after this cell   o show or hide text   t theme   ctrl-c stop now}".to_string(),
    ];
    for l in &mut out {
        *l = pad(l, w);
    }
    out
}

fn score(s: &State, w: usize, rows: usize) -> Vec<String> {
    // A window wider than 120 columns gets a longer and taller chart, wider meters and more events.
    let grow = w.saturating_sub(120);
    let more = rows.saturating_sub(22).min(grow / 5);
    let (chart_h, meter_w, shown) = (5 + more, 10 + grow / 8, 1 + more / 4);
    const HOT: Ramp = [(0x5a, 0x1f, 0x10), (0xff, 0x6a, 0x3d), (0xff, 0xc2, 0xa8)];
    let now = s.steps.iter().find(|x| x.state == 1).map_or("STARTING".to_string(), |n| clean(&n.name).to_uppercase());
    let digits = big(&format!("{:.1}", s.tps), "#ff6a3d");
    let (lo, hi) = scale(s);
    let hist: Vec<f64> = s.hist.iter().cloned().collect();
    let cw = w - 6;
    let x = &s.sensors;
    let meter = |label: &str, v: Option<f64>, frac: Option<f64>, unit: &str, r: &Ramp| match (v, frac) {
        (Some(v), Some(f)) => format!("{{d:{label}}} {{b:{v:.0}{unit}}} {}", bar(f, meter_w, r, '▰', '▱')),
        _ => format!("{{d:{label} –}}"),
    };
    let cells: Vec<String> = (0..s.users.min(8))
        .map(|i| {
            let (state, n, target) = slot_view(i);
            let k = if state == 2 { (n as usize * 10 / target as usize).min(10) } else { 0 };
            format!("{{#ff6a3d:{}}}{{d:{}}}", "▰".repeat(k), "▱".repeat(10 - k))
        })
        .collect();
    let steps: Vec<String> = s.steps.iter().map(|st| match st.state {
        1 => format!("{{#ff6a3d:▶ {}}}", clean(&st.name).to_uppercase()),
        2 => format!("{{g:✓ {}}}", clean(&st.name).to_uppercase()),
        3 => format!("{{r:✗ {}}}", clean(&st.name).to_uppercase()),
        _ => format!("{{d:· {}}}", clean(&st.name).to_uppercase()),
    }).collect();
    let mut out = vec![header(s, w, true), String::new()];
    out.push(format!("   {}    {{d:TOKENS / S, LIVE}}   {{d:│}}  {{d:NOW}}  {{b:{now}}}", digits[0]));
    out.push(format!("   {}    {{d:{} user(s)}}          {{d:│}}  {{d:DONE}} {{b:{}}}   {{d:FAILED}} {{b:{}}}", digits[1], s.users, DONE.load(Relaxed), FAILED.load(Relaxed)));
    out.push(format!("   {}                        {{d:│}}  {}", digits[2], step_progress(s).map_or(String::new(), |(f, t)| format!("{} {{d:{t}}}", bar(f, 24, &HOT, '▰', '▱')))));
    out.push(String::new());
    out.extend(braille(&hist, cw, chart_h, lo, hi, &HOT).into_iter().map(|r| format!("   {r}")));
    out.push(format!("   {{d:{}}}", "▔".repeat(cw)));
    out.push(format!("   {{d:USERS}}  {}", cells.join(" ")));
    out.push(String::new());
    out.push(format!(
        "   {}    {}    {}    {}",
        meter("GPU", x.busy, x.busy.map(|b| b / 100.0), "%", &HEAT),
        meter("VRAM", x.vram_used.map(|v| v / 1073741824.0), x.vram_used.zip(x.vram_total).map(|(u, t)| u / t), " GiB", &COOL),
        meter("TEMP", x.temp, x.temp.map(|t| t / 100.0), "°C", &HEAT),
        meter("POWER", x.power, x.power.map(|p| p / 140.0), " W", &HEAT)
    ));
    out.push(String::new());
    out.push(format!("   {}", steps.join("  ")));
    if s.events.is_empty() {
        out.push(String::new());
    }
    out.extend(s.events.iter().take(shown).map(|e| format!("   {{d:{}}}", clean(e))));
    out.push("   {d:[Q] stop after this cell  [O] text  [T] theme  [CTRL-C] stop now}".to_string());
    for l in out.iter_mut().skip(1) {
        *l = pad(l, w);
    }
    out
}

fn alive(pid: u64) -> bool {
    pid > 0 && unsafe { libc::kill(pid as libc::pid_t, 0) } == 0
}

/// The run is over: `status` and `watch` in another terminal stop reporting it as running.
pub fn unpublish() {
    if PUBLISH.swap(false, Relaxed) {
        let _ = std::fs::remove_file(crate::engine::home().join("live.json"));
    }
}

/// One line about the run in progress on this machine, for `status`.
pub fn status_line() -> String {
    let Some(v) = std::fs::read_to_string(crate::engine::home().join("live.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) else { return "no run in progress".into() };
    if !alive(v["pid"].as_u64().unwrap_or(0)) {
        return "no run in progress".into();
    }
    format!(
        "running  cell {} of {} · {} on {} · {} · {} elapsed · {}% · {} tokens/s now · {} failed",
        v["cell"], v["cells"], v["model"].as_str().unwrap_or(""), v["engine"].as_str().unwrap_or(""), v["step"].as_str().unwrap_or(""), clock(v["elapsed_seconds"].as_u64().unwrap_or(0)), v["percent"], v["tokens_per_second"], v["failed"]
    )
}

/// Follow the run in progress from another terminal. Read-only: it cannot stop or change the run.
pub fn watch() {
    if !start("auto", Theme::Panel, false) || !interactive() {
        eprintln!("{}", status_line());
        return;
    }
    let dir = crate::engine::home();
    loop {
        let live = std::fs::read_to_string(dir.join("live.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).is_some_and(|v| alive(v["pid"].as_u64().unwrap_or(0)));
        let mut lines: Vec<String> = if live { std::fs::read_to_string(dir.join("live.frame")).unwrap_or_default().lines().map(str::to_string).collect() } else { vec![String::new(), "  {d:no run in progress on this machine}".into()] };
        lines.truncate(dims().1.saturating_sub(2));
        if let Some(last) = lines.last_mut() {
            *last = pad(" {d:watching, read-only}   {k: q } {d:leave; the run keeps going}", 116);
        }
        page(Some(lines));
        if matches!(key(Duration::from_millis(500)), Some(b'q') | Some(3)) {
            break;
        }
    }
    page(None);
    finish();
}

/// Only the GPU counters, with no benchmark running.
pub fn top() {
    if !start("auto", Theme::Panel, false) || !interactive() {
        eprintln!("top needs a terminal of at least 80 by 22");
        return;
    }
    loop {
        let lines = STATE.lock().unwrap().as_ref().map(|s| {
            let mut l = vec![pad(" {r:◆} {b:aab top}  {d:the GPU counters this machine reports, once a second}", 80), String::new()];
            l.extend(boxed(" gpu ", "", gpu_lines(s, 40), 80, 4));
            l.push(pad(" {k: q } {d:quit}", 80));
            l
        });
        page(lines);
        if matches!(key(Duration::from_millis(500)), Some(b'q') | Some(3)) {
            break;
        }
    }
    page(None);
    finish();
}

/// Drive the dashboard with made-up load, to preview themes without a GPU.
pub fn demo(seconds: u64) {
    cell(4, 8, "qwen4-35b-a3b-q4", "llama.cpp · Vulkan", &["load", "speed", "several users", "engine bench", "long input", "soak"]);
    PUBLISH.store(false, Relaxed);
    step("load");
    result("0:21", true);
    step("speed");
    result("47.3", true);
    step("several users");
    engine(vec![(0, "all 41 layers on the GPU".into()), (0, "32,768-token window, 8 slots".into()), (1, "flash attention fell back".into())]);
    for (label, v) in [("1 user", "35.9"), ("2 users", "48.6"), ("4 users", "61.2")] {
        sub(label, v);
    }
    sub("8 users", "");
    users(8);
    timed(Duration::from_secs(seconds));
    line("4 users: 61.2 tokens/s in total".into());
    let stop_at = Instant::now() + Duration::from_secs(seconds);
    std::thread::scope(|scope| {
        for i in 0..8usize {
            scope.spawn(move || {
                set_slot(i);
                let words = ["the ", "second ", "reason ", "is ", "that ", "a ", "shared ", "cache ", "lets ", "the ", "engine ", "skip ", "work ", "it ", "has ", "already ", "done, "];
                while Instant::now() < stop_at {
                    request_begin(256);
                    std::thread::sleep(Duration::from_millis(300 + 170 * i as u64));
                    for k in 0..256 {
                        if Instant::now() >= stop_at {
                            break;
                        }
                        chunk(words[k % words.len()]);
                        std::thread::sleep(Duration::from_millis(112 + (k as u64 * 7 + i as u64 * 13) % 17));
                    }
                    request_end(true);
                }
            });
        }
    });
    result("67.2", true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_image_and_npu_views_fit_the_panel() {
        let mut s = sample_state();
        s.image = Some(Image { total: 4, times: vec![5.9, 6.1], step: 12, steps: 20, rate: 3.45, note: "512 × 512, 20 steps".into(), prompt: "a lighthouse on a rocky coast at sunset, oil painting".into() });
        s.npu = true;
        s.npu_name = "RyzenAI-npu5 · firmware 1.1.2.65".into();
        s.sensors.npu_awake = Some(1.0);
        s.sensors.busy = Some(2.0);
        let f = panel(&s, 116, 40);
        assert!(f.iter().all(|l| vis(l) == 116), "{:?}", f.iter().map(|l| vis(l)).collect::<Vec<_>>());
        let all = f.join("\n");
        for want in ["pictures", "warm", "12", "3.45", "image 3/4", "lighthouse", "RyzenAI-npu5", "should stay idle"] {
            assert!(all.contains(want), "{want} missing");
        }
        assert_eq!(step_progress(&s).unwrap().0, (2.0 + 0.6) / 4.0);
    }

    #[test]
    fn a_large_window_is_filled_not_left_empty() {
        let mut s = sample_state();
        s.hist = (0..240).map(|i| 40.0 + (i % 17) as f64).collect();
        for (cols, rows) in [(132, 30), (160, 45), (208, 50), (260, 70), (208, 24), (140, 80)] {
            let f = frame(&s, Theme::Panel, cols, rows);
            let w = cols.min(232);
            assert!(f.len() <= rows && f.iter().all(|l| vis(l) == w), "{cols}x{rows}: {} rows, widths {:?}", f.len(), f.iter().map(|l| vis(l)).collect::<Vec<_>>());
        }
        let (small, big) = (frame(&s, Theme::Panel, 120, 50), frame(&s, Theme::Panel, 208, 50));
        assert_eq!(small.len(), 23);
        assert!(big.len() > 40 && big.join("\n").contains("last 196 s"), "{}", big.len());
        s.board = Some(Board { title: "replay".into(), note: "requests a minute".into(), rows: vec![("1 at once".into(), Some(0.5), "31.5/min".into(), 2)] });
        s.npu = true;
        assert!(frame(&s, Theme::Panel, 208, 50).iter().all(|l| vis(l) == 208));
    }

    #[test]
    fn an_upright_window_gets_stacked_boxes_that_fit() {
        let mut s = sample_state();
        for (cols, rows) in [(60, 30), (72, 48), (90, 60), (100, 34)] {
            let f = frame(&s, Theme::Panel, cols, rows);
            assert!(f.len() <= rows && f.iter().all(|l| vis(l) == cols.min(100)), "{cols}x{rows}: {:?}", f.iter().map(|l| vis(l)).collect::<Vec<_>>());
            let all = f.join("\n");
            assert!(all.contains("steps") && all.contains("users") && all.contains("gpu") && all.contains("stop"), "{cols}x{rows}");
        }
        s.image = Some(Image { total: 4, times: vec![5.9], step: 3, steps: 20, rate: 3.4, note: "512 × 512".into(), prompt: "a lighthouse".into() });
        s.npu = true;
        let f = frame(&s, Theme::Panel, 64, 50);
        assert!(f.iter().all(|l| vis(l) == 64) && f.join("\n").contains("pictures") && f.join("\n").contains("awake"));
    }

    #[test]
    fn a_test_can_show_its_own_rows() {
        let mut s = sample_state();
        s.timed = None;
        s.board = Some(Board { title: "long input".into(), note: "cold / cached".into(), rows: vec![("4k".into(), Some(0.1), "1.9s / 0.21s".into(), 2), ("8k".into(), None, String::new(), 1), ("16k".into(), None, String::new(), 0)] });
        let f = panel(&s, 116, 40);
        assert!(f.iter().all(|l| vis(l) == 116));
        let all = f.join("\n");
        for want in ["long input", "cold / cached", "1.9s / 0.21s", "running", "waiting", "1/3"] {
            assert!(all.contains(want), "{want} missing");
        }
        assert!(!all.contains("8 users ─"));
        let t = frame(&s, Theme::Panel, 70, 44);
        assert!(t.iter().all(|l| vis(l) == 70) && t.join("\n").contains("long input"));
    }

    fn sample_state() -> State {
        let mut s = State { model: "qwen4-35b-a3b-q4".into(), backend: "llama.cpp · Vulkan".into(), cell: (4, 8), users: 8, started: Some(Instant::now()), tps: 67.2, ..Default::default() };
        s.steps = ["load", "speed", "several users", "soak"].iter().map(|n| Step { name: n.to_string(), weight: 1.0, ..Default::default() }).collect();
        s.steps[0].state = 2;
        s.steps[1] = Step { name: "speed".into(), state: 2, result: "47.3".into(), weight: 1.0, ..Default::default() };
        s.steps[2].state = 1;
        s.steps[2].subs = vec![("4 users".into(), "61.2".into(), 2), ("8 users".into(), String::new(), 1)];
        s.hist = (0..200).map(|i| 60.0 + (i % 9) as f64).collect();
        s.engine = vec![(0, "all 41 layers on the GPU".into()), (1, "a {brace} and a tab\t stay harmless".into())];
        s.events.push_front("4 users: 61.2 tokens/s in total".into());
        s.timed = Some((Instant::now(), Duration::from_secs(240)));
        s.sensors = Sensors { busy: Some(99.0), vram_used: Some(22.0 * 1073741824.0), vram_total: Some(96.0 * 1073741824.0), temp: Some(71.0), power: Some(89.0), npu_awake: None };
        s
    }

    #[test]
    fn every_theme_fills_its_width_exactly_and_never_overflows() {
        let s = sample_state();
        for (theme, cols, want) in [(Theme::Panel, 140, 140), (Theme::Panel, 300, 232), (Theme::Panel, 128, 116), (Theme::Panel, 116, 116), (Theme::Score, 130, 130), (Theme::Score, 110, 110), (Theme::Score, 208, 208), (Theme::Quiet, 90, 90), (Theme::Quiet, 208, 208), (Theme::Panel, 90, 90)] {
            let f = frame(&s, theme, cols, 40);
            assert!(f.len() >= 15, "{theme:?} drew {} rows", f.len());
            for l in &f {
                assert_eq!(vis(l), want, "{theme:?} at {cols} columns: {:?}", spans(l).iter().map(|x| x.1).collect::<String>());
            }
        }
        // A short window loses rows, never columns.
        assert!(frame(&s, Theme::Panel, 120, 20).len() <= 20);
    }

    #[test]
    fn missing_sensors_and_outside_text_do_not_break_a_frame() {
        let mut s = sample_state();
        s.sensors = Sensors::default();
        s.model = "weird{name}:with\u{1b}[31m escapes 模型".into();
        let f = frame(&s, Theme::Panel, 120, 40);
        let all = f.join("\n");
        assert!(all.contains("not reported") && !all.contains('\u{1b}'));
        assert!(f.iter().all(|l| vis(l) == 116));
        let mut ansi = String::new();
        paint(&f[0], true, false, &mut ansi);
        assert!(ansi.contains("\x1b[") && ansi.contains("amd-ai-bench"));
        let mut plain = String::new();
        paint(&f[0], false, false, &mut plain);
        assert!(!plain.contains('\u{1b}'));
    }

    #[test]
    fn pad_cuts_inside_markup_and_braille_keeps_the_newest_samples() {
        assert_eq!(vis(&pad("{b:abcdef}{d:ghi}", 4)), 4);
        assert_eq!(pad("{b:abcdef}{d:ghi}", 7), "{b:abcdef}{d:g}");
        let rows = braille(&[0.0, 0.0, 8.0, 8.0], 1, 2, 0.0, 8.0, &ORANGE);
        // Only the last two samples fit in one character, and both are at full height.
        assert!(rows.iter().all(|r| r.ends_with("\u{28ff}}")), "{rows:?}");
        assert_eq!(clock(3725), "1:02:05");
    }

    #[test]
    fn overall_progress_counts_the_rows_of_a_step_that_says_how_many_it_has() {
        let mut s = sample_state();
        s.cell = (1, 1);
        s.timed = Some((Instant::now() - Duration::from_secs(300), Duration::from_secs(240)));
        // Two of four steps done; the running one has finished one of six rows and its timer ran out.
        s.steps[2].parts = 6;
        let p = overall(&s);
        assert!(p > 0.5 && p < 0.6, "{p}");
        // Without a row count a step whose timer ran out still never reads as finished.
        s.steps[2].parts = 0;
        assert!(overall(&s) < 0.75);
    }

    #[test]
    fn the_request_path_is_inert_while_the_dashboard_is_off() {
        // ACTIVE is false in tests: nothing may be counted.
        let before = (CHUNKS.load(Relaxed), DONE.load(Relaxed));
        request_begin(10);
        chunk("x");
        request_end(true);
        assert_eq!(before, (CHUNKS.load(Relaxed), DONE.load(Relaxed)));
    }
}
