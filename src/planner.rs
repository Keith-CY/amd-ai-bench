//! The plan page: choose models, engines and tests before a run, and see how long it will take.
//!
//! It only edits the run arguments. Everything it can set can also be given on the command
//! line, and the page prints that command, so a run stays scriptable.

use crate::screens::{self, Item, PlanView, Slot};
use crate::{custom, discover, engine, estimate, registry, ui, Preset, RunArgs};
use serde_json::Value;
use std::time::Duration;

/// Tests the page can switch: (name on the page, name for `--tests`, part of the standard preset).
const TESTS: [(&str, &str, bool); 8] = [("engine bench", "llamabench", true), ("long input", "context", true), ("soak", "sustained", true), ("settings scan", "sweep", false), ("quality", "quality", false), ("chat", "conversation", false), ("open loop", "openloop", false), ("image", "image", false)];

struct Server {
    found: discover::Found,
    on: bool,
}

struct Page {
    pinned: Vec<(registry::Listed, bool)>,
    own: Vec<(String, custom::Described, bool)>,
    /// (backend id, label, on)
    builtin: Vec<(String, String, bool)>,
    servers: Vec<Server>,
    cursor: (usize, usize),
    input: Option<(u8, String, Vec<String>)>,
}

fn home_path(s: &str) -> String {
    match (s.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => s.to_string(),
    }
}

fn local_hm() -> (u32, u32) {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let t = unsafe { libc::time(std::ptr::null_mut()) };
    unsafe { libc::localtime_r(&t, &mut tm) };
    (tm.tm_hour as u32, tm.tm_min as u32)
}

fn server_model(f: &discover::Found) -> Option<String> {
    f.loaded.clone().or_else(|| (f.models.len() == 1).then(|| f.models[0].clone()))
}

fn view(p: &Page, a: &RunArgs, gpu: &str, checks: &[(u8, String)]) -> PlanView {
    let mut models: Vec<Item> = p.pinned.iter().map(|(m, on)| Item { name: m.id.clone(), detail: format!("{:.1} GiB", m.weights_gib), source: if m.fit == "too large" { "too large".into() } else { "pinned".into() }, on: *on, blocked: m.fit == "too large", ..Default::default() }).collect();
    models.extend(p.own.iter().map(|(_, d, on)| Item {
        name: d.id.clone(),
        detail: format!("{:.1} GiB", d.weights_gib),
        source: if d.source == "huggingface" { "Hugging Face".into() } else { "your file".into() },
        note: format!("{}{}{}", d.quantization.clone().unwrap_or_default(), d.context_length.map(|c| format!(" · {c}-token context")).unwrap_or_default(), if d.staged { "" } else { " · to fetch" }),
        on: *on,
        blocked: d.fit == "too large",
        yours: true,
    }));
    let mut engines: Vec<Item> = p.builtin.iter().map(|(id, label, on)| Item { name: label.clone(), detail: String::new(), source: if id.starts_with("llamacpp-") { "your build".into() } else { "built in".into() }, on: *on, yours: id.starts_with("llamacpp-"), ..Default::default() }).collect();
    engines.extend(p.servers.iter().map(|s| Item {
        name: crate::report::backend_label(&s.found.engine),
        detail: s.found.version.clone().unwrap_or_default(),
        source: format!("on :{}", s.found.url.rsplit(':').next().unwrap_or("").split('/').next().unwrap_or("")),
        note: match server_model(&s.found) {
            Some(m) => format!("hosting {m}"),
            None => format!("{} models, none loaded: pick one with --endpoint-model", s.found.models.len()),
        },
        on: s.on,
        blocked: server_model(&s.found).is_none(),
        yours: true,
    }));
    let standard = a.preset == Preset::Standard;
    let mut tests = vec![Item { name: "speed".into(), on: true, ..Default::default() }, Item { name: "several users".into(), on: !a.no_concurrency, ..Default::default() }];
    tests.extend(TESTS.iter().map(|(name, flag, std)| Item { name: name.to_string(), on: a.tests.iter().any(|t| t == flag) || (standard && *std), ..Default::default() }));
    // Rows: the chosen models, then one row per chosen server for the model it hosts.
    let built: Vec<&(String, String, bool)> = p.builtin.iter().filter(|b| b.2).collect();
    let servers: Vec<&Server> = p.servers.iter().filter(|s| s.on && server_model(&s.found).is_some()).collect();
    let chosen: Vec<(String, bool)> = p.pinned.iter().filter(|m| m.1 && m.0.fit != "too large").map(|m| (m.0.id.clone(), false)).chain(p.own.iter().filter(|m| m.2 && m.1.fit != "too large").map(|m| (m.1.id.clone(), true))).collect();
    let mut slots = Vec::new();
    for (id, yours) in &chosen {
        let weights = p.pinned.iter().find(|m| &m.0.id == id).map(|m| m.0.weights_gib).or_else(|| p.own.iter().find(|m| &m.1.id == id).map(|m| m.1.weights_gib)).unwrap_or(0.0);
        let mut row: Vec<Slot> = built
            .iter()
            .map(|b| {
                let rates = estimate::measured(id, &b.0).unwrap_or_default();
                Slot::Run { seconds: estimate::estimate(a.preset, &a.tests, !a.no_concurrency, a.max_context, weights, 0, &rates).cell_seconds as u64, yours: *yours || b.0.starts_with("llamacpp-") }
            })
            .collect();
        row.extend(servers.iter().map(|_| Slot::NotLoaded));
        slots.push(row);
    }
    for (i, s) in servers.iter().enumerate() {
        let mut row: Vec<Slot> = built.iter().map(|_| Slot::Skip(String::new())).collect();
        // A server is already loaded, and only speed and several users run against it.
        let rates = estimate::Rates { load_seconds: Some(0.0), ..Default::default() };
        row.extend((0..servers.len()).map(|k| if k == i { Slot::Run { seconds: estimate::estimate(a.preset, &[], !a.no_concurrency, a.max_context, 0.0, 0, &rates).cell_seconds as u64, yours: true } } else { Slot::Skip(String::new()) }));
        slots.push(row);
        models.push(Item { name: server_model(&s.found).unwrap_or_default(), detail: String::new(), source: "on that server".into(), on: true, yours: true, ..Default::default() });
    }
    let input = p.input.as_ref().map(|(kind, typed, feedback)| (if *kind == b'a' { "add a model: a .gguf path, or hf:owner/repo:QUANT".to_string() } else { "add an engine: a llama.cpp folder then vulkan, rocm or cpu; or http://localhost:PORT/v1".to_string() }, typed.clone(), feedback.clone()));
    PlanView { machine: gpu.to_string(), checks: checks.to_vec(), models, engines, tests, slots, preset: a.preset.name().to_string(), cursor: p.cursor, input, command: command(p, a) }
}

/// The command line that gives the same run without the page.
fn command(p: &Page, a: &RunArgs) -> String {
    let mut c = format!("aab run --yes --preset {}", a.preset.name());
    let pinned: Vec<&str> = p.pinned.iter().filter(|m| m.1).map(|m| m.0.id.as_str()).collect();
    if !pinned.is_empty() {
        c.push_str(&format!(" --models {}", pinned.join(",")));
    }
    for (spec, _, _) in p.own.iter().filter(|m| m.2) {
        c.push_str(&format!(" --model {spec}"));
    }
    let built: Vec<&str> = p.builtin.iter().filter(|b| b.2 && !b.0.starts_with("llamacpp-")).map(|b| b.0.as_str()).collect();
    if !built.is_empty() {
        c.push_str(&format!(" --backends {}", built.join(",")));
    }
    for s in p.servers.iter().filter(|s| s.on) {
        c.push_str(&format!(" --also-endpoint {}", s.found.url));
    }
    if !a.tests.is_empty() {
        c.push_str(&format!(" --tests {}", a.tests.join(",")));
    }
    c
}

fn rows_in(p: &Page, pane: usize) -> usize {
    match pane {
        0 => p.pinned.len() + p.own.len(),
        1 => p.builtin.len() + p.servers.len(),
        _ => TESTS.len() + 2,
    }
}

fn toggle(p: &mut Page, a: &mut RunArgs) {
    let (pane, row) = p.cursor;
    match pane {
        0 if row < p.pinned.len() => p.pinned[row].1 ^= true,
        0 => {
            if let Some(m) = p.own.get_mut(row - p.pinned.len()) {
                m.2 ^= true;
            }
        }
        1 if row < p.builtin.len() => p.builtin[row].2 ^= true,
        1 => {
            if let Some(s) = p.servers.get_mut(row - p.builtin.len()) {
                s.on ^= true;
            }
        }
        _ => match row {
            0 => {}
            1 => a.no_concurrency ^= true,
            n => {
                let flag = TESTS[n - 2].1;
                match a.tests.iter().position(|t| t == flag) {
                    Some(i) => {
                        a.tests.remove(i);
                    }
                    None => a.tests.push(flag.to_string()),
                }
            }
        },
    }
}

/// Take what was typed in an input box. Returns the feedback to show when it was not accepted.
fn accept(p: &mut Page, a: &mut RunArgs, kind: u8, typed: &str, vram: Option<f64>) -> Result<(), Vec<String>> {
    let typed = typed.trim();
    let fail = |e: anyhow::Error| vec![format!("{{r:✗}} {}", ui::clean(&e.to_string()))];
    if typed.is_empty() {
        return Err(vec!["{d:nothing typed; esc to cancel}".into()]);
    }
    if kind == b'a' {
        let spec = home_path(typed);
        let d = custom::describe(&spec, a.offline, vram).map_err(fail)?;
        if d.fit == "too large" {
            return Err(vec![format!("{{r:✗}} {:.1} GiB does not fit this GPU", d.weights_gib)]);
        }
        if !p.own.iter().any(|m| m.1.id == d.id) {
            p.own.push((spec, d, true));
        }
        return Ok(());
    }
    if typed.starts_with("http") {
        let found = discover::describe_url(typed).map_err(fail)?;
        if !p.servers.iter().any(|s| s.found.url == found.url) {
            p.servers.push(Server { found, on: true });
        }
        return Ok(());
    }
    let (dir, channel) = typed.rsplit_once(' ').ok_or_else(|| vec!["{y:!} add how it reaches the hardware after the folder: vulkan, rocm or cpu".to_string()])?;
    let e = engine::describe_dir(std::path::Path::new(&home_path(dir.trim())), channel, engine::rocm_runtime(a.rocm_runtime.as_deref(), &a.search).as_deref()).map_err(fail)?;
    // One build of your own per run, and it runs instead of the pinned builds.
    p.builtin.retain(|b| !b.0.starts_with("llamacpp-"));
    p.builtin.iter_mut().for_each(|b| b.2 = false);
    p.builtin.push((e.backend.clone(), crate::report::backend_label(&e.backend), true));
    a.engine_dir = Some(home_path(dir.trim()).into());
    a.engine_backend = Some(channel.to_string());
    Ok(())
}

/// Show the page and apply the choices to `a`. `Ok(false)` when the user quit.
pub fn choose(a: &mut RunArgs, probe: &Value, gpu: &str, defaults: &[String]) -> anyhow::Result<bool> {
    let vram = crate::vram_gib(probe);
    let mut p = Page {
        pinned: registry::listing(vram).into_iter().filter(|m| m.role != "embedding").map(|m| { let on = if a.models.is_empty() && a.model.is_empty() { defaults.contains(&m.id) } else { registry::expand_models(&a.models).contains(&m.id) }; (m, on) }).collect(),
        own: Vec::new(),
        builtin: ["rocm", "vulkan"].iter().map(|b| (b.to_string(), crate::report::backend_label(b), a.backends.iter().any(|x| x == b))).collect(),
        servers: discover::running().into_iter().map(|found| Server { on: a.also_endpoint.contains(&found.url), found }).collect(),
        cursor: (0, 0),
        input: None,
    };
    for spec in a.model.clone() {
        let d = custom::describe(&spec, a.offline, vram)?;
        p.own.push((spec, d, true));
    }
    if let (Some(dir), Some(channel)) = (&a.engine_dir, &a.engine_backend) {
        let e = engine::describe_dir(dir, channel, engine::rocm_runtime(a.rocm_runtime.as_deref(), &a.search).as_deref())?;
        p.builtin.iter_mut().for_each(|b| b.2 = false);
        p.builtin.push((e.backend.clone(), crate::report::backend_label(&e.backend), true));
    }
    let busy = probe["gpus"][0]["busy_percent_at_probe"].as_f64();
    let mut checks = vec![match busy {
        Some(b) if b > 20.0 => (1, format!("GPU is {b:.0}% busy")),
        _ => (0, "GPU idle".to_string()),
    }];
    if let Ok(g) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") {
        if g.trim() == "powersave" {
            checks.push((1, "governor: powersave".into()));
        }
    }
    let go = loop {
        ui::page(Some(screens::plan(&view(&p, a, gpu, &checks), ui::dims().0, local_hm())));
        let Some(k) = ui::key(Duration::from_secs(1)) else { continue };
        if let Some((kind, mut typed, _)) = p.input.take() {
            match k {
                27 => {}
                b'\r' | b'\n' => {
                    p.input = Some((kind, typed.clone(), vec!["{d:checking…}".into()]));
                    ui::page(Some(screens::plan(&view(&p, a, gpu, &checks), ui::dims().0, local_hm())));
                    p.input = match accept(&mut p, a, kind, &typed, vram) {
                        Ok(()) => None,
                        Err(feedback) => Some((kind, typed, feedback)),
                    };
                }
                127 | 8 => {
                    typed.pop();
                    p.input = Some((kind, typed, Vec::new()));
                }
                c if (32..127).contains(&c) => {
                    typed.push(c as char);
                    p.input = Some((kind, typed, Vec::new()));
                }
                _ => p.input = Some((kind, typed, Vec::new())),
            }
            continue;
        }
        let n = rows_in(&p, p.cursor.0).max(1);
        match k {
            b'q' => break false,
            b'\r' | b'\n' => break true,
            b' ' | b'x' => toggle(&mut p, a),
            b'\t' => p.cursor = ((p.cursor.0 + 1) % 3, 0),
            b'j' => p.cursor.1 = (p.cursor.1 + 1) % n,
            b'k' => p.cursor.1 = (p.cursor.1 + n - 1) % n,
            b'a' | b'e' => p.input = Some((k, String::new(), Vec::new())),
            b'p' => a.preset = if a.preset == Preset::Quick { Preset::Standard } else { Preset::Quick },
            27 => {
                // An arrow key arrives as ESC [ A..D.
                if ui::key(Duration::from_millis(40)) == Some(b'[') {
                    match ui::key(Duration::from_millis(40)) {
                        Some(b'A') => p.cursor.1 = (p.cursor.1 + n - 1) % n,
                        Some(b'B') => p.cursor.1 = (p.cursor.1 + 1) % n,
                        Some(b'C') => p.cursor = ((p.cursor.0 + 1) % 3, 0),
                        Some(b'D') => p.cursor = ((p.cursor.0 + 2) % 3, 0),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    };
    ui::page(None);
    if !go {
        return Ok(false);
    }
    a.models = p.pinned.iter().filter(|m| m.1 && m.0.fit != "too large").map(|m| m.0.id.clone()).collect();
    a.model = p.own.iter().filter(|m| m.2).map(|m| m.0.clone()).collect();
    a.backends = p.builtin.iter().filter(|b| b.2 && !b.0.starts_with("llamacpp-")).map(|b| b.0.clone()).collect();
    if !p.builtin.iter().any(|b| b.2 && b.0.starts_with("llamacpp-")) {
        (a.engine_dir, a.engine_backend) = (None, None);
    }
    a.also_endpoint = p.servers.iter().filter(|s| s.on && server_model(&s.found).is_some()).map(|s| s.found.url.clone()).collect();
    a.chosen_on_page = true;
    Ok(true)
}
