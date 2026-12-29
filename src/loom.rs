//! Start AMD's Loom server (`loom-serve`) on a model package and measure it the way `--endpoint`
//! measures a server the user started. The result also names what makes a Loom run repeatable:
//! the release, the package's card and lock, and the options the server ran with, among them
//! how it waits for the GPU (`--wait_mode`, `completion_spin_ns`), which trades CPU for latency.
//!
//! Loom reaches the graphics chip through its own driver, not ROCm or Vulkan, so the backend is
//! `loom-native`. Nothing recorded names a folder of this machine.

use crate::endpoint::{self, Target};
use crate::engine;
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

/// A package of a 35B model compiles its programs as it loads: allow for a slow first start.
pub const STARTUP: Duration = Duration::from_secs(1800);

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// What a package installed by `loom-fetch` says about itself: the model, the checksums of its
/// card and lock, where its files came from and their checksums. File names only, no folders.
pub fn package(dir: &Path) -> Result<Value> {
    let card_bytes = fs::read(dir.join("model.json")).with_context(|| format!("{} holds no model.json; install a package with loom-fetch first", dir.display()))?;
    let card: Value = serde_json::from_slice(&card_bytes).context("model.json is not JSON")?;
    let id = card["model"]["id"].as_str().filter(|s| !s.trim().is_empty()).context("model.json names no model id")?;
    // How many tokens the card lets Loom draft by default; 0 when it names no drafting.
    let mut out = json!({"id": id, "card_sha256": sha256(&card_bytes), "card_draft_depth": draft_depth(&card).unwrap_or(0)});
    if let Some(services) = card["services"].as_object() {
        out["services"] = json!(services.keys().collect::<Vec<_>>());
    }
    if let Ok(lock_bytes) = fs::read(dir.join("model.json.lock")) {
        out["lock_sha256"] = json!(sha256(&lock_bytes));
        let lock: Value = serde_json::from_slice(&lock_bytes).unwrap_or(Value::Null);
        let origins: Map<String, Value> = lock["origins"]
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), json!({"repository": v["requested"]["repository"], "revision": v["resolved"]["revision"]}))).collect())
            .unwrap_or_default();
        if !origins.is_empty() {
            out["origins"] = Value::Object(origins);
        }
        let files: Vec<Value> = lock["files"]
            .as_array()
            .map(|f| f.iter().filter(|e| e["sha256"].is_string()).map(|e| json!({"origin": e["origin"], "size": e["size"], "sha256": e["sha256"]})).collect())
            .unwrap_or_default();
        if !files.is_empty() {
            out["files"] = json!(files);
        }
    }
    Ok(out)
}

/// The largest `draft_depth` anywhere in a card.
fn draft_depth(v: &Value) -> Option<u64> {
    match v {
        Value::Object(m) => m.iter().filter_map(|(k, x)| if k == "draft_depth" { x.as_u64() } else { draft_depth(x) }).max(),
        Value::Array(a) => a.iter().filter_map(draft_depth).max(),
        _ => None,
    }
}

/// The loom-serve to start: the one given, else one on the PATH, else the newest in a `loom-*`
/// folder under the tool's engines folder (an hrx-loom virtual environment).
pub fn find_serve(given: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = given {
        return fs::canonicalize(p).ok().filter(|p| p.is_file()).with_context(|| format!("{} is not a loom-serve executable", p.display()));
    }
    let on_path = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).map(|d| d.join("loom-serve")).find(|p| p.is_file()));
    if let Some(Some(p)) = on_path {
        return Ok(p);
    }
    let mut found: Vec<PathBuf> = fs::read_dir(engine::home().join("engines"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("loom-")))
        .map(|p| p.join("bin").join("loom-serve"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().context("no loom-serve found; install hrx-loom (pipx install hrx-loom) or pass --loom-serve FILE")
}

/// `loom-serve --version` prints `0.3.0@<commit>`; that is recorded as `0.3.0 (e2c41a72)`. Text of
/// another shape is kept only when it holds a version number, never as it is.
pub fn parse_version(text: &str) -> Option<String> {
    if let Some(c) = Regex::new(r"(\d+\.\d+\.\d+[0-9A-Za-z.+-]*)@([0-9a-fA-F]{7,40})").expect("static pattern").captures(text) {
        return Some(format!("{} ({})", &c[1], c[2][..8].to_lowercase()));
    }
    Regex::new(r"\b(\d+\.\d+\.\d+[0-9A-Za-z.+-]*)").expect("static pattern").captures(text).map(|c| c[1].to_string())
}

/// The release of the loom-serve given: what it prints, else the version of the hrx-loom package
/// it was installed from.
pub fn version(exe: &Path, env: &[(String, String)]) -> Option<String> {
    let out = std::process::Command::new(exe).env_clear().envs(env.iter().cloned()).arg("--version").stdin(Stdio::null()).output().ok();
    if let Some(v) = out.filter(|o| o.status.success()).and_then(|o| parse_version(&format!("{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))) {
        return Some(v);
    }
    let lib = exe.parent()?.parent()?.join("lib");
    for python in fs::read_dir(lib).ok()?.flatten() {
        for entry in fs::read_dir(python.path().join("site-packages")).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(v) = name.strip_prefix("hrx_loom-").and_then(|n| n.strip_suffix(".dist-info")) {
                return parse_version(v);
            }
        }
    }
    None
}

fn option_name(arg: &str) -> &str {
    arg.split('=').next().unwrap_or(arg)
}

/// The options given for the server, as they are passed. The tool sets the package and a loopback
/// listener itself, and the AMD GPU unless a device is named.
pub fn options(extra: &[String]) -> Result<Vec<String>> {
    for a in extra {
        if matches!(option_name(a), "--listen" | "--model" | "--model_catalog" | "--flagfile") {
            bail!("{}: the tool sets the package and the listener itself; pass the package as --loom DIR", option_name(a));
        }
    }
    let mut out = Vec::new();
    if !extra.iter().any(|a| matches!(option_name(a), "--device" | "--devices")) {
        out.push("--device=amdgpu".to_string());
    }
    out.extend(extra.iter().cloned());
    Ok(out)
}

fn looks_like_path(v: &str) -> bool {
    v.starts_with('/') || v.starts_with('~') || v.starts_with("./") || v.starts_with("../") || (v.contains('/') && !v.contains("://"))
}

/// The options as they are recorded: a file they name is kept by its file name only.
pub fn shown(options: &[String]) -> Vec<String> {
    let base = |v: &str| Path::new(v).file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    options
        .iter()
        .map(|a| match a.split_once('=') {
            Some((k, v)) if looks_like_path(v) => format!("{k}={}", base(v)),
            None if looks_like_path(a) => base(a),
            _ => a.clone(),
        })
        .collect()
}

/// The machine file `--devices=FILE` names, read: its devices, pools and where each pool keeps
/// its memory (`placement`). It holds device addresses and sizes, no folders.
pub fn devices_file(options: &[String]) -> Result<Option<Value>> {
    let Some(path) = options.iter().rev().find_map(|a| a.strip_prefix("--devices=")) else { return Ok(None) };
    let text = fs::read_to_string(path).with_context(|| format!("--devices: cannot read {path}"))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("--devices: {path} is not JSON"))?;
    Ok(Some(v))
}

/// How the server waits for the GPU, from its options and machine file: `active` unless
/// `--wait_mode` or the file says otherwise, with the polling budget the device address sets.
pub fn wait_mode(options: &[String], devices: Option<&Value>) -> Value {
    let mode = options.iter().rev().find_map(|a| a.strip_prefix("--wait_mode=")).or_else(|| devices.and_then(|d| d["wait_mode"].as_str())).unwrap_or("active");
    let uri = options
        .iter()
        .rev()
        .find_map(|a| a.strip_prefix("--device="))
        .map(str::to_string)
        .or_else(|| devices.and_then(|d| d["devices"].as_object()).and_then(|m| m.values().find_map(|e| e["uri"].as_str().filter(|u| u.starts_with("amdgpu")).map(str::to_string))));
    let spin = uri.and_then(|u| Regex::new(r"completion_spin_ns=(\d+)").expect("static pattern").captures(&u).and_then(|c| c[1].parse::<u64>().ok()));
    json!({"mode": mode, "completion_spin_ns": if mode == "blocking" { Some(0) } else { spin }})
}

/// The reason a model could not be registered, from the server's status, when it says so:
/// `model parameters exceed the physical pool budget of 32724774912 bytes`.
pub fn registration_failure(status: &Value) -> Option<String> {
    status["data"].as_array()?.iter().find(|m| m["loom"]["registration"] == json!("failed")).map(|m| {
        let why = m["loom"]["error"]["message"].as_str().unwrap_or("no reason given");
        format!("{} was not registered: {why}", m["id"].as_str().unwrap_or("the model"))
    })
}

/// The device the server says it serves from, by name: `AMD Radeon 8050S Graphics`.
pub fn device(status: &Value) -> Option<String> {
    status["server"]["resources"]["devices"][0]["name"].as_str().map(str::to_string)
}

/// Start loom-serve on the package and wait until it answers. Returns the server, which stops
/// when dropped, the target to measure, which records how the server was started, and what the
/// tool saw of it for the cell's evidence. The server's log and status go to `logs`.
/// A deployment of the package's card under the card's own name that drafts at most `depth` tokens
/// after each one, in place of the preset's setting.
pub fn deployment(name: &str, card: &Path, depth: u32) -> Result<Value> {
    if depth > 15 {
        bail!("--loom-draft-depth {depth}: Loom drafts at most 15 tokens after each one");
    }
    Ok(json!({"name": name, "model": {"path": card}, "definition": {"kind": "text", "draft_depth": depth}}))
}

pub fn start(dir: &Path, exe: &Path, extra: &[String], draft_depth: Option<u32>, logs: &Path) -> Result<(engine::Server, Target, Value)> {
    let package = package(dir)?;
    let options = options(extra)?;
    let devices = devices_file(&options)?;
    let env = engine::runtime_env(exe, "native", None)?;
    let version = version(exe, &env);
    let port = engine::free_port()?;
    // The package itself, or a deployment document beside the logs that refers to its card.
    let model = match draft_depth {
        None => dir.display().to_string(),
        Some(depth) => {
            let doc = deployment(package["id"].as_str().unwrap_or("model"), &dir.canonicalize()?.join("model.json"), depth)?;
            let file = logs.canonicalize()?.join("loom-deployment.json");
            fs::write(&file, serde_json::to_string_pretty(&doc)?)?;
            file.display().to_string()
        }
    };
    let mut args = vec![format!("--model={model}"), format!("--listen=127.0.0.1:{port}")];
    args.extend(options.iter().cloned());
    let drafting = draft_depth.map_or(String::new(), |d| format!(", drafting at most {d} tokens"));
    crate::say!("Starting loom-serve {} on {} ({}{drafting})", version.as_deref().unwrap_or("?"), package["id"].as_str().unwrap_or("?"), shown(&options).join(" "));
    // A model that cannot be registered leaves the server up but never ready: stop at once.
    let failed = |agent: &ureq::Agent, port: u16| agent.get(&format!("http://127.0.0.1:{port}/v1/status")).call().ok().and_then(|r| r.into_json::<Value>().ok()).and_then(|s| registration_failure(&s));
    let server = engine::launch_watching(exe, &args, &env, &logs.join("loom-serve.log"), port, STARTUP, failed)?;
    crate::say!("Ready after {:.0} s", server.startup_seconds);
    let status = ureq::get(&format!("http://127.0.0.1:{port}/v1/status")).timeout(Duration::from_secs(10)).call().ok().and_then(|r| r.into_json::<Value>().ok()).unwrap_or(Value::Null);
    // Kept with the logs, on this machine only: a status may name local files.
    fs::write(logs.join("loom-status.json"), serde_json::to_string_pretty(&status)?)?;
    // Requests ask for the deployment by its name; a server with several is asked for the package's model.
    let url = format!("http://127.0.0.1:{port}/v1");
    let mut target = endpoint::discover(&url, None, None).or_else(|_| endpoint::discover(&url, package["id"].as_str(), None))?;
    target.version = version;
    target.server = Some(json!({
        "launched_by": "amd-ai-bench",
        "loom_serve_sha256": engine::sha256_file(exe)?,
        "options": shown(&options),
        "wait": wait_mode(&options, devices.as_ref()),
        "devices": devices,
        "package": package,
    }));
    if let (Some(depth), Some(s)) = (draft_depth, target.server.as_mut()) {
        s["draft_depth"] = json!(depth);
    }
    let seen = json!({"startup_seconds": server.startup_seconds, "device": device(&status)});
    Ok((server, target, seen))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_package_is_described_without_its_folder() {
        let dir = std::env::temp_dir().join(format!("amd-ai-bench-test-loom-package-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(package(&dir).unwrap_err().to_string().contains("loom-fetch"));
        fs::write(dir.join("model.json"), r#"{"schema_version": 1, "model": {"id": "Qwen/Qwen4-35B-A3B"}, "services": {"chat": {"kind": "text"}}}"#).unwrap();
        let p = package(&dir).unwrap();
        assert_eq!((p["id"].as_str(), p["services"][0].as_str(), p["card_sha256"].as_str().map(str::len)), (Some("Qwen/Qwen4-35B-A3B"), Some("chat"), Some(64)));
        assert!(p["lock_sha256"].is_null());
        fs::write(dir.join("model.json.lock"), r#"{"schema_version": 2, "origins": {"checkpoint": {"requested": {"kind": "hf", "repository": "loom-fun/Qwen4-35B-A3B-GGUF", "revision": "900d"}, "resolved": {"revision": "900d7047"}}},
            "files": [{"origin": "@checkpoint/Qwen4-35B-A3B-Q4_K_M.gguf", "size": 36007915136, "sha256": "064e8f1c"}, {"origin": "odd"}]}"#).unwrap();
        let p = package(&dir).unwrap();
        assert_eq!((p["origins"]["checkpoint"]["repository"].as_str(), p["origins"]["checkpoint"]["revision"].as_str()), (Some("loom-fun/Qwen4-35B-A3B-GGUF"), Some("900d7047")));
        assert_eq!((p["files"].as_array().map(Vec::len), p["files"][0]["size"].as_u64()), (Some(1), Some(36007915136)));
        assert!(!p.to_string().contains("amd-ai-bench-test-loom-package"));
        fs::write(dir.join("model.json"), r#"{"model": {}}"#).unwrap();
        assert!(package(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_version_is_the_release_and_commit() {
        assert_eq!(parse_version("0.3.0@e2c41a720363911c04606ce0f4417e2d55630352\n").as_deref(), Some("0.3.0 (e2c41a72)"));
        assert_eq!(parse_version("loom-serve 0.4.0rc1").as_deref(), Some("0.4.0rc1"));
        assert_eq!(parse_version("0.3.0").as_deref(), Some("0.3.0"));
        assert_eq!(parse_version("/home/someone/bin/loom-serve: error"), None);
    }

    #[test]
    fn options_add_the_gpu_and_keep_folders_out() {
        assert_eq!(options(&[]).unwrap(), vec!["--device=amdgpu"]);
        let spin = vec!["--device=amdgpu://?completion_spin_ns=4294967295".to_string(), "--memory_bytes=83000000000".to_string()];
        assert_eq!(options(&spin).unwrap(), spin);
        assert!(options(&["--listen=0.0.0.0:80".to_string()]).is_err());
        assert!(options(&["--model=/srv/x".to_string()]).is_err());
        let s = shown(&["--devices=/home/someone/devices.json".to_string(), "--device=amdgpu://?completion_spin_ns=1".to_string(), "./flags.txt".to_string(), "--workers=4".to_string()]);
        assert_eq!(s, vec!["--devices=devices.json", "--device=amdgpu://?completion_spin_ns=1", "flags.txt", "--workers=4"]);
    }

    #[test]
    fn the_wait_mode_is_read_from_the_options() {
        assert_eq!(wait_mode(&["--device=amdgpu".into()], None), json!({"mode": "active", "completion_spin_ns": null}));
        assert_eq!(wait_mode(&["--device=amdgpu://?completion_spin_ns=4294967295".into()], None), json!({"mode": "active", "completion_spin_ns": 4294967295u64}));
        assert_eq!(wait_mode(&["--device=amdgpu://?completion_spin_ns=5".into(), "--wait_mode=blocking".into()], None), json!({"mode": "blocking", "completion_spin_ns": 0}));
        // From the machine file, when the options name one; the options still win.
        let file = json!({"wait_mode": "blocking", "devices": {"gpu": {"uri": "amdgpu://0?completion_spin_ns=7"}}});
        assert_eq!(wait_mode(&["--devices=d.json".into()], Some(&file)), json!({"mode": "blocking", "completion_spin_ns": 0}));
        assert_eq!(wait_mode(&["--devices=d.json".into(), "--wait_mode=active".into()], Some(&file)), json!({"mode": "active", "completion_spin_ns": 7}));
    }

    #[test]
    fn the_machine_file_is_recorded_by_what_it_says() {
        let path = std::env::temp_dir().join(format!("amd-ai-bench-test-loom-devices-{}.json", std::process::id()));
        assert_eq!(devices_file(&["--device=amdgpu".into()]).unwrap(), None);
        fs::write(&path, r#"{"devices": {"gpu": {"uri": "amdgpu://0"}}, "pools": {"weights": {"devices": ["gpu"], "placement": {"device": "gpu"}}}}"#).unwrap();
        let v = devices_file(&[format!("--devices={}", path.display())]).unwrap().unwrap();
        assert_eq!(v["pools"]["weights"]["placement"]["device"], "gpu");
        fs::write(&path, "not json").unwrap();
        assert!(devices_file(&[format!("--devices={}", path.display())]).is_err());
        fs::remove_file(&path).unwrap();
        assert!(devices_file(&[format!("--devices={}", path.display())]).is_err());
    }

    #[test]
    fn a_model_the_server_could_not_register_is_named_with_the_reason() {
        let status = json!({"data": [{"id": "Qwen/Qwen4-35B-A3B", "loom": {"registration": "failed", "error": {"code": 8, "message": "model parameters exceed the physical pool budget of 32724774912 bytes"}}}]});
        assert_eq!(registration_failure(&status).as_deref(), Some("Qwen/Qwen4-35B-A3B was not registered: model parameters exceed the physical pool budget of 32724774912 bytes"));
        assert_eq!(registration_failure(&json!({"data": [{"id": "m", "loom": {"registration": "ready"}}]})), None);
        assert_eq!(registration_failure(&json!({})), None);
    }

    /// A stand-in for loom-serve, in the shell alone (a build sandbox may have nothing else): it
    /// prints a version, or writes its arguments and waits on a pipe nobody writes to until it is
    /// stopped. `serve` answers for it on the port it was given.
    const FAKE: &str = r#"#!/bin/sh
for a in "$@"; do [ "$a" = --version ] && { echo 0.3.0@e2c41a720363911c04606ce0f4417e2d55630352; exit 0; }; done
printf '%s\n' "$@" > args.txt
read x < hold
"#;

    /// Answer the routes the tool reads, on the port the stand-in in `bin` is started with; with
    /// `--fake_fail` among its arguments, as a server whose model could not be registered.
    fn serve(bin: PathBuf) {
        use std::io::{Read, Write};
        std::thread::spawn(move || {
            let args = (0..500)
                .find_map(|_| {
                    let a = fs::read_to_string(bin.join("args.txt")).ok().filter(|a| a.contains("--listen="));
                    if a.is_none() {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    a
                })
                .expect("the stand-in was not started");
            let port: u16 = args.lines().find_map(|l| l.strip_prefix("--listen=")).and_then(|l| l.rsplit(':').next()).and_then(|p| p.parse().ok()).unwrap();
            let fail = args.lines().any(|l| l == "--fake_fail");
            let mut model = json!({"id": "Qwen/Qwen4-35B-A3B", "owned_by": "local", "loom": {"kind": "text", "endpoint": "/v1/chat/completions"}});
            if fail {
                model["loom"]["registration"] = json!("failed");
                model["loom"]["error"] = json!({"code": 8, "message": "model parameters exceed the physical pool budget of 32724774912 bytes"});
            }
            let listener = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                let path = String::from_utf8_lossy(&buf[..n]).split_whitespace().nth(1).unwrap_or("").to_string();
                let (status, body) = match path.as_str() {
                    "/health" if fail => (503, json!({"status": "starting"})),
                    "/health" => (200, json!({"status": "ok"})),
                    "/v1/models" => (200, json!({"object": "list", "data": [model]})),
                    "/v1/status" => (200, json!({"object": "list", "data": [model], "server": {"resources": {"devices": [{"key": "device", "id": "rdna", "name": "AMD Radeon 8050S Graphics"}]}}})),
                    _ => (404, json!({})),
                };
                let body = body.to_string();
                let _ = write!(s, "HTTP/1.0 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            }
        });
    }

    #[test]
    fn a_started_server_is_measured_with_how_it_was_started() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("amd-ai-bench-test-loom-start-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (pkg, bin, logs) = (dir.join("Qwen4-35B-A3B"), dir.join("bin"), dir.join("logs"));
        for d in [&pkg, &bin, &logs] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(pkg.join("model.json"), r#"{"model": {"id": "Qwen/Qwen4-35B-A3B"}, "services": {"chat": {}}}"#).unwrap();
        let exe = bin.join("loom-serve");
        fs::write(&exe, FAKE).unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        let hold = std::ffi::CString::new(bin.join("hold").to_string_lossy().as_bytes()).unwrap();
        // SAFETY: a path the test owns, as a NUL-terminated string.
        assert_eq!(unsafe { libc::mkfifo(hold.as_ptr(), 0o600) }, 0);
        serve(bin.clone());
        let spin = ["--device=amdgpu://?completion_spin_ns=4294967295".to_string()];
        let (server, target, seen) = start(&pkg, &exe, &spin, None, &logs).unwrap();
        assert_eq!((target.engine.as_str(), target.version.as_deref(), target.model.as_str()), ("loom-native", Some("0.3.0 (e2c41a72)"), "Qwen/Qwen4-35B-A3B"));
        // Thinking off and replies of the asked length, as with the built-in engine.
        assert_eq!(target.profile.keep, vec!["ignore_eos", "chat_template_kwargs"]);
        let s = target.server.clone().unwrap();
        assert_eq!((s["options"][0].as_str(), s["wait"]["completion_spin_ns"].as_u64(), s["package"]["id"].as_str()), (Some("--device=amdgpu://?completion_spin_ns=4294967295"), Some(4294967295), Some("Qwen/Qwen4-35B-A3B")));
        assert_eq!((seen["device"].as_str(), seen["startup_seconds"].as_f64().is_some()), (Some("AMD Radeon 8050S Graphics"), true));
        assert!(logs.join("loom-status.json").is_file());
        // The server got the package and a loopback listener; what is recorded names neither.
        let args = fs::read_to_string(bin.join("args.txt")).unwrap();
        assert!(args.contains(&format!("--model={}", pkg.display())) && args.contains("--listen=127.0.0.1:"));
        let id = endpoint::identity(&target, "Radeon 8050S");
        assert!(!id.to_string().contains("amd-ai-bench-test-loom-start") && id["server"]["launched_by"] == "amd-ai-bench");
        // Other options are another cell.
        let other = Target { server: Some(json!({"options": ["--device=amdgpu", "--wait_mode=blocking"]})), ..target.clone() };
        assert_ne!(endpoint::digest(&id), endpoint::digest(&endpoint::identity(&other, "Radeon 8050S")));
        assert!(s.get("draft_depth").is_none());
        drop(server);
        // Another drafting depth is a deployment of the same card, and another cell.
        fs::remove_file(bin.join("args.txt")).unwrap();
        serve(bin.clone());
        let (server, flat, _) = start(&pkg, &exe, &[], Some(0), &logs).unwrap();
        let args = fs::read_to_string(bin.join("args.txt")).unwrap();
        let doc_file = logs.canonicalize().unwrap().join("loom-deployment.json");
        assert!(args.contains(&format!("--model={}", doc_file.display())), "{args}");
        let doc: Value = serde_json::from_str(&fs::read_to_string(&doc_file).unwrap()).unwrap();
        assert_eq!((doc["name"].as_str(), doc["definition"]["draft_depth"].as_u64(), doc["definition"]["kind"].as_str()), (Some("Qwen/Qwen4-35B-A3B"), Some(0), Some("text")));
        assert_eq!(doc["model"]["path"].as_str().map(PathBuf::from), Some(pkg.canonicalize().unwrap().join("model.json")));
        let flat_id = endpoint::identity(&flat, "Radeon 8050S");
        assert_eq!(flat_id["server"]["draft_depth"].as_u64(), Some(0));
        assert!(!flat_id.to_string().contains("amd-ai-bench-test-loom-start"));
        assert_ne!(endpoint::digest(&flat_id), endpoint::digest(&endpoint::identity(&Target { server: Some(json!({"options": ["--device=amdgpu"]})), ..flat.clone() }, "Radeon 8050S")));
        assert!(deployment("m", Path::new("/c/model.json"), 16).is_err());
        drop(server);
        // A model the server cannot register stops the start at once, with the server's reason.
        let begin = std::time::Instant::now();
        fs::remove_file(bin.join("args.txt")).unwrap();
        serve(bin.clone());
        let err = start(&pkg, &exe, &["--fake_fail".to_string()], None, &logs).err().unwrap().to_string();
        assert!(err.contains("physical pool budget") && begin.elapsed() < Duration::from_secs(60), "{err}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_device_is_named_from_the_status() {
        let status = json!({"server": {"resources": {"devices": [{"key": "device", "id": "rdna", "name": "AMD Radeon 8050S Graphics", "driver": "amd"}]}}});
        assert_eq!(device(&status).as_deref(), Some("AMD Radeon 8050S Graphics"));
        assert_eq!(device(&json!({})), None);
    }
}
