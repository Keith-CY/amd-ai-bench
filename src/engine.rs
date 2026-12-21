//! Fetch, verify, launch and inspect the pinned llama-server. Binds loopback only.
//!
//! Every file is checked against the registry SHA-256 before use. What the server log says it
//! actually did is returned as evidence: a requested setting is not proof of an effective one.

use crate::registry::{Build, Engine, FileEntry, Model};
use anyhow::{Context, Result};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A cell could not be measured. `kind` is recorded in the result; the cell is never retried
/// on another backend.
#[derive(Debug)]
pub struct Fail {
    pub kind: &'static str,
    pub detail: String,
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.detail)
    }
}

impl std::error::Error for Fail {}

pub fn fail<T>(kind: &'static str, detail: impl Into<String>) -> Result<T> {
    Err(Fail { kind, detail: detail.into() }.into())
}

pub fn home() -> PathBuf {
    std::env::var_os("RADEON_BENCH_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join("radeon-bench"))
}

/// SHA-256 of a file, remembered by size and mtime so large weights are hashed once.
pub fn sha256_file(path: &Path) -> Result<String> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path)?;
    let stamps_path = home().join("sha256-stamps.json");
    let mut stamps: BTreeMap<String, (u64, i64, String)> =
        fs::read_to_string(&stamps_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let key = fs::canonicalize(path)?.display().to_string();
    if let Some((size, mtime, digest)) = stamps.get(&key) {
        if *size == meta.len() && *mtime == meta.mtime_nsec() + meta.mtime() * 1_000_000_000 {
            return Ok(digest.clone());
        }
    }
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    fs::create_dir_all(home())?;
    stamps.insert(key, (meta.len(), meta.mtime_nsec() + meta.mtime() * 1_000_000_000, digest.clone()));
    fs::write(&stamps_path, serde_json::to_string(&stamps)?)?;
    Ok(digest)
}

/// A verified local copy of one pinned file: an existing one from `search`, or a download.
pub fn obtain(entry: &FileEntry, url: &str, target: &Path, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    let mut candidates = vec![target.to_path_buf()];
    for folder in search {
        for name in [entry.path.as_deref(), entry.name.as_deref()].into_iter().flatten() {
            candidates.push(folder.join(name));
            if let Some(base) = Path::new(name).file_name() {
                candidates.push(folder.join(base));
            }
        }
    }
    for c in candidates {
        if fs::metadata(&c).map(|m| m.is_file() && m.len() == entry.size).unwrap_or(false) {
            if sha256_file(&c)? != entry.sha256 {
                return fail("untested", format!("SHA-256 mismatch for {}", c.display()));
            }
            return Ok(c);
        }
    }
    if offline {
        return fail("untested", format!("{} is not staged and --offline is set", entry.label()));
    }
    let dir = target.parent().context("target has no parent")?;
    fs::create_dir_all(dir)?;
    eprintln!("Downloading {} ({:.2} GB)", entry.label(), entry.size as f64 / 1e9);
    let part = target.with_extension("part");
    // curl carries the TLS stack, which keeps this binary free of C dependencies.
    let status = Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error", "--retry", "3", "--continue-at", "-", "--output"])
        .arg(&part)
        .arg(url)
        .status()
        .context("curl is required for downloads")?;
    if !status.success() || fs::metadata(&part)?.len() != entry.size || sha256_file(&part)? != entry.sha256 {
        return fail("untested", format!("download of {} failed verification", entry.label()));
    }
    fs::rename(&part, target)?;
    Ok(target.to_path_buf())
}

fn find_file(root: &Path, name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let kind = entry.file_type().ok();
            if kind.is_some_and(|k| k.is_dir()) {
                stack.push(path);
            } else if kind.is_some_and(|k| k.is_file()) && path.file_name().is_some_and(|n| n == name) {
                out.push(path);
            }
        }
    }
    out
}

/// Extract the pinned release once and return the server binary.
pub fn engine_binary(engine: &Engine, build: &Build, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    let root = home().join("engines").join(&build.sha256[..16]);
    let done = root.join(".complete");
    if !done.is_file() {
        let mut archives = vec![build.archive()];
        archives.extend(build.runtime_archives.iter().cloned());
        let mut paths = Vec::new();
        for a in &archives {
            let name = a.name.clone().context("archive without a name")?;
            paths.push(obtain(a, a.url.as_deref().context("archive without a url")?, &home().join("downloads").join(name), search, offline)?);
        }
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root)?;
        for p in paths {
            let ok = Command::new("tar").arg("-xf").arg(&p).arg("-C").arg(&root).arg("--no-same-owner").status()?.success();
            if !ok {
                return fail("untested", format!("could not extract {}", p.display()));
            }
        }
        fs::write(&done, &build.sha256)?;
    }
    let found = find_file(&root, &engine.server);
    match found.as_slice() {
        [one] => Ok(one.clone()),
        other => fail("untested", format!("expected one {} in the release, found {}", engine.server, other.len())),
    }
}

/// Verified path of the first weight shard. All shards sit in one directory.
pub fn model_files(id: &str, model: &Model, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    let mut paths = Vec::new();
    for f in &model.files {
        let rel = f.path.clone().context("weight file without a path")?;
        let url = format!("https://huggingface.co/{}/resolve/{}/{}", model.repo, model.revision, rel);
        paths.push(obtain(f, &url, &home().join("models").join(id).join(&rel), search, offline)?);
    }
    if paths.iter().any(|p| p.parent() != paths[0].parent()) {
        return fail("untested", "weight shards must sit in one directory");
    }
    Ok(paths.remove(0))
}

/// The extracted ROCm distribution: the explicit path, or a `runtime-*` folder near a search path.
pub fn rocm_runtime(explicit: Option<&Path>, search: &[PathBuf]) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.join("lib").is_dir().then(|| p.to_path_buf());
    }
    let mut roots = vec![home()];
    for s in search {
        roots.push(s.clone());
        if let Some(parent) = s.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    for root in roots {
        let mut hits: Vec<PathBuf> = fs::read_dir(&root)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("runtime-")) && p.join("lib").is_dir())
            .collect();
        hits.sort();
        if let Some(hit) = hits.pop() {
            return Some(hit);
        }
    }
    None
}

/// A minimal environment: no inherited LLAMA_, GGML_ or device-selection variables.
pub fn runtime_env(exe: &Path, backend: &str, rocm: Option<&Path>) -> Result<Vec<(String, String)>> {
    let dir = exe.parent().context("binary has no directory")?;
    let mut env: Vec<(String, String)> = ["HOME", "USER", "LANG", "XDG_RUNTIME_DIR"]
        .iter()
        .filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v)))
        .collect();
    let (mut libs, mut bins) = (vec![dir.to_path_buf()], vec![dir.to_path_buf()]);
    if backend == "rocm" {
        if fs::OpenOptions::new().read(true).write(true).open("/dev/kfd").is_err() {
            return fail("unsupported", "no read/write access to /dev/kfd (is the user in the render group?)");
        }
        let Some(rt) = rocm else {
            return fail("unsupported", "no ROCm runtime found; pass --rocm-runtime DIR");
        };
        libs.extend([rt.join("lib"), rt.join("lib64"), rt.join("lib/llvm/lib")]);
        bins.push(rt.join("bin"));
        for k in ["THEROCK_DIST", "ROCM_PATH", "HIP_PATH"] {
            env.push((k.into(), rt.display().to_string()));
        }
    }
    let join = |v: &[PathBuf]| v.iter().filter(|p| p.is_dir()).map(|p| p.display().to_string()).collect::<Vec<_>>().join(":");
    env.push(("PATH".into(), format!("{}:/usr/bin:/bin", join(&bins))));
    env.push(("LD_LIBRARY_PATH".into(), join(&libs)));
    Ok(env)
}

fn command(exe: &Path, env: &[(String, String)]) -> Command {
    let mut c = Command::new(exe);
    c.env_clear().envs(env.iter().cloned()).current_dir(exe.parent().unwrap_or(Path::new("/")));
    c
}

/// Pick the one AMD device with this backend prefix from `llama-server --list-devices`.
pub fn choose_device(listing: &str, prefix: &str) -> Result<String> {
    let line = Regex::new(&format!(r"(?im)^\s*({}\d+)\s*:\s*([^\r\n]+)", regex::escape(prefix)))?;
    let amd = Regex::new(r"(?i)\bAMD\b|Radeon|RADV")?;
    let found: Vec<String> = line.captures_iter(listing).filter(|c| amd.is_match(&c[2])).map(|c| c[1].to_string()).collect();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => fail("unsupported", format!("no AMD {prefix} device listed by the engine")),
        many => fail("unsupported", format!("{} AMD {prefix} devices; multi-GPU hosts are not supported yet", many.len())),
    }
}

pub fn list_devices(exe: &Path, env: &[(String, String)]) -> Result<String> {
    let out = command(exe, env).arg("--list-devices").output()?;
    Ok(format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Evidence {
    pub device: String,
    pub device_named_in_log: bool,
    pub layers_on_gpu: Option<u32>,
    pub layers_total: Option<u32>,
    pub model_buffer_mib: BTreeMap<String, f64>,
    pub slots: Option<u32>,
    pub slot_context: Option<u32>,
    pub fused_ops: Vec<String>,
    pub feature_on_cpu: bool,
    pub feature_disabled: bool,
    pub verdict: String,
}

/// What the server reported about placement and disabled features. Missing facts stay empty.
pub fn evidence(log: &str, device: &str) -> Evidence {
    let re = |p: &str| Regex::new(p).expect("static pattern");
    let layers = re(r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU\b").captures(log);
    let mut e = Evidence { device: device.into(), ..Default::default() };
    e.device_named_in_log = re(&format!(r"using device {}\b", regex::escape(device))).is_match(log);
    if let Some(c) = &layers {
        e.layers_on_gpu = c[1].parse().ok();
        e.layers_total = c[2].parse().ok();
    }
    for c in re(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([0-9.]+) MiB").captures_iter(log) {
        *e.model_buffer_mib.entry(c[1].to_string()).or_default() += c[2].parse::<f64>().unwrap_or(0.0);
    }
    if let Some(c) = re(r"n_slots = (\d+), n_ctx_slot = (\d+)").captures(log) {
        e.slots = c[1].parse().ok();
        e.slot_context = c[2].parse().ok();
    }
    let layer = re(r"layer \d+");
    let mut fused: Vec<String> = re(r"resolve_fused_ops: ([^\r\n]+)").captures_iter(log).map(|c| layer.replace_all(&c[1], "layer N").to_string()).collect();
    fused.sort();
    fused.dedup();
    e.feature_on_cpu = fused.iter().any(|m| m.contains("assigned to device CPU"));
    e.feature_disabled = fused.iter().any(|m| m.contains("set to disabled"));
    e.fused_ops = fused;
    let oom = re(r"(?i)out of memory|failed to allocate|ErrorOutOfDeviceMemory").is_match(log);
    let fallback = e.layers_on_gpu < e.layers_total || re(r"(?i)no usable GPU|falling back to CPU").is_match(log);
    e.verdict = if oom {
        "out_of_memory"
    } else if fallback {
        "unexpected_fallback"
    } else if layers.is_some() && e.device_named_in_log {
        if e.feature_on_cpu || e.feature_disabled { "full_offload_with_caveats" } else { "full_offload" }
    } else {
        "unknown"
    }
    .into();
    e
}

/// Hold the benchmark locks so jobs sharing the GPU wait for each other.
pub fn exclusive(extra: &[PathBuf]) -> Result<Vec<fs::File>> {
    fs::create_dir_all(home())?;
    let mut held = Vec::new();
    for path in std::iter::once(home().join(".lock")).chain(extra.iter().cloned()) {
        if !path.parent().is_some_and(|p| p.is_dir()) {
            continue;
        }
        let file = fs::OpenOptions::new().append(true).create(true).open(&path)?;
        let mut told = false;
        // SAFETY: flock on a file descriptor we own; no memory is involved.
        while unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            if !told {
                eprintln!("Waiting for another GPU job ({})", path.display());
                told = true;
            }
            std::thread::sleep(Duration::from_secs(5));
        }
        held.push(file);
    }
    Ok(held)
}

pub struct Server {
    child: Child,
    pub port: u16,
    pub startup_seconds: f64,
    pub log: PathBuf,
}

impl Server {
    pub fn log_text(&self) -> String {
        String::from_utf8_lossy(&fs::read(&self.log).unwrap_or_default()).to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // SAFETY: signalling the child process this struct owns.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// Start the server and wait until it reports healthy.
pub fn launch(exe: &Path, args: &[String], env: &[(String, String)], log: &Path, port: u16, startup: Duration) -> Result<Server> {
    let out = fs::File::create(log)?;
    let begin = Instant::now();
    let child = command(exe, env).args(args).stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out).spawn()?;
    let mut server = Server { child, port, startup_seconds: 0.0, log: log.to_path_buf() };
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(3)).build();
    loop {
        if let Some(status) = server.child.try_wait()? {
            let text = server.log_text();
            let kind = if evidence(&text, "").verdict == "out_of_memory" { "out_of_memory" } else { "unsupported" };
            return fail(kind, format!("server exited with {status} during startup"));
        }
        let healthy = agent
            .get(&format!("http://127.0.0.1:{port}/health"))
            .call()
            .ok()
            .and_then(|r| r.into_json::<Value>().ok())
            .is_some_and(|v| v["status"] == json!("ok"));
        if healthy {
            break;
        }
        if begin.elapsed() > startup {
            return fail("startup_timeout", format!("not healthy after {} s", startup.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    server.startup_seconds = (begin.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    Ok(server)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "I llama_prepare_model_devices: using device ROCm0 (AMD Radeon 8050S Graphics) - 98116 MiB free
I load_tensors: offloaded 42/42 layers to GPU
I load_tensors:          CPU model buffer size = 10986.57 MiB
I load_tensors:        ROCm0 model buffer size = 21657.78 MiB
W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
W resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 18432, kv_unified = 'false'
";

    #[test]
    fn evidence_reads_placement_and_caveats() {
        let e = evidence(LOG, "ROCm0");
        assert_eq!((e.layers_on_gpu, e.layers_total, e.slot_context), (Some(42), Some(42), Some(18432)));
        assert_eq!(e.model_buffer_mib["CPU"], 10986.57);
        assert!(e.feature_on_cpu && e.feature_disabled);
        assert_eq!(e.verdict, "full_offload_with_caveats");
        assert_eq!(evidence(&LOG.replace("42/42", "30/42"), "ROCm0").verdict, "unexpected_fallback");
        assert_eq!(evidence(LOG, "ROCm1").verdict, "unknown");
        let clean: String = LOG.lines().filter(|l| !l.contains("fused")).map(|l| format!("{l}\n")).collect();
        assert_eq!(evidence(&format!("{clean}I resolve_fused_ops: fused top-k mask enabled\n"), "ROCm0").verdict, "full_offload");
        assert_eq!(evidence(&format!("{clean}ggml_vulkan: out of memory\n"), "ROCm0").verdict, "out_of_memory");
    }

    #[test]
    fn device_choice_needs_exactly_one_amd_device() {
        assert_eq!(choose_device("  Vulkan0: Intel Arc\n  Vulkan1: AMD Radeon 8050S Graphics (96 GiB)", "Vulkan").unwrap(), "Vulkan1");
        assert_eq!(choose_device("ROCm0: AMD Radeon 8050S Graphics", "ROCm").unwrap(), "ROCm0");
        assert!(choose_device("ROCm0: CPU", "ROCm").is_err());
        assert!(choose_device("ROCm0: Radeon RX 9070\nROCm1: Radeon RX 9070", "ROCm").is_err());
    }
}
