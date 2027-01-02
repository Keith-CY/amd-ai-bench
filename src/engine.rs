//! Fetch, verify, launch and inspect the pinned llama-server. Binds loopback only.
//!
//! Every file is checked against the registry SHA-256 before use. What the server log says it
//! actually did is returned as evidence: a requested setting is not proof of an effective one.

use crate::registry::{Build, Engine, FileEntry, Model, UserEngine};
use anyhow::{Context, Result};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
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
    if let Some(dir) = std::env::var_os("AMD_AI_BENCH_HOME") {
        return PathBuf::from(dir);
    }
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    // The tool was called radeon-bench before: keep using a folder made under that name, so
    // models and engines already downloaded are not fetched again.
    let (new, old) = (home.join("amd-ai-bench"), home.join("radeon-bench"));
    if !new.exists() && old.is_dir() {
        old
    } else {
        new
    }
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
    if meta.len() > 1 << 30 {
        // Minutes on a large model, so say what the pause is. It happens once per file.
        crate::say!("Checksumming {} ({:.1} GB), once", path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), meta.len() as f64 / 1e9);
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

/// Where Hugging Face files come from: the `HF_ENDPOINT` the Hugging Face tools read, for a mirror,
/// or huggingface.co. Every pinned file is checked against its SHA-256 sum after the download, so
/// a mirror cannot change what is measured.
pub fn hf_base() -> String {
    hf_base_from(std::env::var("HF_ENDPOINT").ok())
}

fn hf_base_from(endpoint: Option<String>) -> String {
    endpoint.map(|e| e.trim().trim_end_matches('/').to_string()).filter(|e| e.starts_with("https://") || e.starts_with("http://")).unwrap_or_else(|| HF.to_string())
}

const HF: &str = "https://huggingface.co";

/// The address of a file in a Hugging Face repository at a revision.
pub fn hf_url(repo: &str, revision: &str, path: &str) -> String {
    format!("{}/{repo}/resolve/{revision}/{path}", hf_base())
}

/// An access token for Hugging Face downloads. It goes to huggingface.co only, never to a mirror.
pub fn hf_bearer(token: Option<String>) -> Option<String> {
    token.filter(|_| hf_base() == HF)
}

/// The host a download comes from, for the line that announces it.
fn host(url: &str) -> &str {
    url.split("://").nth(1).unwrap_or(url).split('/').next().unwrap_or("")
}

/// A verified local copy of one pinned file: an existing one from `search`, or a download.
pub fn obtain(entry: &FileEntry, url: &str, target: &Path, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    obtain_with(entry, url, target, search, offline, None)
}

/// A curl that sends `bearer` as its authorization. The token goes in through standard input,
/// so it never shows in the process list or in any message.
pub fn curl(bearer: Option<&str>) -> Result<(Command, Option<String>)> {
    let mut c = Command::new("curl");
    c.args(["--fail", "--location", "--silent", "--show-error"]);
    let config = match bearer {
        Some(t) if !t.is_empty() && t.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) => {
            c.args(["--config", "-"]).stdin(Stdio::piped());
            Some(format!("header = \"Authorization: Bearer {t}\"\n"))
        }
        Some(t) if !t.is_empty() => return fail("untested", "the access token holds characters a token never has"),
        _ => {
            c.stdin(Stdio::null());
            None
        }
    };
    Ok((c, config))
}

/// Start a command made by `curl` and hand it its configuration.
pub fn spawn_curl(mut c: Command, config: Option<String>) -> Result<Child> {
    let mut child = c.spawn().context("curl is required for downloads")?;
    if let (Some(text), Some(mut pipe)) = (config, child.stdin.take()) {
        pipe.write_all(text.as_bytes())?;
    }
    Ok(child)
}

/// `obtain`, with an optional bearer token for the download.
pub fn obtain_with(entry: &FileEntry, url: &str, target: &Path, search: &[PathBuf], offline: bool, bearer: Option<&str>) -> Result<PathBuf> {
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
    crate::say!("Downloading {} ({:.2} GB) from {}", entry.label(), entry.size as f64 / 1e9, host(url));
    let part = target.with_extension("part");
    // curl carries the TLS stack, which keeps this binary free of C dependencies.
    let (mut c, config) = curl(bearer)?;
    c.args(["--retry", "3", "--continue-at", "-", "--output"]).arg(&part).arg(url);
    let status = spawn_curl(c, config)?.wait()?;
    if !status.success() || fs::metadata(&part)?.len() != entry.size || sha256_file(&part)? != entry.sha256 {
        // A short file is resumed by the next run. A whole one with the wrong content would be
        // resumed from its end forever, so it goes, and the next run fetches it again.
        if fs::metadata(&part).is_ok_and(|m| m.len() >= entry.size) {
            let _ = fs::remove_file(&part);
        }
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
    // A user model was located and checksummed when it was registered.
    if let Some(u) = &model.user {
        return if u.first.is_file() { Ok(u.first.clone()) } else { fail("untested", format!("{id}: the model file is no longer there")) };
    }
    let mut paths = Vec::new();
    for f in &model.files {
        let rel = f.path.clone().context("weight file without a path")?;
        let url = hf_url(&model.repo, &model.revision, &rel);
        paths.push(obtain(f, &url, &home().join("models").join(id).join(&rel), search, offline)?);
    }
    if paths.iter().any(|p| p.parent() != paths[0].parent()) {
        return fail("untested", "weight shards must sit in one directory");
    }
    Ok(paths.remove(0))
}

/// Build number and commit from the text `llama-server --version` prints, and the version as it
/// is recorded: `13990 (a1b2c3d)`, or the first line when it has another shape.
pub fn parse_version(text: &str) -> (String, Option<u64>, Option<String>) {
    // Current builds: `version: 1.1.1-dev (build 13304, commit 2dbf557c4)`.
    if let Some(c) = Regex::new(r"(?m)^version:\s*(\S+)\s*\(build\s+(\d+),\s*commit\s+([0-9a-fA-F]{4,40})\)").expect("static pattern").captures(text) {
        return (format!("{} (build {}, {})", &c[1], &c[2], &c[3]), c[2].parse().ok(), Some(c[3].to_lowercase()));
    }
    if let Some(c) = Regex::new(r"(?m)^version:\s*(\d+)\s*\(([0-9a-fA-F]{4,40})\)").expect("static pattern").captures(text) {
        return (format!("{} ({})", &c[1], &c[2]), c[1].parse().ok(), Some(c[2].to_lowercase()));
    }
    let first: String = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("unknown").chars().take(80).collect();
    // A bare number is a build number; `1.1.1` is not build 1.
    let build = Regex::new(r"^version:\s*(\d+)(\s|$)").expect("static pattern").captures(&first).and_then(|c| c[1].parse().ok());
    (first.strip_prefix("version:").map_or(first.clone(), |v| v.trim().to_string()), build, None)
}

/// Device-name prefix the engine prints for a channel, as in `--list-devices`.
pub fn device_prefix(channel: &str) -> &'static str {
    match channel {
        "rocm" => "ROCm",
        "vulkan" => "Vulkan",
        _ => "",
    }
}

/// Describe a llama.cpp build the user points at: a folder that holds `llama-server` and maybe
/// `llama-bench`. `channel` is how that build reaches the hardware; the tool cannot tell.
pub fn describe_dir(dir: &Path, channel: &str, rocm: Option<&Path>) -> Result<UserEngine> {
    if !matches!(channel, "rocm" | "vulkan" | "cpu") {
        anyhow::bail!("the engine backend is rocm, vulkan or cpu, not {channel}");
    }
    let exe = fs::canonicalize(dir.join("llama-server")).ok().filter(|p| p.is_file()).with_context(|| format!("{} holds no llama-server", dir.display()))?;
    let folder = exe.parent().context("binary has no directory")?.to_path_buf();
    // A ROCm build loads the runtime's libraries even to print its version.
    let env = runtime_env(&exe, channel, rocm).unwrap_or_else(|_| vec![("LD_LIBRARY_PATH".to_string(), folder.display().to_string())]);
    let out = command(&exe, &env).arg("--version").stdin(Stdio::null()).output().with_context(|| format!("cannot run {}", exe.display()))?;
    // Its error text names folders, so it is never taken for a version.
    if !out.status.success() {
        anyhow::bail!("llama-server in {} does not start ({}){}", dir.display(), out.status, if channel == "rocm" && rocm.is_none() { "; pass --rocm-runtime DIR" } else { "" });
    }
    let (version, build, commit) = parse_version(&format!("{}\n{}", String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout)));
    // The build number keeps this backend apart from the pinned one in every table.
    let backend = build.map_or(format!("llamacpp-own-{channel}"), |b| format!("llamacpp-b{b}-{channel}"));
    Ok(UserEngine { backend, channel: channel.into(), version, build, commit, server_sha256: sha256_file(&exe)?, has_bench: folder.join("llama-bench").is_file(), exe })
}

/// The extracted ROCm distribution: the explicit path, or a `runtime-*` folder near a search path.
/// A folder named as a pinned distribution is taken before any other, wherever it is; otherwise
/// the last by name in the first place that has one.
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
    let mut other = None;
    for root in roots {
        let mut hits: Vec<PathBuf> = fs::read_dir(&root)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("runtime-")) && p.join("lib").is_dir())
            .collect();
        hits.sort();
        if let Some(hit) = hits.iter().rev().find(|p| pinned_rocm(p)) {
            return Some(hit.clone());
        }
        if other.is_none() {
            other = hits.pop();
        }
    }
    other
}

/// A distribution in a folder named as one in the runtime registry, which is where `aab`
/// unpacks the pinned tarball after checking it.
fn pinned_rocm(dir: &Path) -> bool {
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    crate::runtime::runtimes().iter().any(|r| r.kind == "rocm" && r.folder == name)
}

/// What a cell records of its ROCm distribution: the folder's name (never its path), whether it
/// is the pinned one, and the checksum of its HIP library.
pub fn rocm_facts(dir: &Path) -> serde_json::Value {
    let hip = fs::read_dir(dir.join("lib")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libamdhip64.so"))).min();
    serde_json::json!({
        "folder": dir.file_name().map(|n| n.to_string_lossy().into_owned()),
        "pinned": pinned_rocm(dir),
        "hip_sha256": hip.and_then(|p| sha256_file(&fs::canonicalize(&p).unwrap_or(p)).ok()),
    })
}

/// The part of a cell's identity that names its ROCm distribution: nothing for the pinned one, so
/// that pinned cells keep their digests, and the folder's name with its HIP library's checksum
/// for any other.
pub fn rocm_identity(dir: Option<&Path>) -> Option<String> {
    let dir = dir?;
    if pinned_rocm(dir) {
        return None;
    }
    let f = rocm_facts(dir);
    Some(format!("{} {}", f["folder"].as_str().unwrap_or(""), f["hip_sha256"].as_str().unwrap_or("unknown")))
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
    /// Scratch memory the scheduler reserved per buffer. A large host entry means weights are
    /// copied to the host for an operation the device cannot run.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub compute_buffer_mib: BTreeMap<String, f64>,
    /// How the weights were read: none, mmap, dio and so on, as the engine logs it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<String>,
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
    for c in re(r"sched_reserve:\s+(\S+) compute buffer size\s*=\s*([0-9.]+) MiB").captures_iter(log) {
        // A buffer may be reserved more than once; the largest reservation is kept.
        let v = c[2].parse::<f64>().unwrap_or(0.0);
        let e = e.compute_buffer_mib.entry(c[1].to_string()).or_default();
        *e = e.max(v);
    }
    e.load_mode = re(r"\(load_mode = (\w+)\)").captures(log).map(|c| c[1].to_string());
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
                crate::say!("Waiting for another GPU job ({})", path.display());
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
        crate::sensors::unwatch(self.child.id());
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
    launch_watching(exe, args, env, log, port, startup, |_, _| None)
}

/// `launch`, asking `failed` between health checks whether the server has said it cannot get
/// ready; it answers with the server's reason, and the server is stopped.
pub fn launch_watching(exe: &Path, args: &[String], env: &[(String, String)], log: &Path, port: u16, startup: Duration, failed: impl Fn(&ureq::Agent, u16) -> Option<String>) -> Result<Server> {
    let out = fs::File::create(log)?;
    let begin = Instant::now();
    let child = command(exe, env).args(args).stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out).spawn()?;
    crate::sensors::watch(child.id());
    let mut server = Server { child, port, startup_seconds: 0.0, log: log.to_path_buf() };
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(3)).build();
    loop {
        if let Some(status) = server.child.try_wait()? {
            let text = server.log_text();
            if text.contains("exceeds device buffer size limit") {
                return fail("unsupported", format!("server exited with {status} during startup: one buffer would be larger than the device allows"));
            }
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
        if let Some(why) = failed(&agent, port) {
            return fail("unsupported", format!("the server could not get ready: {why}"));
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
I load_tensors: loading model tensors, this can take a while... (load_mode = none)
I load_tensors: offloaded 42/42 layers to GPU
I load_tensors:          CPU model buffer size = 10986.57 MiB
I load_tensors:        ROCm0 model buffer size = 21657.78 MiB
W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
W resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
I sched_reserve:      ROCm0 compute buffer size =   208.62 MiB
I sched_reserve:  ROCm_Host compute buffer size = 11032.00 MiB
I sched_reserve:  ROCm_Host compute buffer size =    54.00 MiB
I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 18432, kv_unified = 'false'
";

    #[test]
    fn evidence_reads_placement_and_caveats() {
        let e = evidence(LOG, "ROCm0");
        assert_eq!((e.layers_on_gpu, e.layers_total, e.slot_context), (Some(42), Some(42), Some(18432)));
        assert_eq!(e.model_buffer_mib["CPU"], 10986.57);
        assert_eq!((e.compute_buffer_mib["ROCm0"], e.compute_buffer_mib["ROCm_Host"], e.load_mode.as_deref()), (208.62, 11032.0, Some("none")));
        assert!(evidence("", "ROCm0").compute_buffer_mib.is_empty() && evidence("", "ROCm0").load_mode.is_none());
        assert!(e.feature_on_cpu && e.feature_disabled);
        assert_eq!(e.verdict, "full_offload_with_caveats");
        assert_eq!(evidence(&LOG.replace("42/42", "30/42"), "ROCm0").verdict, "unexpected_fallback");
        assert_eq!(evidence(LOG, "ROCm1").verdict, "unknown");
        let clean: String = LOG.lines().filter(|l| !l.contains("fused")).map(|l| format!("{l}\n")).collect();
        assert_eq!(evidence(&format!("{clean}I resolve_fused_ops: fused top-k mask enabled\n"), "ROCm0").verdict, "full_offload");
        assert_eq!(evidence(&format!("{clean}ggml_vulkan: out of memory\n"), "ROCm0").verdict, "out_of_memory");
    }

    #[test]
    fn a_user_build_is_described_without_its_folder() {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(parse_version("version: 13990 (A1B2c3d)\nbuilt with cc (Ubuntu 15.2.0) for x86_64-linux-gnu\n"), ("13990 (A1B2c3d)".to_string(), Some(13990), Some("a1b2c3d".into())));
        assert_eq!(parse_version("\nllama-server custom build\nmore"), ("llama-server custom build".to_string(), None, None));
        assert_eq!(parse_version("version: 77 unknown"), ("77 unknown".to_string(), Some(77), None));
        assert_eq!(parse_version("").0, "unknown");
        assert_eq!(parse_version("version: 1.1.1-dev (build 13304, commit 2dbf557c4)\nbuilt with GNU 11.4.0 for Linux x86_64\n"), ("1.1.1-dev (build 13304, 2dbf557c4)".to_string(), Some(13304), Some("2dbf557c4".into())));
        assert_eq!(parse_version("version: 1.1.1-dev").1, None);

        let dir = std::env::temp_dir().join(format!("amd-ai-bench-test-engine-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(describe_dir(&dir, "vulkan", None).unwrap_err().to_string().contains("holds no llama-server"));
        let exe = dir.join("llama-server");
        fs::write(&exe, "#!/bin/sh\necho 'version: 13990 (a1b2c3d)' >&2\necho 'built with cc for x86_64-linux-gnu' >&2\n").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        let e = describe_dir(&dir, "vulkan", None).unwrap();
        assert_eq!((e.backend.as_str(), e.channel.as_str(), e.version.as_str(), e.build, e.commit.as_deref(), e.has_bench), ("llamacpp-b13990-vulkan", "vulkan", "13990 (a1b2c3d)", Some(13990), Some("a1b2c3d"), false));
        assert_eq!(e.server_sha256.len(), 64);
        // What is stored with a result names the version and the checksum, never the folder.
        let stored = serde_json::to_string(&e).unwrap();
        assert!(!stored.contains("amd-ai-bench-test-engine-dir") && stored.contains("13990 (a1b2c3d)"));
        fs::write(dir.join("llama-bench"), "").unwrap();
        assert!(describe_dir(&dir, "rocm", None).unwrap().has_bench);
        assert_eq!(describe_dir(&dir, "rocm", None).unwrap().backend, "llamacpp-b13990-rocm");
        assert!(describe_dir(&dir, "cuda", None).is_err());
        // A build that cannot start is refused, and what it printed is not kept as a version.
        fs::write(&exe, "#!/bin/sh\necho \"$0: error while loading shared libraries\" >&2\nexit 127\n").unwrap();
        assert!(describe_dir(&dir, "vulkan", None).unwrap_err().to_string().contains("does not start"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_whole_download_with_the_wrong_content_is_fetched_again() {
        // curl reads file:// addresses; without curl there is nothing to download with.
        if Command::new("curl").arg("--version").output().is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("rb-obtain-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let source = dir.join("served.bin");
        fs::write(&source, b"twelve bytes").unwrap();
        let entry = FileEntry { path: Some("w.bin".into()), name: None, size: 12, sha256: "0".repeat(64), url: None };
        let target = dir.join("w.bin");
        let url = format!("file://{}", source.display());
        assert!(obtain(&entry, &url, &target, &[], false).unwrap_err().to_string().contains("failed verification"));
        assert!(!target.with_extension("part").exists(), "a whole file that fails the check is not kept");
        // A short one is kept for the next run to go on from.
        fs::write(&source, b"short").unwrap();
        assert!(obtain(&entry, &url, &target, &[], false).is_err());
        assert!(target.with_extension("part").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_mirror_is_used_only_when_it_is_an_address() {
        assert_eq!(hf_base_from(None), "https://huggingface.co");
        assert_eq!(hf_base_from(Some(" https://hf-mirror.com/ ".into())), "https://hf-mirror.com");
        assert_eq!(hf_base_from(Some("http://10.0.0.2:8080".into())), "http://10.0.0.2:8080");
        assert_eq!(hf_base_from(Some("hf-mirror.com".into())), "https://huggingface.co");
        assert_eq!(hf_base_from(Some(String::new())), "https://huggingface.co");
        assert_eq!((host("https://hf-mirror.com/a/b"), host("https://github.com/x")), ("hf-mirror.com", "github.com"));
    }

    #[test]
    fn device_choice_needs_exactly_one_amd_device() {
        assert_eq!(choose_device("  Vulkan0: Intel Arc\n  Vulkan1: AMD Radeon 8050S Graphics (96 GiB)", "Vulkan").unwrap(), "Vulkan1");
        assert_eq!(choose_device("ROCm0: AMD Radeon 8050S Graphics", "ROCm").unwrap(), "ROCm0");
        assert!(choose_device("ROCm0: CPU", "ROCm").is_err());
        assert!(choose_device("ROCm0: Radeon RX 9070\nROCm1: Radeon RX 9070", "ROCm").is_err());
    }
}
