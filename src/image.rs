//! Image generation, with stable-diffusion.cpp on Vulkan and on ROCm.
//!
//! The engine draws one warm-up image and then the measured ones in a single process, so the
//! weights are loaded once. Every setting is fixed. Only the seed changes from image to image,
//! which keeps the engine from reusing work. Times come from the engine's own log, one line per
//! stage of each image.

use crate::engine::{self, fail};
use crate::metrics;
use crate::registry::{Build, FileEntry};
use crate::sensors;
use anyhow::{Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const PROTOCOL: &str = "radeon-bench/image/1";
pub const ENGINE_TAG: &str = "stable-diffusion.cpp master-1282-96eeca1";
const RELEASE: &str = "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1282-96eeca1";
const BINARY: &str = "sd-cli";

pub const PROMPT: &str = "a lighthouse on a rocky coast at sunset, oil painting";
pub const STEPS: u32 = 20;
pub const GUIDANCE: f64 = 7.0;
pub const SAMPLER: &str = "euler_a";
pub const FIRST_SEED: u64 = 42;
/// An image of noise or of a scene compresses to hundreds of kilobytes. A blank one is tiny.
const SMALLEST_REAL_PNG: u64 = 20_000;

/// One checkpoint the test knows how to run.
pub struct Checkpoint {
    pub id: &'static str,
    pub name: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub file: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub side: u32,
}

pub const CHECKPOINTS: [Checkpoint; 1] = [Checkpoint {
    id: "sd15",
    name: "Stable Diffusion 1.5",
    repo: "stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision: "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    file: "v1-5-pruned-emaonly.safetensors",
    size: 4_265_146_304,
    sha256: "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa",
    side: 512,
}];

fn build(backend: &str) -> Result<Build> {
    let (name, size, sha256, device_prefix) = match backend {
        "vulkan" => ("sd-master-96eeca1-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", 48_714_199, "41b110fb4f4f5c5fbea606f2fdebca290f786f496052ac6f8776733da2a8e188", "Vulkan"),
        // Built against ROCm 10.1. It also runs on the 10.0 runtime this tool installs.
        "rocm" => ("sd-master-96eeca1-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip", 341_396_214, "94ce000731874707818a152a26596fa74e39eea703284d7d3722e782f813f6bd", "ROCm"),
        other => return fail("unsupported", format!("no image engine build for backend {other}")),
    };
    Ok(Build { name: name.into(), size, sha256: sha256.into(), url: format!("{RELEASE}/{name}"), device_prefix: device_prefix.into(), runtime_archives: Vec::new() })
}

#[derive(Clone, Copy)]
pub struct Plan {
    /// Images that are timed. One more is drawn first and not counted.
    pub images: u32,
    /// The engine is stopped after this long.
    pub limit: Duration,
}

impl Plan {
    pub fn quick() -> Self {
        Plan { images: 3, limit: Duration::from_secs(300) }
    }
    pub fn standard() -> Self {
        Plan { images: 8, limit: Duration::from_secs(900) }
    }
}

/// Unpack a release archive. Links are kept as links and may only point at a file beside them.
fn unzip(archive: &Path, root: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(fs::File::open(archive)?)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else {
            return fail("untested", format!("unsafe path in {}", archive.display()));
        };
        let target = root.join(rel);
        if entry.is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mode = entry.unix_mode().unwrap_or(0o644);
        if mode & 0o170000 == 0o120000 {
            let mut to = String::new();
            entry.read_to_string(&mut to)?;
            if to.contains('/') || to.starts_with('.') || to.is_empty() {
                return fail("untested", format!("unsafe link in {}", archive.display()));
            }
            let _ = fs::remove_file(&target);
            std::os::unix::fs::symlink(to, &target)?;
        } else {
            let mut out = fs::File::create(&target)?;
            std::io::copy(&mut entry, &mut out)?;
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&target, fs::Permissions::from_mode(mode & 0o755 | 0o600))?;
        }
    }
    Ok(())
}

/// The verified, unpacked image engine for one backend.
fn engine_binary(b: &Build, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    let root = engine::home().join("engines").join(format!("sd-{}", &b.sha256[..16]));
    let done = root.join(".complete");
    if !done.is_file() {
        let archive = engine::obtain(&b.archive(), &b.url, &engine::home().join("downloads").join(&b.name), search, offline)?;
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root)?;
        unzip(&archive, &root)?;
        fs::write(&done, &b.sha256)?;
    }
    for dir in [root.clone(), root.join("build/bin")] {
        if dir.join(BINARY).is_file() {
            return Ok(dir.join(BINARY));
        }
    }
    fail("untested", format!("no {BINARY} in the release"))
}

/// The one AMD device of this backend, from `sd-cli --list-devices` (name, tab, description).
pub fn choose_device(listing: &str, prefix: &str) -> Result<String> {
    let amd = Regex::new(r"(?i)\bAMD\b|Radeon|RADV")?;
    let found: Vec<String> = listing.lines().filter_map(|l| l.split_once('\t')).filter(|(name, about)| name.starts_with(prefix) && amd.is_match(about)).map(|(name, _)| name.to_string()).collect();
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => fail("unsupported", format!("no AMD {prefix} device listed by the image engine")),
        many => fail("unsupported", format!("{} AMD {prefix} devices; multi-GPU hosts are not supported yet", many.len())),
    }
}

/// Seconds each stage took, one entry per image, read from the engine log.
#[derive(Debug, Default, PartialEq)]
pub struct Stages {
    pub sample: Vec<f64>,
    pub decode: Vec<f64>,
    pub whole: Vec<f64>,
}

pub fn stages(log: &str) -> Stages {
    let line = Regex::new(r"(sample|vae_decode|DGL execution) completed in ([0-9.]+) (ms|s)\b").expect("regex");
    let mut s = Stages::default();
    for c in line.captures_iter(log) {
        let Ok(mut v) = c[2].parse::<f64>() else { continue };
        if &c[3] == "ms" {
            v /= 1000.0;
        }
        match &c[1] {
            "sample" => s.sample.push(v),
            "vae_decode" => s.decode.push(v),
            _ => s.whole.push(v),
        }
    }
    s
}

/// Width and height from a PNG header.
pub fn png_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let be = |b: &[u8]| u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    (bytes.len() >= 24 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") && &bytes[12..16] == b"IHDR").then(|| (be(&bytes[16..20]), be(&bytes[20..24])))
}

fn failure_of(e: &anyhow::Error) -> &'static str {
    e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind)
}

struct Ctx<'a> {
    exe: &'a Path,
    env: &'a [(String, String)],
    device: &'a str,
    weights: &'a Path,
    logs: &'a Path,
    images: &'a Path,
}

fn measure(ctx: &Ctx, plan: &Plan, gpu: &str, backend: &str, ck: &Checkpoint) -> Result<Value> {
    let tag = format!("{}-{backend}-image", ck.id);
    let total = plan.images + 1;
    let identity = json!({
        "kind": "image", "gpu": gpu, "backend": backend, "engine": ENGINE_TAG, "model": ck.id, "weights_sha256": ck.sha256,
        "width": ck.side, "height": ck.side, "steps": STEPS, "guidance": GUIDANCE, "sampler": SAMPLER, "scheduler": "discrete",
        "prompt": PROMPT, "first_seed": FIRST_SEED, "warmup_images": 1, "images": plan.images,
    });
    let digest: String = Sha256::digest(serde_json::to_vec(&identity)?)[..8].iter().map(|b| format!("{b:02x}")).collect();
    let mut entry = json!({"protocol": PROTOCOL, "digest": digest, "identity": identity});
    let folder = ctx.images.join(&tag);
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder)?;
    let log_path = ctx.logs.join(format!("{tag}.log"));
    let recorder = sensors::record(Duration::from_secs(1));
    let started = Instant::now();
    let mut window: Option<(f64, f64)> = None;
    let outcome = (|| -> Result<Stages> {
        let log = fs::File::create(&log_path)?;
        let mut child = Command::new(ctx.exe)
            .env_clear()
            .envs(ctx.env.iter().cloned())
            .current_dir(ctx.exe.parent().unwrap_or(Path::new("/")))
            .arg("-m")
            .arg(ctx.weights)
            .args(["--backend", &ctx.device.to_lowercase(), "-p", PROMPT, "--sampling-method", SAMPLER, "--scheduler", "discrete"])
            .args(["-W", &ck.side.to_string(), "-H", &ck.side.to_string(), "--steps", &STEPS.to_string(), "--cfg-scale", &GUIDANCE.to_string()])
            .args(["--seed", &FIRST_SEED.to_string(), "-b", &total.to_string(), "-o"])
            .arg(folder.join("image_%02d.png"))
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .context("could not start the image engine")?;
        // The log is followed while the engine works, to learn when the warm-up image ended.
        let note = format!("{0} × {0}, {STEPS} steps", ck.side);
        let mut ticks = 0u32;
        crate::ui::image(total as usize, &[], 0, STEPS, 0.0, &note, PROMPT);
        let mut warm_end: Option<f64> = None;
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break s;
            }
            if started.elapsed() > plan.limit {
                let _ = child.kill();
                let _ = child.wait();
                return fail("request_timeout", format!("the image engine did not finish within {} s", plan.limit.as_secs()));
            }
            if warm_end.is_none() && fs::read_to_string(&log_path).is_ok_and(|t| t.contains("DGL execution completed")) {
                warm_end = Some(started.elapsed().as_secs_f64());
            }
            ticks += 1;
            if ticks % 5 == 0 {
                // Twice a second, for the dashboard: which picture, which step, how fast.
                let p = progress(&fs::read_to_string(&log_path).unwrap_or_default());
                crate::ui::image(total as usize, &p.0, p.1, STEPS, p.2, &note, PROMPT);
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let ended = started.elapsed().as_secs_f64();
        let text = fs::read_to_string(&log_path).unwrap_or_default();
        let p = progress(&text);
        crate::ui::image(total as usize, &p.0, 0, STEPS, 0.0, &note, PROMPT);
        if !status.success() {
            let kind = if Regex::new(r"(?i)out of memory|failed to allocate|ErrorOutOfDeviceMemory")?.is_match(&text) { "out_of_memory" } else { "unsupported" };
            return fail(kind, format!("the image engine exited with {status}"));
        }
        let s = stages(&text);
        if s.whole.len() != total as usize || s.sample.len() != total as usize {
            return fail("untested", format!("expected timings for {total} images in the engine log, found {}", s.whole.len()));
        }
        if !text.contains(ctx.device) {
            return fail("unexpected_fallback", format!("the engine log never names {}", ctx.device));
        }
        // The engine flushes its log as it goes when the warm-up ended well before the run did.
        let measured: f64 = s.whole[1..].iter().sum();
        window = warm_end.filter(|w| (ended - w) >= measured * 0.9 && (ended - w) <= measured * 1.5 + 2.0).map(|w| (w, ended));
        Ok(s)
    })();
    let rows = recorder.finish();
    entry["memory"] = sensors::extremes(&rows);
    entry["wall_seconds"] = json!((started.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    let checked = outcome.and_then(|s| {
        let mut files = Vec::new();
        for i in 0..total {
            let path = folder.join(format!("image_{i:02}.png"));
            let bytes = fs::read(&path).with_context(|| format!("image {i} was not written"))?;
            if png_size(&bytes) != Some((ck.side, ck.side)) {
                return fail("invalid_output", format!("image {i} is not a {0}x{0} PNG", ck.side));
            }
            if (bytes.len() as u64) < SMALLEST_REAL_PNG {
                return fail("invalid_output", format!("image {i} is {} bytes, which is a blank picture", bytes.len()));
            }
            files.push(json!({"file": format!("images/{tag}/image_{i:02}.png"), "seed": FIRST_SEED + i as u64, "bytes": bytes.len(), "sha256": format!("{:x}", Sha256::digest(&bytes)), "warmup": i == 0}));
        }
        Ok((s, files))
    });
    match checked {
        Ok((s, files)) => {
            let seconds = metrics::summary(s.whole[1..].iter().copied().map(Some));
            entry["status"] = json!("complete");
            entry["images"] = json!(files);
            entry["first_image_seconds"] = json!(s.whole[0]);
            entry["steps_per_second"] = serde_json::to_value(metrics::summary(s.sample[1..].iter().map(|v| Some(STEPS as f64 / v))))?;
            entry["decode_seconds"] = serde_json::to_value(metrics::summary(s.decode.iter().skip(1).copied().map(Some)))?;
            entry["images_per_minute"] = json!(seconds.median.map(|m| (600.0 / m).round() / 10.0));
            entry["seconds_per_image"] = serde_json::to_value(&seconds)?;
            entry["energy"] = match window.and_then(|w| sensors::mean_between(&rows, "soc_power_uw", w.0, w.1).map(|uw| (uw / 1e6, w.1 - w.0))) {
                Some((watts, span)) if watts > 0.0 => json!({"status": "complete", "basis": "package power reported by the chip while the measured images were drawn; not outlet power", "mean_power_w": (watts * 10.0).round() / 10.0, "joules_per_image": (watts * span / plan.images as f64).round()}),
                _ => json!({"status": "untested", "reason": "no package power reading for the measured images"}),
            };
        }
        Err(e) => {
            entry["status"] = json!("failed");
            entry["failure"] = json!(failure_of(&e));
            entry["detail"] = json!(e.to_string());
        }
    }
    Ok(entry)
}

pub struct Block<'a> {
    pub backends: &'a [String],
    pub search: &'a [PathBuf],
    pub rocm_runtime: Option<&'a Path>,
    pub offline: bool,
    pub gpu: &'a str,
    pub out: &'a Path,
    pub plan: Plan,
}

fn clean_device(d: &str) -> String {
    d.chars().take(32).collect()
}

/// From the engine's log so far: seconds of each finished picture, the step the next one is at,
/// and its steps per second. The step is 0 between pictures.
pub fn progress(log: &str) -> (Vec<f64>, u32, f64) {
    let done = stages(log).whole;
    let tail = log.rfind("completed in").map_or(log, |i| &log[i..]);
    let bar = Regex::new(r"(\d+)/(\d+) - +([0-9.]+)(it/s|s/it)").expect("regex");
    match bar.captures_iter(tail).last() {
        Some(c) => {
            let rate: f64 = c[3].parse().unwrap_or(0.0);
            (done, c[1].parse().unwrap_or(0), if &c[4] == "s/it" && rate > 0.0 { 1.0 / rate } else { rate })
        }
        None => (done, 0, 0.0),
    }
}

/// Every checkpoint on every backend, one entry each. A failure is a result, never a fallback.
pub fn run(b: &Block) -> Vec<Value> {
    let mut entries = Vec::new();
    for ck in &CHECKPOINTS {
        for backend in b.backends {
            crate::say!("\n{} on {backend} (image generation)", ck.id);
            let channel = match backend.as_str() {
                "rocm" => "ROCm",
                "vulkan" => "Vulkan",
                other => other,
            };
            crate::ui::cell(entries.len() + 1, CHECKPOINTS.len() * b.backends.len(), ck.id, &format!("stable-diffusion.cpp · {channel}"), &["get ready", "draw"]);
            crate::ui::step("get ready");
            let prepared = (|| -> Result<Value> {
                let build = build(backend)?;
                let exe = engine_binary(&build, b.search, b.offline)?;
                let rocm = engine::rocm_runtime(b.rocm_runtime, b.search);
                let env = engine::runtime_env(&exe, backend, rocm.as_deref())?;
                let device = choose_device(&engine::list_devices(&exe, &env)?, &build.device_prefix)?;
                let file = FileEntry { path: Some(ck.file.into()), name: None, size: ck.size, sha256: ck.sha256.into(), url: None };
                let url = format!("https://huggingface.co/{}/resolve/{}/{}", ck.repo, ck.revision, ck.file);
                let weights = engine::obtain(&file, &url, &engine::home().join("models").join(ck.id).join(ck.file), b.search, b.offline)?;
                crate::ui::engine(vec![(0, clean_device(&device)), (0, format!("{SAMPLER}, guidance {GUIDANCE}")), (0, "fixed seeds, 1 warm-up picture".into())]);
                crate::ui::step("draw");
                measure(&Ctx { exe: &exe, env: &env, device: &device, weights: &weights, logs: &b.out.join("logs"), images: &b.out.join("images") }, &b.plan, b.gpu, backend, ck)
            })();
            let mut entry = prepared.unwrap_or_else(|e| json!({"protocol": PROTOCOL, "status": "failed", "failure": failure_of(&e), "detail": e.to_string()}));
            match entry["status"].as_str() {
                Some("complete") => {
                    crate::ui::result(&format!("{:.1} s each", entry["seconds_per_image"]["median"].as_f64().unwrap_or(f64::NAN)), true);
                    crate::say!("  {:.2} s per image, {:.1} steps/s, first image {:.2} s", entry["seconds_per_image"]["median"].as_f64().unwrap_or(f64::NAN), entry["steps_per_second"]["median"].as_f64().unwrap_or(f64::NAN), entry["first_image_seconds"].as_f64().unwrap_or(f64::NAN))
                }
                _ => {
                    crate::ui::result("failed", false);
                    crate::say!("  failed: {}", entry["detail"].as_str().unwrap_or(""))
                }
            }
            entry["model"] = json!(ck.id);
            entry["model_name"] = json!(ck.name);
            entry["backend"] = json!(backend);
            entries.push(entry);
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_reads_the_picture_and_step_from_a_partial_log() {
        let log = "[I] sampling started: method=euler_a, steps=20\n  |==>  |  1/20 -   1.71it/s\x1b[K  |=====>  | 20/20 -   3.40it/s\n[I] sample completed in 5.88 s\n[I] vae_decode completed in 0.31 s\n[I] DGL execution completed in 6.40 s\n[I] sampling started\n  |==>  |  1/20 -   3.45it/s\x1b[K  |=====>  |  7/20 -   2.00s/it";
        assert_eq!(progress(log), (vec![6.40], 7, 0.5));
        assert_eq!(progress("loading weights"), (vec![], 0, 0.0));
        assert_eq!(progress(&log[..log.rfind("[I] sampling started").unwrap()]), (vec![6.40], 0, 0.0));
    }

    #[test]
    fn reads_stage_times_in_both_units() {
        let log = "[I] sample completed in 6.77 s --- executor.cpp:22\n[I] vae_decode completed in 714.88 ms --- executor.cpp:22\n[I] DGL execution completed in 8.07 s --- x\n[I] encode_prompt completed in 0.04 ms\n[I] sample completed in 6.14 s\n[I] vae_decode completed in 571.10 ms\n[I] DGL execution completed in 6.72 s\n";
        assert_eq!(stages(log), Stages { sample: vec![6.77, 6.14], decode: vec![0.71488, 0.5711], whole: vec![8.07, 6.72] });
    }

    #[test]
    fn picks_the_amd_device_of_the_backend() {
        let listing = "load_backend: loaded CPU backend\nVulkan0\tAMD Radeon 8050S Graphics (RADV STRIX_HALO)\nCPU\tAMD RYZEN AI MAX 390 w/ Radeon 8050S\n";
        assert_eq!(choose_device(listing, "Vulkan").unwrap(), "Vulkan0");
        assert!(choose_device(listing, "ROCm").is_err());
    }

    #[test]
    fn reads_png_dimensions() {
        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        png.extend([0, 0, 2, 0, 0, 0, 1, 0, 8, 2, 0, 0, 0]);
        assert_eq!(png_size(&png), Some((512, 256)));
        assert_eq!(png_size(b"not a png"), None);
    }

    #[test]
    fn unpacks_files_and_keeps_links_inside() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("rb-unzip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let make = |name: &str, link: &str| {
            let path = dir.join(name);
            let mut w = zip::ZipWriter::new(fs::File::create(&path).unwrap());
            let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            w.start_file("bin/tool", opt.unix_permissions(0o755)).unwrap();
            w.write_all(b"run").unwrap();
            w.add_symlink("bin/alias", link, opt).unwrap();
            w.finish().unwrap();
            path
        };
        let good = dir.join("good");
        unzip(&make("good.zip", "tool"), &good).unwrap();
        assert_eq!(fs::read(good.join("bin/alias")).unwrap(), b"run");
        assert!(unzip(&make("bad.zip", "../../etc/passwd"), &dir.join("bad")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
