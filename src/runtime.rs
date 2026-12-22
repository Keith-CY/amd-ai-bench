//! Fetch a pinned ROCm user-space distribution when none is on the machine.
//!
//! The ROCm build of llama.cpp needs AMD's user-space libraries next to it. They are published
//! per GPU family as one tarball. This module picks the entry for the GPU in the probe, obtains
//! the tarball like every other pinned file (size and SHA-256 checked, `--offline` respected,
//! download by the system `curl`), and unpacks it under the tool's own folder. Nothing is
//! installed system-wide and no kernel driver is touched.

use crate::engine::{self, fail};
use crate::registry::FileEntry;
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Deserialize, Clone, Debug)]
pub struct Runtime {
    pub kind: String,
    /// Compute target the libraries were built for, e.g. `gfx1151`.
    pub gpu_family: String,
    pub version: String,
    /// Folder name under the tool's home. Starts with `runtime-` so later runs find it.
    pub folder: String,
    pub name: String,
    pub size: u64,
    pub sha256: String,
    pub url: String,
    /// Free space needed for the archive and its extracted tree.
    #[serde(default)]
    pub needs_free_bytes: u64,
}

#[derive(Deserialize)]
struct Runtimes {
    runtimes: Vec<Runtime>,
}

pub fn runtimes() -> Vec<Runtime> {
    let doc: Runtimes = serde_json::from_str(include_str!("../localbench/runtimes.json")).expect("runtimes.json");
    doc.runtimes
}

/// Compute target of the first GPU the kernel exposes for compute, e.g. 110501 → `gfx1151`.
pub fn gpu_family(probe: &Value) -> Option<String> {
    probe["kfd_nodes"][0]["gfx_target_version"].as_i64().filter(|v| *v > 0).map(|v| format!("gfx{}{}{:x}", v / 10000, v / 100 % 100, v % 100))
}

fn free_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs fills a plain struct that we own; the path is a valid C string.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
}

/// The shallowest folder under `root` that holds `lib/libamdhip64.so*`.
fn dist_root(root: &Path) -> Option<PathBuf> {
    let mut level = vec![root.to_path_buf()];
    for _ in 0..4 {
        let mut next = Vec::new();
        for dir in &level {
            let has = fs::read_dir(dir.join("lib")).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("libamdhip64.so"));
            if has {
                return Some(dir.clone());
            }
            next.extend(fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.file_type().is_ok_and(|k| k.is_dir())).map(|e| e.path()));
        }
        next.sort();
        level = next;
    }
    None
}

/// Install one registry entry under `home` and return the extracted distribution.
pub fn install(rt: &Runtime, home: &Path, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    if !rt.folder.starts_with("runtime-") || rt.folder.contains(['/', '\\']) || rt.sha256.len() != 64 {
        return fail("untested", format!("the registry entry for {} is malformed", rt.name));
    }
    let target = home.join(&rt.folder);
    let stamp = target.join(".complete");
    if fs::read_to_string(&stamp).is_ok_and(|s| s.trim() == rt.sha256) && target.join("lib").is_dir() {
        return Ok(target);
    }
    if target.exists() {
        return fail("untested", format!("{} exists but is not a complete ROCm {} install; remove it or pass --rocm-runtime DIR", target.display(), rt.version));
    }
    let entry = FileEntry { path: None, name: Some(rt.name.clone()), size: rt.size, sha256: rt.sha256.clone(), url: Some(rt.url.clone()) };
    let staged = search.iter().any(|s| s.join(&rt.name).is_file()) || home.join("downloads").join(&rt.name).is_file();
    fs::create_dir_all(home)?;
    if !offline {
        let wanted = if staged { rt.needs_free_bytes.saturating_sub(rt.size) } else { rt.needs_free_bytes };
        if free_bytes(home).is_some_and(|free| free < wanted) {
            return fail("untested", format!("not enough free space under {} for ROCm {} ({:.0} GB needed)", home.display(), rt.version, wanted as f64 / 1e9));
        }
        if !staged {
            crate::say!("No ROCm runtime found. Fetching AMD ROCm {} for {} into {}", rt.version, rt.gpu_family, target.display());
        }
    }
    let archive = engine::obtain(&entry, &rt.url, &home.join("downloads").join(&rt.name), search, offline)?;
    let stage = home.join(format!(".{}.part", rt.folder));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage)?;
    let done = (|| -> Result<PathBuf> {
        let ok = Command::new("tar").arg("-xf").arg(&archive).arg("-C").arg(&stage).arg("--no-same-owner").status().context("tar is required to unpack the ROCm runtime")?.success();
        if !ok {
            return fail("untested", format!("could not extract {}", archive.display()));
        }
        let Some(root) = dist_root(&stage) else {
            return fail("untested", format!("{} holds no ROCm runtime (lib/libamdhip64.so is missing)", rt.name));
        };
        fs::write(root.join(".complete"), &rt.sha256)?;
        fs::rename(&root, &target)?;
        Ok(target.clone())
    })();
    let _ = fs::remove_dir_all(&stage);
    done
}

/// A ROCm distribution for the GPU in `probe`: installed earlier, staged in a search folder, or
/// downloaded now. Fails with a named reason when the GPU family has no pinned runtime.
pub fn fetch_rocm(probe: &Value, search: &[PathBuf], offline: bool) -> Result<PathBuf> {
    let Some(family) = gpu_family(probe) else {
        return fail("unsupported", "no ROCm runtime found and the GPU's compute target is unknown (no /sys/class/kfd node); pass --rocm-runtime DIR");
    };
    match runtimes().into_iter().find(|r| r.kind == "rocm" && r.gpu_family == family) {
        Some(rt) => install(&rt, &engine::home(), search, offline),
        None => fail("unsupported", format!("no ROCm runtime found and none is pinned for {family}; pass --rocm-runtime DIR")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Private home for these tests, so nothing is written to the user's own folder.
    fn scratch(name: &str) -> PathBuf {
        static HOME: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        let home = HOME.get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("amd-ai-bench-test-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            std::env::set_var("AMD_AI_BENCH_HOME", &dir);
            dir
        });
        let dir = home.join(name);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A tiny tarball laid out like a distribution, nested one folder deep, and its entry.
    fn archive(dir: &Path, with_library: bool) -> Runtime {
        let tree = dir.join("tree/dist/lib");
        fs::create_dir_all(&tree).unwrap();
        fs::write(tree.join(if with_library { "libamdhip64.so.7" } else { "libother.so" }), b"not a real library").unwrap();
        let name = "fake-dist.tar.gz";
        assert!(Command::new("tar").arg("-czf").arg(dir.join(name)).arg("-C").arg(dir.join("tree")).arg("dist").status().unwrap().success());
        let path = dir.join(name);
        Runtime { kind: "rocm".into(), gpu_family: "gfx1151".into(), version: "0.0.0".into(), folder: "runtime-0.0.0-test".into(), name: name.into(), size: fs::metadata(&path).unwrap().len(), sha256: engine::sha256_file(&path).unwrap(), url: "http://127.0.0.1:1/never-fetched".into(), needs_free_bytes: 0 }
    }

    #[test]
    fn registry_is_pinned() {
        for r in runtimes() {
            assert_eq!(r.sha256.len(), 64, "{}", r.name);
            assert!(r.size > 0 && r.url.starts_with("https://") && r.url.ends_with(&r.name) && r.folder.starts_with("runtime-"));
        }
        assert_eq!(gpu_family(&json!({"kfd_nodes": [{"gfx_target_version": 110501}]})).as_deref(), Some("gfx1151"));
        assert_eq!(gpu_family(&json!({"kfd_nodes": []})), None);
    }

    #[test]
    fn staged_archive_is_verified_and_extracted_once() {
        let dir = scratch("install");
        let rt = archive(&dir, true);
        let home = dir.join("home");
        // Offline works because the archive is staged in a search folder.
        let root = install(&rt, &home, &[dir.clone()], true).unwrap();
        assert_eq!(root, home.join("runtime-0.0.0-test"));
        assert!(root.join("lib/libamdhip64.so.7").is_file() && !home.join(".runtime-0.0.0-test.part").exists());
        // The existing lookup finds what was installed, and a second call does not need the archive.
        assert_eq!(engine::rocm_runtime(None, &[home.join("anything")]), Some(root.clone()));
        fs::remove_file(dir.join(&rt.name)).unwrap();
        assert_eq!(install(&rt, &home, &[], true).unwrap(), root);
    }

    #[test]
    fn nothing_unverified_is_installed() {
        let dir = scratch("refuse");
        let rt = archive(&dir, true);
        let home = dir.join("home");
        let kind = |r: Result<PathBuf>| r.unwrap_err().downcast_ref::<engine::Fail>().map(|f| (f.kind, f.detail.clone())).unwrap();
        // Not staged and offline: a named failure, no download attempt.
        let (k, detail) = kind(install(&rt, &home, &[], true));
        assert!(k == "untested" && detail.contains("--offline"), "{detail}");
        // Same size, wrong content.
        let wrong = Runtime { sha256: "0".repeat(64), ..rt.clone() };
        assert!(kind(install(&wrong, &home, &[dir.clone()], true)).1.contains("SHA-256 mismatch"));
        assert!(!home.join(&rt.folder).exists());
        // A verified archive without the HIP library is not a runtime.
        let other = scratch("refuse-empty");
        let hollow = archive(&other, false);
        assert!(kind(install(&hollow, &home, &[other.clone()], true)).1.contains("libamdhip64"));
        assert!(!home.join(&hollow.folder).exists() && !home.join(".runtime-0.0.0-test.part").exists());
        // A folder of that name that this tool did not finish is left alone.
        fs::create_dir_all(home.join(&rt.folder)).unwrap();
        assert!(kind(install(&rt, &home, &[dir.clone()], true)).1.contains("not a complete"));
        // Unknown GPU families are named, not guessed.
        let (k, detail) = kind(fetch_rocm(&json!({"kfd_nodes": [{"gfx_target_version": 90999}]}), &[], true));
        assert!(k == "unsupported" && detail.contains("none is pinned for gfx"), "{detail}");
        assert_eq!(kind(fetch_rocm(&json!({}), &[], true)).0, "unsupported");
    }
}
