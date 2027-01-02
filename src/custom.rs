//! Models the user brings: a GGUF file on this machine, or one named on Hugging Face.
//!
//! A spec is a path to a `.gguf` file (the first part of a split model), `hf:<owner>/<repo>:<QUANT>`
//! or `hf:<owner>/<repo>/<file.gguf>`. Registering one makes it a model id like the pinned ones,
//! so it runs through the same code. A result records the file name, size and SHA-256, and the
//! repository when there is one; never the folder it sat in.
//!
//! The only network use is the file list of the named repository and the download of the files
//! picked from it, both through curl like every other download of this tool.

use crate::engine::{self, fail};
use crate::gguf;
use crate::registry::{self, FileEntry, Model, UserModel};
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// A parsed `--model` value.
#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    File(PathBuf),
    /// A repository and the precision to pick from it, e.g. `Q4_K_M`.
    HfQuant { repo: String, quant: String },
    /// A repository and one file in it; for a split model, its first part.
    HfFile { repo: String, file: String },
}

/// One file of a repository, from its file list.
#[derive(Clone, Debug, PartialEq)]
pub struct Remote {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// What the tool knows about a user model, for a screen that lists it before the run.
#[derive(Serialize, Clone, Debug)]
pub struct Described {
    /// The id it runs under, from the file name.
    pub id: String,
    /// `file` or `huggingface`.
    pub source: String,
    pub repo: Option<String>,
    /// File names without folders, first part first.
    pub files: Vec<String>,
    pub size_bytes: u64,
    pub weights_gib: f64,
    pub quantization: Option<String>,
    pub architecture: Option<String>,
    /// `general.name` of the file.
    pub name: Option<String>,
    pub parameters: Option<u64>,
    pub size_label: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    /// `fits`, `tight`, `too large` or `unknown`: the rule of the pinned models.
    pub fit: &'static str,
    /// Whether every part is on this machine already.
    pub staged: bool,
    /// One per file once registered; empty before, because hashing a large file takes minutes.
    pub sha256: Vec<String>,
}

pub fn parse(spec: &str) -> Result<Spec> {
    let spec = spec.trim();
    let Some(rest) = spec.strip_prefix("hf:") else {
        if !spec.to_lowercase().ends_with(".gguf") {
            bail!("{spec}: a model is a .gguf file, hf:<owner>/<repo>:<QUANT> or hf:<owner>/<repo>/<file.gguf>");
        }
        return Ok(Spec::File(PathBuf::from(spec)));
    };
    let safe = |s: &str| !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    let repo_of = |s: &str| -> Result<String> {
        match s.split('/').collect::<Vec<_>>().as_slice() {
            [owner, name] if safe(owner) && safe(name) => Ok(format!("{owner}/{name}")),
            _ => bail!("hf:{rest}: the repository is <owner>/<repo>"),
        }
    };
    if let Some((repo, quant)) = rest.split_once(':') {
        if !safe(quant) {
            bail!("hf:{rest}: after the colon comes a precision such as Q4_K_M");
        }
        return Ok(Spec::HfQuant { repo: repo_of(repo)?, quant: quant.to_string() });
    }
    let pieces: Vec<&str> = rest.split('/').collect();
    if pieces.len() < 3 || !rest.to_lowercase().ends_with(".gguf") || !pieces[2..].iter().all(|p| safe(p)) {
        bail!("hf:{rest}: write hf:<owner>/<repo>:<QUANT> or hf:<owner>/<repo>/<file.gguf>");
    }
    Ok(Spec::HfFile { repo: repo_of(&pieces[..2].join("/"))?, file: pieces[2..].join("/") })
}

/// The id a model runs under: its file name in lower case without `.gguf` and the split suffix,
/// with anything outside `a-z 0-9 . -` turned into `-`. `-own` is added when a pinned model has it.
pub fn id_of(file_name: &str) -> String {
    let id: String = gguf::stem(file_name).to_lowercase().chars().map(|c| if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '-') { c } else { '-' }).collect();
    let id = if id.trim_matches(['-', '.']).is_empty() { "model".to_string() } else { id };
    if registry::models().contains_key(&id) { format!("{id}-own") } else { id }
}

fn base(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// The `.gguf` files of a repository file list. Entries that are not files are left out.
pub fn listing(tree: &Value) -> Vec<Remote> {
    tree.as_array()
        .into_iter()
        .flatten()
        .filter(|e| e["type"] == "file")
        .filter_map(|e| Some(Remote { path: e["path"].as_str()?.to_string(), size: e["lfs"]["size"].as_u64().or(e["size"].as_u64())?, sha256: e["lfs"]["oid"].as_str().filter(|s| s.len() == 64).map(str::to_string) }))
        .filter(|r| r.path.to_lowercase().ends_with(".gguf"))
        .collect()
}

/// Choose the files of one model from a repository: every part, first part first.
pub fn pick(files: &[Remote], spec: &Spec) -> Result<Vec<Remote>> {
    let group = |first: &Remote| -> Vec<Remote> {
        let (dir, stem) = (first.path.rsplit_once('/').map_or("", |x| x.0), gguf::stem(base(&first.path)));
        let split = base(&first.path) != format!("{stem}.gguf");
        let mut all: Vec<Remote> = files.iter().filter(|f| if split { f.path.rsplit_once('/').map_or("", |x| x.0) == dir && gguf::stem(base(&f.path)) == stem && base(&f.path) != format!("{stem}.gguf") } else { f.path == first.path }).cloned().collect();
        all.sort_by(|a, b| a.path.cmp(&b.path));
        all
    };
    let chosen = match spec {
        Spec::File(_) => bail!("a local file is not picked from a repository"),
        Spec::HfFile { file, repo } => {
            let named = files.iter().find(|f| f.path == *file).with_context(|| format!("{repo} has no file {file}"))?;
            if Regex::new(r"-\d{5}-of-\d{5}\.gguf$").expect("static pattern").is_match(file) && !file.contains("-00001-of-") {
                bail!("{}: give the first part of a split model", base(file));
            }
            group(named)
        }
        Spec::HfQuant { quant, repo } => {
            let wanted = Regex::new(&format!(r"(?i)(^|[-._]){}([-._]|$)", regex::escape(quant)))?;
            // Projector files for images carry a precision too; they are not the model.
            let hits: Vec<&Remote> = files.iter().filter(|f| wanted.is_match(base(&f.path)) && !base(&f.path).to_lowercase().contains("mmproj")).collect();
            let mut models: Vec<Vec<Remote>> = Vec::new();
            for h in hits {
                if !models.iter().any(|m| m.contains(h)) {
                    models.push(group(h));
                }
            }
            // `Q4_K_M` also matches `UD-Q4_K_M`; the plain one is what was asked for.
            if models.len() > 1 {
                let exact: Vec<Vec<Remote>> = models.iter().filter(|m| gguf::quant_from_name(base(&m[0].path)).is_some_and(|q| q.eq_ignore_ascii_case(quant))).cloned().collect();
                if exact.len() == 1 {
                    models = exact;
                }
            }
            match models.len() {
                1 => models.remove(0),
                0 => bail!("{repo} has no .gguf file with {quant} in its name; it has: {}", files.iter().map(|f| base(&f.path)).take(12).collect::<Vec<_>>().join(", ")),
                _ => bail!("{repo} has several {quant} models; name the file, hf:{repo}/<file.gguf>: {}", models.iter().map(|m| m[0].path.as_str()).collect::<Vec<_>>().join(", ")),
            }
        }
    };
    let name = base(&chosen[0].path);
    if let Some(c) = Regex::new(r"-(\d{5})-of-(\d{5})\.gguf$").expect("static pattern").captures(name) {
        if &c[1] != "00001" || chosen.len() != c[2].parse::<usize>()? {
            bail!("{name}: give the first part of a split model, and the repository must hold every part");
        }
    }
    Ok(chosen)
}

/// The token for private or gated repositories, when the user set one. Never printed.
/// `HF_TOKEN`, for huggingface.co only: a mirror set with `HF_ENDPOINT` never gets it.
fn token() -> Option<String> {
    engine::hf_bearer(std::env::var("HF_TOKEN").ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()))
}

/// The file list of a repository on Hugging Face.
fn remote_listing(repo: &str) -> Result<Vec<Remote>> {
    let (mut c, config) = engine::curl(token().as_deref())?;
    c.args(["--max-time", "30", &format!("{}/api/models/{repo}/tree/main?recursive=true", engine::hf_base())]).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    let out = engine::spawn_curl(c, config)?.wait_with_output()?;
    if !out.status.success() {
        // curl's own message names the address and the HTTP status; it never holds the token.
        return fail("untested", format!("cannot list {repo} on Hugging Face ({}); for a private or gated repository set HF_TOKEN{}", String::from_utf8_lossy(&out.stderr).trim(), if engine::hf_base().contains("//huggingface.co") { "" } else { " and leave HF_ENDPOINT unset, since a mirror gets no token" }));
    }
    let tree: Value = serde_json::from_slice(&out.stdout).with_context(|| format!("the file list of {repo} is not JSON"))?;
    Ok(listing(&tree))
}

/// Where the files of a repository are kept on this machine.
fn hf_folder(repo: &str) -> PathBuf {
    engine::home().join("models").join("hf").join(repo.replace('/', "--"))
}

/// Parts of a model already in `folder` that answer `spec`, without asking the network.
fn local_pick(folder: &Path, spec: &Spec) -> Option<PathBuf> {
    let files: Vec<Remote> = fs::read_dir(folder).ok()?.flatten().filter_map(|e| Some(Remote { path: e.file_name().to_string_lossy().to_string(), size: e.metadata().ok()?.len(), sha256: None })).filter(|r| r.path.to_lowercase().ends_with(".gguf")).collect();
    let spec = match spec {
        Spec::HfFile { repo, file } => Spec::HfFile { repo: repo.clone(), file: base(file).to_string() },
        other => other.clone(),
    };
    pick(&files, &spec).ok().map(|chosen| folder.join(&chosen[0].path))
}

/// Where a model's parts are, or would come from.
struct Located {
    source: &'static str,
    repo: Option<String>,
    /// Parts on this machine, first part first. Empty when they still have to be downloaded.
    paths: Vec<PathBuf>,
    /// The repository's entries for the parts, when the list was fetched.
    remote: Vec<Remote>,
}

fn locate(spec: &Spec, offline: bool) -> Result<Located> {
    let repo = match spec {
        Spec::File(path) => {
            if !path.is_file() {
                bail!("{}: no such file", path.display());
            }
            return Ok(Located { source: "file", repo: None, paths: gguf::parts(path)?.0, remote: Vec::new() });
        }
        Spec::HfQuant { repo, .. } | Spec::HfFile { repo, .. } => repo.clone(),
    };
    let folder = hf_folder(&repo);
    // Complete copies are used as they are, so a second run asks the network nothing.
    if let Some(paths) = local_pick(&folder, spec).and_then(|first| gguf::parts(&first).ok()) {
        return Ok(Located { source: "huggingface", repo: Some(repo), paths: paths.0, remote: Vec::new() });
    }
    if offline {
        return fail("untested", format!("{repo} is not downloaded yet and --offline is set; run once without --offline, or give the .gguf file"));
    }
    let remote = pick(&remote_listing(&repo)?, spec)?;
    Ok(Located { source: "huggingface", repo: Some(repo), paths: Vec::new(), remote })
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

fn described(l: &Located, vram_gib: Option<f64>) -> Result<Described> {
    let staged = !l.paths.is_empty();
    let files: Vec<String> = if staged { l.paths.iter().map(|p| name_of(p)).collect() } else { l.remote.iter().map(|r| base(&r.path).to_string()).collect() };
    let size_bytes: u64 = if staged { l.paths.iter().filter_map(|p| fs::metadata(p).ok()).map(|m| m.len()).sum() } else { l.remote.iter().map(|r| r.size).sum() };
    // The header is on this machine only once the first part is.
    let info = if staged { gguf::read(&l.paths[0])? } else { gguf::Info::default() };
    let weights_gib = size_bytes as f64 / (1u64 << 30) as f64;
    Ok(Described {
        id: id_of(&files[0]),
        source: l.source.into(),
        repo: l.repo.clone(),
        quantization: info.quantization.clone().or_else(|| gguf::quant_from_name(&files[0])),
        files,
        size_bytes,
        weights_gib,
        architecture: info.architecture,
        name: info.name,
        parameters: info.parameter_count,
        size_label: info.size_label,
        context_length: info.context_length,
        block_count: info.block_count,
        fit: registry::fit(weights_gib, vram_gib),
        staged,
        sha256: Vec::new(),
    })
}

/// Describe a model without downloading or hashing it. For a repository that is not on this
/// machine yet this asks Hugging Face for its file list, and the header facts stay empty.
#[allow(dead_code)] // for the screen that lists models before a run
pub fn describe(spec: &str, offline: bool, vram_gib: Option<f64>) -> Result<Described> {
    described(&locate(&parse(spec)?, offline)?, vram_gib)
}

/// Make a user model runnable: download what is missing, checksum every part once, and register
/// it so `registry::model(id)` and everything behind it know it. Returns what was registered.
pub fn register(spec: &str, offline: bool, vram_gib: Option<f64>) -> Result<Described> {
    let mut located = locate(&parse(spec)?, offline)?;
    if located.paths.is_empty() {
        let repo = located.repo.clone().unwrap_or_default();
        let folder = hf_folder(&repo);
        for r in &located.remote {
            let Some(sha) = r.sha256.clone() else {
                return fail("untested", format!("{}: the repository lists no checksum for this file, so a download could not be verified", base(&r.path)));
            };
            let entry = FileEntry { path: Some(base(&r.path).to_string()), name: None, size: r.size, sha256: sha, url: None };
            located.paths.push(engine::obtain_with(&entry, &engine::hf_url(&repo, "main", &r.path), &folder.join(base(&r.path)), &[], offline, token().as_deref())?);
        }
    }
    let mut d = described(&located, vram_gib)?;
    for p in &located.paths {
        d.sha256.push(engine::sha256_file(p)?);
    }
    if d.fit == "too large" {
        crate::say!("{}: {:.1} GiB of weights is more than the graphics memory; it will be tried anyway", d.id, d.weights_gib);
    }
    registry::register_model(&d.id, model_of(&d, &located));
    Ok(d)
}

/// The registry entry of a described model.
fn model_of(d: &Described, l: &Located) -> Model {
    let files: Vec<FileEntry> = l.paths.iter().zip(&d.sha256).map(|(p, sha)| FileEntry { path: Some(name_of(p)), name: None, size: fs::metadata(p).map(|m| m.len()).unwrap_or(0), sha256: sha.clone(), url: None }).collect();
    let info = json!({
        "source": d.source, "repo": d.repo, "files": d.files, "size_bytes": d.size_bytes, "sha256": d.sha256,
        "architecture": d.architecture, "name": d.name, "parameters": d.parameters, "size_label": d.size_label,
        "context_length": d.context_length, "block_count": d.block_count,
    });
    Model {
        role: "user model".into(),
        repo: d.repo.clone().unwrap_or_default(),
        // A file has no revision; a repository is read at its main branch, and the checksums say which files.
        revision: if d.repo.is_some() { "main".into() } else { "local".into() },
        quantization: d.quantization.clone().unwrap_or_else(|| "unknown".into()),
        family: None,
        files,
        draft: None,
        embedding: None,
        user: Some(UserModel { source: d.source.clone(), first: l.paths[0].clone(), info }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::{folder, sample};

    #[test]
    fn specs_are_parsed_and_bad_ones_explained() {
        assert_eq!(parse("/models/a.gguf").unwrap(), Spec::File(PathBuf::from("/models/a.gguf")));
        assert_eq!(parse("hf:unsloth/Qwen3-8B-GGUF:q4_k_m").unwrap(), Spec::HfQuant { repo: "unsloth/Qwen3-8B-GGUF".into(), quant: "q4_k_m".into() });
        assert_eq!(parse("hf:a/b/sub/m-00001-of-00002.gguf").unwrap(), Spec::HfFile { repo: "a/b".into(), file: "sub/m-00001-of-00002.gguf".into() });
        for bad in ["model.bin", "hf:only-owner:Q4_K_M", "hf:a/b", "hf:a/b/readme.md", "hf:a/b/../x.gguf", "hf:a/b:Q4 K", "hf:a/b c:Q8_0", "hf:a/b?x=1/f.gguf"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ids_come_from_the_file_name() {
        assert_eq!(id_of("Qwen3-8B_UD-Q4_K_M.gguf"), "qwen3-8b-ud-q4-k-m");
        assert_eq!(id_of("My Model (v2).Q8_0-00001-of-00003.gguf"), "my-model--v2-.q8-0");
        assert_eq!(id_of("qwen3-8b-q4.gguf"), "qwen3-8b-q4-own", "a pinned id is never taken over");
        assert_eq!(id_of("模型.gguf"), "model");
    }

    fn tree() -> Value {
        let lfs = |path: &str, size: u64, oid: char| json!({"type": "file", "path": path, "size": 135, "lfs": {"oid": oid.to_string().repeat(64), "size": size}});
        json!([
            {"type": "directory", "path": "sub"},
            {"type": "file", "path": "README.md", "size": 900},
            lfs("M-Q4_K_M.gguf", 4000, 'a'),
            lfs("M-UD-Q4_K_M.gguf", 4100, 'b'),
            lfs("mmproj-M-Q8_0.gguf", 300, 'c'),
            lfs("sub/M-Q8_0-00002-of-00002.gguf", 5000, 'd'),
            lfs("sub/M-Q8_0-00001-of-00002.gguf", 6000, 'e'),
            lfs("M-IQ4_XS-00001-of-00002.gguf", 100, 'f'),
        ])
    }

    #[test]
    fn files_are_picked_by_precision_or_by_name() {
        let files = listing(&tree());
        assert_eq!(files.len(), 6);
        assert_eq!((files[0].size, files[0].sha256.as_deref()), (4000, Some("a".repeat(64).as_str())));
        let quant = |q: &str| pick(&files, &Spec::HfQuant { repo: "o/r".into(), quant: q.into() });
        // Case does not matter, the plain name wins over the prefixed one, and both can be asked for.
        assert_eq!(quant("q4_k_m").unwrap()[0].path, "M-Q4_K_M.gguf");
        assert_eq!(quant("UD-Q4_K_M").unwrap()[0].path, "M-UD-Q4_K_M.gguf");
        // Split models come whole and in order; the image projector is not the model.
        let q8: Vec<String> = quant("Q8_0").unwrap().into_iter().map(|r| r.path).collect();
        assert_eq!(q8, ["sub/M-Q8_0-00001-of-00002.gguf", "sub/M-Q8_0-00002-of-00002.gguf"]);
        assert!(quant("Q6_K").unwrap_err().to_string().contains("no .gguf file with Q6_K"));
        assert!(quant("IQ4_XS").unwrap_err().to_string().contains("every part"));
        let file = |f: &str| pick(&files, &Spec::HfFile { repo: "o/r".into(), file: f.into() });
        assert_eq!(file("sub/M-Q8_0-00001-of-00002.gguf").unwrap().len(), 2);
        assert!(file("sub/M-Q8_0-00002-of-00002.gguf").unwrap_err().to_string().contains("first part"));
        assert!(file("nope.gguf").unwrap_err().to_string().contains("no file nope.gguf"));
    }

    #[test]
    fn a_local_file_becomes_a_model_like_the_pinned_ones() {
        let dir = folder("custom-file");
        let path = dir.join("Custom-Test_1B-Q5_K_M.gguf");
        fs::write(&path, sample(17)).unwrap();
        let spec = path.display().to_string();
        let before = describe(&spec, true, Some(8.0)).unwrap();
        assert_eq!((before.id.as_str(), before.source.as_str(), before.staged, before.sha256.len()), ("custom-test-1b-q5-k-m", "file", true, 0));
        assert!(registry::model("custom-test-1b-q5-k-m").is_err(), "describing registers nothing");

        let d = register(&spec, true, Some(8.0)).unwrap();
        assert_eq!((d.quantization.as_deref(), d.architecture.as_deref(), d.parameters, d.context_length, d.fit), (Some("Q5_K_M"), Some("tiny"), Some(1_000_000_000), Some(8192), "fits"));
        assert_eq!((d.size_bytes, d.sha256.len(), d.sha256[0].len()), (fs::metadata(&path).unwrap().len(), 1, 64));
        let m = registry::model(&d.id).unwrap();
        assert!(!m.is_embedding() && m.files[0].sha256 == d.sha256[0] && m.files[0].size == d.size_bytes);
        // The run path finds the weights without a download, offline included.
        assert_eq!(engine::model_files(&d.id, &m, &[], true).unwrap(), path);
        // What is stored with a cell and what makes its digest: names and checksums, no folder.
        let id = registry::identity("gpu", "vulkan", &d.id, &registry::ServerParams::default()).unwrap();
        let stored = format!("{}{}{}", crate::quant::describe(&d.id), serde_json::to_string(&id).unwrap(), serde_json::to_string(&d).unwrap());
        assert!(stored.contains("Custom-Test_1B-Q5_K_M.gguf") && stored.contains(&d.sha256[0]) && !stored.contains(&dir.display().to_string()) && !stored.contains("amd-ai-bench-test"), "{stored}");
        assert_eq!(crate::quant::describe(&d.id)["source"], "file");

        // Another file under the same name is another digest.
        let mut other = sample(17);
        other.extend([1u8; 8]);
        let second = dir.join("again");
        fs::create_dir_all(&second).unwrap();
        fs::write(second.join("Custom-Test_1B-Q5_K_M.gguf"), other).unwrap();
        let first_digest = registry::digest(&id);
        register(&second.join("Custom-Test_1B-Q5_K_M.gguf").display().to_string(), true, None).unwrap();
        assert_ne!(first_digest, registry::digest(&registry::identity("gpu", "vulkan", &d.id, &registry::ServerParams::default()).unwrap()));

        assert!(register(&dir.join("missing.gguf").display().to_string(), true, None).unwrap_err().to_string().contains("no such file"));
        fs::write(dir.join("broken.gguf"), b"nope, not a model").unwrap();
        assert!(format!("{:#}", register(&dir.join("broken.gguf").display().to_string(), true, None).unwrap_err()).contains("not a GGUF file"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_repository_is_used_from_disk_and_never_fetched_offline() {
        // A repository name nobody has, so the user's own folder is not touched or read by mistake.
        let repo = format!("amd-ai-bench-test/none-{}", std::process::id());
        let e = register(&format!("hf:{repo}:Q4_K_M"), true, None).unwrap_err();
        assert!(e.to_string().contains("--offline is set") && e.downcast_ref::<engine::Fail>().is_some());
        let dir = folder("custom-hf");
        fs::write(dir.join("M-Q4_K_M.gguf"), sample(15)).unwrap();
        fs::write(dir.join("M-Q8_0-00001-of-00002.gguf"), sample(7)).unwrap();
        let q = |q: &str| local_pick(&dir, &Spec::HfQuant { repo: repo.clone(), quant: q.into() });
        assert_eq!(q("q4_k_m"), Some(dir.join("M-Q4_K_M.gguf")));
        // A split model with a part missing is not a complete copy.
        assert_eq!(q("Q8_0"), None);
        assert_eq!(local_pick(&dir, &Spec::HfFile { repo: repo.clone(), file: "sub/M-Q4_K_M.gguf".into() }), Some(dir.join("M-Q4_K_M.gguf")));
        fs::remove_dir_all(dir).unwrap();
    }
}
