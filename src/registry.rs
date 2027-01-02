//! Pinned engines and models, compiled into the binary, and the identity of a benchmark cell.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The engine release new runs use. `engines.json` keeps every release that was ever pinned, so
/// the arena can still check the results measured with it; an entry is never removed.
pub const ENGINE: &str = "llama.cpp-b13304";

#[derive(Deserialize, Clone, Debug)]
pub struct FileEntry {
    pub path: Option<String>,
    pub name: Option<String>,
    pub size: u64,
    pub sha256: String,
    pub url: Option<String>,
}

impl FileEntry {
    pub fn label(&self) -> &str {
        self.path.as_deref().or(self.name.as_deref()).unwrap_or("?")
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Build {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    pub url: String,
    pub device_prefix: String,
    #[serde(default)]
    pub runtime_archives: Vec<FileEntry>,
}

impl Build {
    pub fn archive(&self) -> FileEntry {
        FileEntry { path: None, name: Some(self.name.clone()), size: self.size, sha256: self.sha256.clone(), url: Some(self.url.clone()) }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Engine {
    pub source_tag: String,
    pub server: String,
    pub builds: BTreeMap<String, Build>,
}

#[derive(Deserialize)]
struct Engines {
    engines: BTreeMap<String, Engine>,
}

/// What an embedding model produces and accepts. Read from the GGUF header of the pinned file.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
pub struct EmbeddingSpec {
    pub dimension: usize,
    /// Training context of the model.
    pub context_tokens: u64,
    /// Longest input the benchmark sends. At most `context_tokens`.
    pub max_input_tokens: u64,
    pub pooling: String,
    /// Task prefix the model card asks for in front of every text. May be empty.
    #[serde(default)]
    pub prefix: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Model {
    pub role: String,
    pub repo: String,
    pub revision: String,
    pub quantization: String,
    /// Shared by entries that are the same model at different precisions.
    #[serde(default)]
    pub family: Option<String>,
    pub files: Vec<FileEntry>,
    /// Draft model for speculative decoding. Read once that mode is wired in.
    #[allow(dead_code)]
    pub draft: Option<FileEntry>,
    /// Present on embedding models only. The chat paths never run these.
    pub embedding: Option<EmbeddingSpec>,
    /// Set on a model the user brought; never on a pinned one.
    #[serde(skip)]
    pub user: Option<UserModel>,
}

/// A model the user gave with `--model`: where it came from and where its first part is.
#[derive(Clone, Debug)]
pub struct UserModel {
    /// `file` or `huggingface`.
    pub source: String,
    /// First part on this machine. Never written to a result.
    pub first: PathBuf,
    /// What is stored with the cell: file names, size, checksums and header facts. No folders.
    pub info: serde_json::Value,
}

/// A llama.cpp build the user gave with `--engine-dir`. The folder is never written to a result.
#[derive(Serialize, Clone, Debug)]
pub struct UserEngine {
    /// Backend id of its cells, e.g. `llamacpp-b13990-vulkan`.
    pub backend: String,
    /// How it reaches the hardware: rocm, vulkan or cpu.
    pub channel: String,
    /// What `llama-server --version` printed, e.g. `13990 (a1b2c3d)`.
    pub version: String,
    pub build: Option<u64>,
    pub commit: Option<String>,
    pub server_sha256: String,
    /// Whether `llama-bench` sits beside the server.
    pub has_bench: bool,
    #[serde(skip)]
    pub exe: PathBuf,
}

static USER_MODELS: Mutex<BTreeMap<String, Model>> = Mutex::new(BTreeMap::new());
static USER_ENGINE: Mutex<Option<UserEngine>> = Mutex::new(None);

/// Make a user model known under `id` for the rest of this process.
pub fn register_model(id: &str, model: Model) {
    USER_MODELS.lock().unwrap().insert(id.to_string(), model);
}

/// Use this build for the backend it names, for the rest of this process.
pub fn set_user_engine(engine: UserEngine) {
    *USER_ENGINE.lock().unwrap() = Some(engine);
}

/// The user's build, when `backend` is its backend id.
pub fn user_engine(backend: &str) -> Option<UserEngine> {
    USER_ENGINE.lock().unwrap().clone().filter(|e| e.backend == backend)
}

/// Whether weights of this size fit the graphics memory: the same rule for pinned and user models.
pub fn fit(weights_gib: f64, vram_gib: Option<f64>) -> &'static str {
    match vram_gib {
        Some(v) if weights_gib > v => "too large",
        Some(v) if weights_gib > 0.8 * v => "tight",
        Some(_) => "fits",
        None => "unknown",
    }
}

/// One row of the pinned model list.
#[derive(Serialize, Clone, Debug)]
pub struct Listed {
    pub id: String,
    pub role: String,
    pub quantization: String,
    pub family: Option<String>,
    pub weights_gib: f64,
    pub fit: &'static str,
}

/// The pinned models with their size and whether each fits `vram_gib` of graphics memory.
pub fn listing(vram_gib: Option<f64>) -> Vec<Listed> {
    models().into_iter().map(|(id, m)| Listed { id, role: m.role.clone(), quantization: m.quantization.clone(), family: m.family.clone(), weights_gib: m.weights_gib(), fit: fit(m.weights_gib(), vram_gib) }).collect()
}

impl Model {
    pub fn is_embedding(&self) -> bool {
        self.role == "embedding"
    }

    pub fn weights_gib(&self) -> f64 {
        self.files.iter().map(|f| f.size).sum::<u64>() as f64 / (1u64 << 30) as f64
    }
}

#[derive(Deserialize)]
struct Models {
    models: BTreeMap<String, Model>,
}

pub fn engine() -> Engine {
    engines().remove(ENGINE).expect("the pinned engine is in engines.json")
}

fn engines() -> BTreeMap<String, Engine> {
    let doc: Engines = serde_json::from_str(include_str!("../registry/engines.json")).expect("engines.json");
    doc.engines
}

/// A release that was pinned at some time, by the tag results name it with (`b13304`).
pub fn engine_tagged(tag: &str) -> Option<Engine> {
    engines().into_values().find(|e| e.source_tag == tag)
}

pub fn models() -> BTreeMap<String, Model> {
    let doc: Models = serde_json::from_str(include_str!("../registry/models.json")).expect("models.json");
    doc.models
}

/// A pinned model, or one the user registered in this process.
pub fn model(id: &str) -> Result<Model> {
    models().remove(id).or_else(|| USER_MODELS.lock().unwrap().get(id).cloned()).with_context(|| format!("unknown model {id}"))
}

/// Resolve aliases in a `--models` list. `quant` stands for every model that belongs to a
/// family, i.e. the precision pairs. Order is kept and repeats are dropped.
pub fn expand_models(ids: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for id in ids {
        let expanded = if id == "quant" { models().into_iter().filter(|(_, m)| m.family.is_some()).map(|(k, _)| k).collect() } else { vec![id.clone()] };
        for e in expanded {
            if !out.contains(&e) {
                out.push(e);
            }
        }
    }
    out
}

/// Server switches of the fixed-configuration baseline. Any change alters the cell digest.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ServerParams {
    pub slots: u32,
    pub slot_context: u32,
    pub gpu_layers: u32,
    pub batch: u32,
    pub ubatch: u32,
    pub flash_attention: String,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub speculation: String,
    pub prompt_cache: bool,
    pub context_shift: bool,
    /// Pass `--jinja` explicitly, for requests that carry tools. Left out of the identity when
    /// off, so the digests of cells that never set it are unchanged.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub jinja: bool,
    /// Tensors whose name matches this pattern go to the GPU device, by llama-server's
    /// `--override-tensor`. Left out of the identity when unset, like `jinja`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensors_on_gpu: Option<String>,
    /// The file that drafts tokens for the model when `speculation` is not `none`, by name,
    /// size and SHA-256. Left out of the identity when unset, like `jinja`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<Draft>,
}

/// A drafting file given to the server: what is recorded of it, and where it is, which is not.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Draft {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    #[serde(skip)]
    pub path: PathBuf,
}

impl Default for ServerParams {
    fn default() -> Self {
        Self {
            slots: 1,
            slot_context: 18432,
            gpu_layers: 999,
            batch: 2048,
            ubatch: 512,
            flash_attention: "on".into(),
            kv_type_k: "f16".into(),
            kv_type_v: "f16".into(),
            speculation: "none".into(),
            prompt_cache: false,
            context_shift: false,
            jinja: false,
            tensors_on_gpu: None,
            draft: None,
        }
    }
}

pub const TEMPERATURE: f64 = 0.0;
pub const SEED: u64 = 8050;
pub const THREADS: u32 = 8;

/// llama-server arguments for one cell. Flags verified against b13304.
pub fn server_args(model: &Path, device: &str, port: u16, p: &ServerParams) -> Result<Vec<String>> {
    if p.speculation != "none" && p.draft.is_none() {
        bail!("speculative decoding needs a drafting file");
    }
    let mut a: Vec<String> = vec!["-m".into(), model.display().to_string()];
    let pairs = [
        ("-dev", device.to_string()),
        ("-ngl", p.gpu_layers.to_string()),
        ("-np", p.slots.to_string()),
        ("-c", (p.slot_context * p.slots).to_string()),
        ("-t", THREADS.to_string()),
        ("-b", p.batch.to_string()),
        ("-ub", p.ubatch.to_string()),
        ("-fa", p.flash_attention.clone()),
        ("-ctk", p.kv_type_k.clone()),
        ("-ctv", p.kv_type_v.clone()),
        ("--spec-type", p.speculation.clone()),
        ("--fit", "off".into()),
        ("--verbosity", "4".into()),
        ("--log-colors", "off".into()),
        ("--host", "127.0.0.1".into()),
        ("--port", port.to_string()),
    ];
    for (k, v) in pairs {
        a.push(k.into());
        a.push(v);
    }
    if let Some(d) = &p.draft {
        // The drafting head on the same device as the model, all of it.
        a.extend(["--spec-draft-model".to_string(), d.path.display().to_string(), "--spec-draft-ngl".to_string(), "all".to_string()]);
    }
    a.extend(["--no-mmproj", "--no-webui"].map(String::from));
    if !p.prompt_cache {
        a.extend(["--cache-ram", "0", "--no-cache-prompt"].map(String::from));
    } else if p.slots > 1 {
        // Otherwise every new request copies each idle slot into the prompt cache: with many
        // slots and a small cache that work keeps evicting what the requests reuse.
        a.push("--no-cache-idle-slots".into());
    }
    if !p.context_shift {
        a.push("--no-context-shift".into());
    }
    if p.jinja {
        a.push("--jinja".into());
    }
    if let Some(pattern) = &p.tensors_on_gpu {
        if device == "none" {
            bail!("tensors can be put on the GPU only with a GPU backend");
        }
        a.extend(["-ot".to_string(), format!("{pattern}={device}")]);
    }
    Ok(a)
}

#[derive(Serialize, Clone, Debug)]
pub struct Identity {
    pub gpu: String,
    pub backend: String,
    pub engine_tag: String,
    pub engine_sha256: String,
    pub model: String,
    pub revision: String,
    pub weights_sha256: Vec<String>,
    pub threads: u32,
    pub server: ServerParams,
    pub temperature: f64,
    pub seed: u64,
    pub thinking: bool,
    /// The three below are present only for a user model or a user build, so the digests of
    /// pinned cells are unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_source: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub weights_bytes: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_source: Option<String>,
    /// A ROCm distribution other than the pinned one: its folder's name and the checksum of its
    /// HIP library. Absent for the pinned distribution and for other backends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rocm_runtime: Option<String>,
}

pub fn identity(gpu: &str, backend: &str, model_id: &str, server: &ServerParams) -> Result<Identity> {
    identity_on(&engine(), gpu, backend, model_id, server)
}

/// The identity of a cell measured with `eng`, one of the releases pinned at some time.
pub fn identity_on(eng: &Engine, gpu: &str, backend: &str, model_id: &str, server: &ServerParams) -> Result<Identity> {
    // A user build is identified by its version and the checksum of its server binary.
    let (engine_tag, engine_sha256, engine_source) = match user_engine(backend) {
        Some(u) => (format!("llama.cpp {}", u.version), u.server_sha256, Some("user".to_string())),
        None => {
            let build = eng.builds.get(backend).with_context(|| format!("no {backend} build of the pinned engine"))?;
            (eng.source_tag.clone(), build.sha256.clone(), None)
        }
    };
    let m = model(model_id)?;
    Ok(Identity {
        gpu: gpu.into(),
        backend: backend.into(),
        engine_tag,
        engine_sha256,
        model: model_id.into(),
        revision: m.revision.clone(),
        weights_sha256: m.files.iter().map(|f| f.sha256.clone()).collect(),
        threads: THREADS,
        server: server.clone(),
        temperature: TEMPERATURE,
        seed: SEED,
        thinking: false,
        model_source: m.user.as_ref().map(|u| u.source.clone()),
        weights_bytes: if m.user.is_some() { m.files.iter().map(|f| f.size).collect() } else { Vec::new() },
        engine_source,
        rocm_runtime: None,
    })
}

/// Short digest tying a record to the exact binary, weights and switches.
pub fn digest(id: &Identity) -> String {
    let blob = serde_json::to_vec(id).expect("identity serializes");
    let hash = Sha256::digest(&blob);
    hash.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registries_parse_and_are_pinned() {
        let eng = engine();
        for name in ["rocm", "vulkan"] {
            assert_eq!(eng.builds[name].sha256.len(), 64);
        }
        for (id, m) in models() {
            assert_eq!(m.revision.len(), 40, "{id}");
            assert!(m.files.iter().all(|f| f.sha256.len() == 64 && f.path.is_some()));
            assert_eq!(m.is_embedding(), m.embedding.is_some(), "{id}");
            if let Some(e) = &m.embedding {
                assert!(e.dimension > 0 && e.max_input_tokens >= 512 && e.max_input_tokens <= e.context_tokens, "{id}");
                assert!(["mean", "cls", "last"].contains(&e.pooling.as_str()), "{id}");
            }
        }
    }

    #[test]
    fn digest_changes_with_any_switch() {
        let base = ServerParams::default();
        let a = digest(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap());
        assert_eq!(a, digest(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap()));
        let mut off = base.clone();
        off.flash_attention = "off".into();
        let others = [
            digest(&identity("gpu", "vulkan", "qwen3-8b-q4", &base).unwrap()),
            digest(&identity("gpu", "rocm", "qwen3-32b-q4", &base).unwrap()),
            digest(&identity("gpu", "rocm", "qwen3-8b-q4", &off).unwrap()),
            digest(&identity("other", "rocm", "qwen3-8b-q4", &base).unwrap()),
        ];
        assert!(others.iter().all(|d| d != &a));
    }

    #[test]
    fn a_drafting_file_reaches_the_server_and_the_identity_without_its_folder() {
        let base = ServerParams::default();
        assert!(server_args(Path::new("/m.gguf"), "ROCm0", 1, &ServerParams { speculation: "draft-mtp".into(), ..base.clone() }).is_err());
        let draft = Draft { name: "mtp-Qwen4-35B-A3B-Q8_0.gguf".into(), size: 2006806176, sha256: "c".repeat(64), path: PathBuf::from("/srv/private/mtp-Qwen4-35B-A3B-Q8_0.gguf") };
        let mtp = ServerParams { speculation: "draft-mtp".into(), draft: Some(draft), ..base.clone() };
        let args = server_args(Path::new("/m.gguf"), "ROCm0", 1, &mtp).unwrap().join(" ");
        assert!(args.contains("--spec-type draft-mtp") && args.contains("--spec-draft-model /srv/private/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-ngl all"), "{args}");
        let shown = serde_json::to_string(&identity("gpu", "rocm", "qwen3-8b-q4", &mtp).unwrap()).unwrap();
        assert!(shown.contains("mtp-Qwen4-35B-A3B-Q8_0.gguf") && !shown.contains("/srv/private"), "{shown}");
        assert_ne!(digest(&identity("gpu", "rocm", "qwen3-8b-q4", &mtp).unwrap()), digest(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap()));
        // Without a draft the identity has no draft field, so earlier digests stay.
        assert!(!serde_json::to_string(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap()).unwrap().contains("draft"));
    }

    fn user_model(sha: &str, size: u64) -> Model {
        let file = FileEntry { path: Some("mine.gguf".into()), name: None, size, sha256: sha.into(), url: None };
        Model { role: "user model".into(), repo: String::new(), revision: "local".into(), quantization: "Q4_K_M".into(), family: None, files: vec![file], draft: None, embedding: None, user: Some(UserModel { source: "file".into(), first: PathBuf::from("/nowhere/mine.gguf"), info: serde_json::json!({}) }) }
    }

    #[test]
    fn user_models_and_builds_get_their_own_digests() {
        let base = ServerParams::default();
        // Pinned cells keep the identity they always had: none of the new fields appear.
        let pinned = serde_json::to_string(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap()).unwrap();
        assert!(!pinned.contains("model_source") && !pinned.contains("weights_bytes") && !pinned.contains("engine_source"));
        assert!(model("registry-test-a").is_err());
        register_model("registry-test-a", user_model(&"a".repeat(64), 100));
        register_model("registry-test-b", user_model(&"b".repeat(64), 100));
        register_model("registry-test-c", user_model(&"a".repeat(64), 101));
        let id = identity("gpu", "vulkan", "registry-test-a", &base).unwrap();
        assert_eq!((id.model_source.as_deref(), id.weights_bytes.as_slice(), id.revision.as_str()), (Some("file"), &[100u64][..], "local"));
        // Never a folder in what is published.
        assert!(!serde_json::to_string(&id).unwrap().contains("nowhere"));
        let digests: Vec<String> = ["registry-test-a", "registry-test-b", "registry-test-c"].iter().map(|m| digest(&identity("gpu", "vulkan", m, &base).unwrap())).collect();
        assert!(digests[0] != digests[1] && digests[0] != digests[2] && digests[1] != digests[2]);
        assert!(!models().contains_key("registry-test-a"), "the pinned list stays the pinned list");

        assert!(identity("gpu", "llamacpp-b13990-vulkan", "qwen3-8b-q4", &base).is_err());
        set_user_engine(UserEngine { backend: "llamacpp-b13990-vulkan".into(), channel: "vulkan".into(), version: "13990 (a1b2c3d)".into(), build: Some(13990), commit: Some("a1b2c3d".into()), server_sha256: "c".repeat(64), has_bench: false, exe: PathBuf::from("/nowhere/llama-server") });
        let own = identity("gpu", "llamacpp-b13990-vulkan", "qwen3-8b-q4", &base).unwrap();
        assert_eq!((own.engine_source.as_deref(), own.engine_tag.as_str(), own.engine_sha256.as_str()), (Some("user"), "llama.cpp 13990 (a1b2c3d)", "c".repeat(64).as_str()));
        assert!(!serde_json::to_string(&own).unwrap().contains("nowhere") && !serde_json::to_string(&user_engine("llamacpp-b13990-vulkan").unwrap()).unwrap().contains("nowhere"));
        // The pinned backends are untouched by a registered build.
        assert!(identity("gpu", "vulkan", "qwen3-8b-q4", &base).unwrap().engine_source.is_none() && user_engine("vulkan").is_none());
    }

    #[test]
    fn fit_is_judged_against_graphics_memory() {
        assert_eq!((fit(10.0, Some(8.0)), fit(7.0, Some(8.0)), fit(6.0, Some(8.0)), fit(6.0, None)), ("too large", "tight", "fits", "unknown"));
        let rows = listing(Some(16.0));
        assert_eq!(rows.len(), models().len());
        assert!(rows.iter().any(|r| r.id == "qwen3-8b-q4" && r.fit == "fits") && rows.iter().any(|r| r.fit == "too large"));
    }

    #[test]
    fn context_is_per_slot() {
        let p = ServerParams { slots: 4, slot_context: 4096, ..Default::default() };
        let a = server_args(Path::new("m.gguf"), "ROCm0", 1234, &p).unwrap();
        let c = a.iter().position(|x| x == "-c").unwrap();
        assert_eq!(a[c + 1], "16384");
        assert!(a.contains(&"--no-cache-prompt".to_string()) && !a.contains(&"--jinja".to_string()));
        let tools = ServerParams { jinja: true, ..Default::default() };
        assert!(server_args(Path::new("m.gguf"), "ROCm0", 1234, &tools).unwrap().contains(&"--jinja".to_string()));
        // The switch is absent from the identity when off, so existing digests do not move.
        assert!(!serde_json::to_string(&ServerParams::default()).unwrap().contains("jinja"));
        assert!(serde_json::to_string(&tools).unwrap().contains("\"jinja\":true"));
    }

    #[test]
    fn idle_slots_are_not_cached_when_several_share_the_prompt_cache() {
        let args = |p: ServerParams| server_args(Path::new("m.gguf"), "ROCm0", 1234, &p).unwrap();
        let idle = "--no-cache-idle-slots".to_string();
        assert!(args(ServerParams { slots: 4, prompt_cache: true, ..Default::default() }).contains(&idle));
        // One slot has no idle neighbour, and without a prompt cache there is nothing to copy into.
        assert!(!args(ServerParams { slots: 1, prompt_cache: true, ..Default::default() }).contains(&idle));
        assert!(!args(ServerParams { slots: 4, ..Default::default() }).contains(&idle));
    }

    #[test]
    fn tensors_go_to_the_device_of_the_backend() {
        let p = ServerParams { tensors_on_gpu: Some(r"per_layer_token_embd\.weight".into()), ..Default::default() };
        let a = server_args(Path::new("m.gguf"), "Vulkan0", 1234, &p).unwrap();
        let ot = a.iter().position(|x| x == "-ot").unwrap();
        assert_eq!(a[ot + 1], r"per_layer_token_embd\.weight=Vulkan0");
        assert!(server_args(Path::new("m.gguf"), "none", 1234, &p).is_err());
        assert!(!server_args(Path::new("m.gguf"), "ROCm0", 1234, &ServerParams::default()).unwrap().contains(&"-ot".to_string()));
        // The setting is part of the identity only when set, so default digests do not move.
        assert!(!serde_json::to_string(&ServerParams::default()).unwrap().contains("tensors_on_gpu"));
        let base = ServerParams::default();
        assert_ne!(digest(&identity("gpu", "rocm", "qwen3-8b-q4", &base).unwrap()), digest(&identity("gpu", "rocm", "qwen3-8b-q4", &p).unwrap()));
    }
}
