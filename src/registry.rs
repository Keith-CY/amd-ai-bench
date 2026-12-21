//! Pinned engines and models, compiled into the binary, and the identity of a benchmark cell.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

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
    let doc: Engines = serde_json::from_str(include_str!("../localbench/engines.json")).expect("engines.json");
    doc.engines[ENGINE].clone()
}

pub fn models() -> BTreeMap<String, Model> {
    let doc: Models = serde_json::from_str(include_str!("../localbench/models.json")).expect("models.json");
    doc.models
}

pub fn model(id: &str) -> Result<Model> {
    models().remove(id).with_context(|| format!("unknown model {id}"))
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
        }
    }
}

pub const TEMPERATURE: f64 = 0.0;
pub const SEED: u64 = 8050;
pub const THREADS: u32 = 8;

/// llama-server arguments for one cell. Flags verified against b13304.
pub fn server_args(model: &Path, device: &str, port: u16, p: &ServerParams) -> Result<Vec<String>> {
    if p.speculation != "none" {
        bail!("speculative decoding is not wired into this runner yet");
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
    a.extend(["--no-mmproj", "--no-webui"].map(String::from));
    if !p.prompt_cache {
        a.extend(["--cache-ram", "0", "--no-cache-prompt"].map(String::from));
    }
    if !p.context_shift {
        a.push("--no-context-shift".into());
    }
    if p.jinja {
        a.push("--jinja".into());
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
}

pub fn identity(gpu: &str, backend: &str, model_id: &str, server: &ServerParams) -> Result<Identity> {
    let eng = engine();
    let build = eng.builds.get(backend).with_context(|| format!("no {backend} build of the pinned engine"))?;
    let m = model(model_id)?;
    Ok(Identity {
        gpu: gpu.into(),
        backend: backend.into(),
        engine_tag: eng.source_tag.clone(),
        engine_sha256: build.sha256.clone(),
        model: model_id.into(),
        revision: m.revision.clone(),
        weights_sha256: m.files.iter().map(|f| f.sha256.clone()).collect(),
        threads: THREADS,
        server: server.clone(),
        temperature: TEMPERATURE,
        seed: SEED,
        thinking: false,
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
}
