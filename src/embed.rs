//! Embedding benchmark: one entry per embedding model and backend.
//!
//! The server runs in embedding mode and is asked through `/v1/embeddings`. Every text is
//! generated here from a fixed word list, so a run needs no corpus and two runs send the same
//! bytes. Speed is only reported for a backend whose vectors pass the sanity check first: the
//! right dimension, finite unit vectors, the same text giving the same vector, and paraphrases
//! scoring above unrelated sentences. A failed request stays in the counts under a named reason.

use crate::engine::{self, fail};
use crate::registry::{self, EmbeddingSpec, THREADS};
use crate::{metrics, sensors, Ctx};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Changes whenever texts, sizes or checks change, so old and new entries are never compared.
pub const PROTOCOL: &str = "radeon-bench/embed/1";
/// Texts per request.
pub const BATCHES: [usize; 3] = [1, 8, 32];
const SLOTS: u32 = 8;
/// Distinct texts per size. Requests walk through them, each with its own serial number.
const POOL: usize = 32;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// A size is abandoned after this many failed requests in a row; the rest count as not sent.
const GIVE_UP_AFTER: u32 = 3;
const PROBE_DECIMALS: i32 = 4;

const REPEAT_COSINE_MIN: f64 = 0.9999;
const BATCH_COSINE_MIN: f64 = 0.999;
const ORDERED_FRACTION_MIN: f64 = 0.9;
const NORM_TOLERANCE: f64 = 1e-3;

/// Timed requests per text size: short, passage, long.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub reps: [u32; 3],
}

impl Plan {
    pub fn quick() -> Self {
        Plan { reps: [12, 8, 4] }
    }
    /// One hundred short requests, so the short sizes get a P95.
    pub fn standard() -> Self {
        Plan { reps: [100, 30, 10] }
    }
}

/// (name, target tokens per text). The long size leaves a margin under the model limit because
/// the serial number in front of each text can cost a token more or less.
pub fn sizes(spec: &EmbeddingSpec) -> [(&'static str, u64); 3] {
    let limit = spec.max_input_tokens;
    [("short", 32), ("passage", 256), ("long", limit - (limit / 64).max(24))]
}

// ---------------------------------------------------------------------------------------------
// Texts. All of it is written for this tool.

const WHO: [&str; 16] = [
    "the night porter", "a retired surveyor", "the youngest apprentice", "our neighbour across the lane", "the harbour pilot", "a visiting botanist",
    "the school caretaker", "an off-duty paramedic", "the village clockmaker", "a travelling piano tuner", "the canal lock keeper", "a patient beekeeper",
    "the second violinist", "a cautious locksmith", "the ferry ticket clerk", "an early morning baker",
];
const DID: [&str; 16] = [
    "carefully repaired", "quietly catalogued", "slowly carried", "almost forgot", "proudly displayed", "patiently sorted", "finally returned", "hastily wrapped",
    "gently polished", "twice measured", "reluctantly sold", "cheerfully painted", "secretly copied", "calmly inspected", "eagerly unpacked", "neatly folded",
];
const WHAT: [&str; 16] = [
    "a brass compass", "three wicker baskets", "the cracked weather vane", "a box of glass slides", "the folding map table", "a spool of copper wire",
    "two enamel teapots", "the faded signal flags", "a jar of dried lavender", "the borrowed stepladder", "a crate of winter pears", "the hand-drawn tide chart",
    "a pair of leather gloves", "the wooden metronome", "a bundle of old letters", "the squeaking wheelbarrow",
];
const WHERE: [&str; 16] = [
    "behind the boathouse", "under the railway arch", "beside the frozen millpond", "at the top of the bell tower", "inside the potting shed", "along the sea wall",
    "next to the bus shelter", "in the attic workshop", "outside the covered market", "near the stone footbridge", "across the allotment path", "by the lighthouse steps",
    "above the tailor's shop", "at the edge of the orchard", "in the station waiting room", "below the observatory dome",
];
const WHEN: [&str; 16] = [
    "before the first frost.", "while the kettle boiled.", "just after the noon whistle.", "during the long power cut.", "as the fog rolled in.", "on the last market day.",
    "once the rain had stopped.", "well before sunrise.", "between two thunderstorms.", "when the tide turned.", "after the evening ferry left.", "ahead of the spring fair.",
    "early on a windy Tuesday.", "late in the harvest week.", "at the end of the night shift.", "long after the shops had closed.",
];

/// `words` words of plain English, fully determined by `seed`.
pub fn passage(words: usize, seed: u64) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x2545_f491_4f6c_dd1d);
    let mut pick = |list: &'static [&'static str; 16]| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        list[(state >> 60) as usize]
    };
    let mut out: Vec<&str> = Vec::with_capacity(words + 24);
    while out.len() < words {
        for phrase in [pick(&WHO), pick(&DID), pick(&WHAT), pick(&WHERE), pick(&WHEN)] {
            out.extend(phrase.split(' '));
        }
    }
    out.truncate(words);
    out.join(" ")
}

/// The text as sent: model prefix, a serial number that makes every text of a run unique, body.
fn compose(prefix: &str, serial: u64, body: &str) -> String {
    format!("{prefix}Entry {serial:06}. {body}")
}

/// Sentence pairs that say the same thing in different words.
pub const PARAPHRASES: [(&str, &str); 12] = [
    ("The ferry to the island was cancelled because of high winds.", "Strong gusts forced the boat service to the island to stop running."),
    ("She fixed the leaking kitchen tap with a new washer.", "A fresh washer was all it took for her to stop the faucet in the kitchen from dripping."),
    ("Our train arrived forty minutes late this morning.", "This morning the railway service we took got in more than half an hour behind schedule."),
    ("The bakery on the corner sells out of bread before noon.", "By midday the corner bakery has no loaves left."),
    ("He forgot his umbrella and got soaked walking home.", "Without his umbrella, he was drenched by the time he reached his house on foot."),
    ("The museum is closed on Mondays for cleaning.", "Every Monday the gallery shuts its doors so staff can clean."),
    ("Prices for fresh vegetables rose sharply after the drought.", "Following the long dry spell, fresh produce became much more expensive."),
    ("The children built a snowman in the garden after school.", "Once classes ended, the kids made a figure out of snow in the yard."),
    ("I need to renew my passport before the trip in June.", "My passport has to be renewed ahead of the journey I am taking in June."),
    ("The software update fixed the crash that happened at startup.", "After the new version was installed, the program no longer failed when launching."),
    ("The doctor told him to rest his ankle for two weeks.", "He was advised by the physician to keep weight off his ankle for a fortnight."),
    ("They planted apple trees along the edge of the field.", "A row of apple saplings was put in at the border of their field."),
];

/// Sentence pairs about different things.
pub const UNRELATED: [(&str, &str); 12] = [
    ("The orchestra tuned their instruments before the concert began.", "Concrete needs several days to cure before it can bear a load."),
    ("My cousin collects stamps from countries that no longer exist.", "The goalkeeper saved a penalty in the final minute."),
    ("The recipe calls for two cups of flour and a pinch of salt.", "Satellites in low orbit circle the planet roughly every ninety minutes."),
    ("The library extended its opening hours during exam season.", "A fox crossed the frozen river at dawn."),
    ("Her bicycle chain snapped halfway up the hill.", "The court postponed the hearing until next spring."),
    ("The tide comes in quickly across the flat sand.", "He learned to play chess from his grandmother."),
    ("The printer ran out of ink in the middle of the report.", "Bees communicate the location of flowers by dancing."),
    ("We painted the hallway a pale shade of green.", "The volcano has been dormant for three centuries."),
    ("The tailor shortened the sleeves of the jacket.", "Interest rates were left unchanged at the bank's last meeting."),
    ("The hikers reached the mountain hut just before dark.", "Sourdough starter must be fed with flour and water."),
    ("The lecture on medieval trade routes lasted two hours.", "My phone battery drains faster in cold weather."),
    ("The lighthouse keeper logged the weather every evening.", "The toddler refused to wear matching socks."),
];

/// The text whose vector is hashed and stored, so two backends or two machines can be compared.
pub const PROBE: &str = "A quiet harbour at dawn: fishing boats leave on the ebb tide while gulls circle the breakwater.";

// ---------------------------------------------------------------------------------------------
// Server launch.

/// Server switches of an embedding entry. Any change alters the entry digest.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct EmbedParams {
    pub slots: u32,
    pub slot_context: u32,
    pub gpu_layers: u32,
    /// Logical and physical batch are equal: the engine embeds a text in one physical batch.
    pub batch: u32,
    pub flash_attention: String,
    pub pooling: String,
}

impl EmbedParams {
    pub fn for_model(spec: &EmbeddingSpec) -> Self {
        let limit = spec.max_input_tokens as u32;
        Self { slots: SLOTS, slot_context: limit, gpu_layers: 999, batch: limit.max(2048), flash_attention: "on".into(), pooling: spec.pooling.clone() }
    }
}

/// llama-server arguments for embedding mode. Flag names read from the b13304 server README;
/// not yet run against a real server.
pub fn server_args(model: &Path, device: &str, port: u16, p: &EmbedParams) -> Vec<String> {
    let mut a: Vec<String> = vec!["-m".into(), model.display().to_string()];
    let pairs = [
        ("-dev", device.to_string()),
        ("-ngl", p.gpu_layers.to_string()),
        ("-np", p.slots.to_string()),
        ("-c", (p.slot_context * p.slots).to_string()),
        ("-t", THREADS.to_string()),
        ("-b", p.batch.to_string()),
        ("-ub", p.batch.to_string()),
        ("-fa", p.flash_attention.clone()),
        ("--pooling", p.pooling.clone()),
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
    a.extend(["--embedding", "--no-webui", "--cache-ram", "0", "--no-cache-prompt"].map(String::from));
    a
}

#[derive(Serialize, Clone, Debug)]
struct Identity {
    protocol: &'static str,
    gpu: String,
    backend: String,
    engine_tag: String,
    engine_sha256: String,
    model: String,
    revision: String,
    weights_sha256: Vec<String>,
    threads: u32,
    server: EmbedParams,
    spec: EmbeddingSpec,
}

fn identity(gpu: &str, backend: &str, model_id: &str, params: &EmbedParams) -> Result<Identity> {
    let eng = registry::engine();
    let build = eng.builds.get(backend).with_context(|| format!("no {backend} build of the pinned engine"))?;
    let m = registry::model(model_id)?;
    let spec = m.embedding.clone().with_context(|| format!("{model_id} is not an embedding model"))?;
    Ok(Identity {
        protocol: PROTOCOL,
        gpu: gpu.into(),
        backend: backend.into(),
        engine_tag: eng.source_tag.clone(),
        engine_sha256: build.sha256.clone(),
        model: model_id.into(),
        revision: m.revision.clone(),
        weights_sha256: m.files.iter().map(|f| f.sha256.clone()).collect(),
        threads: THREADS,
        server: params.clone(),
        spec,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------------------------
// One request.

#[derive(Clone, Debug, Default)]
pub struct Reply {
    /// Named reason when the request did not give usable vectors.
    pub failure: Option<&'static str>,
    pub detail: Option<String>,
    pub http_status: Option<u16>,
    /// Seconds from sending the request to the last byte of the reply.
    pub latency: f64,
    pub prompt_tokens: Option<u64>,
    pub vectors: Vec<Vec<f32>>,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout(REQUEST_TIMEOUT).build()
}

fn clip(text: &str) -> String {
    text.chars().take(300).collect()
}

/// Embed `texts` in one request. A failed request is a reply with a named failure, never an error.
pub fn request(agent: &ureq::Agent, port: u16, texts: &[String]) -> Reply {
    let mut r = Reply::default();
    let url = format!("http://127.0.0.1:{port}/v1/embeddings");
    let begin = Instant::now();
    let sent = agent.post(&url).send_json(json!({"input": texts, "encoding_format": "float"}));
    let mut body = Vec::new();
    match sent {
        Ok(resp) => {
            r.http_status = Some(resp.status());
            let read = resp.into_reader().read_to_end(&mut body);
            r.latency = begin.elapsed().as_secs_f64();
            if let Err(e) = read {
                let timed_out = matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock);
                r.failure = Some(if timed_out { "request_timeout" } else { "connection_error" });
                r.detail = Some(clip(&e.to_string()));
                return r;
            }
        }
        Err(ureq::Error::Status(code, resp)) => {
            r.latency = begin.elapsed().as_secs_f64();
            r.http_status = Some(code);
            r.failure = Some("http_error");
            let text = resp.into_string().unwrap_or_default();
            let message = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string)).unwrap_or(text);
            r.detail = Some(clip(&format!("HTTP {code}: {message}")));
            return r;
        }
        Err(e) => {
            r.latency = begin.elapsed().as_secs_f64();
            let text = e.to_string();
            r.failure = Some(if text.contains("timed out") { "request_timeout" } else { "connection_error" });
            r.detail = Some(clip(&text));
            return r;
        }
    }
    let Some(doc) = serde_json::from_slice::<Value>(&body).ok().filter(|d| d["data"].is_array()) else {
        r.failure = Some("bad_reply");
        r.detail = Some("the reply is not JSON with a data array".into());
        return r;
    };
    r.prompt_tokens = doc["usage"]["prompt_tokens"].as_u64();
    let mut rows: Vec<(u64, Vec<f32>)> = Vec::new();
    for (position, item) in doc["data"].as_array().into_iter().flatten().enumerate() {
        let Some(values) = item["embedding"].as_array() else {
            r.failure = Some("bad_reply");
            r.detail = Some(format!("item {position} has no embedding array"));
            return r;
        };
        // A value that is not a number (the engine writes null for NaN) is kept as NaN and caught later.
        rows.push((item["index"].as_u64().unwrap_or(position as u64), values.iter().map(|v| v.as_f64().map_or(f32::NAN, |x| x as f32)).collect()));
    }
    rows.sort_by_key(|row| row.0);
    if rows.len() != texts.len() || rows.iter().enumerate().any(|(i, row)| row.0 != i as u64) {
        r.failure = Some("wrong_count");
        r.detail = Some(format!("{} texts sent, {} vectors returned", texts.len(), rows.len()));
        return r;
    }
    r.vectors = rows.into_iter().map(|row| row.1).collect();
    r
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt()
}

/// Why the vectors of a transport-level success cannot be counted, if they cannot.
pub fn defect(r: &Reply, dimension: usize) -> Option<(&'static str, String)> {
    for (i, v) in r.vectors.iter().enumerate() {
        if v.len() != dimension {
            return Some(("dimension_mismatch", format!("vector {i} has {} values, expected {dimension}", v.len())));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Some(("non_finite", format!("vector {i} holds a value that is not a finite number")));
        }
        if norm(v) < 1e-6 {
            return Some(("zero_vector", format!("vector {i} is all zeros")));
        }
    }
    match r.prompt_tokens {
        Some(n) if n > 0 => None,
        _ => Some(("token_count_missing", "the reply has no usage.prompt_tokens".into())),
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::NAN;
    }
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    dot / (norm(a) * norm(b))
}

/// SHA-256 over the vector rounded to four decimals. Equal hashes mean equal vectors at that
/// precision; different hashes say nothing about how far apart they are, the cosine does.
pub fn vector_sha256(v: &[f32]) -> String {
    let scale = 10f64.powi(PROBE_DECIMALS);
    let mut hasher = Sha256::new();
    for x in v {
        // Not-a-number has no rounded form; it gets a value no finite input can produce.
        let q: i32 = if x.is_finite() { (*x as f64 * scale).round() as i32 } else { i32::MIN };
        hasher.update(q.to_le_bytes());
    }
    hex(&hasher.finalize())
}

fn round(v: f64, places: i32) -> Option<f64> {
    let scale = 10f64.powi(places);
    v.is_finite().then(|| (v * scale).round() / scale)
}

// ---------------------------------------------------------------------------------------------
// Sanity check.

/// Vectors gathered for the sanity check, in the order of the pair tables.
#[derive(Default)]
pub struct Gathered {
    pub probe: Vec<f32>,
    pub probe_again: Vec<f32>,
    /// The first sentences of the paraphrase table, each embedded alone.
    pub alone: Vec<Vec<f32>>,
    pub paraphrases: Vec<(Vec<f32>, Vec<f32>)>,
    pub unrelated: Vec<(Vec<f32>, Vec<f32>)>,
}

/// Judge gathered vectors. Pure, so a broken backend can be simulated in a test.
pub fn verdict(g: &Gathered, expected_dimension: usize) -> Value {
    let all: Vec<&Vec<f32>> = [&g.probe, &g.probe_again].into_iter().chain(&g.alone).chain(g.paraphrases.iter().flat_map(|p| [&p.0, &p.1])).chain(g.unrelated.iter().flat_map(|p| [&p.0, &p.1])).collect();
    let dimensions: Vec<usize> = {
        let mut d: Vec<usize> = all.iter().map(|v| v.len()).collect();
        d.sort();
        d.dedup();
        d
    };
    let finite = all.iter().all(|v| v.iter().all(|x| x.is_finite()));
    let norms: Vec<f64> = all.iter().map(|v| norm(v)).collect();
    let (norm_min, norm_max) = (norms.iter().copied().fold(f64::INFINITY, f64::min), norms.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let repeat = cosine(&g.probe, &g.probe_again);
    let batch_min = g.alone.iter().zip(&g.paraphrases).map(|(alone, pair)| cosine(alone, &pair.0)).fold(f64::INFINITY, f64::min);
    let para: Vec<f64> = g.paraphrases.iter().map(|p| cosine(&p.0, &p.1)).collect();
    let unrel: Vec<f64> = g.unrelated.iter().map(|p| cosine(&p.0, &p.1)).collect();
    // Every paraphrase pair against every unrelated pair. A comparison with NaN counts as wrong.
    let comparisons = para.len() * unrel.len();
    let ordered = para.iter().map(|p| unrel.iter().filter(|u| p > *u).count()).sum::<usize>();
    let fraction = if comparisons == 0 { 0.0 } else { ordered as f64 / comparisons as f64 };

    let mut failed: Vec<&str> = Vec::new();
    let mut check = |name: &'static str, ok: bool| {
        if !ok {
            failed.push(name);
        }
    };
    check("dimension", dimensions == [expected_dimension]);
    check("finite", finite);
    check("nonzero", norm_min > 1e-6);
    check("unit_norm", (norm_min - 1.0).abs() <= NORM_TOLERANCE && (norm_max - 1.0).abs() <= NORM_TOLERANCE);
    check("repeat", repeat >= REPEAT_COSINE_MIN);
    check("batch_consistency", !g.alone.is_empty() && batch_min >= BATCH_COSINE_MIN);
    check("pairs_ordered", fraction >= ORDERED_FRACTION_MIN);
    let summary = |v: &[f64]| metrics::summary(v.iter().map(|x| Some(*x)));
    json!({
        "status": if failed.is_empty() { "passed" } else { "failed" },
        "failed_checks": failed,
        "expected_dimension": expected_dimension,
        "dimensions_seen": dimensions,
        "finite": finite,
        "norm_min": round(norm_min, 5),
        "norm_max": round(norm_max, 5),
        "repeat_cosine": round(repeat, 6),
        "batch_cosine_min": round(batch_min, 6),
        "pairs": {
            "paraphrase_pairs": para.len(),
            "unrelated_pairs": unrel.len(),
            "comparisons": comparisons,
            "ordered_fraction": round(fraction, 4),
            "paraphrase_cosine": summary(&para),
            "unrelated_cosine": summary(&unrel),
        },
        "thresholds": {"repeat_cosine": REPEAT_COSINE_MIN, "batch_cosine": BATCH_COSINE_MIN, "ordered_fraction": ORDERED_FRACTION_MIN, "norm_tolerance": NORM_TOLERANCE},
        "probe_sha256": vector_sha256(&g.probe),
        "probe_decimals": PROBE_DECIMALS,
    })
}

/// Embed the sanity texts. A request that fails here fails the entry under its own reason.
pub fn gather(agent: &ureq::Agent, port: u16, prefix: &str) -> Result<Gathered> {
    let ask = |texts: Vec<String>| -> Result<Vec<Vec<f32>>> {
        let r = request(agent, port, &texts);
        match r.failure {
            Some(kind) => fail(kind, format!("sanity request failed: {}", r.detail.unwrap_or_default())),
            None => Ok(r.vectors),
        }
    };
    let with = |s: &str| format!("{prefix}{s}");
    let mut g = Gathered { probe: ask(vec![with(PROBE)])?.remove(0), ..Default::default() };
    g.probe_again = ask(vec![with(PROBE)])?.remove(0);
    for pair in PARAPHRASES.iter().take(4) {
        g.alone.push(ask(vec![with(pair.0)])?.remove(0));
    }
    // The pair sentences go out sixteen to a request, so batching is part of what is checked.
    let sentences: Vec<String> = PARAPHRASES.iter().chain(&UNRELATED).flat_map(|p| [with(p.0), with(p.1)]).collect();
    let mut vectors: Vec<Vec<f32>> = Vec::new();
    for chunk in sentences.chunks(16) {
        vectors.extend(ask(chunk.to_vec())?);
    }
    let mut pairs = vectors.chunks(2).map(|c| (c[0].clone(), c[1].clone()));
    g.paraphrases = pairs.by_ref().take(PARAPHRASES.len()).collect();
    g.unrelated = pairs.collect();
    Ok(g)
}

// ---------------------------------------------------------------------------------------------
// Throughput and latency.

fn count_tokens(agent: &ureq::Agent, port: u16, text: &str) -> Result<u64> {
    // The embeddings route tokenizes with special tokens added, so the count must include them.
    let reply = agent.post(&format!("http://127.0.0.1:{port}/tokenize")).send_json(json!({"content": text, "add_special": true}));
    let doc: Value = match reply {
        Ok(r) => r.into_json()?,
        Err(e) => return fail("unsupported", format!("the server could not tokenize: {}", clip(&e.to_string()))),
    };
    match doc["tokens"].as_array() {
        Some(t) => Ok(t.len() as u64),
        None => fail("unsupported", "the tokenize reply has no token list"),
    }
}

/// A body whose composed text is at most `target` tokens and as close to it as the search gets.
/// Returns (body, words, tokens).
fn fit(agent: &ureq::Agent, port: u16, prefix: &str, target: u64, seed: u64, guess: usize) -> Result<(String, usize, u64)> {
    let slack = (target / 40).max(2);
    let mut words = guess.max(1);
    let mut best: Option<(String, usize, u64)> = None;
    for _ in 0..12 {
        let body = passage(words, seed);
        let n = count_tokens(agent, port, &compose(prefix, 0, &body))?;
        if n <= target && best.as_ref().map_or(true, |b| n > b.2) {
            best = Some((body, words, n));
        }
        if n <= target && n + slack >= target {
            break;
        }
        let scaled = (words as u64 * target / n.max(1)) as usize;
        words = if scaled != words { scaled } else if n > target { words - 1 } else { words + 1 }.max(1);
    }
    match best {
        Some(b) => Ok(b),
        None => fail("untested", format!("could not build a text of at most {target} tokens")),
    }
}

/// `POOL` distinct bodies for one size, with the token count of each as composed with serial 0.
fn pool(agent: &ureq::Agent, port: u16, prefix: &str, target: u64, size_index: u64) -> Result<Vec<(String, u64)>> {
    let mut guess = (target * 3 / 4) as usize;
    let mut out = Vec::with_capacity(POOL);
    for i in 0..POOL as u64 {
        let (body, words, tokens) = fit(agent, port, prefix, target, size_index * 1000 + i, guess)?;
        guess = words;
        out.push((body, tokens));
    }
    Ok(out)
}

struct Sender<'a> {
    agent: &'a ureq::Agent,
    port: u16,
    prefix: &'a str,
    dimension: usize,
    /// Counts every text sent in this entry, so no two texts are byte-identical.
    serial: u64,
}

impl Sender<'_> {
    fn send(&mut self, bodies: &[(String, u64)], batch: usize) -> Reply {
        let texts: Vec<String> = (0..batch)
            .map(|_| {
                self.serial += 1;
                compose(self.prefix, self.serial, &bodies[self.serial as usize % bodies.len()].0)
            })
            .collect();
        let mut r = request(self.agent, self.port, &texts);
        if r.failure.is_none() {
            if let Some((kind, detail)) = defect(&r, self.dimension) {
                r.failure = Some(kind);
                r.detail = Some(detail);
            }
        }
        r
    }

    /// One text size at one batch size: a warm-up request, then `reps` timed requests one after
    /// another. Throughput is tokens (or texts) of the valid requests over their summed latency.
    fn timed(&mut self, bodies: &[(String, u64)], batch: usize, reps: u32) -> Value {
        let warm = self.send(bodies, batch);
        let mut failures: BTreeMap<String, usize> = BTreeMap::new();
        let mut first_detail: Option<String> = None;
        let (mut latencies, mut tokens, mut seconds, mut streak, mut sent) = (Vec::new(), 0u64, 0.0f64, 0u32, 0u32);
        for _ in 0..reps {
            if streak >= GIVE_UP_AFTER {
                break;
            }
            let r = self.send(bodies, batch);
            sent += 1;
            match r.failure {
                None => {
                    streak = 0;
                    tokens += r.prompt_tokens.unwrap_or(0);
                    seconds += r.latency;
                    latencies.push(Some(r.latency));
                }
                Some(kind) => {
                    streak += 1;
                    *failures.entry(kind.to_string()).or_default() += 1;
                    first_detail.get_or_insert(r.detail.unwrap_or_default());
                }
            }
        }
        let valid = latencies.len();
        let rate = |amount: f64| (valid > 0 && seconds > 0.0).then(|| amount / seconds).and_then(|v| round(v, 2));
        let dominant = failures.iter().max_by_key(|f| *f.1).map(|f| f.0.clone());
        json!({
            // Failed only when nothing valid was measured; partial failures stay visible in the counts.
            "status": if valid > 0 { "complete" } else { "failed" },
            "failure": if valid > 0 { None } else { dominant.or(Some("untested".into())) },
            "requests_planned": reps,
            "requests_sent": sent,
            "stopped_early": sent < reps,
            "request_count": valid,
            "error_request_count": sent as usize - valid,
            "failures": failures,
            "first_failure_detail": first_detail,
            "warmup_failure": warm.failure,
            "input_tokens": tokens,
            "tokens_per_text": (valid > 0).then(|| tokens as f64 / (valid * batch) as f64).and_then(|v| round(v, 1)),
            "input_tokens_per_second": rate(tokens as f64),
            "texts_per_second": rate((valid * batch) as f64),
            "request_latency": metrics::summary(latencies),
        })
    }
}

fn server_meta(agent: &ureq::Agent, port: u16) -> Value {
    let doc: Option<Value> = agent.get(&format!("http://127.0.0.1:{port}/v1/models")).call().ok().and_then(|r| r.into_json().ok());
    doc.map_or(Value::Null, |d| d["data"][0]["meta"].clone())
}

/// Everything asked of a running embedding server. Fills `entry` as it goes, so what was
/// measured before a failure is kept.
pub fn exercise(port: u16, spec: &EmbeddingSpec, plan: &Plan, tag: &str, entry: &mut Value) -> Result<()> {
    let agent = agent();
    let meta = server_meta(&agent, port);
    entry["server"] = json!({"n_ctx_slot": meta["n_ctx"], "n_ctx_train": meta["n_ctx_train"], "n_embd": meta["n_embd"]});
    let sizes = sizes(spec);
    if let Some(n) = meta["n_ctx"].as_u64().filter(|n| *n < sizes[2].1) {
        return fail("unsupported", format!("the server gives each slot {n} tokens, fewer than the {} of the long texts", sizes[2].1));
    }

    let gathered = gather(&agent, port, &spec.prefix)?;
    let sanity = verdict(&gathered, spec.dimension);
    crate::say!("  {tag} sanity: {}, repeat cosine {}, pairs ordered {}", sanity["status"].as_str().unwrap_or(""), sanity["repeat_cosine"], sanity["pairs"]["ordered_fraction"]);
    let passed = sanity["status"] == "passed";
    let failed_checks = sanity["failed_checks"].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(", ")).unwrap_or_default();
    entry["sanity"] = sanity;
    entry["probe_vector"] = json!(gathered.probe.iter().map(|x| round(*x as f64, 6)).collect::<Vec<_>>());
    if !passed {
        // Speed of a backend that returns wrong vectors is not a result.
        return fail("sanity_failed", format!("failed checks: {failed_checks}"));
    }

    let mut sender = Sender { agent: &agent, port, prefix: &spec.prefix, dimension: spec.dimension, serial: 0 };
    let mut workloads = Map::new();
    let mut failed_requests = 0u64;
    crate::ui::step("embed");
    crate::ui::board("embeddings", "input tokens/s", &[]);
    let mut shown: Vec<(String, Option<f64>)> = Vec::new();
    for (index, (name, target)) in sizes.into_iter().enumerate() {
        let bodies = pool(&agent, port, &spec.prefix, target, index as u64)?;
        let mut batches = Map::new();
        for batch in BATCHES {
            // A batch of 32 texts near the model's limit takes minutes and has the same speed as 8.
            if name == "long" && batch > 8 {
                continue;
            }
            let label = format!("{} x{batch}", if name == "passage" { "para" } else { name });
            crate::ui::board_row(&label, None, "", 1);
            let row = sender.timed(&bodies, batch, plan.reps[index]);
            shown.push((label, row["input_tokens_per_second"].as_f64()));
            // Every bar is redrawn against the fastest row so far, so they stay comparable.
            let fastest = shown.iter().filter_map(|s| s.1).fold(1.0, f64::max);
            for (label, tps) in &shown {
                match tps {
                    Some(tps) => crate::ui::board_row(label, Some(tps / fastest), &format!("{tps:.0}"), 2),
                    None => crate::ui::board_row(label, None, "failed", 3),
                }
            }
            failed_requests += row["error_request_count"].as_u64().unwrap_or(0);
            crate::say!(
                "  {tag} {name} x{batch}: {}",
                match row["input_tokens_per_second"].as_f64() {
                    Some(tps) => format!("{tps:.0} tokens/s, {:.1} texts/s", row["texts_per_second"].as_f64().unwrap_or(0.0)),
                    None => format!("failed ({})", row["failure"].as_str().unwrap_or("?")),
                }
            );
            batches.insert(batch.to_string(), row);
        }
        let counts = metrics::summary(bodies.iter().map(|b| Some(b.1 as f64)));
        workloads.insert(name.into(), json!({"target_tokens": target, "calibrated_tokens": counts, "batches": batches}));
        entry["workloads"] = Value::Object(workloads.clone());
        entry["failed_requests"] = json!(failed_requests);
    }
    Ok(())
}

fn failure_of(e: &anyhow::Error) -> &'static str {
    e.downcast_ref::<engine::Fail>().map_or("untested", |f| f.kind)
}

/// Measure one embedding model on one backend. Always returns an entry; a failure is a result.
pub fn measure(ctx: &Ctx, plan: &Plan, gpu: &str, backend: &str, model_id: &str) -> Result<Value> {
    let tag = format!("{model_id}-{backend}-embed");
    let spec = registry::model(model_id)?.embedding.with_context(|| format!("{model_id} is not an embedding model"))?;
    let params = EmbedParams::for_model(&spec);
    let id = identity(gpu, backend, model_id, &params)?;
    let mut entry = json!({"protocol": PROTOCOL, "digest": hex(&Sha256::digest(serde_json::to_vec(&id)?)[..8]), "identity": id, "evidence": {}, "workloads": {}, "failed_requests": 0});
    let recorder = sensors::record(Duration::from_secs(1));
    let outcome = (|| -> Result<()> {
        let port = engine::free_port()?;
        let args = server_args(ctx.weights, ctx.device, port, &params);
        let server = engine::launch(ctx.exe, &args, ctx.env, &ctx.logs.join(format!("{tag}.log")), port, Duration::from_secs(900))?;
        let proof = engine::evidence(&server.log_text(), ctx.device);
        entry["startup_seconds"] = json!(server.startup_seconds);
        entry["evidence"] = serde_json::to_value(&proof)?;
        match proof.verdict.as_str() {
            "unexpected_fallback" => return fail("unexpected_fallback", "the model is not fully on the GPU"),
            "out_of_memory" => return fail("out_of_memory", "the engine reported an allocation failure"),
            _ => {}
        }
        exercise(server.port, &spec, plan, &tag, &mut entry)
    })();
    entry["memory"] = sensors::extremes(&recorder.finish());
    match outcome {
        Ok(()) => entry["status"] = json!("complete"),
        Err(e) => {
            entry["status"] = json!("failed");
            entry["failure"] = json!(failure_of(&e));
            entry["detail"] = json!(e.to_string());
        }
    }
    Ok(entry)
}

// ---------------------------------------------------------------------------------------------
// The block of a run.

/// Embedding model ids to run: the ones asked for, or every embedding model in the registry.
pub fn resolve_models(asked: &[String]) -> Result<Vec<String>> {
    if asked.is_empty() {
        return Ok(registry::models().into_iter().filter(|(_, m)| m.is_embedding()).map(|(id, _)| id).collect());
    }
    for id in asked {
        if !registry::model(id)?.is_embedding() {
            bail!("{id} is not an embedding model");
        }
    }
    Ok(asked.to_vec())
}

pub struct Block<'a> {
    pub models: &'a [String],
    pub backends: &'a [String],
    pub search: &'a [PathBuf],
    pub rocm_runtime: Option<&'a Path>,
    pub offline: bool,
    pub gpu: &'a str,
    pub logs: &'a Path,
    pub plan: Plan,
}

/// Every embedding model on every backend, one entry each. An entry that cannot run is recorded
/// as failed and is never replaced by another backend.
pub fn run(b: &Block) -> Vec<Value> {
    let eng = registry::engine();
    let mut entries = Vec::new();
    for model_id in b.models {
        for backend in b.backends {
            crate::say!("\n{model_id} on {backend} (embeddings)");
            crate::ui::cell(entries.len() + 1, b.models.len() * b.backends.len(), model_id, &crate::report::backend_label(backend), &["get ready", "embed"]);
            crate::ui::step("get ready");
            let prepared = (|| -> Result<Value> {
                let build = eng.builds.get(backend).with_context(|| format!("unknown backend {backend}"))?;
                let exe = engine::engine_binary(&eng, build, b.search, b.offline)?;
                let rocm = engine::rocm_runtime(b.rocm_runtime, b.search);
                let env = engine::runtime_env(&exe, backend, rocm.as_deref())?;
                let device = engine::choose_device(&engine::list_devices(&exe, &env)?, &build.device_prefix)?;
                let weights = engine::model_files(model_id, &registry::model(model_id)?, b.search, b.offline)?;
                measure(&Ctx { exe: &exe, env: &env, device: &device, weights: &weights, logs: b.logs, tensors_on_gpu: None, draft: None, rocm: rocm.as_deref().filter(|_| backend == "rocm") }, &b.plan, b.gpu, backend, model_id)
            })();
            let mut entry = prepared.unwrap_or_else(|e| {
                crate::say!("  not measured: {e}");
                json!({"protocol": PROTOCOL, "status": "failed", "failure": failure_of(&e), "detail": e.to_string(), "evidence": {}, "workloads": {}, "failed_requests": 0})
            });
            if entry["status"] == "failed" {
                crate::ui::result("failed", false);
                crate::say!("  failed: {}", entry["detail"].as_str().unwrap_or(""));
            } else {
                crate::ui::result("done", true);
            }
            entry["model"] = json!(model_id);
            entry["backend"] = json!(backend);
            entries.push(entry);
        }
    }
    entries
}

/// Cosine between the probe vectors of every two backends that both completed a model.
pub fn agreement(entries: &[Value]) -> Value {
    let vector = |e: &Value| -> Vec<f32> { e["probe_vector"].as_array().into_iter().flatten().map(|x| x.as_f64().map_or(f32::NAN, |v| v as f32)).collect() };
    let done: Vec<&Value> = entries.iter().filter(|e| e["status"] == "complete" && e["probe_vector"].is_array()).collect();
    let mut out = Vec::new();
    for (i, a) in done.iter().enumerate() {
        for b in done.iter().skip(i + 1).filter(|b| b["model"] == a["model"]) {
            out.push(json!({
                "model": a["model"],
                "backends": [a["backend"], b["backend"]],
                "probe_cosine": round(cosine(&vector(a), &vector(b)), 6),
                "probe_sha256_equal": a["sanity"]["probe_sha256"] == b["sanity"]["probe_sha256"],
            }));
        }
    }
    json!(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// In-process HTTP server that answers every request with `handler(path, body)`.
    fn fake(handler: impl Fn(&str, &Value) -> (u16, Value) + Send + 'static) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let (mut seen, mut buf) = (Vec::new(), [0u8; 16384]);
                let (head_end, length) = loop {
                    if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..at]).to_lowercase();
                        let length = head.lines().find_map(|l| l.strip_prefix("content-length:")).map_or(0, |v| v.trim().parse::<usize>().unwrap());
                        break (at + 4, length);
                    }
                    let k = s.read(&mut buf).unwrap();
                    assert!(k > 0, "request ended inside the headers");
                    seen.extend_from_slice(&buf[..k]);
                };
                while seen.len() < head_end + length {
                    let k = s.read(&mut buf).unwrap();
                    seen.extend_from_slice(&buf[..k]);
                }
                let path = String::from_utf8_lossy(&seen).split_whitespace().nth(1).unwrap().to_string();
                let body: Value = serde_json::from_slice(&seen[head_end..]).unwrap_or(Value::Null);
                let (status, reply) = handler(&path, &body);
                let text = reply.to_string();
                let _ = s.write_all(format!("HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len()).as_bytes());
            }
        });
        port
    }

    const DIM: usize = 64;

    fn axis(parts: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![0.0f32; DIM];
        for (i, w) in parts {
            v[*i] = *w;
        }
        let n = norm(&v) as f32;
        v.iter().map(|x| x / n).collect()
    }

    /// A stand-in model: paraphrases share a direction, every other sentence has its own, and
    /// generated passages get a direction from their serial number.
    fn meaning(text: &str) -> Vec<f32> {
        for (i, p) in PARAPHRASES.iter().enumerate() {
            if text.ends_with(p.0) {
                return axis(&[(i, 1.0)]);
            }
            if text.ends_with(p.1) {
                return axis(&[(i, 1.0), (12 + i, 0.4)]);
            }
        }
        for (i, p) in UNRELATED.iter().enumerate() {
            if text.ends_with(p.0) || text.ends_with(p.1) {
                return axis(&[(24 + 2 * i + text.ends_with(p.1) as usize, 1.0)]);
            }
        }
        axis(&[(48 + text.len() % 16, 1.0), (63, 0.2)])
    }

    fn words(text: &str) -> u64 {
        text.split_whitespace().count() as u64 + 2
    }

    /// A well-behaved embedding server. `embed` turns a text into a vector.
    fn good_server(embed: fn(&str) -> Vec<f32>, seen: Arc<Mutex<Vec<String>>>) -> u16 {
        fake(move |path, body| match path {
            "/tokenize" => (200, json!({"tokens": vec![0; words(body["content"].as_str().unwrap()) as usize]})),
            "/v1/models" => (200, json!({"data": [{"meta": {"n_ctx": 128, "n_ctx_train": 128, "n_embd": DIM}}]})),
            "/v1/embeddings" => {
                let texts: Vec<String> = body["input"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect();
                // Items are returned last first: the client must order them by index.
                let data: Vec<Value> = texts.iter().enumerate().rev().map(|(i, t)| json!({"object": "embedding", "index": i, "embedding": embed(t)})).collect();
                let tokens: u64 = texts.iter().map(|t| words(t)).sum();
                seen.lock().unwrap().extend(texts);
                (200, json!({"object": "list", "data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}))
            }
            _ => (404, json!({"error": {"message": "no such route"}})),
        })
    }

    fn spec() -> EmbeddingSpec {
        EmbeddingSpec { dimension: DIM, context_tokens: 128, max_input_tokens: 128, pooling: "mean".into(), prefix: "doc: ".into() }
    }

    #[test]
    fn request_orders_vectors_and_reads_usage() {
        let port = good_server(meaning, Arc::default());
        let texts = vec![PARAPHRASES[0].0.to_string(), UNRELATED[0].0.to_string(), PARAPHRASES[0].1.to_string()];
        let r = request(&agent(), port, &texts);
        assert_eq!((r.failure, r.http_status, r.vectors.len()), (None, Some(200), 3));
        assert_eq!(r.prompt_tokens, Some(texts.iter().map(|t| words(t)).sum()));
        assert!(r.latency > 0.0 && defect(&r, DIM).is_none());
        assert_eq!(r.vectors[1], meaning(&texts[1]));
        assert!(cosine(&r.vectors[0], &r.vectors[2]) > 0.9 && cosine(&r.vectors[0], &r.vectors[1]).abs() < 1e-6);
    }

    #[test]
    fn failed_requests_are_named() {
        let reply = |v: Value| fake(move |_, _| (200, v.clone()));
        let one = |port: u16| request(&agent(), port, &["a".to_string()]);
        let http = one(fake(|_, _| (500, json!({"error": {"message": "input (9000 tokens) is too large to process"}}))));
        assert_eq!((http.failure, http.http_status), (Some("http_error"), Some(500)));
        assert!(http.detail.unwrap().contains("too large"));
        assert_eq!(one(1).failure, Some("connection_error"));
        assert_eq!(one(reply(json!({"oops": true}))).failure, Some("bad_reply"));
        assert_eq!(one(reply(json!({"data": [{"index": 0}]}))).failure, Some("bad_reply"));
        assert_eq!(one(reply(json!({"data": []}))).failure, Some("wrong_count"));
        assert_eq!(one(reply(json!({"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [1.0]}]}))).failure, Some("wrong_count"));

        let usage = json!({"prompt_tokens": 3});
        let kind = |v: Value| defect(&one(reply(v)), 2).map(|d| d.0);
        assert_eq!(kind(json!({"data": [{"index": 0, "embedding": [0.6, 0.8]}], "usage": usage})), None);
        assert_eq!(kind(json!({"data": [{"index": 0, "embedding": [1.0]}], "usage": usage})), Some("dimension_mismatch"));
        assert_eq!(kind(json!({"data": [{"index": 0, "embedding": [null, 1.0]}], "usage": usage})), Some("non_finite"));
        assert_eq!(kind(json!({"data": [{"index": 0, "embedding": [0.0, 0.0]}], "usage": usage})), Some("zero_vector"));
        assert_eq!(kind(json!({"data": [{"index": 0, "embedding": [0.6, 0.8]}]})), Some("token_count_missing"));
    }

    #[test]
    fn sanity_passes_a_sound_backend_and_catches_broken_ones() {
        let g = gather(&agent(), good_server(meaning, Arc::default()), "doc: ").unwrap();
        let v = verdict(&g, DIM);
        assert_eq!(v["status"], "passed", "{v}");
        assert_eq!((v["pairs"]["comparisons"].as_u64(), v["pairs"]["ordered_fraction"].as_f64()), (Some(144), Some(1.0)));
        assert_eq!(v["probe_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(verdict(&g, DIM + 1)["failed_checks"], json!(["dimension"]));

        // The same vector for every text: finite, unit length, repeatable, and useless.
        let constant = gather(&agent(), good_server(|_| axis(&[(0, 1.0)]), Arc::default()), "").unwrap();
        assert_eq!(verdict(&constant, DIM)["failed_checks"], json!(["pairs_ordered"]));

        // A vector that depends on where the text sits in the batch.
        let mut drift = gather(&agent(), good_server(meaning, Arc::default()), "").unwrap();
        drift.alone[2] = axis(&[(2, 1.0), (40, 0.5)]);
        assert_eq!(verdict(&drift, DIM)["failed_checks"], json!(["batch_consistency"]));

        let mut noisy = gather(&agent(), good_server(meaning, Arc::default()), "").unwrap();
        noisy.probe_again = axis(&[(60, 1.0), (61, 0.1)]);
        assert_eq!(verdict(&noisy, DIM)["failed_checks"], json!(["repeat"]));

        let mut nan = gather(&agent(), good_server(meaning, Arc::default()), "").unwrap();
        nan.unrelated[3].0[5] = f32::NAN;
        assert_eq!(verdict(&nan, DIM)["failed_checks"], json!(["finite"]));

        let mut scaled = gather(&agent(), good_server(meaning, Arc::default()), "").unwrap();
        scaled.probe.iter_mut().for_each(|x| *x *= 3.0);
        assert_eq!(verdict(&scaled, DIM)["failed_checks"], json!(["unit_norm"]));
    }

    #[test]
    fn exercise_measures_every_size_and_batch() {
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let port = good_server(meaning, seen.clone());
        let mut entry = json!({});
        exercise(port, &spec(), &Plan { reps: [3, 2, 1] }, "test", &mut entry).unwrap();
        assert_eq!(entry["sanity"]["status"], "passed");
        assert_eq!(entry["probe_vector"].as_array().unwrap().len(), DIM);
        assert_eq!(entry["server"]["n_ctx_train"], 128);
        assert_eq!(entry["failed_requests"], 0);
        for (index, (name, target)) in sizes(&spec()).into_iter().enumerate() {
            let w = &entry["workloads"][name];
            assert_eq!(w["target_tokens"], target);
            assert!(w["calibrated_tokens"]["max"].as_f64().unwrap() <= target as f64 && w["calibrated_tokens"]["min"].as_f64().unwrap() >= target as f64 * 0.9, "{w}");
            for batch in BATCHES {
                if name == "long" && batch > 8 {
                    assert!(w["batches"][batch.to_string()].is_null());
                    continue;
                }
                let row = &w["batches"][batch.to_string()];
                assert_eq!((row["status"].as_str(), row["request_count"].as_u64(), row["error_request_count"].as_u64()), (Some("complete"), Some([3, 2, 1][index]), Some(0)), "{row}");
                assert!(row["input_tokens_per_second"].as_f64().unwrap() > 0.0 && row["texts_per_second"].as_f64().unwrap() > 0.0);
                assert!(row["tokens_per_text"].as_f64().unwrap() <= target as f64 + 1.0, "{row}");
                assert!(row["request_latency"]["median"].as_f64().unwrap() > 0.0 && row["request_latency"]["tail_samples_short"] == true);
            }
        }
        // Timed texts carry the prefix and a serial number, and no text is ever sent twice.
        let sent = seen.lock().unwrap();
        let timed: Vec<&String> = sent.iter().filter(|t| t.starts_with("doc: Entry ")).collect();
        assert_eq!(timed.len(), (3 + 2 + 1 + 3) * (1 + 8 + 32) - (1 + 1) * 32);
        let mut unique = timed.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), timed.len());
        assert_eq!(sizes(&spec())[2], ("long", 104));
    }

    #[test]
    fn failures_stay_in_the_counts_and_wrong_vectors_stop_the_entry() {
        // Requests of 32 texts are refused; everything else works.
        let port = fake(|path, body| match path {
            "/tokenize" => (200, json!({"tokens": vec![0; words(body["content"].as_str().unwrap()) as usize]})),
            "/v1/embeddings" => {
                let texts = body["input"].as_array().unwrap();
                if texts.len() == 32 {
                    return (500, json!({"error": {"message": "out of slots"}}));
                }
                let data: Vec<Value> = texts.iter().enumerate().map(|(i, t)| json!({"index": i, "embedding": meaning(t.as_str().unwrap())})).collect();
                (200, json!({"data": data, "usage": {"prompt_tokens": 40 * texts.len()}}))
            }
            _ => (404, json!({})),
        });
        let mut entry = json!({});
        exercise(port, &spec(), &Plan { reps: [5, 2, 1] }, "test", &mut entry).unwrap();
        let row = &entry["workloads"]["short"]["batches"]["32"];
        assert_eq!((row["status"].as_str(), row["failure"].as_str(), row["failures"]["http_error"].as_u64()), (Some("failed"), Some("http_error"), Some(3)), "{row}");
        assert_eq!((row["requests_sent"].as_u64(), row["stopped_early"].as_bool(), row["warmup_failure"].as_str()), (Some(3), Some(true), Some("http_error")));
        assert!(row["first_failure_detail"].as_str().unwrap().contains("out of slots") && row["input_tokens_per_second"].is_null());
        assert_eq!(entry["workloads"]["short"]["batches"]["8"]["status"], "complete");
        assert_eq!(entry["failed_requests"], 3 + 2);

        // A backend that answers quickly with the same vector for everything gets no speed figures.
        let broken = good_server(|_| axis(&[(0, 1.0)]), Arc::default());
        let mut entry = json!({"workloads": {}});
        let err = exercise(broken, &spec(), &Plan::quick(), "test", &mut entry).unwrap_err();
        assert_eq!(failure_of(&err), "sanity_failed");
        assert!(err.to_string().contains("pairs_ordered"));
        assert_eq!((entry["sanity"]["status"].as_str(), entry["workloads"].as_object().map(|o| o.len())), (Some("failed"), Some(0)));

        // A dead server fails the entry under the transport reason.
        assert_eq!(failure_of(&exercise(1, &spec(), &Plan::quick(), "test", &mut json!({})).unwrap_err()), "connection_error");
    }

    #[test]
    fn texts_are_deterministic_and_original_pairs_are_distinct() {
        assert_eq!(passage(40, 7), passage(40, 7));
        assert_ne!(passage(40, 7), passage(40, 8));
        assert_eq!(passage(257, 3).split(' ').count(), 257);
        assert!(passage(300, 1).starts_with(&passage(100, 1)));
        assert_eq!(compose("p: ", 12, "body"), "p: Entry 000012. body");
        let mut all: Vec<&str> = PARAPHRASES.iter().chain(&UNRELATED).flat_map(|p| [p.0, p.1]).collect();
        assert_eq!(all.len(), 48);
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 48);
    }

    #[test]
    fn probe_hash_ignores_noise_below_its_precision() {
        let v = axis(&[(1, 0.6), (2, 0.8)]);
        let mut near = v.clone();
        near[1] += 1e-6;
        let mut far = v.clone();
        far[1] += 1e-3;
        assert_eq!(vector_sha256(&v), vector_sha256(&near));
        assert_ne!(vector_sha256(&v), vector_sha256(&far));
        assert!(cosine(&v, &far) > 0.999 && cosine(&v, &[1.0]).is_nan());
    }

    #[test]
    fn agreement_pairs_backends_of_one_model() {
        let entry = |model: &str, backend: &str, status: &str, v: &[f32]| json!({"model": model, "backend": backend, "status": status, "probe_vector": v, "sanity": {"probe_sha256": vector_sha256(v)}});
        let (a, b) = (axis(&[(0, 1.0)]), axis(&[(0, 1.0), (1, 0.01)]));
        let out = agreement(&[entry("m", "rocm", "complete", &a), entry("m", "vulkan", "complete", &b), entry("n", "rocm", "complete", &a), entry("n", "vulkan", "failed", &a)]);
        assert_eq!(out.as_array().unwrap().len(), 1);
        assert_eq!((out[0]["model"].as_str(), &out[0]["backends"]), (Some("m"), &json!(["rocm", "vulkan"])));
        assert!(out[0]["probe_cosine"].as_f64().unwrap() > 0.9999 && out[0]["probe_sha256_equal"] == false);
    }

    #[test]
    fn server_runs_in_embedding_mode_with_one_physical_batch_per_text() {
        let m = registry::model("bge-m3-q8").unwrap();
        let p = EmbedParams::for_model(m.embedding.as_ref().unwrap());
        let a = server_args(Path::new("m.gguf"), "Vulkan0", 4321, &p);
        let after = |flag: &str| a[a.iter().position(|x| x == flag).unwrap() + 1].clone();
        assert_eq!((after("-b"), after("-ub"), after("-c"), after("-np"), after("--pooling")), ("8192".into(), "8192".into(), "65536".into(), "8".into(), "cls".into()));
        assert!(a.contains(&"--embedding".to_string()) && after("--host") == "127.0.0.1");

        let digest = |backend: &str, p: &EmbedParams| hex(&Sha256::digest(serde_json::to_vec(&identity("gpu", backend, "bge-m3-q8", p).unwrap()).unwrap())[..8]);
        let mut other = p.clone();
        other.pooling = "mean".into();
        assert_ne!(digest("rocm", &p), digest("vulkan", &p));
        assert_ne!(digest("rocm", &p), digest("rocm", &other));
        assert!(identity("gpu", "rocm", "qwen3-8b-q4", &p).is_err());
    }

    #[test]
    fn only_embedding_models_are_accepted() {
        let all = resolve_models(&[]).unwrap();
        assert!(all.len() >= 2 && all.iter().all(|id| registry::model(id).unwrap().is_embedding()));
        assert!(resolve_models(&["qwen3-8b-q4".into()]).is_err());
        assert!(resolve_models(&["no-such-model".into()]).is_err());
        assert_eq!(resolve_models(&["bge-m3-q8".into()]).unwrap(), ["bge-m3-q8"]);
    }
}
