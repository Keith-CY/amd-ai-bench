//! Read the header of a GGUF model file without loading the weights.
//!
//! Only the metadata block at the start is walked. Scalars and short strings under the keys the
//! tool shows are kept; everything else, the tokenizer vocabulary included, is stepped over by
//! its length. A model split into parts carries its metadata in the first part.

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Serialize;
use std::fs;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 4] = *b"GGUF";
/// Longest key or kept string. Anything longer is skipped, or refused when it is a key.
const KEEP: u64 = 4096;

/// What the header says about a model. Fields the file does not carry stay empty.
#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct Info {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    /// `general.file_type`, llama.cpp's number for the precision of most tensors.
    pub file_type: Option<u32>,
    /// The usual name of that precision, e.g. Q4_K_M; from the file name when the header has none.
    pub quantization: Option<String>,
    pub parameter_count: Option<u64>,
    /// `general.size_label`, e.g. 35B, on files that carry it.
    pub size_label: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub split_count: Option<u64>,
    pub split_no: Option<u64>,
}

/// One kept metadata value.
enum Kept {
    Number(u64),
    Text(String),
    Other,
}

/// The usual name of a `general.file_type` number, as llama.cpp prints it.
pub fn file_type_name(n: u32) -> Option<&'static str> {
    Some(match n {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        _ => return None,
    })
}

/// The precision a file name states, e.g. `Qwen-8B-UD-Q4_K_M.gguf` gives `UD-Q4_K_M`.
pub fn quant_from_name(name: &str) -> Option<String> {
    let re = Regex::new(r"(?i)(?:^|[-._])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|TQ\d_0|BF16|F16|F32))(?:[-._]|$)").expect("static pattern");
    re.captures(name).map(|c| c[1].to_uppercase())
}

fn take<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b).context("the file ends inside its header")?;
    Ok(b)
}

fn u32le(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(take(r)?))
}

fn u64le(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(take(r)?))
}

fn skip(r: &mut BufReader<fs::File>, bytes: u64) -> Result<()> {
    r.seek_relative(i64::try_from(bytes).context("a header length is not believable")?)?;
    Ok(())
}

/// Byte width of a fixed-size value type; `None` for strings, arrays and unknown types.
fn width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Read one value of `kind`, keeping it when it is a number or a short string.
fn value(r: &mut BufReader<fs::File>, kind: u32, depth: u32) -> Result<Kept> {
    Ok(match kind {
        0 | 7 => Kept::Number(take::<1>(r)?[0] as u64),
        2 => Kept::Number(u16::from_le_bytes(take(r)?) as u64),
        4 => Kept::Number(u32le(r)? as u64),
        10 => Kept::Number(u64le(r)?),
        // Signed numbers under the keys read here are never negative; a negative one is ignored.
        1 => u64::try_from(i8::from_le_bytes(take(r)?)).map_or(Kept::Other, Kept::Number),
        3 => u64::try_from(i16::from_le_bytes(take(r)?)).map_or(Kept::Other, Kept::Number),
        5 => u64::try_from(i32::from_le_bytes(take(r)?)).map_or(Kept::Other, Kept::Number),
        11 => u64::try_from(i64::from_le_bytes(take(r)?)).map_or(Kept::Other, Kept::Number),
        6 | 12 => {
            skip(r, width(kind).expect("float width"))?;
            Kept::Other
        }
        8 => {
            let len = u64le(r)?;
            if len > KEEP {
                skip(r, len)?;
                Kept::Other
            } else {
                let mut b = vec![0u8; len as usize];
                r.read_exact(&mut b).context("the file ends inside its header")?;
                Kept::Text(String::from_utf8_lossy(&b).to_string())
            }
        }
        9 => {
            if depth > 4 {
                bail!("arrays are nested too deeply");
            }
            let (inner, count) = (u32le(r)?, u64le(r)?);
            match width(inner) {
                // Numbers: one step over the whole array.
                Some(w) => skip(r, count.checked_mul(w).context("a header length is not believable")?)?,
                // Strings, the vocabulary for one: read each length and step over the text.
                None if inner == 8 => {
                    for _ in 0..count {
                        let len = u64le(r)?;
                        skip(r, len)?;
                    }
                }
                None => {
                    for _ in 0..count {
                        value(r, inner, depth + 1)?;
                    }
                }
            }
            Kept::Other
        }
        other => bail!("unknown value type {other} in the header"),
    })
}

/// Read the header of the GGUF file at `path`. For a split model, give the first part.
pub fn read(path: &Path) -> Result<Info> {
    let shown = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let file = fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 16, file);
    let parsed = (|| -> Result<Info> {
        let magic: [u8; 4] = take(&mut r)?;
        if magic != MAGIC {
            bail!("not a GGUF file: it starts with {:?}, not \"GGUF\"", String::from_utf8_lossy(&magic));
        }
        let version = u32le(&mut r)?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} is not supported (2 and 3 are)");
        }
        let mut info = Info { version, tensor_count: u64le(&mut r)?, metadata_count: u64le(&mut r)?, ..Default::default() };
        let mut numbers: Vec<(String, u64)> = Vec::new();
        for _ in 0..info.metadata_count {
            let len = u64le(&mut r)?;
            if len == 0 || len > KEEP {
                bail!("a metadata key of {len} bytes is not believable");
            }
            let mut key = vec![0u8; len as usize];
            r.read_exact(&mut key).context("the file ends inside its header")?;
            let key = String::from_utf8_lossy(&key).to_string();
            let kind = u32le(&mut r)?;
            match (key.as_str(), value(&mut r, kind, 0)?) {
                ("general.architecture", Kept::Text(t)) => info.architecture = Some(t),
                ("general.name", Kept::Text(t)) => info.name = Some(t),
                ("general.size_label", Kept::Text(t)) => info.size_label = Some(t),
                ("general.file_type", Kept::Number(n)) => info.file_type = u32::try_from(n).ok(),
                ("general.parameter_count", Kept::Number(n)) => info.parameter_count = Some(n),
                ("split.count", Kept::Number(n)) => info.split_count = Some(n),
                ("split.no", Kept::Number(n)) => info.split_no = Some(n),
                (_, Kept::Number(n)) if key.ends_with(".context_length") || key.ends_with(".block_count") => numbers.push((key, n)),
                _ => {}
            }
        }
        // The architecture may come after the keys named for it, so those are matched at the end.
        if let Some(arch) = &info.architecture {
            let find = |suffix: &str| numbers.iter().find(|(k, _)| *k == format!("{arch}.{suffix}")).map(|(_, n)| *n);
            info.context_length = find("context_length");
            info.block_count = find("block_count");
        }
        info.quantization = info.file_type.and_then(file_type_name).map(str::to_string).or_else(|| quant_from_name(&shown));
        Ok(info)
    })();
    parsed.with_context(|| format!("{shown}: cannot read the GGUF header"))
}

/// One tensor of a model: its name and the bytes its data takes in the file.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub bytes: u64,
}

/// Every tensor of a model, from the headers of all its parts. A size is the distance to the
/// next tensor's data, so it includes the padding after the tensor.
pub fn tensors(first: &Path) -> Result<Vec<Tensor>> {
    let mut out = Vec::new();
    for p in parts(first)?.0 {
        out.extend(part_tensors(&p)?);
    }
    Ok(out)
}

fn part_tensors(path: &Path) -> Result<Vec<Tensor>> {
    let shown = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let file = fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let len = file.metadata()?.len();
    let mut r = BufReader::with_capacity(1 << 16, file);
    let parsed = (|| -> Result<Vec<Tensor>> {
        if take::<4>(&mut r)? != MAGIC {
            bail!("not a GGUF file");
        }
        let version = u32le(&mut r)?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} is not supported (2 and 3 are)");
        }
        let (count, metadata) = (u64le(&mut r)?, u64le(&mut r)?);
        let mut alignment = 32;
        for _ in 0..metadata {
            let n = u64le(&mut r)?;
            if n == 0 || n > KEEP {
                bail!("a metadata key of {n} bytes is not believable");
            }
            let mut key = vec![0u8; n as usize];
            r.read_exact(&mut key).context("the file ends inside its header")?;
            let kind = u32le(&mut r)?;
            if let (b"general.alignment", Kept::Number(a)) = (key.as_slice(), value(&mut r, kind, 0)?) {
                alignment = a.max(1);
            }
        }
        if count > 1 << 20 {
            bail!("{count} tensors is not believable");
        }
        let mut infos: Vec<(String, u64)> = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let n = u64le(&mut r)?;
            if n == 0 || n > KEEP {
                bail!("a tensor name of {n} bytes is not believable");
            }
            let mut name = vec![0u8; n as usize];
            r.read_exact(&mut name).context("the file ends inside its tensor list")?;
            let dims = u32le(&mut r)?;
            if dims > 8 {
                bail!("a tensor of {dims} dimensions is not believable");
            }
            skip(&mut r, u64::from(dims) * 8 + 4)?;
            infos.push((String::from_utf8_lossy(&name).to_string(), u64le(&mut r)?));
        }
        let start = r.stream_position()?.div_ceil(alignment) * alignment;
        let data = len.checked_sub(start).context("the file ends inside its header")?;
        let mut order: Vec<usize> = (0..infos.len()).collect();
        order.sort_by_key(|&i| infos[i].1);
        let mut bytes = vec![0; infos.len()];
        for (k, &i) in order.iter().enumerate() {
            bytes[i] = order.get(k + 1).map_or(data, |&j| infos[j].1).saturating_sub(infos[i].1);
        }
        Ok(infos.into_iter().zip(bytes).map(|((name, _), bytes)| Tensor { name, bytes }).collect())
    })();
    parsed.with_context(|| format!("{shown}: cannot read the tensor list"))
}

/// Every part of a model and their total size. `first` is the file itself, or the first part of
/// a split model (`…-00001-of-0000N.gguf`); the other parts must sit beside it.
pub fn parts(first: &Path) -> Result<(Vec<PathBuf>, u64)> {
    let name = first.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut paths = vec![first.to_path_buf()];
    if let Some(c) = Regex::new(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$").expect("static pattern").captures(&name) {
        let (no, count): (u32, u32) = (c[2].parse()?, c[3].parse()?);
        if no != 1 {
            bail!("{name} is part {no} of {count}; give the first part, {}-00001-of-{}.gguf", &c[1], &c[3]);
        }
        paths = (1..=count).map(|i| first.with_file_name(format!("{}-{i:05}-of-{}.gguf", &c[1], &c[3]))).collect();
    }
    let mut total = 0;
    for p in &paths {
        let meta = fs::metadata(p).ok().filter(|m| m.is_file()).with_context(|| format!("{} is missing", p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()))?;
        total += meta.len();
    }
    Ok((paths, total))
}

/// A file name without `.gguf` and without the split suffix: what parts of one model share.
pub fn stem(name: &str) -> String {
    let base = name.strip_suffix(".gguf").or_else(|| name.strip_suffix(".GGUF")).unwrap_or(name);
    Regex::new(r"-\d{5}-of-\d{5}$").expect("static pattern").replace(base, "").to_string()
}

/// Builders for small synthetic files, shared by the tests of the modules that read models.
#[cfg(test)]
pub mod testing {
    use std::path::PathBuf;

    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// One metadata entry: key, type number and the already encoded value.
    pub fn entry(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        text(&mut out, key);
        out.extend(kind.to_le_bytes());
        out.extend(value);
        out
    }

    pub fn string(key: &str, s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        text(&mut v, s);
        entry(key, 8, &v)
    }

    pub fn strings(key: &str, items: &[&str]) -> Vec<u8> {
        let mut v = 8u32.to_le_bytes().to_vec();
        v.extend((items.len() as u64).to_le_bytes());
        for i in items {
            text(&mut v, i);
        }
        entry(key, 9, &v)
    }

    /// A whole file: header, the entries, then bytes standing in for tensors.
    pub fn file(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend((entries.len() as u64).to_le_bytes());
        for e in entries {
            out.extend(e);
        }
        out.extend([0u8; 64]);
        out
    }

    /// A file with a tensor list: each tensor is a name and the bytes of its data, laid out in
    /// order after the header, every one starting on a 32-byte boundary.
    pub fn with_tensors(entries: &[Vec<u8>], tensors: &[(&str, u64)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((entries.len() as u64).to_le_bytes());
        for e in entries {
            out.extend(e);
        }
        let mut offset = 0u64;
        for (name, bytes) in tensors {
            text(&mut out, name);
            out.extend(1u32.to_le_bytes());
            out.extend(bytes.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += bytes.div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32 + offset as usize, 0);
        out
    }

    /// A small chat model header with a vocabulary that has to be stepped over.
    pub fn sample(file_type: u32) -> Vec<u8> {
        file(&[
            entry("tiny.context_length", 4, &8192u32.to_le_bytes()),
            string("general.architecture", "tiny"),
            string("general.name", "Tiny Test 1B"),
            entry("general.file_type", 4, &file_type.to_le_bytes()),
            strings("tokenizer.ggml.tokens", &["<s>", "hello", "world", ""]),
            entry("tokenizer.ggml.scores", 9, &[&6u32.to_le_bytes()[..], &3u64.to_le_bytes()[..], &[0u8; 12][..]].concat()),
            entry("general.parameter_count", 10, &1_000_000_000u64.to_le_bytes()),
            entry("tiny.block_count", 4, &12u32.to_le_bytes()),
            entry("other.context_length", 4, &1u32.to_le_bytes()),
        ])
    }

    /// A new empty folder under the system temp folder, unique to this test.
    pub fn folder(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("amd-ai-bench-test-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    #[test]
    fn header_is_read_and_arrays_are_stepped_over() {
        let dir = folder("gguf-read");
        let path = dir.join("tiny-test.gguf");
        fs::write(&path, sample(15)).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.version, info.tensor_count, info.metadata_count), (3, 2, 9));
        assert_eq!((info.architecture.as_deref(), info.name.as_deref()), (Some("tiny"), Some("Tiny Test 1B")));
        assert_eq!((info.file_type, info.quantization.as_deref()), (Some(15), Some("Q4_K_M")));
        // Keys after both arrays are still found, and another architecture's keys are not taken.
        assert_eq!((info.parameter_count, info.context_length, info.block_count), (Some(1_000_000_000), Some(8192), Some(12)));
        assert_eq!((info.split_count, info.split_no), (None, None));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_huge_array_costs_no_memory_and_the_name_fills_in_the_precision() {
        let dir = folder("gguf-huge");
        let path = dir.join("Model-8B-UD-Q5_K_M.gguf");
        // An array that claims a million 8-byte numbers the file does not hold is only stepped
        // over; reading stops cleanly at the next key instead of allocating.
        let huge = entry("tokenizer.huge", 9, &[&10u32.to_le_bytes()[..], &1_000_000u64.to_le_bytes()[..]].concat());
        fs::write(&path, file(&[string("general.architecture", "tiny"), huge, string("general.name", "never reached")])).unwrap();
        assert!(format!("{:#}", read(&path).unwrap_err()).contains("ends inside its header"));
        fs::write(&path, file(&[string("general.architecture", "tiny"), strings("tokenizer.ggml.tokens", &["a"; 500]), entry("split.count", 2, &3u16.to_le_bytes()), entry("split.no", 2, &0u16.to_le_bytes())])).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.file_type, info.quantization.as_deref(), info.split_count, info.split_no), (None, Some("UD-Q5_K_M"), Some(3), Some(0)));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_wrong_magic_number_is_refused_clearly() {
        let dir = folder("gguf-magic");
        let path = dir.join("weights.gguf");
        let mut bytes = sample(7);
        bytes[..4].copy_from_slice(b"GGML");
        fs::write(&path, &bytes).unwrap();
        let e = format!("{:#}", read(&path).unwrap_err());
        assert!(e.contains("weights.gguf") && e.contains("not a GGUF file") && !e.contains(&dir.display().to_string()), "{e}");
        bytes[..4].copy_from_slice(b"GGUF");
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        fs::write(&path, &bytes).unwrap();
        assert!(format!("{:#}", read(&path).unwrap_err()).contains("version 1 is not supported"));
        fs::write(&path, b"GG").unwrap();
        assert!(read(&path).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn split_models_list_every_part() {
        let dir = folder("gguf-split");
        for (i, len) in [(1, 10usize), (2, 20), (3, 5)] {
            fs::write(dir.join(format!("Big-Q8_0-{i:05}-of-00003.gguf")), vec![0u8; len]).unwrap();
        }
        let (paths, total) = parts(&dir.join("Big-Q8_0-00001-of-00003.gguf")).unwrap();
        assert_eq!((paths.len(), total), (3, 35));
        assert!(paths[2].ends_with("Big-Q8_0-00003-of-00003.gguf"));
        assert!(parts(&dir.join("Big-Q8_0-00002-of-00003.gguf")).unwrap_err().to_string().contains("give the first part"));
        fs::remove_file(dir.join("Big-Q8_0-00002-of-00003.gguf")).unwrap();
        assert!(parts(&dir.join("Big-Q8_0-00001-of-00003.gguf")).unwrap_err().to_string().contains("Big-Q8_0-00002-of-00003.gguf is missing"));
        fs::write(dir.join("one.gguf"), [0u8; 7]).unwrap();
        assert_eq!(parts(&dir.join("one.gguf")).unwrap().1, 7);
        assert_eq!((stem("Big-Q8_0-00001-of-00003.gguf"), stem("one.gguf")), ("Big-Q8_0".to_string(), "one".to_string()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tensor_list_is_read_from_every_part() {
        let dir = folder("gguf-tensors");
        let meta = [string("general.architecture", "tiny"), strings("tokenizer.ggml.tokens", &["a", "b"])];
        fs::write(dir.join("T-00001-of-00002.gguf"), with_tensors(&meta, &[("token_embd.weight", 100), ("per_layer_token_embd.weight", 64)])).unwrap();
        fs::write(dir.join("T-00002-of-00002.gguf"), with_tensors(&[], &[("blk.0.ffn_up.weight", 40)])).unwrap();
        let t = tensors(&dir.join("T-00001-of-00002.gguf")).unwrap();
        let got: Vec<(&str, u64)> = t.iter().map(|x| (x.name.as_str(), x.bytes)).collect();
        // The first tensor's size includes its padding up to the next 32-byte boundary.
        assert_eq!(got, vec![("token_embd.weight", 128), ("per_layer_token_embd.weight", 64), ("blk.0.ffn_up.weight", 64)]);
        // A file cut inside its tensor list is refused.
        fs::write(dir.join("cut.gguf"), &with_tensors(&[], &[("a", 10)])[..30]).unwrap();
        assert!(tensors(&dir.join("cut.gguf")).unwrap_err().to_string().contains("cut.gguf: cannot read the tensor list"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn precision_names() {
        assert_eq!((file_type_name(17), file_type_name(7), file_type_name(1), file_type_name(999)), (Some("Q5_K_M"), Some("Q8_0"), Some("F16"), None));
        assert_eq!(quant_from_name("qwen-8b-q4_k_m.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_from_name("Model.IQ4_XS-00001-of-00002.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(quant_from_name("model-f16.gguf").as_deref(), Some("F16"));
        assert_eq!(quant_from_name("model.gguf"), None);
    }
}
