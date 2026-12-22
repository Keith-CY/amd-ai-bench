//! Quantization comparison: when two precisions of the same model family were run, the report
//! puts them side by side per backend. Nothing extra is measured; this reads the core results.

use crate::registry;
use crate::report::{backend_name, chart, esc, fmt, table};
use serde_json::{json, Value};

const TIER: &str = "2048/256";

/// Family, precision and weight size of a model, stored in each cell so a report can be
/// rebuilt later without the registry of the day.
pub fn describe(model_id: &str) -> Value {
    match registry::model(model_id) {
        Ok(m) => {
            let mut v = json!({"family": m.family, "quantization": m.quantization, "weights_gib": m.weights_gib()});
            // A model the user brought also says what it is: file names, size, checksums, header facts.
            for (k, x) in m.user.iter().flat_map(|u| u.info.as_object().into_iter().flatten()) {
                v[k.as_str()] = x.clone();
            }
            v
        }
        Err(_) => Value::Null,
    }
}

fn info(cell: &Value) -> Value {
    if cell["model_info"].is_object() {
        cell["model_info"].clone()
    } else {
        describe(cell["model"].as_str().unwrap_or(""))
    }
}

/// Report section. Empty unless at least two precisions of one family are among the cells.
pub fn section(cells: &[Value]) -> String {
    let known: Vec<(Value, &Value)> = cells.iter().map(|c| (info(c), c)).filter(|(i, _)| i["family"].is_string() && i["quantization"].is_string()).collect();
    let mut families: Vec<String> = Vec::new();
    for (i, _) in &known {
        let f = i["family"].as_str().unwrap_or("").to_string();
        if !families.contains(&f) {
            families.push(f);
        }
    }
    let mut h = String::new();
    for family in families {
        let mine: Vec<&(Value, &Value)> = known.iter().filter(|(i, _)| i["family"] == family.as_str()).collect();
        // Precisions from the smallest file to the largest.
        let mut precisions: Vec<(String, f64)> = Vec::new();
        for (i, _) in &mine {
            let q = i["quantization"].as_str().unwrap_or("").to_string();
            if !precisions.iter().any(|p| p.0 == q) {
                precisions.push((q, i["weights_gib"].as_f64().unwrap_or(0.0)));
            }
        }
        if precisions.len() < 2 {
            continue;
        }
        precisions.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut backends: Vec<String> = Vec::new();
        for (_, c) in &mine {
            let b = c["backend"].as_str().unwrap_or("").to_string();
            if !backends.contains(&b) {
                backends.push(b);
            }
        }
        let find = |backend: &str, precision: &str| mine.iter().find(|(i, c)| c["backend"] == backend && i["quantization"] == precision).map(|(_, c)| *c);
        let speed = |c: &Value| c["single"][TIER]["output_token_throughput_per_user"]["median"].as_f64();
        let wait = |c: &Value| c["single"][TIER]["time_to_first_token"]["median"].as_f64();
        let vram = |c: &Value| c["memory"]["vram_used_peak_gib"].as_f64();
        let cats: Vec<String> = precisions.iter().map(|p| p.0.clone()).collect();
        let pick = |f: &dyn Fn(&Value) -> Option<f64>| -> Vec<(String, Vec<Option<f64>>)> { backends.iter().map(|b| (backend_name(b), cats.iter().map(|q| find(b, q).and_then(f)).collect())).collect() };
        if h.is_empty() {
            h.push_str("<h2>Precision compared</h2><p class=sub>The same model at two quantization levels, on the same backend and settings. Speed and first-token wait are the medians of the 2,048 / 256 single-user request. Peak VRAM is the highest reading during the single-user and concurrency measurements of that cell.</p>");
        }
        h.push_str("<div class=grid>");
        h.push_str(&chart(&format!("{family}: generation speed by precision"), "Tokens per second after the first token. Higher is better.", "tokens/s", &cats, &pick(&speed)));
        h.push_str(&chart(&format!("{family}: wait for the first token by precision"), "Seconds from sending the request. Lower is better.", "s", &cats, &pick(&wait)));
        h.push_str(&chart(&format!("{family}: peak VRAM by precision"), "GiB in use at the highest reading. Lower leaves more room.", "GiB", &cats, &pick(&vram)));
        h.push_str("</div>");
        let mut rows: Vec<Vec<String>> = Vec::new();
        for b in &backends {
            let base = find(b, &cats[0]).and_then(speed);
            for (q, gib) in &precisions {
                let Some(c) = find(b, q) else { continue };
                let show = |v: Option<f64>| v.map_or("–".into(), fmt);
                let relative = match (speed(c), base) {
                    (Some(v), Some(b0)) if b0 > 0.0 => format!("{:.0}%", v / b0 * 100.0),
                    _ => "–".into(),
                };
                let state = if c["status"] == "complete" { "<span class=\"badge g\">measured</span>".to_string() } else { format!("<span class=\"badge c\">{}</span>", esc(c["failure"].as_str().unwrap_or("failed"))) };
                rows.push(vec![esc(&backend_name(b)), esc(q), esc(c["model"].as_str().unwrap_or("")), state, fmt(*gib), show(speed(c)), relative, show(wait(c)), show(vram(c))]);
            }
        }
        h.push_str("<div class=card>");
        h.push_str(&table(&["Backend", "Precision", "Model", "Result", "Weights, GiB", "Speed, tokens/s", &format!("Speed vs {}", cats[0]), "First token, s", "Peak VRAM, GiB"], &rows, 4));
        h.push_str("</div>");
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(model: &str, backend: &str, tps: f64, vram: f64) -> Value {
        json!({"model": model, "backend": backend, "status": "complete", "model_info": describe(model), "memory": {"vram_used_peak_gib": vram},
            "single": {"2048/256": {"output_token_throughput_per_user": {"median": tps}, "time_to_first_token": {"median": 1.5}}}})
    }

    #[test]
    fn registry_pair_is_one_family() {
        let (q4, q8) = (describe("qwen4-35b-a3b-q4"), describe("qwen4-35b-a3b-q8"));
        assert!(q4["family"].is_string() && q4["family"] == q8["family"] && q4["quantization"] != q8["quantization"]);
        assert!(q4["weights_gib"].as_f64().unwrap() < q8["weights_gib"].as_f64().unwrap());
        assert!(describe("qwen3-8b-q4")["family"].is_null() && describe("nope").is_null());
        assert_eq!(registry::expand_models(&["quant".into(), "qwen3-8b-q4".into(), "qwen4-35b-a3b-q8".into()]), ["qwen4-35b-a3b-q4", "qwen4-35b-a3b-q8", "qwen3-8b-q4"]);
    }

    #[test]
    fn pair_is_shown_side_by_side_per_backend() {
        let failed = json!({"model": "qwen4-35b-a3b-q8", "backend": "vulkan", "status": "failed", "failure": "out_of_memory", "single": {}, "memory": {}});
        let cells = [cell("qwen4-35b-a3b-q8", "rocm", 30.0, 61.5), cell("qwen4-35b-a3b-q4", "rocm", 40.0, 35.2), cell("qwen4-35b-a3b-q4", "vulkan", 50.0, 36.0), failed, cell("qwen3-8b-q4", "rocm", 80.0, 6.0)];
        let html = section(&cells);
        assert!(html.contains("qwen4-35b-a3b: generation speed by precision") && html.contains("Speed vs UD-Q4_K_M"));
        // The smaller file comes first, and the larger one is related to it on the same backend.
        assert!(html.find("UD-Q4_K_M").unwrap() < html.find("Q8_0").unwrap());
        assert!(html.contains("<td class=n>75%</td>") && html.contains("61.5") && html.contains("out_of_memory"));
        assert!(!html.contains("qwen3-8b-q4") && !html.contains("<script"));
    }

    #[test]
    fn one_precision_alone_shows_nothing() {
        assert_eq!(section(&[cell("qwen4-35b-a3b-q4", "rocm", 40.0, 35.2), cell("qwen4-35b-a3b-q4", "vulkan", 50.0, 36.0), cell("qwen3-8b-q4", "rocm", 80.0, 6.0)]), "");
        // Old results carry no model_info; the compiled-in registry fills it in.
        let mut old = [cell("qwen4-35b-a3b-q4", "rocm", 40.0, 35.2), cell("qwen4-35b-a3b-q8", "rocm", 30.0, 61.5)];
        for c in old.iter_mut() {
            c.as_object_mut().unwrap().remove("model_info");
        }
        assert!(section(&old).contains("Precision compared"));
    }
}
