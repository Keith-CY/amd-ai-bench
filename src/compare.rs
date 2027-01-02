//! Put two finished runs side by side: the same model on the same backend, before and after a
//! change. A difference is only called one when the two runs' values do not overlap and the
//! medians differ by at least `FLOOR`. The lowest and highest value inside a run say how much
//! its requests differ from each other, which is less than two runs differ: on a Ryzen AI Max
//! 390, two runs of one NPU engine an hour apart were up to 7.5% apart on values whose own
//! spread was under 1%.

use serde_json::Value;

#[derive(Debug, PartialEq, Clone)]
pub struct Line {
    pub cell: String,
    pub what: String,
    pub before: (f64, f64, f64),
    pub after: (f64, f64, f64),
    /// After over before, minus one.
    pub change: f64,
    pub verdict: &'static str,
}

fn triple(s: &Value) -> Option<(f64, f64, f64)> {
    Some((s["median"].as_f64()?, s["min"].as_f64()?, s["max"].as_f64()?))
}

/// The smallest change of a median that is called one, as a share of the earlier value.
pub const FLOOR: f64 = 0.10;

/// "better" or "worse" when the two ranges do not touch and the medians are at least `floor`
/// apart, "no clear change" otherwise.
pub fn verdict(before: (f64, f64, f64), after: (f64, f64, f64), higher_is_better: bool, floor: f64) -> &'static str {
    let apart = (after.1 > before.2 || after.2 < before.1) && (after.0 / before.0 - 1.0).abs() >= floor;
    match (apart, (after.0 > before.0) == higher_is_better) {
        (false, _) => "no clear change",
        (true, true) => "better",
        (true, false) => "worse",
    }
}

fn numeric(key: &str) -> (u64, u64) {
    let mut p = key.split('/').map(|x| x.parse().unwrap_or(0));
    (p.next().unwrap_or(0), p.next().unwrap_or(0))
}

/// Every value both runs measured, in the order of the first run's cells.
pub fn lines(before: &Value, after: &Value, floor: f64) -> Vec<Line> {
    let mut out = Vec::new();
    let name = |c: &Value| format!("{}/{}", c["model"].as_str().unwrap_or("?"), c["backend"].as_str().unwrap_or("?"));
    let empty = Vec::new();
    for b in before["cells"].as_array().unwrap_or(&empty) {
        let Some(a) = after["cells"].as_array().unwrap_or(&empty).iter().find(|a| name(a) == name(b)) else { continue };
        let mut add = |what: String, x: &Value, y: &Value, higher: bool| {
            if let (Some(p), Some(q)) = (triple(x), triple(y)) {
                out.push(Line { cell: name(b), what, before: p, after: q, change: q.0 / p.0 - 1.0, verdict: verdict(p, q, higher, floor) });
            }
        };
        let mut tiers: Vec<&String> = b["single"].as_object().map(|m| m.keys().collect()).unwrap_or_default();
        tiers.sort_by_key(|k| numeric(k));
        for t in tiers {
            add(format!("{t} reply tokens/s"), &b["single"][t]["output_token_throughput_per_user"], &a["single"][t]["output_token_throughput_per_user"], true);
            add(format!("{t} first token s"), &b["single"][t]["time_to_first_token"], &a["single"][t]["time_to_first_token"], false);
        }
        let mut sizes: Vec<&String> = b["context"]["sizes"].as_object().map(|m| m.keys().collect()).unwrap_or_default();
        sizes.sort_by_key(|k| numeric(k));
        for s in sizes {
            for (kind, label) in [("cold", "first send"), ("cached", "sent again"), ("follow_up", "follow-up")] {
                add(format!("{s} in, {label}: first token s"), &b["context"]["sizes"][s][kind]["time_to_first_token"], &a["context"]["sizes"][s][kind]["time_to_first_token"], false);
            }
        }
        let mut levels: Vec<&String> = b["concurrency"].as_object().map(|m| m.keys().collect()).unwrap_or_default();
        levels.sort_by_key(|k| numeric(k));
        for l in levels {
            // A level has one total, so there is no spread to compare it with: 3% stands in for it.
            if let (Some(p), Some(q)) = (crate::load::total(l, &b["concurrency"][l]), crate::load::total(l, &a["concurrency"][l])) {
                let (x, y) = ((p, p * 0.97, p * 1.03), (q, q * 0.97, q * 1.03));
                out.push(Line { cell: name(b), what: format!("{l} at once, total tokens/s"), before: x, after: y, change: q / p - 1.0, verdict: verdict(x, y, true, floor) });
            }
        }
    }
    out
}

/// What else differs between the two runs, which a difference in the numbers may come from:
/// the tool, the machine's software and settings, and each shared cell's files and settings.
pub fn changes(before: &Value, after: &Value) -> Vec<String> {
    let text = |v: &Value| match v {
        Value::Null => None,
        Value::String(s) => Some(s.trim().to_string()).filter(|s| !s.is_empty()),
        Value::Array(a) => Some(a.iter().map(|x| x.as_str().map_or(x.to_string(), str::to_string)).collect::<Vec<_>>().join(", ")).filter(|s| !s.is_empty()),
        other => Some(other.to_string()),
    };
    let mut out = Vec::new();
    let mut check = |what: &str, x: &Value, y: &Value| {
        let (p, q) = (text(x), text(y));
        if p != q {
            out.push(format!("{what}: {} → {}", p.as_deref().unwrap_or("not recorded"), q.as_deref().unwrap_or("not recorded")));
        }
    };
    for (what, path) in [
        ("amd-ai-bench", "tool_version"),
        ("Measuring method", "method_version"),
        ("Preset", "preset"),
        ("Pinned engine", "engine_tag"),
        ("BIOS", "probe.system.bios_version"),
        ("Kernel", "probe.system.kernel"),
        ("Platform profile", "probe.system.platform_profile"),
        ("CPU governor", "probe.cpu.governor"),
        ("CPU energy preference", "probe.cpu.energy_performance_preference"),
        ("Mesa", "probe.software.mesa_package"),
        ("linux-firmware", "probe.software.linux_firmware_package"),
        ("VBIOS", "probe.gpus.0.vbios_version"),
        ("Dedicated GPU memory (bytes)", "probe.gpus.0.vram_total_bytes"),
        ("Shared GPU memory (bytes)", "probe.gpus.0.gtt_total_bytes"),
    ] {
        let at = |doc: &Value| {
            let mut v = doc.clone();
            for k in path.split('.') {
                v = match k.parse::<usize>() { Ok(i) => v[i].clone(), Err(_) => v[k].clone() };
            }
            v
        };
        check(what, &at(before), &at(after));
    }
    // Package power and a card's own power are different quantities, so their watts do not compare.
    let covers = |doc: &Value| Value::from(crate::sensors::power_words(crate::sensors::power_scope(doc)).1);
    check("What the power reading covers", &covers(before), &covers(after));
    let name =|c: &Value| format!("{}/{}", c["model"].as_str().unwrap_or("?"), c["backend"].as_str().unwrap_or("?"));
    let empty = Vec::new();
    for b in before["cells"].as_array().unwrap_or(&empty) {
        let Some(a) = after["cells"].as_array().unwrap_or(&empty).iter().find(|a| name(a) == name(b)) else { continue };
        check(&format!("{} settings and files (digest)", name(b)), &b["digest"], &a["digest"]);
        check(&format!("{} ROCm distribution", name(b)), &b["rocm_runtime"]["folder"], &a["rocm_runtime"]["folder"]);
        check(&format!("{} ROCm HIP library", name(b)), &b["rocm_runtime"]["hip_sha256"], &a["rocm_runtime"]["hip_sha256"]);
    }
    out
}

fn number(v: f64) -> String {
    if v.abs() >= 100.0 { format!("{v:.0}") } else if v.abs() >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") }
}

/// A Markdown table, one row per value.
pub fn table(lines: &[Line]) -> String {
    let mut s = String::from("| model / backend | what | before (lowest to highest) | after (lowest to highest) | change | verdict |\n|---|---|---:|---:|---:|---|\n");
    for l in lines {
        let range = |t: (f64, f64, f64)| format!("{} ({} to {})", number(t.0), number(t.1), number(t.2));
        s.push_str(&format!("| {} | {} | {} | {} | {:+.1}% | {} |\n", l.cell, l.what, range(l.before), range(l.after), l.change * 100.0, l.verdict));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_difference_inside_the_spread_is_not_called_one() {
        assert_eq!(verdict((44.5, 44.0, 45.0), (44.9, 44.6, 45.3), true, FLOOR), "no clear change");
        // Apart, but by less than two runs of the same thing differ.
        assert_eq!(verdict((91.1, 90.7, 91.4), (86.6, 86.3, 86.8), false, FLOOR), "no clear change");
        assert_eq!(verdict((91.1, 90.7, 91.4), (86.6, 86.3, 86.8), false, 0.03), "better");
        assert_eq!(verdict((44.5, 44.0, 45.0), (50.4, 50.0, 50.9), true, FLOOR), "better");
        assert_eq!(verdict((1.82, 1.80, 1.85), (5.01, 4.9, 5.1), false, FLOOR), "worse");
        assert_eq!(verdict((88.0, 86.9, 89.2), (0.4, 0.3, 0.5), false, FLOOR), "better");
    }

    #[test]
    fn cells_are_matched_by_model_and_backend_and_sizes_are_in_order() {
        let s = |m: f64| json!({"median": m, "min": m * 0.99, "max": m * 1.01});
        let run = |speed: f64, again: f64| json!({"cells": [{"model": "m", "backend": "npu",
            "single": {"2048/256": {"output_token_throughput_per_user": s(speed), "time_to_first_token": s(5.0)}, "512/128": {"output_token_throughput_per_user": s(speed), "time_to_first_token": s(1.5)}},
            "context": {"sizes": {"32768": {"cold": {"time_to_first_token": s(88.0)}, "cached": {"time_to_first_token": s(again)}}}},
            "concurrency": {"4": {"aggregate": {"output_token_throughput": 60.0}}}}, {"model": "other", "backend": "rocm", "single": {}}]});
        let l = lines(&run(14.0, 87.0), &run(14.05, 0.4), FLOOR);
        let what: Vec<&str> = l.iter().map(|x| x.what.as_str()).collect();
        assert_eq!(what, ["512/128 reply tokens/s", "512/128 first token s", "2048/256 reply tokens/s", "2048/256 first token s", "32768 in, first send: first token s", "32768 in, sent again: first token s", "4 at once, total tokens/s"]);
        assert_eq!(l.iter().map(|x| x.verdict).collect::<Vec<_>>(), ["no clear change", "no clear change", "no clear change", "no clear change", "no clear change", "better", "no clear change"]);
        assert!(table(&l).contains("| m/npu | 32768 in, sent again: first token s | 87.0 (86.1 to 87.9) | 0.40 (0.40 to 0.40) | -99.5% | better |"));
    }

    #[test]
    fn what_else_changed_between_two_runs_is_listed() {
        let run = |kernel: &str, mesa: Option<&str>, digest: &str| json!({"tool_version": "0.3.8", "probe": {"system": {"kernel": kernel}, "software": {"mesa_package": mesa}, "gpus": [{"vbios_version": "113"}]},
            "cells": [{"model": "m", "backend": "rocm", "digest": digest, "rocm_runtime": {"folder": "runtime-10.0.0-gfx1151"}}]});
        assert!(changes(&run("7.0.0", Some("26.0"), "aa"), &run("7.0.0", Some("26.0"), "aa")).is_empty());
        let c = changes(&run("7.0.0", Some("26.0"), "aa"), &run("7.0.1", None, "bb"));
        assert_eq!(c, ["Kernel: 7.0.0 → 7.0.1", "Mesa: 26.0 → not recorded", "m/rocm settings and files (digest): aa → bb"]);
        // A run on a chip with integrated graphics against one on a discrete card.
        let mut card = run("7.0.0", Some("26.0"), "aa");
        card["power"] = json!({"scope": "card"});
        let mut package = run("7.0.0", Some("26.0"), "aa");
        package["power"] = json!({"scope": "package"});
        assert_eq!(changes(&package, &card), ["What the power reading covers: package → card"]);
    }
}
