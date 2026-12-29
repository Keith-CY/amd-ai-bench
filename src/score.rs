//! One number per result, for the board and for a headline.
//!
//! The score is the geometric mean of up to three speeds, each divided by what the first
//! machine on the board, a Radeon 8050S running Qwen3-8B Q4 on ROCm, measured on 2026-12-21:
//! generating, reading the prompt, and serving eight users at once. That machine scores about
//! 100. A part that was not measured is left out of the mean; generation speed is required.
//! Eight users that failed (the level failed, or the scan stopped at a failure before it) count
//! as half the most the engine served to fewer users: a server that turns users away scores
//! lower than one that serves them slowly, not higher, as it would if the part were left out.
//! Eight users with too few requests in the measured window to give a total are left out, and
//! the cell says so.
//!
//! Scores of the same model compare machines. Scores of different models on one machine say
//! which is quicker there, not which machine is better.

use serde_json::Value;

/// Tokens per second generated for one user at 2,048 in / 256 out.
pub const REFERENCE_GENERATE: f64 = 40.7;
/// Prompt tokens read per second: 2,048 tokens over 1.73 s to the first token.
pub const REFERENCE_READ: f64 = 1184.0;
/// Tokens per second in total with eight users.
pub const REFERENCE_EIGHT_USERS: f64 = 76.0;
const TIER: &str = "2048/256";
/// What a failed eight-user part keeps of the most the engine served to fewer users.
pub const FAILED_EIGHT_SHARE: f64 = 0.5;

fn positive(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite() && *x > 0.0)
}

/// When serving eight users failed: the tokens per second the score counts for them, and why.
/// Nothing when eight users were served, or not tried.
pub fn failed_eight(c: &Value) -> Option<(f64, String)> {
    let levels = c["concurrency"].as_object()?;
    let failed = |v: &Value| v["status"] == "failed";
    let eight = levels.get("8");
    let stopped_before = eight.is_none() && levels.iter().any(|(k, v)| failed(v) && k.parse::<u32>().is_ok_and(|n| n < 8));
    if !(eight.is_some_and(failed) || stopped_before) {
        return None;
    }
    let best = levels
        .iter()
        .filter(|(k, v)| !failed(v) && k.parse::<u32>().is_ok_and(|n| n < 8))
        .filter_map(|(k, v)| Some((crate::load::total(k, v)?, k.clone())))
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let (base, from) = match best {
        Some((v, k)) => (v, format!("{k} user{}", if k == "1" { "" } else { "s" })),
        None => (positive(c["single"][TIER]["output_token_throughput_per_user"]["median"].as_f64())?, "one user at a time".to_string()),
    };
    let counted = base * FAILED_EIGHT_SHARE;
    Some((counted, format!("eight users failed: the score counts {counted:.1} tokens/s for them, half of the {base:.1} served to {from}")))
}

/// Why the score of a cell is not the plain mean of its parts, when it is not.
pub fn note(c: &Value) -> Option<String> {
    if let Some((_, why)) = failed_eight(c) {
        return Some(why);
    }
    crate::load::too_few("8", &c["concurrency"]["8"]).then(|| "eight users: too few requests ended inside the measured window to give a total, so the score leaves that part out".to_string())
}

/// The score of one model on one backend, or nothing when the ranked request was not measured.
pub fn cell(c: &Value) -> Option<f64> {
    let tier = &c["single"][TIER];
    let generate = positive(tier["output_token_throughput_per_user"]["median"].as_f64())?;
    let read = positive(tier["time_to_first_token"]["median"].as_f64()).map(|s| 2048.0 / s);
    let eight = crate::load::total("8", &c["concurrency"]["8"]).or_else(|| failed_eight(c).map(|(v, _)| v));
    let parts: Vec<f64> = [Some(generate / REFERENCE_GENERATE), read.map(|r| r / REFERENCE_READ), eight.map(|e| e / REFERENCE_EIGHT_USERS)].into_iter().flatten().collect();
    let mean = (parts.iter().map(|p| p.ln()).sum::<f64>() / parts.len() as f64).exp();
    Some((mean * 1000.0).round() / 10.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_reference_machine_scores_one_hundred() {
        let c = json!({"single": {"2048/256": {"output_token_throughput_per_user": {"median": 40.7}, "time_to_first_token": {"median": 1.73}}}, "concurrency": {"8": {"aggregate": {"output_token_throughput": 76.0}}}});
        assert!((cell(&c).unwrap() - 100.0).abs() < 0.2);
        let twice = json!({"single": {"2048/256": {"output_token_throughput_per_user": {"median": 81.4}, "time_to_first_token": {"median": 0.865}}}, "concurrency": {"8": {"aggregate": {"output_token_throughput": 152.0}}}});
        assert!((cell(&twice).unwrap() - 200.0).abs() < 0.4);
        // Without the eight-user test the mean is over what was measured.
        let partial = json!({"single": {"2048/256": {"output_token_throughput_per_user": {"median": 81.4}, "time_to_first_token": {"median": 0.865}}}});
        assert!((cell(&partial).unwrap() - 200.0).abs() < 0.4);
        assert_eq!(cell(&json!({"single": {}})), None);
    }

    #[test]
    fn eight_users_that_failed_lower_the_score() {
        let single = json!({"2048/256": {"output_token_throughput_per_user": {"median": 81.4}, "time_to_first_token": {"median": 0.865}}});
        let level = |t: f64| json!({"status": "complete", "aggregate": {"output_token_throughput": t}});
        let failed = json!({"status": "failed", "aggregate": {"output_token_throughput": null}});
        // The eight-user level failed: it counts as half the best of the levels below it.
        let c = json!({"single": single, "concurrency": {"1": level(60.0), "4": level(152.0), "8": failed}});
        let (counted, why) = failed_eight(&c).unwrap();
        assert_eq!(counted, 76.0);
        assert!(why.contains("half of the 152.0 served to 4 users"), "{why}");
        let with = cell(&c).unwrap();
        assert!((with - 158.7).abs() < 0.2, "{with}");
        assert!(with < cell(&json!({"single": single})).unwrap(), "leaving the part out would score higher");
        // The scan stopped at four users, so eight were never tried: the same.
        let c = json!({"single": single, "concurrency": {"1": level(60.0), "4": failed}});
        assert!(failed_eight(&c).unwrap().1.ends_with("half of the 60.0 served to 1 user"), "{:?}", failed_eight(&c));
        // No level served anyone: half the one-user speed.
        let c = json!({"single": single, "concurrency": {"1": failed}});
        assert_eq!(failed_eight(&c).unwrap().0, 40.7);
        // Served, or not tried: no penalty.
        assert_eq!(failed_eight(&json!({"single": single, "concurrency": {"1": level(60.0), "8": level(152.0)}})), None);
        assert_eq!(failed_eight(&json!({"single": single, "concurrency": {"1": level(60.0), "4": level(100.0)}})), None);
        assert_eq!(failed_eight(&json!({"single": single})), None);
    }
}
