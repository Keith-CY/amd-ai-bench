//! One number per result, for the board and for a headline.
//!
//! The score is the geometric mean of up to three speeds, each divided by what the first
//! machine on the board, a Radeon 8050S running Qwen3-8B Q4 on ROCm, measured on 2026-12-21:
//! generating, reading the prompt, and serving eight users at once. That machine scores about
//! 100. A part that was not measured is left out of the mean; generation speed is required.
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

/// The score of one model on one backend, or nothing when the ranked request was not measured.
pub fn cell(c: &Value) -> Option<f64> {
    let tier = &c["single"][TIER];
    let positive = |v: Option<f64>| v.filter(|x| x.is_finite() && *x > 0.0);
    let generate = positive(tier["output_token_throughput_per_user"]["median"].as_f64())?;
    let read = positive(tier["time_to_first_token"]["median"].as_f64()).map(|s| 2048.0 / s);
    let eight = positive(c["concurrency"]["8"]["aggregate"]["output_token_throughput"].as_f64());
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
}
