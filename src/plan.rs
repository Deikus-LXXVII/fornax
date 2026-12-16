use crate::efficiency::GPU_TIERS;
use crate::errors::{CapabilityValidationError, ToolResult, ValidationResult};
use crate::experiment_card::{normalize_digest, script_file_digest};
use crate::preflight::tier_hardware;
use crate::store::Store;
use serde_json::{json, Map, Value};
use std::path::Path;

pub const KNOWN_TIERS: [&str; 8] = ["T4", "L4", "G4", "A100", "H100", "CPU", "v6e1", "v5e1"];
pub const HIGH_MEM_TIERS: [&str; 3] = ["CPU", "T4", "A100"];
pub const VRAM_HEADROOM_FRACTION: f64 = 0.95;
pub const CAPACITY_WINDOW_HOURS: i64 = 168;
pub const CARD_HISTORY_LIMIT: i64 = 500;
pub const SIMILAR_LISTING_LIMIT: usize = 20;
pub const MIN_OBSERVATIONS_FOR_MEDIUM: usize = 2;
pub const MIN_OBSERVATIONS_FOR_HIGH: usize = 5;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanRequest {
    pub script_digest: Option<String>,
    pub accelerator_candidates: Vec<String>,
    pub expected_vram_gb: Option<f64>,
    pub steps: Option<i64>,
    pub project_id: Option<String>,
}

fn plan_error(code: &str, message: String, field: &str, requested: Value, allowed: Value, hint: &str) -> CapabilityValidationError {
    CapabilityValidationError::new(code, message, field, requested, allowed, hint)
}

fn normalize_tier(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.to_lowercase().starts_with('v') {
        trimmed.to_lowercase()
    } else {
        trimmed.to_uppercase()
    }
}

impl PlanRequest {
    pub fn from_arguments(args: &Map<String, Value>) -> ValidationResult<PlanRequest> {
        let text = |key: &str| args.get(key).and_then(Value::as_str).map(str::trim).filter(|value| !value.is_empty());
        let script_path = text("script_path");
        let digest_arg = text("script_digest");
        let project_id = text("project_id").map(str::to_string);
        if script_path.is_none() && digest_arg.is_none() && project_id.is_none() {
            return Err(plan_error(
                "invalid_parameter_value",
                "pass script_path, script_digest, or project_id so similar past runs can be found".to_string(),
                "script_path",
                Value::Null,
                json!("script_path | script_digest | project_id"),
                "Pass the local script path, its SHA-256 digest, or the project_id used at launch.",
            ));
        }
        let script_digest = match (digest_arg, script_path) {
            (Some(raw), _) => Some(normalize_digest(raw).ok_or_else(|| {
                plan_error(
                    "invalid_parameter_value",
                    "script_digest must be a SHA-256 hex digest".to_string(),
                    "script_digest",
                    json!(raw),
                    json!("64 hex characters, optionally prefixed with sha256:"),
                    "Pass the SHA-256 of the script file or use script_path.",
                )
            })?),
            (None, Some(path)) => Some(script_file_digest(Path::new(path)).map_err(|error| {
                plan_error(
                    "invalid_parameter_value",
                    format!("cannot read script_path: {}", error.kind()),
                    "script_path",
                    json!(path),
                    json!("readable local file"),
                    "Pass a local script path Fornax can read, or pass script_digest.",
                )
            })?),
            (None, None) => None,
        };
        let candidates: Vec<String> = match args.get("accelerator_candidates").and_then(Value::as_array) {
            Some(items) if !items.is_empty() => {
                let mut tiers: Vec<String> = Vec::new();
                for item in items {
                    let tier = normalize_tier(item.as_str().unwrap_or(""));
                    if !KNOWN_TIERS.contains(&tier.as_str()) {
                        return Err(plan_error(
                            "invalid_parameter_value",
                            format!("unknown accelerator candidate '{tier}'"),
                            "accelerator_candidates",
                            item.clone(),
                            json!(KNOWN_TIERS),
                            "Pass tiers from the allowed list.",
                        ));
                    }
                    if !tiers.contains(&tier) {
                        tiers.push(tier);
                    }
                }
                tiers
            }
            _ => GPU_TIERS.iter().map(|tier| tier.to_string()).collect(),
        };
        let expected_vram_gb = match args.get("expected_vram_gb") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_f64().filter(|number| number.is_finite() && *number > 0.0) {
                Some(number) => Some(number),
                None => {
                    return Err(plan_error(
                        "invalid_parameter_value",
                        "expected_vram_gb must be a number > 0".to_string(),
                        "expected_vram_gb",
                        value.clone(),
                        json!("number > 0"),
                        "Estimate peak VRAM per GPU in GB.",
                    ))
                }
            },
        };
        Ok(PlanRequest {
            script_digest,
            accelerator_candidates: candidates,
            expected_vram_gb,
            steps: args.get("steps").and_then(Value::as_i64).filter(|steps| *steps >= 1),
            project_id,
        })
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len() % 2 == 1 { values[middle] } else { (values[middle - 1] + values[middle]) / 2.0 })
}

fn round_to(value: f64, places: i32) -> f64 {
    let factor = 10f64.powi(places);
    (value * factor).round() / factor
}

fn card_text<'a>(card: &'a Value, key: &str) -> &'a str {
    card.get(key).and_then(Value::as_str).unwrap_or("")
}

fn card_tier(card: &Value) -> String {
    normalize_tier(card_text(card, "accelerator"))
}

fn confidence_for(observations: usize, digest_matched: bool) -> &'static str {
    let level = if observations >= MIN_OBSERVATIONS_FOR_HIGH {
        2
    } else if observations >= MIN_OBSERVATIONS_FOR_MEDIUM {
        1
    } else {
        0
    };
    let capped = if digest_matched { level } else { level.min(1) };
    ["low", "medium", "high"][capped]
}

struct SimilarRuns {
    cards: Vec<Value>,
    basis: &'static str,
    digest_matched: bool,
}

fn select_similar(cards: &[Value], request: &PlanRequest) -> SimilarRuns {
    let by_digest: Vec<Value> = match &request.script_digest {
        Some(digest) => cards.iter().filter(|card| card_text(card, "script_digest") == digest).cloned().collect(),
        None => Vec::new(),
    };
    let digest_count = by_digest.len();
    if digest_count >= MIN_OBSERVATIONS_FOR_MEDIUM || request.project_id.is_none() {
        let basis = if digest_count == 0 { "none" } else { "script_digest" };
        return SimilarRuns { cards: by_digest, basis, digest_matched: digest_count > 0 };
    }
    let project = request.project_id.as_deref().unwrap_or("");
    let mut combined = by_digest;
    for card in cards {
        let already = combined.iter().any(|picked| card_text(picked, "experiment_id") == card_text(card, "experiment_id"));
        if !already && card_text(card, "project_id") == project {
            combined.push(card.clone());
        }
    }
    let basis = match (digest_count, combined.len()) {
        (0, 0) => "none",
        (0, _) => "project",
        _ => "script_digest+project",
    };
    SimilarRuns { cards: combined, basis, digest_matched: digest_count > 0 && basis == "script_digest" }
}

struct CandidateFacts {
    json: Value,
    expected_cu: Option<f64>,
    has_estimate: bool,
    hourly_rate: Option<f64>,
    success_ratio: f64,
    high_mem_majority: bool,
    observations: usize,
    confidence: &'static str,
    duration_sec: Option<f64>,
}

fn evaluate_candidate(
    tier: &str,
    similar: &SimilarRuns,
    request: &PlanRequest,
    required_vram_gb: Option<f64>,
    rates: &Value,
    capacity: &Value,
    warnings: &mut Vec<String>,
) -> CandidateFacts {
    let on_tier: Vec<&Value> = similar.cards.iter().filter(|card| card_tier(card) == tier).collect();
    let succeeded: Vec<&Value> = on_tier.iter().copied().filter(|card| card_text(card, "outcome") == "succeeded").collect();
    let observations = succeeded.len();

    let scaled_per_step: Vec<f64> = succeeded
        .iter()
        .filter_map(|card| {
            let steps = card.get("steps").and_then(Value::as_f64).filter(|steps| *steps > 0.0)?;
            let duration = card.get("duration_sec").and_then(Value::as_f64).filter(|duration| *duration > 0.0)?;
            Some(duration / steps)
        })
        .collect();
    let mut durations: Vec<f64> = succeeded
        .iter()
        .filter_map(|card| card.get("duration_sec").and_then(Value::as_f64).filter(|duration| *duration > 0.0))
        .collect();
    let duration_range = (durations.len() >= 2).then(|| {
        let lowest = durations.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = durations.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        json!([lowest.round(), highest.round()])
    });
    let scaled = request.steps.is_some() && !scaled_per_step.is_empty();
    let duration_sec = match (request.steps, scaled) {
        (Some(steps), true) => median(&mut scaled_per_step.clone()).map(|per_step| (per_step * steps as f64).round()),
        _ => median(&mut durations).map(f64::round),
    };

    let hourly_rate = rates.get(tier).and_then(Value::as_f64);
    let expected_cu = match (duration_sec, hourly_rate) {
        (Some(duration), Some(rate)) => Some(round_to(rate * duration / 3600.0, 2)),
        (Some(_), None) if !scaled => {
            let mut observed: Vec<f64> = succeeded.iter().filter_map(|card| card.get("estimated_cu").and_then(Value::as_f64)).collect();
            median(&mut observed).map(|value| round_to(value, 2))
        }
        _ => None,
    };

    let tier_vram = tier_hardware(tier).0;
    let fits_vram = match (required_vram_gb, tier_vram) {
        (Some(required), Some(available)) => required <= available * VRAM_HEADROOM_FRACTION,
        (Some(_), None) => tier != "CPU",
        (None, _) => true,
    };

    let failed_like = |outcome: &str| on_tier.iter().filter(|card| card_text(card, "outcome") == outcome).count();
    for (outcome, label) in [("session_lost", "ended with session_lost"), ("failed", "failed")] {
        let count = failed_like(outcome);
        if count > 0 {
            warnings.push(format!("{count} similar run(s) on {tier} {label}; that tier may be unreliable for this script."));
        }
    }
    if on_tier.iter().any(|card| card.pointer("/diagnosis/kind").and_then(Value::as_str) == Some("cuda_oom")) {
        warnings.push(format!("A similar run on {tier} hit cuda_oom; lower the batch size or choose a larger tier."));
    }

    let tier_capacity = capacity
        .as_array()
        .and_then(|tiers| tiers.iter().find(|entry| entry["accelerator"].as_str() == Some(tier)))
        .map(|entry| {
            json!({
                "success_ratio": entry["success_ratio"],
                "avg_wait_sec": entry["avg_wait_sec"],
                "busyness": entry["busyness"],
                "attempts": entry["attempts"],
            })
        });
    if tier_capacity.as_ref().is_some_and(|entry| entry["busyness"] == "high") {
        warnings.push(format!("{tier} was busy in the last {CAPACITY_WINDOW_HOURS} h; allocation may wait or fail."));
    }
    let success_ratio = tier_capacity.as_ref().and_then(|entry| entry["success_ratio"].as_f64()).unwrap_or(0.0);

    let high_mem_votes = succeeded.iter().filter(|card| card.get("high_mem").and_then(Value::as_bool) == Some(true)).count();
    let confidence = confidence_for(observations, similar.digest_matched);

    let mut entry = json!({
        "accelerator": tier,
        "expected_duration_sec": duration_sec,
        "expected_cu": expected_cu,
        "fits_vram": fits_vram,
        "observations": observations,
        "confidence": confidence,
        "hourly_rate_cu": hourly_rate,
        "capacity": tier_capacity,
    });
    if let Some(range) = duration_range {
        entry["expected_duration_range_sec"] = range;
    }
    CandidateFacts {
        json: entry,
        expected_cu,
        has_estimate: duration_sec.is_some() && expected_cu.is_some(),
        hourly_rate,
        success_ratio,
        high_mem_majority: observations > 0 && high_mem_votes * 2 > observations,
        observations,
        confidence,
        duration_sec,
    }
}

fn pick_recommendation(facts: &[CandidateFacts]) -> Option<(usize, String)> {
    let fitting: Vec<usize> = (0..facts.len()).filter(|index| facts[*index].json["fits_vram"] == true).collect();
    let estimated = fitting
        .iter()
        .copied()
        .filter(|index| facts[*index].has_estimate)
        .min_by(|left, right| {
            let (a, b) = (&facts[*left], &facts[*right]);
            a.expected_cu
                .unwrap_or(f64::MAX)
                .total_cmp(&b.expected_cu.unwrap_or(f64::MAX))
                .then(b.success_ratio.total_cmp(&a.success_ratio))
                .then(a.duration_sec.unwrap_or(f64::MAX).total_cmp(&b.duration_sec.unwrap_or(f64::MAX)))
        });
    if let Some(index) = estimated {
        let chosen = &facts[index];
        let reason = format!(
            "Cheapest fitting tier by past runs: about {} CU over about {} s from {} similar run(s), {} confidence.",
            chosen.expected_cu.unwrap_or_default(),
            chosen.duration_sec.unwrap_or_default(),
            chosen.observations,
            chosen.confidence
        );
        return Some((index, reason));
    }
    let by_rate = fitting
        .iter()
        .copied()
        .filter(|index| facts[*index].hourly_rate.is_some())
        .min_by(|left, right| {
            facts[*left]
                .hourly_rate
                .unwrap_or(f64::MAX)
                .total_cmp(&facts[*right].hourly_rate.unwrap_or(f64::MAX))
                .then(facts[*right].success_ratio.total_cmp(&facts[*left].success_ratio))
        });
    if let Some(index) = by_rate {
        let reason = format!(
            "No finished similar run on a fitting tier, so tiers are ranked by hourly rate only ({} CU/h). Duration and total CU are unknown.",
            facts[index].hourly_rate.unwrap_or_default()
        );
        return Some((index, reason));
    }
    fitting.first().map(|index| {
        (*index, "No similar runs and no current rates; first fitting candidate in the order given.".to_string())
    })
}

pub fn plan_job(store: &Store, request: &PlanRequest, now: f64) -> ToolResult<Value> {
    let cards = store.list_experiment_cards(CARD_HISTORY_LIMIT)?;
    let similar = select_similar(&cards, request);
    let rates = store
        .latest_usage()?
        .map(|usage| usage["rates_cu_per_hour"].clone())
        .unwrap_or_else(|| json!({}));
    let capacity = store.capacity_summary(CAPACITY_WINDOW_HOURS, now)?["tiers"].clone();

    let mut warnings: Vec<String> = Vec::new();
    let observed_peak = similar
        .cards
        .iter()
        .filter_map(|card| card.get("observed_peak_vram_gb").and_then(Value::as_f64))
        .fold(None, |peak: Option<f64>, value| Some(peak.map_or(value, |current| current.max(value))));
    let required_vram_gb = request.expected_vram_gb.or(observed_peak);
    if required_vram_gb.is_none() {
        warnings.push("No VRAM requirement given or observed; fits_vram was not checked.".to_string());
    }
    let finished_similar = similar.cards.iter().filter(|card| card_text(card, "outcome") == "succeeded").count();
    if similar.cards.is_empty() {
        warnings.push("No similar past runs found; durations and CU are unknown and confidence is low.".to_string());
    } else if finished_similar < MIN_OBSERVATIONS_FOR_MEDIUM {
        warnings.push(format!(
            "Only {finished_similar} finished similar run(s); fewer than {MIN_OBSERVATIONS_FOR_MEDIUM} observations means low confidence."
        ));
    }
    if similar.basis == "project" || similar.basis == "script_digest+project" {
        warnings.push("Some similar runs matched by project, not by identical script; confidence is capped at medium.".to_string());
    }

    let facts: Vec<CandidateFacts> = request
        .accelerator_candidates
        .iter()
        .map(|tier| evaluate_candidate(tier, &similar, request, required_vram_gb, &rates, &capacity, &mut warnings))
        .collect();
    if rates.as_object().is_none_or(Map::is_empty) {
        warnings.push("No stored CU rates; run fornax_usage once so rates are recorded.".to_string());
    }

    let recommendation = match pick_recommendation(&facts) {
        Some((index, reason)) => {
            let tier = request.accelerator_candidates[index].as_str();
            json!({
                "accelerator": tier,
                "high_mem": HIGH_MEM_TIERS.contains(&tier) && facts[index].high_mem_majority,
                "reason": reason,
            })
        }
        None => {
            warnings.push("No candidate fits the VRAM requirement; widen accelerator_candidates or lower expected_vram_gb.".to_string());
            Value::Null
        }
    };

    warnings.sort();
    warnings.dedup();
    let similar_ids: Vec<Value> = similar
        .cards
        .iter()
        .filter_map(|card| card.get("experiment_id").cloned())
        .take(SIMILAR_LISTING_LIMIT)
        .collect();
    Ok(json!({
        "recommendation": recommendation,
        "candidates": facts.iter().map(|fact| fact.json.clone()).collect::<Vec<_>>(),
        "similar_experiments": similar_ids,
        "warnings": warnings,
        "similarity": {
            "basis": similar.basis,
            "matched_runs": similar.cards.len(),
            "script_digest": request.script_digest,
            "required_vram_gb": required_vram_gb,
        },
    }))
}
