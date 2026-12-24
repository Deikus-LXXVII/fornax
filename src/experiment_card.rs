use crate::capabilities::PRECISIONS;
use crate::colab::rate_key;
use crate::errors::{CapabilityValidationError, ValidationResult};
use crate::store::{Job, Store};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub const CARD_SCHEMA_VERSION: i64 = 2;
pub const MAX_SCRIPT_BYTES: u64 = 64 * 1024 * 1024;
pub const BALANCE_BRACKET_TOLERANCE_SEC: f64 = 240.0;

const META_FIELDS: [&str; 10] = [
    "experiment_id",
    "parent_experiment_id",
    "project_id",
    "thread_id",
    "precision",
    "micro_batch_size",
    "dataset_digest",
    "script_digest",
    "script_path",
    "high_mem",
];

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn script_file_digest(path: &Path) -> std::io::Result<String> {
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_SCRIPT_BYTES).read_to_end(&mut bytes)?;
    Ok(sha256_hex(&bytes))
}

pub fn normalize_digest(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed).to_lowercase();
    (hex.len() == 64 && hex.chars().all(|ch| ch.is_ascii_hexdigit())).then_some(hex)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExperimentMeta {
    pub experiment_id: Option<String>,
    pub parent_experiment_id: Option<String>,
    pub project_id: Option<String>,
    pub thread_id: Option<String>,
    pub precision: Option<String>,
    pub micro_batch_size: Option<i64>,
    pub dataset_digest: Option<String>,
    pub script_digest: Option<String>,
    pub script_path: Option<String>,
    pub high_mem: bool,
}

fn meta_error(code: &str, message: String, field: &str, requested: Value, allowed: Value, hint: String) -> CapabilityValidationError {
    CapabilityValidationError::new(code, message, &format!("experiment.{field}"), requested, allowed, hint)
}

fn meta_text(map: &Map<String, Value>, key: &str) -> ValidationResult<Option<String>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() && text.trim().chars().count() <= 200 => {
            Ok(Some(text.trim().to_string()))
        }
        Some(other) => Err(meta_error(
            "invalid_parameter_value",
            format!("experiment.{key} must be a non-empty string of at most 200 characters"),
            key,
            other.clone(),
            json!("non-empty string, at most 200 characters"),
            format!("Pass experiment.{key} as a short string or omit it."),
        )),
    }
}

impl ExperimentMeta {
    pub fn from_value(raw: Option<&Value>) -> ValidationResult<ExperimentMeta> {
        let Some(raw) = raw.filter(|value| !value.is_null()) else {
            return Ok(ExperimentMeta::default());
        };
        let Some(map) = raw.as_object() else {
            return Err(meta_error(
                "invalid_parameter_type",
                "experiment must be a JSON object".to_string(),
                "",
                raw.clone(),
                json!("object"),
                format!("Pass experiment as an object with optional fields: {}.", META_FIELDS.join(", ")),
            ));
        };
        if let Some(unknown) = map.keys().find(|key| !META_FIELDS.contains(&key.as_str())) {
            return Err(meta_error(
                "unknown_parameter",
                format!("unknown experiment field '{unknown}'"),
                unknown,
                json!(unknown),
                json!(META_FIELDS),
                format!("Allowed experiment fields: {}.", META_FIELDS.join(", ")),
            ));
        }
        let precision = match meta_text(map, "precision")? {
            Some(text) => {
                let lowered = text.to_lowercase();
                if !PRECISIONS.contains(&lowered.as_str()) {
                    return Err(meta_error(
                        "invalid_parameter_value",
                        format!("unsupported precision '{lowered}'"),
                        "precision",
                        json!(lowered),
                        json!(PRECISIONS),
                        format!("Choose one of: {}.", PRECISIONS.join(", ")),
                    ));
                }
                Some(lowered)
            }
            None => None,
        };
        let micro_batch_size = match map.get("micro_batch_size") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_i64().filter(|number| *number >= 1) {
                Some(number) => Some(number),
                None => {
                    return Err(meta_error(
                        "invalid_parameter_value",
                        "experiment.micro_batch_size must be an integer >= 1".to_string(),
                        "micro_batch_size",
                        value.clone(),
                        json!("integer >= 1"),
                        "Pass the per-step batch size as a positive integer.".to_string(),
                    ))
                }
            },
        };
        let script_digest = match meta_text(map, "script_digest")? {
            Some(text) => Some(normalize_digest(&text).ok_or_else(|| {
                meta_error(
                    "invalid_parameter_value",
                    "experiment.script_digest must be a SHA-256 hex digest".to_string(),
                    "script_digest",
                    json!(text),
                    json!("64 hex characters, optionally prefixed with sha256:"),
                    "Pass the SHA-256 of the script file, or pass script_path and let Fornax hash it.".to_string(),
                )
            })?),
            None => None,
        };
        let high_mem = match map.get("high_mem") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(meta_error(
                    "invalid_parameter_type",
                    "experiment.high_mem must be a boolean".to_string(),
                    "high_mem",
                    other.clone(),
                    json!("boolean"),
                    "Pass high_mem as true or false.".to_string(),
                ))
            }
        };
        Ok(ExperimentMeta {
            experiment_id: meta_text(map, "experiment_id")?,
            parent_experiment_id: meta_text(map, "parent_experiment_id")?,
            project_id: meta_text(map, "project_id")?,
            thread_id: meta_text(map, "thread_id")?,
            precision,
            micro_batch_size,
            dataset_digest: meta_text(map, "dataset_digest")?,
            script_digest,
            script_path: meta_text(map, "script_path")?,
            high_mem,
        })
    }

    pub fn resolve_script_digest(&self, command: &str) -> ValidationResult<String> {
        if let Some(digest) = &self.script_digest {
            return Ok(digest.clone());
        }
        if let Some(path) = &self.script_path {
            return script_file_digest(Path::new(path)).map_err(|error| {
                meta_error(
                    "invalid_parameter_value",
                    format!("cannot read experiment.script_path: {}", error.kind()),
                    "script_path",
                    json!(path),
                    json!("readable local file"),
                    "Pass a local script path Fornax can read, or pass script_digest instead.".to_string(),
                )
            });
        }
        Ok(sha256_hex(command.as_bytes()))
    }
}

pub fn launch_context(meta: &ExperimentMeta, job_id: &str, script_digest: &str, accelerator: &str) -> Value {
    let mut context = Map::new();
    context.insert("experiment_id".into(), json!(meta.experiment_id.clone().unwrap_or_else(|| job_id.to_string())));
    let optional: [(&str, Option<Value>); 6] = [
        ("parent_experiment_id", meta.parent_experiment_id.as_ref().map(|value| json!(value))),
        ("project_id", meta.project_id.as_ref().map(|value| json!(value))),
        ("thread_id", meta.thread_id.as_ref().map(|value| json!(value))),
        ("precision", meta.precision.as_ref().map(|value| json!(value))),
        ("micro_batch_size", meta.micro_batch_size.map(|value| json!(value))),
        ("dataset_digest", meta.dataset_digest.as_ref().map(|value| json!(value))),
    ];
    for (key, value) in optional {
        if let Some(value) = value {
            context.insert(key.into(), value);
        }
    }
    context.insert("script_digest".into(), json!(script_digest));
    context.insert("accelerator".into(), json!(accelerator));
    context.insert("high_mem".into(), json!(meta.high_mem));
    Value::Object(context)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct JobTelemetry {
    pub peak_vram_mb: Option<f64>,
    pub util_sum: f64,
    pub util_samples: u64,
    pub last_ts: f64,
}

impl JobTelemetry {
    pub fn from_json_text(text: &str) -> JobTelemetry {
        let Ok(value) = serde_json::from_str::<Value>(text) else {
            return JobTelemetry::default();
        };
        JobTelemetry {
            peak_vram_mb: value.get("peak_vram_mb").and_then(Value::as_f64),
            util_sum: value.get("util_sum").and_then(Value::as_f64).unwrap_or(0.0),
            util_samples: value.get("util_samples").and_then(Value::as_u64).unwrap_or(0),
            last_ts: value.get("last_ts").and_then(Value::as_f64).unwrap_or(0.0),
        }
    }

    pub fn to_json_text(&self) -> String {
        json!({
            "peak_vram_mb": self.peak_vram_mb,
            "util_sum": self.util_sum,
            "util_samples": self.util_samples,
            "last_ts": self.last_ts,
        })
        .to_string()
    }

    pub fn record(&mut self, ts: f64, util_pct: Option<f64>, vram_used_mb: Option<f64>) -> bool {
        if ts <= self.last_ts {
            return false;
        }
        let mut recorded = false;
        if let Some(util) = util_pct.filter(|value| value.is_finite()) {
            self.util_sum += util;
            self.util_samples += 1;
            recorded = true;
        }
        if let Some(vram) = vram_used_mb.filter(|value| value.is_finite() && *value >= 0.0) {
            self.peak_vram_mb = Some(self.peak_vram_mb.map_or(vram, |peak| peak.max(vram)));
            recorded = true;
        }
        if recorded {
            self.last_ts = ts;
        }
        recorded
    }

    pub fn peak_vram_gb(&self) -> Option<f64> {
        self.peak_vram_mb.map(|mb| (mb / 1024.0 * 100.0).round() / 100.0)
    }

    pub fn gpu_util_avg(&self) -> Option<f64> {
        (self.util_samples > 0).then(|| (self.util_sum / self.util_samples as f64 * 10.0).round() / 10.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuBasis {
    RateTimesTime,
    BalanceDelta,
    SharedVmEstimate,
}

impl CuBasis {
    pub fn as_str(self) -> &'static str {
        match self {
            CuBasis::RateTimesTime => "rate_x_time",
            CuBasis::BalanceDelta => "balance_delta",
            CuBasis::SharedVmEstimate => "shared_vm_estimate",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuEstimate {
    pub cu: f64,
    pub basis: CuBasis,
}

pub fn effective_hours(start: f64, end: f64, others: &[(f64, f64)]) -> f64 {
    if end <= start {
        return 0.0;
    }
    let mut boundaries = vec![start, end];
    for (other_start, other_end) in others {
        for bound in [*other_start, *other_end] {
            if bound > start && bound < end {
                boundaries.push(bound);
            }
        }
    }
    boundaries.sort_by(f64::total_cmp);
    boundaries.dedup();
    let seconds: f64 = boundaries
        .windows(2)
        .map(|segment| {
            let midpoint = (segment[0] + segment[1]) / 2.0;
            let concurrent = 1 + others.iter().filter(|(from, to)| *from <= midpoint && midpoint < *to).count();
            (segment[1] - segment[0]) / concurrent as f64
        })
        .sum();
    seconds / 3600.0
}

pub fn estimate_cu(
    rate_cu_per_hour: Option<f64>,
    start: f64,
    end: f64,
    others: &[(f64, f64)],
    balance_delta: Option<f64>,
) -> Option<CuEstimate> {
    let overlapping: Vec<(f64, f64)> = others.iter().copied().filter(|(from, to)| *from < end && *to > start).collect();
    if let Some(rate) = rate_cu_per_hour.filter(|rate| rate.is_finite() && *rate >= 0.0) {
        let basis = if overlapping.is_empty() { CuBasis::RateTimesTime } else { CuBasis::SharedVmEstimate };
        let cu = rate * effective_hours(start, end, &overlapping);
        return Some(CuEstimate { cu: (cu * 100.0).round() / 100.0, basis });
    }
    if overlapping.is_empty() {
        if let Some(delta) = balance_delta.filter(|delta| delta.is_finite() && *delta >= 0.0) {
            return Some(CuEstimate { cu: (delta * 100.0).round() / 100.0, basis: CuBasis::BalanceDelta });
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Succeeded,
    Failed,
    SessionLost,
    Stopped,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Succeeded => "succeeded",
            Outcome::Failed => "failed",
            Outcome::SessionLost => "session_lost",
            Outcome::Stopped => "stopped",
        }
    }

    pub fn from_event(event: &str, session_was_stopped: bool) -> Option<Outcome> {
        match event {
            "job_completed" => Some(Outcome::Succeeded),
            "job_failed" => Some(Outcome::Failed),
            "job_session_lost" if session_was_stopped => Some(Outcome::Stopped),
            "job_session_lost" => Some(Outcome::SessionLost),
            _ => None,
        }
    }
}

fn put_present(card: &mut Map<String, Value>, key: &str, value: Option<&Value>) {
    if let Some(value) = value.filter(|value| !value.is_null()) {
        card.insert(key.to_string(), value.clone());
    }
}

pub struct CardInput<'a> {
    pub job_id: &'a str,
    pub context: &'a Value,
    pub preflight: Option<&'a Value>,
    pub telemetry: &'a JobTelemetry,
    pub steps: Option<i64>,
    pub duration_sec: f64,
    pub outcome: Outcome,
    pub diagnosis: Option<&'a Value>,
    pub cu: Option<CuEstimate>,
}

pub fn build_card(input: &CardInput<'_>) -> Value {
    let context = input.context;
    let mut card = Map::new();
    card.insert("job_id".into(), json!(input.job_id));
    for key in ["experiment_id", "parent_experiment_id", "project_id", "thread_id", "script_digest", "dataset_digest"] {
        put_present(&mut card, key, context.get(key));
    }
    card.insert("accelerator".into(), context.get("accelerator").cloned().unwrap_or_else(|| json!("")));
    card.insert("high_mem".into(), json!(context.get("high_mem").and_then(Value::as_bool).unwrap_or(false)));
    let preflight_field = |key: &str| input.preflight.and_then(|preflight| preflight.get(key));
    put_present(&mut card, "precision", context.get("precision").or_else(|| preflight_field("precision")));
    put_present(&mut card, "micro_batch_size", context.get("micro_batch_size").or_else(|| preflight_field("micro_batch_size")));
    put_present(&mut card, "expected_vram_gb", preflight_field("expected_vram_gb"));
    card.insert("observed_peak_vram_gb".into(), json!(input.telemetry.peak_vram_gb()));
    card.insert("observed_gpu_util_avg".into(), json!(input.telemetry.gpu_util_avg()));
    if let Some(steps) = input.steps {
        card.insert("steps".into(), json!(steps));
    }
    card.insert("duration_sec".into(), json!(input.duration_sec));
    card.insert("estimated_cu".into(), json!(input.cu.map(|estimate| estimate.cu)));
    if let Some(estimate) = input.cu {
        card.insert("cu_estimate_basis".into(), json!(estimate.basis.as_str()));
    }
    card.insert("outcome".into(), json!(input.outcome.as_str()));
    put_present(&mut card, "diagnosis", input.diagnosis);
    Value::Object(card)
}

pub fn finished_card(store: &Store, job: &Job, event: &str, fallback_accelerator: &str, now: f64) -> Option<Value> {
    let stored = store.job_experiment_state(&job.job_id).ok().unwrap_or_default();
    let mut context = stored.experiment.unwrap_or_else(|| json!({}));
    let stopped_by_fornax = context.get("stopped_by_fornax").and_then(Value::as_bool).unwrap_or(false);
    let outcome = Outcome::from_event(event, stopped_by_fornax)?;
    if context.get("experiment_id").is_none() {
        context["experiment_id"] = json!(job.job_id);
    }
    if context.get("script_digest").is_none() {
        context["script_digest"] = json!(sha256_hex(job.command.as_bytes()));
    }
    if context.get("accelerator").and_then(Value::as_str).is_none_or(str::is_empty) {
        context["accelerator"] = json!(fallback_accelerator);
    }
    let start = job.created_at;
    let end = job.finished_at.unwrap_or(now).max(start);
    let rate_tier = rate_key(context["accelerator"].as_str().unwrap_or(""));
    let rate = store
        .latest_usage()
        .ok()
        .flatten()
        .and_then(|usage| usage["rates_cu_per_hour"].get(&rate_tier).and_then(Value::as_f64));
    let others = store.overlapping_job_windows(&job.session_name, &job.job_id, start, end, now).unwrap_or_default();
    let balance_delta = store.balance_delta_between(&job.job_id, start, end, BALANCE_BRACKET_TOLERANCE_SEC).ok().flatten();
    let cu = estimate_cu(rate, start, end, &others, balance_delta);
    let steps = job.total_steps.or(job.step);
    Some(build_card(&CardInput {
        job_id: &job.job_id,
        context: &context,
        preflight: stored.preflight.as_ref(),
        telemetry: &stored.telemetry,
        steps,
        duration_sec: (end - start).round(),
        outcome,
        diagnosis: job.diagnosis.as_ref(),
        cu,
    }))
}

pub fn merge_card_into_record(record: &mut Value, card: &Value) {
    let (Some(record_map), Some(card_map)) = (record.as_object_mut(), card.as_object()) else {
        return;
    };
    record_map.insert("schema".into(), json!(CARD_SCHEMA_VERSION));
    for (key, value) in card_map {
        record_map.insert(key.clone(), value.clone());
    }
}
