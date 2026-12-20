use crate::capabilities::validate_proc_pattern;
use crate::colab::rate_key;
use crate::delivery::ArtifactSpec;
use crate::errors::{CapabilityValidationError, ValidationResult};
use crate::experiment_card::ExperimentMeta;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

pub const BIG_GPU_TIERS: [&str; 3] = ["A100", "G4", "H100"];
pub const BIG_GPU_MIN_VRAM_FRACTION: f64 = 0.35;
pub const PRECISIONS: [&str; 6] = ["bf16", "fp16", "fp32", "fp8", "int4", "int8"];

pub fn tier_hardware(tier: &str) -> (Option<f64>, Option<f64>) {
    match tier {
        "A100" => (Some(80.0), Some(2039.0)),
        "G4" => (Some(96.0), None),
        "L4" => (Some(22.5), Some(300.0)),
        "T4" => (Some(15.0), None),
        "H100" => (Some(80.0), None),
        _ => (None, None),
    }
}

pub fn is_cpu_only(tiers: &[String]) -> bool {
    tiers.iter().all(|tier| tier == "CPU")
}

#[derive(Debug, Clone, PartialEq)]
pub struct QueuedLaunch {
    pub name: String,
    pub command: String,
    pub progress_path: String,
    pub log_path: String,
    pub proc_pattern: String,
    pub auto_stop: bool,
    pub disable_idle_watchdog: bool,
    pub artifacts: Option<Value>,
    pub experiment: Option<Value>,
}

const QUEUED_LAUNCH_FIELDS: [&str; 9] = [
    "name",
    "command",
    "progress_path",
    "log_path",
    "proc_pattern",
    "auto_stop",
    "disable_idle_watchdog",
    "artifacts",
    "experiment",
];

fn launch_error(code: &str, field: &str, requested: Value, allowed: Value, message: impl Into<String>) -> CapabilityValidationError {
    let message = message.into();
    CapabilityValidationError::new(code, message.clone(), field, requested, allowed, message)
}

fn optional_launch_string(map: &Map<String, Value>, key: &str, field_prefix: &str) -> ValidationResult<String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(launch_error(
            "invalid_parameter_type",
            &format!("{field_prefix}{key}"),
            other.clone(),
            json!("string"),
            format!("{field_prefix}{key} must be a string"),
        )),
    }
}

fn required_launch_string(map: &Map<String, Value>, key: &str, field_prefix: &str) -> ValidationResult<String> {
    match map.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.clone()),
        Some(Value::String(_)) | None | Some(Value::Null) => Err(launch_error(
            "invalid_parameter_value",
            &format!("{field_prefix}{key}"),
            map.get(key).cloned().unwrap_or(Value::Null),
            json!("non-empty string"),
            format!("{field_prefix}{key} must be a non-empty string"),
        )),
        Some(other) => Err(launch_error(
            "invalid_parameter_type",
            &format!("{field_prefix}{key}"),
            other.clone(),
            json!("string"),
            format!("{field_prefix}{key} must be a string"),
        )),
    }
}

fn optional_launch_bool(map: &Map<String, Value>, key: &str, default: bool, field_prefix: &str) -> ValidationResult<bool> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(launch_error(
            "invalid_parameter_type",
            &format!("{field_prefix}{key}"),
            other.clone(),
            json!("boolean"),
            format!("{field_prefix}{key} must be a boolean"),
        )),
    }
}

impl QueuedLaunch {
    pub fn parse_value(raw: &Value) -> ValidationResult<QueuedLaunch> {
        let Some(map) = raw.as_object() else {
            return Err(launch_error(
                "invalid_parameter_type",
                "launch",
                raw.clone(),
                json!("object"),
                "launch must be an object with fornax_launch_job fields excluding session and preflight",
            ));
        };
        QueuedLaunch::parse_map(map, false)
    }

    pub fn parse_map(map: &Map<String, Value>, ignore_session_and_preflight: bool) -> ValidationResult<QueuedLaunch> {
        let prefix = if ignore_session_and_preflight { "" } else { "launch." };
        for key in map.keys() {
            if ignore_session_and_preflight && matches!(key.as_str(), "session" | "preflight") {
                continue;
            }
            if !QUEUED_LAUNCH_FIELDS.contains(&key.as_str()) {
                return Err(launch_error(
                    "unknown_parameter",
                    &format!("{prefix}{key}"),
                    json!(key),
                    json!(QUEUED_LAUNCH_FIELDS),
                    format!("unknown field '{prefix}{key}'"),
                ));
            }
        }
        let name = required_launch_string(map, "name", prefix)?.trim().to_string();
        let command = required_launch_string(map, "command", prefix)?;
        let progress_path = optional_launch_string(map, "progress_path", prefix)?;
        let log_path = optional_launch_string(map, "log_path", prefix)?;
        let proc_pattern = validate_proc_pattern(&optional_launch_string(map, "proc_pattern", prefix)?)?;
        let auto_stop = optional_launch_bool(map, "auto_stop", true, prefix)?;
        let disable_idle_watchdog = optional_launch_bool(map, "disable_idle_watchdog", false, prefix)?;
        let artifacts = match map.get("artifacts") {
            None | Some(Value::Null) => None,
            Some(raw) => Some(ArtifactSpec::parse(raw)?.to_json()),
        };
        let experiment = match map.get("experiment") {
            None | Some(Value::Null) => None,
            Some(raw) => {
                let meta = ExperimentMeta::from_value(Some(raw))?;
                meta.resolve_script_digest(&command)?;
                Some(raw.clone())
            }
        };
        Ok(QueuedLaunch {
            name,
            command,
            progress_path,
            log_path,
            proc_pattern,
            auto_stop,
            disable_idle_watchdog,
            artifacts,
            experiment,
        })
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("name".to_string(), json!(self.name));
        map.insert("command".to_string(), json!(self.command));
        map.insert("progress_path".to_string(), json!(self.progress_path));
        map.insert("log_path".to_string(), json!(self.log_path));
        map.insert("proc_pattern".to_string(), json!(self.proc_pattern));
        map.insert("auto_stop".to_string(), json!(self.auto_stop));
        map.insert("disable_idle_watchdog".to_string(), json!(self.disable_idle_watchdog));
        if let Some(artifacts) = &self.artifacts {
            map.insert("artifacts".to_string(), artifacts.clone());
        }
        if let Some(experiment) = &self.experiment {
            map.insert("experiment".to_string(), experiment.clone());
        }
        Value::Object(map)
    }

    pub fn from_stored(raw: &str) -> Option<QueuedLaunch> {
        let value: Value = serde_json::from_str(raw).ok()?;
        QueuedLaunch::parse_value(&value).ok()
    }
}

pub fn request_hash(
    session: &str,
    tiers: &[String],
    high_mem: bool,
    async_wait: bool,
    max_wait_sec: i64,
    poll_interval_sec: i64,
) -> String {
    request_hash_with_launch(session, tiers, high_mem, async_wait, max_wait_sec, poll_interval_sec, None)
}

pub fn request_hash_with_launch(
    session: &str,
    tiers: &[String],
    high_mem: bool,
    async_wait: bool,
    max_wait_sec: i64,
    poll_interval_sec: i64,
    launch: Option<&QueuedLaunch>,
) -> String {
    let canonical = json!({
        "session": session,
        "tiers": tiers,
        "high_mem": high_mem,
        "async_wait": async_wait,
        "max_wait_sec": max_wait_sec,
        "poll_interval_sec": poll_interval_sec,
        "launch": launch.map(QueuedLaunch::to_json),
    })
    .to_string();
    let digest = Sha256::digest(canonical.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn spec_entries(tiers: &[String], rates: &Value) -> Vec<Value> {
    tiers
        .iter()
        .map(|tier| {
            let (vram_gb, bandwidth_gb_s) = tier_hardware(tier);
            json!({
                "tier": tier,
                "vram_gb": vram_gb,
                "bandwidth_gb_s": bandwidth_gb_s,
                "est_cu_per_hour": rates.get(rate_key(tier)).and_then(Value::as_f64),
            })
        })
        .collect()
}

pub fn checklist(tiers: &[String]) -> Vec<String> {
    if is_cpu_only(tiers) {
        return vec![
            "Confirm all job scripts were reviewed with Claude before requesting this CPU VM.".to_string(),
            "Confirm the task is genuinely CPU-appropriate and does not need a GPU.".to_string(),
            "Confirm the work is parallelized across all available CPU cores.".to_string(),
            "Confirm inputs are staged cleanly (local /content, not a slow mount) so the VM time is not wasted.".to_string(),
            "Call fornax_wait_gpu again with the same parameters, this confirm_token, and a preflight object (expected_cpu_workers, workload_summary).".to_string(),
        ];
    }
    vec![
        "Confirm all job scripts were reviewed with Claude before requesting this GPU VM.".to_string(),
        "Confirm ONLY if the job is fully planned, staged, and tuned so it does not leave GPU compute or VRAM on the table.".to_string(),
        "Micro-batch is packed for the target VRAM (not a tiny batch hidden behind large grad accumulation).".to_string(),
        "No unnecessary gradient_checkpointing on 80-96 GB GPUs.".to_string(),
        "DataLoader uses enough workers and the dataset is staged to /content or /dev/shm.".to_string(),
        "bf16 and fused ops (fused optimizer, torch.compile) are enabled where they apply.".to_string(),
        "Call fornax_wait_gpu again with the same parameters, this confirm_token, and a preflight object (micro_batch_size, grad_accum_steps, expected_vram_gb, gradient_checkpointing, precision, why_not_smaller_tier).".to_string(),
    ]
}

#[derive(Debug, Clone, PartialEq)]
pub struct Preflight {
    pub micro_batch_size: Option<i64>,
    pub grad_accum_steps: Option<i64>,
    pub expected_vram_gb: Option<f64>,
    pub gradient_checkpointing: Option<bool>,
    pub precision: Option<String>,
    pub why_not_smaller_tier: Option<String>,
    pub expected_cpu_workers: Option<i64>,
    pub workload_summary: Option<String>,
    pub acknowledge_underuse: bool,
}

impl Preflight {
    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        let mut put = |key: &str, value: Value| {
            if !value.is_null() {
                map.insert(key.to_string(), value);
            }
        };
        put("micro_batch_size", json!(self.micro_batch_size));
        put("grad_accum_steps", json!(self.grad_accum_steps));
        put("expected_vram_gb", json!(self.expected_vram_gb));
        put("gradient_checkpointing", json!(self.gradient_checkpointing));
        put("precision", json!(self.precision));
        put("why_not_smaller_tier", json!(self.why_not_smaller_tier));
        put("expected_cpu_workers", json!(self.expected_cpu_workers));
        put("workload_summary", json!(self.workload_summary));
        put("acknowledge_underuse", json!(self.acknowledge_underuse));
        Value::Object(map)
    }
}

fn gpu_fields() -> [&'static str; 7] {
    [
        "micro_batch_size",
        "grad_accum_steps",
        "expected_vram_gb",
        "gradient_checkpointing",
        "precision",
        "why_not_smaller_tier",
        "acknowledge_underuse",
    ]
}

fn cpu_fields() -> [&'static str; 3] {
    ["expected_cpu_workers", "workload_summary", "acknowledge_underuse"]
}

fn preflight_error(code: &str, message: String, field: &str, requested: Value, allowed: Value, hint: String) -> CapabilityValidationError {
    CapabilityValidationError::new(code, message, field, requested, allowed, hint)
}

fn require_int(map: &Map<String, Value>, key: &str, minimum: i64, default: Option<i64>) -> ValidationResult<i64> {
    let field = format!("preflight.{key}");
    let Some(raw) = map.get(key).filter(|value| !value.is_null()) else {
        return default.ok_or_else(|| {
            preflight_error(
                "invalid_parameter_value",
                format!("preflight.{key} is required"),
                &field,
                Value::Null,
                json!(format!("integer >= {minimum}")),
                format!("Provide preflight.{key} as an integer >= {minimum}."),
            )
        });
    };
    let number = raw
        .as_i64()
        .or_else(|| raw.as_f64().filter(|float| float.is_finite() && float.fract() == 0.0).map(|float| float as i64));
    match number {
        Some(value) if value >= minimum => Ok(value),
        Some(value) => Err(preflight_error(
            "invalid_parameter_value",
            format!("preflight.{key} must be >= {minimum}, got {value}"),
            &field,
            raw.clone(),
            json!(format!("integer >= {minimum}")),
            format!("Set preflight.{key} to at least {minimum}."),
        )),
        None => Err(preflight_error(
            "invalid_parameter_type",
            format!("preflight.{key} must be an integer"),
            &field,
            raw.clone(),
            json!("integer"),
            format!("Pass preflight.{key} as a JSON integer."),
        )),
    }
}

fn require_text(map: &Map<String, Value>, key: &str) -> ValidationResult<String> {
    let field = format!("preflight.{key}");
    match map.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        Some(Value::String(_)) | None | Some(Value::Null) => Err(preflight_error(
            "invalid_parameter_value",
            format!("preflight.{key} must be a non-empty string"),
            &field,
            map.get(key).cloned().unwrap_or(Value::Null),
            json!("non-empty string"),
            format!("Explain briefly in preflight.{key}."),
        )),
        Some(other) => Err(preflight_error(
            "invalid_parameter_type",
            format!("preflight.{key} must be a string"),
            &field,
            other.clone(),
            json!("string"),
            format!("Pass preflight.{key} as a JSON string."),
        )),
    }
}

fn require_bool(map: &Map<String, Value>, key: &str) -> ValidationResult<bool> {
    match map.get(key) {
        Some(Value::Bool(flag)) => Ok(*flag),
        other => Err(preflight_error(
            if other.is_none() || other == Some(&Value::Null) { "invalid_parameter_value" } else { "invalid_parameter_type" },
            format!("preflight.{key} must be a boolean"),
            &format!("preflight.{key}"),
            other.cloned().unwrap_or(Value::Null),
            json!("boolean"),
            format!("Pass preflight.{key} as true or false."),
        )),
    }
}

pub fn validate_preflight(raw: Option<&Value>, tiers: &[String]) -> ValidationResult<Preflight> {
    let cpu_only = is_cpu_only(tiers);
    let allowed: Vec<&str> = if cpu_only { cpu_fields().to_vec() } else { gpu_fields().to_vec() };
    let required_hint = if cpu_only {
        "preflight must contain expected_cpu_workers (int >= 1) and workload_summary (non-empty string)."
    } else {
        "preflight must contain micro_batch_size (int >= 1), grad_accum_steps (int >= 1, default 1), expected_vram_gb (number > 0), gradient_checkpointing (bool), precision (bf16|fp16|fp32|fp8|int4|int8), and why_not_smaller_tier (non-empty string)."
    };
    let Some(Value::Object(map)) = raw.filter(|value| !value.is_null()) else {
        return Err(preflight_error(
            "preflight_required",
            "confirm_token was supplied without a structured preflight object".to_string(),
            "preflight",
            raw.cloned().unwrap_or(Value::Null),
            json!(allowed),
            required_hint.to_string(),
        ));
    };
    if let Some(unknown) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(preflight_error(
            "unknown_parameter",
            format!("unknown preflight field '{unknown}'"),
            &format!("preflight.{unknown}"),
            json!(unknown),
            json!(allowed),
            format!("Allowed preflight fields: {}.", allowed.join(", ")),
        ));
    }
    let acknowledge_underuse = match map.get("acknowledge_underuse") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(other) => {
            return Err(preflight_error(
                "invalid_parameter_type",
                "preflight.acknowledge_underuse must be a boolean".to_string(),
                "preflight.acknowledge_underuse",
                other.clone(),
                json!("boolean"),
                "Pass acknowledge_underuse as true or false.".to_string(),
            ))
        }
    };
    if cpu_only {
        return Ok(Preflight {
            micro_batch_size: None,
            grad_accum_steps: None,
            expected_vram_gb: None,
            gradient_checkpointing: None,
            precision: None,
            why_not_smaller_tier: None,
            expected_cpu_workers: Some(require_int(map, "expected_cpu_workers", 1, None)?),
            workload_summary: Some(require_text(map, "workload_summary")?),
            acknowledge_underuse,
        });
    }
    let micro_batch_size = require_int(map, "micro_batch_size", 1, None)?;
    let grad_accum_steps = require_int(map, "grad_accum_steps", 1, Some(1))?;
    let expected_vram_gb = match map.get("expected_vram_gb") {
        Some(Value::Number(number)) if number.as_f64().is_some_and(|value| value.is_finite() && value > 0.0) => {
            number.as_f64().unwrap_or_default()
        }
        Some(other) => {
            return Err(preflight_error(
                if other.is_number() { "invalid_parameter_value" } else { "invalid_parameter_type" },
                "preflight.expected_vram_gb must be a number > 0".to_string(),
                "preflight.expected_vram_gb",
                other.clone(),
                json!("number > 0"),
                "Estimate peak VRAM per GPU in GB and pass it as a positive number.".to_string(),
            ))
        }
        None => {
            return Err(preflight_error(
                "invalid_parameter_value",
                "preflight.expected_vram_gb is required".to_string(),
                "preflight.expected_vram_gb",
                Value::Null,
                json!("number > 0"),
                "Estimate peak VRAM per GPU in GB and pass it as a positive number.".to_string(),
            ))
        }
    };
    let gradient_checkpointing = require_bool(map, "gradient_checkpointing")?;
    let precision = require_text(map, "precision")?.to_lowercase();
    if !PRECISIONS.contains(&precision.as_str()) {
        return Err(preflight_error(
            "invalid_parameter_value",
            format!("unsupported precision '{precision}'"),
            "preflight.precision",
            json!(precision),
            json!(PRECISIONS),
            format!("Choose one of: {}.", PRECISIONS.join(", ")),
        ));
    }
    Ok(Preflight {
        micro_batch_size: Some(micro_batch_size),
        grad_accum_steps: Some(grad_accum_steps),
        expected_vram_gb: Some(expected_vram_gb),
        gradient_checkpointing: Some(gradient_checkpointing),
        precision: Some(precision),
        why_not_smaller_tier: Some(require_text(map, "why_not_smaller_tier")?),
        expected_cpu_workers: None,
        workload_summary: None,
        acknowledge_underuse,
    })
}

pub fn underuse_warnings(preflight: &Preflight, tiers: &[String]) -> Vec<String> {
    let Some((target_tier, vram_gb)) = tiers
        .iter()
        .filter_map(|tier| {
            if !BIG_GPU_TIERS.contains(&tier.as_str()) {
                return None;
            }
            let (vram, _) = tier_hardware(tier);
            Some((tier.as_str(), vram.unwrap_or(80.0)))
        })
        .max_by(|left, right| left.1.total_cmp(&right.1))
    else {
        return Vec::new();
    };
    let (Some(expected_vram), Some(micro_batch), Some(checkpointing)) = (
        preflight.expected_vram_gb,
        preflight.micro_batch_size,
        preflight.gradient_checkpointing,
    ) else {
        return Vec::new();
    };
    let min_vram = (vram_gb * BIG_GPU_MIN_VRAM_FRACTION).round();
    let low_vram = expected_vram < vram_gb * BIG_GPU_MIN_VRAM_FRACTION;
    let tiny_batch_checkpointing = micro_batch <= 2 && checkpointing;
    if !low_vram && !tiny_batch_checkpointing {
        return Vec::new();
    }
    let left_pct = (100.0 * (1.0 - expected_vram / vram_gb)).max(0.0);
    let mut warnings = vec![format!(
        "Target {target_tier} has {vram_gb:.0} GB VRAM but the plan uses about {expected_vram:.1} GB: roughly {left_pct:.0}% of VRAM (>65% when expected_vram_gb < {min_vram:.0} GB) is left on the table, which also wastes paid compute."
    )];
    if tiny_batch_checkpointing {
        warnings.push(format!(
            "micro_batch_size={micro_batch} with gradient_checkpointing=true on a {vram_gb:.0} GB GPU usually runs at a fraction of its throughput."
        ));
    }
    warnings.push("Pack the micro-batch (more samples or multiple groups per forward pass) until VRAM is well used.".to_string());
    warnings.push("Disable gradient_checkpointing: it only trades compute for memory you do not need here.".to_string());
    warnings.push("If the job really fits in about 22 GB, use L4 (22.5 GB, 300 GB/s) instead of an 80-96 GB GPU.".to_string());
    warnings.push("If you still intend to proceed (for example Phase B VRAM growth), call again with preflight.acknowledge_underuse=true.".to_string());
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiers(list: &[&str]) -> Vec<String> {
        list.iter().map(|tier| tier.to_string()).collect()
    }

    fn good_gpu() -> Value {
        json!({
            "micro_batch_size": 16,
            "grad_accum_steps": 2,
            "expected_vram_gb": 60.0,
            "gradient_checkpointing": false,
            "precision": "bf16",
            "why_not_smaller_tier": "needs 60 GB",
        })
    }

    #[test]
    fn request_hash_binds_every_field() {
        let base = request_hash("s", &tiers(&["A100"]), false, false, 900, 45);
        assert_eq!(base, request_hash("s", &tiers(&["A100"]), false, false, 900, 45));
        assert_ne!(base, request_hash("s2", &tiers(&["A100"]), false, false, 900, 45));
        assert_ne!(base, request_hash("s", &tiers(&["L4"]), false, false, 900, 45));
        assert_ne!(base, request_hash("s", &tiers(&["A100"]), true, false, 900, 45));
        assert_ne!(base, request_hash("s", &tiers(&["A100"]), false, true, 900, 45));
        assert_ne!(base, request_hash("s", &tiers(&["A100"]), false, false, 43200, 45));
        assert_ne!(base, request_hash("s", &tiers(&["A100"]), false, false, 900, 60));
        let launch = QueuedLaunch::parse_value(&json!({"name": "run", "command": "python train.py"})).unwrap();
        assert_ne!(base, request_hash_with_launch("s", &tiers(&["A100"]), false, false, 900, 45, Some(&launch)));
    }

    #[test]
    fn queued_launch_parser_rejects_session_preflight_and_bad_fields() {
        let parsed = QueuedLaunch::parse_value(&json!({
            "name": "sft",
            "command": "python train.py",
            "artifacts": {"relay_job_id": "r1", "output_dir": "/content/out", "drive_dest": "Colab-Jobs/p/r1"},
        }))
        .unwrap();
        assert!(parsed.auto_stop);
        assert!(!parsed.disable_idle_watchdog);
        assert_eq!(QueuedLaunch::from_stored(&parsed.to_json().to_string()), Some(parsed));

        for bad in [
            json!({"session": "s1", "name": "a", "command": "b"}),
            json!({"preflight": {}, "name": "a", "command": "b"}),
            json!({"name": " ", "command": "b"}),
            json!({"name": "a", "command": ""}),
            json!({"name": "a", "command": "b", "proc_pattern": "(a+)+$"}),
            json!({"name": "a", "command": "b", "artifacts": {"output_dir": "/out"}}),
        ] {
            assert!(QueuedLaunch::parse_value(&bad).is_err(), "{bad}");
        }
        let with_session = json!({"session": "s1", "preflight": {}, "name": "a", "command": "b"});
        assert!(QueuedLaunch::parse_map(with_session.as_object().unwrap(), true).is_ok());
    }

    #[test]
    fn specs_include_owner_hardware_table() {
        let entries = spec_entries(&tiers(&["A100", "G4", "L4", "T4", "H100"]), &json!({"A100": 6.73}));
        assert_eq!(entries[0]["vram_gb"], json!(80.0));
        assert_eq!(entries[0]["bandwidth_gb_s"], json!(2039.0));
        assert_eq!(entries[0]["est_cu_per_hour"], json!(6.73));
        assert_eq!(entries[1]["vram_gb"], json!(96.0));
        assert_eq!(entries[2]["vram_gb"], json!(22.5));
        assert_eq!(entries[2]["bandwidth_gb_s"], json!(300.0));
        assert_eq!(entries[3]["vram_gb"], json!(15.0));
        assert_eq!(entries[4]["vram_gb"], json!(80.0));
    }

    #[test]
    fn checklist_differs_for_gpu_and_cpu() {
        let gpu = checklist(&tiers(&["A100"])).join(" ");
        let cpu = checklist(&tiers(&["CPU"])).join(" ");
        assert!(gpu.contains("gradient_checkpointing"));
        assert!(gpu.contains("Claude"));
        assert!(cpu.contains("CPU cores"));
        assert!(cpu.contains("Claude"));
    }

    #[test]
    fn gpu_preflight_validation() {
        let parsed = validate_preflight(Some(&good_gpu()), &tiers(&["A100"])).unwrap();
        assert_eq!(parsed.micro_batch_size, Some(16));
        assert_eq!(parsed.precision.as_deref(), Some("bf16"));
        assert!(underuse_warnings(&parsed, &tiers(&["A100"])).is_empty());
        assert_eq!(validate_preflight(None, &tiers(&["A100"])).unwrap_err().code, "preflight_required");

        let mut missing_checkpointing = good_gpu();
        missing_checkpointing.as_object_mut().unwrap().remove("gradient_checkpointing");
        assert!(validate_preflight(Some(&missing_checkpointing), &tiers(&["A100"])).is_err());

        let mut bad_precision = good_gpu();
        bad_precision["precision"] = json!("fp64");
        assert_eq!(validate_preflight(Some(&bad_precision), &tiers(&["A100"])).unwrap_err().invalid_field, "preflight.precision");

        let mut zero_batch = good_gpu();
        zero_batch["micro_batch_size"] = json!(0);
        assert_eq!(validate_preflight(Some(&zero_batch), &tiers(&["A100"])).unwrap_err().invalid_field, "preflight.micro_batch_size");

        let mut unknown = good_gpu();
        unknown["surprise"] = json!(1);
        assert_eq!(validate_preflight(Some(&unknown), &tiers(&["A100"])).unwrap_err().code, "unknown_parameter");

        let mut default_accum = good_gpu();
        default_accum.as_object_mut().unwrap().remove("grad_accum_steps");
        assert_eq!(validate_preflight(Some(&default_accum), &tiers(&["T4"])).unwrap().grad_accum_steps, Some(1));
    }

    #[test]
    fn cpu_preflight_validation() {
        let ok = json!({"expected_cpu_workers": 8, "workload_summary": "tokenize shards"});
        let parsed = validate_preflight(Some(&ok), &tiers(&["CPU"])).unwrap();
        assert_eq!(parsed.expected_cpu_workers, Some(8));
        assert!(validate_preflight(Some(&good_gpu()), &tiers(&["CPU"])).is_err());
        assert!(validate_preflight(Some(&json!({"expected_cpu_workers": 0, "workload_summary": "x"})), &tiers(&["CPU"])).is_err());
        assert!(validate_preflight(Some(&json!({"expected_cpu_workers": 2, "workload_summary": " "})), &tiers(&["CPU"])).is_err());
    }

    #[test]
    fn underuse_warnings_for_big_gpus() {
        let mut low_vram = good_gpu();
        low_vram["expected_vram_gb"] = json!(18.0);
        let parsed = validate_preflight(Some(&low_vram), &tiers(&["A100"])).unwrap();
        let warnings = underuse_warnings(&parsed, &tiers(&["A100"]));
        assert!(warnings.iter().any(|line| line.contains(">65%")));
        assert!(warnings.iter().any(|line| line.contains("L4")));
        assert!(warnings.iter().any(|line| line.contains("gradient_checkpointing")));
        assert!(underuse_warnings(&parsed, &tiers(&["L4"])).is_empty());

        let mut tiny_checkpointed = good_gpu();
        tiny_checkpointed["micro_batch_size"] = json!(2);
        tiny_checkpointed["gradient_checkpointing"] = json!(true);
        let parsed = validate_preflight(Some(&tiny_checkpointed), &tiers(&["G4"])).unwrap();
        assert!(!underuse_warnings(&parsed, &tiers(&["G4", "A100"])).is_empty());
        assert!(!underuse_warnings(&parsed, &tiers(&["L4", "A100"])).is_empty());
        let g4_30gb = validate_preflight(
            Some(&json!({
                "micro_batch_size": 8,
                "expected_vram_gb": 30.0,
                "gradient_checkpointing": false,
                "precision": "bf16",
                "why_not_smaller_tier": "need memory",
            })),
            &tiers(&["G4"]),
        )
        .unwrap();
        assert!(!underuse_warnings(&g4_30gb, &tiers(&["G4"])).is_empty());

        let mut acknowledged = low_vram.clone();
        acknowledged["acknowledge_underuse"] = json!(true);
        assert!(validate_preflight(Some(&acknowledged), &tiers(&["A100"])).unwrap().acknowledge_underuse);
    }
}
