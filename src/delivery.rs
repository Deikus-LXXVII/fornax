use crate::colab::CommandResult;
use crate::errors::CapabilityValidationError;
use crate::relay_contract::{validate_drive_path, validate_job_id, validate_relpath};
use crate::relay_helper::{helper_install_code, HELPER_VM_PATH, RELAY_CONFIG_VM_PATH};
use serde_json::{json, Map, Value};

pub const MAX_RETRIES: i64 = 3;
pub const RETRY_BACKOFF_SEC: [f64; 3] = [30.0, 120.0, 480.0];
pub const UPLOAD_HOLD_MAX_SEC: f64 = 7200.0;
pub const EXPIRY_ATTENTION_SEC: f64 = 86_400.0;
pub const DELIVERY_MARKER: &str = "__FORNAX_DELIVERY__";
pub const RELAY_READY_MARKER: &str = "__FORNAX_RELAY_READY__";
const MAX_REQUIRED_PATTERNS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Pending,
    TrainingCompleted,
    UploadedToRelay,
    ManifestVerified,
    SyncedToDrive,
    DriveHashVerified,
    CleanupCompleted,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Pending => "pending",
            Stage::TrainingCompleted => "training_completed",
            Stage::UploadedToRelay => "uploaded_to_relay",
            Stage::ManifestVerified => "manifest_verified",
            Stage::SyncedToDrive => "synced_to_drive",
            Stage::DriveHashVerified => "drive_hash_verified",
            Stage::CleanupCompleted => "cleanup_completed",
        }
    }

    pub fn parse(raw: &str) -> Option<Stage> {
        [
            Stage::Pending,
            Stage::TrainingCompleted,
            Stage::UploadedToRelay,
            Stage::ManifestVerified,
            Stage::SyncedToDrive,
            Stage::DriveHashVerified,
            Stage::CleanupCompleted,
        ]
        .into_iter()
        .find(|stage| stage.as_str() == raw)
    }

    pub fn next(self) -> Option<Stage> {
        match self {
            Stage::Pending => Some(Stage::TrainingCompleted),
            Stage::TrainingCompleted => Some(Stage::UploadedToRelay),
            Stage::UploadedToRelay => Some(Stage::ManifestVerified),
            Stage::ManifestVerified => Some(Stage::SyncedToDrive),
            Stage::SyncedToDrive => Some(Stage::DriveHashVerified),
            Stage::DriveHashVerified => Some(Stage::CleanupCompleted),
            Stage::CleanupCompleted => None,
        }
    }

    pub fn relay_copy_exists(self) -> bool {
        self >= Stage::UploadedToRelay && self < Stage::CleanupCompleted
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactSpec {
    pub relay_job_id: String,
    pub output_dir: String,
    pub required: Vec<String>,
    pub drive_dest: String,
    pub sync_on_finish: bool,
}

fn invalid_artifacts(field: &str, requested: Value, allowed: &str, message: impl Into<String>) -> CapabilityValidationError {
    let message = message.into();
    CapabilityValidationError::new(
        "invalid_parameter_value",
        format!("artifacts.{field}: {message}"),
        "artifacts",
        requested,
        json!(allowed),
        format!("Fix artifacts.{field}: {message}"),
    )
}

impl ArtifactSpec {
    pub fn parse(raw: &Value) -> Result<ArtifactSpec, CapabilityValidationError> {
        let Some(map) = raw.as_object() else {
            return Err(invalid_artifacts("", raw.clone(), "object", "must be an object"));
        };
        const KNOWN: [&str; 5] = ["relay_job_id", "output_dir", "required", "drive_dest", "sync_on_finish"];
        if let Some(unknown) = map.keys().find(|key| !KNOWN.contains(&key.as_str())) {
            return Err(invalid_artifacts(unknown, raw.clone(), &KNOWN.join(", "), "unknown field"));
        }
        let text = |key: &str| -> Result<String, CapabilityValidationError> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(String::new()),
                Some(Value::String(value)) => Ok(value.trim().to_string()),
                Some(other) => Err(invalid_artifacts(key, other.clone(), "string", "must be a string")),
            }
        };
        let relay_job_id = text("relay_job_id")?;
        if relay_job_id.is_empty() {
            return Err(invalid_artifacts(
                "relay_job_id",
                Value::Null,
                "id of a relay job already staged on the session",
                "is required: stage the relay job first with fornax_relay(action=\"stage\", job_id=<id>, session=<session>) and pass the same id here",
            ));
        }
        if !validate_job_id(&relay_job_id) {
            return Err(invalid_artifacts(
                "relay_job_id",
                json!(relay_job_id),
                "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
                "must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            ));
        }
        let output_dir = text("output_dir")?;
        if !output_dir.starts_with('/') || output_dir.chars().any(char::is_control) {
            return Err(invalid_artifacts(
                "output_dir",
                json!(output_dir),
                "absolute directory path inside the VM, e.g. /content/out",
                "is required and must be an absolute path without control characters",
            ));
        }
        let required = match map.get("required") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut patterns = Vec::with_capacity(items.len());
                for item in items {
                    let Some(pattern) = item.as_str() else {
                        return Err(invalid_artifacts("required", item.clone(), "array of glob strings", "must be an array of strings"));
                    };
                    validate_relpath(pattern).map_err(|message| {
                        invalid_artifacts("required", json!(pattern), "relative glob such as checkpoints/*.safetensors", message)
                    })?;
                    patterns.push(pattern.to_string());
                }
                if patterns.len() > MAX_REQUIRED_PATTERNS {
                    return Err(invalid_artifacts(
                        "required",
                        json!(patterns.len()),
                        &format!("at most {MAX_REQUIRED_PATTERNS} patterns"),
                        "has too many patterns",
                    ));
                }
                patterns
            }
            Some(other) => return Err(invalid_artifacts("required", other.clone(), "array of glob strings", "must be an array of strings")),
        };
        let sync_on_finish = match map.get("sync_on_finish") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(value)) => *value,
            Some(other) => return Err(invalid_artifacts("sync_on_finish", other.clone(), "boolean", "must be a boolean")),
        };
        let drive_dest = text("drive_dest")?;
        if sync_on_finish || !drive_dest.is_empty() {
            validate_drive_path(&drive_dest).map_err(|message| {
                invalid_artifacts(
                    "drive_dest",
                    json!(drive_dest),
                    "Drive path relative to the relay rclone remote, e.g. Colab-Jobs/<project>/<job>/results",
                    format!("is required unless sync_on_finish=false: {message}"),
                )
            })?;
        }
        Ok(ArtifactSpec { relay_job_id, output_dir, required, drive_dest, sync_on_finish })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "relay_job_id": self.relay_job_id,
            "output_dir": self.output_dir,
            "required": self.required,
            "drive_dest": self.drive_dest,
            "sync_on_finish": self.sync_on_finish,
        })
    }

    pub fn from_stored(raw: &str) -> Option<ArtifactSpec> {
        let value: Value = serde_json::from_str(raw).ok()?;
        Some(ArtifactSpec {
            relay_job_id: value["relay_job_id"].as_str()?.to_string(),
            output_dir: value["output_dir"].as_str()?.to_string(),
            required: value["required"]
                .as_array()
                .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            drive_dest: value["drive_dest"].as_str().unwrap_or("").to_string(),
            sync_on_finish: value["sync_on_finish"].as_bool().unwrap_or(true),
        })
    }
}

fn wildcard_matches(pattern: &[u8], text: &[u8]) -> bool {
    let (mut pattern_index, mut text_index) = (0usize, 0usize);
    let mut resume: Option<(usize, usize)> = None;
    while text_index < text.len() {
        if pattern_index < pattern.len() && (pattern[pattern_index] == b'?' || pattern[pattern_index] == text[text_index]) {
            pattern_index += 1;
            text_index += 1;
        } else if pattern_index < pattern.len() && pattern[pattern_index] == b'*' {
            resume = Some((pattern_index, text_index));
            pattern_index += 1;
        } else if let Some((star_pattern, star_text)) = resume {
            pattern_index = star_pattern + 1;
            text_index = star_text + 1;
            resume = Some((star_pattern, star_text + 1));
        } else {
            return false;
        }
    }
    pattern[pattern_index..].iter().all(|byte| *byte == b'*')
}

fn segments_match(pattern: &[&str], path: &[&str]) -> bool {
    let pattern_len = pattern.len();
    let path_len = path.len();
    let mut matches_from = vec![vec![false; path_len + 1]; pattern_len + 1];
    matches_from[pattern_len][path_len] = true;
    for pattern_index in (0..pattern_len).rev() {
        for path_index in (0..=path_len).rev() {
            matches_from[pattern_index][path_index] = if pattern[pattern_index] == "**" {
                matches_from[pattern_index + 1][path_index] || (path_index < path_len && matches_from[pattern_index][path_index + 1])
            } else {
                path_index < path_len
                    && wildcard_matches(pattern[pattern_index].as_bytes(), path[path_index].as_bytes())
                    && matches_from[pattern_index + 1][path_index + 1]
            };
        }
    }
    matches_from[0][0]
}

pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let mut pattern_segments: Vec<&str> = pattern.split('/').collect();
    pattern_segments.dedup_by(|current, previous| *current == "**" && *previous == "**");
    let path_segments: Vec<&str> = path.split('/').collect();
    segments_match(&pattern_segments, &path_segments)
}

pub fn missing_required<'a>(required: &'a [String], uploaded_paths: &[String]) -> Vec<&'a str> {
    required
        .iter()
        .filter(|pattern| !uploaded_paths.iter().any(|path| glob_matches(pattern, path)))
        .map(String::as_str)
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub step: Stage,
    pub error: String,
    pub failures: i64,
    pub next_attempt_at: Option<f64>,
}

impl Failure {
    pub fn retries(&self) -> i64 {
        (self.failures - 1).max(0)
    }

    pub fn exhausted(&self) -> bool {
        self.next_attempt_at.is_none()
    }
}

#[derive(Debug, Clone)]
pub struct Delivery {
    pub job_id: String,
    pub spec: ArtifactSpec,
    pub reached: Stage,
    pub failure: Option<Failure>,
    pub job_outcome: Option<String>,
    pub verification: Option<String>,
    pub warnings: Vec<String>,
    pub results_count: i64,
    pub results_bytes: i64,
    pub relay_purge_at: Option<f64>,
    pub relay_copy_gone: bool,
    pub created_at: f64,
    pub updated_at: f64,
}

impl Delivery {
    pub fn state_name(&self) -> &'static str {
        if self.failure.is_some() {
            "failed"
        } else {
            self.reached.as_str()
        }
    }

    pub fn is_settled(&self) -> bool {
        if let Some(failure) = &self.failure {
            return failure.exhausted();
        }
        match self.reached {
            Stage::CleanupCompleted => true,
            Stage::ManifestVerified => !self.spec.sync_on_finish,
            Stage::SyncedToDrive => self.verification.as_deref() == Some("size_only"),
            _ => false,
        }
    }

    pub fn is_due(&self, now: f64) -> bool {
        match &self.failure {
            Some(failure) => failure.next_attempt_at.is_some_and(|retry_at| retry_at <= now),
            None => !self.is_settled(),
        }
    }

    pub fn holds_relay_copy(&self, now: f64) -> bool {
        self.reached.relay_copy_exists() && !self.relay_copy_gone && self.relay_purge_at.is_none_or(|purge_at| purge_at > now)
    }

    pub fn relay_expires_in_sec(&self, now: f64) -> Option<f64> {
        if !self.holds_relay_copy(now) {
            return None;
        }
        self.relay_purge_at.map(|purge_at| (purge_at - now).round())
    }

    pub fn needs_attention(&self, now: f64) -> Option<&'static str> {
        if self.failure.is_some() {
            return Some("failed");
        }
        self.relay_expires_in_sec(now)
            .filter(|remaining| *remaining <= EXPIRY_ATTENTION_SEC)
            .map(|_| "relay_expiring")
    }

    pub fn to_json(&self, now: f64) -> Value {
        let mut payload = Map::new();
        payload.insert("state".into(), json!(self.state_name()));
        payload.insert("reached".into(), json!(self.reached.as_str()));
        payload.insert("settled".into(), json!(self.is_settled()));
        payload.insert("artifacts".into(), self.spec.to_json());
        if let Some(failure) = &self.failure {
            payload.insert(
                "failed".into(),
                json!({
                    "step": failure.step.as_str(),
                    "error": failure.error,
                    "retries": failure.retries(),
                    "retries_exhausted": failure.exhausted(),
                    "next_retry_in_sec": failure.next_attempt_at.map(|retry_at| (retry_at - now).max(0.0).round()),
                }),
            );
        }
        if let Some(outcome) = &self.job_outcome {
            payload.insert("job_outcome".into(), json!(outcome));
        }
        if let Some(verification) = &self.verification {
            payload.insert("drive_verification".into(), json!(verification));
        }
        if !self.warnings.is_empty() {
            payload.insert("warnings".into(), json!(self.warnings));
        }
        if self.reached >= Stage::UploadedToRelay {
            payload.insert("results_count".into(), json!(self.results_count));
            payload.insert("results_bytes".into(), json!(self.results_bytes));
        }
        if let Some(remaining) = self.relay_expires_in_sec(now) {
            payload.insert("relay_expires_in_sec".into(), json!(remaining));
        }
        if self.reached.relay_copy_exists() && !self.holds_relay_copy(now) {
            payload.insert("relay_copy_gone".into(), json!(true));
        }
        Value::Object(payload)
    }

    pub fn attention_entry(&self, now: f64) -> Option<Value> {
        let reason = self.needs_attention(now)?;
        let mut entry = json!({"id": self.job_id, "why": reason, "dl": self.state_name()});
        if let Some(failure) = &self.failure {
            entry["step"] = json!(failure.step.as_str());
        }
        if let Some(remaining) = self.relay_expires_in_sec(now) {
            entry["exp"] = json!(remaining);
        }
        Some(entry)
    }
}

pub fn build_upload_script(spec: &ArtifactSpec) -> String {
    format!(
        r#"import json, os, re, subprocess, sys
OUTPUT_DIR = {output_dir}
RELAY_JOB_ID = {relay_job_id}
CONFIG_PATH = {config_path}
HELPER_PATH = {helper_path}
FATAL_UPLOAD = re.compile(r"http (401|403|404|405|411|413|416|507) for ")
def finish(payload):
    print({marker} + json.dumps(payload))
    sys.exit(0)
if not os.path.isdir(OUTPUT_DIR):
    finish({{"ok": False, "permanent": True, "error": "output_dir does not exist on the VM: " + OUTPUT_DIR}})
try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        stored = json.load(handle)
except (OSError, ValueError):
    finish({{"ok": False, "permanent": True, "error": "relay config is missing on the VM; stage the relay job with a session first"}})
if stored.get("job_id") != RELAY_JOB_ID:
    finish({{"ok": False, "permanent": True, "error": "relay config on the VM belongs to another relay job"}})
{install}
completed = subprocess.run([sys.executable, HELPER_PATH, "push", OUTPUT_DIR], capture_output=True, text=True)
report = {{}}
for line in reversed(completed.stdout.strip().splitlines()):
    try:
        report = json.loads(line)
        break
    except ValueError:
        continue
failure_detail = report.get("error") or (completed.stderr[-300:] if completed.returncode else "")
failures = report.get("failures", [])
permanent = any(FATAL_UPLOAD.search(str(item)) for item in failures)
finish({{"ok": completed.returncode == 0 and report.get("ok") is True, "permanent": permanent, "totals": report.get("totals", {{}}), "failures": failures, "error": failure_detail}})
"#,
        output_dir = json!(spec.output_dir),
        relay_job_id = json!(spec.relay_job_id),
        config_path = json!(RELAY_CONFIG_VM_PATH),
        helper_path = json!(HELPER_VM_PATH),
        marker = json!(DELIVERY_MARKER),
        install = helper_install_code(),
    )
}

pub fn build_relay_ready_script(relay_job_id: &str) -> String {
    format!(
        r#"import json
try:
    with open({config_path}, "r", encoding="utf-8") as handle:
        stored = json.load(handle)
    ready = stored.get("job_id") == {relay_job_id}
    reason = "" if ready else "relay config on the VM belongs to another relay job"
except (OSError, ValueError):
    ready = False
    reason = "relay config is missing on the VM"
print({marker} + json.dumps({{"ready": ready, "reason": reason}}))
"#,
        config_path = json!(RELAY_CONFIG_VM_PATH),
        relay_job_id = json!(relay_job_id),
        marker = json!(RELAY_READY_MARKER),
    )
}

pub fn parse_marker_payload(result: &CommandResult, marker: &str) -> Option<Value> {
    result
        .stdout
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix(marker))
        .and_then(|payload| serde_json::from_str(payload).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs_match_segments_and_double_star() {
        assert!(glob_matches("model.bin", "model.bin"));
        assert!(!glob_matches("model.bin", "sub/model.bin"));
        assert!(glob_matches("*.bin", "model.bin"));
        assert!(!glob_matches("*.bin", "sub/model.bin"));
        assert!(glob_matches("**/*.bin", "sub/deep/model.bin"));
        assert!(glob_matches("**/*.bin", "model.bin"));
        assert!(glob_matches("ckpt/step-?/*", "ckpt/step-1/weights"));
        assert!(!glob_matches("ckpt/step-?/*", "ckpt/step-12/weights"));
        assert!(glob_matches("out/**", "out/a/b"));
        assert!(!glob_matches("out/**", "other/a"));
    }

    #[test]
    fn spec_defaults_and_validation() {
        let spec = ArtifactSpec::parse(&json!({"relay_job_id": "run-9", "output_dir": "/content/out", "drive_dest": "Colab-Jobs/p/j"})).unwrap();
        assert_eq!(spec.relay_job_id, "run-9");
        assert!(spec.sync_on_finish);
        assert!(spec.required.is_empty());
        let no_sync = ArtifactSpec::parse(&json!({"relay_job_id": "run-9", "output_dir": "/content/out", "sync_on_finish": false})).unwrap();
        assert!(!no_sync.sync_on_finish);
        for bad in [
            json!({"output_dir": "/o", "drive_dest": "x"}),
            json!({"relay_job_id": "r", "drive_dest": "x"}),
            json!({"relay_job_id": "r", "output_dir": "relative", "drive_dest": "x"}),
            json!({"relay_job_id": "r", "output_dir": "/o"}),
            json!({"relay_job_id": "r", "output_dir": "/o", "drive_dest": "../x"}),
            json!({"output_dir": "/o", "drive_dest": "x", "relay_job_id": "bad id"}),
            json!({"relay_job_id": "r", "output_dir": "/o", "drive_dest": "x", "required": ["../up"]}),
            json!({"relay_job_id": "r", "output_dir": "/o", "drive_dest": "x", "required": "a"}),
            json!({"relay_job_id": "r", "output_dir": "/o", "drive_dest": "x", "extra": 1}),
        ] {
            assert!(ArtifactSpec::parse(&bad).is_err(), "{bad}");
        }
    }

    fn recursive_reference_match(pattern: &[&str], path: &[&str]) -> bool {
        match pattern.split_first() {
            None => path.is_empty(),
            Some((&"**", rest)) => (0..=path.len()).any(|skipped| recursive_reference_match(rest, &path[skipped..])),
            Some((segment, rest)) => path
                .split_first()
                .is_some_and(|(head, tail)| wildcard_matches(segment.as_bytes(), head.as_bytes()) && recursive_reference_match(rest, tail)),
        }
    }

    fn sequences(alphabet: &[&'static str], max_len: usize) -> Vec<Vec<&'static str>> {
        let mut all: Vec<Vec<&'static str>> = vec![Vec::new()];
        let mut frontier = all.clone();
        for _ in 0..max_len {
            let mut next = Vec::new();
            for prefix in &frontier {
                for symbol in alphabet {
                    let mut extended = prefix.clone();
                    extended.push(symbol);
                    next.push(extended);
                }
            }
            all.extend(next.iter().cloned());
            frontier = next;
        }
        all
    }

    #[test]
    fn segment_matching_agrees_with_the_recursive_definition() {
        let patterns = sequences(&["**", "*", "a", "a*", "?"], 4);
        let paths = sequences(&["a", "b", "ab"], 5);
        for pattern in &patterns {
            for path in &paths {
                assert_eq!(segments_match(pattern, path), recursive_reference_match(pattern, path), "{pattern:?} vs {path:?}");
            }
        }
    }

    #[test]
    fn many_double_stars_do_not_blow_up() {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pattern = format!("{}zzz", "**/".repeat(30));
            let path = vec!["a"; 60].join("/");
            let _ = sender.send(glob_matches(&pattern, &path));
        });
        assert_eq!(receiver.recv_timeout(std::time::Duration::from_secs(5)), Ok(false));
    }

    #[test]
    fn a_purged_or_gone_relay_copy_never_reports_an_expiry() {
        let spec = ArtifactSpec::parse(&json!({"relay_job_id": "r", "output_dir": "/o", "sync_on_finish": false})).unwrap();
        let mut delivery = Delivery {
            job_id: "job-1".into(),
            spec,
            reached: Stage::ManifestVerified,
            failure: None,
            job_outcome: None,
            verification: None,
            warnings: Vec::new(),
            results_count: 1,
            results_bytes: 1,
            relay_purge_at: Some(1000.0),
            relay_copy_gone: false,
            created_at: 0.0,
            updated_at: 0.0,
        };
        assert_eq!(delivery.relay_expires_in_sec(900.0), Some(100.0));
        assert_eq!(delivery.needs_attention(900.0), Some("relay_expiring"));
        for now in [1000.0, 5000.0] {
            assert_eq!(delivery.relay_expires_in_sec(now), None, "no negative expiry at {now}");
            assert_eq!(delivery.needs_attention(now), None);
            assert!(delivery.attention_entry(now).is_none());
            assert_eq!(delivery.to_json(now)["relay_copy_gone"], json!(true));
        }
        delivery.relay_purge_at = Some(9000.0);
        delivery.relay_copy_gone = true;
        assert_eq!(delivery.relay_expires_in_sec(900.0), None);
    }

    #[test]
    fn stages_walk_in_order_and_round_trip() {
        let mut stage = Stage::Pending;
        let mut seen = vec![stage.as_str()];
        while let Some(next) = stage.next() {
            assert_eq!(Stage::parse(next.as_str()), Some(next));
            stage = next;
            seen.push(stage.as_str());
        }
        assert_eq!(
            seen,
            [
                "pending",
                "training_completed",
                "uploaded_to_relay",
                "manifest_verified",
                "synced_to_drive",
                "drive_hash_verified",
                "cleanup_completed"
            ]
        );
    }
}
