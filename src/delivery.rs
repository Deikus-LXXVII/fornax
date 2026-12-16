use crate::colab::CommandResult;
use crate::engine::Engine;
use crate::errors::{CapabilityValidationError, ToolResult};
use crate::relay_client::RelayClient;
use crate::relay_helper::{helper_install_code, HELPER_VM_PATH, RELAY_CONFIG_VM_PATH};
use crate::relay_server::{validate_drive_path, validate_job_id, validate_relpath};
use crate::util::{now_ts, truncate_chars};
use serde_json::{json, Map, Value};

pub const MAX_RETRIES: i64 = 3;
pub const RETRY_BACKOFF_SEC: [f64; 3] = [30.0, 120.0, 480.0];
pub const UPLOAD_HOLD_MAX_SEC: f64 = 7200.0;
pub const EXPIRY_ATTENTION_SEC: f64 = 86_400.0;
pub const UPLOAD_TIMEOUT_SEC: u64 = 3600;
pub const DELIVERY_MARKER: &str = "__FORNAX_DELIVERY__";
pub const RELAY_READY_MARKER: &str = "__FORNAX_RELAY_READY__";
const SIZE_ONLY_WARNING: &str =
    "Drive copy was verified by size only, not by hash; the relay copy was kept and must be cleaned up manually after you check Drive.";
const MAX_REQUIRED_PATTERNS: usize = 64;
const MAX_REPORTED_MISSING: usize = 8;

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
    pub fn parse(raw: &Value, fornax_job_id: &str) -> Result<ArtifactSpec, CapabilityValidationError> {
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
        let relay_job_id = match text("relay_job_id")? {
            empty if empty.is_empty() => fornax_job_id.to_string(),
            given => given,
        };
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
    match pattern.split_first() {
        None => path.is_empty(),
        Some((&"**", rest)) => (0..=path.len()).any(|skipped| segments_match(rest, &path[skipped..])),
        Some((segment, rest)) => path
            .split_first()
            .is_some_and(|(head, tail)| wildcard_matches(segment.as_bytes(), head.as_bytes()) && segments_match(rest, tail)),
    }
}

pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let pattern_segments: Vec<&str> = pattern.split('/').collect();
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

    pub fn relay_expires_in_sec(&self, now: f64) -> Option<f64> {
        if !self.reached.relay_copy_exists() {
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
        Value::Object(payload)
    }

    pub fn attention_entry(&self, now: f64) -> Option<Value> {
        let reason = self.needs_attention(now)?;
        let mut entry = json!({"id": self.job_id, "why": reason, "dl": self.state_name()});
        if let Some(failure) = &self.failure {
            entry["step"] = json!(failure.step.as_str());
        }
        if let Some(remaining) = self.relay_expires_in_sec(now) {
            entry["exp"] = json!(remaining.max(0.0));
        }
        Some(entry)
    }
}

pub fn build_upload_script(spec: &ArtifactSpec) -> String {
    format!(
        r#"import json, os, subprocess, sys
OUTPUT_DIR = {output_dir}
RELAY_JOB_ID = {relay_job_id}
CONFIG_PATH = {config_path}
HELPER_PATH = {helper_path}
def finish(payload):
    print({marker} + json.dumps(payload))
    sys.exit(0)
if not os.path.isdir(OUTPUT_DIR):
    finish({{"ok": False, "error": "output_dir does not exist on the VM: " + OUTPUT_DIR}})
try:
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        stored = json.load(handle)
except (OSError, ValueError):
    finish({{"ok": False, "error": "relay config is missing on the VM; stage the relay job with a session first"}})
if stored.get("job_id") != RELAY_JOB_ID:
    finish({{"ok": False, "error": "relay config on the VM belongs to another relay job"}})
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
finish({{"ok": completed.returncode == 0 and report.get("ok") is True, "totals": report.get("totals", {{}}), "failures": report.get("failures", []), "error": failure_detail}})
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

#[derive(Debug)]
struct StepFailure {
    message: String,
    permanent: bool,
}

impl StepFailure {
    fn retryable(message: impl Into<String>) -> StepFailure {
        StepFailure { message: message.into(), permanent: false }
    }

    fn permanent(message: impl Into<String>) -> StepFailure {
        StepFailure { message: message.into(), permanent: true }
    }
}

fn database_failure(error: rusqlite::Error) -> StepFailure {
    StepFailure::retryable(format!("database error: {error}"))
}

impl Engine {
    pub fn process_deliveries_now(&self) -> ToolResult<usize> {
        self.process_deliveries_at(now_ts())
    }

    fn claim_delivery(&self, job_id: &str) -> bool {
        self.delivery_inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(job_id.to_string())
    }

    fn release_delivery(&self, job_id: &str) {
        self.delivery_inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(job_id);
    }

    fn run_claimed_delivery(&self, delivery: Delivery, now: f64) -> ToolResult<bool> {
        let Some(job) = self.store.get_job(&delivery.job_id)? else {
            return Ok(false);
        };
        if job.status == "running" {
            return Ok(false);
        }
        self.drive_delivery(delivery, &job.status, &job.session_name, now)?;
        Ok(true)
    }

    pub fn process_deliveries_at(&self, now: f64) -> ToolResult<usize> {
        let mut processed = 0;
        for delivery in self.store.due_deliveries(now)? {
            let job_id = delivery.job_id.clone();
            if !self.claim_delivery(&job_id) {
                continue;
            }
            let outcome = self.run_claimed_delivery(delivery, now);
            self.release_delivery(&job_id);
            if outcome? {
                processed += 1;
            }
        }
        if processed > 0 {
            self.waker.wake();
        }
        Ok(processed)
    }

    pub fn spawn_due_deliveries(self: &std::sync::Arc<Engine>, now: f64) -> ToolResult<usize> {
        let mut started = 0;
        for delivery in self.store.due_deliveries(now)? {
            let job_id = delivery.job_id.clone();
            if !self.claim_delivery(&job_id) {
                continue;
            }
            started += 1;
            let engine = std::sync::Arc::clone(self);
            std::thread::spawn(move || {
                if let Err(error) = engine.run_claimed_delivery(delivery, now_ts()) {
                    eprintln!("fornax delivery {job_id} error: {error}");
                }
                engine.release_delivery(&job_id);
                engine.waker.wake();
                engine.delivery_waker.wake();
            });
        }
        Ok(started)
    }

    fn drive_delivery(&self, mut delivery: Delivery, job_status: &str, session: &str, now: f64) -> ToolResult<()> {
        while !delivery.is_settled() {
            let Some(step) = delivery.reached.next() else {
                break;
            };
            match self.run_delivery_step(&delivery, step, job_status, session) {
                Ok(()) => {
                    let Some(refreshed) = self.store.get_delivery(&delivery.job_id)? else {
                        break;
                    };
                    delivery = refreshed;
                }
                Err(failure) => {
                    let recorded = self.store.record_delivery_failure(
                        &delivery.job_id,
                        step,
                        &truncate_chars(&failure.message, 400),
                        failure.permanent,
                        now,
                    )?;
                    let outcome = if recorded.exhausted() { "gave up" } else { "will retry" };
                    eprintln!(
                        "fornax delivery {} step={} failures={} {outcome}: {}",
                        delivery.job_id,
                        step.as_str(),
                        recorded.failures,
                        recorded.error
                    );
                    break;
                }
            }
        }
        Ok(())
    }

    fn run_delivery_step(&self, delivery: &Delivery, step: Stage, job_status: &str, session: &str) -> Result<(), StepFailure> {
        match step {
            Stage::Pending => Ok(()),
            Stage::TrainingCompleted => self.step_training_completed(delivery, job_status),
            Stage::UploadedToRelay => self.step_upload(delivery, session),
            Stage::ManifestVerified => self.step_manifest(delivery),
            Stage::SyncedToDrive => self.step_sync(delivery),
            Stage::DriveHashVerified => self.step_confirm_hash(delivery),
            Stage::CleanupCompleted => self.step_cleanup(delivery),
        }
    }

    fn advance(&self, delivery: &Delivery, from: Stage, to: Stage) -> Result<(), StepFailure> {
        self.store
            .advance_delivery(&delivery.job_id, from, to, now_ts())
            .map(|_| ())
            .map_err(database_failure)
    }

    fn step_training_completed(&self, delivery: &Delivery, job_status: &str) -> Result<(), StepFailure> {
        match job_status {
            "completed" | "failed" => {
                self.store.set_delivery_outcome(&delivery.job_id, job_status).map_err(database_failure)?;
                self.advance(delivery, Stage::Pending, Stage::TrainingCompleted)
            }
            "session_lost" => Err(StepFailure::permanent("the Colab session was lost before the outputs were uploaded")),
            other => Err(StepFailure::retryable(format!("job status '{other}' is not final"))),
        }
    }

    fn step_upload(&self, delivery: &Delivery, session: &str) -> Result<(), StepFailure> {
        let listed = self.colab.list_sessions();
        if listed.ok && listed.find_active(session).is_none() {
            return Err(StepFailure::permanent(format!(
                "session '{session}' is no longer active, so the VM outputs are gone"
            )));
        }
        let script = build_upload_script(&delivery.spec);
        let result = self
            .colab
            .exec_python(session, &script, UPLOAD_TIMEOUT_SEC)
            .map_err(|error| StepFailure::retryable(format!("could not run the upload on the VM: {}", error.message)))?;
        let Some(report) = parse_marker_payload(&result, DELIVERY_MARKER) else {
            return Err(StepFailure::retryable(format!(
                "upload script gave no result (exit {}): {}",
                result.returncode,
                truncate_chars(&result.combined(), 200)
            )));
        };
        if report["ok"].as_bool() == Some(true) {
            return self.advance(delivery, Stage::TrainingCompleted, Stage::UploadedToRelay);
        }
        let detail = report["error"].as_str().filter(|text| !text.is_empty()).map(str::to_string).unwrap_or_else(|| {
            let failures = report["failures"].as_array().map_or(0, Vec::len);
            format!("{failures} file(s) failed to upload")
        });
        Err(StepFailure::retryable(format!("VM upload failed: {detail}")))
    }

    fn relay_client(&self) -> Result<RelayClient, StepFailure> {
        RelayClient::from_config(&self.cfg).map_err(StepFailure::retryable)
    }

    fn step_manifest(&self, delivery: &Delivery) -> Result<(), StepFailure> {
        let client = self.relay_client()?;
        let status = client.status(&delivery.spec.relay_job_id).map_err(StepFailure::retryable)?;
        let results = status["results"].as_array().cloned().unwrap_or_default();
        let paths: Vec<String> = results.iter().filter_map(|entry| entry["path"].as_str().map(str::to_string)).collect();
        let total_bytes = results.iter().filter_map(|entry| entry["size"].as_i64()).sum::<i64>();
        let purge_at = status["purge_at"].as_f64().or_else(|| status["expires_at"].as_f64());
        self.store
            .set_delivery_relay_facts(&delivery.job_id, i64::try_from(paths.len()).unwrap_or(i64::MAX), total_bytes, purge_at)
            .map_err(database_failure)?;
        let missing = missing_required(&delivery.spec.required, &paths);
        if !missing.is_empty() {
            let listed: Vec<&str> = missing.iter().take(MAX_REPORTED_MISSING).copied().collect();
            return Err(StepFailure::permanent(format!(
                "required output(s) missing on the relay ({} file(s) uploaded): {}",
                paths.len(),
                listed.join(", ")
            )));
        }
        self.advance(delivery, Stage::UploadedToRelay, Stage::ManifestVerified)
    }

    fn step_sync(&self, delivery: &Delivery) -> Result<(), StepFailure> {
        let client = self.relay_client()?;
        let report = client
            .sync_drive(&delivery.spec.relay_job_id, &json!({"drive_dest": delivery.spec.drive_dest, "cleanup": false}))
            .map_err(StepFailure::retryable)?;
        match report["verification"].as_str() {
            Some("hash") => {
                self.store.set_delivery_verification(&delivery.job_id, "hash", &[]).map_err(database_failure)?;
                self.advance(delivery, Stage::ManifestVerified, Stage::SyncedToDrive)
            }
            Some("size_only") => {
                self.store
                    .set_delivery_verification(&delivery.job_id, "size_only", &[SIZE_ONLY_WARNING.to_string()])
                    .map_err(database_failure)?;
                self.advance(delivery, Stage::ManifestVerified, Stage::SyncedToDrive)
            }
            other => Err(StepFailure::retryable(format!(
                "Drive verification did not pass (verification={})",
                other.unwrap_or("missing")
            ))),
        }
    }

    fn step_confirm_hash(&self, delivery: &Delivery) -> Result<(), StepFailure> {
        if delivery.verification.as_deref() != Some("hash") {
            return Err(StepFailure::permanent("Drive copy is not hash-verified, so the relay copy is kept"));
        }
        self.advance(delivery, Stage::SyncedToDrive, Stage::DriveHashVerified)
    }

    fn step_cleanup(&self, delivery: &Delivery) -> Result<(), StepFailure> {
        let client = self.relay_client()?;
        match client.delete(&delivery.spec.relay_job_id) {
            Ok(_) => {}
            Err(message) if message.contains("HTTP 404") => {}
            Err(message) => return Err(StepFailure::retryable(message)),
        }
        self.advance(delivery, Stage::DriveHashVerified, Stage::CleanupCompleted)
    }

    pub fn check_relay_ready_for(&self, session: &str, spec: &ArtifactSpec) -> Result<(), CapabilityValidationError> {
        let not_ready = |reason: String| {
            CapabilityValidationError::new(
                "artifacts_relay_not_ready",
                format!("artifacts delivery cannot start: {reason}"),
                "artifacts",
                spec.to_json(),
                json!("a relay job staged on this session"),
                "Run fornax_relay(action=\"stage\", job_id=<relay_job_id>, session=<session>) first, and set FORNAX_RELAY_ADMIN_URL for the daemon.",
            )
        };
        if self.cfg.relay_admin_url.trim().is_empty() {
            return Err(not_ready("FORNAX_RELAY_ADMIN_URL is not set".to_string()));
        }
        let result = self
            .colab
            .exec_python(session, &build_relay_ready_script(&spec.relay_job_id), 30)
            .map_err(|error| not_ready(format!("could not inspect the VM: {}", error.message)))?;
        match parse_marker_payload(&result, RELAY_READY_MARKER) {
            Some(report) if report["ready"].as_bool() == Some(true) => Ok(()),
            Some(report) => Err(not_ready(report["reason"].as_str().unwrap_or("relay is not staged on the VM").to_string())),
            None => Err(not_ready(format!(
                "VM check gave no result (exit {}): {}",
                result.returncode,
                truncate_chars(&result.combined(), 160)
            ))),
        }
    }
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
        let spec = ArtifactSpec::parse(&json!({"output_dir": "/content/out", "drive_dest": "Colab-Jobs/p/j"}), "job-abc").unwrap();
        assert_eq!(spec.relay_job_id, "job-abc");
        assert!(spec.sync_on_finish);
        assert!(spec.required.is_empty());
        let no_sync = ArtifactSpec::parse(&json!({"output_dir": "/content/out", "sync_on_finish": false}), "job-abc").unwrap();
        assert!(!no_sync.sync_on_finish);
        for bad in [
            json!({"drive_dest": "x"}),
            json!({"output_dir": "relative", "drive_dest": "x"}),
            json!({"output_dir": "/o"}),
            json!({"output_dir": "/o", "drive_dest": "../x"}),
            json!({"output_dir": "/o", "drive_dest": "x", "relay_job_id": "bad id"}),
            json!({"output_dir": "/o", "drive_dest": "x", "required": ["../up"]}),
            json!({"output_dir": "/o", "drive_dest": "x", "required": "a"}),
            json!({"output_dir": "/o", "drive_dest": "x", "extra": 1}),
        ] {
            assert!(ArtifactSpec::parse(&bad, "job-abc").is_err(), "{bad}");
        }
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
