use crate::colab::CommandResult;
use crate::engine::Engine;
use crate::errors::{CapabilityValidationError, ToolResult};
use crate::relay_client::RelayClient;
use crate::relay_helper::{helper_install_code, HELPER_VM_PATH, RELAY_CONFIG_VM_PATH};
use crate::store::Job;
use crate::relay_server::{validate_drive_path, validate_job_id, validate_relpath};
use crate::util::{now_ts, truncate_chars};
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const MAX_RETRIES: i64 = 3;
pub const RETRY_BACKOFF_SEC: [f64; 3] = [30.0, 120.0, 480.0];
pub const UPLOAD_HOLD_MAX_SEC: f64 = 7200.0;
pub const EXPIRY_ATTENTION_SEC: f64 = 86_400.0;
pub const UPLOAD_TIMEOUT_SEC: u64 = 3600;
pub const MIN_RELAY_TOKEN_TTL_SEC: f64 = 3600.0;
pub const RELAY_RECONCILE_INTERVAL_SEC: f64 = 300.0;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotReady {
    JobRunning,
    JobMissing,
    NothingToDo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryProgress {
    NotReady(NotReady),
    Advanced,
    Failed,
}

impl DeliveryProgress {
    pub fn changed_state(self) -> bool {
        !matches!(self, DeliveryProgress::NotReady(_))
    }
}

pub type ElapsedSource = Arc<dyn Fn() -> f64 + Send + Sync>;

pub fn real_elapsed_source() -> ElapsedSource {
    let origin = Instant::now();
    Arc::new(move || origin.elapsed().as_secs_f64())
}

struct DeliveryClock {
    base: f64,
    elapsed_source: ElapsedSource,
    elapsed_at_start: f64,
}

impl DeliveryClock {
    fn starting_at(base: f64, elapsed_source: &ElapsedSource) -> DeliveryClock {
        DeliveryClock { base, elapsed_source: Arc::clone(elapsed_source), elapsed_at_start: elapsed_source() }
    }

    fn now(&self) -> f64 {
        self.base + ((self.elapsed_source)() - self.elapsed_at_start)
    }
}

pub struct DeliveryClaim {
    inflight: Arc<Mutex<HashSet<String>>>,
    job_id: String,
}

impl Drop for DeliveryClaim {
    fn drop(&mut self) {
        self.inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.job_id);
    }
}

impl Engine {
    pub fn process_deliveries_now(&self) -> ToolResult<usize> {
        self.process_deliveries_at(now_ts())
    }

    fn claim_delivery(&self, job_id: &str) -> Option<DeliveryClaim> {
        let inserted = self
            .delivery_inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(job_id.to_string());
        inserted.then(|| DeliveryClaim { inflight: Arc::clone(&self.delivery_inflight), job_id: job_id.to_string() })
    }

    fn run_claimed_delivery(&self, job_id: &str, clock: &DeliveryClock) -> ToolResult<DeliveryProgress> {
        let Some(delivery) = self.store.get_delivery(job_id)? else {
            return Ok(DeliveryProgress::NotReady(NotReady::NothingToDo));
        };
        if !delivery.is_due(clock.now()) {
            return Ok(DeliveryProgress::NotReady(NotReady::NothingToDo));
        }
        let Some(job) = self.store.get_job(&delivery.job_id)? else {
            return Ok(DeliveryProgress::NotReady(NotReady::JobMissing));
        };
        if job.status == "running" {
            return Ok(DeliveryProgress::NotReady(NotReady::JobRunning));
        }
        self.drive_delivery(delivery, &job.status, &job.session_name, clock)
    }

    fn deliveries_housekeeping(&self, now: f64) -> ToolResult<bool> {
        let failed_orphans = self.store.fail_orphan_deliveries(now)?;
        let purged = self.store.mark_purged_relay_copies(now)?;
        let reconciled = self.reconcile_relay_copies(now)?;
        Ok(failed_orphans + purged + reconciled > 0)
    }

    pub fn reconcile_relay_copies(&self, now: f64) -> ToolResult<usize> {
        {
            let mut last = self.relay_reconcile_at.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if now - *last < RELAY_RECONCILE_INTERVAL_SEC {
                return Ok(0);
            }
            *last = now;
        }
        let holders = self.store.settled_relay_copy_holders(now)?;
        if holders.is_empty() {
            return Ok(0);
        }
        let Ok(client) = RelayClient::from_config(&self.cfg) else {
            return Ok(0);
        };
        let mut gone = 0;
        for delivery in holders {
            match client.status(&delivery.spec.relay_job_id) {
                Err(message) if message.contains("HTTP 404") => {
                    self.store.mark_relay_copy_gone(&delivery.job_id)?;
                    gone += 1;
                }
                _ => {}
            }
        }
        Ok(gone)
    }

    pub fn process_deliveries_at(&self, now: f64) -> ToolResult<usize> {
        let housekeeping_changed = self.deliveries_housekeeping(now)?;
        let snapshots = self.store.due_deliveries(now)?;
        let processed = self.process_snapshots(&snapshots, now)?;
        if processed > 0 || housekeeping_changed {
            self.waker.wake();
        }
        Ok(processed)
    }

    pub fn process_delivery_snapshots_at(&self, snapshots: &[Delivery], now: f64) -> ToolResult<usize> {
        let processed = self.process_snapshots(snapshots, now)?;
        if processed > 0 {
            self.waker.wake();
        }
        Ok(processed)
    }

    fn process_snapshots(&self, snapshots: &[Delivery], now: f64) -> ToolResult<usize> {
        let clock = DeliveryClock::starting_at(now, &self.delivery_elapsed_source);
        let mut processed = 0;
        for snapshot in snapshots {
            let Some(_claim) = self.claim_delivery(&snapshot.job_id) else {
                continue;
            };
            if self.run_claimed_delivery(&snapshot.job_id, &clock)?.changed_state() {
                processed += 1;
            }
        }
        Ok(processed)
    }

    pub fn spawn_due_deliveries(self: &Arc<Engine>, now: f64) -> ToolResult<usize> {
        Ok(self.spawn_due_deliveries_joinable(now)?.len())
    }

    pub fn spawn_due_deliveries_joinable(self: &Arc<Engine>, now: f64) -> ToolResult<Vec<std::thread::JoinHandle<()>>> {
        if self.deliveries_housekeeping(now)? {
            self.waker.wake();
        }
        let mut workers = Vec::new();
        for delivery in self.store.due_deliveries(now)? {
            let job_id = delivery.job_id;
            let Some(claim) = self.claim_delivery(&job_id) else {
                continue;
            };
            let engine = Arc::clone(self);
            workers.push(std::thread::spawn(move || {
                let _claim = claim;
                let clock = DeliveryClock::starting_at(now, &engine.delivery_elapsed_source);
                match engine.run_claimed_delivery(&job_id, &clock) {
                    Ok(progress) if progress.changed_state() => {
                        engine.waker.wake();
                        engine.delivery_waker.wake();
                    }
                    Ok(_) => {}
                    Err(error) => eprintln!("fornax delivery {job_id} error: {error}"),
                }
            }));
        }
        Ok(workers)
    }

    fn drive_delivery(&self, mut delivery: Delivery, job_status: &str, session: &str, clock: &DeliveryClock) -> ToolResult<DeliveryProgress> {
        let mut progress = DeliveryProgress::NotReady(NotReady::NothingToDo);
        while !delivery.is_settled() {
            let Some(step) = delivery.reached.next() else {
                break;
            };
            match self.run_delivery_step(&delivery, step, job_status, session, clock) {
                Ok(()) => {
                    progress = DeliveryProgress::Advanced;
                    let Some(refreshed) = self.store.get_delivery(&delivery.job_id)? else {
                        break;
                    };
                    delivery = refreshed;
                }
                Err(failure) => {
                    let Some(recorded) = self.store.record_delivery_failure(
                        &delivery.job_id,
                        step,
                        &truncate_chars(&failure.message, 400),
                        failure.permanent,
                        clock.now(),
                    )?
                    else {
                        return Ok(progress);
                    };
                    let outcome = if recorded.exhausted() { "gave up" } else { "will retry" };
                    eprintln!(
                        "fornax delivery {} step={} failures={} {outcome}: {}",
                        delivery.job_id,
                        step.as_str(),
                        recorded.failures,
                        recorded.error
                    );
                    if recorded.exhausted() {
                        if let Ok(Some(job)) = self.store.get_job(&delivery.job_id) {
                            let _ = self.enqueue_job_event(
                                &job,
                                crate::events::EventKind::DeliveryFailed,
                                None,
                                vec![
                                    ("step", json!(step.as_str())),
                                    ("error", json!(recorded.error)),
                                    ("failures", json!(recorded.failures)),
                                ],
                                clock.now(),
                            );
                        }
                    }
                    return Ok(DeliveryProgress::Failed);
                }
            }
        }
        Ok(progress)
    }

    fn run_delivery_step(
        &self,
        delivery: &Delivery,
        step: Stage,
        job_status: &str,
        session: &str,
        clock: &DeliveryClock,
    ) -> Result<(), StepFailure> {
        match step {
            Stage::Pending => Ok(()),
            Stage::TrainingCompleted => self.step_training_completed(delivery, job_status, clock),
            Stage::UploadedToRelay => self.step_upload(delivery, session, clock),
            Stage::ManifestVerified => self.step_manifest(delivery, clock),
            Stage::SyncedToDrive => self.step_sync(delivery, clock),
            Stage::DriveHashVerified => self.step_confirm_hash(delivery, clock),
            Stage::CleanupCompleted => self.step_cleanup(delivery, clock),
        }
    }

    fn advance(&self, delivery: &Delivery, from: Stage, to: Stage, clock: &DeliveryClock) -> Result<(), StepFailure> {
        self.store
            .advance_delivery(&delivery.job_id, from, to, clock.now())
            .map(|_| ())
            .map_err(database_failure)
    }

    fn step_training_completed(&self, delivery: &Delivery, job_status: &str, clock: &DeliveryClock) -> Result<(), StepFailure> {
        match job_status {
            "completed" | "failed" => {
                self.store.set_delivery_outcome(&delivery.job_id, job_status).map_err(database_failure)?;
                self.advance(delivery, Stage::Pending, Stage::TrainingCompleted, clock)
            }
            "session_lost" => Err(StepFailure::permanent("the Colab session was lost before the outputs were uploaded")),
            other => Err(StepFailure::retryable(format!("job status '{other}' is not final"))),
        }
    }

    fn step_upload(&self, delivery: &Delivery, session: &str, clock: &DeliveryClock) -> Result<(), StepFailure> {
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
            return self.advance(delivery, Stage::TrainingCompleted, Stage::UploadedToRelay, clock);
        }
        let detail = report["error"].as_str().filter(|text| !text.is_empty()).map(str::to_string).unwrap_or_else(|| {
            let failures = report["failures"].as_array().cloned().unwrap_or_default();
            let first = failures.first().and_then(Value::as_str).unwrap_or("no detail");
            format!("{} file(s) failed to upload, first: {first}", failures.len())
        });
        let message = format!("VM upload failed: {detail}");
        if report["permanent"].as_bool() == Some(true) {
            Err(StepFailure::permanent(message))
        } else {
            Err(StepFailure::retryable(message))
        }
    }

    fn relay_client(&self) -> Result<RelayClient, StepFailure> {
        RelayClient::from_config(&self.cfg).map_err(StepFailure::retryable)
    }

    fn step_manifest(&self, delivery: &Delivery, clock: &DeliveryClock) -> Result<(), StepFailure> {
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
        self.advance(delivery, Stage::UploadedToRelay, Stage::ManifestVerified, clock)
    }

    fn step_sync(&self, delivery: &Delivery, clock: &DeliveryClock) -> Result<(), StepFailure> {
        let client = self.relay_client()?;
        let report = client
            .sync_drive(&delivery.spec.relay_job_id, &json!({"drive_dest": delivery.spec.drive_dest, "cleanup": false}))
            .map_err(StepFailure::retryable)?;
        match report["verification"].as_str() {
            Some("hash") => {
                self.store.set_delivery_verification(&delivery.job_id, "hash", &[]).map_err(database_failure)?;
                self.advance(delivery, Stage::ManifestVerified, Stage::SyncedToDrive, clock)
            }
            Some("size_only") => {
                self.store
                    .set_delivery_verification(&delivery.job_id, "size_only", &[SIZE_ONLY_WARNING.to_string()])
                    .map_err(database_failure)?;
                self.advance(delivery, Stage::ManifestVerified, Stage::SyncedToDrive, clock)
            }
            other => Err(StepFailure::retryable(format!(
                "Drive verification did not pass (verification={})",
                other.unwrap_or("missing")
            ))),
        }
    }

    fn step_confirm_hash(&self, delivery: &Delivery, clock: &DeliveryClock) -> Result<(), StepFailure> {
        if delivery.verification.as_deref() != Some("hash") {
            return Err(StepFailure::permanent("Drive copy is not hash-verified, so the relay copy is kept"));
        }
        self.advance(delivery, Stage::SyncedToDrive, Stage::DriveHashVerified, clock)
    }

    fn step_cleanup(&self, delivery: &Delivery, clock: &DeliveryClock) -> Result<(), StepFailure> {
        let client = self.relay_client()?;
        match client.delete(&delivery.spec.relay_job_id) {
            Ok(_) => {}
            Err(message) if message.contains("HTTP 404") => {}
            Err(message) => return Err(StepFailure::retryable(message)),
        }
        self.advance(delivery, Stage::DriveHashVerified, Stage::CleanupCompleted, clock)
    }

    pub fn job_payload_with_delivery(&self, job: &Job, now: f64) -> ToolResult<Value> {
        let mut payload = job.to_json(now);
        if let Some(delivery) = self.store.get_delivery(&job.job_id)? {
            payload["delivery"] = delivery.to_json(now);
        }
        Ok(payload)
    }

    pub fn ensure_relay_job_unclaimed(&self, spec: &ArtifactSpec) -> ToolResult<()> {
        let Some(holder) = self.store.delivery_using_relay_job(&spec.relay_job_id, now_ts())? else {
            return Ok(());
        };
        Err(CapabilityValidationError::new(
            "artifacts_relay_job_in_use",
            format!(
                "relay job '{}' already belongs to the delivery of job '{holder}', and a second delivery could delete its files",
                spec.relay_job_id
            ),
            "artifacts.relay_job_id",
            json!(spec.relay_job_id),
            json!("a relay job id that no other unsettled delivery uses"),
            "Stage a separate relay job for this run, or wait until the other delivery is cleaned up or its relay copy is purged.",
        )
        .into())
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
        self.check_relay_token_alive(spec, &not_ready)?;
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

    fn check_relay_token_alive(
        &self,
        spec: &ArtifactSpec,
        not_ready: &dyn Fn(String) -> CapabilityValidationError,
    ) -> Result<(), CapabilityValidationError> {
        let client = RelayClient::from_config(&self.cfg).map_err(|message| not_ready(format!("relay client: {message}")))?;
        let status = match client.status(&spec.relay_job_id) {
            Ok(status) => status,
            Err(message) if message.contains("HTTP 404") => {
                return Err(not_ready(format!("relay job '{}' does not exist on the relay", spec.relay_job_id)));
            }
            Err(message) => return Err(not_ready(format!("could not query the relay: {message}"))),
        };
        if status["revoked"].as_bool() != Some(false) {
            return Err(not_ready(format!("relay job '{}' is revoked or has no token; stage it again", spec.relay_job_id)));
        }
        let remaining = status["expires_at"].as_f64().map_or(0.0, |expires_at| expires_at - now_ts());
        if remaining < MIN_RELAY_TOKEN_TTL_SEC {
            return Err(not_ready(format!(
                "the relay token for '{}' expires in {} s, below the {} s minimum; stage it again with a longer ttl_sec",
                spec.relay_job_id,
                remaining.max(0.0).round(),
                MIN_RELAY_TOKEN_TTL_SEC
            )));
        }
        Ok(())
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
