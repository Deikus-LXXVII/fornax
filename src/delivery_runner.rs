use crate::colab::Colab;
use crate::config::Config;
use crate::delivery::{
    build_relay_ready_script, build_upload_script, missing_required, parse_marker_payload, ArtifactSpec, Delivery,
    Stage, DELIVERY_MARKER, RELAY_READY_MARKER,
};
use crate::errors::{CapabilityValidationError, ToolResult};
use crate::relay_client::RelayClient;
use crate::relay_contract::MIN_RELAY_TOKEN_TTL_SEC;
use crate::store::{Job, Store};
use crate::util::{now_ts, truncate_chars};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const UPLOAD_TIMEOUT_SEC: u64 = 3600;
pub const RELAY_RECONCILE_INTERVAL_SEC: f64 = 300.0;
const SIZE_ONLY_WARNING: &str =
    "Drive copy was verified by size only, not by hash; the relay copy was kept and must be cleaned up manually after you check Drive.";
const MAX_REPORTED_MISSING: usize = 8;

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

pub struct ExhaustedDelivery {
    pub job_id: String,
    pub step: Stage,
    pub error: String,
    pub failures: i64,
    pub at: f64,
}

pub struct DeliveryOutcome {
    pub progress: DeliveryProgress,
    pub exhausted: Option<ExhaustedDelivery>,
}

pub struct DeliveryContext<'a> {
    pub cfg: &'a Config,
    pub colab: &'a dyn Colab,
    pub store: &'a Store,
}

pub type ElapsedSource = Arc<dyn Fn() -> f64 + Send + Sync>;

pub fn real_elapsed_source() -> ElapsedSource {
    let origin = Instant::now();
    Arc::new(move || origin.elapsed().as_secs_f64())
}

pub struct DeliveryClock {
    base: f64,
    elapsed_source: ElapsedSource,
    elapsed_at_start: f64,
}

impl DeliveryClock {
    pub fn starting_at(base: f64, elapsed_source: &ElapsedSource) -> DeliveryClock {
        DeliveryClock { base, elapsed_source: Arc::clone(elapsed_source), elapsed_at_start: elapsed_source() }
    }

    pub fn now(&self) -> f64 {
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

pub fn claim_delivery(inflight: &Arc<Mutex<HashSet<String>>>, job_id: &str) -> Option<DeliveryClaim> {
    let inserted = inflight
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(job_id.to_string());
    inserted.then(|| DeliveryClaim { inflight: Arc::clone(inflight), job_id: job_id.to_string() })
}

pub fn run_claimed_delivery(
    context: &DeliveryContext<'_>,
    job_id: &str,
    clock: &DeliveryClock,
) -> ToolResult<DeliveryOutcome> {
    let Some(delivery) = context.store.get_delivery(job_id)? else {
        return Ok(DeliveryOutcome { progress: DeliveryProgress::NotReady(NotReady::NothingToDo), exhausted: None });
    };
    if !delivery.is_due(clock.now()) {
        return Ok(DeliveryOutcome { progress: DeliveryProgress::NotReady(NotReady::NothingToDo), exhausted: None });
    }
    let Some(job) = context.store.get_job(&delivery.job_id)? else {
        return Ok(DeliveryOutcome { progress: DeliveryProgress::NotReady(NotReady::JobMissing), exhausted: None });
    };
    if job.status == "running" {
        return Ok(DeliveryOutcome { progress: DeliveryProgress::NotReady(NotReady::JobRunning), exhausted: None });
    }
    drive_delivery(context, delivery, &job.status, &job.session_name, clock)
}

pub fn deliveries_housekeeping(
    context: &DeliveryContext<'_>,
    relay_reconcile_at: &Mutex<f64>,
    now: f64,
) -> ToolResult<bool> {
    let failed_orphans = context.store.fail_orphan_deliveries(now)?;
    let purged = context.store.mark_purged_relay_copies(now)?;
    let reconciled = reconcile_relay_copies(context.cfg, context.store, relay_reconcile_at, now)?;
    Ok(failed_orphans + purged + reconciled > 0)
}

pub fn reconcile_relay_copies(
    cfg: &Config,
    store: &Store,
    relay_reconcile_at: &Mutex<f64>,
    now: f64,
) -> ToolResult<usize> {
    {
        let mut last = relay_reconcile_at.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if now - *last < RELAY_RECONCILE_INTERVAL_SEC {
            return Ok(0);
        }
        *last = now;
    }
    let holders = store.settled_relay_copy_holders(now)?;
    if holders.is_empty() {
        return Ok(0);
    }
    let Ok(client) = RelayClient::from_config(cfg) else {
        return Ok(0);
    };
    let mut gone = 0;
    for delivery in holders {
        match client.status(&delivery.spec.relay_job_id) {
            Err(message) if message.contains("HTTP 404") => {
                store.mark_relay_copy_gone(&delivery.job_id)?;
                gone += 1;
            }
            _ => {}
        }
    }
    Ok(gone)
}

fn drive_delivery(
    context: &DeliveryContext<'_>,
    mut delivery: Delivery,
    job_status: &str,
    session: &str,
    clock: &DeliveryClock,
) -> ToolResult<DeliveryOutcome> {
    let mut progress = DeliveryProgress::NotReady(NotReady::NothingToDo);
    while !delivery.is_settled() {
        let Some(step) = delivery.reached.next() else {
            break;
        };
        match run_delivery_step(context, &delivery, step, job_status, session, clock) {
            Ok(()) => {
                progress = DeliveryProgress::Advanced;
                let Some(refreshed) = context.store.get_delivery(&delivery.job_id)? else {
                    break;
                };
                delivery = refreshed;
            }
            Err(failure) => {
                let Some(recorded) = context.store.record_delivery_failure(
                    &delivery.job_id,
                    step,
                    &truncate_chars(&failure.message, 400),
                    failure.permanent,
                    clock.now(),
                )?
                else {
                    return Ok(DeliveryOutcome { progress, exhausted: None });
                };
                let outcome = if recorded.exhausted() { "gave up" } else { "will retry" };
                eprintln!(
                    "fornax delivery {} step={} failures={} {outcome}: {}",
                    delivery.job_id,
                    step.as_str(),
                    recorded.failures,
                    recorded.error
                );
                let exhausted = recorded.exhausted().then(|| ExhaustedDelivery {
                    job_id: delivery.job_id,
                    step,
                    error: recorded.error,
                    failures: recorded.failures,
                    at: clock.now(),
                });
                return Ok(DeliveryOutcome { progress: DeliveryProgress::Failed, exhausted });
            }
        }
    }
    Ok(DeliveryOutcome { progress, exhausted: None })
}

fn run_delivery_step(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    step: Stage,
    job_status: &str,
    session: &str,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    match step {
        Stage::Pending => Ok(()),
        Stage::TrainingCompleted => step_training_completed(context, delivery, job_status, clock),
        Stage::UploadedToRelay => step_upload(context, delivery, session, clock),
        Stage::ManifestVerified => step_manifest(context, delivery, clock),
        Stage::SyncedToDrive => step_sync(context, delivery, clock),
        Stage::DriveHashVerified => step_confirm_hash(context, delivery, clock),
        Stage::CleanupCompleted => step_cleanup(context, delivery, clock),
    }
}

fn advance(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    from: Stage,
    to: Stage,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    context
        .store
        .advance_delivery(&delivery.job_id, from, to, clock.now())
        .map(|_| ())
        .map_err(database_failure)
}

fn step_training_completed(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    job_status: &str,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    match job_status {
        "completed" | "failed" => {
            context.store.set_delivery_outcome(&delivery.job_id, job_status).map_err(database_failure)?;
            advance(context, delivery, Stage::Pending, Stage::TrainingCompleted, clock)
        }
        "session_lost" => Err(StepFailure::permanent("the Colab session was lost before the outputs were uploaded")),
        other => Err(StepFailure::retryable(format!("job status '{other}' is not final"))),
    }
}

fn step_upload(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    session: &str,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    let listed = context.colab.list_sessions();
    if listed.ok && listed.find_active(session).is_none() {
        return Err(StepFailure::permanent(format!(
            "session '{session}' is no longer active, so the VM outputs are gone"
        )));
    }
    let script = build_upload_script(&delivery.spec);
    let result = context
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
        return advance(context, delivery, Stage::TrainingCompleted, Stage::UploadedToRelay, clock);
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

fn relay_client(cfg: &Config) -> Result<RelayClient, StepFailure> {
    RelayClient::from_config(cfg).map_err(StepFailure::retryable)
}

fn step_manifest(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    let client = relay_client(context.cfg)?;
    let status = client.status(&delivery.spec.relay_job_id).map_err(StepFailure::retryable)?;
    let results = status["results"].as_array().cloned().unwrap_or_default();
    let paths: Vec<String> = results.iter().filter_map(|entry| entry["path"].as_str().map(str::to_string)).collect();
    let total_bytes = results.iter().filter_map(|entry| entry["size"].as_i64()).sum::<i64>();
    let purge_at = status["purge_at"].as_f64().or_else(|| status["expires_at"].as_f64());
    context
        .store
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
    advance(context, delivery, Stage::UploadedToRelay, Stage::ManifestVerified, clock)
}

fn step_sync(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    let client = relay_client(context.cfg)?;
    let report = client
        .sync_drive(&delivery.spec.relay_job_id, &json!({"drive_dest": delivery.spec.drive_dest, "cleanup": false}))
        .map_err(StepFailure::retryable)?;
    match report["verification"].as_str() {
        Some("hash") => {
            context.store.set_delivery_verification(&delivery.job_id, "hash", &[]).map_err(database_failure)?;
            advance(context, delivery, Stage::ManifestVerified, Stage::SyncedToDrive, clock)
        }
        Some("size_only") => {
            context
                .store
                .set_delivery_verification(&delivery.job_id, "size_only", &[SIZE_ONLY_WARNING.to_string()])
                .map_err(database_failure)?;
            advance(context, delivery, Stage::ManifestVerified, Stage::SyncedToDrive, clock)
        }
        other => Err(StepFailure::retryable(format!(
            "Drive verification did not pass (verification={})",
            other.unwrap_or("missing")
        ))),
    }
}

fn step_confirm_hash(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    if delivery.verification.as_deref() != Some("hash") {
        return Err(StepFailure::permanent("Drive copy is not hash-verified, so the relay copy is kept"));
    }
    advance(context, delivery, Stage::SyncedToDrive, Stage::DriveHashVerified, clock)
}

fn step_cleanup(
    context: &DeliveryContext<'_>,
    delivery: &Delivery,
    clock: &DeliveryClock,
) -> Result<(), StepFailure> {
    let client = relay_client(context.cfg)?;
    match client.delete(&delivery.spec.relay_job_id) {
        Ok(_) => {}
        Err(message) if message.contains("HTTP 404") => {}
        Err(message) => return Err(StepFailure::retryable(message)),
    }
    advance(context, delivery, Stage::DriveHashVerified, Stage::CleanupCompleted, clock)
}

pub fn job_payload_with_delivery(store: &Store, job: &Job, now: f64) -> ToolResult<Value> {
    let mut payload = job.to_json(now);
    if let Some(delivery) = store.get_delivery(&job.job_id)? {
        payload["delivery"] = delivery.to_json(now);
    }
    Ok(payload)
}

pub fn ensure_relay_job_unclaimed(store: &Store, spec: &ArtifactSpec) -> ToolResult<()> {
    let Some(holder) = store.delivery_using_relay_job(&spec.relay_job_id, now_ts())? else {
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

pub fn check_relay_ready_for(
    cfg: &Config,
    colab: &dyn Colab,
    session: &str,
    spec: &ArtifactSpec,
) -> Result<(), CapabilityValidationError> {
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
    if cfg.relay_admin_url.trim().is_empty() {
        return Err(not_ready("FORNAX_RELAY_ADMIN_URL is not set".to_string()));
    }
    check_relay_token_alive(cfg, spec, &not_ready)?;
    let result = colab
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
    cfg: &Config,
    spec: &ArtifactSpec,
    not_ready: &dyn Fn(String) -> CapabilityValidationError,
) -> Result<(), CapabilityValidationError> {
    let client = RelayClient::from_config(cfg).map_err(|message| not_ready(format!("relay client: {message}")))?;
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
