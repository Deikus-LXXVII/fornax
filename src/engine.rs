use crate::capabilities::{validate_existing_session_arg, validate_proc_pattern};
use crate::errors::CapabilityValidationError;
use crate::colab::{verify_active_session_on, Colab, SessionList, StopOutcome};
use crate::config::Config;
use crate::delivery::{ArtifactSpec, Delivery, Stage};
use crate::delivery_runner::{self, DeliveryClock, DeliveryContext, ElapsedSource, ExhaustedDelivery};
use crate::diagnosis::diagnose;
use crate::efficiency::{
    detect_inefficiency, is_gpu_tier, sample_from_probe, ALERT_LOW_GPU, ALERT_LOW_VRAM, NOTIFIED_LOW_GPU,
    NOTIFIED_LOW_VRAM, WARMUP_SEC,
};
use crate::errors::{ToolError, ToolResult};
use crate::events::EventKind;
use crate::experiment_card::{finished_card, launch_context, merge_card_into_record, ExperimentMeta};
use crate::experiments::append_experiment;
use crate::preflight::{validate_preflight, QueuedLaunch};
use crate::relay_client::install_staged_relay_on_session;
use crate::launcher::{
    build_launcher_script, build_started_job_check, deadman_seconds_from_env, parse_launcher_pid, LaunchPlan,
    STARTED_JOB_MARKER, UNFINISHED_LAUNCH_MARKER,
};
use crate::scrub::scrub_colab_output;
use crate::store::{Activity, Job, NewJob, SlotHold, Store, Transition, WaitRow};
use crate::telemetry::{build_vm_probe_script, parse_vm_probe_output, JobProbeSpec, VmProbe};
use crate::util::{iso_utc, now_ts, random_hex, stable_hash, truncate_chars};
use crate::waiter::{
    attempt_round, existing_session_result, queue_failure_message, still_holds_slot, AttemptContext, RoundOutcome,
};
use crate::wake::{NotifyThread, T3LoginState, T3LoginStore, ThreadWaker, WakeError};
use crate::watchdog::{
    detect_divergence, is_low_load, push_loss_point, VmKind, IDLE_STARTUP_GRACE_SEC, IDLE_WINDOW_SEC,
};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub const USAGE_INTERVAL_SEC: f64 = 120.0;
pub const IDLE_PROBE_SEC: f64 = 55.0;
pub const BASE_GRACE_SEC: f64 = 120.0;
pub const EXTENDED_GRACE_SEC: f64 = 420.0;
pub const QUEUE_SAFETY_SEC: f64 = 420.0;
pub const QUEUED_LAUNCH_NOTIFY_DELAY_SEC: f64 = 120.0;
pub const RESUMED_START_LIMIT_SEC: f64 = 3600.0;
pub const EXTEND_MIN_SEC: i64 = 60;
pub const EXTEND_MAX_SEC: i64 = 1800;
pub const EXTEND_WARN_THRESHOLD_SEC: i64 = 300;
pub const WARNING_LEAD_SEC: f64 = 300.0;

pub const AUTO_STOP_DISABLED_WARNING: &str =
    "auto_stop=false: the VM keeps billing compute units until you call fornax_stop_session; fornax will not stop it after this job.";
const INSIDE_VM_TRANSFER_WARNING: &str = "Running apt-get/rclone inside a Colab GPU VM can trigger server-side container termination; use fornax_relay with pure-Python HTTPS transfer instead.";

static INSIDE_VM_TRANSFER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:apt-get\s+[^\n]*\brclone\b|\brclone\s+(?:copy|sync|move|ls|lsd))")
        .expect("transfer warning pattern compiles")
});

pub fn append_warning(response: &mut Value, warning: &str) {
    match response.get_mut("warnings").and_then(Value::as_array_mut) {
        Some(existing) => existing.push(json!(warning)),
        None => response["warnings"] = json!([warning]),
    }
}

pub fn warns_about_inside_vm_transfer(command: &str) -> bool {
    INSIDE_VM_TRANSFER_RE.is_match(command)
}

pub fn probe_failure_summary(
    session: &str,
    outcome: &Result<crate::colab::CommandResult, CapabilityValidationError>,
) -> Option<String> {
    let reason = match outcome {
        Err(error) => format!("exec rejected: {}", truncate_chars(&scrub_colab_output(&error.message), 160)),
        Ok(result) if !result.ok() => format!(
            "exit_code={} detail={}",
            result.returncode,
            truncate_chars(&scrub_colab_output(&result.combined()).replace('\n', " | "), 200)
        ),
        Ok(result) if parse_vm_probe_output(&result.stdout).is_none() => {
            format!("unparseable probe output ({} bytes)", result.stdout.len())
        }
        Ok(_) => return None,
    };
    Some(format!("fornax probe failed session={session} {reason}"))
}

pub const POLL_RUNNING_SEC: u64 = 5;
pub const POLL_PENDING_SEC: u64 = 15;
pub const POLL_ACTIVE_VM_SEC: u64 = 60;
pub const POLL_IDLE_SEC: u64 = 300;

pub fn poll_interval_for(activity: &Activity) -> u64 {
    if activity.running_jobs > 0 {
        POLL_RUNNING_SEC
    } else if activity.pending_stops > 0 || activity.queued_waits > 0 {
        POLL_PENDING_SEC
    } else if activity.active_vms > 0 {
        POLL_ACTIVE_VM_SEC
    } else {
        POLL_IDLE_SEC
    }
}

#[derive(Default)]
pub struct Waker {
    pending: Mutex<bool>,
    signal: Condvar,
}

impl Waker {
    pub fn wake(&self) {
        let mut pending = self.pending.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *pending = true;
        self.signal.notify_all();
    }

    pub fn is_pending(&self) -> bool {
        *self.pending.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn wait(&self, timeout: Duration) {
        let mut pending = self.pending.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*pending {
            let (guard, _) = self
                .signal
                .wait_timeout(pending, timeout)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            pending = guard;
        }
        *pending = false;
    }
}

#[derive(Default)]
struct PollState {
    last_usage_ts: f64,
    last_probe: HashMap<String, f64>,
    last_probe_failure: HashMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct LaunchArgs {
    pub session: String,
    pub name: String,
    pub command: String,
    pub progress_path: String,
    pub log_path: String,
    pub proc_pattern: String,
    pub auto_stop: bool,
    pub disable_idle_watchdog: bool,
    pub preflight: Option<Value>,
    pub artifacts: Option<Value>,
    pub experiment: Option<Value>,
    pub notify_thread: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeliveryBatchOutcome {
    pub delivered: usize,
    pub failed: usize,
    pub waiting_for_login: bool,
}

pub struct Engine {
    pub cfg: Config,
    pub colab: Arc<dyn Colab>,
    pub store: Arc<Store>,
    pub t3_login_store: Arc<dyn T3LoginStore>,
    pub thread_waker: Arc<dyn ThreadWaker>,
    pub waker: Arc<Waker>,
    pub queue_waker: Arc<Waker>,
    pub delivery_waker: Arc<Waker>,
    pub notification_waker: Arc<Waker>,
    poll_state: Mutex<PollState>,
    session_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    last_poll: Mutex<Value>,
    queue_processor_active: AtomicBool,
    pub(crate) delivery_inflight: Arc<Mutex<HashSet<String>>>,
    pub(crate) relay_reconcile_at: Mutex<f64>,
    pub(crate) delivery_elapsed_source: ElapsedSource,
    artifact_launch_lock: Mutex<()>,
    notification_lock: Mutex<()>,
    rejected_login_digest: Mutex<Option<String>>,
    journal_write_failures: AtomicU64,
}

fn compact_payload(entries: Vec<(&str, Value)>) -> Value {
    let mut map = Map::new();
    for (key, value) in entries {
        let empty = match &value {
            Value::Null => true,
            Value::Array(items) => items.is_empty(),
            Value::String(text) => text.is_empty(),
            _ => false,
        };
        if !empty {
            map.insert(key.to_string(), value);
        }
    }
    Value::Object(map)
}

fn non_empty_argument(field: &str, value: &str, allowed: &str, hint: &str) -> Result<(), CapabilityValidationError> {
    if value.trim().is_empty() {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            format!("{field} must be a non-empty string"),
            field,
            json!(value),
            json!(allowed),
            hint,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum LaunchOrigin {
    Direct,
    Queued,
    Resumed { allocated_at: f64, may_still_start: bool },
}

fn queued_job_id(wait: &WaitRow) -> String {
    format!("job-{}", wait.wait_id.trim_start_matches("wait-"))
}

fn stored_json_matches(stored: Option<&str>, expected: Option<&Value>) -> bool {
    match (stored, expected) {
        (None, None) => true,
        (Some(raw), Some(value)) => serde_json::from_str::<Value>(raw).ok().as_ref() == Some(value),
        _ => false,
    }
}

fn queued_wait_differences(
    existing: &WaitRow,
    notify_thread: Option<&str>,
    launch_value: Option<&Value>,
    preflight: Option<&Value>,
) -> Vec<&'static str> {
    let mut differences = Vec::new();
    if existing.notify_thread.as_deref() != notify_thread {
        differences.push("notify_thread");
    }
    if !stored_json_matches(existing.launch_json.as_deref(), launch_value) {
        differences.push("launch");
    }
    if !stored_json_matches(existing.preflight_json.as_deref(), preflight) {
        differences.push("preflight");
    }
    differences
}

impl Engine {
    pub fn new(
        cfg: Config,
        colab: Arc<dyn Colab>,
        store: Arc<Store>,
        t3_login_store: Arc<dyn T3LoginStore>,
        thread_waker: Arc<dyn ThreadWaker>,
    ) -> Engine {
        Engine {
            cfg,
            colab,
            store,
            t3_login_store,
            thread_waker,
            waker: Arc::new(Waker::default()),
            queue_waker: Arc::new(Waker::default()),
            delivery_waker: Arc::new(Waker::default()),
            notification_waker: Arc::new(Waker::default()),
            poll_state: Mutex::new(PollState::default()),
            session_locks: Mutex::new(HashMap::new()),
            last_poll: Mutex::new(json!({"ts": null, "result": null, "error": null})),
            queue_processor_active: AtomicBool::new(false),
            delivery_inflight: Arc::new(Mutex::new(HashSet::new())),
            relay_reconcile_at: Mutex::new(0.0),
            delivery_elapsed_source: delivery_runner::real_elapsed_source(),
            artifact_launch_lock: Mutex::new(()),
            notification_lock: Mutex::new(()),
            rejected_login_digest: Mutex::new(None),
            journal_write_failures: AtomicU64::new(0),
        }
    }

    pub fn t3_login_state(&self, now: f64) -> T3LoginState {
        let login = self.t3_login_store.load();
        match T3LoginState::from_login(login.as_ref(), now) {
            T3LoginState::Valid { .. } if login.as_ref().is_some_and(|item| self.is_login_rejected(item)) => {
                T3LoginState::Rejected
            }
            other => other,
        }
    }

    fn is_login_rejected(&self, login: &crate::wake::T3Login) -> bool {
        let mut slot = self.rejected_login_digest.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(rejected) = slot.as_deref() else {
            return false;
        };
        if rejected == login.fingerprint() {
            return true;
        }
        *slot = None;
        false
    }

    fn set_login_rejected(&self, fingerprint: Option<String>) {
        let mut slot = self.rejected_login_digest.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = fingerprint;
    }

    pub fn can_wake_thread(&self, thread: Option<&str>, now: f64) -> bool {
        thread.is_some() && self.t3_login_state(now).is_valid()
    }

    pub fn with_delivery_elapsed_source(mut self, source: ElapsedSource) -> Engine {
        self.delivery_elapsed_source = source;
        self
    }

    pub fn journal_write_failures(&self) -> u64 {
        self.journal_write_failures.load(Ordering::SeqCst)
    }

    fn session_lock(&self, session: &str) -> Arc<Mutex<()>> {
        let mut locks = self.session_locks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        locks
            .entry(session.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    pub fn set_queue_processor_active(&self, active: bool) {
        self.queue_processor_active.store(active, Ordering::SeqCst);
    }

    pub fn queue_processor_active(&self) -> bool {
        self.queue_processor_active.load(Ordering::SeqCst)
    }

    pub fn last_poll_status(&self) -> Value {
        self.last_poll
            .lock()
            .map(|status| status.clone())
            .unwrap_or_else(|poisoned| poisoned.into_inner().clone())
    }

    fn record_poll_status(&self, now: f64, outcome: &ToolResult<Value>) {
        let status = match outcome {
            Ok(result) => json!({"ts": now, "result": result, "error": null}),
            Err(error) => json!({"ts": now, "result": null, "error": error.to_string()}),
        };
        *self.last_poll.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = status;
    }

    pub fn desired_poll_interval(&self) -> ToolResult<u64> {
        Ok(poll_interval_for(&self.store.activity()?))
    }

    pub fn poll_now(&self) -> ToolResult<Value> {
        self.poll_at(now_ts())
    }

    pub fn poll_at(&self, now: f64) -> ToolResult<Value> {
        let mut state = self.poll_state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let outcome = self.poll_locked(&mut state, now);
        self.record_poll_status(now, &outcome);
        outcome
    }

    pub fn poll_if_idle(&self, now: f64) -> Option<ToolResult<Value>> {
        let mut state = match self.poll_state.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return None,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        };
        let outcome = self.poll_locked(&mut state, now);
        self.record_poll_status(now, &outcome);
        Some(outcome)
    }

    fn poll_locked(&self, state: &mut MutexGuard<'_, PollState>, now: f64) -> ToolResult<Value> {
        let mut usage_ok: Option<bool> = None;
        let mut balance: Option<f64> = None;
        if now - state.last_usage_ts >= USAGE_INTERVAL_SEC {
            let usage = self.colab.usage();
            usage_ok = Some(usage.ok);
            balance = usage.balance_cu;
            if usage.ok {
                self.store.record_usage(&usage, now)?;
            }
            state.last_usage_ts = now;
        }

        let listed = self.colab.list_sessions();
        let sessions_ok = listed.ok;
        let live_active: Vec<_> = listed.sessions.iter().filter(|session| session.is_active()).collect();
        let live_active_names: Vec<String> = live_active.iter().map(|session| session.name.clone()).collect();

        let running_jobs = self.store.list_jobs("running")?;
        let mut jobs_by_session: HashMap<String, Vec<&Job>> = HashMap::new();
        for job in &running_jobs {
            jobs_by_session.entry(job.session_name.clone()).or_default().push(job);
        }

        let mut probes: HashMap<String, VmProbe> = HashMap::new();
        let mut auto_stopped: Vec<String> = Vec::new();
        let mut notifications_queued = 0usize;

        if sessions_ok {
            for session in live_active.iter().filter(|session| !session.is_orphan()) {
                let session_jobs = jobs_by_session.get(&session.name).cloned().unwrap_or_default();
                let due = !session_jobs.is_empty()
                    || state
                        .last_probe
                        .get(&session.name)
                        .is_none_or(|last| now - last >= IDLE_PROBE_SEC);
                if !due {
                    continue;
                }
                let specs: Vec<JobProbeSpec> = session_jobs
                    .iter()
                    .map(|job| JobProbeSpec {
                        job_id: job.job_id.clone(),
                        launcher_pid: job.launcher_pid,
                        progress_path: job.progress_path.clone(),
                        log_path: job.log_path.clone(),
                        proc_pattern: job.proc_pattern.clone(),
                    })
                    .collect();
                let script = build_vm_probe_script(&specs);
                let outcome = self.colab.exec_python(&session.name, &script, 40);
                match probe_failure_summary(&session.name, &outcome) {
                    Some(summary) => {
                        if state.last_probe_failure.get(&session.name) != Some(&summary) {
                            eprintln!("{summary}");
                            state.last_probe_failure.insert(session.name.clone(), summary);
                        }
                    }
                    None => {
                        state.last_probe_failure.remove(&session.name);
                        if let Some(parsed) = outcome.ok().and_then(|result| parse_vm_probe_output(&result.stdout)) {
                            state.last_probe.insert(session.name.clone(), now);
                            probes.insert(session.name.clone(), parsed);
                        }
                    }
                }
            }
            self.store.upsert_sessions(&listed.sessions, &probes, now)?;

            for job in &running_jobs {
                let session_alive = live_active_names.contains(&job.session_name);
                let vm_probe = probes.get(&job.session_name);
                let job_probe = vm_probe.and_then(|vm| vm.jobs.get(&job.job_id));
                if let Some(update) = self.store.update_job_from_probe(&job.job_id, job_probe, session_alive, now)? {
                    notifications_queued += self.after_update(update.job, update.transition, vm_probe, now)?;
                }
            }

            self.store.ensure_pending_deadlines(now)?;
            notifications_queued += self.send_stop_warnings(now)?;

            let mut due_sessions: Vec<String> = Vec::new();
            for session_name in self.store.stop_candidate_sessions()? {
                if !live_active_names.contains(&session_name) {
                    self.store.clear_stop_state(&session_name)?;
                    continue;
                }
                if self.store.is_session_due_for_stop(&session_name, now)? {
                    due_sessions.push(session_name);
                }
            }
            for session_name in due_sessions {
                let lock = self.session_lock(&session_name);
                let _session_guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                if !self.store.is_session_due_for_stop(&session_name, now)? {
                    continue;
                }
                let stopped = self.colab.stop_session(&session_name)?;
                if stopped.ok {
                    self.store.clear_stop_state(&session_name)?;
                    self.store.mark_session_stopped(&session_name, now)?;
                    self.store.mark_running_jobs_stopped(&session_name)?;
                    state.last_probe.remove(&session_name);
                    auto_stopped.push(session_name);
                }
            }
        }

        Ok(json!({
            "usage_ok": usage_ok,
            "sessions_ok": sessions_ok,
            "balance_cu": balance,
            "active_sessions": live_active.len(),
            "probed_sessions": probes.len(),
            "active_jobs": running_jobs.len(),
            "auto_stopped": auto_stopped,
            "notifications_queued": notifications_queued,
        }))
    }

    fn after_update(
        &self,
        job: Job,
        transition: Option<Transition>,
        vm_probe: Option<&VmProbe>,
        now: f64,
    ) -> ToolResult<usize> {
        if let Some(found) = &transition {
            let label = match found {
                Transition::Completed => "completed",
                Transition::Failed => "failed",
                Transition::SessionLost => "session_lost",
            };
            eprintln!("fornax job {} session={} transition={label}", job.job_id, job.session_name);
            self.delivery_waker.wake();
            if let Some(gpu) = vm_probe.and_then(|vm| vm.gpus.first()) {
                self.store.record_job_sample(&job.job_id, now, gpu.util_pct, gpu.vram_used_mb)?;
            }
        }
        match transition {
            Some(Transition::Completed) => self.handle_finished(job, EventKind::JobCompleted, now),
            Some(Transition::Failed) => self.handle_finished(job, EventKind::JobFailed, now),
            Some(Transition::SessionLost) => {
                let queued = self.enqueue_job_event(&job, EventKind::JobSessionLost, None, Vec::new(), now)?;
                self.archive_job(&job, "job_session_lost", now);
                Ok(usize::from(queued))
            }
            None if job.status == "running" => self.run_watchdogs(job, vm_probe, now),
            None => Ok(0),
        }
    }

    fn resolve_launch_accelerator(&self, session: &str) -> String {
        let stored = self.session_accelerator(session);
        if !stored.is_empty() {
            return stored;
        }
        self.colab
            .list_sessions()
            .find_active(session)
            .map(|live| live.accelerator.clone())
            .unwrap_or_default()
    }

    fn session_accelerator(&self, session: &str) -> String {
        self.store
            .get_session(session)
            .ok()
            .flatten()
            .map(|row| row.accelerator)
            .unwrap_or_default()
    }

    fn job_payload(&self, job: &Job, event: &str, auto_stop_in: Option<f64>, extra: Vec<(&str, Value)>) -> Value {
        let mut entries = vec![
            ("event", json!(event)),
            ("job_id", json!(job.job_id)),
            ("session", json!(job.session_name)),
            ("status", json!(job.status)),
            ("accelerator", json!(self.session_accelerator(&job.session_name))),
            ("auto_stop_in_sec", json!(auto_stop_in)),
            ("alerts", json!(job.alerts)),
            ("diagnosis", job.diagnosis.clone().unwrap_or(Value::Null)),
            ("last_line", json!(truncate_chars(&scrub_colab_output(&job.last_line), 240))),
        ];
        entries.extend(extra);
        compact_payload(entries)
    }

    pub(crate) fn enqueue_job_event(
        &self,
        job: &Job,
        kind: EventKind,
        auto_stop_in: Option<f64>,
        extra: Vec<(&str, Value)>,
        now: f64,
    ) -> ToolResult<bool> {
        let Some(thread) = job.notify_thread.as_deref() else {
            return Ok(false);
        };
        let payload = self.job_payload(job, kind.name(), auto_stop_in, extra);
        self.store
            .enqueue_event_notification(thread, kind, None, Some(&job.job_id), &payload, now, now)?;
        self.notification_waker.wake();
        Ok(true)
    }

    pub fn deliver_due_notifications(&self, now: f64) -> ToolResult<DeliveryBatchOutcome> {
        let _guard = self.notification_lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.store.maintain_notifications(now)?;
        let mut outcome = DeliveryBatchOutcome::default();
        let due_rows = self.store.due_notifications(now)?;
        if due_rows.is_empty() {
            return Ok(outcome);
        }
        let login = self.t3_login_store.load();
        if login.as_ref().is_some_and(|item| self.is_login_rejected(item)) {
            outcome.waiting_for_login = true;
            return Ok(outcome);
        }
        for due in due_rows {
            let Some(row) = self.store.claim_notification(due.id)? else {
                continue;
            };
            let thread = match NotifyThread::parse(&row.thread) {
                Ok(parsed) => parsed,
                Err(error) => {
                    self.store.record_notification_failure(row.id, &error, now)?;
                    outcome.failed += 1;
                    continue;
                }
            };
            match self.thread_waker.wake(&thread, &row.message) {
                Ok(delivery) => {
                    self.set_login_rejected(None);
                    self.store.mark_notification_delivered(row.id, delivery, now)?;
                    if let Some(job_id) = &row.job_id {
                        self.store.mark_job_notified(job_id, &row.kind, now)?;
                    }
                    outcome.delivered += 1;
                }
                Err(error @ (WakeError::LoginMissing | WakeError::LoginExpired | WakeError::Unauthorized { .. })) => {
                    if let WakeError::Unauthorized { login_fingerprint } = &error {
                        self.set_login_rejected(Some(login_fingerprint.clone()));
                    }
                    self.store.record_notification_waiting_for_login(row.id, &error.summary(), now)?;
                    outcome.waiting_for_login = true;
                    break;
                }
                Err(error) => {
                    self.store.record_notification_failure(row.id, &error.summary(), now)?;
                    outcome.failed += 1;
                }
            }
        }
        Ok(outcome)
    }

    pub fn next_notification_wait(&self, now: f64, waiting_for_login: bool) -> Duration {
        if waiting_for_login {
            return Duration::from_secs(15);
        }
        match self.store.next_notification_at().ok().flatten() {
            Some(next) => Duration::from_secs_f64((next - now).clamp(1.0, 60.0)),
            None => Duration::from_secs(60),
        }
    }

    fn handle_finished(&self, mut job: Job, kind: EventKind, now: f64) -> ToolResult<usize> {
        let event = kind.name();
        if kind == EventKind::JobFailed {
            let diagnosis = diagnose(&job.log_tail, &job.alerts);
            if let Some(found) = &diagnosis {
                self.store.set_job_diagnosis(&job.job_id, found)?;
            }
            job.diagnosis = diagnosis;
        }
        let will_wake = self.can_wake_thread(job.notify_thread.as_deref(), now);
        let grace = if will_wake { EXTENDED_GRACE_SEC } else { BASE_GRACE_SEC };
        let auto_stop_in = job.auto_stop.then_some(grace);
        let queued = self.enqueue_job_event(&job, kind, auto_stop_in, Vec::new(), now)?;
        if will_wake && job.auto_stop {
            self.store
                .set_job_stop(&job.job_id, true, Some(now + EXTENDED_GRACE_SEC), false, None)?;
        }
        if let Some(refreshed) = self.store.get_job(&job.job_id)? {
            job = refreshed;
        }
        self.archive_job(&job, event, now);
        Ok(usize::from(queued))
    }

    fn snapshot_usage_after(&self, finished_at: f64, now: f64) {
        let latest_ts = self.store.latest_usage().ok().flatten().and_then(|usage| usage["ts"].as_f64());
        if latest_ts.is_some_and(|ts| ts >= finished_at) {
            return;
        }
        let usage = self.colab.usage();
        if usage.ok {
            let _ = self.store.record_usage(&usage, now.max(finished_at));
        }
    }

    fn archive_job(&self, job: &Job, event: &str, now: f64) {
        let end = job.finished_at.unwrap_or(now);
        self.snapshot_usage_after(end, now);
        let record = json!({
            "ts": iso_utc(now),
            "event": event,
            "job_id": job.job_id,
            "name": job.name,
            "session": job.session_name,
            "accelerator": self.session_accelerator(&job.session_name),
            "status": job.status,
            "command": truncate_chars(&scrub_colab_output(&job.command), 300),
            "duration_sec": (end - job.created_at).max(0.0).round(),
            "step": job.step,
            "total_steps": job.total_steps,
            "progress_pct": job.progress_pct,
            "loss": job.loss,
            "eval_loss": job.eval_loss,
            "alerts": job.alerts,
            "diagnosis": job.diagnosis,
            "efficiency_hint": job.efficiency.hint,
            "last_line": truncate_chars(&scrub_colab_output(&job.last_line), 240),
        });
        let mut record = record;
        if let Some(card) = finished_card(&self.store, job, event, &self.session_accelerator(&job.session_name), now) {
            merge_card_into_record(&mut record, &card);
            let _ = self.store.set_job_card(&job.job_id, &card);
        }
        if let Err(error) = append_experiment(&self.cfg.experiments_dir(), &record, now) {
            let failures = self.journal_write_failures.fetch_add(1, Ordering::SeqCst) + 1;
            eprintln!(
                "fornax experiment journal write failed job={} event={event} total_failures={failures}: {error}",
                job.job_id
            );
        }
    }

    fn send_stop_warnings(&self, now: f64) -> ToolResult<usize> {
        let mut queued = 0;
        for job in self.store.jobs_needing_warning(now)? {
            let remaining = job.stop_after_ts.map(|deadline| (deadline - now).max(0.0).round());
            if self.enqueue_job_event(&job, EventKind::AutoStopWarning, remaining, Vec::new(), now)? {
                queued += 1;
                self.store.mark_warned(&job.job_id, now)?;
            }
        }
        Ok(queued)
    }

    fn vm_kind(&self, accelerator: &str, vm: &VmProbe) -> VmKind {
        if is_gpu_tier(accelerator) {
            if vm.gpus.is_empty() {
                VmKind::Unmonitored
            } else {
                VmKind::Gpu
            }
        } else if accelerator == "CPU" {
            VmKind::Cpu
        } else {
            VmKind::Unmonitored
        }
    }

    fn run_watchdogs(&self, mut job: Job, vm_probe: Option<&VmProbe>, now: f64) -> ToolResult<usize> {
        let age = (now - job.created_at).max(0.0);
        let accelerator = self.session_accelerator(&job.session_name);
        let mut changed = false;
        let mut sent = 0usize;

        if let Some(gpu) = vm_probe.and_then(|vm| vm.gpus.first()) {
            self.store.record_job_sample(&job.job_id, now, gpu.util_pct, gpu.vram_used_mb)?;
        }

        if let Some(vm) = vm_probe {
            sent += self.watch_idle(&mut job, vm, &accelerator, age, now, &mut changed)?;
            sent += self.watch_efficiency(&mut job, vm, &accelerator, age, now, &mut changed);
        }
        sent += self.watch_divergence(&mut job, now, &mut changed);

        if changed {
            self.store.save_job_watch(&job)?;
        }
        Ok(sent)
    }

    fn watch_idle(
        &self,
        job: &mut Job,
        vm: &VmProbe,
        accelerator: &str,
        age: f64,
        now: f64,
        changed: &mut bool,
    ) -> ToolResult<usize> {
        if job.disable_idle_watchdog || age < IDLE_STARTUP_GRACE_SEC {
            return Ok(0);
        }
        let kind = self.vm_kind(accelerator, vm);
        let gpu_util = vm.gpus.first().and_then(|gpu| gpu.util_pct);
        let low_load = is_low_load(kind, gpu_util, vm.cpu_pct);
        let progress_hash = stable_hash(&format!("{:?}|{}", job.step, job.last_line));
        let progress_changed = job.last_progress_hash.as_deref() != Some(progress_hash.as_str());
        if progress_changed {
            job.last_progress_hash = Some(progress_hash);
            *changed = true;
        }

        if !low_load || progress_changed {
            if job.idle_since_ts.is_some() {
                job.idle_since_ts = None;
                *changed = true;
            }
            if job.stop_pending {
                self.store.set_job_stop(&job.job_id, false, None, false, None)?;
                job.stop_pending = false;
                job.stop_after_ts = None;
            }
            if job.alerts.iter().any(|alert| alert == "idle_job_detected") {
                job.alerts.retain(|alert| alert != "idle_job_detected");
                *changed = true;
            }
            return Ok(0);
        }

        let Some(idle_since) = job.idle_since_ts else {
            job.idle_since_ts = Some(now);
            *changed = true;
            return Ok(0);
        };
        if now - idle_since < IDLE_WINDOW_SEC || job.alerts.iter().any(|alert| alert == "idle_job_detected") {
            return Ok(0);
        }
        job.alerts.push("idle_job_detected".to_string());
        *changed = true;
        let will_wake = self.can_wake_thread(job.notify_thread.as_deref(), now);
        let grace = if will_wake { EXTENDED_GRACE_SEC } else { BASE_GRACE_SEC };
        if job.auto_stop {
            self.store
                .set_job_stop(&job.job_id, true, Some(now + grace), false, None)?;
            job.stop_pending = true;
        }
        let auto_stop_in = job.auto_stop.then_some(grace);
        let queued = self.enqueue_job_event(job, EventKind::IdleJobDetected, auto_stop_in, Vec::new(), now)?;
        Ok(usize::from(queued))
    }

    fn watch_efficiency(
        &self,
        job: &mut Job,
        vm: &VmProbe,
        accelerator: &str,
        age: f64,
        now: f64,
        changed: &mut bool,
    ) -> usize {
        if !is_gpu_tier(accelerator) || age < WARMUP_SEC {
            return 0;
        }
        let Some(gpu) = vm.gpus.first() else {
            return 0;
        };
        let Some(sample) = sample_from_probe(now, gpu.util_pct, gpu.vram_used_mb, gpu.vram_total_mb, vm.cpu_pct, gpu.power_w)
        else {
            return 0;
        };
        job.efficiency.record(sample);
        *changed = true;
        let Some(detection) = detect_inefficiency(&job.efficiency, age) else {
            return 0;
        };
        job.efficiency.hint = Some(detection.hint.clone());
        let mut sent = 0;
        for (alert, bit, kind) in [
            (ALERT_LOW_GPU, NOTIFIED_LOW_GPU, EventKind::LowGpuUtilization),
            (ALERT_LOW_VRAM, NOTIFIED_LOW_VRAM, EventKind::LowVramUnderuse),
        ] {
            if !detection.alerts.contains(&alert) {
                continue;
            }
            if !job.alerts.iter().any(|present| present == alert) {
                job.alerts.push(alert.to_string());
            }
            if job.efficiency_notified & bit == 0 {
                job.efficiency_notified |= bit;
                let queued = self
                    .enqueue_job_event(job, kind, None, vec![("efficiency_hint", detection.hint.clone())], now)
                    .unwrap_or(false);
                sent += usize::from(queued);
            }
        }
        sent
    }

    fn watch_divergence(&self, job: &mut Job, now: f64, changed: &mut bool) -> usize {
        let value = job.loss.or(job.eval_loss);
        if let Some(value) = value {
            if push_loss_point(&mut job.loss_history, job.step, value) {
                *changed = true;
            }
        }
        if job.diverged_notified {
            return 0;
        }
        let non_finite = job.alerts.iter().any(|alert| alert == "nan_loss");
        let Some(reason) = detect_divergence(&job.loss_history, non_finite) else {
            return 0;
        };
        job.diverged_notified = true;
        if !job.alerts.iter().any(|alert| alert == "training_diverged") {
            job.alerts.push("training_diverged".to_string());
        }
        *changed = true;
        let queued = self
            .enqueue_job_event(job, EventKind::TrainingDiverged, None, vec![("reason", json!(reason.as_str()))], now)
            .unwrap_or(false);
        usize::from(queued)
    }

    pub fn verify_active_session(&self, session: &str) -> ToolResult<String> {
        verify_active_session_on(self.colab.as_ref(), session)
    }

    fn delivery_context(&self) -> DeliveryContext<'_> {
        DeliveryContext {
            cfg: &self.cfg,
            colab: self.colab.as_ref(),
            store: self.store.as_ref(),
        }
    }

    fn enqueue_exhausted_delivery(&self, exhausted: ExhaustedDelivery) {
        if let Ok(Some(job)) = self.store.get_job(&exhausted.job_id) {
            let _ = self.enqueue_job_event(
                &job,
                EventKind::DeliveryFailed,
                None,
                vec![
                    ("step", json!(exhausted.step.as_str())),
                    ("error", json!(exhausted.error)),
                    ("failures", json!(exhausted.failures)),
                ],
                exhausted.at,
            );
        }
    }

    pub fn process_deliveries_now(&self) -> ToolResult<usize> {
        self.process_deliveries_at(now_ts())
    }

    pub fn reconcile_relay_copies(&self, now: f64) -> ToolResult<usize> {
        delivery_runner::reconcile_relay_copies(&self.cfg, &self.store, &self.relay_reconcile_at, now)
    }

    pub fn process_deliveries_at(&self, now: f64) -> ToolResult<usize> {
        let context = self.delivery_context();
        let housekeeping_changed = delivery_runner::deliveries_housekeeping(&context, &self.relay_reconcile_at, now)?;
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
        let context = self.delivery_context();
        let clock = DeliveryClock::starting_at(now, &self.delivery_elapsed_source);
        let mut processed = 0;
        for snapshot in snapshots {
            let Some(_claim) = delivery_runner::claim_delivery(&self.delivery_inflight, &snapshot.job_id) else {
                continue;
            };
            let outcome = delivery_runner::run_claimed_delivery(&context, &snapshot.job_id, &clock)?;
            if let Some(exhausted) = outcome.exhausted {
                self.enqueue_exhausted_delivery(exhausted);
            }
            if outcome.progress.changed_state() {
                processed += 1;
            }
        }
        Ok(processed)
    }

    pub fn spawn_due_deliveries(self: &Arc<Engine>, now: f64) -> ToolResult<usize> {
        Ok(self.spawn_due_deliveries_joinable(now)?.len())
    }

    pub fn spawn_due_deliveries_joinable(self: &Arc<Engine>, now: f64) -> ToolResult<Vec<std::thread::JoinHandle<()>>> {
        let context = self.delivery_context();
        if delivery_runner::deliveries_housekeeping(&context, &self.relay_reconcile_at, now)? {
            self.waker.wake();
        }
        let mut workers = Vec::new();
        for delivery in self.store.due_deliveries(now)? {
            let job_id = delivery.job_id;
            let Some(claim) = delivery_runner::claim_delivery(&self.delivery_inflight, &job_id) else {
                continue;
            };
            let engine = Arc::clone(self);
            workers.push(std::thread::spawn(move || {
                let _claim = claim;
                let clock = DeliveryClock::starting_at(now, &engine.delivery_elapsed_source);
                let context = engine.delivery_context();
                match delivery_runner::run_claimed_delivery(&context, &job_id, &clock) {
                    Ok(outcome) => {
                        if let Some(exhausted) = outcome.exhausted {
                            engine.enqueue_exhausted_delivery(exhausted);
                        }
                        if outcome.progress.changed_state() {
                            engine.waker.wake();
                            engine.delivery_waker.wake();
                        }
                    }
                    Err(error) => eprintln!("fornax delivery {job_id} error: {error}"),
                }
            }));
        }
        Ok(workers)
    }

    pub fn job_payload_with_delivery(&self, job: &Job, now: f64) -> ToolResult<Value> {
        delivery_runner::job_payload_with_delivery(&self.store, job, now)
    }

    pub fn ensure_relay_job_unclaimed(&self, spec: &ArtifactSpec) -> ToolResult<()> {
        delivery_runner::ensure_relay_job_unclaimed(&self.store, spec)
    }

    pub fn check_relay_ready_for(&self, session: &str, spec: &ArtifactSpec) -> Result<(), CapabilityValidationError> {
        delivery_runner::check_relay_ready_for(&self.cfg, self.colab.as_ref(), session, spec)
    }

    pub fn launch_job(&self, args: LaunchArgs) -> ToolResult<Value> {
        self.launch_job_as(format!("job-{}", random_hex(5)), LaunchOrigin::Direct, args)
    }

    fn launch_job_as(&self, job_id: String, origin: LaunchOrigin, args: LaunchArgs) -> ToolResult<Value> {
        let requested_session = validate_existing_session_arg(&args.session)?;
        non_empty_argument("name", &args.name, "non-empty string", "Provide a short descriptive job name such as 'train-lora'.")?;
        non_empty_argument(
            "command",
            &args.command,
            "non-empty shell command string",
            "Provide the shell command to run inside the Colab VM.",
        )?;
        let clean_pattern = validate_proc_pattern(&args.proc_pattern)?;
        let session_mutex = self.session_lock(&requested_session);
        let _session_guard = session_mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let LaunchOrigin::Resumed { allocated_at, .. } = origin {
            if self.store.has_job_since(&requested_session, allocated_at)? {
                return Err(ToolError::Runtime(format!("another job started on {requested_session} after the allocation")));
            }
        }
        let _artifact_guard = args
            .artifacts
            .is_some()
            .then(|| self.artifact_launch_lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        let clean_session = self.verify_active_session(&requested_session)?;
        let experiment_meta = ExperimentMeta::from_value(args.experiment.as_ref())?;
        let script_digest = experiment_meta.resolve_script_digest(&args.command)?;
        let accelerator = self.resolve_launch_accelerator(&clean_session);
        let validated_preflight = match args.preflight.as_ref().filter(|value| !value.is_null()) {
            Some(raw) => {
                let tiers = vec![if accelerator.is_empty() { "GPU".to_string() } else { accelerator.clone() }];
                Some(validate_preflight(Some(raw), &tiers)?.to_json())
            }
            None => None,
        };
        let already_running = match origin {
            LaunchOrigin::Resumed { may_still_start, .. } if args.artifacts.is_some() || !may_still_start => {
                let started = self.job_started_on_vm(&clean_session, &job_id)?;
                if !started && !may_still_start {
                    return Err(ToolError::Runtime(format!(
                        "{job_id} never started on {clean_session}, and the allocation is too old to start it now"
                    )));
                }
                started
            }
            _ => false,
        };
        let artifact_spec = match &args.artifacts {
            Some(raw) => {
                let spec = ArtifactSpec::parse(raw)?;
                self.ensure_relay_job_unclaimed(&spec)?;
                if !already_running {
                    if !matches!(origin, LaunchOrigin::Direct) {
                        install_staged_relay_on_session(&self.cfg, self.colab.as_ref(), &clean_session, &spec.relay_job_id)?;
                    }
                    self.check_relay_ready_for(&clean_session, &spec)?;
                }
                Some(spec)
            }
            None => None,
        };
        let slug: String = args
            .name
            .chars()
            .map(|ch| if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' { ch } else { '_' })
            .collect();
        let slug = slug.trim_matches('_').to_string();
        let slug = if slug.is_empty() { job_id.clone() } else { slug };
        let log_target = if args.log_path.is_empty() { format!("/content/{slug}.log") } else { args.log_path.clone() };
        let done_tag = format!("__FORNAX_DONE__:{job_id}");
        let plan = LaunchPlan {
            job_id: &job_id,
            command: &args.command,
            log_path: &log_target,
            done_tag: &done_tag,
            deadman_sec: deadman_seconds_from_env(),
        };
        let launcher = build_launcher_script(&plan);

        let result = match self.colab.exec_python(&clean_session, &launcher, 45) {
            Ok(result) if result.ok() => result,
            Ok(result) => {
                return Err(ToolError::Runtime(format!(
                    "failed to launch detached job on {clean_session}: {}",
                    truncate_chars(&result.combined(), 400)
                )));
            }
            Err(error) => return Err(error.into()),
        };
        if result.stdout.contains(UNFINISHED_LAUNCH_MARKER) {
            return Err(ToolError::Runtime(format!("an earlier launch of {job_id} on {clean_session} stopped halfway")));
        }
        let launcher_pid = parse_launcher_pid(&result.stdout);
        let experiment_context = launch_context(&experiment_meta, &job_id, &script_digest, &accelerator);
        let job = self.store.create_job_and_clear_stop_state(
            NewJob {
                job_id: Some(job_id.clone()),
                name: args.name.trim().to_string(),
                session_name: clean_session,
                command: args.command,
                progress_path: args.progress_path,
                log_path: log_target,
                proc_pattern: clean_pattern,
                done_marker: done_tag,
                auto_stop: args.auto_stop,
                launcher_pid,
                disable_idle_watchdog: args.disable_idle_watchdog,
                preflight: validated_preflight,
                experiment: Some(experiment_context),
                notify_thread: args.notify_thread,
            },
            artifact_spec.as_ref(),
            now_ts(),
        )?;
        self.waker.wake();
        let mut response = json!({
            "launched": true,
            "job": job.to_json(now_ts()),
            "output": truncate_chars(&result.stdout, 300),
        });
        if let Some(spec) = &artifact_spec {
            response["artifacts"] = spec.to_json();
            response["delivery"] = json!({"state": Stage::Pending.as_str()});
        }
        if warns_about_inside_vm_transfer(&job.command) {
            response["warnings"] = json!([INSIDE_VM_TRANSFER_WARNING]);
        }
        Ok(response)
    }

    pub fn extend_auto_stop(&self, job_id: &str, seconds: i64, now: f64) -> ToolResult<Job> {
        let Some(job) = self.store.get_job(job_id)? else {
            return Err(CapabilityValidationError::new(
                "job_not_found",
                format!("job '{job_id}' does not exist"),
                "job_id",
                json!(job_id),
                json!("an existing job_id"),
                "Call fornax_job_status without job_id to list tracked jobs.",
            )
            .into());
        };
        if !job.stop_pending {
            return Err(CapabilityValidationError::new(
                "no_pending_auto_stop",
                format!("job '{job_id}' has no pending auto-stop to extend"),
                "extend_auto_stop_sec",
                json!(seconds),
                json!("a job with stop_pending=true"),
                "extend_auto_stop_sec only moves an existing finite deadline; it never creates an indefinite hold.",
            )
            .into());
        }
        let clamped = seconds.clamp(EXTEND_MIN_SEC, EXTEND_MAX_SEC);
        let warn = clamped > EXTEND_WARN_THRESHOLD_SEC;
        let warned_at = if warn { None } else { job.auto_stop_warned_at };
        self.store
            .set_job_stop(job_id, true, Some(now + clamped as f64), warn, warned_at)?;
        Ok(self.store.get_job(job_id)?.unwrap_or(job))
    }

    pub fn stop_session(&self, name: &str, now: f64) -> ToolResult<StopOutcome> {
        let clean = validate_existing_session_arg(name)?;
        let outcome = self.colab.stop_session(&clean)?;
        if outcome.ok {
            self.store.clear_stop_state(&clean)?;
            self.store.mark_session_stopped(&clean, now)?;
            self.store.mark_running_jobs_stopped(&clean)?;
        }
        Ok(outcome)
    }

    pub fn enqueue_wait(
        &self,
        session: &str,
        tiers: &[String],
        high_mem: bool,
        max_wait_sec: i64,
        poll_interval_sec: i64,
        now: f64,
    ) -> ToolResult<Value> {
        self.enqueue_wait_with_launch(session, tiers, high_mem, max_wait_sec, poll_interval_sec, None, None, None, now)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_wait_with_launch(
        &self,
        session: &str,
        tiers: &[String],
        high_mem: bool,
        max_wait_sec: i64,
        poll_interval_sec: i64,
        notify_thread: Option<&str>,
        launch: Option<&QueuedLaunch>,
        preflight: Option<&Value>,
        now: f64,
    ) -> ToolResult<Value> {
        let message = if notify_thread.is_some() {
            "Queued. Fornax will send a message to your thread on each event. Keep working or end your turn; never sleep on a timer."
        } else {
            "Queued without a T3 thread id (T3CODE_THREAD_ID was unset). Check fornax_overview or fornax_job_status later; never sleep on a timer."
        };
        let launch_value = launch.map(QueuedLaunch::to_json);
        if let Some(existing) = self.store.find_queued_wait_for_session(session)? {
            let differences = queued_wait_differences(&existing, notify_thread, launch_value.as_ref(), preflight);
            if !differences.is_empty() {
                let summary = differences.join(", ");
                return Err(CapabilityValidationError::new(
                    "wait_already_queued",
                    format!("session '{session}' already has queued wait '{}' with different {summary}", existing.wait_id),
                    "session",
                    json!(session),
                    json!({"existing_wait_id": existing.wait_id, "different_fields": differences}),
                    format!("Wait for '{}' to settle or choose a different session name before changing {summary}.", existing.wait_id),
                )
                .into());
            }
            return Ok(json!({
                "queued": true,
                "already_queued": true,
                "wait_id": existing.wait_id,
                "session": existing.session_name,
                "tiers": existing.tiers,
                "message": message,
            }));
        }
        let launch_json = launch_value.as_ref().map(Value::to_string);
        let preflight_json = preflight.map(Value::to_string);
        let wait = self.store.enqueue_wait_with_launch(
            session,
            tiers,
            high_mem,
            max_wait_sec,
            poll_interval_sec,
            notify_thread,
            launch_json.as_deref(),
            preflight_json.as_deref(),
            now,
        )?;
        self.waker.wake();
        self.queue_waker.wake();
        let mut response = json!({
            "queued": true,
            "wait_id": wait.wait_id,
            "session": wait.session_name,
            "tiers": wait.tiers,
            "message": message,
        });
        if notify_thread.is_some() && !self.t3_login_state(now).is_valid() {
            response["t3_login_warning"] =
                json!("T3 login is missing or expired; notifications stay pending until the owner runs fornax t3-login.");
        }
        if !self.queue_processor_active() {
            response["warning"] = json!(
                "fornax-daemon is not running, so nothing will process this wait until it starts; run fornax-daemon."
            );
        }
        Ok(response)
    }

    fn job_started_on_vm(&self, session: &str, job_id: &str) -> ToolResult<bool> {
        let answer = self.colab.exec_python(session, &build_started_job_check(job_id), 45)?;
        if !answer.ok() {
            return Err(ToolError::Runtime(format!("cannot check {job_id} on {session}: {}", answer.combined())));
        }
        Ok(answer.stdout.contains(STARTED_JOB_MARKER))
    }

    fn run_queued_launch(&self, wait: &WaitRow, raw_launch: &str, origin: LaunchOrigin) -> Result<String, String> {
        let queued = QueuedLaunch::from_stored(raw_launch)
            .ok_or_else(|| "stored launch_json is invalid".to_string())?;
        let preflight = wait
            .preflight_json
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok());
        let launched = self
            .launch_job_as(queued_job_id(wait), origin, LaunchArgs {
                session: wait.session_name.clone(),
                name: queued.name,
                command: queued.command,
                progress_path: queued.progress_path,
                log_path: queued.log_path,
                proc_pattern: queued.proc_pattern,
                auto_stop: queued.auto_stop,
                disable_idle_watchdog: queued.disable_idle_watchdog,
                preflight,
                artifacts: queued.artifacts,
                experiment: queued.experiment,
                notify_thread: wait.notify_thread.clone(),
            })
            .map_err(|error| error.to_string())?;
        launched["job"]["job_id"]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "launched job response carried no job_id".to_string())
    }

    fn wait_payload(&self, wait: &WaitRow, event: &str, status: &str, accelerator: Option<&str>, message: Option<&str>) -> Value {
        compact_payload(vec![
            ("event", json!(event)),
            ("wait_id", json!(wait.wait_id)),
            ("session", json!(wait.session_name)),
            ("status", json!(status)),
            ("accelerator", json!(accelerator)),
            (
                "auto_stop_in_sec",
                json!((event == "gpu_allocated").then_some(QUEUE_SAFETY_SEC)),
            ),
            ("last_line", json!(message.map(|text| truncate_chars(&scrub_colab_output(text), 240)))),
        ])
    }

    fn finish_queued_launch(
        &self,
        wait: &WaitRow,
        notification_id: Option<i64>,
        mut payload: Value,
        outcome: Result<String, String>,
        now: f64,
    ) -> ToolResult<()> {
        if let Some(fields) = payload.as_object_mut() {
            match outcome {
                Ok(job_id) => {
                    fields.remove("auto_stop_in_sec");
                    fields.insert("job_id".to_string(), json!(job_id));
                }
                Err(error) => {
                    let message = truncate_chars(&scrub_colab_output(&error), 400);
                    fields.insert("launch_error".to_string(), json!(message));
                }
            }
        }
        match (notification_id, wait.notify_thread.as_deref()) {
            (Some(id), Some(thread)) => {
                self.store.update_or_followup_wait_notification(
                    id,
                    thread,
                    EventKind::GpuAllocated,
                    &wait.wait_id,
                    &payload,
                    now,
                )?;
            }
            _ => self.store.finish_pending_launch(&wait.wait_id)?,
        }
        Ok(())
    }

    pub fn protect_interrupted_launches(&self, now: f64) -> ToolResult<()> {
        Ok(self.store.protect_pending_launches(now, now + QUEUED_LAUNCH_NOTIFY_DELAY_SEC, now + QUEUE_SAFETY_SEC)?)
    }

    fn resume_launch(&self, wait: &WaitRow, allocated_at: f64, now: f64) -> ToolResult<Result<String, String>> {
        let job_id = queued_job_id(wait);
        if self.store.get_job(&job_id)?.is_some() {
            return Ok(Ok(job_id));
        }
        let raw_launch = wait.launch_json.as_deref().unwrap_or_default();
        let may_still_start = now - allocated_at < RESUMED_START_LIMIT_SEC;
        let origin = LaunchOrigin::Resumed { allocated_at, may_still_start };
        Ok(self.run_queued_launch(wait, raw_launch, origin).map_err(|error| {
            format!("Fornax restarted during this launch; check the VM before you start the job again: {error}")
        }))
    }

    fn resume_interrupted_launches(&self, now: f64) -> ToolResult<()> {
        for wait in self.store.waits_with_pending_launch()? {
            let Some(allocated_at) = wait.launch_pending_since else { continue };
            let outcome = self.resume_launch(&wait, allocated_at, now)?;
            let mut payload = self.wait_payload(&wait, "gpu_allocated", "allocated", wait.allocated_tier.as_deref(), None);
            let auto_stop_at = self.store.get_session(&wait.session_name)?.and_then(|session| session.auto_stop_after_ts);
            if let Some(fields) = payload.as_object_mut() {
                match auto_stop_at {
                    Some(deadline) => fields.insert("auto_stop_in_sec".to_string(), json!((deadline - now).max(0.0).round())),
                    None => fields.remove("auto_stop_in_sec"),
                };
            }
            let notification_id = self.store.allocation_notification_id(&wait.wait_id)?;
            self.finish_queued_launch(&wait, notification_id, payload, outcome, now)?;
            self.notification_waker.wake();
        }
        Ok(())
    }

    fn settle_wait(&self, wait: &WaitRow, result: &Value, now: f64) -> ToolResult<()> {
        if result.get("allocated").and_then(Value::as_bool) == Some(true) {
            let tier = result.get("accelerator").and_then(Value::as_str).unwrap_or("").to_string();
            let reused = result.get("reused").and_then(Value::as_bool) == Some(true);
            let safety_deadline = (!reused).then_some(now + QUEUE_SAFETY_SEC);
            let mut payload = self.wait_payload(wait, "gpu_allocated", "allocated", Some(&tier), None);
            if reused {
                if let Some(fields) = payload.as_object_mut() {
                    fields.remove("auto_stop_in_sec");
                    fields.insert("reused".to_string(), json!(true));
                }
            }
            let initial_next_attempt = if wait.launch_json.is_some() {
                now + QUEUED_LAUNCH_NOTIFY_DELAY_SEC
            } else {
                now
            };
            let Some(notification_id) = self.store.settle_allocated_wait(
                &wait.wait_id,
                &wait.session_name,
                &tier,
                safety_deadline,
                wait.notify_thread.as_deref(),
                &payload,
                now,
                initial_next_attempt,
            )? else {
                return Ok(());
            };
            if let Some(raw_launch) = &wait.launch_json {
                let outcome = self.run_queued_launch(wait, raw_launch, LaunchOrigin::Queued);
                self.finish_queued_launch(wait, notification_id, payload, outcome, now)?;
            }
            if notification_id.is_some() {
                self.notification_waker.wake();
            }
            return Ok(());
        }
        let (kind, status, message) = if result.get("timed_out").and_then(Value::as_bool) == Some(true) {
            (EventKind::GpuWaitTimedOut, "timed_out", "max_wait_sec elapsed".to_string())
        } else {
            (EventKind::GpuWaitFailed, "failed", queue_failure_message(result))
        };
        let payload = self.wait_payload(wait, kind.name(), status, None, Some(&message));
        let notified = self.store.settle_unallocated_wait(
            &wait.wait_id,
            status,
            &message,
            wait.notify_thread.as_deref(),
            kind,
            &payload,
            now,
        )?;
        if notified {
            self.notification_waker.wake();
        }
        Ok(())
    }

    fn attempt_wait(&self, wait: &WaitRow, sessions: &SessionList, now: f64) -> ToolResult<RoundOutcome> {
        if let Some(reused) = existing_session_result(sessions, &wait.session_name, &wait.tiers)? {
            return Ok(RoundOutcome::Settled(reused));
        }
        let started = Instant::now();
        let context = AttemptContext {
            colab: self.colab.as_ref(),
            store: self.store.as_ref(),
            session: &wait.session_name,
            sessions_before: sessions,
            high_mem: wait.high_mem,
            base_elapsed_sec: (now - wait.created_at - wait.total_hold_sec()).max(0.0),
            started,
        };
        let attempt_number = u32::try_from(wait.attempts).unwrap_or(0) + 1;
        let out_of_time = || now + started.elapsed().as_secs_f64() >= wait.deadline_at;
        attempt_round(&context, &wait.tiers, attempt_number, &mut Vec::new(), &out_of_time)
    }

    pub fn process_queue_at(&self, now: f64) -> ToolResult<usize> {
        self.resume_interrupted_launches(now)?;
        let waits = self.store.due_waits(now)?;
        let batch_started = Instant::now();
        let clock = || now + batch_started.elapsed().as_secs() as f64;
        let mut processed = 0;
        for mut wait in waits {
            processed += 1;
            let wait_now = clock();
            if wait_now >= wait.deadline_with_hold(wait_now) {
                self.settle_wait(&wait, &json!({"allocated": false, "timed_out": true}), wait_now)?;
                continue;
            }
            if wait.hold.is_some() {
                self.store.mark_wait_attempt_end(&wait.wait_id, wait_now)?;
            }
            let sessions = self.colab.list_sessions();
            let own_session_is_up = sessions.find_active(&wait.session_name).is_some();
            if !own_session_is_up && wait.hold.as_ref().is_some_and(|hold| still_holds_slot(hold, &sessions, wait_now)) {
                continue;
            }
            self.store.start_wait_attempt(&mut wait, wait_now)?;
            let attempted = self.attempt_wait(&wait, &sessions, wait_now);
            let settled_at = clock();
            match attempted {
                Ok(RoundOutcome::Settled(result)) => self.settle_wait(&wait, &result, settled_at)?,
                Ok(RoundOutcome::HeldBy(holders)) => {
                    let hold = SlotHold { holders, since: wait_now };
                    self.store.hold_wait(&wait.wait_id, &hold, settled_at)?;
                    let sessions_after = self.colab.list_sessions();
                    if !sessions_after.ok || !still_holds_slot(&hold, &sessions_after, wait_now) {
                        self.store.make_wait_due(&wait.wait_id)?;
                    }
                }
                Ok(RoundOutcome::TryLater) if settled_at >= wait.deadline_at => {
                    self.settle_wait(&wait, &json!({"allocated": false, "timed_out": true}), settled_at)?
                }
                Ok(RoundOutcome::TryLater) => self.store.mark_wait_attempt_end(&wait.wait_id, settled_at)?,
                Err(error) => self.settle_wait(
                    &wait,
                    &json!({"allocated": false, "error": error.to_string()}),
                    settled_at,
                )?,
            }
        }
        Ok(processed)
    }

    pub fn process_queue_now(&self) -> ToolResult<usize> {
        self.process_queue_at(now_ts())
    }
}
