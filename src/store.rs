use crate::colab::{LiveSession, UsageInfo};
use crate::delivery::{ArtifactSpec, UPLOAD_HOLD_MAX_SEC};
use crate::efficiency::EfficiencyState;
use crate::scrub::scrub_colab_output;
use crate::telemetry::{parse_training_progress, JobProbe, VmProbe};
use crate::util::{ensure_private_dir, random_hex, set_private_file, truncate_chars, utc_hour};
use rusqlite::types::Value as SqlValue;
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

pub type DbResult<T> = Result<T, rusqlite::Error>;

pub const MISSING_PROBE_THRESHOLD: i64 = 2;
pub const MISSING_PROBE_GRACE_SEC: f64 = 90.0;
pub const BASE_GRACE_SEC: i64 = 120;
pub const CONFIRMATION_TTL_SEC: f64 = 600.0;
pub const PERSISTENT_ALERTS: [&str; 4] =
    ["idle_job_detected", "training_diverged", "low_gpu_utilization", "low_vram_underuse"];

const SCHEMA: &str = "
create table if not exists usage_snapshots(
    id integer primary key autoincrement,
    ts real not null,
    balance_cu real,
    active_assignments int,
    rates_json text
);
create index if not exists idx_usage_ts on usage_snapshots(ts desc);

create table if not exists capacity_events(
    id integer primary key autoincrement,
    ts real not null,
    hour_utc int not null,
    accelerator text not null,
    success int not null,
    capacity_limited int not null,
    wait_sec real not null default 0,
    session_name text,
    note text
);
create index if not exists idx_cap_accel_ts on capacity_events(accelerator, ts desc);

create table if not exists sessions(
    name text primary key,
    accelerator text,
    status text,
    details text,
    first_seen real,
    last_seen real,
    gpu_name text,
    gpu_util_pct real,
    vram_used_mb real,
    vram_total_mb real,
    temp_c real,
    power_w real,
    cpu_pct real,
    ram_used_mb real,
    ram_total_mb real,
    disk_free_gb real,
    top_procs_json text,
    auto_stop_after_ts real,
    auto_stop_reason text
);

create table if not exists jobs(
    job_id text primary key,
    name text not null,
    session_name text not null,
    command text not null,
    progress_path text,
    log_path text,
    proc_pattern text,
    done_marker text,
    launcher_pid int,
    missed_probes int not null default 0,
    auto_stop int not null default 0,
    stop_pending int not null default 0,
    status text not null,
    created_at real not null,
    updated_at real not null,
    finished_at real,
    step int,
    total_steps int,
    progress_pct real,
    epoch real,
    loss real,
    eval_loss real,
    lr real,
    eta_sec real,
    alerts_json text,
    last_line text,
    log_tail_json text
);
create index if not exists idx_jobs_status on jobs(status, updated_at desc);

create table if not exists gpu_wait_queue(
    wait_id text primary key,
    session_name text not null,
    tiers_json text not null,
    high_mem int not null default 0,
    max_wait_sec int not null,
    poll_interval_sec int not null,
    status text not null,
    created_at real not null,
    deadline_at real not null,
    last_attempt_at real,
    attempts int not null default 0,
    allocated_tier text,
    error text,
    launch_pending_since real
);
create index if not exists idx_wait_status on gpu_wait_queue(status, created_at);

create table if not exists pending_confirmations(
    token text primary key,
    request_hash text not null,
    created_at real not null,
    expires_at real not null
);

create table if not exists agent_notifications(
    id integer primary key autoincrement,
    created_at real not null,
    thread text not null,
    kind text not null,
    wait_id text,
    job_id text,
    message text not null,
    attempts int not null default 0,
    next_attempt_at real,
    delivered_at real,
    expired_at real,
    delivery text,
    last_error text,
    superseded_by integer
);
create index if not exists idx_agent_notifications_due on agent_notifications(delivered_at, next_attempt_at, id);
";

const NOTIFICATION_MIGRATIONS: [(&str, &str); 2] = [
    ("expired_at", "real"),
    ("superseded_by", "integer"),
];

const WAIT_MIGRATIONS: [(&str, &str); 6] = [
    ("launch_pending_since", "real"),
    ("held_by", "text"),
    ("held_since", "real"),
    ("notify_thread", "text"),
    ("launch_json", "text"),
    ("preflight_json", "text"),
];

const SESSION_MIGRATIONS: [(&str, &str); 2] = [
    ("auto_stop_after_ts", "real"),
    ("auto_stop_reason", "text"),
];

const JOB_MIGRATIONS: [(&str, &str); 19] = [
    ("stop_pending", "int not null default 0"),
    ("launcher_pid", "int"),
    ("missed_probes", "int not null default 0"),
    ("auto_stop_grace_sec", "int not null default 120"),
    ("stop_after_ts", "real"),
    ("warn_before_stop", "int not null default 0"),
    ("auto_stop_warned_at", "real"),
    ("disable_idle_watchdog", "int not null default 0"),
    ("idle_since_ts", "real"),
    ("last_progress_hash", "text"),
    ("notified_event", "text"),
    ("notified_at", "real"),
    ("diagnosis_json", "text"),
    ("loss_history_json", "text"),
    ("diverged_notified", "int not null default 0"),
    ("efficiency_json", "text"),
    ("efficiency_notified", "int not null default 0"),
    ("preflight_json", "text"),
    ("notify_thread", "text"),
];

const EXPERIMENT_JOB_MIGRATIONS: [(&str, &str); 3] = [
    ("experiment_json", "text"),
    ("telemetry_json", "text"),
    ("card_json", "text"),
];

pub const DELIVERY_SCHEMA: &str = "
create table if not exists deliveries(
    job_id text primary key,
    spec_json text not null,
    reached text not null default 'pending',
    failed_step text,
    error text,
    failures int not null default 0,
    next_attempt_at real,
    job_outcome text,
    verification text,
    warnings_json text not null default '[]',
    results_count int not null default 0,
    results_bytes int not null default 0,
    relay_purge_at real,
    relay_copy_gone int not null default 0,
    created_at real not null,
    updated_at real not null
);
";

pub const DELIVERY_MIGRATIONS: [(&str, &str); 1] = [("relay_copy_gone", "int not null default 0")];

#[derive(Debug, Clone, PartialEq)]
pub struct LossPoint {
    pub step: Option<i64>,
    pub value: f64,
}

#[derive(Debug, Clone)]
pub struct Job {
    pub job_id: String,
    pub name: String,
    pub session_name: String,
    pub command: String,
    pub progress_path: String,
    pub log_path: String,
    pub proc_pattern: String,
    pub done_marker: String,
    pub launcher_pid: Option<i64>,
    pub missed_probes: i64,
    pub auto_stop: bool,
    pub stop_pending: bool,
    pub status: String,
    pub created_at: f64,
    pub updated_at: f64,
    pub finished_at: Option<f64>,
    pub step: Option<i64>,
    pub total_steps: Option<i64>,
    pub progress_pct: Option<f64>,
    pub epoch: Option<f64>,
    pub loss: Option<f64>,
    pub eval_loss: Option<f64>,
    pub lr: Option<f64>,
    pub eta_sec: Option<f64>,
    pub alerts: Vec<String>,
    pub last_line: String,
    pub log_tail: Vec<String>,
    pub auto_stop_grace_sec: i64,
    pub stop_after_ts: Option<f64>,
    pub warn_before_stop: bool,
    pub auto_stop_warned_at: Option<f64>,
    pub disable_idle_watchdog: bool,
    pub idle_since_ts: Option<f64>,
    pub last_progress_hash: Option<String>,
    pub notified_event: Option<String>,
    pub notified_at: Option<f64>,
    pub diagnosis: Option<Value>,
    pub loss_history: Vec<LossPoint>,
    pub diverged_notified: bool,
    pub efficiency: EfficiencyState,
    pub efficiency_notified: i64,
    pub notify_thread: Option<String>,
}

fn text_list(raw: Option<String>) -> Vec<String> {
    raw.and_then(|text| serde_json::from_str::<Vec<String>>(&text).ok()).unwrap_or_default()
}

fn loss_history_from_text(raw: Option<String>) -> Vec<LossPoint> {
    let Some(Value::Array(items)) = raw.and_then(|text| serde_json::from_str::<Value>(&text).ok()) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let pair = item.as_array()?;
            Some(LossPoint {
                step: pair.first().and_then(Value::as_i64),
                value: pair.get(1)?.as_f64()?,
            })
        })
        .collect()
}

fn loss_history_to_text(history: &[LossPoint]) -> String {
    let items: Vec<Value> = history.iter().map(|point| json!([point.step, point.value])).collect();
    Value::Array(items).to_string()
}

impl Job {
    fn from_row(row: &Row<'_>) -> DbResult<Job> {
        let text = |column: &str| -> DbResult<String> {
            Ok(row.get::<_, Option<String>>(column)?.unwrap_or_default())
        };
        let flag = |column: &str| -> DbResult<bool> { Ok(row.get::<_, Option<i64>>(column)?.unwrap_or(0) != 0) };
        Ok(Job {
            job_id: row.get("job_id")?,
            name: row.get("name")?,
            session_name: row.get("session_name")?,
            command: row.get("command")?,
            progress_path: text("progress_path")?,
            log_path: text("log_path")?,
            proc_pattern: text("proc_pattern")?,
            done_marker: text("done_marker")?,
            launcher_pid: row.get("launcher_pid")?,
            missed_probes: row.get::<_, Option<i64>>("missed_probes")?.unwrap_or(0),
            auto_stop: flag("auto_stop")?,
            stop_pending: flag("stop_pending")?,
            status: row.get("status")?,
            created_at: row.get("created_at")?,
            updated_at: row.get("updated_at")?,
            finished_at: row.get("finished_at")?,
            step: row.get("step")?,
            total_steps: row.get("total_steps")?,
            progress_pct: row.get("progress_pct")?,
            epoch: row.get("epoch")?,
            loss: row.get("loss")?,
            eval_loss: row.get("eval_loss")?,
            lr: row.get("lr")?,
            eta_sec: row.get("eta_sec")?,
            alerts: text_list(row.get("alerts_json")?),
            last_line: text("last_line")?,
            log_tail: text_list(row.get("log_tail_json")?),
            auto_stop_grace_sec: row.get::<_, Option<i64>>("auto_stop_grace_sec")?.unwrap_or(BASE_GRACE_SEC),
            stop_after_ts: row.get("stop_after_ts")?,
            warn_before_stop: flag("warn_before_stop")?,
            auto_stop_warned_at: row.get("auto_stop_warned_at")?,
            disable_idle_watchdog: flag("disable_idle_watchdog")?,
            idle_since_ts: row.get("idle_since_ts")?,
            last_progress_hash: row.get("last_progress_hash")?,
            notified_event: row.get("notified_event")?,
            notified_at: row.get("notified_at")?,
            diagnosis: row
                .get::<_, Option<String>>("diagnosis_json")?
                .and_then(|raw| serde_json::from_str(&raw).ok()),
            loss_history: loss_history_from_text(row.get("loss_history_json")?),
            diverged_notified: flag("diverged_notified")?,
            efficiency: row
                .get::<_, Option<String>>("efficiency_json")?
                .map(|raw| EfficiencyState::from_json_text(&raw))
                .unwrap_or_default(),
            efficiency_notified: row.get::<_, Option<i64>>("efficiency_notified")?.unwrap_or(0),
            notify_thread: row.get("notify_thread")?,
        })
    }

    pub fn auto_stop_in_sec(&self, now: f64) -> Option<f64> {
        if !self.stop_pending {
            return None;
        }
        self.stop_after_ts.map(|deadline| (deadline - now).max(0.0).round())
    }

    pub fn to_json(&self, now: f64) -> Value {
        json!({
            "job_id": self.job_id,
            "name": self.name,
            "session_name": self.session_name,
            "command": self.command,
            "progress_path": self.progress_path,
            "log_path": self.log_path,
            "proc_pattern": self.proc_pattern,
            "done_marker": self.done_marker,
            "launcher_pid": self.launcher_pid,
            "missed_probes": self.missed_probes,
            "auto_stop": self.auto_stop,
            "stop_pending": self.stop_pending,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "step": self.step,
            "total_steps": self.total_steps,
            "progress_pct": self.progress_pct,
            "epoch": self.epoch,
            "loss": self.loss,
            "eval_loss": self.eval_loss,
            "lr": self.lr,
            "eta_sec": self.eta_sec,
            "alerts": self.alerts,
            "last_line": self.last_line,
            "log_tail": self.log_tail,
            "stop_after_ts": self.stop_after_ts,
            "auto_stop_in_sec": self.auto_stop_in_sec(now),
            "warn_before_stop": self.warn_before_stop,
            "auto_stop_warned_at": self.auto_stop_warned_at,
            "disable_idle_watchdog": self.disable_idle_watchdog,
            "idle_since_ts": self.idle_since_ts,
            "diagnosis": self.diagnosis,
            "efficiency_hint": self.efficiency.hint,
        })
    }

    pub fn summary_json(&self, now: f64) -> Value {
        json!({
            "job_id": self.job_id,
            "name": self.name,
            "session": self.session_name,
            "status": self.status,
            "progress_pct": self.progress_pct,
            "step": self.step,
            "total_steps": self.total_steps,
            "loss": self.loss,
            "alerts": self.alerts,
            "auto_stop_in_sec": self.auto_stop_in_sec(now),
            "efficiency_hint": self.efficiency.hint,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub name: String,
    pub accelerator: String,
    pub status: String,
    pub details: String,
    pub first_seen: Option<f64>,
    pub last_seen: Option<f64>,
    pub gpu_name: Option<String>,
    pub gpu_util_pct: Option<f64>,
    pub vram_used_mb: Option<f64>,
    pub vram_total_mb: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub cpu_pct: Option<f64>,
    pub ram_used_mb: Option<f64>,
    pub ram_total_mb: Option<f64>,
    pub disk_free_gb: Option<f64>,
    pub top_procs: Vec<String>,
    pub auto_stop_after_ts: Option<f64>,
    pub auto_stop_reason: Option<String>,
}

impl SessionRow {
    fn from_row(row: &Row<'_>) -> DbResult<SessionRow> {
        Ok(SessionRow {
            name: row.get("name")?,
            accelerator: row.get::<_, Option<String>>("accelerator")?.unwrap_or_default(),
            status: row.get::<_, Option<String>>("status")?.unwrap_or_default(),
            details: row.get::<_, Option<String>>("details")?.unwrap_or_default(),
            first_seen: row.get("first_seen")?,
            last_seen: row.get("last_seen")?,
            gpu_name: row.get("gpu_name")?,
            gpu_util_pct: row.get("gpu_util_pct")?,
            vram_used_mb: row.get("vram_used_mb")?,
            vram_total_mb: row.get("vram_total_mb")?,
            temp_c: row.get("temp_c")?,
            power_w: row.get("power_w")?,
            cpu_pct: row.get("cpu_pct")?,
            ram_used_mb: row.get("ram_used_mb")?,
            ram_total_mb: row.get("ram_total_mb")?,
            disk_free_gb: row.get("disk_free_gb")?,
            top_procs: text_list(row.get("top_procs_json")?),
            auto_stop_after_ts: row.get("auto_stop_after_ts")?,
            auto_stop_reason: row.get("auto_stop_reason")?,
        })
    }

    pub fn to_json(&self, now: f64) -> Value {
        json!({
            "name": self.name,
            "accelerator": self.accelerator,
            "status": self.status,
            "details": self.details,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "gpu_name": self.gpu_name,
            "gpu_util_pct": self.gpu_util_pct,
            "vram_used_mb": self.vram_used_mb,
            "vram_total_mb": self.vram_total_mb,
            "temp_c": self.temp_c,
            "power_w": self.power_w,
            "cpu_pct": self.cpu_pct,
            "ram_used_mb": self.ram_used_mb,
            "ram_total_mb": self.ram_total_mb,
            "disk_free_gb": self.disk_free_gb,
            "top_procs": self.top_procs,
            "auto_stop_after_ts": self.auto_stop_after_ts,
            "auto_stop_reason": self.auto_stop_reason,
            "auto_stop_in_sec": self.auto_stop_after_ts.map(|deadline| (deadline - now).max(0.0).round()),
        })
    }
}

pub const MAX_TOTAL_HOLD_SEC: f64 = 24.0 * 3600.0;

#[derive(Debug, Clone, PartialEq)]
pub struct SlotHolder {
    pub session: String,
    pub accelerator: String,
}

impl SlotHolder {
    pub fn list_to_json(holders: &[SlotHolder]) -> Value {
        holders
            .iter()
            .map(|holder| json!({"session": holder.session, "accelerator": holder.accelerator}))
            .collect()
    }

    fn list_from_json(raw: &str) -> Option<Vec<SlotHolder>> {
        let text = |entry: &Value, field: &str| entry.get(field).and_then(Value::as_str).map(str::to_string);
        serde_json::from_str::<Value>(raw)
            .ok()?
            .as_array()?
            .iter()
            .map(|entry| Some(SlotHolder { session: text(entry, "session")?, accelerator: text(entry, "accelerator")? }))
            .collect::<Option<Vec<_>>>()
            .filter(|holders| !holders.is_empty())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlotHold {
    pub holders: Vec<SlotHolder>,
    pub since: f64,
}

impl SlotHold {
    fn from_row(row: &Row<'_>) -> DbResult<Option<SlotHold>> {
        let holders: Option<String> = row.get("held_by")?;
        let since: Option<f64> = row.get("held_since")?;
        Ok(holders
            .and_then(|raw| SlotHolder::list_from_json(&raw))
            .zip(since)
            .map(|(holders, since)| SlotHold { holders, since }))
    }
}

#[derive(Debug, Clone)]
pub struct WaitRow {
    pub wait_id: String,
    pub session_name: String,
    pub tiers: Vec<String>,
    pub high_mem: bool,
    pub max_wait_sec: i64,
    pub poll_interval_sec: i64,
    pub status: String,
    pub created_at: f64,
    pub deadline_at: f64,
    pub last_attempt_at: Option<f64>,
    pub attempts: i64,
    pub allocated_tier: Option<String>,
    pub error: Option<String>,
    pub notify_thread: Option<String>,
    pub launch_json: Option<String>,
    pub preflight_json: Option<String>,
    pub hold: Option<SlotHold>,
    pub launch_pending_since: Option<f64>,
}

impl WaitRow {
    pub fn total_hold_sec(&self) -> f64 {
        (self.deadline_at - self.created_at - self.max_wait_sec as f64).max(0.0)
    }

    pub fn deadline_with_hold(&self, now: f64) -> f64 {
        let remaining_hold = (MAX_TOTAL_HOLD_SEC - self.total_hold_sec()).max(0.0);
        let current_hold = self.hold.as_ref().map_or(0.0, |hold| now - hold.since);
        self.deadline_at + current_hold.clamp(0.0, remaining_hold)
    }

    fn from_row(row: &Row<'_>) -> DbResult<WaitRow> {
        Ok(WaitRow {
            wait_id: row.get("wait_id")?,
            session_name: row.get("session_name")?,
            tiers: text_list(Some(row.get::<_, String>("tiers_json")?)),
            high_mem: row.get::<_, i64>("high_mem")? != 0,
            max_wait_sec: row.get("max_wait_sec")?,
            poll_interval_sec: row.get("poll_interval_sec")?,
            status: row.get("status")?,
            created_at: row.get("created_at")?,
            deadline_at: row.get("deadline_at")?,
            last_attempt_at: row.get("last_attempt_at")?,
            attempts: row.get("attempts")?,
            allocated_tier: row.get("allocated_tier")?,
            error: row.get("error")?,
            notify_thread: row.get("notify_thread")?,
            launch_json: row.get("launch_json")?,
            preflight_json: row.get("preflight_json")?,
            hold: SlotHold::from_row(row)?,
            launch_pending_since: row.get("launch_pending_since")?,
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "wait_id": self.wait_id,
            "session": self.session_name,
            "tiers": self.tiers,
            "high_mem": self.high_mem,
            "max_wait_sec": self.max_wait_sec,
            "poll_interval_sec": self.poll_interval_sec,
            "status": self.status,
            "created_at": self.created_at,
            "deadline_at": self.deadline_at,
            "last_attempt_at": self.last_attempt_at,
            "attempts": self.attempts,
            "allocated_tier": self.allocated_tier,
            "error": self.error,
            "notify_thread": self.notify_thread,
            "has_launch": self.launch_json.is_some(),
            "held_by": self.hold.as_ref().map(|hold| SlotHolder::list_to_json(&hold.holders)),
            "held_since": self.hold.as_ref().map(|hold| hold.since),
        })
    }
}

pub const NOTIFICATION_MAX_RETRIES: i64 = 3;
pub const NOTIFICATION_RETRY_BACKOFF_SEC: [f64; 3] = [30.0, 120.0, 600.0];
pub const NOTIFICATION_EXPIRY_SEC: f64 = 24.0 * 3600.0;
pub const NOTIFICATION_RETENTION_SEC: f64 = 7.0 * 86_400.0;

#[derive(Debug, Clone)]
pub struct NotificationRow {
    pub id: i64,
    pub created_at: f64,
    pub thread: String,
    pub kind: String,
    pub wait_id: Option<String>,
    pub job_id: Option<String>,
    pub message: String,
    pub attempts: i64,
    pub next_attempt_at: Option<f64>,
    pub delivered_at: Option<f64>,
    pub expired_at: Option<f64>,
    pub delivery: Option<String>,
    pub last_error: Option<String>,
}

impl NotificationRow {
    fn from_row(row: &Row<'_>) -> DbResult<NotificationRow> {
        Ok(NotificationRow {
            id: row.get("id")?,
            created_at: row.get("created_at")?,
            thread: row.get("thread")?,
            kind: row.get("kind")?,
            wait_id: row.get("wait_id")?,
            job_id: row.get("job_id")?,
            message: row.get("message")?,
            attempts: row.get("attempts")?,
            next_attempt_at: row.get("next_attempt_at")?,
            delivered_at: row.get("delivered_at")?,
            expired_at: row.get("expired_at")?,
            delivery: row.get("delivery")?,
            last_error: row.get("last_error")?,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct NewJob {
    pub job_id: Option<String>,
    pub name: String,
    pub session_name: String,
    pub command: String,
    pub progress_path: String,
    pub log_path: String,
    pub proc_pattern: String,
    pub done_marker: String,
    pub auto_stop: bool,
    pub launcher_pid: Option<i64>,
    pub disable_idle_watchdog: bool,
    pub preflight: Option<Value>,
    pub experiment: Option<Value>,
    pub notify_thread: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct CapacityEvent<'a> {
    pub accelerator: &'a str,
    pub success: bool,
    pub capacity_limited: bool,
    pub own_vm_refusal: bool,
    pub wait_sec: f64,
    pub session_name: &'a str,
    pub note: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    Completed,
    Failed,
    SessionLost,
}

impl Transition {
    pub fn as_str(self) -> &'static str {
        match self {
            Transition::Completed => "completed",
            Transition::Failed => "failed",
            Transition::SessionLost => "session_lost",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProbeUpdate {
    pub job: Job,
    pub transition: Option<Transition>,
}

#[derive(Debug, Clone, Default)]
pub struct StopSnapshot {
    pub session: String,
    pub jobs: Vec<(String, Option<f64>, bool, Option<f64>)>,
    pub session_deadline: Option<f64>,
    pub session_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Activity {
    pub running_jobs: i64,
    pub pending_stops: i64,
    pub queued_waits: i64,
    pub active_vms: i64,
}

pub struct NotificationClaim<'a> {
    store: &'a Store,
    row: NotificationRow,
}

impl std::ops::Deref for NotificationClaim<'_> {
    type Target = NotificationRow;

    fn deref(&self) -> &NotificationRow {
        &self.row
    }
}

impl Drop for NotificationClaim<'_> {
    fn drop(&mut self) {
        self.store.claimed_notifications().remove(&self.row.id);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmationFailure {
    Unknown,
    Expired,
    Mismatch,
}

pub struct Store {
    conn: Mutex<Connection>,
    claimed_notifications: Mutex<HashSet<i64>>,
    db_path: PathBuf,
}

pub(crate) fn ensure_column(conn: &Connection, table: &str, column: &str, declaration: &str) -> DbResult<()> {
    let mut statement = conn.prepare(&format!("pragma table_info({table})"))?;
    let existing: Vec<String> = statement
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<DbResult<Vec<_>>>()?;
    if !existing.iter().any(|name| name == column) {
        conn.execute(&format!("alter table {table} add column {column} {declaration}"), [])?;
    }
    Ok(())
}

fn classify_old_capacity_events(conn: &Connection) -> DbResult<()> {
    let unclassified: bool =
        conn.query_row("select exists(select 1 from capacity_events where own_vm_refusal is null)", [], |row| row.get(0))?;
    if unclassified {
        conn.execute(
            r#"update capacity_events set own_vm_refusal = success = 0 and (
                coalesce(note, '') like '%"status": 412%' or coalesce(note, '') like '%refused (precondition failed)%')
             where own_vm_refusal is null"#,
            [],
        )?;
    }
    Ok(())
}

fn make_waits_of_stopped_vms_due(conn: &Connection) -> DbResult<()> {
    conn.execute(
        "update gpu_wait_queue set last_attempt_at=null
         where status='queued' and held_by is not null and exists(
            select 1 from json_each(gpu_wait_queue.held_by) as holder
            join sessions on sessions.name = json_extract(holder.value, '$.session')
            where sessions.status='stopped')",
        [],
    )?;
    Ok(())
}

fn make_waits_held_by_due(conn: &Connection, session: &str) -> DbResult<()> {
    conn.execute(
        "update gpu_wait_queue set last_attempt_at=null
         where status='queued' and held_by is not null and exists(
            select 1 from json_each(gpu_wait_queue.held_by) as holder
            where json_extract(holder.value, '$.session') = ?)",
        [session],
    )?;
    Ok(())
}

fn normalize_accelerator(raw: &str) -> String {
    if raw.to_lowercase().starts_with('v') {
        raw.to_lowercase()
    } else {
        raw.to_uppercase()
    }
}

fn insert_job_row(conn: &Connection, job_id: &str, new_job: &NewJob, now: f64) -> DbResult<()> {
    conn.execute(
        "insert into jobs(job_id, name, session_name, command, progress_path, log_path, proc_pattern, done_marker,
            launcher_pid, missed_probes, auto_stop, stop_pending, status, created_at, updated_at, alerts_json,
            log_tail_json, auto_stop_grace_sec, disable_idle_watchdog, preflight_json, experiment_json, notify_thread)
         values(?,?,?,?,?,?,?,?,?,0,?,0,'running',?,?,'[]','[]',?,?,?,?,?)",
        params![
            job_id,
            new_job.name,
            new_job.session_name,
            scrub_colab_output(&new_job.command),
            new_job.progress_path,
            new_job.log_path,
            new_job.proc_pattern,
            new_job.done_marker,
            new_job.launcher_pid,
            i64::from(new_job.auto_stop),
            now,
            now,
            BASE_GRACE_SEC,
            i64::from(new_job.disable_idle_watchdog),
            opt_json_text(&new_job.preflight),
            opt_json_text(&new_job.experiment),
            new_job.notify_thread,
        ],
    )?;
    Ok(())
}

fn opt_json_text(value: &Option<Value>) -> Option<String> {
    value.as_ref().map(Value::to_string)
}

pub fn upload_holds_session(conn: &Connection, session: &str, now: f64) -> DbResult<bool> {
    let holding: i64 = conn.query_row(
        "select count(*) from deliveries d join jobs j on j.job_id = d.job_id
         where j.session_name = ?1 and j.status in ('completed', 'failed')
           and d.reached in ('pending', 'training_completed')
           and (d.failed_step is null or d.next_attempt_at is not null)
           and ?2 - coalesce(j.finished_at, j.created_at) < ?3",
        params![session, now, UPLOAD_HOLD_MAX_SEC],
        |row| row.get(0),
    )?;
    Ok(holding > 0)
}

pub fn insert_delivery(conn: &Connection, job_id: &str, spec: &ArtifactSpec, now: f64) -> DbResult<()> {
    conn.execute(
        "insert or ignore into deliveries(job_id, spec_json, created_at, updated_at) values(?1, ?2, ?3, ?3)",
        params![job_id, spec.to_json().to_string(), now],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_event_notification(
    conn: &Connection,
    thread: &str,
    kind: crate::events::EventKind,
    wait_id: Option<&str>,
    job_id: Option<&str>,
    payload: &Value,
    now: f64,
    next_attempt_at: f64,
) -> DbResult<NotificationRow> {
    conn.execute(
        "insert into agent_notifications(created_at, thread, kind, wait_id, job_id, message, attempts, next_attempt_at)
         values(?,?,?,?,?,'',0,?)",
        params![now, thread, kind.name(), wait_id, job_id, next_attempt_at],
    )?;
    let id = conn.last_insert_rowid();
    let message = crate::events::render_event(id, kind, payload);
    conn.execute("update agent_notifications set message=? where id=?", params![message, id])?;
    conn.query_row("select * from agent_notifications where id=?", [id], NotificationRow::from_row)
}

fn clear_pending_launch(conn: &Connection, wait_id: &str) -> DbResult<()> {
    conn.execute("update gpu_wait_queue set launch_pending_since=null where wait_id=?", [wait_id])?;
    Ok(())
}

fn expire_superseded_notification(conn: &Connection, id: i64, error: &str, now: f64) -> DbResult<bool> {
    let expired = conn.execute(
        "update agent_notifications set next_attempt_at=null, expired_at=?, last_error='superseded: ' || ?
         where id=? and superseded_by is not null and delivered_at is null and expired_at is null",
        params![now, error, id],
    )?;
    Ok(expired == 1)
}

impl Store {
    pub fn open(db_path: &Path) -> Result<Store, String> {
        use std::os::unix::fs::OpenOptionsExt;
        if let Some(parent) = db_path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            ensure_private_dir(parent).map_err(|error| format!("cannot create data dir: {error}"))?;
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(db_path)
            .map_err(|error| format!("cannot create database file: {error}"))?;
        set_private_file(db_path).map_err(|error| format!("cannot secure database file: {error}"))?;
        let conn = Connection::open(db_path).map_err(|error| format!("cannot open database: {error}"))?;
        conn.busy_timeout(Duration::from_secs(30)).map_err(|error| error.to_string())?;
        conn.pragma_update(None, "journal_mode", "WAL").map_err(|error| error.to_string())?;
        conn.pragma_update(None, "synchronous", "NORMAL").map_err(|error| error.to_string())?;
        let store = Store {
            conn: Mutex::new(conn),
            claimed_notifications: Mutex::new(HashSet::new()),
            db_path: db_path.to_path_buf(),
        };
        store.init_schema().map_err(|error| format!("schema migration failed: {error}"))?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Store, String> {
        let conn = Connection::open_in_memory().map_err(|error| error.to_string())?;
        let store = Store {
            conn: Mutex::new(conn),
            claimed_notifications: Mutex::new(HashSet::new()),
            db_path: PathBuf::from(":memory:"),
        };
        store.init_schema().map_err(|error| error.to_string())?;
        Ok(store)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub(crate) fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn claimed_notifications(&self) -> MutexGuard<'_, HashSet<i64>> {
        self.claimed_notifications.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn init_schema(&self) -> DbResult<()> {
        let conn = self.conn();
        conn.execute_batch(SCHEMA)?;
        for (column, declaration) in SESSION_MIGRATIONS {
            ensure_column(&conn, "sessions", column, declaration)?;
        }
        for (column, declaration) in JOB_MIGRATIONS {
            ensure_column(&conn, "jobs", column, declaration)?;
        }
        for (column, declaration) in EXPERIMENT_JOB_MIGRATIONS {
            ensure_column(&conn, "jobs", column, declaration)?;
        }
        for (column, declaration) in WAIT_MIGRATIONS {
            ensure_column(&conn, "gpu_wait_queue", column, declaration)?;
        }
        for (column, declaration) in NOTIFICATION_MIGRATIONS {
            ensure_column(&conn, "agent_notifications", column, declaration)?;
        }
        ensure_column(&conn, "usage_snapshots", "usage_rate_cu_per_hour", "real")?;
        ensure_column(&conn, "capacity_events", "own_vm_refusal", "int")?;
        conn.execute_batch(DELIVERY_SCHEMA)?;
        for (column, declaration) in DELIVERY_MIGRATIONS {
            ensure_column(&conn, "deliveries", column, declaration)?;
        }
        Ok(())
    }

    pub fn table_columns(&self, table: &str) -> DbResult<Vec<String>> {
        let conn = self.conn();
        let mut statement = conn.prepare(&format!("pragma table_info({table})"))?;
        let columns = statement
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(columns)
    }

    pub fn execute_raw(&self, sql: &str) -> DbResult<()> {
        self.conn().execute_batch(sql)
    }

    pub fn record_usage(&self, usage: &UsageInfo, now: f64) -> DbResult<()> {
        if !usage.ok {
            return Ok(());
        }
        self.conn().execute(
            "insert into usage_snapshots(ts, balance_cu, active_assignments, rates_json, usage_rate_cu_per_hour) values(?,?,?,?,?)",
            params![
                now,
                usage.balance_cu,
                usage.active_assignments,
                Value::Object(usage.rates_cu_per_hour.clone()).to_string(),
                usage.usage_rate_cu_per_hour
            ],
        )?;
        Ok(())
    }

    pub fn latest_usage(&self) -> DbResult<Option<Value>> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "select ts, balance_cu, active_assignments, rates_json, usage_rate_cu_per_hour from usage_snapshots order by ts desc limit 1",
                [],
                |row| {
                    Ok((
                        row.get::<_, f64>(0)?,
                        row.get::<_, Option<f64>>(1)?,
                        row.get::<_, Option<i64>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<f64>>(4)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.map(|(ts, balance, assignments, rates, usage_rate)| {
            json!({
                "ts": ts,
                "balance_cu": balance,
                "active_assignments": assignments,
                "usage_rate_cu_per_hour": usage_rate,
                "rates_cu_per_hour": rates
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .unwrap_or_else(|| json!({})),
            })
        }))
    }

    pub fn record_capacity_event(&self, event: &CapacityEvent<'_>, now: f64) -> DbResult<()> {
        let CapacityEvent { accelerator, success, capacity_limited, own_vm_refusal, wait_sec, session_name, note } = *event;
        self.conn().execute(
            "insert into capacity_events(ts, hour_utc, accelerator, success, capacity_limited, own_vm_refusal, wait_sec, session_name, note) values(?,?,?,?,?,?,?,?,?)",
            params![
                now,
                utc_hour(now),
                normalize_accelerator(accelerator),
                i64::from(success),
                i64::from(capacity_limited),
                i64::from(own_vm_refusal),
                (wait_sec * 100.0).round() / 100.0,
                session_name,
                truncate_chars(&scrub_colab_output(note), 1250),
            ],
        )?;
        Ok(())
    }

    pub fn capacity_summary(&self, hours: i64, now: f64) -> DbResult<Value> {
        let cutoff = now - (hours.max(1) as f64) * 3600.0;
        let conn = self.conn();
        classify_old_capacity_events(&conn)?;
        let mut tier_statement = conn.prepare(
            "select accelerator, count(*), sum(success), sum(capacity_limited), avg(case when success=1 then wait_sec end), max(ts)
             from capacity_events where ts >= ? and own_vm_refusal = 0 group by accelerator order by count(*) desc",
        )?;
        let tier_rows = tier_statement
            .query_map([cutoff], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, Option<f64>>(4)?,
                    row.get::<_, Option<f64>>(5)?,
                ))
            })?
            .collect::<DbResult<Vec<_>>>()?;
        let mut hour_statement = conn.prepare(
            "select accelerator, hour_utc, count(*), sum(success) from capacity_events where ts >= ? and own_vm_refusal = 0
             group by accelerator, hour_utc order by accelerator, hour_utc",
        )?;
        let hourly = hour_statement
            .query_map([cutoff], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            })?
            .collect::<DbResult<Vec<_>>>()?;

        let own_vm_refusals: i64 = conn.query_row(
            "select count(*) from capacity_events where ts >= ? and own_vm_refusal = 1",
            [cutoff],
            |row| row.get(0),
        )?;

        let tiers: Vec<Value> = tier_rows
            .iter()
            .map(|(accelerator, attempts, successes, busy_hits, avg_wait, last_ts)| {
                let ratio = if *attempts > 0 {
                    ((*successes as f64 / *attempts as f64) * 1000.0).round() / 1000.0
                } else {
                    0.0
                };
                let busyness = if *busy_hits == 0 && ratio >= 0.8 {
                    "low"
                } else if ratio >= 0.4 {
                    "moderate"
                } else {
                    "high"
                };
                let best_window = hourly
                    .iter()
                    .filter(|(tier, _, _, _)| tier == accelerator)
                    .map(|(_, hour, hour_attempts, hour_successes)| {
                        (*hour, *hour_attempts, *hour_successes as f64 / *hour_attempts as f64)
                    })
                    .max_by(|left, right| {
                        left.2
                            .total_cmp(&right.2)
                            .then(left.1.cmp(&right.1))
                            .then(right.0.cmp(&left.0))
                    })
                    .map(|(hour, hour_attempts, hour_ratio)| {
                        json!({
                            "hour_utc": hour,
                            "window": format!("{:02}:00-{:02}:00 UTC", hour, (hour + 1) % 24),
                            "success_ratio": (hour_ratio * 1000.0).round() / 1000.0,
                            "attempts": hour_attempts,
                        })
                    });
                json!({
                    "accelerator": accelerator,
                    "attempts": attempts,
                    "successes": successes,
                    "busy_hits": busy_hits,
                    "success_ratio": ratio,
                    "busyness": busyness,
                    "avg_wait_sec": avg_wait.map(|wait| (wait * 10.0).round() / 10.0),
                    "last_attempt_ts": last_ts,
                    "best_window": best_window,
                })
            })
            .collect();
        let by_hour: Vec<Value> = hourly
            .iter()
            .map(|(accelerator, hour, attempts, successes)| {
                json!({
                    "accelerator": accelerator,
                    "hour_utc": hour,
                    "attempts": attempts,
                    "success_ratio": if *attempts > 0 {
                        ((*successes as f64 / *attempts as f64) * 1000.0).round() / 1000.0
                    } else {
                        0.0
                    },
                })
            })
            .collect();
        Ok(json!({"window_hours": hours, "own_vm_refusals": own_vm_refusals, "tiers": tiers, "by_hour_utc": by_hour}))
    }

    pub fn upsert_sessions(
        &self,
        live_sessions: &[LiveSession],
        probes: &HashMap<String, VmProbe>,
        now: f64,
    ) -> DbResult<()> {
        let conn = self.conn();
        for live in live_sessions {
            let key = live.key();
            let probe = probes.get(&key);
            let gpu = probe.and_then(|probe| probe.gpus.first());
            if let Some(probe) = probe {
                conn.execute(
                    "insert into sessions(name, accelerator, status, details, first_seen, last_seen,
                        gpu_name, gpu_util_pct, vram_used_mb, vram_total_mb, temp_c, power_w,
                        cpu_pct, ram_used_mb, ram_total_mb, disk_free_gb, top_procs_json)
                     values(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)
                     on conflict(name) do update set accelerator=excluded.accelerator, status=excluded.status,
                        details=excluded.details, last_seen=excluded.last_seen, gpu_name=excluded.gpu_name,
                        gpu_util_pct=excluded.gpu_util_pct, vram_used_mb=excluded.vram_used_mb,
                        vram_total_mb=excluded.vram_total_mb, temp_c=excluded.temp_c, power_w=excluded.power_w,
                        cpu_pct=excluded.cpu_pct, ram_used_mb=excluded.ram_used_mb, ram_total_mb=excluded.ram_total_mb,
                        disk_free_gb=excluded.disk_free_gb, top_procs_json=excluded.top_procs_json",
                    rusqlite::params_from_iter(
                        [
                            SqlValue::from(key.clone()),
                            SqlValue::from(if live.accelerator.is_empty() { "CPU".to_string() } else { live.accelerator.clone() }),
                            SqlValue::from(if live.status.is_empty() { "running".to_string() } else { live.status.clone() }),
                            SqlValue::from(live.details.clone()),
                            SqlValue::from(now),
                            SqlValue::from(now),
                            gpu.and_then(|gpu| gpu.name.clone()).map_or(SqlValue::Null, SqlValue::from),
                            gpu.and_then(|gpu| gpu.util_pct).map_or(SqlValue::Null, SqlValue::from),
                            gpu.and_then(|gpu| gpu.vram_used_mb).map_or(SqlValue::Null, SqlValue::from),
                            gpu.and_then(|gpu| gpu.vram_total_mb).map_or(SqlValue::Null, SqlValue::from),
                            gpu.and_then(|gpu| gpu.temp_c).map_or(SqlValue::Null, SqlValue::from),
                            gpu.and_then(|gpu| gpu.power_w).map_or(SqlValue::Null, SqlValue::from),
                            probe.cpu_pct.map_or(SqlValue::Null, SqlValue::from),
                            probe.ram_used_mb.map_or(SqlValue::Null, SqlValue::from),
                            probe.ram_total_mb.map_or(SqlValue::Null, SqlValue::from),
                            probe.disk_free_gb.map_or(SqlValue::Null, SqlValue::from),
                            SqlValue::from(json!(probe.top_procs).to_string()),
                        ],
                    ),
                )?;
            } else {
                conn.execute(
                    "insert into sessions(name, accelerator, status, details, first_seen, last_seen)
                     values(?1,?2,?3,?4,?5,?6)
                     on conflict(name) do update set accelerator=excluded.accelerator, status=excluded.status,
                        details=excluded.details, last_seen=excluded.last_seen",
                    params![
                        key,
                        if live.accelerator.is_empty() { "CPU" } else { live.accelerator.as_str() },
                        if live.status.is_empty() { "running" } else { live.status.as_str() },
                        live.details,
                        now,
                        now,
                    ],
                )?;
            }
        }
        let live_keys: Vec<String> = live_sessions.iter().map(LiveSession::key).collect();
        let stored: Vec<String> = {
            let mut statement = conn.prepare("select name from sessions where status != 'stopped'")?;
            let names = statement
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<DbResult<Vec<_>>>()?;
            names
        };
        for name in stored {
            if !live_keys.contains(&name) {
                conn.execute(
                    "update sessions set status='stopped', last_seen=?, auto_stop_after_ts=null, auto_stop_reason=null where name=?",
                    params![now, name],
                )?;
            }
        }
        make_waits_of_stopped_vms_due(&conn)
    }

    pub fn list_sessions(&self, active_only: bool) -> DbResult<Vec<SessionRow>> {
        let sql = if active_only {
            "select * from sessions where status != 'stopped' order by last_seen desc"
        } else {
            "select * from sessions order by last_seen desc"
        };
        let conn = self.conn();
        let mut statement = conn.prepare(sql)?;
        let rows = statement
            .query_map([], SessionRow::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn get_session(&self, name: &str) -> DbResult<Option<SessionRow>> {
        let conn = self.conn();
        conn.query_row("select * from sessions where name=?", [name], SessionRow::from_row)
            .optional()
    }

    pub fn set_session_auto_stop(
        &self,
        name: &str,
        deadline: f64,
        reason: &str,
        accelerator: &str,
        now: f64,
    ) -> DbResult<()> {
        self.conn().execute(
            "insert into sessions(name, accelerator, status, details, first_seen, last_seen, auto_stop_after_ts, auto_stop_reason)
             values(?1,?2,'running','',?3,?3,?4,?5)
             on conflict(name) do update set status='running', accelerator=coalesce(nullif(excluded.accelerator,''), sessions.accelerator),
                auto_stop_after_ts=excluded.auto_stop_after_ts, auto_stop_reason=excluded.auto_stop_reason",
            params![name, accelerator, now, deadline, reason],
        )?;
        Ok(())
    }

    pub fn create_job(&self, new_job: NewJob, now: f64) -> DbResult<Job> {
        let job_id = new_job.job_id.clone().unwrap_or_else(|| format!("job-{}", random_hex(5)));
        insert_job_row(&self.conn(), &job_id, &new_job, now)?;
        Ok(self.get_job(&job_id)?.expect("inserted job exists"))
    }

    pub fn create_job_and_clear_stop_state(&self, new_job: NewJob, artifacts: Option<&ArtifactSpec>, now: f64) -> DbResult<Job> {
        let job_id = new_job.job_id.clone().unwrap_or_else(|| format!("job-{}", random_hex(5)));
        let session = new_job.session_name.clone();
        {
            let mut conn = self.conn();
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            insert_job_row(&tx, &job_id, &new_job, now)?;
            tx.execute(
                "update jobs set stop_pending=0, stop_after_ts=null, warn_before_stop=0, auto_stop_warned_at=null where session_name=? and job_id!=? and stop_pending=1",
                params![session, job_id],
            )?;
            tx.execute(
                "update sessions set auto_stop_after_ts=null, auto_stop_reason=null where name=?",
                [session],
            )?;
            if let Some(spec) = artifacts {
                insert_delivery(&tx, &job_id, spec, now)?;
            }
            tx.commit()?;
        }
        Ok(self.get_job(&job_id)?.expect("inserted job exists"))
    }

    pub fn get_job(&self, job_id: &str) -> DbResult<Option<Job>> {
        let conn = self.conn();
        conn.query_row("select * from jobs where job_id=?", [job_id], Job::from_row)
            .optional()
    }

    pub fn list_jobs(&self, status: &str) -> DbResult<Vec<Job>> {
        let conn = self.conn();
        let rows = if status.is_empty() {
            let mut statement = conn.prepare("select * from jobs order by updated_at desc limit 100")?;
            let rows = statement
                .query_map([], Job::from_row)?
                .collect::<DbResult<Vec<_>>>()?;
            rows
        } else {
            let mut statement = conn.prepare("select * from jobs where status=? order by updated_at desc")?;
            let rows = statement
                .query_map([status], Job::from_row)?
                .collect::<DbResult<Vec<_>>>()?;
            rows
        };
        Ok(rows)
    }

    pub fn update_job_from_probe(
        &self,
        job_id: &str,
        probe: Option<&JobProbe>,
        session_alive: bool,
        now: f64,
    ) -> DbResult<Option<ProbeUpdate>> {
        let Some(job) = self.get_job(job_id)? else {
            return Ok(None);
        };
        if job.status != "running" {
            return Ok(Some(ProbeUpdate { job, transition: None }));
        }

        if !session_alive {
            let changed = self.conn().execute(
                "update jobs set status='session_lost', stop_pending=0, stop_after_ts=null, updated_at=?, finished_at=coalesce(finished_at, ?)
                 where job_id=? and status='running'",
                params![now, now, job_id],
            )?;
            let refreshed = self.get_job(job_id)?.unwrap_or(job);
            return Ok(Some(ProbeUpdate {
                job: refreshed,
                transition: (changed == 1).then_some(Transition::SessionLost),
            }));
        }

        let Some(probe) = probe else {
            return Ok(Some(ProbeUpdate { job, transition: None }));
        };

        let progress = parse_training_progress(&probe.progress_tail, &probe.log_tail, &job.done_marker, job_id);
        let age_sec = (now - job.created_at).max(0.0);
        let mut alerts = progress.alerts.clone();
        for persistent in PERSISTENT_ALERTS {
            if job.alerts.iter().any(|alert| alert == persistent) && !alerts.iter().any(|alert| alert == persistent) {
                alerts.push(persistent.to_string());
            }
        }

        if progress.loss_nonfinite && !alerts.iter().any(|alert| alert == "nan_loss") {
            alerts.push("nan_loss".to_string());
        }

        let wrapper_alive = probe.wrapper_alive == Some(true);
        let proc_alive = probe.proc_alive;
        let mut missed_probes = 0;
        let status = if progress.failed {
            "failed"
        } else if progress.done {
            "completed"
        } else if wrapper_alive || proc_alive == Some(true) || proc_alive.is_none() {
            "running"
        } else {
            missed_probes = job.missed_probes + 1;
            if missed_probes >= MISSING_PROBE_THRESHOLD && age_sec >= MISSING_PROBE_GRACE_SEC {
                if !alerts.iter().any(|alert| alert == "process_exited_without_marker") {
                    alerts.push("process_exited_without_marker".to_string());
                }
                "failed"
            } else {
                "running"
            }
        };

        let finished = status == "completed" || status == "failed";
        let finished_at = finished.then_some(now);
        let pending = if finished { job.auto_stop } else { job.stop_pending };
        let stop_after_ts = if finished {
            job.auto_stop.then_some(now + job.auto_stop_grace_sec as f64)
        } else {
            job.stop_after_ts.filter(|_| job.stop_pending)
        };
        let log_source = if probe.log_tail.is_empty() { &probe.progress_tail } else { &probe.log_tail };
        let tail_start = log_source.len().saturating_sub(25);
        let tail: Vec<String> = log_source[tail_start..].iter().map(|line| scrub_colab_output(line)).collect();

        let changed = self.conn().execute(
            "update jobs set status=?1, missed_probes=?2, stop_pending=?3, stop_after_ts=?4,
                warn_before_stop=case when ?5 then 0 else warn_before_stop end,
                auto_stop_warned_at=case when ?5 then null else auto_stop_warned_at end,
                updated_at=?6, finished_at=coalesce(finished_at, ?7),
                step=coalesce(?8, step), total_steps=coalesce(?9, total_steps),
                progress_pct=coalesce(?10, progress_pct), epoch=coalesce(?11, epoch),
                loss=coalesce(?12, loss), eval_loss=coalesce(?13, eval_loss),
                lr=coalesce(?14, lr), eta_sec=coalesce(?15, eta_sec),
                alerts_json=?16, last_line=?17, log_tail_json=?18
             where job_id=?19 and status='running'",
            params![
                status,
                missed_probes,
                i64::from(pending),
                stop_after_ts,
                finished,
                now,
                finished_at,
                progress.step,
                progress.total_steps,
                progress.progress_pct,
                progress.epoch,
                progress.loss,
                progress.eval_loss,
                progress.lr,
                progress.eta_sec,
                json!(alerts).to_string(),
                scrub_colab_output(&progress.last_line),
                json!(tail).to_string(),
                job_id,
            ],
        )?;
        let refreshed = self.get_job(job_id)?.unwrap_or(job);
        let transition = match (changed, status) {
            (1, "completed") => Some(Transition::Completed),
            (1, "failed") => Some(Transition::Failed),
            _ => None,
        };
        Ok(Some(ProbeUpdate { job: refreshed, transition }))
    }

    pub fn save_job_watch(&self, job: &Job) -> DbResult<()> {
        self.conn().execute(
            "update jobs set alerts_json=?, idle_since_ts=?, last_progress_hash=?, loss_history_json=?,
                diverged_notified=?, efficiency_json=?, efficiency_notified=?, diagnosis_json=? where job_id=?",
            params![
                json!(job.alerts).to_string(),
                job.idle_since_ts,
                job.last_progress_hash,
                loss_history_to_text(&job.loss_history),
                i64::from(job.diverged_notified),
                job.efficiency.to_json_text(),
                job.efficiency_notified,
                opt_json_text(&job.diagnosis),
                job.job_id,
            ],
        )?;
        Ok(())
    }

    pub fn set_job_stop(
        &self,
        job_id: &str,
        pending: bool,
        stop_after_ts: Option<f64>,
        warn_before_stop: bool,
        warned_at: Option<f64>,
    ) -> DbResult<()> {
        self.conn().execute(
            "update jobs set stop_pending=?, stop_after_ts=?, warn_before_stop=?, auto_stop_warned_at=? where job_id=?",
            params![i64::from(pending), stop_after_ts, i64::from(warn_before_stop), warned_at, job_id],
        )?;
        Ok(())
    }

    pub fn mark_job_notified(&self, job_id: &str, event: &str, now: f64) -> DbResult<()> {
        self.conn().execute(
            "update jobs set notified_event=?, notified_at=? where job_id=?",
            params![event, now, job_id],
        )?;
        Ok(())
    }

    pub fn set_job_diagnosis(&self, job_id: &str, diagnosis: &Value) -> DbResult<()> {
        self.conn().execute(
            "update jobs set diagnosis_json=? where job_id=?",
            params![diagnosis.to_string(), job_id],
        )?;
        Ok(())
    }

    pub fn ensure_pending_deadlines(&self, now: f64) -> DbResult<usize> {
        self.conn().execute(
            "update jobs set stop_after_ts = ? + auto_stop_grace_sec where stop_pending=1 and stop_after_ts is null",
            [now],
        )
    }

    pub fn snapshot_and_clear_stop_state(&self, session: &str) -> DbResult<StopSnapshot> {
        let conn = self.conn();
        let jobs = {
            let mut statement = conn.prepare(
                "select job_id, stop_after_ts, warn_before_stop, auto_stop_warned_at from jobs where session_name=? and stop_pending=1",
            )?;
            let rows = statement
                .query_map([session], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, Option<f64>>(1)?,
                        row.get::<_, i64>(2)? != 0,
                        row.get::<_, Option<f64>>(3)?,
                    ))
                })?
                .collect::<DbResult<Vec<_>>>()?;
            rows
        };
        let (session_deadline, session_reason) = conn
            .query_row(
                "select auto_stop_after_ts, auto_stop_reason from sessions where name=?",
                [session],
                |row| Ok((row.get::<_, Option<f64>>(0)?, row.get::<_, Option<String>>(1)?)),
            )
            .optional()?
            .unwrap_or((None, None));
        conn.execute(
            "update jobs set stop_pending=0, stop_after_ts=null, warn_before_stop=0, auto_stop_warned_at=null where session_name=? and stop_pending=1",
            [session],
        )?;
        conn.execute(
            "update sessions set auto_stop_after_ts=null, auto_stop_reason=null where name=?",
            [session],
        )?;
        Ok(StopSnapshot {
            session: session.to_string(),
            jobs,
            session_deadline,
            session_reason,
        })
    }

    pub fn restore_stop_state(&self, snapshot: &StopSnapshot) -> DbResult<()> {
        let conn = self.conn();
        for (job_id, stop_after_ts, warn, warned_at) in &snapshot.jobs {
            conn.execute(
                "update jobs set stop_pending=1, stop_after_ts=?, warn_before_stop=?, auto_stop_warned_at=? where job_id=?",
                params![stop_after_ts, i64::from(*warn), warned_at, job_id],
            )?;
        }
        if snapshot.session_deadline.is_some() {
            conn.execute(
                "update sessions set auto_stop_after_ts=?, auto_stop_reason=? where name=?",
                params![snapshot.session_deadline, snapshot.session_reason, snapshot.session],
            )?;
        }
        Ok(())
    }

    pub fn clear_stop_state(&self, session: &str) -> DbResult<()> {
        let conn = self.conn();
        conn.execute(
            "update jobs set stop_pending=0, stop_after_ts=null, warn_before_stop=0 where session_name=? and stop_pending=1",
            [session],
        )?;
        conn.execute(
            "update sessions set auto_stop_after_ts=null, auto_stop_reason=null where name=?",
            [session],
        )?;
        Ok(())
    }

    pub fn mark_session_stopped(&self, session: &str, now: f64) -> DbResult<()> {
        let conn = self.conn();
        conn.execute(
            "update sessions set status='stopped', last_seen=?, auto_stop_after_ts=null, auto_stop_reason=null where name=?",
            params![now, session],
        )?;
        make_waits_held_by_due(&conn, session)
    }

    pub fn stop_candidate_sessions(&self) -> DbResult<Vec<String>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select session_name from jobs where stop_pending=1
             union select name from sessions where auto_stop_after_ts is not null and status != 'stopped'",
        )?;
        let names = statement
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(names)
    }

    pub fn is_session_due_for_stop(&self, session: &str, now: f64) -> DbResult<bool> {
        let conn = self.conn();
        let blocking: i64 = conn.query_row(
            "select count(*) from jobs where session_name=? and status='running' and stop_pending=0",
            [session],
            |row| row.get(0),
        )?;
        if blocking > 0 || upload_holds_session(&conn, session, now)? {
            return Ok(false);
        }
        let job_deadline: Option<f64> = conn.query_row(
            "select max(coalesce(stop_after_ts, 0)) from jobs where session_name=? and stop_pending=1",
            [session],
            |row| row.get(0),
        )?;
        let session_deadline: Option<f64> = conn
            .query_row("select auto_stop_after_ts from sessions where name=?", [session], |row| row.get(0))
            .optional()?
            .flatten();
        let deadline = match (job_deadline, session_deadline) {
            (Some(job), Some(sess)) => Some(job.max(sess)),
            (Some(job), None) => Some(job),
            (None, Some(sess)) => Some(sess),
            (None, None) => None,
        };
        Ok(deadline.is_some_and(|due| due <= now))
    }

    pub fn jobs_needing_warning(&self, now: f64) -> DbResult<Vec<Job>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select * from jobs where stop_pending=1 and warn_before_stop=1 and auto_stop_warned_at is null
             and stop_after_ts is not null and stop_after_ts - ? <= 300",
        )?;
        let rows = statement
            .query_map([now], Job::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn mark_warned(&self, job_id: &str, now: f64) -> DbResult<()> {
        self.conn().execute(
            "update jobs set auto_stop_warned_at=? where job_id=?",
            params![now, job_id],
        )?;
        Ok(())
    }

    pub fn activity(&self) -> DbResult<Activity> {
        let conn = self.conn();
        let count = |sql: &str| -> DbResult<i64> { conn.query_row(sql, [], |row| row.get(0)) };
        Ok(Activity {
            running_jobs: count("select count(*) from jobs where status='running'")?,
            pending_stops: count("select count(*) from jobs where stop_pending=1")?
                + count("select count(*) from sessions where auto_stop_after_ts is not null and status != 'stopped'")?,
            queued_waits: count("select count(*) from gpu_wait_queue where status='queued'")?,
            active_vms: count("select count(*) from sessions where status != 'stopped'")?,
        })
    }

    pub fn enqueue_wait(
        &self,
        session: &str,
        tiers: &[String],
        high_mem: bool,
        max_wait_sec: i64,
        poll_interval_sec: i64,
        now: f64,
    ) -> DbResult<WaitRow> {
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
        launch_json: Option<&str>,
        preflight_json: Option<&str>,
        now: f64,
    ) -> DbResult<WaitRow> {
        let wait_id = format!("wait-{}", random_hex(5));
        self.conn().execute(
            "insert into gpu_wait_queue(wait_id, session_name, tiers_json, high_mem, max_wait_sec, poll_interval_sec,
                status, created_at, deadline_at, notify_thread, launch_json, preflight_json)
             values(?,?,?,?,?,?,'queued',?,?,?,?,?)",
            params![
                wait_id,
                session,
                json!(tiers).to_string(),
                i64::from(high_mem),
                max_wait_sec,
                poll_interval_sec,
                now,
                now + max_wait_sec as f64,
                notify_thread,
                launch_json,
                preflight_json,
            ],
        )?;
        Ok(self.get_wait(&wait_id)?.expect("inserted wait exists"))
    }

    pub fn get_wait(&self, wait_id: &str) -> DbResult<Option<WaitRow>> {
        let conn = self.conn();
        conn.query_row("select * from gpu_wait_queue where wait_id=?", [wait_id], WaitRow::from_row)
            .optional()
    }

    pub fn find_queued_wait_for_session(&self, session: &str) -> DbResult<Option<WaitRow>> {
        let conn = self.conn();
        conn.query_row(
            "select * from gpu_wait_queue where session_name=? and status='queued' order by created_at limit 1",
            [session],
            WaitRow::from_row,
        )
        .optional()
    }

    pub fn list_waits(&self, active_only: bool) -> DbResult<Vec<WaitRow>> {
        let sql = if active_only {
            "select * from gpu_wait_queue where status='queued' order by created_at"
        } else {
            "select * from gpu_wait_queue order by created_at desc limit 50"
        };
        let conn = self.conn();
        let mut statement = conn.prepare(sql)?;
        let rows = statement
            .query_map([], WaitRow::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn due_waits(&self, now: f64) -> DbResult<Vec<WaitRow>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select * from gpu_wait_queue where status='queued'
             and (last_attempt_at is null or last_attempt_at + poll_interval_sec <= ?) order by created_at",
        )?;
        let rows = statement
            .query_map([now], WaitRow::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn make_wait_due(&self, wait_id: &str) -> DbResult<()> {
        self.conn().execute("update gpu_wait_queue set last_attempt_at=null where wait_id=? and status='queued'", [wait_id])?;
        Ok(())
    }

    pub fn start_wait_attempt(&self, wait: &mut WaitRow, now: f64) -> DbResult<()> {
        let deadline = wait.deadline_with_hold(now);
        self.conn().execute(
            "update gpu_wait_queue set attempts=attempts+1, last_attempt_at=?, deadline_at=?, held_by=null, held_since=null where wait_id=?",
            params![now, deadline, wait.wait_id],
        )?;
        wait.deadline_at = deadline;
        wait.hold = None;
        Ok(())
    }

    pub fn hold_wait(&self, wait_id: &str, hold: &SlotHold, now: f64) -> DbResult<()> {
        self.conn().execute(
            "update gpu_wait_queue set last_attempt_at=?1, held_by=?2, held_since=?3 where wait_id=?4 and status='queued'",
            params![now, SlotHolder::list_to_json(&hold.holders).to_string(), hold.since, wait_id],
        )?;
        Ok(())
    }

    pub fn mark_wait_attempt_end(&self, wait_id: &str, now: f64) -> DbResult<()> {
        self.conn().execute("update gpu_wait_queue set last_attempt_at=? where wait_id=?", params![now, wait_id])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn settle_unallocated_wait(
        &self,
        wait_id: &str,
        status: &str,
        error: &str,
        notify_thread: Option<&str>,
        kind: crate::events::EventKind,
        payload: &Value,
        now: f64,
    ) -> DbResult<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "update gpu_wait_queue set status=?, allocated_tier=null, error=?, held_by=null, held_since=null where wait_id=? and status='queued'",
            params![status, error, wait_id],
        )?;
        let notified = match notify_thread.filter(|_| changed == 1) {
            Some(thread) => {
                insert_event_notification(&tx, thread, kind, Some(wait_id), None, payload, now, now)?;
                true
            }
            None => false,
        };
        tx.commit()?;
        Ok(notified)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn settle_allocated_wait(
        &self,
        wait_id: &str,
        session_name: &str,
        tier: &str,
        safety_deadline: Option<f64>,
        notify_thread: Option<&str>,
        payload: &Value,
        now: f64,
        next_attempt_at: f64,
    ) -> DbResult<Option<Option<i64>>> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "update gpu_wait_queue set status='allocated', allocated_tier=?1, error=null,
                launch_pending_since=case when launch_json is null then null else ?3 end
             where wait_id=?2 and status='queued'",
            params![tier, wait_id, now],
        )?;
        if changed != 1 {
            return Ok(None);
        }
        if let Some(deadline) = safety_deadline {
            tx.execute(
                "insert into sessions(name, accelerator, status, details, first_seen, last_seen, auto_stop_after_ts, auto_stop_reason)
                 values(?1,?2,'running','',?3,?3,?4,'gpu_allocated_unclaimed')
                 on conflict(name) do update set status='running', accelerator=coalesce(nullif(excluded.accelerator,''), sessions.accelerator),
                    auto_stop_after_ts=excluded.auto_stop_after_ts, auto_stop_reason=excluded.auto_stop_reason",
                params![session_name, tier, now, deadline],
            )?;
        }
        let notification_id = match notify_thread {
            Some(thread) => Some(
                insert_event_notification(
                    &tx,
                    thread,
                    crate::events::EventKind::GpuAllocated,
                    Some(wait_id),
                    None,
                    payload,
                    now,
                    next_attempt_at,
                )?
                .id,
            ),
            None => None,
        };
        tx.commit()?;
        Ok(Some(notification_id))
    }

    pub fn waits_with_pending_launch(&self) -> DbResult<Vec<WaitRow>> {
        let conn = self.conn();
        let mut statement =
            conn.prepare("select * from gpu_wait_queue where launch_pending_since is not null order by launch_pending_since")?;
        let rows = statement.query_map([], WaitRow::from_row)?.collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn finish_pending_launch(&self, wait_id: &str) -> DbResult<()> {
        clear_pending_launch(&self.conn(), wait_id)
    }

    pub fn allocation_notification_id(&self, wait_id: &str) -> DbResult<Option<i64>> {
        self.conn()
            .query_row(
                "select id from agent_notifications where wait_id=? and kind=? and superseded_by is null order by id desc limit 1",
                [wait_id, crate::events::EventKind::GpuAllocated.name()],
                |row| row.get(0),
            )
            .optional()
    }

    pub fn protect_pending_launches(&self, now: f64, message_after: f64, stop_after: f64) -> DbResult<()> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute(
            "update agent_notifications set created_at=?, next_attempt_at=max(next_attempt_at, ?)
             where delivered_at is null and expired_at is null and next_attempt_at is not null
             and wait_id in (select wait_id from gpu_wait_queue where launch_pending_since is not null)",
            [now, message_after],
        )?;
        tx.execute(
            "update sessions set auto_stop_after_ts=max(auto_stop_after_ts, ?)
             where auto_stop_after_ts is not null
             and name in (select session_name from gpu_wait_queue where launch_pending_since is not null)",
            [stop_after],
        )?;
        tx.execute(
            "update jobs set stop_after_ts=max(coalesce(stop_after_ts, 0), ?)
             where stop_pending=1
             and session_name in (select session_name from gpu_wait_queue where launch_pending_since is not null)",
            [stop_after],
        )?;
        tx.commit()
    }

    pub fn has_job_since(&self, session: &str, since: f64) -> DbResult<bool> {
        self.conn().query_row(
            "select exists(select 1 from jobs where session_name=? and created_at >= ?)",
            params![session, since],
            |row| row.get(0),
        )
    }

    pub fn update_or_followup_wait_notification(
        &self,
        notification_id: i64,
        thread: &str,
        kind: crate::events::EventKind,
        wait_id: &str,
        payload: &Value,
        now: f64,
    ) -> DbResult<NotificationRow> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        clear_pending_launch(&tx, wait_id)?;
        let updated = if self.claimed_notifications().contains(&notification_id) {
            0
        } else {
            let message = crate::events::render_event(notification_id, kind, payload);
            tx.execute(
                "update agent_notifications set message=?, next_attempt_at=? where id=? and delivered_at is null and expired_at is null",
                params![message, now, notification_id],
            )?
        };
        let row = if updated == 1 {
            tx.query_row("select * from agent_notifications where id=?", [notification_id], NotificationRow::from_row)?
        } else {
            let followup = insert_event_notification(&tx, thread, kind, Some(wait_id), None, payload, now, now)?;
            tx.execute(
                "update agent_notifications set superseded_by=?, next_attempt_at=null where id=? and delivered_at is null and expired_at is null",
                params![followup.id, notification_id],
            )?;
            followup
        };
        tx.commit()?;
        Ok(row)
    }

    pub fn issue_confirmation(&self, request_hash: &str, now: f64) -> DbResult<String> {
        let token = format!("cf-{}", random_hex(6));
        let conn = self.conn();
        conn.execute("delete from pending_confirmations where expires_at <= ?", [now])?;
        conn.execute(
            "insert into pending_confirmations(token, request_hash, created_at, expires_at) values(?,?,?,?)",
            params![token, request_hash, now, now + CONFIRMATION_TTL_SEC],
        )?;
        Ok(token)
    }

    pub fn check_confirmation(
        &self,
        token: &str,
        request_hash: &str,
        now: f64,
    ) -> DbResult<Result<(), ConfirmationFailure>> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "select request_hash, expires_at from pending_confirmations where token=?",
                [token],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)),
            )
            .optional()?;
        Ok(match row {
            None => Err(ConfirmationFailure::Unknown),
            Some((_, expires_at)) if expires_at <= now => {
                conn.execute("delete from pending_confirmations where token=?", [token])?;
                Err(ConfirmationFailure::Expired)
            }
            Some((stored_hash, _)) if stored_hash != request_hash => Err(ConfirmationFailure::Mismatch),
            Some(_) => Ok(()),
        })
    }

    pub fn consume_confirmation(&self, token: &str, request_hash: &str, now: f64) -> DbResult<bool> {
        let changed = self.conn().execute(
            "delete from pending_confirmations where token=? and request_hash=? and expires_at > ?",
            params![token, request_hash, now],
        )?;
        Ok(changed == 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_event_notification(
        &self,
        thread: &str,
        kind: crate::events::EventKind,
        wait_id: Option<&str>,
        job_id: Option<&str>,
        payload: &Value,
        now: f64,
        next_attempt_at: f64,
    ) -> DbResult<NotificationRow> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let row = insert_event_notification(&tx, thread, kind, wait_id, job_id, payload, now, next_attempt_at)?;
        tx.commit()?;
        Ok(row)
    }

    pub fn maintain_notifications(&self, now: f64) -> DbResult<(usize, usize)> {
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let expired = tx.execute(
            "update agent_notifications
             set next_attempt_at = null,
                 expired_at = ?1,
                 last_error = case when last_error is null or last_error = '' then 'expired' else 'expired: ' || last_error end
             where delivered_at is null and expired_at is null and created_at < ?2",
            params![now, now - NOTIFICATION_EXPIRY_SEC],
        )?;
        let pruned = tx.execute(
            "delete from agent_notifications
             where (delivered_at is not null and delivered_at < ?1) or (expired_at is not null and expired_at < ?1)",
            [now - NOTIFICATION_RETENTION_SEC],
        )?;
        tx.commit()?;
        Ok((expired, pruned))
    }

    pub fn due_notifications(&self, now: f64) -> DbResult<Vec<NotificationRow>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select * from agent_notifications
             where delivered_at is null and expired_at is null and next_attempt_at is not null and next_attempt_at <= ?
             order by created_at, id",
        )?;
        let rows = statement
            .query_map([now], NotificationRow::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn list_notifications(&self) -> DbResult<Vec<NotificationRow>> {
        let conn = self.conn();
        let mut statement = conn.prepare("select * from agent_notifications order by id")?;
        let rows = statement
            .query_map([], NotificationRow::from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn next_notification_at(&self) -> DbResult<Option<f64>> {
        self.conn()
            .query_row(
                "select min(next_attempt_at) from agent_notifications where delivered_at is null and expired_at is null and next_attempt_at is not null",
                [],
                |row| row.get::<_, Option<f64>>(0),
            )
    }

    pub fn claim_notification(&self, id: i64) -> DbResult<Option<NotificationClaim<'_>>> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "select * from agent_notifications where id=? and delivered_at is null and expired_at is null and next_attempt_at is not null",
                [id],
                NotificationRow::from_row,
            )
            .optional()?;
        Ok(row.map(|row| {
            self.claimed_notifications().insert(row.id);
            NotificationClaim { store: self, row }
        }))
    }

    pub fn mark_notification_delivered(&self, id: i64, delivery: crate::wake::Delivery, now: f64) -> DbResult<()> {
        let conn = self.conn();
        conn.execute(
            "update agent_notifications set attempts=attempts+1, next_attempt_at=null, delivered_at=?, delivery=?, last_error=null where id=?",
            params![now, delivery.as_str(), id],
        )?;
        Ok(())
    }

    pub fn record_notification_waiting_for_login(&self, id: i64, error: &str, now: f64) -> DbResult<()> {
        let conn = self.conn();
        if expire_superseded_notification(&conn, id, error, now)? {
            return Ok(());
        }
        conn.execute(
            "update agent_notifications set last_error=? where id=?",
            params![error, id],
        )?;
        Ok(())
    }

    pub fn record_notification_failure(&self, id: i64, error: &str, now: f64) -> DbResult<Option<Option<f64>>> {
        let conn = self.conn();
        if expire_superseded_notification(&conn, id, error, now)? {
            return Ok(Some(None));
        }
        let previous: Option<i64> = conn
            .query_row(
                "select attempts from agent_notifications where id=? and delivered_at is null and expired_at is null",
                [id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(previous) = previous else {
            return Ok(None);
        };
        let attempts = previous + 1;
        let next_attempt_at = usize::try_from(attempts - 1)
            .ok()
            .and_then(|index| NOTIFICATION_RETRY_BACKOFF_SEC.get(index))
            .map(|delay| now + delay);
        conn.execute(
            "update agent_notifications set attempts=?, next_attempt_at=?, last_error=? where id=?",
            params![attempts, next_attempt_at, error, id],
        )?;
        Ok(Some(next_attempt_at))
    }

    pub fn expire_confirmation_for_test(&self, token: &str, expires_at: f64) -> DbResult<()> {
        self.conn().execute(
            "update pending_confirmations set expires_at=? where token=?",
            params![expires_at, token],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_job(name: &str, auto_stop: bool) -> NewJob {
        NewJob {
            name: name.to_string(),
            session_name: "s1".to_string(),
            command: "python train.py HF_TOKEN=hf_1234567890abcdefghij123456".to_string(),
            auto_stop,
            ..NewJob::default()
        }
    }

    #[test]
    fn create_job_scrubs_command_and_defaults() {
        let store = Store::open_in_memory().unwrap();
        let job = store.create_job(new_job("a", true), 100.0).unwrap();
        assert!(!job.command.contains("hf_1234567890"));
        assert_eq!(job.auto_stop_grace_sec, 120);
        assert!(!job.stop_pending);
        assert_eq!(job.status, "running");
    }

    #[test]
    fn session_due_logic_respects_blocking_jobs_and_deadlines() {
        let store = Store::open_in_memory().unwrap();
        let running = store.create_job(new_job("running", false), 0.0).unwrap();
        let finished = store.create_job(new_job("finished", true), 0.0).unwrap();
        store.set_job_stop(&finished.job_id, true, Some(500.0), false, None).unwrap();
        assert!(!store.is_session_due_for_stop("s1", 1000.0).unwrap());
        store.execute_raw(&format!("update jobs set status='completed' where job_id='{}'", running.job_id)).unwrap();
        assert!(!store.is_session_due_for_stop("s1", 499.0).unwrap());
        assert!(store.is_session_due_for_stop("s1", 500.0).unwrap());
        store.set_session_auto_stop("s1", 900.0, "gpu_allocated_unclaimed", "A100", 0.0).unwrap();
        assert!(!store.is_session_due_for_stop("s1", 800.0).unwrap());
        assert!(store.is_session_due_for_stop("s1", 900.0).unwrap());
    }

    #[test]
    fn snapshot_clears_and_restores_stop_state() {
        let store = Store::open_in_memory().unwrap();
        let job = store.create_job(new_job("a", true), 0.0).unwrap();
        store.set_job_stop(&job.job_id, true, Some(300.0), true, None).unwrap();
        store.set_session_auto_stop("s1", 400.0, "unclaimed", "A100", 0.0).unwrap();
        let snapshot = store.snapshot_and_clear_stop_state("s1").unwrap();
        assert!(!store.get_job(&job.job_id).unwrap().unwrap().stop_pending);
        assert!(store.get_session("s1").unwrap().unwrap().auto_stop_after_ts.is_none());
        store.restore_stop_state(&snapshot).unwrap();
        let restored = store.get_job(&job.job_id).unwrap().unwrap();
        assert!(restored.stop_pending);
        assert_eq!(restored.stop_after_ts, Some(300.0));
        assert!(restored.warn_before_stop);
        assert_eq!(store.get_session("s1").unwrap().unwrap().auto_stop_after_ts, Some(400.0));
    }

    #[test]
    fn confirmation_lifecycle() {
        let store = Store::open_in_memory().unwrap();
        let token = store.issue_confirmation("hash-a", 1000.0).unwrap();
        assert!(token.starts_with("cf-"));
        assert_eq!(store.check_confirmation(&token, "hash-b", 1001.0).unwrap(), Err(ConfirmationFailure::Mismatch));
        assert_eq!(store.check_confirmation("cf-nope", "hash-a", 1001.0).unwrap(), Err(ConfirmationFailure::Unknown));
        assert_eq!(store.check_confirmation(&token, "hash-a", 1001.0).unwrap(), Ok(()));
        assert!(store.consume_confirmation(&token, "hash-a", 1002.0).unwrap());
        assert!(!store.consume_confirmation(&token, "hash-a", 1003.0).unwrap());
        let late = store.issue_confirmation("hash-a", 1000.0).unwrap();
        assert_eq!(
            store.check_confirmation(&late, "hash-a", 1000.0 + CONFIRMATION_TTL_SEC + 1.0).unwrap(),
            Err(ConfirmationFailure::Expired)
        );
    }

    #[test]
    fn capacity_summary_reports_best_window() {
        let store = Store::open_in_memory().unwrap();
        let base = 1_800_000_000.0;
        store
            .record_capacity_event(
                &CapacityEvent { accelerator: "a100", success: true, capacity_limited: false, own_vm_refusal: false, wait_sec: 3.0, session_name: "s", note: "ok" },
                base,
            )
            .unwrap();
        store
            .record_capacity_event(
                &CapacityEvent { accelerator: "A100", success: false, capacity_limited: true, own_vm_refusal: false, wait_sec: 0.0, session_name: "s", note: "busy" },
                base + 3600.0,
            )
            .unwrap();
        let summary = store.capacity_summary(24, base + 7200.0).unwrap();
        let tier = &summary["tiers"][0];
        assert_eq!(tier["accelerator"], "A100");
        assert_eq!(tier["best_window"]["success_ratio"], json!(1.0));
        assert!(tier["best_window"]["window"].as_str().unwrap().ends_with("UTC"));
    }

    #[test]
    fn activity_counts() {
        let store = Store::open_in_memory().unwrap();
        assert_eq!(store.activity().unwrap(), Activity::default());
        store.create_job(new_job("a", false), 0.0).unwrap();
        store.enqueue_wait("s2", &["A100".to_string()], false, 60, 10, 0.0).unwrap();
        let activity = store.activity().unwrap();
        assert_eq!(activity.running_jobs, 1);
        assert_eq!(activity.queued_waits, 1);
    }
}
