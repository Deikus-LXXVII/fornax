#![allow(dead_code)]

use fornax::capabilities::{default_cli_capabilities, CliCapabilities};
use fornax::colab::{Colab, CommandResult, CreateOutcome, LiveSession, ReleaseOutcome, SessionList, StopOutcome, UsageInfo};
use fornax::config::Config;
use fornax::engine::Engine;
use fornax::errors::ValidationResult;
use fornax::store::Store;
use fornax::webhook::Notifier;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct TempDir {
    pub path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!("fornax-test-{tag}-{}", fornax::util::random_hex(5)));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }
}

impl TempDir {
    pub fn short(tag: &str) -> TempDir {
        let path = PathBuf::from("/tmp").join(format!("fx-{tag}-{}", fornax::util::random_hex(3)));
        std::fs::create_dir_all(&path).expect("create short temp dir");
        TempDir { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Default)]
pub struct FakeState {
    pub create_seq: VecDeque<CreateOutcome>,
    pub sessions: Vec<LiveSession>,
    pub probes: HashMap<String, Value>,
    pub sessions_ok: bool,
    pub stop_ok: bool,
    pub exec_ok: bool,
    pub stopped: Vec<String>,
    pub create_calls: Vec<(String, String, bool)>,
    pub usage_calls: usize,
    pub usage_balances: VecDeque<f64>,
    pub list_calls: usize,
    pub capabilities_calls: usize,
    pub exec_calls: usize,
    pub launch_scripts: Vec<String>,
    pub exec_hook: Option<ExecHook>,
    pub appear_on_create: VecDeque<LiveSession>,
    pub own_on_create: Option<LiveSession>,
    pub own_by_hash: HashMap<String, String>,
    pub hashless_creates: bool,
    pub released: Vec<String>,
    pub release_fails: bool,
}

pub type ExecHook = Arc<dyn Fn(&str, &str) -> Option<CommandResult> + Send + Sync>;

pub struct FakeColab {
    pub state: Mutex<FakeState>,
    caps: CliCapabilities,
}

pub fn live(name: &str, accelerator: &str) -> LiveSession {
    LiveSession {
        name: name.to_string(),
        accelerator: accelerator.to_string(),
        status: "running".to_string(),
        details: format!("GPU {accelerator}"),
        endpoint: String::new(),
    }
}

pub fn orphan(endpoint: &str, accelerator: &str) -> LiveSession {
    LiveSession {
        name: "?".to_string(),
        accelerator: accelerator.to_string(),
        status: "running".to_string(),
        details: format!("{endpoint} | Hardware: {accelerator}"),
        endpoint: endpoint.to_string(),
    }
}

pub fn create_timeout() -> CreateOutcome {
    CreateOutcome {
        ok: false,
        returncode: 124,
        timed_out: true,
        output: "command timed out".to_string(),
        ..CreateOutcome::success("", "")
    }
}

pub fn busy(output: &str) -> CreateOutcome {
    CreateOutcome {
        ok: false,
        returncode: 1,
        capacity_limited: true,
        output: output.to_string(),
        ..CreateOutcome::success("", "")
    }
}

impl FakeColab {
    pub fn new(sessions: Vec<LiveSession>) -> Arc<FakeColab> {
        Arc::new(FakeColab {
            state: Mutex::new(FakeState {
                sessions,
                sessions_ok: true,
                stop_ok: true,
                exec_ok: true,
                ..FakeState::default()
            }),
            caps: default_cli_capabilities("fake-colab"),
        })
    }

    pub fn with<R>(&self, action: impl FnOnce(&mut FakeState) -> R) -> R {
        action(&mut self.state.lock().unwrap())
    }

    pub fn set_probe(&self, session: &str, payload: Value) {
        self.with(|state| {
            state.probes.insert(session.to_string(), payload);
        });
    }
}

impl Colab for FakeColab {
    fn colab_bin(&self) -> String {
        "fake-colab".to_string()
    }

    fn usage(&self) -> UsageInfo {
        self.with(|state| state.usage_calls += 1);
        let sessions = self.with(|state| state.sessions.len());
        let balance = self.with(|state| state.usage_balances.pop_front()).unwrap_or(1234.5);
        let mut info = UsageInfo {
            ok: true,
            balance_cu: Some(balance),
            active_assignments: Some(sessions as i64),
            usage_rate_cu_per_hour: Some(9.59),
            ..UsageInfo::default()
        };
        info.rates_cu_per_hour.insert("G4".to_string(), json!(10.05));
        info.rates_cu_per_hour.insert("A100".to_string(), json!(6.73));
        info.rates_cu_per_hour.insert("L4".to_string(), json!(1.7));
        info
    }

    fn list_sessions(&self) -> SessionList {
        self.with(|state| {
            state.list_calls += 1;
            if !state.sessions_ok {
                return SessionList { ok: false, error: Some("network error".to_string()), sessions: Vec::new() };
            }
            SessionList { ok: true, error: None, sessions: state.sessions.clone() }
        })
    }

    fn capabilities(&self) -> CliCapabilities {
        self.with(|state| state.capabilities_calls += 1);
        self.caps.clone()
    }

    fn create_session(&self, name: &str, accelerator: &str, high_mem: bool) -> ValidationResult<CreateOutcome> {
        self.with(|state| {
            state.create_calls.push((name.to_string(), accelerator.to_string(), high_mem));
            let outcome = state
                .create_seq
                .pop_front()
                .unwrap_or_else(|| CreateOutcome::success(name, accelerator));
            let mut outcome = outcome;
            if outcome.session.is_empty() {
                outcome.session = name.to_string();
            }
            if outcome.accelerator.is_empty() {
                outcome.accelerator = accelerator.to_string();
            }
            if outcome.ok {
                state.sessions.retain(|session| session.name != name);
                state.sessions.push(LiveSession {
                    name: name.to_string(),
                    accelerator: outcome.accelerator.clone(),
                    status: "running".to_string(),
                    details: format!("GPU {}", outcome.accelerator),
                    endpoint: String::new(),
                });
            }
            if !state.hashless_creates {
                let hash = format!("hash-{}", state.create_calls.len());
                if let Some(own) = state.own_on_create.take() {
                    state.own_by_hash.insert(hash.clone(), own.endpoint.clone());
                    state.sessions.push(own);
                }
                outcome.notebook_hash = Some(hash);
            }
            let appeared: Vec<LiveSession> = state.appear_on_create.drain(..).collect();
            state.sessions.extend(appeared);
            Ok(outcome)
        })
    }

    fn stop_session(&self, name: &str) -> ValidationResult<StopOutcome> {
        self.with(|state| {
            if !state.stop_ok {
                return Ok(StopOutcome { ok: false, session: name.to_string(), output: "transient stop error".to_string() });
            }
            state.stopped.push(name.to_string());
            state.sessions.retain(|session| session.name != name);
            Ok(StopOutcome { ok: true, session: name.to_string(), output: "stopped".to_string() })
        })
    }

    fn release_own_assignment(&self, outcome: &CreateOutcome) -> ReleaseOutcome {
        self.with(|state| {
            let Some(hash) = &outcome.notebook_hash else {
                return ReleaseOutcome::Failed { output: "the request carried no notebook hash".to_string() };
            };
            let Some(endpoint) = state.own_by_hash.get(hash).cloned() else {
                return ReleaseOutcome::NoAssignment;
            };
            let Some(session) = state.sessions.iter().find(|session| session.endpoint == endpoint).cloned() else {
                return ReleaseOutcome::NoAssignment;
            };
            if !session.is_orphan() {
                return ReleaseOutcome::Named { endpoint, session: session.name };
            }
            if state.release_fails {
                return ReleaseOutcome::Failed { output: "unassign failed".to_string() };
            }
            state.released.push(endpoint.clone());
            state.sessions.retain(|session| session.endpoint != endpoint);
            ReleaseOutcome::Released { endpoint }
        })
    }

    fn exec_python(&self, session: &str, code: &str, _timeout_sec: u64) -> ValidationResult<CommandResult> {
        let hook = self.with(|state| state.exec_hook.clone());
        if let Some(hook) = hook {
            if !code.contains("__FORNAX_PROBE__") {
                if let Some(result) = hook(session, code) {
                    self.with(|state| {
                        state.exec_calls += 1;
                        state.launch_scripts.push(code.to_string());
                    });
                    return Ok(result);
                }
            }
        }
        self.with(|state| {
            state.exec_calls += 1;
            if code.contains("__FORNAX_PROBE__") && !code.contains("__FORNAX_LAUNCH__") {
                let payload = state.probes.get(session).cloned().unwrap_or_else(|| json!({}));
                return Ok(CommandResult { returncode: 0, stdout: format!("__FORNAX_PROBE__{payload}"), stderr: String::new() });
            }
            state.launch_scripts.push(code.to_string());
            if state.exec_ok && code.contains("fornax_relay_installed") {
                return Ok(CommandResult { returncode: 0, stdout: "fornax_relay_installed\n".to_string(), stderr: String::new() });
            }
            if !state.exec_ok {
                return Ok(CommandResult { returncode: 1, stdout: String::new(), stderr: "exec failed".to_string() });
            }
            Ok(CommandResult {
                returncode: 0,
                stdout: json!({"pid": 4321, "log_path": "/content/train.log"}).to_string(),
                stderr: String::new(),
            })
        })
    }
}

pub struct FakeNotifier {
    pub events: Mutex<Vec<Value>>,
    pub deliver: AtomicBool,
}

impl FakeNotifier {
    pub fn new(deliver: bool) -> Arc<FakeNotifier> {
        Arc::new(FakeNotifier { events: Mutex::new(Vec::new()), deliver: AtomicBool::new(deliver) })
    }

    pub fn set_deliver(&self, deliver: bool) {
        self.deliver.store(deliver, Ordering::SeqCst);
    }

    pub fn names(&self) -> Vec<String> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .map(|event| event["event"].as_str().unwrap_or("").to_string())
            .collect()
    }

    pub fn find(&self, name: &str) -> Option<Value> {
        self.events.lock().unwrap().iter().find(|event| event["event"] == name).cloned()
    }

    pub fn count(&self, name: &str) -> usize {
        self.names().iter().filter(|event| event.as_str() == name).count()
    }
}

impl Notifier for FakeNotifier {
    fn notify(&self, payload: &Value) -> bool {
        self.events.lock().unwrap().push(payload.clone());
        self.deliver.load(Ordering::SeqCst)
    }
}

pub struct Harness {
    pub engine: Arc<Engine>,
    pub colab: Arc<FakeColab>,
    pub notifier: Arc<FakeNotifier>,
    pub dir: TempDir,
}

pub fn harness(sessions: Vec<LiveSession>) -> Harness {
    let dir = TempDir::new("engine");
    let cfg = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    let store = Arc::new(Store::open(&cfg.db_path()).expect("open store"));
    let colab = FakeColab::new(sessions);
    let notifier = FakeNotifier::new(true);
    let engine = Arc::new(Engine::new(cfg, colab.clone(), store, notifier.clone()));
    Harness { engine, colab, notifier, dir }
}

pub fn gpu_probe(util: f64, vram_used_mb: f64, vram_total_mb: f64, cpu_pct: f64, jobs: Value) -> Value {
    json!({
        "ts": "2026-01-01T00:00:00Z",
        "gpus": [{"name": "NVIDIA", "util_pct": util, "vram_used_mb": vram_used_mb, "vram_total_mb": vram_total_mb, "temp_c": 60.0, "power_w": 200.0}],
        "cpu_pct": cpu_pct,
        "jobs": jobs,
    })
}

pub fn job_probe(alive: bool, log_tail: &[String]) -> Value {
    json!({"proc_alive": alive, "wrapper_alive": alive, "pattern_alive": null, "progress_tail": [], "log_tail": log_tail})
}

pub fn running_log(job_id: &str, lines: &[&str]) -> Vec<String> {
    let mut log = vec![format!("__FORNAX_START__:{job_id}")];
    log.extend(lines.iter().map(|line| line.to_string()));
    log
}

pub fn launch(harness: &Harness, session: &str, name: &str, auto_stop: bool) -> (String, f64) {
    let launched = harness
        .engine
        .launch_job(fornax::engine::LaunchArgs {
            session: session.to_string(),
            name: name.to_string(),
            command: format!("python {name}.py"),
            auto_stop,
            ..Default::default()
        })
        .expect("launch succeeds");
    (
        launched["job"]["job_id"].as_str().unwrap().to_string(),
        launched["job"]["created_at"].as_f64().unwrap(),
    )
}

pub fn set_single_job_probe(harness: &Harness, session: &str, probe: Value, job_id: &str, job: Value) {
    let mut payload = probe;
    payload["jobs"] = json!({ job_id: job });
    harness.colab.set_probe(session, payload);
}
