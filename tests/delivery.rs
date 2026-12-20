mod common;

use common::*;
use fornax::colab::CommandResult;
use fornax::config::Config;
use fornax::delivery::{Stage, DELIVERY_MARKER, RELAY_READY_MARKER};
use fornax::engine::Engine;
use fornax::errors::ToolError;
use fornax::relay_client::RelayClient;
use fornax::relay_server::{start, RelayServerConfig, RunningRelay};
use fornax::store::Store;
use fornax::tools::call_tool;
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const ADMIN_TOKEN: &str = "delivery-test-admin-token";
const RELAY_JOB: &str = "run-1";
const SESSION: &str = "train-1";

const FAKE_RCLONE: &str = r#"#!/bin/bash
cmd="$1"
shift
args=("$@")
count=${#args[@]}
source_path="${args[$((count-2))]}"
destination_path="${args[$((count-1))]}"
here="$(cd "$(dirname "$0")" && pwd)"
case "$cmd" in
  copy)
    [ -e "$here/copy-fails" ] && { echo "ERROR : drive unreachable" >&2; exit 1; }
    mkdir -p "$destination_path"
    cp -R "$source_path"/. "$destination_path"/
    ;;
  check)
    if [ -e "$here/hash-unavailable-exit0" ]; then
      echo "NOTICE: Encrypted drive 'crypt:': 0 differences found" >&2
      echo "NOTICE: Encrypted drive 'crypt:': 2 hashes could not be checked" >&2
      exit 0
    fi
    diff -rq "$source_path" "$destination_path" >/dev/null
    ;;
  *) exit 2 ;;
esac
"#;

struct UploadGate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl UploadGate {
    fn new() -> Arc<UploadGate> {
        Arc::new(UploadGate { state: Mutex::new((false, false)), changed: Condvar::new() })
    }

    fn enter_and_wait_for_release(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        self.changed.notify_all();
        while !state.1 {
            state = self.changed.wait(state).unwrap();
        }
    }

    fn wait_until_entered(&self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut state = self.state.lock().unwrap();
        while !state.0 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "the upload never started");
            state = self.changed.wait_timeout(state, remaining).unwrap().0;
        }
    }

    fn release(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }
}

struct VmControls {
    upload_attempts: AtomicUsize,
    fail_uploads: AtomicBool,
    config_job: Mutex<Option<String>>,
    upload_advances_clock_secs: AtomicU64,
    fake_elapsed: Arc<Mutex<f64>>,
    panic_on_upload: AtomicBool,
    gate: Mutex<Option<Arc<UploadGate>>>,
}

struct Fixture {
    relay: RunningRelay,
    engine: Arc<Engine>,
    colab: Arc<FakeColab>,
    t3_login: Arc<fornax::wake::MemoryT3LoginStore>,
    waker: Arc<FakeThreadWaker>,
    dir: TempDir,
    output_dir: PathBuf,
    vm: Arc<VmControls>,
    worker: SocketAddr,
    token: String,
}

impl Fixture {
    fn rclone_flag(&self, name: &str, present: bool) {
        let flag = self.dir.path.join(name);
        if present {
            std::fs::write(flag, b"1").unwrap();
        } else {
            let _ = std::fs::remove_file(flag);
        }
    }

    fn data_config(&self) -> Config {
        self.engine.cfg.clone()
    }

    fn restart_engine(&mut self) {
        let config = self.data_config();
        let store = Arc::new(Store::open(&config.db_path()).unwrap());
        let elapsed_reader = self.vm.fake_elapsed.clone();
        self.engine = Arc::new(
            Engine::new(config, self.colab.clone(), store, self.t3_login.clone(), self.waker.clone())
                .with_delivery_elapsed_source(Arc::new(move || *elapsed_reader.lock().unwrap())),
        );
    }

    fn launch_with_artifacts(&self, artifacts: Value) -> Result<Value, ToolError> {
        call_tool(
            &self.engine,
            "fornax_launch_job",
            &json!({"session": SESSION, "name": "train", "command": "python train.py", "artifacts": artifacts}),
        )
    }

    fn standard_artifacts(&self, required: Value) -> Value {
        json!({
            "relay_job_id": RELAY_JOB,
            "output_dir": self.output_dir.to_str().unwrap(),
            "required": required,
            "drive_dest": "Colab-Jobs/p/run-1",
        })
    }

    fn write_outputs(&self, files: &[(&str, &str)]) {
        for (relative, content) in files {
            let path = self.output_dir.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
    }

    fn finish_job(&self, job_id: &str, created: f64) -> f64 {
        let finish_at = created + 30.0;
        let mut payload = gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, json!({}));
        payload["jobs"] = json!({
            job_id: job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")]),
        });
        self.colab.set_probe(SESSION, payload);
        self.engine.poll_at(finish_at).unwrap();
        finish_at
    }

    fn delivery_state(&self, job_id: &str) -> Value {
        call_tool(&self.engine, "fornax_job_status", &json!({"job_id": job_id, "refresh": false})).unwrap()["delivery"].clone()
    }

    fn relay_job_dir(&self) -> PathBuf {
        self.dir.path.join("relay/jobs").join(RELAY_JOB)
    }

    fn drive_file(&self, relative: &str) -> PathBuf {
        self.dir.path.join("drive/Colab-Jobs/p/run-1").join(relative)
    }

    fn admin(&self) -> RelayClient {
        RelayClient::new(&self.engine.cfg.relay_admin_url, ADMIN_TOKEN).unwrap()
    }

    fn upload_attempts(&self) -> usize {
        self.vm.upload_attempts.load(Ordering::SeqCst)
    }

    fn run_upload_on_vm_directly(&self, job_id: &str) {
        let delivery = self.engine.store.get_delivery(job_id).unwrap().unwrap();
        let report = run_vm_script(
            &fornax::delivery::build_upload_script(&delivery.spec),
            &self.dir.path.join("vm"),
            self.worker,
            &self.token,
            Some(RELAY_JOB),
        );
        assert!(report.stdout.contains("\"ok\": true"), "{}{}", report.stdout, report.stderr);
    }

    fn spawn_and_join(&self, now: f64) -> usize {
        let workers = self.engine.spawn_due_deliveries_joinable(now).unwrap();
        let started = workers.len();
        for worker in workers {
            worker.join().expect("a delivery worker thread panicked");
        }
        started
    }

    fn session_stopped(&self) -> bool {
        self.colab.with(|state| state.stopped.contains(&SESSION.to_string()))
    }
}

fn run_vm_script(script: &str, scratch: &std::path::Path, worker: SocketAddr, token: &str, config_job: Option<&str>) -> CommandResult {
    let helper_path = scratch.join("fornax_transfer.py");
    let config_path = scratch.join("relay.json");
    match config_job {
        Some(job_id) => std::fs::write(
            &config_path,
            json!({"url": format!("http://{worker}"), "token": token, "job_id": job_id}).to_string(),
        )
        .unwrap(),
        None => {
            let _ = std::fs::remove_file(&config_path);
        }
    }
    let rewritten = script
        .replace("/content/fornax_transfer.py", helper_path.to_str().unwrap())
        .replace("/dev/shm/.fornax_relay.json", config_path.to_str().unwrap());
    let script_path = scratch.join("vm_script.py");
    std::fs::write(&script_path, rewritten).unwrap();
    let output = Command::new("python3")
        .arg("-I")
        .arg(&script_path)
        .env("FORNAX_RELAY_CONFIG", &config_path)
        .output()
        .expect("python3 available");
    CommandResult {
        returncode: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn fixture(configure_relay: impl FnOnce(&mut RelayServerConfig)) -> Fixture {
    let dir = TempDir::new("delivery");
    std::fs::create_dir_all(dir.path.join("drive")).unwrap();
    let rclone = dir.path.join("rclone");
    std::fs::write(&rclone, FAKE_RCLONE).unwrap();
    std::fs::set_permissions(&rclone, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut relay_config = RelayServerConfig::for_data_dir(dir.path.join("relay"));
    relay_config.worker_port = 0;
    relay_config.admin_port = 0;
    relay_config.admin_token = ADMIN_TOKEN.to_string();
    relay_config.min_free_gb = 0;
    relay_config.rclone_bin = rclone.to_string_lossy().into_owned();
    relay_config.rclone_remote = format!("{}/", dir.path.join("drive").display());
    relay_config.sweep_interval_sec = 3600;
    configure_relay(&mut relay_config);
    let relay = start(relay_config).unwrap();
    let worker = relay.worker_addrs[0];
    let admin_url = format!("http://{}", relay.admin_addrs[0]);

    let mut config = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    config.relay_admin_url = admin_url.clone();
    config.relay_public_url = format!("http://{worker}");
    config.relay_admin_token = ADMIN_TOKEN.to_string();
    let store = Arc::new(Store::open(&config.db_path()).unwrap());
    let colab = FakeColab::new(vec![live(SESSION, "A100")]);
    let t3_login = fornax::wake::MemoryT3LoginStore::new(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
    let waker = FakeThreadWaker::new();

    let staged = RelayClient::new(&admin_url, ADMIN_TOKEN).unwrap().stage(RELAY_JOB, &json!({})).unwrap();
    let token = staged["token"].as_str().unwrap().to_string();

    let scratch = dir.path.join("vm");
    std::fs::create_dir_all(&scratch).unwrap();
    let fake_elapsed = Arc::new(Mutex::new(0.0_f64));
    let vm = Arc::new(VmControls {
        upload_attempts: AtomicUsize::new(0),
        fail_uploads: AtomicBool::new(false),
        config_job: Mutex::new(Some(RELAY_JOB.to_string())),
        upload_advances_clock_secs: AtomicU64::new(0),
        fake_elapsed: fake_elapsed.clone(),
        panic_on_upload: AtomicBool::new(false),
        gate: Mutex::new(None),
    });
    {
        let (controls, hook_token) = (vm.clone(), token.clone());
        let hook: ExecHook = Arc::new(move |_session: &str, code: &str| {
            let config_job = controls.config_job.lock().unwrap().clone();
            if code.contains(&format!("\"{RELAY_READY_MARKER}\"")) {
                return Some(run_vm_script(code, &scratch, worker, &hook_token, config_job.as_deref()));
            }
            if code.contains(&format!("\"{DELIVERY_MARKER}\"")) {
                controls.upload_attempts.fetch_add(1, Ordering::SeqCst);
                assert!(!controls.panic_on_upload.swap(false, Ordering::SeqCst), "simulated crash inside the upload step");
                let gate = controls.gate.lock().unwrap().clone();
                if let Some(gate) = gate {
                    gate.enter_and_wait_for_release();
                }
                let advance = controls.upload_advances_clock_secs.load(Ordering::SeqCst);
                if advance > 0 {
                    *controls.fake_elapsed.lock().unwrap() += advance as f64;
                }
                if controls.fail_uploads.load(Ordering::SeqCst) {
                    let payload = json!({"ok": false, "error": "network unreachable from the VM"});
                    return Some(CommandResult { returncode: 0, stdout: format!("{DELIVERY_MARKER}{payload}\n"), stderr: String::new() });
                }
                return Some(run_vm_script(code, &scratch, worker, &hook_token, config_job.as_deref()));
            }
            None
        });
        colab.with(|state| state.exec_hook = Some(hook));
    }
    let elapsed_reader = fake_elapsed.clone();
    let engine = Arc::new(
        Engine::new(config, colab.clone(), store, t3_login.clone(), waker.clone())
            .with_delivery_elapsed_source(Arc::new(move || *elapsed_reader.lock().unwrap())),
    );
    let output_dir = dir.path.join("vm-out");
    std::fs::create_dir_all(&output_dir).unwrap();
    Fixture { relay, engine, colab, t3_login, waker, dir, output_dir, vm, worker, token }
}

fn launch_and_finish(fixture: &Fixture, required: Value) -> (String, f64) {
    let launched = fixture.launch_with_artifacts(fixture.standard_artifacts(required)).unwrap();
    assert_eq!(launched["delivery"]["state"], "pending");
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let created = launched["job"]["created_at"].as_f64().unwrap();
    let finish_at = fixture.finish_job(&job_id, created);
    (job_id, finish_at)
}

#[test]
fn happy_path_reaches_cleanup_completed_and_releases_the_gpu_before_drive_sync() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights"), ("logs/train.txt", "loss 0.1")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin", "logs/*.txt"]));

    let status = fixture.delivery_state(&job_id);
    assert_eq!(status["state"], "pending");
    let held = fixture.engine.poll_at(finish_at + 5000.0).unwrap();
    assert_eq!(held["auto_stopped"], json!([]), "the VM must stay up until the outputs are uploaded");
    assert!(!fixture.session_stopped());

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let done = fixture.delivery_state(&job_id);
    assert_eq!(done["state"], "cleanup_completed", "{done}");
    assert_eq!(done["settled"], json!(true));
    assert_eq!(done["drive_verification"], "hash");
    assert_eq!(done["results_count"], 2);
    assert_eq!(done["job_outcome"], "completed");
    assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights");
    assert_eq!(std::fs::read(fixture.drive_file("logs/train.txt")).unwrap(), b"loss 0.1");
    assert!(!fixture.relay_job_dir().exists(), "relay copy is removed only after hash verification");
    assert_eq!(fixture.upload_attempts(), 1);

    let stopped = fixture.engine.poll_at(finish_at + 5001.0).unwrap();
    assert_eq!(stopped["auto_stopped"], json!([SESSION]));
    fixture.relay.shutdown();
}

#[test]
fn missing_required_file_fails_at_manifest_and_the_gpu_stops_only_after_the_upload_attempt() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("logs/train.txt", "loss 0.1")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    assert_eq!(fixture.engine.poll_at(finish_at + 3000.0).unwrap()["auto_stopped"], json!([]));
    assert!(!fixture.session_stopped(), "no stop before the upload attempt finished");

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "failed", "{state}");
    assert_eq!(state["reached"], "uploaded_to_relay");
    assert_eq!(state["failed"]["step"], "manifest_verified");
    assert!(state["failed"]["error"].as_str().unwrap().contains("model.bin"));
    assert_eq!(state["failed"]["retries_exhausted"], json!(true));
    assert!(fixture.relay_job_dir().join("results/logs/train.txt").exists(), "uploaded files stay on the relay");
    assert!(!fixture.drive_file("logs/train.txt").exists(), "nothing is synced after a failed manifest");

    assert_eq!(fixture.engine.poll_at(finish_at + 3001.0).unwrap()["auto_stopped"], json!([SESSION]));
    fixture.relay.shutdown();
}

#[test]
fn size_only_drive_verification_stops_before_cleanup_and_keeps_the_relay_copy() {
    let fixture = fixture(|_| {});
    fixture.rclone_flag("hash-unavailable-exit0", true);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "synced_to_drive", "{state}");
    assert_eq!(state["drive_verification"], "size_only");
    assert_eq!(state["settled"], json!(true));
    assert!(state["warnings"][0].as_str().unwrap().contains("size only"));
    assert!(fixture.relay_job_dir().exists(), "size-only verification never cleans up the relay copy");
    assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights");
    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 10_000.0).unwrap(), 0, "a settled delivery is not touched again");
    fixture.relay.shutdown();
}

#[test]
fn gpu_stops_once_the_upload_is_safe_even_while_drive_sync_keeps_failing_then_restart_resumes() {
    let mut fixture = fixture(|_| {});
    fixture.rclone_flag("copy-fails", true);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "failed", "{state}");
    assert_eq!(state["reached"], "manifest_verified");
    assert_eq!(state["failed"]["step"], "synced_to_drive");
    assert_eq!(state["failed"]["retries"], 0);
    assert_eq!(state["failed"]["retries_exhausted"], json!(false));
    assert_eq!(fixture.upload_attempts(), 1);

    assert_eq!(
        fixture.engine.poll_at(finish_at + 500.0).unwrap()["auto_stopped"],
        json!([SESSION]),
        "auto-stop must not wait for Drive"
    );
    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 10.0).unwrap(), 0, "backoff has not elapsed yet");

    fixture.restart_engine();
    fixture.rclone_flag("copy-fails", false);
    let resumed_at = finish_at + 60.0;
    assert_eq!(fixture.engine.process_deliveries_at(resumed_at).unwrap(), 1);
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "cleanup_completed", "{state}");
    assert_eq!(fixture.upload_attempts(), 1, "only the failed step is retried, never the upload");
    assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights");
    assert!(!fixture.relay_job_dir().exists());
    fixture.relay.shutdown();
}

#[test]
fn retries_are_bounded_to_three_with_backoff_and_then_release_the_gpu() {
    let fixture = fixture(|_| {});
    fixture.vm.fail_uploads.store(true, Ordering::SeqCst);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    let mut clock = finish_at + 1.0;
    let mut backoffs = Vec::new();
    for attempt in 1..=4 {
        fixture.engine.process_deliveries_at(clock).unwrap();
        let state = fixture.delivery_state(&job_id);
        assert_eq!(state["state"], "failed", "{state}");
        assert_eq!(state["failed"]["step"], "uploaded_to_relay");
        assert_eq!(state["failed"]["retries"], attempt - 1);
        if attempt < 4 {
            assert_eq!(state["failed"]["retries_exhausted"], json!(false));
            let retry_at = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap().failure.unwrap().next_attempt_at.unwrap();
            let wait = retry_at - clock;
            backoffs.push(wait);
            assert_eq!(
                fixture.engine.poll_at(finish_at + 600.0 + f64::from(attempt)).unwrap()["auto_stopped"],
                json!([]),
                "the VM stays up while the upload can still be retried"
            );
            assert_eq!(fixture.engine.process_deliveries_at(clock + wait - 1.0).unwrap(), 0);
            clock += wait;
        }
    }
    for (wait, base) in backoffs.iter().zip([30.0, 120.0, 480.0]) {
        assert_eq!(*wait, base);
    }
    assert_eq!(fixture.upload_attempts(), 4, "one attempt plus three retries");
    let exhausted = fixture.delivery_state(&job_id);
    assert_eq!(exhausted["failed"]["retries_exhausted"], json!(true));
    assert_eq!(fixture.engine.process_deliveries_at(clock + 100_000.0).unwrap(), 0);
    assert_eq!(fixture.upload_attempts(), 4);
    assert_eq!(fixture.engine.poll_at(clock + 1.0).unwrap()["auto_stopped"], json!([SESSION]));
    fixture.relay.shutdown();
}

#[test]
fn sync_on_finish_false_stops_at_manifest_verified_and_overview_flags_the_expiring_relay_copy() {
    let fixture = fixture(|config| config.retention_sec = 3600);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let mut artifacts = fixture.standard_artifacts(json!(["model.bin"]));
    artifacts["sync_on_finish"] = json!(false);
    artifacts.as_object_mut().unwrap().remove("drive_dest");
    let launched = fixture.launch_with_artifacts(artifacts).unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let finish_at = fixture.finish_job(&job_id, launched["job"]["created_at"].as_f64().unwrap());

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "manifest_verified");
    assert_eq!(state["settled"], json!(true));
    assert!(state["relay_expires_in_sec"].as_f64().unwrap() < 86_400.0);

    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    let attention = overview["attention"].as_array().expect("attention list");
    assert_eq!(attention.len(), 1, "{overview}");
    assert_eq!(attention[0]["id"], json!(job_id));
    assert_eq!(attention[0]["why"], "relay_expiring");
    assert!(attention[0]["exp"].as_f64().unwrap() < 86_400.0);
    assert!(overview.to_string().len() <= fornax::overview::COMPACT_OVERVIEW_BUDGET);
    fixture.relay.shutdown();
}

#[test]
fn failed_delivery_appears_in_overview_attention_and_job_list() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("other.txt", "x")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();

    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    let entry = &overview["attention"][0];
    assert_eq!(entry["id"], json!(job_id));
    assert_eq!(entry["why"], "failed");
    assert_eq!(entry["step"], "manifest_verified");
    let verbose = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false, "verbose": true})).unwrap();
    assert_eq!(verbose["attention"][0]["id"], json!(job_id));
    assert_eq!(verbose["jobs"][0]["delivery"]["state"], "failed");
    let listed = call_tool(&fixture.engine, "fornax_job_status", &json!({"refresh": false})).unwrap();
    assert_eq!(listed["jobs"][0]["delivery"], "failed");
    fixture.relay.shutdown();
}

#[test]
fn launch_validates_artifacts_and_requires_a_staged_relay_before_starting_the_job() {
    let fixture = fixture(|_| {});
    let launches_before = fixture.colab.with(|state| state.launch_scripts.len());
    for bad in [
        json!({"drive_dest": "x"}),
        json!({"output_dir": "relative/out", "drive_dest": "x"}),
        json!({"output_dir": "/content/out"}),
        json!({"output_dir": "/content/out", "drive_dest": "x", "required": ["../escape"]}),
    ] {
        let error = fixture.launch_with_artifacts(bad.clone()).unwrap_err();
        assert!(matches!(error, ToolError::Validation(_)), "{bad}");
    }
    *fixture.vm.config_job.lock().unwrap() = None;
    let not_ready = fixture.launch_with_artifacts(fixture.standard_artifacts(json!([]))).unwrap_err();
    match not_ready {
        ToolError::Validation(error) => assert_eq!(error.code, "artifacts_relay_not_ready"),
        other => panic!("expected artifacts_relay_not_ready, got {other:?}"),
    }
    assert!(fixture.engine.store.list_jobs("").unwrap().is_empty(), "no job is created when delivery cannot work");
    let scripts = fixture.colab.with(|state| state.launch_scripts.clone());
    assert!(scripts[launches_before..].iter().all(|script| !script.contains("__FORNAX_LAUNCH__")), "the training command never started");
    assert!(fixture.engine.store.list_deliveries().unwrap().is_empty());
    fixture.relay.shutdown();
}

#[test]
fn relay_job_id_is_required_and_a_lost_session_fails_delivery_permanently() {
    let fixture = fixture(|_| {});
    let omitted = call_tool(
        &fixture.engine,
        "fornax_launch_job",
        &json!({"session": SESSION, "name": "train", "command": "python train.py", "artifacts": {"output_dir": "/content/out", "drive_dest": "x"}}),
    )
    .unwrap_err();
    match omitted {
        ToolError::Validation(error) => {
            assert_eq!(error.code, "invalid_parameter_value");
            assert!(error.message.contains("relay_job_id"), "{}", error.message);
        }
        other => panic!("expected a validation error naming relay_job_id, got {other:?}"),
    }
    assert!(fixture.engine.store.list_jobs("").unwrap().is_empty());

    let launched = fixture.launch_with_artifacts(fixture.standard_artifacts(json!([]))).unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    assert_eq!(launched["artifacts"]["relay_job_id"], json!(RELAY_JOB));
    assert_eq!(launched["artifacts"]["sync_on_finish"], json!(true));

    fixture.colab.with(|state| state.sessions.clear());
    fixture.engine.poll_at(launched["job"]["created_at"].as_f64().unwrap() + 20.0).unwrap();
    assert_eq!(fixture.engine.store.get_job(&job_id).unwrap().unwrap().status, "session_lost");
    fixture.engine.process_deliveries_at(1e12).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "failed");
    assert_eq!(state["failed"]["step"], "training_completed");
    assert_eq!(state["failed"]["retries_exhausted"], json!(true));
    fixture.relay.shutdown();
}

#[test]
fn delivery_transitions_are_idempotent_and_failures_count_per_step() {
    let fixture = fixture(|_| {});
    let store = &fixture.engine.store;
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"relay_job_id": "relay-x", "output_dir": "/o", "drive_dest": "d"})).unwrap();
    store.create_delivery("job-x", &spec, 1.0).unwrap();
    store.create_delivery("job-x", &spec, 2.0).unwrap();
    assert_eq!(store.list_deliveries().unwrap().len(), 1);
    assert!(store.advance_delivery("job-x", Stage::Pending, Stage::TrainingCompleted, 3.0).unwrap());
    assert!(!store.advance_delivery("job-x", Stage::Pending, Stage::TrainingCompleted, 4.0).unwrap(), "replaying a transition is a no-op");
    assert!(!store.advance_delivery("job-x", Stage::Pending, Stage::UploadedToRelay, 4.0).unwrap(), "skipping a stage is refused");
    let first = store.record_delivery_failure("job-x", Stage::UploadedToRelay, "boom", false, 10.0).unwrap().unwrap();
    assert_eq!((first.failures, first.next_attempt_at), (1, Some(40.0)));
    let second = store.record_delivery_failure("job-x", Stage::UploadedToRelay, "boom", false, 50.0).unwrap().unwrap();
    assert_eq!((second.failures, second.retries()), (2, 1));
    let other_step = store.record_delivery_failure("job-x", Stage::ManifestVerified, "other", false, 60.0).unwrap().unwrap();
    assert_eq!(other_step.failures, 1, "a different step starts its own count");
    assert!(store.advance_delivery("job-x", Stage::TrainingCompleted, Stage::UploadedToRelay, 70.0).unwrap());
    let cleared = store.get_delivery("job-x").unwrap().unwrap();
    assert!(cleared.failure.is_none());
    assert_eq!(cleared.state_name(), "uploaded_to_relay");
    fixture.relay.shutdown();
}

#[test]
fn daemon_style_spawn_runs_deliveries_off_thread_and_skips_ones_already_in_flight() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    assert_eq!(fixture.spawn_and_join(finish_at + 1.0), 1);
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "cleanup_completed", "{state}");
    assert_eq!(fixture.upload_attempts(), 1);
    assert_eq!(fixture.engine.spawn_due_deliveries(finish_at + 2.0).unwrap(), 0, "a finished delivery is not started again");
    fixture.relay.shutdown();
}

#[test]
fn relay_expiry_uses_the_relay_purge_time_not_the_token_expiry() {
    let fixture = fixture(|config| config.retention_sec = 1_000_000);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let mut artifacts = fixture.standard_artifacts(json!(["model.bin"]));
    artifacts["sync_on_finish"] = json!(false);
    artifacts.as_object_mut().unwrap().remove("drive_dest");
    let launched = fixture.launch_with_artifacts(artifacts).unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let finish_at = fixture.finish_job(&job_id, launched["job"]["created_at"].as_f64().unwrap());
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();

    assert_eq!(fixture.delivery_state(&job_id)["state"], "manifest_verified");
    assert!(fixture.delivery_state(&job_id)["relay_expires_in_sec"].as_f64().unwrap() > 86_400.0);
    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(overview.get("attention").is_none(), "{overview}");
    fixture.relay.shutdown();
}

fn launch_running_job(fixture: &Fixture, artifacts: Value) -> (String, f64) {
    let launched = fixture.launch_with_artifacts(artifacts).unwrap();
    (launched["job"]["job_id"].as_str().unwrap().to_string(), launched["job"]["created_at"].as_f64().unwrap())
}

fn assert_error_code(result: Result<Value, ToolError>, code: &str) -> String {
    match result {
        Err(ToolError::Validation(error)) => {
            assert_eq!(error.code, code, "{}", error.message);
            error.message.clone()
        }
        other => panic!("expected {code}, got {other:?}"),
    }
}

#[test]
fn running_jobs_are_not_due_so_the_delivery_loop_stays_idle() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, created) = launch_running_job(&fixture, fixture.standard_artifacts(json!(["model.bin"])));

    let mut started = 0;
    for step in 0..2000 {
        started += fixture.engine.spawn_due_deliveries(created + f64::from(step)).unwrap();
    }
    assert_eq!(started, 0, "no delivery thread may start while the job still runs");
    assert_eq!(fixture.engine.process_deliveries_at(created + 5.0).unwrap(), 0);
    assert!(
        fixture.engine.store.due_deliveries(created + 2000.0).unwrap().is_empty(),
        "a running job has no due delivery however late it is"
    );
    assert!(
        !fixture.engine.delivery_waker.is_pending(),
        "the delivery loop must not be woken by deliveries it could not advance"
    );
    assert_eq!(fixture.delivery_state(&job_id)["state"], "pending");
    assert_eq!(fixture.upload_attempts(), 0);

    let finish_at = fixture.finish_job(&job_id, created);
    assert_eq!(fixture.spawn_and_join(finish_at + 1.0), 1);
    assert_eq!(fixture.delivery_state(&job_id)["state"], "cleanup_completed");
    fixture.relay.shutdown();
}

#[test]
fn a_delivery_without_a_job_row_is_failed_once_and_then_left_alone() {
    let fixture = fixture(|_| {});
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"relay_job_id": "relay-x", "output_dir": "/o", "drive_dest": "d"})).unwrap();
    fixture.engine.store.create_delivery("ghost-job", &spec, 1.0).unwrap();

    for round in 0..50 {
        assert_eq!(fixture.engine.spawn_due_deliveries(100.0 + f64::from(round)).unwrap(), 0);
    }
    assert_eq!(fixture.engine.process_deliveries_at(500.0).unwrap(), 0);
    let delivery = fixture.engine.store.get_delivery("ghost-job").unwrap().unwrap();
    let failure = delivery.failure.clone().expect("an orphan delivery is marked failed");
    assert!(failure.exhausted(), "an orphan is never retried");
    assert_eq!(failure.failures, 1, "the orphan is failed exactly once");
    assert!(failure.error.contains("job record"), "{}", failure.error);
    assert!(delivery.is_settled());

    fixture.engine.process_deliveries_at(900.0).unwrap();
    let again = fixture.engine.store.get_delivery("ghost-job").unwrap().unwrap();
    assert_eq!(again.updated_at, delivery.updated_at, "a settled orphan is not rewritten");
    fixture.relay.shutdown();
}

#[test]
fn launch_rejects_a_relay_job_that_is_missing_revoked_or_about_to_expire() {
    let fixture = fixture(|_| {});
    fixture.admin().stage("short-run", &json!({"ttl_sec": 300})).unwrap();

    let mut ghost = fixture.standard_artifacts(json!([]));
    ghost["relay_job_id"] = json!("ghost-run");
    let message = assert_error_code(fixture.launch_with_artifacts(ghost), "artifacts_relay_not_ready");
    assert!(message.contains("does not exist"), "{message}");

    let mut short = fixture.standard_artifacts(json!([]));
    short["relay_job_id"] = json!("short-run");
    let message = assert_error_code(fixture.launch_with_artifacts(short), "artifacts_relay_not_ready");
    assert!(message.contains("minimum"), "{message}");

    fixture.admin().revoke(RELAY_JOB).unwrap();
    let message = assert_error_code(fixture.launch_with_artifacts(fixture.standard_artifacts(json!([]))), "artifacts_relay_not_ready");
    assert!(message.contains("revoked"), "{message}");
    assert!(fixture.engine.store.list_jobs("").unwrap().is_empty());
    assert!(fixture.engine.store.list_deliveries().unwrap().is_empty());
    fixture.relay.shutdown();
}

#[test]
fn the_vm_relay_config_must_belong_to_the_relay_job_the_launch_names() {
    let fixture = fixture(|_| {});
    fixture.admin().stage("other-run", &json!({})).unwrap();
    let mut foreign = fixture.standard_artifacts(json!([]));
    foreign["relay_job_id"] = json!("other-run");
    let message = assert_error_code(fixture.launch_with_artifacts(foreign), "artifacts_relay_not_ready");
    assert!(message.contains("another relay job"), "{message}");
    *fixture.vm.config_job.lock().unwrap() = None;
    let message = assert_error_code(fixture.launch_with_artifacts(fixture.standard_artifacts(json!([]))), "artifacts_relay_not_ready");
    assert!(message.contains("missing"), "{message}");
    fixture.relay.shutdown();
}

#[test]
fn one_relay_job_cannot_serve_two_deliveries_at_once() {
    let fixture = fixture(|config| config.retention_sec = 3600);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let mut keep_on_relay = fixture.standard_artifacts(json!(["model.bin"]));
    keep_on_relay["sync_on_finish"] = json!(false);
    keep_on_relay.as_object_mut().unwrap().remove("drive_dest");
    let (job_id, created) = launch_running_job(&fixture, keep_on_relay.clone());

    let message = assert_error_code(fixture.launch_with_artifacts(keep_on_relay.clone()), "artifacts_relay_job_in_use");
    assert!(message.contains(&job_id), "{message}");
    assert_eq!(fixture.engine.store.list_jobs("").unwrap().len(), 1, "the rejected launch created no job");

    let finish_at = fixture.finish_job(&job_id, created);
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    assert_eq!(fixture.delivery_state(&job_id)["state"], "manifest_verified");
    assert_error_code(fixture.launch_with_artifacts(keep_on_relay.clone()), "artifacts_relay_job_in_use");

    fixture.admin().delete(RELAY_JOB).unwrap();
    fixture.engine.process_deliveries_at(finish_at + 400.0).unwrap();
    assert_error_code(fixture.launch_with_artifacts(keep_on_relay), "artifacts_relay_not_ready");
    fixture.relay.shutdown();
}

#[test]
fn a_slow_failing_step_does_not_collapse_the_retry_backoff() {
    let fixture = fixture(|_| {});
    fixture.vm.fail_uploads.store(true, Ordering::SeqCst);
    fixture.vm.upload_advances_clock_secs.store(600, Ordering::SeqCst);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));

    let clock = finish_at + 1.0;
    fixture.engine.process_deliveries_at(clock).unwrap();
    let retry_at = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap().failure.unwrap().next_attempt_at.unwrap();
    assert_eq!(
        retry_at,
        clock + 600.0 + 30.0,
        "the 30 s backoff starts when the step fails, after the 600 s the step took"
    );
    fixture.relay.shutdown();
}

fn assert_permanent_upload_failure(fixture: &Fixture, job_id: &str, finish_at: f64, expected_error: &str) {
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let state = fixture.delivery_state(job_id);
    assert_eq!(state["state"], "failed", "{state}");
    assert_eq!(state["failed"]["step"], "uploaded_to_relay");
    assert_eq!(state["failed"]["retries_exhausted"], json!(true), "{state}");
    assert_eq!(state["failed"]["retries"], 0);
    assert!(state["failed"]["error"].as_str().unwrap().contains(expected_error), "{state}");
    assert_eq!(fixture.upload_attempts(), 1, "a permanent failure is not retried");
    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 100_000.0).unwrap(), 0);
    assert_eq!(fixture.upload_attempts(), 1);
    assert_eq!(
        fixture.engine.poll_at(finish_at + 421.0).unwrap()["auto_stopped"],
        json!([SESSION]),
        "the GPU is released as soon as the failure is final"
    );
}

#[test]
fn a_missing_output_dir_is_a_permanent_upload_failure_that_releases_the_gpu() {
    let fixture = fixture(|_| {});
    let mut artifacts = fixture.standard_artifacts(json!([]));
    artifacts["output_dir"] = json!("/definitely/not/a/fornax/output/dir");
    let (job_id, created) = launch_running_job(&fixture, artifacts);
    let finish_at = fixture.finish_job(&job_id, created);
    assert_permanent_upload_failure(&fixture, &job_id, finish_at, "output_dir does not exist");
    fixture.relay.shutdown();
}

#[test]
fn a_rejected_relay_token_is_a_permanent_upload_failure_that_releases_the_gpu() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.admin().revoke(RELAY_JOB).unwrap();
    assert_permanent_upload_failure(&fixture, &job_id, finish_at, "401");
    fixture.relay.shutdown();
}

#[test]
fn a_foreign_relay_config_on_the_vm_is_a_permanent_upload_failure_that_releases_the_gpu() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    *fixture.vm.config_job.lock().unwrap() = Some("another-run".to_string());
    assert_permanent_upload_failure(&fixture, &job_id, finish_at, "another relay job");
    fixture.relay.shutdown();
}

#[test]
fn a_settled_delivery_leaves_attention_once_its_relay_copy_was_deleted_by_hand() {
    let fixture = fixture(|config| config.retention_sec = 3600);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let mut artifacts = fixture.standard_artifacts(json!(["model.bin"]));
    artifacts["sync_on_finish"] = json!(false);
    artifacts.as_object_mut().unwrap().remove("drive_dest");
    let (job_id, created) = launch_running_job(&fixture, artifacts);
    let finish_at = fixture.finish_job(&job_id, created);
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(overview["attention"][0]["why"], "relay_expiring");

    fixture.admin().delete(RELAY_JOB).unwrap();
    fixture.engine.process_deliveries_at(finish_at + 400.0).unwrap();
    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(overview.get("attention").is_none(), "{overview}");
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["relay_copy_gone"], json!(true), "{state}");
    assert!(state.get("relay_expires_in_sec").is_none());
    fixture.relay.shutdown();
}

#[test]
fn a_size_only_delivery_leaves_attention_once_the_relay_purge_time_has_passed() {
    let fixture = fixture(|config| config.retention_sec = 3600);
    fixture.rclone_flag("hash-unavailable-exit0", true);
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    assert_eq!(fixture.delivery_state(&job_id)["state"], "synced_to_drive");
    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(overview["attention"][0]["why"], "relay_expiring");

    let purge_at = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap().relay_purge_at.unwrap();
    fixture.engine.process_deliveries_at(purge_at + 10.0).unwrap();
    let overview = call_tool(&fixture.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(overview.get("attention").is_none(), "{overview}");
    fixture.relay.shutdown();
}

#[test]
fn the_vm_hold_ends_two_hours_after_the_job_even_if_the_upload_never_ran() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    assert_eq!(fixture.engine.poll_at(finish_at + 7199.0).unwrap()["auto_stopped"], json!([]));
    assert!(!fixture.session_stopped());
    assert_eq!(fixture.engine.poll_at(finish_at + 7201.0).unwrap()["auto_stopped"], json!([SESSION]));
    assert_eq!(fixture.delivery_state(&job_id)["state"], "pending", "the hold limit never touches the delivery itself");
    fixture.relay.shutdown();
}

#[test]
fn a_failed_job_still_delivers_its_outputs() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "partial weights"), ("logs/train.txt", "oom at step 9")]);
    let (job_id, created) = launch_running_job(&fixture, fixture.standard_artifacts(json!(["logs/*.txt"])));
    let failed_at = created + 30.0;
    let mut payload = gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, json!({}));
    payload["jobs"] = json!({
        job_id.as_str(): job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_FAILED__:{job_id}:1")]),
    });
    fixture.colab.set_probe(SESSION, payload);
    fixture.engine.poll_at(failed_at).unwrap();
    assert_eq!(fixture.engine.store.get_job(&job_id).unwrap().unwrap().status, "failed");

    fixture.engine.process_deliveries_at(failed_at + 1.0).unwrap();
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "cleanup_completed", "{state}");
    assert_eq!(state["job_outcome"], "failed");
    assert_eq!(std::fs::read(fixture.drive_file("logs/train.txt")).unwrap(), b"oom at step 9");
    fixture.relay.shutdown();
}

#[test]
fn a_restart_resumes_from_every_intermediate_state_without_repeating_finished_steps() {
    let cases = [
        (Stage::TrainingCompleted, false),
        (Stage::UploadedToRelay, false),
        (Stage::ManifestVerified, false),
        (Stage::SyncedToDrive, false),
        (Stage::DriveHashVerified, false),
        (Stage::DriveHashVerified, true),
    ];
    for (reached, relay_deleted_meanwhile) in cases {
        let mut fixture = fixture(|_| {});
        fixture.write_outputs(&[("model.bin", "weights"), ("logs/train.txt", "loss 0.1")]);
        let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
        let store = fixture.engine.store.clone();
        let spec = store.get_delivery(&job_id).unwrap().unwrap().spec;
        let advance = |from: Stage, to: Stage| assert!(store.advance_delivery(&job_id, from, to, finish_at).unwrap());

        store.set_delivery_outcome(&job_id, "completed").unwrap();
        advance(Stage::Pending, Stage::TrainingCompleted);
        if reached >= Stage::UploadedToRelay {
            fixture.run_upload_on_vm_directly(&job_id);
            advance(Stage::TrainingCompleted, Stage::UploadedToRelay);
        }
        if reached >= Stage::ManifestVerified {
            advance(Stage::UploadedToRelay, Stage::ManifestVerified);
        }
        if reached >= Stage::SyncedToDrive {
            let report = fixture.admin().sync_drive(RELAY_JOB, &json!({"drive_dest": spec.drive_dest, "cleanup": false})).unwrap();
            assert_eq!(report["verification"], "hash");
            store.set_delivery_verification(&job_id, "hash", &[]).unwrap();
            advance(Stage::ManifestVerified, Stage::SyncedToDrive);
        }
        if reached >= Stage::DriveHashVerified {
            advance(Stage::SyncedToDrive, Stage::DriveHashVerified);
        }
        if relay_deleted_meanwhile {
            fixture.admin().delete(RELAY_JOB).unwrap();
        }

        fixture.restart_engine();
        fixture.engine.process_deliveries_at(finish_at + 2.0).unwrap();
        let state = fixture.delivery_state(&job_id);
        let label = format!("resumed from {} (relay deleted meanwhile: {relay_deleted_meanwhile})", reached.as_str());
        assert_eq!(state["state"], "cleanup_completed", "{label}: {state}");
        assert_eq!(fixture.upload_attempts(), usize::from(reached < Stage::UploadedToRelay), "{label}");
        assert!(!fixture.relay_job_dir().exists(), "{label}");
        if reached >= Stage::SyncedToDrive || reached < Stage::UploadedToRelay || !relay_deleted_meanwhile {
            assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights", "{label}");
        }
        fixture.relay.shutdown();
    }
}

#[test]
fn a_delivery_already_running_is_not_started_twice() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    let gate = UploadGate::new();
    *fixture.vm.gate.lock().unwrap() = Some(gate.clone());

    let workers = fixture.engine.spawn_due_deliveries_joinable(finish_at + 1.0).unwrap();
    assert_eq!(workers.len(), 1);
    gate.wait_until_entered();
    assert_eq!(fixture.engine.spawn_due_deliveries(finish_at + 2.0).unwrap(), 0, "the in-flight delivery is skipped");
    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 3.0).unwrap(), 0, "so is a synchronous pass");
    gate.release();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(fixture.upload_attempts(), 1);
    assert_eq!(fixture.delivery_state(&job_id)["state"], "cleanup_completed");
    fixture.relay.shutdown();
}

#[test]
fn a_panicking_delivery_thread_releases_its_claim() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.vm.panic_on_upload.store(true, Ordering::SeqCst);
    let crashed = fixture.engine.spawn_due_deliveries_joinable(finish_at + 1.0).unwrap();
    assert_eq!(crashed.len(), 1);
    for worker in crashed {
        assert!(worker.join().is_err(), "the simulated crash must unwind the worker thread");
    }

    assert_eq!(fixture.spawn_and_join(finish_at + 2.0), 1, "the claim of the crashed thread must be released");
    assert_eq!(fixture.delivery_state(&job_id)["state"], "cleanup_completed");
    fixture.relay.shutdown();
}

#[test]
fn a_stale_snapshot_claimed_after_another_worker_settled_the_delivery_does_nothing() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    let stale = fixture.engine.store.due_deliveries(finish_at + 1.0).unwrap();
    assert_eq!(stale.len(), 1);

    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap(), 1);
    assert_eq!(fixture.delivery_state(&job_id)["state"], "cleanup_completed");
    let settled = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();

    assert_eq!(fixture.engine.process_delivery_snapshots_at(&stale, finish_at + 2.0).unwrap(), 0);
    let after = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();
    assert_eq!(after.reached, Stage::CleanupCompleted);
    assert!(after.failure.is_none());
    assert_eq!(after.updated_at, settled.updated_at, "a settled delivery is not rewritten");
    assert_eq!(fixture.upload_attempts(), 1);
    fixture.relay.shutdown();
}

#[test]
fn a_stale_snapshot_inside_the_backoff_window_does_not_rerun_the_step() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.vm.fail_uploads.store(true, Ordering::SeqCst);
    let stale = fixture.engine.store.due_deliveries(finish_at + 1.0).unwrap();
    assert_eq!(stale.len(), 1);

    assert_eq!(fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap(), 1);
    assert_eq!(fixture.upload_attempts(), 1);
    let failed = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();
    let failure = failed.failure.clone().expect("the upload failed once");
    assert_eq!(failure.next_attempt_at, Some(finish_at + 1.0 + 30.0));

    assert_eq!(fixture.engine.process_delivery_snapshots_at(&stale, finish_at + 2.0).unwrap(), 0);
    assert_eq!(fixture.upload_attempts(), 1, "the retry must wait for its backoff");
    let after = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();
    assert_eq!(after.failure.map(|failure| failure.failures), Some(1));
    assert_eq!(after.updated_at, failed.updated_at);
    fixture.relay.shutdown();
}

#[test]
fn a_late_failure_never_overwrites_a_completed_or_exhausted_delivery() {
    let store = Store::open_in_memory().unwrap();
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"relay_job_id": "relay-x", "output_dir": "/o", "drive_dest": "d"})).unwrap();
    store.create_delivery("job-done", &spec, 1.0).unwrap();
    let mut from = Stage::Pending;
    while let Some(to) = from.next() {
        assert!(store.advance_delivery("job-done", from, to, 2.0).unwrap());
        from = to;
    }
    assert!(store.record_delivery_failure("job-done", Stage::CleanupCompleted, "stale", false, 10.0).unwrap().is_none());
    assert!(store.record_delivery_failure("job-done", Stage::DriveHashVerified, "stale", false, 10.0).unwrap().is_none());
    let done = store.get_delivery("job-done").unwrap().unwrap();
    assert_eq!(done.reached, Stage::CleanupCompleted);
    assert!(done.failure.is_none());
    assert_eq!(done.updated_at, 2.0);

    store.create_delivery("job-gave-up", &spec, 1.0).unwrap();
    assert!(store.advance_delivery("job-gave-up", Stage::Pending, Stage::TrainingCompleted, 2.0).unwrap());
    let exhausted = store.record_delivery_failure("job-gave-up", Stage::UploadedToRelay, "fatal", true, 3.0).unwrap().unwrap();
    assert!(exhausted.exhausted());
    assert!(store.record_delivery_failure("job-gave-up", Stage::UploadedToRelay, "late", false, 9.0).unwrap().is_none());
    let kept = store.get_delivery("job-gave-up").unwrap().unwrap().failure.unwrap();
    assert_eq!((kept.error.as_str(), kept.failures), ("fatal", 1));
}

#[test]
fn spawned_workers_schedule_retries_from_the_passed_now() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.vm.fail_uploads.store(true, Ordering::SeqCst);
    fixture.vm.upload_advances_clock_secs.store(7, Ordering::SeqCst);
    let spawn_at = finish_at + 1000.0;

    assert_eq!(fixture.spawn_and_join(spawn_at), 1);
    let delivery = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();
    let failure = delivery.failure.expect("the upload failed");
    assert_eq!(failure.next_attempt_at, Some(spawn_at + 7.0 + 30.0));
    assert_eq!(delivery.updated_at, spawn_at + 7.0);
    fixture.relay.shutdown();
}

#[test]
fn spawned_workers_stamp_advances_with_the_passed_now() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let (job_id, finish_at) = launch_and_finish(&fixture, json!(["model.bin"]));
    fixture.vm.upload_advances_clock_secs.store(7, Ordering::SeqCst);
    let spawn_at = finish_at + 1000.0;

    assert_eq!(fixture.spawn_and_join(spawn_at), 1);
    let delivery = fixture.engine.store.get_delivery(&job_id).unwrap().unwrap();
    assert!(delivery.failure.is_none(), "{:?}", delivery.failure);
    assert!(delivery.reached > Stage::UploadedToRelay, "{:?}", delivery.reached);
    assert_eq!(delivery.updated_at, spawn_at + 7.0);
    fixture.relay.shutdown();
}

#[test]
fn job_and_delivery_rows_are_written_in_one_transaction() {
    let store = Store::open_in_memory().unwrap();
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"relay_job_id": "relay-x", "output_dir": "/o", "drive_dest": "d"})).unwrap();
    let new_job = || fornax::store::NewJob {
        job_id: Some("job-tx".to_string()),
        name: "train".to_string(),
        session_name: SESSION.to_string(),
        command: "python train.py".to_string(),
        progress_path: String::new(),
        log_path: String::new(),
        proc_pattern: String::new(),
        done_marker: "done".to_string(),
        auto_stop: true,
        launcher_pid: None,
        disable_idle_watchdog: false,
        preflight: None,
        experiment: Some(json!({"experiment_id": "exp-tx"})),
        notify_thread: None,
    };
    let kept = Store::open_in_memory().unwrap();
    kept.create_job_and_clear_stop_state(new_job(), Some(&spec), 1.0).unwrap();
    assert_eq!(kept.job_experiment_state("job-tx").unwrap().experiment, Some(json!({"experiment_id": "exp-tx"})));
    store.execute_raw("drop table deliveries").unwrap();
    assert!(store.create_job_and_clear_stop_state(new_job(), Some(&spec), 1.0).is_err());
    assert!(store.get_job("job-tx").unwrap().is_none(), "a failed delivery insert must roll the job back");
}

#[test]
fn a_launch_with_artifacts_and_an_experiment_writes_the_card_and_still_delivers() {
    let fixture = fixture(|_| {});
    fixture.write_outputs(&[("model.bin", "weights")]);
    let launched = call_tool(
        &fixture.engine,
        "fornax_launch_job",
        &json!({
            "session": SESSION,
            "name": "train",
            "command": "python train.py",
            "artifacts": fixture.standard_artifacts(json!(["model.bin"])),
            "experiment": {"experiment_id": "exp-merged-1", "project_id": "proj-a"},
            "preflight": {
                "micro_batch_size": 16,
                "grad_accum_steps": 2,
                "expected_vram_gb": 60.0,
                "gradient_checkpointing": false,
                "precision": "bf16",
                "why_not_smaller_tier": "needs 60 GB of activations",
            },
        }),
    )
    .unwrap();
    assert_eq!(launched["delivery"]["state"], "pending");
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let finish_at = fixture.finish_job(&job_id, launched["job"]["created_at"].as_f64().unwrap());

    let cards = fixture.engine.store.list_experiment_cards(10).unwrap();
    assert_eq!(cards.len(), 1);
    assert_eq!(cards[0]["experiment_id"], "exp-merged-1");
    assert_eq!(cards[0]["job_id"], json!(job_id));
    assert_eq!(cards[0]["outcome"], "succeeded");

    fixture.engine.process_deliveries_at(finish_at + 1.0).unwrap();
    let done = fixture.delivery_state(&job_id);
    assert_eq!(done["state"], "cleanup_completed", "{done}");
    assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights");
    assert_eq!(fixture.engine.store.list_experiment_cards(10).unwrap().len(), 1);
    fixture.relay.shutdown();
}
