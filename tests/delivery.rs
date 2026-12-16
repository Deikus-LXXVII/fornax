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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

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

struct Fixture {
    relay: RunningRelay,
    engine: Arc<Engine>,
    colab: Arc<FakeColab>,
    notifier: Arc<FakeNotifier>,
    dir: TempDir,
    output_dir: PathBuf,
    upload_attempts: Arc<AtomicUsize>,
    fail_uploads: Arc<AtomicBool>,
    vm_ready: Arc<AtomicBool>,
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
        self.engine = Arc::new(Engine::new(config, self.colab.clone(), store, self.notifier.clone()));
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

    fn session_stopped(&self) -> bool {
        self.colab.with(|state| state.stopped.contains(&SESSION.to_string()))
    }
}

fn run_vm_script(script: &str, scratch: &std::path::Path, worker: std::net::SocketAddr, token: &str) -> CommandResult {
    let helper_path = scratch.join("fornax_transfer.py");
    let config_path = scratch.join("relay.json");
    std::fs::write(
        &config_path,
        json!({"url": format!("http://{worker}"), "token": token, "job_id": RELAY_JOB}).to_string(),
    )
    .unwrap();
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
    let notifier = FakeNotifier::new(true);

    let staged = RelayClient::new(&admin_url, ADMIN_TOKEN).unwrap().stage(RELAY_JOB, &json!({})).unwrap();
    let token = staged["token"].as_str().unwrap().to_string();

    let scratch = dir.path.join("vm");
    std::fs::create_dir_all(&scratch).unwrap();
    let upload_attempts = Arc::new(AtomicUsize::new(0));
    let fail_uploads = Arc::new(AtomicBool::new(false));
    let vm_ready = Arc::new(AtomicBool::new(true));
    {
        let (attempts, failing, ready) = (upload_attempts.clone(), fail_uploads.clone(), vm_ready.clone());
        let hook: ExecHook = Arc::new(move |_session: &str, code: &str| {
            if code.contains(&format!("\"{RELAY_READY_MARKER}\"")) {
                let ok = ready.load(Ordering::SeqCst);
                let payload = json!({"ready": ok, "reason": if ok { "" } else { "relay config is missing on the VM" }});
                return Some(CommandResult { returncode: 0, stdout: format!("{RELAY_READY_MARKER}{payload}\n"), stderr: String::new() });
            }
            if code.contains(&format!("\"{DELIVERY_MARKER}\"")) {
                attempts.fetch_add(1, Ordering::SeqCst);
                if failing.load(Ordering::SeqCst) {
                    let payload = json!({"ok": false, "error": "network unreachable from the VM"});
                    return Some(CommandResult { returncode: 0, stdout: format!("{DELIVERY_MARKER}{payload}\n"), stderr: String::new() });
                }
                return Some(run_vm_script(code, &scratch, worker, &token));
            }
            None
        });
        colab.with(|state| state.exec_hook = Some(hook));
    }
    let engine = Arc::new(Engine::new(config, colab.clone(), store, notifier.clone()));
    let output_dir = dir.path.join("vm-out");
    std::fs::create_dir_all(&output_dir).unwrap();
    Fixture { relay, engine, colab, notifier, dir, output_dir, upload_attempts, fail_uploads, vm_ready }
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
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 1);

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
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 1);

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
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 1, "only the failed step is retried, never the upload");
    assert_eq!(std::fs::read(fixture.drive_file("model.bin")).unwrap(), b"weights");
    assert!(!fixture.relay_job_dir().exists());
    fixture.relay.shutdown();
}

#[test]
fn retries_are_bounded_to_three_with_backoff_and_then_release_the_gpu() {
    let fixture = fixture(|_| {});
    fixture.fail_uploads.store(true, Ordering::SeqCst);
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
    assert_eq!(backoffs, vec![30.0, 120.0, 480.0]);
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 4, "one attempt plus three retries");
    let exhausted = fixture.delivery_state(&job_id);
    assert_eq!(exhausted["failed"]["retries_exhausted"], json!(true));
    assert_eq!(fixture.engine.process_deliveries_at(clock + 100_000.0).unwrap(), 0);
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 4);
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
    fixture.vm_ready.store(false, Ordering::SeqCst);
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
fn default_relay_job_id_is_the_fornax_job_id_and_lost_session_fails_delivery_permanently() {
    let fixture = fixture(|_| {});
    let launched = call_tool(
        &fixture.engine,
        "fornax_launch_job",
        &json!({"session": SESSION, "name": "train", "command": "python train.py", "artifacts": {"output_dir": "/content/out", "drive_dest": "x"}}),
    )
    .unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    assert_eq!(launched["artifacts"]["relay_job_id"], json!(job_id));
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
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"output_dir": "/o", "drive_dest": "d"}), "job-x").unwrap();
    store.create_delivery("job-x", &spec, 1.0).unwrap();
    store.create_delivery("job-x", &spec, 2.0).unwrap();
    assert_eq!(store.list_deliveries().unwrap().len(), 1);
    assert!(store.advance_delivery("job-x", Stage::Pending, Stage::TrainingCompleted, 3.0).unwrap());
    assert!(!store.advance_delivery("job-x", Stage::Pending, Stage::TrainingCompleted, 4.0).unwrap(), "replaying a transition is a no-op");
    assert!(!store.advance_delivery("job-x", Stage::Pending, Stage::UploadedToRelay, 4.0).unwrap(), "skipping a stage is refused");
    let first = store.record_delivery_failure("job-x", Stage::UploadedToRelay, "boom", false, 10.0).unwrap();
    assert_eq!((first.failures, first.next_attempt_at), (1, Some(40.0)));
    let second = store.record_delivery_failure("job-x", Stage::UploadedToRelay, "boom", false, 50.0).unwrap();
    assert_eq!((second.failures, second.retries()), (2, 1));
    let other_step = store.record_delivery_failure("job-x", Stage::ManifestVerified, "other", false, 60.0).unwrap();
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

    assert_eq!(fixture.engine.spawn_due_deliveries(finish_at + 1.0).unwrap(), 1);
    for _ in 0..120 {
        if fixture.engine.store.get_delivery(&job_id).unwrap().unwrap().is_settled() {
            break;
        }
        fixture.engine.delivery_waker.wait(std::time::Duration::from_secs(1));
    }
    let state = fixture.delivery_state(&job_id);
    assert_eq!(state["state"], "cleanup_completed", "{state}");
    assert_eq!(fixture.upload_attempts.load(Ordering::SeqCst), 1);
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
