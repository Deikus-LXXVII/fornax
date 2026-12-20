mod common;

use common::*;
use fornax::colab::CommandResult;
use fornax::config::Config;
use fornax::daemon::bind_unix_socket;
use fornax::engine::{probe_failure_summary, warns_about_inside_vm_transfer, Engine, LaunchArgs};
use fornax::errors::CapabilityValidationError;
use fornax::server::{serve_connection, Origin, ServerContext};
use fornax::store::Store;
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const FAKE_COLAB: &str = r#"#!/bin/bash
case "$1" in
  sessions) echo "[s1] T4 running" ;;
  usage) echo "Remaining balance: 100 compute units" ;;
  stop) echo stopped ;;
  new) exit 1 ;;
  exec) cat >/dev/null; echo '{"pid": 4242, "log_path": "/content/x.log"}' ;;
  *) exit 0 ;;
esac
"#;

struct Daemon {
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Daemon {
    fn start(cfg: &Config, engine: Arc<Engine>) -> Daemon {
        let listener = bind_unix_socket(&cfg.socket_path()).expect("bind socket");
        let context = Arc::new(ServerContext::new(engine, "", &[]));
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let join = thread::spawn(move || {
            while !flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let context = context.clone();
                        thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            serve_connection(&mut stream, &context, Origin::Unix);
                        });
                    }
                    Err(_) => thread::sleep(Duration::from_millis(10)),
                }
            }
        });
        Daemon { stop, join: Some(join) }
    }

    fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

struct CliEnv {
    dir: TempDir,
    cfg: Config,
    colab_bin: std::path::PathBuf,
}

fn cli_env() -> CliEnv {
    let dir = TempDir::short("cli");
    let colab_bin = dir.path.join("colab");
    std::fs::write(&colab_bin, FAKE_COLAB).unwrap();
    std::fs::set_permissions(&colab_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let cfg = Config::for_data_dir(dir.path.join("data"), colab_bin.to_str().unwrap());
    std::fs::create_dir_all(&cfg.data_dir).unwrap();
    CliEnv { dir, cfg, colab_bin }
}

fn run_cli(env: &CliEnv, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fornax"))
        .args(args)
        .env("FORNAX_DATA_DIR", &env.cfg.data_dir)
        .env("FORNAX_COLAB_BIN", &env.colab_bin)
        .output()
        .expect("fornax binary runs")
}

fn daemon_engine(env: &CliEnv, sessions: Vec<fornax::colab::LiveSession>) -> (Arc<Engine>, Arc<FakeColab>, Daemon, TempDir) {
    let state_dir = TempDir::new("daemon-state");
    let daemon_cfg = Config::for_data_dir(state_dir.path.join("data"), "fake-colab");
    let store = Arc::new(Store::open(&daemon_cfg.db_path()).unwrap());
    let colab = FakeColab::new(sessions);
    let t3_login = fornax::wake::MemoryT3LoginStore::new(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
    let engine = Arc::new(Engine::new(daemon_cfg, colab.clone(), store, t3_login, FakeThreadWaker::new()));
    let daemon = Daemon::start(&env.cfg, engine.clone());
    (engine, colab, daemon, state_dir)
}

fn woke_within_a_second(engine: &Engine) -> bool {
    let started = Instant::now();
    engine.waker.wait(Duration::from_secs(4));
    started.elapsed() < Duration::from_secs(1)
}

fn stdout_json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|_| panic!("stdout not json: {}", String::from_utf8_lossy(&output.stdout)))
}

#[test]
fn cli_sync_wait_wakes_the_idle_daemon_when_a_gpu_is_allocated() {
    let env = cli_env();
    let (engine, _colab, daemon, _state) = daemon_engine(&env, vec![]);
    let output = run_cli(&env, &["wait", "-s", "s1", "--gpu", "T4", "--fallback", "L4", "--max-wait", "10"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(stdout_json(&output)["allocated"], json!(true));
    assert!(woke_within_a_second(&engine), "fornax wait must wake the daemon after allocating");
    daemon.stop();
}

#[test]
fn cli_stop_wakes_the_daemon() {
    let env = cli_env();
    let (engine, _colab, daemon, _state) = daemon_engine(&env, vec![]);
    let output = run_cli(&env, &["stop", "-s", "s1"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(woke_within_a_second(&engine));
    daemon.stop();
}

#[test]
fn cli_launch_is_proxied_through_the_daemon_socket_so_locks_and_waker_are_shared() {
    let env = cli_env();
    let (engine, colab, daemon, _state) = daemon_engine(&env, vec![live("s1", "T4")]);
    let output = run_cli(&env, &["launch", "-s", "s1", "--name", "proxied", "--command", "echo hi", "--auto-stop"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let launched = stdout_json(&output);
    assert_eq!(launched["launched"], json!(true));
    assert_eq!(colab.with(|state| state.launch_scripts.len()), 1, "launch ran inside the daemon engine");
    let jobs = engine.store.list_jobs("").unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].job_id, launched["job"]["job_id"].as_str().unwrap());
    assert!(!env.cfg.db_path().exists(), "the CLI must not open its own database while the daemon is up");
    assert!(woke_within_a_second(&engine));

    let rejected = run_cli(&env, &["launch", "-s", "ghost", "--name", "x", "--command", "y"]);
    assert_eq!(rejected.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("session_not_found"));
    daemon.stop();
}

#[test]
fn cli_launch_without_daemon_falls_back_to_a_direct_launch() {
    let env = cli_env();
    let output = run_cli(&env, &["launch", "-s", "s1", "--name", "direct", "--command", "echo hi"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(stdout_json(&output)["launched"], json!(true));
    assert!(env.cfg.db_path().exists());
}

#[test]
fn cli_launch_keeps_auto_stop_on_by_default_and_warns_when_it_is_switched_off() {
    let env = cli_env();
    let defaulted = stdout_json(&run_cli(&env, &["launch", "-s", "s1", "--name", "kept", "--command", "echo hi"]));
    assert_eq!(defaulted["job"]["auto_stop"], json!(true));
    assert!(defaulted.get("warnings").is_none(), "{defaulted}");

    let direct = run_cli(&env, &["launch", "-s", "s1", "--name", "open", "--command", "echo hi", "--no-auto-stop"]);
    assert!(direct.status.success(), "{}", String::from_utf8_lossy(&direct.stderr));
    let direct = stdout_json(&direct);
    assert_eq!(direct["job"]["auto_stop"], json!(false));
    assert!(direct["warnings"][0].as_str().unwrap().contains("auto_stop=false"), "direct launch must warn: {direct}");

    let (_engine, _colab, daemon, _state) = daemon_engine(&env, vec![live("s1", "T4")]);
    let proxied = stdout_json(&run_cli(&env, &["launch", "-s", "s1", "--name", "open2", "--command", "echo hi", "--no-auto-stop"]));
    assert_eq!(proxied["job"]["auto_stop"], json!(false));
    assert!(proxied["warnings"][0].as_str().unwrap().contains("auto_stop=false"), "{proxied}");
    daemon.stop();
}

#[test]
fn cli_launch_artifacts_json_is_validated_and_status_job_shows_the_delivery() {
    let env = cli_env();
    let invalid = run_cli(&env, &["launch", "-s", "s1", "--name", "x", "--command", "y", "--artifacts-json", "{not json"]);
    assert_eq!(invalid.status.code(), Some(2));
    let unconfigured = run_cli(
        &env,
        &["launch", "-s", "s1", "--name", "x", "--command", "y", "--artifacts-json", r#"{"relay_job_id":"r1","output_dir":"/content/out","drive_dest":"d"}"#],
    );
    assert_eq!(unconfigured.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&unconfigured.stderr).contains("artifacts_relay_not_ready"));

    let launched = stdout_json(&run_cli(&env, &["launch", "-s", "s1", "--name", "plain", "--command", "echo hi"]));
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let store = Store::open(&env.cfg.db_path()).unwrap();
    let spec = fornax::delivery::ArtifactSpec::parse(&json!({"relay_job_id": "r1", "output_dir": "/content/out", "drive_dest": "d"})).unwrap();
    store.create_delivery(&job_id, &spec, fornax::util::now_ts()).unwrap();
    drop(store);
    let status = stdout_json(&run_cli(&env, &["status", "--job", &job_id]));
    assert_eq!(status["delivery"]["state"], "pending", "{status}");
    assert_eq!(status["delivery"]["artifacts"]["relay_job_id"], "r1");
}

#[test]
fn cli_launch_rejects_a_null_artifacts_value_with_and_without_a_daemon() {
    let env = cli_env();
    let launch_with_null = || run_cli(&env, &["launch", "-s", "s1", "--name", "x", "--command", "y", "--artifacts-json", "null"]);
    let direct = launch_with_null();
    assert_eq!(direct.status.code(), Some(2), "{}", String::from_utf8_lossy(&direct.stderr));
    assert!(String::from_utf8_lossy(&direct.stderr).contains("--artifacts-json"));
    assert!(!env.cfg.db_path().exists(), "a rejected launch must not create a job");

    let (_engine, colab, daemon, _state) = daemon_engine(&env, vec![live("s1", "T4")]);
    let proxied = launch_with_null();
    assert_eq!(proxied.status.code(), Some(2), "{}", String::from_utf8_lossy(&proxied.stderr));
    assert!(String::from_utf8_lossy(&proxied.stderr).contains("--artifacts-json"));
    assert_eq!(colab.with(|state| state.launch_scripts.len()), 0, "the daemon must not launch the job without delivery");
    daemon.stop();
}

#[test]
fn cli_status_extend_auto_stop_wakes_the_daemon() {
    let env = cli_env();
    let launched = run_cli(&env, &["launch", "-s", "s1", "--name", "extend", "--command", "echo hi", "--auto-stop"]);
    assert!(launched.status.success(), "{}", String::from_utf8_lossy(&launched.stderr));
    let job_id = stdout_json(&launched)["job"]["job_id"].as_str().unwrap().to_string();
    let store = Store::open(&env.cfg.db_path()).unwrap();
    store.set_job_stop(&job_id, true, Some(fornax::util::now_ts() + 300.0), false, None).unwrap();
    drop(store);

    let (engine, _colab, daemon, _state) = daemon_engine(&env, vec![]);
    let output = run_cli(&env, &["status", "--job", &job_id, "--extend-auto-stop", "120"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(woke_within_a_second(&engine));
    daemon.stop();
}

#[test]
fn relay_cli_reports_missing_configuration_and_supports_helper_export() {
    let env = cli_env();
    let health = run_cli(&env, &["relay", "health"]);
    assert_eq!(health.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&health.stderr).contains("FORNAX_RELAY_ADMIN_URL"));
    let target = env.dir.path.join("fornax_transfer.py");
    let exported = run_cli(&env, &["relay", "helper", "--out", target.to_str().unwrap()]);
    assert!(exported.status.success());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), fornax::relay_helper::TRANSFER_HELPER_PY);
    assert_eq!(std::fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o755);
    assert_eq!(run_cli(&env, &["relay", "bogus"]).status.code(), Some(2));
    assert_eq!(run_cli(&env, &["relay"]).status.code(), Some(2));
}

#[test]
fn launch_warns_but_never_blocks_in_vm_apt_and_rclone_transfers() {
    for command in [
        "apt-get install -y rclone && rclone copy remote:a /content/a",
        "APT-GET -qq install rclone",
        "rclone sync a b",
        "cd /content && rclone ls remote:",
        "RCLONE move a b",
    ] {
        assert!(warns_about_inside_vm_transfer(command), "{command}");
    }
    for command in ["python train.py --rclone-free", "pip install rclone-python", "apt-get install -y git", "echo rclone"] {
        assert!(!warns_about_inside_vm_transfer(command), "{command}");
    }
    let h = harness(vec![live("s1", "T4")]);
    let flagged = h
        .engine
        .launch_job(LaunchArgs {
            session: "s1".to_string(),
            name: "risky".to_string(),
            command: "apt-get update && apt-get install -y rclone".to_string(),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(flagged["launched"], json!(true));
    let warning = flagged["warnings"][0].as_str().unwrap();
    assert_eq!(
        warning,
        "Running apt-get/rclone inside a Colab GPU VM can trigger server-side container termination; use fornax_relay with pure-Python HTTPS transfer instead."
    );
    let clean = h
        .engine
        .launch_job(LaunchArgs {
            session: "s1".to_string(),
            name: "fine".to_string(),
            command: "python train.py".to_string(),
            ..Default::default()
        })
        .unwrap();
    assert!(clean.get("warnings").is_none());
}

#[test]
fn failed_probes_are_summarised_with_scrubbed_non_secret_details() {
    let token = format!("frx_{}", "ab12".repeat(12));
    let rejected: Result<CommandResult, CapabilityValidationError> = Err(CapabilityValidationError::new(
        "session_not_found",
        "no such session",
        "session",
        json!("s1"),
        json!([]),
        "hint",
    ));
    let summary = probe_failure_summary("s1", &rejected).unwrap();
    assert!(summary.contains("session=s1") && summary.contains("exec rejected"));

    let killed: Result<CommandResult, CapabilityValidationError> = Ok(CommandResult {
        returncode: 137,
        stdout: String::new(),
        stderr: format!("container exited\nAuthorization: Bearer {token}\nproxy token=supersecretproxyvalue"),
    });
    let summary = probe_failure_summary("s1", &killed).unwrap();
    assert!(summary.contains("exit_code=137"), "{summary}");
    assert!(!summary.contains(&token) && !summary.contains("supersecretproxyvalue"), "{summary}");
    assert!(!summary.contains('\n'));

    let garbage: Result<CommandResult, CapabilityValidationError> =
        Ok(CommandResult { returncode: 0, stdout: "not a probe".to_string(), stderr: String::new() });
    assert!(probe_failure_summary("s1", &garbage).unwrap().contains("unparseable"));

    let good: Result<CommandResult, CapabilityValidationError> = Ok(CommandResult {
        returncode: 0,
        stdout: format!("__FORNAX_PROBE__{}", gpu_probe(50.0, 1000.0, 16000.0, 10.0, json!({}))),
        stderr: String::new(),
    });
    assert!(probe_failure_summary("s1", &good).is_none());
}
