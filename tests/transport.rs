mod common;

use common::*;
use fornax::config::Config;
use fornax::daemon::bind_unix_socket;
use fornax::engine::Engine;
use fornax::mcp::{handle_request, SocketBackend};
use fornax::server::{serve_connection, Origin, ServerContext};
use fornax::store::Store;
use fornax::telemetry::{build_vm_probe_script, parse_vm_probe_output, JobProbeSpec};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

struct UnixServer {
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
    path: std::path::PathBuf,
}

impl UnixServer {
    fn start(path: &std::path::Path, engine: Arc<Engine>) -> UnixServer {
        let listener = bind_unix_socket(path).expect("bind socket");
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
        UnixServer { stop, join: Some(join), path: path.to_path_buf() }
    }

    fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

fn call(backend: &SocketBackend, name: &str, arguments: Value) -> Value {
    let response = handle_request(
        &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}),
        backend,
    )
    .unwrap();
    let text = response["result"]["content"][0]["text"].as_str().unwrap().to_string();
    let mut parsed: Value = serde_json::from_str(&text).unwrap_or(Value::String(text));
    if response["result"]["isError"] == json!(true) {
        parsed = json!({"__error": parsed});
    }
    parsed
}

#[test]
fn thin_client_proxies_every_tool_through_the_daemon_socket() {
    let h = harness(vec![live("live-a100", "A100")]);
    let dir = TempDir::short("sock");
    let cfg = Config::for_data_dir(dir.path.clone(), "/nonexistent/colab-bin");
    let server = UnixServer::start(&cfg.socket_path(), h.engine.clone());
    assert_eq!(std::fs::metadata(cfg.socket_path()).unwrap().permissions().mode() & 0o777, 0o600);
    let backend = SocketBackend::new(cfg.clone());

    assert!(call(&backend, "fornax_capabilities", json!({}))["supported_tiers"].is_array());
    assert!(call(&backend, "fornax_usage", json!({}))["balance_cu"].is_number());
    assert!(call(&backend, "fornax_overview", json!({"refresh": true})).is_object());
    assert!(call(&backend, "fornax_sessions", json!({"refresh": false}))["sessions"].is_array());
    assert!(call(&backend, "fornax_capacity", json!({}))["tiers"].is_array());
    assert!(call(&backend, "fornax_job_status", json!({"refresh": false}))["jobs"].is_array());
    let token = call(&backend, "fornax_wait_gpu", json!({"session": "n1", "tiers": ["T4"]}));
    assert_eq!(token["confirmation_required"], json!(true));
    let launched = call(&backend, "fornax_launch_job", json!({"session": "live-a100", "name": "proxied", "command": "echo hi"}));
    assert_eq!(launched["launched"], json!(true));
    let stopped = call(&backend, "fornax_stop_session", json!({"session": "live-a100"}));
    assert_eq!(stopped["ok"], json!(true));
    let rejected = call(&backend, "fornax_launch_job", json!({"session": "ghost", "name": "x", "command": "y"}));
    assert_eq!(rejected["__error"]["code"], "session_not_found");

    h.colab.with(|state| {
        assert!(state.capabilities_calls > 0, "capabilities ran in the daemon");
        assert!(state.usage_calls > 0, "usage ran in the daemon");
        assert!(state.list_calls > 0);
        assert_eq!(state.launch_scripts.len(), 1, "launch ran in the daemon");
        assert_eq!(state.stopped, vec!["live-a100".to_string()]);
    });
    assert!(!cfg.db_path().exists(), "thin client must not open its own database while the daemon is up");
    server.stop();
}

#[test]
fn restarting_the_daemon_upgrades_already_open_clients_and_fallback_works_when_offline() {
    let dir = TempDir::short("restart");
    let cfg = Config::for_data_dir(dir.path.clone(), "/nonexistent/colab-bin");
    let first = harness(vec![]);
    let second = harness(vec![]);
    let backend = SocketBackend::new(cfg.clone());

    let server_a = UnixServer::start(&cfg.socket_path(), first.engine.clone());
    call(&backend, "fornax_usage", json!({}));
    assert_eq!(first.colab.with(|state| state.usage_calls), 1);
    server_a.stop();

    let server_b = UnixServer::start(&cfg.socket_path(), second.engine.clone());
    call(&backend, "fornax_usage", json!({}));
    assert_eq!(first.colab.with(|state| state.usage_calls), 1);
    assert_eq!(second.colab.with(|state| state.usage_calls), 1, "same client now talks to the restarted daemon");
    server_b.stop();

    let offline = call(&backend, "fornax_capacity", json!({}));
    assert!(offline["tiers"].is_array(), "direct in-process fallback when the daemon is not running");
    assert!(cfg.db_path().exists());
}

#[test]
fn unix_socket_binding_is_private_and_replaces_only_stale_sockets() {
    let dir = TempDir::short("bind");
    let path = dir.path.join("daemon.sock");
    let status = Command::new("python3")
        .args(["-c", "import socket,sys; socket.socket(socket.AF_UNIX).bind(sys.argv[1])", path.to_str().unwrap()])
        .status()
        .expect("python3 available");
    assert!(status.success());
    assert!(path.exists());
    let fresh = bind_unix_socket(&path).expect("stale socket is replaced");
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    let second = bind_unix_socket(&path);
    assert!(second.is_err(), "a live daemon socket is never replaced");
    drop(fresh);
}

struct HttpServer {
    address: std::net::SocketAddr,
}

fn start_http(engine: Arc<Engine>, token: &str, hosts: &[String]) -> HttpServer {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let context = Arc::new(ServerContext::new(engine, token, hosts));
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let context = context.clone();
            thread::spawn(move || {
                let mut stream = stream;
                serve_connection(&mut stream, &context, Origin::Tcp);
            });
        }
    });
    HttpServer { address }
}

fn http(server: &HttpServer, method: &str, path: &str, headers: &[(&str, &str)]) -> (u16, String) {
    let mut stream = TcpStream::connect(server.address).unwrap();
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n", server.address.port());
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("Content-Length: 0\r\n\r\n");
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_string())
}

#[test]
fn http_routes_auth_and_prometheus() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "web", true);
    let log = running_log(&job_id, &["step 10/100 loss=2.5"]);
    set_single_job_probe(&h, "train-1", gpu_probe(92.0, 32_000.0, 40_960.0, 40.0, json!({})), &job_id, job_probe(true, &log));
    h.engine.poll_at(created + 5.0).unwrap();
    let server = start_http(h.engine.clone(), "dash-tok", &[]);
    let auth = [("Authorization", "Bearer dash-tok")];

    let (status, body) = http(&server, "GET", "/health", &[]);
    assert_eq!(status, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert!(health.get("poller").is_none());
    assert_eq!(http(&server, "GET", "/api/overview", &[]).0, 401);
    assert_eq!(http(&server, "GET", "/api/overview", &[("Authorization", "Bearer nope")]).0, 401);
    let (status, body) = http(&server, "GET", "/api/overview", &auth);
    assert_eq!(status, 200);
    assert!(serde_json::from_str::<Value>(&body).unwrap()["sessions"].is_array());

    let (_, body) = http(&server, "GET", "/api/capabilities", &auth);
    let caps: Value = serde_json::from_str(&body).unwrap();
    assert!(caps["single_shape_tiers"].as_array().unwrap().contains(&json!("G4")));
    assert!(caps["high_mem_supported_tiers"].as_array().unwrap().contains(&json!("A100")));

    let (status, metrics) = http(&server, "GET", "/metrics", &auth);
    assert_eq!(status, 200);
    assert!(metrics.contains("fornax_cu_balance 1234.5"));
    assert!(metrics.contains("# TYPE fornax_job_step gauge"));
    assert!(metrics.contains("fornax_session_gpu_util_pct{session=\"train-1\",accelerator=\"A100\"} 92"));
    assert!(metrics.contains("fornax_running_jobs 1"));

    let (status, body) = http(&server, "GET", &format!("/api/jobs/{job_id}/logs"), &auth);
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["job_id"], json!(job_id));
    assert_eq!(http(&server, "GET", "/api/jobs/nope/logs", &auth).0, 404);
    let (_, body) = http(&server, "GET", "/api/jobs?status=running", &auth);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["count"], json!(1));
    assert_eq!(http(&server, "GET", "/api/sessions?active_only=1", &auth).0, 200);
    assert_eq!(http(&server, "GET", "/api/capacity?hours=24", &auth).0, 200);
    assert_eq!(http(&server, "GET", "/api/capacity?hours=abc", &auth).0, 400);
    assert_eq!(http(&server, "GET", "/api/queue", &auth).0, 200);
    let (status, sse) = http(&server, "GET", "/api/events", &auth);
    assert_eq!(status, 200);
    assert!(sse.starts_with("event: overview\ndata: {"));
    assert_eq!(http(&server, "GET", "/nope", &auth).0, 404);
    assert_eq!(http(&server, "POST", "/api/poll", &auth).0, 200);
    assert_eq!(http(&server, "POST", "/api/poll", &[("Authorization", "Bearer dash-tok"), ("Origin", "http://evil.example")]).0, 403);
    assert_eq!(http(&server, "POST", "/mcp/call", &auth).0, 404, "tool calls are never exposed over TCP");
    assert_eq!(http(&server, "GET", "/mcp/tools", &auth).0, 404);
}

#[test]
fn http_host_header_rules() {
    let h = harness(vec![]);
    let open = start_http(h.engine.clone(), "", &[]);
    let mut stream = TcpStream::connect(open.address).unwrap();
    stream
        .write_all(b"GET /api/sessions HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 403"), "unauthenticated daemon refuses foreign Host headers: {raw}");

    let secured = start_http(h.engine.clone(), "tok", &[]);
    let proxied = |origin: bool| {
        let mut stream = TcpStream::connect(secured.address).unwrap();
        let origin_header = if origin { "Origin: http://evil.example\r\n" } else { "" };
        stream
            .write_all(
                format!("GET /api/sessions HTTP/1.1\r\nHost: panel.example.test\r\nAuthorization: Bearer tok\r\n{origin_header}Connection: close\r\n\r\n").as_bytes(),
            )
            .unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        raw
    };
    assert!(proxied(false).starts_with("HTTP/1.1 200"), "authenticated reverse proxy requests are served");
    assert!(proxied(true).starts_with("HTTP/1.1 403"), "browser cross-origin requests are blocked");
}

#[test]
fn unix_health_exposes_poller_and_mcp_routes() {
    let h = harness(vec![]);
    let dir = TempDir::short("health");
    let path = dir.path.join("daemon.sock");
    let server = UnixServer::start(&path, h.engine.clone());
    let (status, body) = fornax::ipc::request(&path, "GET", "/health", None, Some(Duration::from_secs(5))).unwrap();
    assert_eq!(status, 200);
    assert!(serde_json::from_str::<Value>(&body).unwrap().get("poller").is_some());
    let (status, body) = fornax::ipc::request(&path, "GET", "/mcp/tools", None, Some(Duration::from_secs(5))).unwrap();
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap().as_array().unwrap().len(), 11);
    assert!(fornax::ipc::wake_daemon(&path));
    server.stop();
}

#[test]
fn database_adds_expiry_and_supersede_columns_to_an_existing_outbox() {
    let dir = TempDir::new("migrate-outbox");
    let db_path = dir.path.join("data").join("state.sqlite");
    std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "create table agent_notifications(id integer primary key autoincrement, created_at real not null, thread text not null,
                kind text not null, wait_id text, job_id text, message text not null, attempts integer not null default 0,
                next_attempt_at real, delivered_at real, delivery text, last_error text);
             insert into agent_notifications(created_at, thread, kind, job_id, message, next_attempt_at)
                values(10.0, 't-old', 'job_failed', 'job-old', '[fornax] #1 job_failed: legacy', 10.0);",
        )
        .unwrap();
    }
    for _ in 0..2 {
        let store = Store::open(&db_path).unwrap();
        let columns = store.table_columns("agent_notifications").unwrap();
        for column in ["expired_at", "superseded_by"] {
            assert!(columns.contains(&column.to_string()), "missing agent_notifications.{column}");
        }
        let rows = store.list_notifications().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].message, "[fornax] #1 job_failed: legacy");
        assert!(rows[0].expired_at.is_none());
        assert_eq!(rows[0].next_attempt_at, Some(10.0));
    }
}

#[test]
fn database_migrates_old_schema_idempotently_with_private_permissions() {
    let dir = TempDir::new("migrate");
    let db_path = dir.path.join("data").join("state.sqlite");
    std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "create table sessions(name text primary key, accelerator text, status text, details text, first_seen real, last_seen real,
                gpu_name text, gpu_util_pct real, vram_used_mb real, vram_total_mb real, temp_c real, power_w real,
                cpu_pct real, ram_used_mb real, ram_total_mb real, disk_free_gb real, top_procs_json text);
             create table jobs(job_id text primary key, name text not null, session_name text not null, command text not null,
                progress_path text, log_path text, proc_pattern text, done_marker text, launcher_pid int,
                missed_probes int not null default 0, auto_stop int not null default 0, stop_pending int not null default 0,
                status text not null, created_at real not null, updated_at real not null, finished_at real, step int,
                total_steps int, progress_pct real, epoch real, loss real, eval_loss real, lr real, eta_sec real,
                alerts_json text, last_line text, log_tail_json text);
             insert into jobs(job_id, name, session_name, command, auto_stop, status, created_at, updated_at, alerts_json, log_tail_json)
                values('job-old', 'legacy', 's1', 'python a.py', 1, 'running', 10.0, 10.0, '[\"cuda_oom\"]', '[]');
             insert into sessions(name, accelerator, status, first_seen, last_seen) values('s1', 'A100', 'running', 1.0, 2.0);",
        )
        .unwrap();
    }
    let store = Store::open(&db_path).unwrap();
    let job_columns = store.table_columns("jobs").unwrap();
    for column in [
        "auto_stop_grace_sec",
        "stop_after_ts",
        "warn_before_stop",
        "auto_stop_warned_at",
        "disable_idle_watchdog",
        "idle_since_ts",
        "last_progress_hash",
        "notify_thread",
        "notified_event",
        "notified_at",
        "diagnosis_json",
        "loss_history_json",
        "diverged_notified",
        "efficiency_json",
        "efficiency_notified",
    ] {
        assert!(job_columns.contains(&column.to_string()), "missing jobs.{column}");
    }
    let session_columns = store.table_columns("sessions").unwrap();
    assert!(session_columns.contains(&"auto_stop_after_ts".to_string()));
    assert!(session_columns.contains(&"auto_stop_reason".to_string()));
    for column in [
        "wait_id",
        "session_name",
        "tiers_json",
        "high_mem",
        "max_wait_sec",
        "poll_interval_sec",
        "status",
        "created_at",
        "deadline_at",
        "last_attempt_at",
        "attempts",
        "allocated_tier",
        "error",
        "notify_thread",
        "launch_json",
        "preflight_json",
    ] {
        assert!(store.table_columns("gpu_wait_queue").unwrap().contains(&column.to_string()), "missing gpu_wait_queue.{column}");
    }
    for column in [
        "id",
        "created_at",
        "thread",
        "kind",
        "wait_id",
        "job_id",
        "message",
        "attempts",
        "next_attempt_at",
        "delivered_at",
        "delivery",
        "last_error",
    ] {
        assert!(store.table_columns("agent_notifications").unwrap().contains(&column.to_string()), "missing agent_notifications.{column}");
    }
    for column in ["token", "request_hash", "created_at", "expires_at"] {
        assert!(store.table_columns("pending_confirmations").unwrap().contains(&column.to_string()));
    }
    let legacy = store.get_job("job-old").unwrap().unwrap();
    assert_eq!(legacy.auto_stop_grace_sec, 120);
    assert_eq!(legacy.alerts, vec!["cuda_oom".to_string()]);
    assert!(legacy.stop_after_ts.is_none());
    drop(store);

    let reopened = Store::open(&db_path).unwrap();
    assert_eq!(reopened.list_jobs("").unwrap().len(), 1);
    assert_eq!(reopened.get_session("s1").unwrap().unwrap().accelerator, "A100");
    assert_eq!(std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::metadata(db_path.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
}

#[test]
fn vm_probe_script_tracks_pid_and_regex_liveness_like_the_python_original() {
    let mut sleeper = Command::new("python3")
        .args(["-c", "import time; time.sleep(30)", "arachne_s2.sh", "run (1).sh"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("python3 available");
    let spec = |job_id: &str, pid: Option<i64>, pattern: &str| JobProbeSpec {
        job_id: job_id.to_string(),
        launcher_pid: pid,
        progress_path: String::new(),
        log_path: String::new(),
        proc_pattern: pattern.to_string(),
    };
    let script = build_vm_probe_script(&[
        spec("j-regex", None, "train_s2|arachne_s2"),
        spec("j-legacy-lit", None, "run (1).sh"),
        spec("j-trailing-pipe", Some(99_999_999), "definitely_absent_xyz_999|"),
        spec("j-pid", Some(i64::from(sleeper.id())), "not_started_yet"),
        spec("j-dead", Some(99_999_999), "definitely_absent_xyz_999"),
    ]);
    let output = Command::new("python3").args(["-c", &script]).output().expect("run probe");
    let _ = sleeper.kill();
    let _ = sleeper.wait();
    let probe = parse_vm_probe_output(&String::from_utf8_lossy(&output.stdout)).expect("probe output parses");
    assert_eq!(probe.jobs["j-regex"].pattern_alive, Some(true));
    assert_eq!(probe.jobs["j-regex"].proc_alive, Some(true));
    assert_eq!(probe.jobs["j-legacy-lit"].pattern_alive, Some(true));
    assert_eq!(probe.jobs["j-trailing-pipe"].pattern_alive, Some(false));
    assert_eq!(probe.jobs["j-trailing-pipe"].proc_alive, Some(false));
    assert_eq!(probe.jobs["j-pid"].wrapper_alive, Some(true));
    assert_eq!(probe.jobs["j-pid"].pattern_alive, Some(false));
    assert_eq!(probe.jobs["j-pid"].proc_alive, Some(true));
    assert_eq!(probe.jobs["j-dead"].wrapper_alive, Some(false));
    assert_eq!(probe.jobs["j-dead"].proc_alive, Some(false));
    assert!(std::path::Path::new(fornax::telemetry::HEARTBEAT_PATH).exists(), "probe touches the dead-man heartbeat");
    let _ = std::fs::remove_file(fornax::telemetry::HEARTBEAT_PATH);
}

#[test]
fn unix_socket_refuses_symlinks_regular_files_and_broad_permissions() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = TempDir::short("sock");
    let regular = dir.path.join("regular.sock");
    std::fs::write(&regular, "keep").unwrap();
    assert!(fornax::daemon::bind_unix_socket(&regular).is_err());
    assert_eq!(std::fs::read_to_string(&regular).unwrap(), "keep");

    let sock = dir.path.join("daemon.sock");
    let listener = fornax::daemon::bind_unix_socket(&sock).unwrap();
    assert!(fornax::ipc::is_private_socket(&sock));

    let link = dir.path.join("link.sock");
    symlink(&sock, &link).unwrap();
    assert!(!fornax::ipc::is_private_socket(&link));
    assert!(fornax::daemon::bind_unix_socket(&link).is_err());

    std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o660)).unwrap();
    assert!(!fornax::ipc::is_private_socket(&sock));
    drop(listener);
}
