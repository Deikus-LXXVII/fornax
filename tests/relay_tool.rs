mod common;

use common::*;
use fornax::config::Config;
use fornax::engine::Engine;
use fornax::errors::ToolError;
use fornax::relay_server::{start, RelayServerConfig, RunningRelay};
use fornax::store::Store;
use fornax::tools::{call_tool, tools_list};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;

const ADMIN_TOKEN: &str = "tool-test-admin-token";

const FAKE_RCLONE: &str = "#!/bin/bash\nargs=(\"$@\")\ncount=${#args[@]}\nmkdir -p \"${args[$((count-1))]}\"\ncp -R \"${args[$((count-2))]}\"/. \"${args[$((count-1))]}\"/\n";

struct Fixture {
    relay: RunningRelay,
    engine: Arc<Engine>,
    colab: Arc<FakeColab>,
    dir: TempDir,
    worker: SocketAddr,
}

fn fixture(sessions: Vec<fornax::colab::LiveSession>) -> Fixture {
    let dir = TempDir::new("relay-tool");
    let drive = dir.path.join("drive");
    std::fs::create_dir_all(drive.join("jobs/j1")).unwrap();
    std::fs::write(drive.join("jobs/j1/a.txt"), b"hello tool").unwrap();
    let rclone = dir.path.join("rclone");
    std::fs::write(&rclone, FAKE_RCLONE).unwrap();
    std::fs::set_permissions(&rclone, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut relay_config = RelayServerConfig::for_data_dir(dir.path.join("relay"));
    relay_config.worker_port = 0;
    relay_config.admin_port = 0;
    relay_config.admin_token = ADMIN_TOKEN.to_string();
    relay_config.min_free_gb = 0;
    relay_config.rclone_bin = rclone.to_string_lossy().into_owned();
    relay_config.rclone_remote = format!("{}/", drive.display());
    let relay = start(relay_config).unwrap();
    let worker = relay.worker_addrs[0];
    let mut config = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    config.relay_admin_url = format!("http://{}", relay.admin_addrs[0]);
    config.relay_public_url = format!("http://{worker}");
    config.relay_admin_token = ADMIN_TOKEN.to_string();
    let store = Arc::new(Store::open(&config.db_path()).unwrap());
    let colab = FakeColab::new(sessions);
    let t3_login = fornax::wake::MemoryT3LoginStore::new(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
    let engine = Arc::new(Engine::new(config, colab.clone(), store, t3_login, FakeThreadWaker::new()));
    Fixture { relay, engine, colab, dir, worker }
}

fn worker_get(worker: SocketAddr, path: &str, token: &str) -> u16 {
    let mut stream = TcpStream::connect(worker).unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n").as_bytes())
        .unwrap();
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    raw.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn token_from_vm_scripts(colab: &FakeColab) -> String {
    let scripts = colab.with(|state| state.launch_scripts.clone());
    let script = scripts.iter().find(|script| script.contains("frx_")).expect("a VM script carried the token");
    let start = script.find("frx_").unwrap();
    script[start..start + 52].to_string()
}

#[test]
fn tool_list_has_eleven_tools_and_relay_schema_is_strict() {
    let tools = tools_list();
    let names: Vec<&str> = tools.as_array().unwrap().iter().map(|tool| tool["name"].as_str().unwrap()).collect();
    assert_eq!(names.len(), 11);
    assert!(names.contains(&"fornax_relay"));
    let relay = tools.as_array().unwrap().iter().find(|tool| tool["name"] == "fornax_relay").unwrap();
    assert_eq!(
        relay["inputSchema"]["properties"]["action"]["enum"],
        json!(["health", "stage", "upload", "status", "sync_drive", "cleanup", "revoke", "helper"])
    );
    assert_eq!(relay["inputSchema"]["required"], json!(["action"]));
    assert_eq!(relay["inputSchema"]["additionalProperties"], json!(false));
    assert!(relay["inputSchema"]["properties"].get("reveal_token").is_none());
}

#[test]
fn stage_with_session_installs_helper_and_token_in_the_vm_without_returning_the_token() {
    let fixture = fixture(vec![live("vm-1", "T4")]);
    let result = call_tool(
        &fixture.engine,
        "fornax_relay",
        &json!({"action": "stage", "job_id": "j1", "session": "vm-1", "drive_sources": ["jobs/j1"], "ttl_sec": 600}),
    )
    .unwrap();
    assert_eq!(result["token_uploaded_to_vm"], json!(true));
    assert_eq!(result["staging_count"], 1);
    assert_eq!(result["manifest_preview"][0]["path"], "a.txt");
    assert!(result.get("token").is_none());
    assert!(!result.to_string().contains("frx_"), "token must stay out of the agent transcript: {result}");
    assert_eq!(result["vm_files"], json!(["/content/fornax_transfer.py", "/dev/shm/.fornax_relay.json"]));

    let scripts = fixture.colab.with(|state| state.launch_scripts.clone());
    assert_eq!(scripts.len(), 1);
    let script = &scripts[0];
    assert!(script.contains("def download_file"), "helper source is shipped");
    assert!(script.contains("/dev/shm/.fornax_relay.json") && script.contains("0o600"));
    assert!(script.contains(&format!("http://{}", fixture.worker)));
    let token = token_from_vm_scripts(&fixture.colab);
    assert_eq!(worker_get(fixture.worker, "/v1/jobs/j1/manifest", &token), 200);
    fixture.relay.shutdown();
}

#[test]
fn stage_without_session_withholds_the_token_and_cli_style_reveal_is_internal_only() {
    let fixture = fixture(vec![]);
    let result = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "stage", "job_id": "j1", "drive_sources": ["jobs/j1"]})).unwrap();
    assert_eq!(result["token_withheld"], json!(true));
    assert_eq!(result["token_uploaded_to_vm"], json!(false));
    assert!(!result.to_string().contains("frx_"));
    assert_eq!(fixture.colab.with(|state| state.exec_calls), 0);

    let hidden = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "stage", "job_id": "j1", "reveal_token": true}));
    assert!(matches!(hidden, Err(ToolError::Validation(error)) if error.code == "unknown_parameter"));

    let mut arguments = serde_json::Map::new();
    arguments.insert("action".to_string(), json!("stage"));
    arguments.insert("job_id".to_string(), json!("j1"));
    arguments.insert("reveal_token".to_string(), json!(true));
    let revealed = fornax::relay_client::run_action(&fixture.engine.cfg, fixture.colab.as_ref(), &arguments).unwrap();
    let token = revealed["token"].as_str().unwrap();
    assert_eq!(worker_get(fixture.worker, "/v1/jobs/j1/manifest", token), 200);
    fixture.relay.shutdown();
}

#[test]
fn stage_validates_session_and_revokes_the_token_when_vm_install_fails() {
    let fixture = fixture(vec![live("vm-1", "T4")]);
    let unknown = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "stage", "job_id": "j1", "session": "ghost"}));
    assert!(matches!(unknown, Err(ToolError::Validation(error)) if error.code == "session_not_found"));
    let status = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "status", "job_id": "j1"}));
    assert!(status.is_err(), "no job may be created for an unknown session");

    fixture.colab.with(|state| state.exec_ok = false);
    let failed = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "stage", "job_id": "j1", "session": "vm-1", "drive_sources": ["jobs/j1"]}));
    let message = match failed {
        Err(ToolError::Runtime(message)) => message,
        other => panic!("expected runtime error, got {other:?}"),
    };
    assert!(!message.contains("frx_"));
    let token = token_from_vm_scripts(&fixture.colab);
    assert_eq!(worker_get(fixture.worker, "/v1/jobs/j1/manifest", &token), 401, "token revoked after failed install");
    fixture.relay.shutdown();
}

#[test]
fn upload_status_sync_cleanup_and_revoke_actions_round_trip() {
    let fixture = fixture(vec![live("vm-1", "T4")]);
    let local = fixture.dir.path.join("train.py");
    std::fs::write(&local, b"print('train')").unwrap();

    let uploaded = call_tool(
        &fixture.engine,
        "fornax_relay",
        &json!({"action": "upload", "job_id": "j2", "local_files": [{"local_path": local.to_str().unwrap(), "remote_path": "code/train.py"}]}),
    )
    .unwrap();
    assert_eq!(uploaded["uploaded"][0]["remote_path"], "code/train.py");
    assert_eq!(std::fs::read(fixture.dir.path.join("relay/jobs/j2/staging/code/train.py")).unwrap(), b"print('train')");

    for bad in [
        json!({"action": "upload", "job_id": "j2"}),
        json!({"action": "upload", "job_id": "j2", "local_files": []}),
        json!({"action": "upload", "job_id": "j2", "local_files": [{"local_path": local.to_str().unwrap(), "remote_path": "../x"}]}),
        json!({"action": "upload", "job_id": "bad id", "local_files": []}),
        json!({"action": "sync_drive", "job_id": "j2"}),
        json!({"action": "stage"}),
        json!({"action": "nope"}),
        json!({"action": "stage", "job_id": "j2", "ttl_sec": 5}),
    ] {
        assert!(matches!(call_tool(&fixture.engine, "fornax_relay", &bad), Err(ToolError::Validation(_))), "{bad}");
    }
    let directory = call_tool(
        &fixture.engine,
        "fornax_relay",
        &json!({"action": "upload", "job_id": "j2", "local_files": [{"local_path": fixture.dir.path.to_str().unwrap(), "remote_path": "d"}]}),
    );
    assert!(matches!(directory, Err(ToolError::Runtime(_))));

    let status = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "status", "job_id": "j2"})).unwrap();
    assert_eq!(status["staging_count"], 1);
    assert_eq!(status["total_staging_bytes"], 14);

    let health = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "health"})).unwrap();
    assert_eq!(health["status"], "ok");

    let helper = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "helper"})).unwrap();
    assert_eq!(helper["filename"], "fornax_transfer.py");
    assert!(helper["source"].as_str().unwrap().contains("def pull"));
    let installed = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "helper", "session": "vm-1"})).unwrap();
    assert_eq!(installed["installed"], "/content/fornax_transfer.py");
    assert!(!fixture.colab.with(|state| state.launch_scripts.last().cloned().unwrap()).contains("frx_"));

    let revoked = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "revoke", "job_id": "j1"}));
    assert!(matches!(revoked, Err(ToolError::Runtime(message)) if message.contains("404")));

    let staged = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "stage", "job_id": "j1", "session": "vm-1", "drive_sources": ["jobs/j1"]})).unwrap();
    assert_eq!(staged["token_uploaded_to_vm"], json!(true));
    let token = token_from_vm_scripts(&fixture.colab);
    assert_eq!(worker_get(fixture.worker, "/v1/jobs/j1/staging/a.txt", &token), 200);
    let revoked: Value = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "revoke", "job_id": "j1"})).unwrap();
    assert_eq!(revoked["revoked"], json!(true));
    assert_eq!(worker_get(fixture.worker, "/v1/jobs/j1/staging/a.txt", &token), 401);

    let cleaned = call_tool(&fixture.engine, "fornax_relay", &json!({"action": "cleanup", "job_id": "j2"})).unwrap();
    assert_eq!(cleaned["deleted"], json!(true));
    assert!(!fixture.dir.path.join("relay/jobs/j2").exists());
    fixture.relay.shutdown();
}

#[test]
fn relay_admin_url_guard_refuses_plain_http_to_public_hosts_before_any_request() {
    let fixture = fixture(vec![]);
    let mut config = fixture.engine.cfg.clone();
    config.relay_admin_url = "http://relay.example.test:8769".to_string();
    let arguments = json!({"action": "health"});
    let refused = fornax::relay_client::run_action(&config, fixture.colab.as_ref(), arguments.as_object().unwrap());
    let message = match refused {
        Err(ToolError::Runtime(message)) => message,
        other => panic!("expected refusal, got {other:?}"),
    };
    assert!(message.contains("refusing plain http"), "{message}");
    config.relay_admin_url = String::new();
    let unset = fornax::relay_client::run_action(&config, fixture.colab.as_ref(), arguments.as_object().unwrap());
    assert!(matches!(unset, Err(ToolError::Runtime(message)) if message.contains("FORNAX_RELAY_ADMIN_URL")));
    fixture.relay.shutdown();
}

#[test]
fn admin_client_does_not_follow_redirects_with_its_authorization_header() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let trap = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let trap_address = trap.local_addr().unwrap();
    trap.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 2048];
        let _ = stream.read(&mut buffer);
        let response = format!("HTTP/1.1 302 Found\r\nLocation: http://{trap_address}/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let _ = stream.write_all(response.as_bytes());
    });
    let client = fornax::relay_client::RelayClient::new(&format!("http://{address}"), ADMIN_TOKEN).unwrap();
    let error = client.health().unwrap_err();
    assert!(error.contains("302"), "{error}");
    server.join().unwrap();
    assert!(trap.accept().is_err(), "the redirect target must never be contacted");
}
