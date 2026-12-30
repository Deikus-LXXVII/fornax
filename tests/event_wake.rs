mod common;

use common::*;
use fornax::colab::{CreateOutcome, Refusal};
use fornax::waiter::{attempt_tier, AttemptContext, TierAttempt};
use std::time::Instant;

fn capacity_notes(h: &Harness) -> Vec<String> {
    let conn = rusqlite::Connection::open(h.dir.path.join("data").join("state.sqlite")).unwrap();
    let mut statement = conn.prepare("select note from capacity_events order by id").unwrap();
    statement
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

#[test]
fn refusal_note_is_scrubbed_and_truncated_to_1000_chars() {
    let h = harness(vec![]);
    let long_body = format!("token=secret_value_12345\n{}", "r".repeat(1400));
    h.colab.with(|state| {
        state.create_seq.push_back(CreateOutcome {
            ok: false,
            returncode: 1,
            capacity_limited: false,
            output: "Precondition Failed".to_string(),
            refusal: Some(Refusal { status: 412, body: long_body }),
            ..CreateOutcome::success("", "")
        });
    });
    let context = AttemptContext {
        colab: h.colab.as_ref(),
        store: h.engine.store.as_ref(),
        session: "s-refused",
        sessions_before: &fornax::colab::Colab::list_sessions(h.colab.as_ref()),
        high_mem: false,
        base_elapsed_sec: 0.0,
        started: Instant::now(),
    };
    let mut attempts = Vec::new();
    let result = attempt_tier(&context, "G4", 1, &mut attempts).unwrap();
    assert!(matches!(result, TierAttempt::Settled(_)), "{result:?}");
    let notes = capacity_notes(&h);
    assert_eq!(notes.len(), 1);
    let note = &notes[0];
    assert!(!note.contains("secret_value_12345"), "{note}");
    assert!(note.contains("[REDACTED]"), "{note}");
    let (_, refusal_part) = note.split_once("; refusal=").expect("refusal suffix present");
    assert!(!refusal_part.contains('\n'), "{refusal_part}");
    assert_eq!(refusal_part.chars().count(), 1000);
}

use fornax::config::Config;
use fornax::daemon::bind_unix_socket;
use fornax::engine::Engine;
use fornax::errors::ToolError;
use fornax::http::{parse_query, read_request};
use fornax::mcp::{handle_request, SocketBackend};
use fornax::relay_client::RelayClient;
use fornax::relay_server::{start as start_relay, RelayServerConfig};
use fornax::server::{serve_connection, Origin, ServerContext};
use fornax::events::EventKind;
use fornax::store::Store;
use fornax::tools::{call_tool, call_tool_for_thread};
use fornax::wake::{
    pkce_challenge, run_t3_login_with, Delivery, MemoryT3LoginStore, NotifyThread, T3Login,
    T3LoginStore, T3McpWaker, ThreadWaker, WakeError,
};
use serde_json::{json, Value};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: std::collections::HashMap<String, String>,
    body: String,
}

struct StubHttpServer {
    origin: String,
    addr: std::net::SocketAddr,
    stop: Arc<std::sync::atomic::AtomicBool>,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    join: Option<thread::JoinHandle<()>>,
}

impl StubHttpServer {
    fn start(
        expected_requests: usize,
        handler: impl Fn(&RecordedRequest, usize) -> (u16, &'static str, Vec<(&'static str, String)>, String)
            + Send
            + Sync
            + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_flag = stop.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let join = thread::spawn(move || {
            for index in 0..expected_requests {
                if stop_flag.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_flag.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let request = read_request(&mut stream).unwrap();
                let item = RecordedRequest {
                    method: request.method.clone(),
                    path: request.path.clone(),
                    headers: request.headers.clone(),
                    body: String::from_utf8_lossy(&request.body).into_owned(),
                };
                let (code, content_type, extra_headers, body) = handler(&item, index);
                recorded.lock().unwrap().push(item);
                let mut head = format!(
                    "HTTP/1.1 {code} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    fornax::http::status_text(code),
                    body.len()
                );
                for (name, value) in extra_headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                head.push_str("\r\n");
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        });
        StubHttpServer {
            origin: format!("http://{addr}"),
            addr,
            stop,
            requests,
            join: Some(join),
        }
    }

    fn finish(mut self) -> Vec<RecordedRequest> {
        if let Some(join) = self.join.take() {
            join.join().unwrap();
        }
        let recorded = self.requests.lock().unwrap().clone();
        recorded
    }
}

impl Drop for StubHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
            let _ = join.join();
        }
    }
}

fn read_http_response(stream: &mut TcpStream) -> (u16, String) {
    use std::io::Read;
    let mut buffer = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos;
        }
        assert!(buffer.len() <= fornax::http::MAX_HEADER_BYTES, "response headers exceeded limit");
        let read = stream.read(&mut chunk).expect("read response header");
        assert!(read > 0, "connection closed before response headers completed");
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .expect("parse HTTP status");
    let content_length = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .expect("response must include Content-Length");
    assert!(content_length <= fornax::http::MAX_BODY_BYTES, "response body exceeded limit");
    let mut body = buffer[header_end + 4..].to_vec();
    while body.len() < content_length {
        let read = stream.read(&mut chunk).expect("read response body");
        assert!(read > 0, "connection closed before Content-Length body completed");
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    (status, String::from_utf8_lossy(&body).into_owned())
}

fn spawn_loopback_callback(url: &str, code: &'static str, state_override: Option<&'static str>) -> thread::JoinHandle<u16> {
    let (_, query_str) = url.split_once('?').unwrap();
    let query = parse_query(query_str);
    let redirect_uri = query.get("redirect_uri").unwrap().clone();
    let state = state_override
        .map(str::to_string)
        .unwrap_or_else(|| query.get("state").unwrap().clone());
    thread::spawn(move || {
        let rest = redirect_uri.strip_prefix("http://").unwrap();
        let (authority, path) = rest.split_once('/').unwrap();
        let addr: std::net::SocketAddr = authority.parse().unwrap();
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        let request = format!(
            "GET /{path}?code={code}&state={state} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).unwrap();
        stream.flush().unwrap();
        read_http_response(&mut stream).0
    })
}

#[test]
fn t3_oauth_pkce_flow_discovers_registers_checks_state_and_exchanges_token() {
    let expected_token = format!("stub-oauth-{}", fornax::util::random_hex(12));
    let token_for_server = expected_token.clone();
    let origin_slot = Arc::new(Mutex::new(String::new()));
    let origin_reader = origin_slot.clone();
    let stub = StubHttpServer::start(3, move |req, _index| {
        let origin = origin_reader.lock().unwrap().clone();
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/.well-known/oauth-authorization-server") => (
                200,
                "application/json",
                vec![],
                json!({
                    "registration_endpoint": format!("{origin}/oauth/mcp/register"),
                    "authorization_endpoint": format!("{origin}/oauth/mcp/authorize"),
                    "token_endpoint": format!("{origin}/oauth/mcp/token"),
                })
                .to_string(),
            ),
            ("POST", "/oauth/mcp/register") => {
                let body: Value = serde_json::from_str(&req.body).unwrap();
                assert_eq!(body["token_endpoint_auth_method"], "none");
                assert_eq!(body["grant_types"], json!(["authorization_code"]));
                (201, "application/json", vec![], json!({"client_id": "fornax-pub-1"}).to_string())
            }
            ("POST", "/oauth/mcp/token") => (
                200,
                "application/json",
                vec![],
                json!({
                    "access_token": token_for_server,
                    "expires_in": 2_592_000,
                    "scope": "orchestration:read orchestration:operate",
                })
                .to_string(),
            ),
            other => panic!("unexpected stub request: {other:?}"),
        }
    });
    *origin_slot.lock().unwrap() = stub.origin.clone();

    let store = MemoryT3LoginStore::new(None);
    let captured_auth_url = Arc::new(Mutex::new(String::new()));
    let auth_url_slot = captured_auth_url.clone();
    let callback_handle = Arc::new(Mutex::new(None));
    let callback_slot = callback_handle.clone();
    let outcome = run_t3_login_with(&stub.origin, store.as_ref(), Duration::from_secs(5), 1000.0, &|url| {
        *auth_url_slot.lock().unwrap() = url.to_string();
        *callback_slot.lock().unwrap() = Some(spawn_loopback_callback(url, "code-123", None));
        Ok(())
    })
    .unwrap();
    assert_eq!(callback_handle.lock().unwrap().take().unwrap().join().unwrap(), 200);

    assert_eq!(outcome.expires_at, 1000.0 + 2_592_000.0);
    assert_eq!(outcome.scope, "orchestration:read orchestration:operate");
    let saved = store.load().unwrap();
    assert_eq!(saved.origin, stub.origin);
    assert_eq!(saved.client_id, "fornax-pub-1");
    assert_eq!(saved.access_token, expected_token);

    let auth_url = captured_auth_url.lock().unwrap().clone();
    let query = parse_query(auth_url.split_once('?').unwrap().1);
    assert_eq!(query["code_challenge_method"], "S256");
    assert_eq!(query["resource"], format!("{}/mcp", stub.origin));
    assert_eq!(query["scope"], "orchestration:read orchestration:operate");

    let requests = stub.finish();
    let form = parse_query(&requests[2].body);
    assert_eq!(form["grant_type"], "authorization_code");
    assert_eq!(form["code"], "code-123");
    assert_eq!(form["client_id"], "fornax-pub-1");
    assert_eq!(form["resource"], format!("{}/mcp", saved.origin));
    assert_eq!(pkce_challenge(&form["code_verifier"]), query["code_challenge"]);
}

#[test]
fn t3_oauth_rejects_mismatched_state_without_exchanging_token() {
    let origin_slot = Arc::new(Mutex::new(String::new()));
    let origin_reader = origin_slot.clone();
    let stub = StubHttpServer::start(2, move |req, _| {
        let origin = origin_reader.lock().unwrap().clone();
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/.well-known/oauth-authorization-server") => (
                200,
                "application/json",
                vec![],
                json!({
                    "registration_endpoint": format!("{origin}/oauth/mcp/register"),
                    "authorization_endpoint": format!("{origin}/oauth/mcp/authorize"),
                    "token_endpoint": format!("{origin}/oauth/mcp/token"),
                })
                .to_string(),
            ),
            ("POST", "/oauth/mcp/register") => {
                (200, "application/json", vec![], json!({"client_id": "c-1"}).to_string())
            }
            other => panic!("token endpoint must never be called on bad state: {other:?}"),
        }
    });
    *origin_slot.lock().unwrap() = stub.origin.clone();

    let store = MemoryT3LoginStore::new(None);
    let callback_handle = Arc::new(Mutex::new(None));
    let callback_slot = callback_handle.clone();
    let error = run_t3_login_with(&stub.origin, store.as_ref(), Duration::from_millis(200), 1000.0, &|url| {
        *callback_slot.lock().unwrap() = Some(spawn_loopback_callback(url, "code-123", Some("wrong-state")));
        Ok(())
    })
    .unwrap_err();
    assert_eq!(callback_handle.lock().unwrap().take().unwrap().join().unwrap(), 400);
    assert!(error.contains("timed out"), "{error}");
    assert!(store.load().is_none());
    let _ = stub.finish();
}

fn spawn_raw_callback(redirect_uri: &str, query: &str) -> thread::JoinHandle<(u16, String)> {
    let owned_redirect = redirect_uri.to_string();
    let owned_query = query.to_string();
    thread::spawn(move || {
        let rest = owned_redirect.strip_prefix("http://").unwrap();
        let (authority, path) = rest.split_once('/').unwrap();
        let addr: std::net::SocketAddr = authority.parse().unwrap();
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        let request = format!(
            "GET /{path}?{owned_query} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).unwrap();
        stream.flush().unwrap();
        read_http_response(&mut stream)
    })
}

struct FailingSaveStore;

impl T3LoginStore for FailingSaveStore {
    fn load(&self) -> Option<T3Login> {
        None
    }

    fn save(&self, _login: &T3Login) -> Result<(), String> {
        Err("keychain locked".to_string())
    }
}

#[test]
fn t3_oauth_ignores_wrong_state_error_and_waits_for_valid_callback() {
    let origin_slot = Arc::new(Mutex::new(String::new()));
    let origin_reader = origin_slot.clone();
    let stub = StubHttpServer::start(3, move |req, _| {
        let origin = origin_reader.lock().unwrap().clone();
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/.well-known/oauth-authorization-server") => (
                200,
                "application/json",
                vec![],
                json!({
                    "registration_endpoint": format!("{origin}/oauth/mcp/register"),
                    "authorization_endpoint": format!("{origin}/oauth/mcp/authorize"),
                    "token_endpoint": format!("{origin}/oauth/mcp/token"),
                })
                .to_string(),
            ),
            ("POST", "/oauth/mcp/register") => {
                (200, "application/json", vec![], json!({"client_id": "c-1"}).to_string())
            }
            ("POST", "/oauth/mcp/token") => (
                200,
                "application/json",
                vec![],
                json!({
                    "access_token": "tok-after-forged",
                    "expires_in": 3600,
                })
                .to_string(),
            ),
            other => panic!("unexpected stub request: {other:?}"),
        }
    });
    *origin_slot.lock().unwrap() = stub.origin.clone();

    let store = MemoryT3LoginStore::new(None);
    let callback_handle = Arc::new(Mutex::new(None));
    let handle_slot = callback_handle.clone();
    let outcome = run_t3_login_with(&stub.origin, store.as_ref(), Duration::from_secs(5), 1000.0, &|url| {
        let query = parse_query(url.split_once('?').unwrap().1);
        let redirect_uri = query["redirect_uri"].clone();
        let valid_state = query["state"].clone();
        *handle_slot.lock().unwrap() = Some(thread::spawn(move || {
            let forged_status = spawn_raw_callback(&redirect_uri, "error=access_denied&state=wrong-state")
                .join()
                .unwrap()
                .0;
            let valid = spawn_raw_callback(&redirect_uri, &format!("code=real-code&state={valid_state}"))
                .join()
                .unwrap();
            (forged_status, valid)
        }));
        Ok(())
    })
    .unwrap();
    let (forged_status, (valid_status, valid_body)) = callback_handle.lock().unwrap().take().unwrap().join().unwrap();
    assert_eq!(forged_status, 400);
    assert_eq!(valid_status, 200);
    assert!(valid_body.contains("login complete"), "{valid_body}");
    assert_eq!(outcome.scope, "scope not reported");
    let _ = stub.finish();
}

#[test]
fn t3_oauth_shows_failure_page_on_exchange_or_save_error_and_rejects_cross_origin_metadata() {
    let make_discovery = |origin: &str, token_origin: &str| {
        json!({
            "registration_endpoint": format!("{origin}/oauth/mcp/register"),
            "authorization_endpoint": format!("{origin}/oauth/mcp/authorize"),
            "token_endpoint": format!("{token_origin}/oauth/mcp/token"),
        })
        .to_string()
    };

    let cross_origin_slot = Arc::new(Mutex::new(String::new()));
    let cross_reader = cross_origin_slot.clone();
    let cross_stub = StubHttpServer::start(1, move |req, _| {
        assert_eq!(req.path, "/.well-known/oauth-authorization-server");
        let origin = cross_reader.lock().unwrap().clone();
        (200, "application/json", vec![], make_discovery(&origin, "https://evil.example.test"))
    });
    *cross_origin_slot.lock().unwrap() = cross_stub.origin.clone();
    let browser_opened = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let browser_flag = browser_opened.clone();
    let cross_err = run_t3_login_with(
        &cross_stub.origin,
        MemoryT3LoginStore::new(None).as_ref(),
        Duration::from_secs(5),
        1000.0,
        &|_| {
            browser_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap_err();
    assert!(cross_err.contains("origin"), "{cross_err}");
    assert!(!browser_opened.load(std::sync::atomic::Ordering::SeqCst));
    let _ = cross_stub.finish();

    let exchange_origin_slot = Arc::new(Mutex::new(String::new()));
    let exchange_reader = exchange_origin_slot.clone();
    let exchange_stub = StubHttpServer::start(3, move |req, _| {
        let origin = exchange_reader.lock().unwrap().clone();
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/.well-known/oauth-authorization-server") => {
                (200, "application/json", vec![], make_discovery(&origin, &origin))
            }
            ("POST", "/oauth/mcp/register") => {
                (200, "application/json", vec![], json!({"client_id": "c-1"}).to_string())
            }
            ("POST", "/oauth/mcp/token") => (500, "application/json", vec![], json!({"error": "boom"}).to_string()),
            other => panic!("unexpected stub request: {other:?}"),
        }
    });
    *exchange_origin_slot.lock().unwrap() = exchange_stub.origin.clone();
    let handle_slot = Arc::new(Mutex::new(None));
    let handle_writer = handle_slot.clone();
    let exchange_err = run_t3_login_with(
        &exchange_stub.origin,
        MemoryT3LoginStore::new(None).as_ref(),
        Duration::from_secs(5),
        1000.0,
        &|url| {
            let query = parse_query(url.split_once('?').unwrap().1);
            *handle_writer.lock().unwrap() = Some(spawn_raw_callback(
                &query["redirect_uri"],
                &format!("code=abc&state={}", query["state"]),
            ));
            Ok(())
        },
    )
    .unwrap_err();
    assert!(exchange_err.contains("token exchange"), "{exchange_err}");
    let (status, body) = handle_slot.lock().unwrap().take().unwrap().join().unwrap();
    assert_eq!(status, 502);
    assert!(body.contains("login failed"), "{body}");
    let _ = exchange_stub.finish();

    let save_origin_slot = Arc::new(Mutex::new(String::new()));
    let save_reader = save_origin_slot.clone();
    let save_stub = StubHttpServer::start(3, move |req, _| {
        let origin = save_reader.lock().unwrap().clone();
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/.well-known/oauth-authorization-server") => {
                (200, "application/json", vec![], make_discovery(&origin, &origin))
            }
            ("POST", "/oauth/mcp/register") => {
                (200, "application/json", vec![], json!({"client_id": "c-1"}).to_string())
            }
            ("POST", "/oauth/mcp/token") => (
                200,
                "application/json",
                vec![],
                json!({"access_token": "tok-save-fail", "expires_in": 3600}).to_string(),
            ),
            other => panic!("unexpected stub request: {other:?}"),
        }
    });
    *save_origin_slot.lock().unwrap() = save_stub.origin.clone();
    let save_handle_slot = Arc::new(Mutex::new(None));
    let save_handle_writer = save_handle_slot.clone();
    let save_err = run_t3_login_with(
        &save_stub.origin,
        &FailingSaveStore,
        Duration::from_secs(5),
        1000.0,
        &|url| {
            let query = parse_query(url.split_once('?').unwrap().1);
            *save_handle_writer.lock().unwrap() = Some(spawn_raw_callback(
                &query["redirect_uri"],
                &format!("code=abc&state={}", query["state"]),
            ));
            Ok(())
        },
    )
    .unwrap_err();
    assert!(save_err.contains("keychain locked"), "{save_err}");
    let (status, body) = save_handle_slot.lock().unwrap().take().unwrap().join().unwrap();
    assert_eq!(status, 502);
    assert!(body.contains("login failed"), "{body}");
    let _ = save_stub.finish();
}

#[test]
fn t3_mcp_waker_handles_json_sse_401_escalation_and_login_states() {
    let thread = NotifyThread::parse("thread-abc").unwrap();

    let missing_store = MemoryT3LoginStore::new(None);
    let missing_waker = T3McpWaker::with_clock(missing_store, Arc::new(|| 100.0));
    assert_eq!(missing_waker.wake(&thread, "hi"), Err(WakeError::LoginMissing));

    let expired_token = format!("stub-exp-{}", fornax::util::random_hex(8));
    let expired_store = MemoryT3LoginStore::new(Some(T3Login {
        origin: "http://127.0.0.1:9".to_string(),
        client_id: "c1".to_string(),
        access_token: expired_token,
        expires_at: 100.0,
    }));
    let expired_waker = T3McpWaker::with_clock(expired_store, Arc::new(|| 100.0));
    assert_eq!(expired_waker.wake(&thread, "hi"), Err(WakeError::LoginExpired));

    let ok_token = format!("stub-ok-{}", fornax::util::random_hex(8));
    let stub = StubHttpServer::start(3, |_req, index| match index {
        0 => (
            200,
            "application/json",
            vec![("mcp-session-id", "sess-42".to_string())],
            json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-06-18"}}).to_string(),
        ),
        1 => (202, "application/json", vec![], String::new()),
        _ => (
            200,
            "text/event-stream",
            vec![],
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"delivery\\\":\\\"steered\\\"}\"}]}}\n\n"
                .to_string(),
        ),
    });
    let store = MemoryT3LoginStore::new(Some(T3Login {
        origin: stub.origin.clone(),
        client_id: "c1".to_string(),
        access_token: ok_token.clone(),
        expires_at: 9999.0,
    }));
    let waker = T3McpWaker::with_clock(store.clone(), Arc::new(|| 100.0));
    assert_eq!(waker.wake(&thread, "hello sse"), Ok(Delivery::Steered));
    let requests = stub.finish();
    assert_eq!(requests[0].headers["authorization"], format!("Bearer {ok_token}"));
    assert_eq!(requests[0].headers["mcp-protocol-version"], "2025-06-18");
    assert!(requests[0].headers["accept"].contains("text/event-stream"));
    assert_eq!(requests[2].headers["mcp-session-id"], "sess-42");
    let call_body: Value = serde_json::from_str(&requests[2].body).unwrap();
    assert_eq!(call_body["params"]["name"], "t3_thread_send");
    assert_eq!(call_body["params"]["arguments"]["threadId"], "thread-abc");
    assert_eq!(call_body["params"]["arguments"]["message"], "hello sse");
    assert_eq!(call_body["params"]["arguments"]["mode"], "auto");

    let unauth_stub = StubHttpServer::start(1, |_, _| {
        (401, "application/json", vec![], json!({"error": "unauthorized"}).to_string())
    });
    store.set(Some(T3Login {
        origin: unauth_stub.origin.clone(),
        client_id: "c1".to_string(),
        access_token: ok_token.clone(),
        expires_at: 9999.0,
    }));
    assert_eq!(
        waker.wake(&thread, "hi"),
        Err(WakeError::Unauthorized { login_fingerprint: store.load().unwrap().fingerprint() })
    );
    let _ = unauth_stub.finish();

    let denied_stub = StubHttpServer::start(3, |_, index| match index {
        0 => (
            200,
            "application/json",
            vec![("mcp-session-id", "sess-99".to_string())],
            json!({"jsonrpc": "2.0", "id": 1, "result": {}}).to_string(),
        ),
        1 => (202, "application/json", vec![], String::new()),
        _ => (
            200,
            "application/json",
            vec![],
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "result": {
                    "isError": true,
                    "content": [{"type": "text", "text": "{\"code\":\"runtime_mode_escalation_denied\",\"message\":\"need full-access\"}"}],
                },
            })
            .to_string(),
        ),
    });
    store.set(Some(T3Login {
        origin: denied_stub.origin.clone(),
        client_id: "c1".to_string(),
        access_token: ok_token,
        expires_at: 9999.0,
    }));
    assert_eq!(
        waker.wake(&thread, "hi"),
        Err(WakeError::ToolFailed("runtime_mode_escalation_denied".to_string(), "need full-access".to_string()))
    );
    let _ = denied_stub.finish();
}

fn enqueue_outbox_row(
    h: &Harness,
    kind: EventKind,
    wait_id: Option<&str>,
    job_id: Option<&str>,
    now: f64,
) -> fornax::store::NotificationRow {
    let payload = json!({"event": kind.name(), "wait_id": wait_id, "job_id": job_id});
    h.engine
        .store
        .enqueue_event_notification(TEST_THREAD_ID, kind, wait_id, job_id, &payload, now, now)
        .unwrap()
}

#[test]
fn outbox_delivers_oldest_first_retries_with_backoff_and_gives_up() {
    let h = harness(vec![]);
    let first = enqueue_outbox_row(&h, EventKind::GpuAllocated, Some("w1"), None, 100.0);
    let second = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("j1"), 100.0);
    assert!(first.message.starts_with(&format!("[fornax] #{} gpu_allocated:", first.id)), "{}", first.message);
    assert!(second.message.starts_with(&format!("[fornax] #{} job_completed:", second.id)), "{}", second.message);

    h.waker.push_outcome(Ok(Delivery::Started));
    h.waker.push_outcome(Ok(Delivery::Queued));
    let done = h.engine.deliver_due_notifications(100.0).unwrap();
    assert_eq!(done.delivered, 2);
    let calls = h.waker.calls();
    assert_eq!(calls[0].message, first.message);
    assert_eq!(calls[1].message, second.message);
    let rows = h.engine.store.list_notifications().unwrap();
    assert_eq!(rows.iter().find(|row| row.id == first.id).unwrap().delivery.as_deref(), Some("started"));
    assert_eq!(rows.iter().find(|row| row.id == second.id).unwrap().delivery.as_deref(), Some("queued"));

    let retry_row = enqueue_outbox_row(&h, EventKind::JobFailed, None, Some("j2"), 200.0);
    h.waker.set_default(Err(WakeError::Unreachable("down".to_string())));

    assert_eq!(h.engine.deliver_due_notifications(200.0).unwrap().failed, 1);
    let after_1 = h.engine.store.list_notifications().unwrap().into_iter().find(|r| r.id == retry_row.id).unwrap();
    assert_eq!(after_1.attempts, 1);
    assert_eq!(after_1.next_attempt_at, Some(230.0));

    assert_eq!(h.engine.deliver_due_notifications(229.0).unwrap().failed, 0);
    assert_eq!(h.engine.deliver_due_notifications(230.0).unwrap().failed, 1);
    let after_2 = h.engine.store.list_notifications().unwrap().into_iter().find(|r| r.id == retry_row.id).unwrap();
    assert_eq!(after_2.attempts, 2);
    assert_eq!(after_2.next_attempt_at, Some(350.0));

    assert_eq!(h.engine.deliver_due_notifications(350.0).unwrap().failed, 1);
    let after_3 = h.engine.store.list_notifications().unwrap().into_iter().find(|r| r.id == retry_row.id).unwrap();
    assert_eq!(after_3.attempts, 3);
    assert_eq!(after_3.next_attempt_at, Some(950.0));

    assert_eq!(h.engine.deliver_due_notifications(950.0).unwrap().failed, 1);
    let given_up = h.engine.store.list_notifications().unwrap().into_iter().find(|r| r.id == retry_row.id).unwrap();
    assert_eq!(given_up.attempts, 4);
    assert_eq!(given_up.next_attempt_at, None);
    assert!(given_up.delivered_at.is_none());
    assert!(given_up.last_error.as_deref().unwrap().contains("unreachable"));
    assert_eq!(h.engine.deliver_due_notifications(5000.0).unwrap().failed, 0);
}

#[test]
fn no_thread_inserts_no_outbox_row_and_overview_reports_t3_login_state() {
    let h = harness(vec![live("s1", "A100")]);
    let launched = h
        .engine
        .launch_job(fornax::engine::LaunchArgs {
            session: "s1".to_string(),
            name: "quiet".to_string(),
            command: "python q.py".to_string(),
            auto_stop: true,
            notify_thread: None,
            ..Default::default()
        })
        .unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let created = launched["job"]["created_at"].as_f64().unwrap();
    set_single_job_probe(
        &h,
        "s1",
        gpu_probe(90.0, 50_000.0, 81_920.0, 20.0, json!({})),
        &job_id,
        job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")]),
    );
    h.engine.poll_at(created + 10.0).unwrap();
    assert!(h.engine.store.list_notifications().unwrap().is_empty());
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().stop_after_ts, Some(created + 130.0));

    let now = fornax::util::now_ts();
    h.t3_login.set(None);
    let missing = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(missing["t3_login"], "missing");
    assert!(missing["attention"].as_array().unwrap().iter().any(|item| item["why"] == "t3_login_missing"));

    h.t3_login.set(Some(valid_test_login(now, -1.0)));
    let expired = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(expired["t3_login"], "expired");
    assert!(expired["attention"].as_array().unwrap().iter().any(|item| item["why"] == "t3_login_expired"));

    h.t3_login.set(Some(valid_test_login(now, 2.5)));
    let expiring = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(expiring["t3_login"].as_f64().unwrap() <= 3.0);
    assert!(expiring["attention"].as_array().unwrap().iter().any(|item| item["why"] == "t3_login_expiring"));

    h.t3_login.set(Some(valid_test_login(now, 10.0)));
    let healthy = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(healthy["t3_login"].as_f64().unwrap() > 3.0);
    assert!(healthy.get("attention").is_none());
}

#[test]
fn wait_gpu_launch_validation_request_hash_and_queued_relay_launch() {
    let dir = TempDir::new("queued-launch");
    let drive = dir.path.join("drive");
    std::fs::create_dir_all(drive.join("job-data")).unwrap();
    std::fs::write(drive.join("job-data/train.csv"), b"x,y\n1,2\n").unwrap();
    std::fs::create_dir_all(drive.join("models/base")).unwrap();
    std::fs::write(drive.join("models/base/config.json"), b"{}").unwrap();
    let rclone_log = dir.path.join("rclone.log");
    let rclone = dir.path.join("rclone");
    std::fs::write(
        &rclone,
        format!(
            "#!/bin/bash\necho \"$@\" >> \"{}\"\nif [ \"$1\" = \"version\" ]; then echo \"rclone v1.68.0\"; exit 0; fi\nargs=(\"$@\")\ncount=${{#args[@]}}\nmkdir -p \"${{args[$((count-1))]}}\"\ncp -R \"${{args[$((count-2))]}}\"/. \"${{args[$((count-1))]}}\"/\n",
            rclone_log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&rclone, std::fs::Permissions::from_mode(0o755)).unwrap();

    let mut relay_cfg = RelayServerConfig::for_data_dir(dir.path.join("relay"));
    relay_cfg.worker_port = 0;
    relay_cfg.admin_port = 0;
    relay_cfg.admin_token = "queued-launch-admin".to_string();
    relay_cfg.min_free_gb = 0;
    relay_cfg.rclone_bin = rclone.to_string_lossy().into_owned();
    relay_cfg.rclone_remote = format!("{}/", drive.display());
    relay_cfg.sweep_interval_sec = 3600;
    let relay = start_relay(relay_cfg).unwrap();

    let mut cfg = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    cfg.relay_admin_url = format!("http://{}", relay.admin_addrs[0]);
    cfg.relay_public_url = format!("http://{}", relay.worker_addrs[0]);
    cfg.relay_admin_token = "queued-launch-admin".to_string();
    let store = Arc::new(Store::open(&cfg.db_path()).unwrap());
    let colab = FakeColab::new(vec![]);
    let t3_login = MemoryT3LoginStore::new(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
    let waker = FakeThreadWaker::new();
    let engine = Arc::new(Engine::new(cfg, colab.clone(), store, t3_login, waker.clone()));
    let thread = NotifyThread::parse(TEST_THREAD_ID).unwrap();

    let staged = RelayClient::new(&engine.cfg.relay_admin_url, "queued-launch-admin")
        .unwrap()
        .stage("relay-q1", &json!({"drive_sources": ["job-data"], "shared_drive_sources": ["models/base"]}))
        .unwrap();
    assert_eq!(staged["shared_prefixes"], json!(["models/base"]));
    let rclone_copy_count = || {
        std::fs::read_to_string(&rclone_log)
            .unwrap()
            .lines()
            .filter(|line| line.starts_with("copy "))
            .count()
    };
    let rclone_calls_after_stage = std::fs::read_to_string(&rclone_log).unwrap().lines().count();
    assert_eq!(rclone_copy_count(), 2);

    let launch_spec = json!({
        "name": "queued-train",
        "command": "python train.py",
        "artifacts": {"relay_job_id": "relay-q1", "output_dir": "/content/out", "drive_dest": "Colab-Jobs/p/q1"},
    });
    let sync_err = call_tool_for_thread(
        &engine,
        "fornax_wait_gpu",
        &json!({"session": "q1", "tiers": ["A100"], "async_wait": false, "launch": launch_spec}),
        Some(&thread),
    );
    assert!(matches!(sync_err, Err(ToolError::Validation(error)) if error.invalid_field == "launch"));

    let bad_launch = call_tool_for_thread(
        &engine,
        "fornax_wait_gpu",
        &json!({"session": "q1", "tiers": ["A100"], "async_wait": true, "launch": {"name": " ", "command": "x"}}),
        Some(&thread),
    );
    assert!(matches!(bad_launch, Err(ToolError::Validation(_))));

    let first_req = json!({"session": "q1", "tiers": ["A100"], "async_wait": true, "launch": launch_spec});
    let token = call_tool_for_thread(&engine, "fornax_wait_gpu", &first_req, Some(&thread)).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    let preflight = json!({
        "micro_batch_size": 16,
        "grad_accum_steps": 1,
        "expected_vram_gb": 60.0,
        "gradient_checkpointing": false,
        "precision": "bf16",
        "why_not_smaller_tier": "needs 60 GB",
    });
    let mismatch = call_tool_for_thread(
        &engine,
        "fornax_wait_gpu",
        &json!({
            "session": "q1",
            "tiers": ["A100"],
            "async_wait": true,
            "confirm_token": token,
            "preflight": preflight,
            "launch": {"name": "different", "command": "python other.py"},
        }),
        Some(&thread),
    );
    assert!(matches!(mismatch, Err(ToolError::Validation(error)) if error.code == "invalid_confirm_token"));

    let mut confirmed = first_req.clone();
    confirmed["confirm_token"] = json!(token);
    confirmed["preflight"] = preflight;
    let queued = call_tool_for_thread(&engine, "fornax_wait_gpu", &confirmed, Some(&thread)).unwrap();
    assert!(queued["message"].as_str().unwrap().contains("never sleep on a timer"));
    let wait_id = queued["wait_id"].as_str().unwrap().to_string();

    colab.with(|state| {
        state.exec_hook = Some(Arc::new(|_session, code| {
            if code.contains("__FORNAX_RELAY_READY__") {
                return Some(fornax::colab::CommandResult {
                    returncode: 0,
                    stdout: "__FORNAX_RELAY_READY__{\"ready\": true, \"reason\": \"\"}\n".to_string(),
                    stderr: String::new(),
                });
            }
            None
        }));
    });

    let wait_row = engine.store.get_wait(&wait_id).unwrap().unwrap();
    let allocate_at = wait_row.created_at + 5.0;
    engine.process_queue_at(allocate_at).unwrap();
    assert_eq!(std::fs::read_to_string(&rclone_log).unwrap().lines().count(), rclone_calls_after_stage);

    let scripts = colab.with(|state| state.launch_scripts.clone());
    let install_script = scripts.iter().find(|s| s.contains("fornax_relay_installed")).expect("relay installed");
    let token_start = install_script.find("frx_").unwrap();
    let installed_token = &install_script[token_start..token_start + 52];
    let mut worker_stream = TcpStream::connect_timeout(&relay.worker_addrs[0], Duration::from_secs(5)).unwrap();
    worker_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    worker_stream.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    worker_stream
        .write_all(
            format!(
                "GET /v1/jobs/relay-q1/manifest HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {installed_token}\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .unwrap();
    worker_stream.flush().unwrap();
    let (worker_status, manifest_body) = read_http_response(&mut worker_stream);
    assert_eq!(worker_status, 200);
    let manifest: Value = serde_json::from_str(&manifest_body).unwrap();
    assert_eq!(manifest["shared"][0]["path"], "models/base/config.json");

    engine.deliver_due_notifications(allocate_at).unwrap();
    let event = waker.find("gpu_allocated").unwrap();
    let job_id = event["job_id"].as_str().unwrap().to_string();
    assert!(event.get("auto_stop_in_sec").is_none());
    assert!(engine.store.get_session("q1").unwrap().unwrap().auto_stop_after_ts.is_none());
    let job = engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(job.notify_thread.as_deref(), Some(TEST_THREAD_ID));
    assert_eq!(engine.store.job_experiment_state(&job_id).unwrap().preflight.unwrap()["micro_batch_size"], json!(16));

    let failing_wait = engine
        .enqueue_wait_with_launch(
            "q-fail",
            &["A100".to_string()],
            false,
            600,
            10,
            Some(TEST_THREAD_ID),
            Some(&fornax::preflight::QueuedLaunch::parse_value(&json!({"name": "boom", "command": "python fail.py"})).unwrap()),
            None,
            allocate_at + 10.0,
        )
        .unwrap();
    let failing_wait_id = failing_wait["wait_id"].as_str().unwrap().to_string();
    colab.with(|state| state.exec_ok = false);
    engine.process_queue_at(allocate_at + 11.0).unwrap();
    engine.deliver_due_notifications(allocate_at + 11.0).unwrap();
    let failed_event = waker
        .calls()
        .into_iter()
        .map(|call| call.payload())
        .find(|payload| payload["wait_id"] == failing_wait_id)
        .unwrap();
    assert!(failed_event["launch_error"].as_str().is_some());
    assert_eq!(failed_event["auto_stop_in_sec"], json!(420.0));
    assert_eq!(engine.store.get_session("q-fail").unwrap().unwrap().auto_stop_after_ts, Some(allocate_at + 11.0 + 420.0));

    colab.with(|state| state.exec_ok = true);
    let installs = || colab.with(|state| state.launch_scripts.iter().filter(|script| script.contains("fornax_relay_installed")).count());
    let installs_before = installs();
    let interrupt = |allocated_at: f64| {
        engine
            .store
            .execute_raw(&format!(
                "delete from deliveries where job_id='{job_id}'; delete from jobs where job_id='{job_id}';
                 update gpu_wait_queue set launch_pending_since={allocated_at} where wait_id='{wait_id}';"
            ))
            .unwrap();
    };
    interrupt(wait_row.created_at);
    let other_job = engine
        .launch_job(fornax::engine::LaunchArgs {
            session: "q1".to_string(),
            name: "other".to_string(),
            command: "python other.py".to_string(),
            ..Default::default()
        })
        .unwrap();
    engine.process_queue_at(allocate_at + 20.0).unwrap();
    assert!(engine.store.get_job(&job_id).unwrap().is_none());
    assert_eq!(installs(), installs_before, "the relay settings of another job on the VM stay untouched");
    let other_id = other_job["job"]["job_id"].as_str().unwrap();
    engine.store.execute_raw(&format!("delete from jobs where job_id='{other_id}';")).unwrap();

    interrupt(allocate_at);
    colab.with(|state| {
        state.exec_hook = Some(Arc::new(move |_session, code| {
            let answer = if code.contains("__FORNAX_JOB_STARTED__") {
                "__FORNAX_JOB_STARTED__\n"
            } else if code.contains("__FORNAX_RELAY_READY__") {
                "__FORNAX_RELAY_READY__{\"ready\": false, \"reason\": \"token expired\"}\n"
            } else {
                return None;
            };
            Some(fornax::colab::CommandResult { returncode: 0, stdout: answer.to_string(), stderr: String::new() })
        }));
    });
    engine.process_queue_at(allocate_at + 30.0).unwrap();
    assert!(engine.store.get_job(&job_id).unwrap().is_some(), "a running job is picked up even with an expiring token");
    assert_eq!(installs(), installs_before, "a running job keeps its relay token");
    relay.shutdown();
}

struct GuardedUnixServer {
    path: std::path::PathBuf,
    stop: Arc<std::sync::atomic::AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for GuardedUnixServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = std::os::unix::net::UnixStream::connect(&self.path);
            let _ = join.join();
        }
    }
}

#[test]
fn socket_backend_forwards_notify_thread_and_session_lost_and_delivery_failed_enqueue_events() {
    let h = harness(vec![live("s1", "A100")]);
    let dir = TempDir::short("wake-sock");
    let cfg = Config::for_data_dir(dir.path.clone(), "/nonexistent/colab-bin");
    let listener = bind_unix_socket(&cfg.socket_path()).unwrap();
    listener.set_nonblocking(false).unwrap();
    let context = Arc::new(ServerContext::new(h.engine.clone(), "", &[]));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = stop.clone();
    let join = thread::spawn(move || {
        while !flag.load(std::sync::atomic::Ordering::SeqCst) {
            if let Ok((mut stream, _)) = listener.accept() {
                if flag.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                serve_connection(&mut stream, &context, Origin::Unix);
            }
        }
    });
    let _server = GuardedUnixServer { path: cfg.socket_path(), stop, join: Some(join) };

    let thread = NotifyThread::parse("thread-from-mcp").unwrap();
    let backend = SocketBackend::with_notify_thread(cfg.clone(), Some(thread));
    let response = handle_request(
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "fornax_launch_job", "arguments": {"session": "s1", "name": "proxied", "command": "python p.py"}},
        }),
        &backend,
    )
    .unwrap();
    let body: Value = serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let job_id = body["job"]["job_id"].as_str().unwrap().to_string();
    let created = body["job"]["created_at"].as_f64().unwrap();
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().notify_thread.as_deref(), Some("thread-from-mcp"));

    h.colab.with(|state| state.sessions.clear());
    h.engine.poll_at(created + 10.0).unwrap();
    h.engine.deliver_due_notifications(created + 10.0).unwrap();
    assert_eq!(h.waker.count("job_session_lost"), 1);
    assert_eq!(h.waker.calls()[0].thread, "thread-from-mcp");

    let spec = fornax::delivery::ArtifactSpec::parse(&json!({
        "relay_job_id": "missing-relay",
        "output_dir": "/content/out",
        "drive_dest": "Colab-Jobs/p/missing",
    }))
    .unwrap();
    let delivery_job = h
        .engine
        .store
        .create_job(
            fornax::store::NewJob {
                name: "dl".to_string(),
                session_name: "s-gone".to_string(),
                command: "python dl.py".to_string(),
                notify_thread: Some("thread-dl".to_string()),
                ..Default::default()
            },
            created + 20.0,
        )
        .unwrap();
    h.engine.store.create_delivery(&delivery_job.job_id, &spec, created + 20.0).unwrap();
    h.engine.store.execute_raw(&format!("update jobs set status='session_lost' where job_id='{}'", delivery_job.job_id)).unwrap();
    h.engine.process_deliveries_at(created + 21.0).unwrap();
    h.engine.deliver_due_notifications(created + 22.0).unwrap();
    let failed_delivery = h.waker.find("delivery_failed").expect("delivery_failed event");
    assert_eq!(failed_delivery["job_id"], json!(delivery_job.job_id));
    assert_eq!(failed_delivery["step"], "training_completed");
}

#[test]
fn queued_launch_runs_on_reused_session_and_inherits_notify_thread() {
    let h = harness(vec![live("reuse-vm", "A100")]);
    let launch = fornax::preflight::QueuedLaunch::parse_value(&json!({
        "name": "reuse-job",
        "command": "python reuse.py",
    }))
    .unwrap();
    let preflight = json!({"micro_batch_size": 8, "expected_vram_gb": 40.0, "gradient_checkpointing": false, "precision": "bf16", "why_not_smaller_tier": "needs 40 GB"});
    let wait = h
        .engine
        .enqueue_wait_with_launch(
            "reuse-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            Some(TEST_THREAD_ID),
            Some(&launch),
            Some(&preflight),
            100.0,
        )
        .unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let created = h.engine.store.get_wait(&wait_id).unwrap().unwrap().created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.engine.deliver_due_notifications(created + 1.0).unwrap();

    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
    let event = h.waker.find("gpu_allocated").unwrap();
    assert_eq!(event["reused"], json!(true));
    assert!(event.get("auto_stop_in_sec").is_none());
    let job_id = event["job_id"].as_str().unwrap().to_string();
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().notify_thread.as_deref(), Some(TEST_THREAD_ID));
    assert_eq!(h.engine.store.job_experiment_state(&job_id).unwrap().preflight.unwrap()["micro_batch_size"], json!(8));
}

#[test]
fn tool_schemas_hide_notify_thread_and_drop_webhooks() {
    let rendered = serde_json::to_string(&*fornax::tools::TOOLS).unwrap();
    assert!(!rendered.to_lowercase().contains("webhook"));
    assert!(!rendered.contains("notify_thread"));
    for tool in fornax::tools::TOOLS.iter() {
        if tool["name"] == "fornax_wait_gpu" {
            assert_eq!(tool["inputSchema"]["properties"]["launch"]["additionalProperties"], json!(false));
        }
    }
}

#[test]
fn enqueue_wait_rejects_mismatched_thread_launch_or_preflight_naming_existing_wait() {
    let h = harness(vec![]);
    let launch_a = fornax::preflight::QueuedLaunch::parse_value(&json!({
        "name": "job-a",
        "command": "python a.py",
    }))
    .unwrap();
    let launch_b = fornax::preflight::QueuedLaunch::parse_value(&json!({
        "name": "job-b",
        "command": "python b.py",
    }))
    .unwrap();
    let preflight_a = json!({"micro_batch_size": 8, "expected_vram_gb": 40.0});
    let preflight_b = json!({"micro_batch_size": 16, "expected_vram_gb": 60.0});

    let first = h
        .engine
        .enqueue_wait_with_launch(
            "dup-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            Some("thread-owner-a"),
            Some(&launch_a),
            Some(&preflight_a),
            100.0,
        )
        .unwrap();
    let wait_id = first["wait_id"].as_str().unwrap().to_string();

    let identical = h
        .engine
        .enqueue_wait_with_launch(
            "dup-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            Some("thread-owner-a"),
            Some(&launch_a),
            Some(&preflight_a),
            101.0,
        )
        .unwrap();
    assert_eq!(identical["already_queued"], json!(true));
    assert_eq!(identical["wait_id"], json!(wait_id));
    assert!(identical["message"].as_str().unwrap().contains("send a message to your thread"));

    for (label, thread, launch, preflight) in [
        ("notify_thread", Some("thread-owner-b"), Some(&launch_a), Some(&preflight_a)),
        ("notify_thread", None, Some(&launch_a), Some(&preflight_a)),
        ("launch", Some("thread-owner-a"), Some(&launch_b), Some(&preflight_a)),
        ("launch", Some("thread-owner-a"), None, Some(&preflight_a)),
        ("preflight", Some("thread-owner-a"), Some(&launch_a), Some(&preflight_b)),
        ("preflight", Some("thread-owner-a"), Some(&launch_a), None),
    ] {
        let result = h.engine.enqueue_wait_with_launch(
            "dup-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            thread,
            launch,
            preflight,
            102.0,
        );
        match result {
            Err(ToolError::Validation(error)) => {
                assert!(error.message.contains(&wait_id), "{label}: {}", error.message);
                assert!(error.message.contains(label), "{label}: {}", error.message);
                assert!(!error.message.contains("thread-owner-a"), "{label}: {}", error.message);
            }
            other => panic!("expected validation error for {label}, got {other:?}"),
        }
    }

    let no_thread = h
        .engine
        .enqueue_wait_with_launch("quiet-dup", &["A100".to_string()], false, 600, 10, None, None, None, 100.0)
        .unwrap();
    let quiet_id = no_thread["wait_id"].as_str().unwrap().to_string();
    let hijacked = h.engine.enqueue_wait_with_launch(
        "quiet-dup",
        &["A100".to_string()],
        false,
        600,
        10,
        Some("thread-new"),
        None,
        None,
        101.0,
    );
    match hijacked {
        Err(ToolError::Validation(error)) => {
            assert!(error.message.contains(&quiet_id), "{}", error.message);
            assert!(error.message.contains("notify_thread"), "{}", error.message);
        }
        other => panic!("expected validation error when adding thread to threadless wait, got {other:?}"),
    }
}

#[test]
fn settle_wait_commits_allocation_safety_net_and_outbox_before_launch() {
    let h = harness(vec![]);
    let launch = fornax::preflight::QueuedLaunch::parse_value(&json!({
        "name": "atomic-job",
        "command": "python atomic.py",
    }))
    .unwrap();
    let queued = h
        .engine
        .enqueue_wait_with_launch(
            "atomic-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            Some(TEST_THREAD_ID),
            Some(&launch),
            None,
            100.0,
        )
        .unwrap();
    let wait_id = queued["wait_id"].as_str().unwrap().to_string();
    let observed = Arc::new(Mutex::new(None::<(String, Option<f64>, usize, i64, String)>));
    let observed_slot = observed.clone();
    let store_ref = h.engine.store.clone();
    let wait_id_for_hook = wait_id.clone();
    h.colab.with(|state| {
        state.exec_hook = Some(Arc::new(move |session, _code| {
            let wait_status = store_ref.get_wait(&wait_id_for_hook).unwrap().unwrap().status;
            let deadline = store_ref.get_session(session).unwrap().and_then(|row| row.auto_stop_after_ts);
            let rows = store_ref.list_notifications().unwrap();
            let first = rows.first();
            *observed_slot.lock().unwrap() = Some((
                wait_status,
                deadline,
                rows.len(),
                first.map_or(0, |row| row.id),
                first.map_or_else(String::new, |row| row.message.clone()),
            ));
            None
        }));
    });

    h.engine.process_queue_at(105.0).unwrap();
    let (wait_status, deadline, row_count, initial_id, initial_message) = observed
        .lock()
        .unwrap()
        .clone()
        .expect("exec hook ran");
    assert_eq!(wait_status, "allocated");
    assert_eq!(deadline, Some(105.0 + 420.0));
    assert_eq!(row_count, 1);
    assert!(initial_message.starts_with(&format!("[fornax] #{initial_id} gpu_allocated:")), "{initial_message}");
    assert!(!initial_message.contains("\"job_id\""), "{initial_message}");

    h.engine.deliver_due_notifications(105.0).unwrap();
    let rows = h.engine.store.list_notifications().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, initial_id);
    let call = h.waker.calls()[0].clone();
    assert!(call.message.starts_with(&format!("[fornax] #{initial_id} gpu_allocated:")), "{}", call.message);
    assert!(call.payload()["job_id"].as_str().is_some());
    assert!(call.payload().get("auto_stop_in_sec").is_none());
}

#[test]
fn settle_wait_rolls_back_atomically_and_adds_followup_when_initial_row_already_delivered() {
    let h = harness(vec![]);
    let queued = h
        .engine
        .enqueue_wait_with_launch("tx-vm", &["A100".to_string()], false, 600, 10, Some(TEST_THREAD_ID), None, None, 100.0)
        .unwrap();
    let wait_id = queued["wait_id"].as_str().unwrap().to_string();
    h.engine
        .store
        .execute_raw(
            "create trigger fail_outbox before insert on agent_notifications begin select raise(abort, 'outbox boom'); end;",
        )
        .unwrap();
    assert!(h.engine.process_queue_at(105.0).is_err());
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "queued");
    assert!(h.engine.store.get_session("tx-vm").unwrap().and_then(|row| row.auto_stop_after_ts).is_none());
    h.engine.store.execute_raw("drop trigger fail_outbox;").unwrap();

    let h2 = harness(vec![]);
    let launch = fornax::preflight::QueuedLaunch::parse_value(&json!({
        "name": "race-job",
        "command": "python race.py",
    }))
    .unwrap();
    let queued2 = h2
        .engine
        .enqueue_wait_with_launch(
            "race-vm",
            &["A100".to_string()],
            false,
            600,
            10,
            Some(TEST_THREAD_ID),
            Some(&launch),
            None,
            100.0,
        )
        .unwrap();
    let wait_id2 = queued2["wait_id"].as_str().unwrap().to_string();
    let store2 = h2.engine.store.clone();
    h2.colab.with(|state| {
        state.exec_hook = Some(Arc::new(move |_session, _code| {
            let first = store2.list_notifications().unwrap().into_iter().next().expect("initial row exists");
            store2.mark_notification_delivered(first.id, Delivery::Steered, 105.0).unwrap();
            None
        }));
    });
    h2.engine.process_queue_at(105.0).unwrap();
    let rows = h2.engine.store.list_notifications().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows[0].delivered_at.is_some());
    assert!(rows[0].message.starts_with(&format!("[fornax] #{} gpu_allocated:", rows[0].id)));
    assert!(rows[1].delivered_at.is_none());
    assert_eq!(rows[1].wait_id.as_deref(), Some(wait_id2.as_str()));
    assert!(rows[1].message.starts_with(&format!("[fornax] #{} gpu_allocated:", rows[1].id)));
    h2.engine.deliver_due_notifications(105.0).unwrap();
    let delivered = h2.waker.find("gpu_allocated").unwrap();
    assert!(delivered["job_id"].as_str().is_some());
}

fn unauthorized_for(h: &Harness) -> WakeError {
    WakeError::Unauthorized { login_fingerprint: h.t3_login.load().unwrap().fingerprint() }
}

#[test]
fn unauthorized_keeps_rows_pending_marks_login_rejected_and_disables_can_wake() {
    let h = harness(vec![live("s-401", "A100")]);
    let now = fornax::util::now_ts();
    enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("j1"), now);
    enqueue_outbox_row(&h, EventKind::JobFailed, None, Some("j2"), now);
    h.waker.set_default(Err(unauthorized_for(&h)));

    let outcome = h.engine.deliver_due_notifications(now).unwrap();
    assert!(outcome.waiting_for_login);
    assert_eq!(outcome.failed, 0);
    assert_eq!(outcome.delivered, 0);
    assert_eq!(h.waker.calls().len(), 1);

    let rows = h.engine.store.list_notifications().unwrap();
    assert_eq!(rows[0].attempts, 0);
    assert!(rows[0].delivered_at.is_none());
    assert!(rows[0].next_attempt_at.is_some());
    assert!(rows[0].last_error.as_deref().unwrap().contains("unauthorized"));
    assert_eq!(rows[1].attempts, 0);

    assert!(!h.engine.can_wake_thread(Some(TEST_THREAD_ID), now));
    let overview = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(overview["t3_login"], "rejected");
    let attention = overview["attention"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["why"] == "t3_login_rejected")
        .expect("t3_login_rejected attention entry");
    assert!(attention["action"].as_str().unwrap().contains("fornax t3-login"));

    h.t3_login.set(Some(valid_test_login(now, 30.0)));
    assert!(h.engine.can_wake_thread(Some(TEST_THREAD_ID), now));
    let recovered_overview = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(recovered_overview["t3_login"].as_f64().unwrap() > 3.0);
    h.waker.set_default(Ok(Delivery::Steered));
    assert_eq!(h.engine.deliver_due_notifications(now + 15.0).unwrap().delivered, 2);
}

#[test]
fn outbox_expires_undelivered_after_24h_and_prunes_delivered_and_expired_after_7d() {
    let h = harness(vec![]);
    let base = 1_000_000.0;
    let stale_undelivered = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("old"), base);
    let boundary_undelivered = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("edge"), base + 1.0);
    let fresh_undelivered = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("fresh"), base + 100.0);
    let old_delivered = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("d-old"), base);
    h.engine.store.mark_notification_delivered(old_delivered.id, Delivery::Steered, base).unwrap();

    let recent_delivered = enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("d-new"), base + 86_400.0);
    h.engine
        .store
        .mark_notification_delivered(recent_delivered.id, Delivery::Queued, base + 86_400.0)
        .unwrap();

    let check_at = base + 86_401.0;
    let outcome = h.engine.deliver_due_notifications(check_at).unwrap();
    assert_eq!(outcome.delivered, 2);
    let sent: Vec<String> = h.waker.calls().into_iter().map(|call| call.message).collect();
    assert_eq!(sent, vec![boundary_undelivered.message.clone(), fresh_undelivered.message.clone()]);

    let rows = h.engine.store.list_notifications().unwrap();
    let stale_row = rows.iter().find(|row| row.id == stale_undelivered.id).unwrap();
    assert!(stale_row.delivered_at.is_none());
    assert!(stale_row.next_attempt_at.is_none());
    assert!(stale_row.last_error.as_deref().unwrap_or("").contains("expired"));
    assert!(rows.iter().any(|row| row.id == boundary_undelivered.id && row.delivered_at.is_some()));
    assert!(rows.iter().any(|row| row.id == fresh_undelivered.id && row.delivered_at.is_some()));

    h.engine.deliver_due_notifications(base + 7.0 * 86_400.0).unwrap();
    assert!(h.engine.store.list_notifications().unwrap().iter().any(|row| row.id == old_delivered.id));

    h.engine.deliver_due_notifications(base + 7.0 * 86_400.0 + 1.0).unwrap();
    let after_prune = h.engine.store.list_notifications().unwrap();
    assert!(!after_prune.iter().any(|row| row.id == old_delivered.id));
    assert!(after_prune.iter().any(|row| row.id == recent_delivered.id));
    assert!(after_prune.iter().any(|row| row.id == stale_undelivered.id));

    let stale_expired_at = after_prune.iter().find(|row| row.id == stale_undelivered.id).unwrap().expired_at.unwrap();
    assert_eq!(stale_expired_at, check_at);
    h.engine.deliver_due_notifications(stale_expired_at + 7.0 * 86_400.0).unwrap();
    assert!(h.engine.store.list_notifications().unwrap().iter().any(|row| row.id == stale_undelivered.id));

    h.engine.deliver_due_notifications(stale_expired_at + 7.0 * 86_400.0 + 1.0).unwrap();
    let after_expired_prune = h.engine.store.list_notifications().unwrap();
    assert!(!after_expired_prune.iter().any(|row| row.id == stale_undelivered.id));
    assert!(!after_expired_prune.iter().any(|row| row.id == recent_delivered.id));
}

struct UpdateDuringSendWaker {
    store: Arc<Store>,
    pending_update: Mutex<Option<(i64, Value)>>,
    inner: Arc<FakeThreadWaker>,
}

impl ThreadWaker for UpdateDuringSendWaker {
    fn wake(&self, thread: &NotifyThread, message: &str) -> Result<Delivery, WakeError> {
        if let Some((id, payload)) = self.pending_update.lock().unwrap().take() {
            self.store
                .update_or_followup_wait_notification(
                    id,
                    TEST_THREAD_ID,
                    EventKind::GpuAllocated,
                    "w-race",
                    &payload,
                    50.0,
                )
                .unwrap();
        }
        self.inner.wake(thread, message)
    }
}

#[test]
fn wait_notification_updated_while_it_is_sent_gets_a_followup_row() {
    let dir = TempDir::new("send-race");
    let cfg = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    let store = Arc::new(Store::open(&cfg.db_path()).unwrap());
    let allocated = json!({"event": "gpu_allocated", "wait_id": "w-race", "status": "allocated"});
    let first = store
        .enqueue_event_notification(
            TEST_THREAD_ID,
            EventKind::GpuAllocated,
            Some("w-race"),
            None,
            &allocated,
            40.0,
            40.0,
        )
        .unwrap();
    let launched = json!({"event": "gpu_allocated", "wait_id": "w-race", "status": "allocated", "job_id": "j-race"});
    let inner = FakeThreadWaker::new();
    let waker = Arc::new(UpdateDuringSendWaker {
        store: store.clone(),
        pending_update: Mutex::new(Some((first.id, launched))),
        inner: inner.clone(),
    });
    let login = MemoryT3LoginStore::new(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
    let engine = Engine::new(cfg, FakeColab::new(vec![]), store.clone(), login, waker);

    assert_eq!(engine.deliver_due_notifications(50.0).unwrap().delivered, 1);
    let rows = store.list_notifications().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].message, first.message);
    assert!(rows[0].delivered_at.is_some());
    assert!(rows[1].delivered_at.is_none());
    assert_eq!(rows[1].wait_id.as_deref(), Some("w-race"));

    assert_eq!(engine.deliver_due_notifications(51.0).unwrap().delivered, 1);
    let calls = inner.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].message, first.message);
    assert!(calls[0].payload().get("job_id").is_none());
    assert_eq!(calls[1].payload()["job_id"], "j-race");
}

#[test]
fn claim_abandoned_by_a_panicking_sender_no_longer_forces_a_followup() {
    let store = Store::open_in_memory().unwrap();
    let allocated = json!({"event": "gpu_allocated", "wait_id": "w-claim", "status": "allocated"});
    let first = store
        .enqueue_event_notification(TEST_THREAD_ID, EventKind::GpuAllocated, Some("w-claim"), None, &allocated, 40.0, 40.0)
        .unwrap();

    let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _claim = store.claim_notification(first.id).unwrap().expect("row is due");
        panic!("sender crashed between claim and release");
    }));
    assert!(crashed.is_err());

    let launched = json!({"event": "gpu_allocated", "wait_id": "w-claim", "status": "allocated", "job_id": "j-claim"});
    let updated = store
        .update_or_followup_wait_notification(first.id, TEST_THREAD_ID, EventKind::GpuAllocated, "w-claim", &launched, 50.0)
        .unwrap();
    assert_eq!(updated.id, first.id);
    assert_eq!(store.list_notifications().unwrap().len(), 1);
}

#[test]
fn superseded_row_whose_send_fails_is_never_sent_again() {
    let refused_login = valid_test_login(fornax::util::now_ts(), 30.0);
    let failures = [
        WakeError::Unreachable("connection refused".to_string()),
        WakeError::LoginMissing,
        WakeError::LoginExpired,
        WakeError::Unauthorized { login_fingerprint: refused_login.fingerprint() },
    ];
    for failure in failures {
        let dir = TempDir::new("superseded-send");
        let cfg = Config::for_data_dir(dir.path.join("data"), "fake-colab");
        let store = Arc::new(Store::open(&cfg.db_path()).unwrap());
        let allocated = json!({"event": "gpu_allocated", "wait_id": "w-race", "status": "allocated"});
        let first = store
            .enqueue_event_notification(TEST_THREAD_ID, EventKind::GpuAllocated, Some("w-race"), None, &allocated, 40.0, 40.0)
            .unwrap();
        let launched = json!({"event": "gpu_allocated", "wait_id": "w-race", "status": "allocated", "job_id": "j-race"});
        let inner = FakeThreadWaker::new();
        inner.push_outcome(Err(failure.clone()));
        let waker = Arc::new(UpdateDuringSendWaker {
            store: store.clone(),
            pending_update: Mutex::new(Some((first.id, launched))),
            inner: inner.clone(),
        });
        let login = MemoryT3LoginStore::new(Some(refused_login.clone()));
        let engine = Engine::new(cfg, FakeColab::new(vec![]), store.clone(), login.clone(), waker);

        assert_eq!(engine.deliver_due_notifications(50.0).unwrap().delivered, 0, "{failure:?}");
        login.set(Some(valid_test_login(fornax::util::now_ts(), 30.0)));
        assert_eq!(engine.deliver_due_notifications(51.0).unwrap().delivered, 1, "{failure:?}");
        assert_eq!(engine.deliver_due_notifications(50.0 + 3600.0).unwrap().delivered, 0, "{failure:?}");

        let calls = inner.calls();
        assert_eq!(calls.len(), 2, "{failure:?}");
        assert_eq!(calls[0].message, first.message);
        assert_eq!(calls[1].payload()["job_id"], "j-race", "{failure:?}");
        let rows = store.list_notifications().unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].delivered_at.is_none(), "{failure:?}");
        assert!(rows[0].next_attempt_at.is_none(), "{failure:?}");
        assert!(rows[0].expired_at.is_some(), "{failure:?}");
        assert!(rows[0].last_error.as_deref().unwrap_or_default().starts_with("superseded: "), "{failure:?} {:?}", rows[0].last_error);
        assert!(rows[1].delivered_at.is_some(), "{failure:?}");
    }
}

struct RotatingLoginStore {
    origin: String,
    issued: Mutex<u64>,
    pinned: Mutex<Option<T3Login>>,
}

impl RotatingLoginStore {
    fn login_with_token(&self, token: &str) -> T3Login {
        T3Login {
            origin: self.origin.clone(),
            client_id: "c-rotating".to_string(),
            access_token: token.to_string(),
            expires_at: 9999.0,
        }
    }
}

impl T3LoginStore for RotatingLoginStore {
    fn load(&self) -> Option<T3Login> {
        if let Some(pinned) = self.pinned.lock().unwrap().clone() {
            return Some(pinned);
        }
        let mut issued = self.issued.lock().unwrap();
        *issued += 1;
        Some(self.login_with_token(&format!("tok-rotated-{issued}")))
    }

    fn save(&self, _login: &T3Login) -> Result<(), String> {
        Err("rotating test store is read-only".to_string())
    }
}

#[test]
fn unauthorized_rejects_the_login_the_refused_request_carried() {
    let stub = StubHttpServer::start(1, |_, _| {
        (401, "application/json", vec![], json!({"error": "unauthorized"}).to_string())
    });
    let dir = TempDir::new("rejected-fingerprint");
    let cfg = Config::for_data_dir(dir.path.join("data"), "fake-colab");
    let store = Arc::new(Store::open(&cfg.db_path()).unwrap());
    let payload = json!({"event": "job_completed", "job_id": "j-fingerprint", "status": "completed"});
    store
        .enqueue_event_notification(TEST_THREAD_ID, EventKind::JobCompleted, None, Some("j-fingerprint"), &payload, 40.0, 40.0)
        .unwrap();
    let logins = Arc::new(RotatingLoginStore {
        origin: stub.origin.clone(),
        issued: Mutex::new(0),
        pinned: Mutex::new(None),
    });
    let waker = Arc::new(T3McpWaker::with_clock(logins.clone(), Arc::new(|| 100.0)));
    let engine = Engine::new(cfg, FakeColab::new(vec![]), store, logins.clone(), waker);

    assert!(engine.deliver_due_notifications(50.0).unwrap().waiting_for_login);
    let requests = stub.finish();
    let refused_token = requests[0].headers["authorization"].strip_prefix("Bearer ").unwrap().to_string();
    *logins.pinned.lock().unwrap() = Some(logins.login_with_token(&refused_token));

    assert!(!engine.can_wake_thread(Some(TEST_THREAD_ID), 100.0));
}

#[test]
fn rejected_login_is_not_retried_until_its_fingerprint_changes() {
    let h = harness(vec![]);
    let now = fornax::util::now_ts();
    enqueue_outbox_row(&h, EventKind::JobCompleted, None, Some("j-rejected"), now);
    h.waker.set_default(Err(unauthorized_for(&h)));

    assert!(h.engine.deliver_due_notifications(now).unwrap().waiting_for_login);
    assert_eq!(h.waker.calls().len(), 1);

    let retried = h.engine.deliver_due_notifications(now + 15.0).unwrap();
    assert!(retried.waiting_for_login);
    assert_eq!(retried.delivered, 0);
    assert_eq!(h.waker.calls().len(), 1, "the rejected token is not posted again");

    h.waker.set_default(Ok(Delivery::Steered));
    h.t3_login.set(Some(valid_test_login(now, 30.0)));
    let recovered = h.engine.deliver_due_notifications(now + 30.0).unwrap();
    assert!(!recovered.waiting_for_login);
    assert_eq!(recovered.delivered, 1);
    assert_eq!(h.waker.calls().len(), 2);
}
