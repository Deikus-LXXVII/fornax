mod common;

use common::*;
use fornax::relay_server::{start, sweep_expired, RelayServerConfig, RunningRelay};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const ADMIN_TOKEN: &str = "admin-secret-token-for-tests";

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
    [ -e "$source_path" ] || { echo "directory not found: $source_path" >&2; exit 3; }
    mkdir -p "$destination_path"
    if [ -d "$source_path" ]; then cp -R "$source_path"/. "$destination_path"/; else cp "$source_path" "$destination_path"/; fi
    ;;
  check)
    [ -e "$here/check-fails" ] && { echo "ERROR : remote unreachable" >&2; exit 1; }
    size_only=0
    for argument in "${args[@]}"; do [ "$argument" = "--size-only" ] && size_only=1; done
    if [ "$size_only" = 0 ] && [ -e "$here/hash-mismatch-same-size" ]; then
      echo "ERROR : model/a.bin: md5 differ" >&2
      echo "NOTICE: 1 differences found" >&2
      exit 1
    fi
    if [ "$size_only" = 0 ] && [ -e "$here/hash-unavailable-exit0" ]; then
      echo "ERROR : No common hash found - not using a hash for checks" >&2
      echo "NOTICE: Encrypted drive 'crypt:': 0 differences found" >&2
      echo "NOTICE: Encrypted drive 'crypt:': 2 hashes could not be checked" >&2
      echo "NOTICE: Encrypted drive 'crypt:': 2 matching files" >&2
      exit 0
    fi
    if [ "$size_only" = 0 ] && [ -e "$here/hash-unavailable" ]; then
      echo "ERROR : No common hash found - not using a hash for checks" >&2
      exit 1
    fi
    diff -rq "$source_path" "$destination_path" >/dev/null
    ;;
  *) exit 2 ;;
esac
"#;

struct Relay {
    running: Option<RunningRelay>,
    dir: TempDir,
    worker: SocketAddr,
    admin: SocketAddr,
    drive: PathBuf,
}

impl Relay {
    fn data_dir(&self) -> PathBuf {
        self.dir.path.join("relay")
    }

    fn database(&self) -> Connection {
        Connection::open(self.data_dir().join("relay.sqlite")).unwrap()
    }

    fn job_dir(&self, job_id: &str) -> PathBuf {
        self.data_dir().join("jobs").join(job_id)
    }

    fn put_drive_file(&self, relative: &str, content: &[u8]) {
        let path = self.drive.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }

    fn state(&self) -> &fornax::relay_server::RelayState {
        &self.running.as_ref().unwrap().state
    }

    fn stage(&self, job_id: &str, body: Value) -> Value {
        let reply = http(self.admin, "POST", &format!("/admin/jobs/{job_id}/stage"), &admin_headers(), body.to_string().as_bytes());
        assert_eq!(reply.status, 200, "stage failed: {}", reply.text());
        reply.json()
    }

    fn stop(mut self) {
        if let Some(running) = self.running.take() {
            running.shutdown();
        }
    }
}

fn start_relay(configure: impl FnOnce(&mut RelayServerConfig)) -> Relay {
    let dir = TempDir::new("relay");
    let drive = dir.path.join("drive");
    std::fs::create_dir_all(&drive).unwrap();
    let rclone = dir.path.join("rclone");
    std::fs::write(&rclone, FAKE_RCLONE).unwrap();
    std::fs::set_permissions(&rclone, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut config = RelayServerConfig::for_data_dir(dir.path.join("relay"));
    config.worker_port = 0;
    config.admin_port = 0;
    config.admin_token = ADMIN_TOKEN.to_string();
    config.min_free_gb = 0;
    config.rclone_bin = rclone.to_string_lossy().into_owned();
    config.rclone_remote = format!("{}/", drive.display());
    config.sweep_interval_sec = 3600;
    configure(&mut config);
    let running = start(config).expect("relay starts");
    Relay { worker: running.worker_addrs[0], admin: running.admin_addrs[0], running: Some(running), dir, drive }
}

struct Reply {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|_| panic!("not json: {}", self.text()))
    }

    fn header(&self, name: &str) -> &str {
        self.headers.get(&name.to_lowercase()).map_or("", String::as_str)
    }
}

fn read_reply(stream: &mut TcpStream) -> Reply {
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    let split = raw.windows(4).position(|window| window == b"\r\n\r\n").expect("response has a header block");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_lowercase(), value.trim().to_string()))
        .collect();
    Reply { status, headers, body: raw[split + 4..].to_vec() }
}

fn http(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, String)], body: &[u8]) -> Reply {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    if !headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("content-length")) && (!body.is_empty() || method != "GET") {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    read_reply(&mut stream)
}

fn admin_headers() -> Vec<(&'static str, String)> {
    vec![("Authorization", format!("Bearer {ADMIN_TOKEN}"))]
}

fn bearer(token: &str) -> Vec<(&'static str, String)> {
    vec![("Authorization", format!("Bearer {token}"))]
}

fn digest(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn pseudo_random(len: usize, seed: u8) -> Vec<u8> {
    let mut state = u64::from(seed) + 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

fn put_results(relay: &Relay, token: &str, job: &str, rel: &str, body: &[u8]) -> Reply {
    let mut headers = bearer(token);
    headers.push(("X-Content-SHA256", digest(body)));
    http(relay.worker, "PUT", &format!("/v1/jobs/{job}/results/{rel}"), &headers, body)
}

fn leftover_parts(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Ok(listing) = std::fs::read_dir(dir) {
        for entry in listing.flatten() {
            let path = entry.path();
            if path.is_dir() {
                found.extend(leftover_parts(&path));
            } else if path.to_string_lossy().ends_with(".part") {
                found.push(path);
            }
        }
    }
    found
}

#[test]
fn worker_and_admin_listeners_are_strictly_separated() {
    let relay = start_relay(|_| {});
    let health = http(relay.worker, "GET", "/health", &[], b"");
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["status"], "ok");
    assert_eq!(health.json()["version"], env!("CARGO_PKG_VERSION"));

    assert_eq!(http(relay.worker, "GET", "/admin/health", &admin_headers(), b"").status, 404);
    assert_eq!(http(relay.worker, "POST", "/admin/jobs/j/stage", &admin_headers(), b"{}").status, 404);
    assert_eq!(http(relay.admin, "GET", "/v1/jobs/j/manifest", &admin_headers(), b"").status, 404);
    assert_eq!(http(relay.admin, "GET", "/health", &admin_headers(), b"").status, 404);

    assert_eq!(http(relay.admin, "GET", "/admin/health", &[], b"").status, 401);
    assert_eq!(http(relay.admin, "GET", "/admin/health", &bearer("wrong"), b"").status, 401);
    let admin_health = http(relay.admin, "GET", "/admin/health", &admin_headers(), b"");
    assert_eq!(admin_health.status, 200);
    let payload = admin_health.json();
    for key in ["status", "version", "uptime_sec", "disk_free_gb", "relay_bytes", "active_jobs", "rclone_ready"] {
        assert!(payload.get(key).is_some(), "missing {key} in {payload}");
    }
    assert!(payload["disk_free_gb"].is_number());
    assert_eq!(payload["rclone_ready"], json!(true));
    relay.stop();
}

#[test]
fn admin_blocks_cross_origin_writes_and_foreign_hosts_with_origin() {
    let relay = start_relay(|_| {});
    let mut with_origin = admin_headers();
    with_origin.push(("Origin", "https://evil.example".to_string()));
    for (method, path) in [("POST", "/admin/jobs/j/revoke"), ("PUT", "/admin/jobs/j/staging/x"), ("DELETE", "/admin/jobs/j")] {
        assert_eq!(http(relay.admin, method, path, &with_origin, b"x").status, 403, "{method}");
    }
    let mut foreign_host = admin_headers();
    foreign_host.push(("Host", "attacker.example".to_string()));
    foreign_host.push(("Origin", "https://attacker.example".to_string()));
    assert_eq!(http(relay.admin, "GET", "/admin/health", &foreign_host, b"").status, 403);
    relay.stop();
}

#[test]
fn admin_fails_closed_on_public_bind_without_token_and_data_dir_is_private() {
    let dir = TempDir::new("relay-closed");
    let mut config = RelayServerConfig::for_data_dir(dir.path.join("relay"));
    config.worker_port = 0;
    config.admin_port = 0;
    config.admin_hosts = vec!["127.0.0.1".to_string(), "0.0.0.0".to_string()];
    config.admin_token = String::new();
    let error = start(config.clone()).err().expect("must refuse");
    assert!(error.contains("FORNAX_RELAY_ADMIN_TOKEN"), "{error}");
    assert!(!dir.path.join("relay").exists(), "refusal happens before any state is created");

    config.admin_hosts = vec!["127.0.0.1".to_string()];
    let running = start(config).expect("loopback without token is allowed");
    let data = dir.path.join("relay");
    assert_eq!(std::fs::metadata(&data).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(std::fs::metadata(data.join("relay.sqlite")).unwrap().permissions().mode() & 0o777, 0o600);
    let admin_addr = running.admin_addrs[0];
    assert_eq!(http(admin_addr, "GET", "/admin/health", &[], b"").status, 200);
    running.shutdown();
}

#[test]
fn stage_mints_hashed_token_and_serves_manifest_files_and_ranges() {
    let relay = start_relay(|_| {});
    let big = pseudo_random(3 * 1024 * 1024 + 123, 7);
    relay.put_drive_file("jobs/j1/a.txt", b"hello relay");
    relay.put_drive_file("jobs/j1/sub/big.bin", &big);
    let staged = relay.stage("j1", json!({"drive_sources": ["jobs/j1"], "ttl_sec": 1}));
    let token = staged["token"].as_str().unwrap().to_string();
    assert!(token.starts_with("frx_") && token.len() == 52 && token[4..].chars().all(|ch| ch.is_ascii_hexdigit()));
    assert_eq!(staged["staging_count"], 2);
    assert_eq!(staged["staging_bytes"], json!(big.len() + 11));
    let expires_in = staged["expires_at"].as_i64().unwrap() - fornax::util::now_ts() as i64;
    assert!((290..=310).contains(&expires_in), "ttl clamps up to 300s, got {expires_in}");
    let staging_entries = staged["manifest"]["staging"].as_array().unwrap();
    assert_eq!(staging_entries[0]["path"], "a.txt");
    assert_eq!(staging_entries[0]["sha256"], digest(b"hello relay"));
    assert_eq!(staging_entries[1]["path"], "sub/big.bin");
    assert_eq!(staging_entries[1]["sha256"], digest(&big));

    let sums = std::fs::read_to_string(relay.job_dir("j1").join("staging/sha256sums.txt")).unwrap();
    assert!(sums.contains(&format!("{}  a.txt", digest(b"hello relay"))));
    assert!(sums.contains(&format!("{}  sub/big.bin", digest(&big))));
    assert_eq!(std::fs::metadata(relay.job_dir("j1").join("staging/sha256sums.txt")).unwrap().permissions().mode() & 0o777, 0o600);

    let hash_matches: i64 = relay
        .database()
        .query_row("select count(*) from jobs where token_hash=?1 and job_id='j1'", params![digest(token.as_bytes())], |row| row.get(0))
        .unwrap();
    assert_eq!(hash_matches, 1);
    for suffix in ["", "-wal", "-shm"] {
        let raw = std::fs::read(relay.data_dir().join(format!("relay.sqlite{suffix}"))).unwrap_or_default();
        assert!(!raw.windows(token.len()).any(|window| window == token.as_bytes()), "raw token stored in relay.sqlite{suffix}");
    }

    let manifest = http(relay.worker, "GET", "/v1/jobs/j1/manifest", &bearer(&token), b"");
    assert_eq!(manifest.status, 200);
    assert_eq!(manifest.json()["staging"], staged["manifest"]["staging"]);
    assert_eq!(manifest.json()["shared"], json!([]));

    let small = http(relay.worker, "GET", "/v1/jobs/j1/staging/a.txt", &bearer(&token), b"");
    assert_eq!(small.status, 200);
    assert_eq!(small.body, b"hello relay");
    assert_eq!(small.header("accept-ranges"), "bytes");
    assert_eq!(small.header("content-length"), "11");
    assert_eq!(small.header("x-content-sha256"), digest(b"hello relay"));

    let path = "/v1/jobs/j1/staging/sub/big.bin";
    let full = http(relay.worker, "GET", path, &bearer(&token), b"");
    assert_eq!(full.body, big);
    assert_eq!(full.header("x-content-sha256"), digest(&big));

    let mut ranged = bearer(&token);
    ranged.push(("Range", "bytes=100-199".to_string()));
    let part = http(relay.worker, "GET", path, &ranged, b"");
    assert_eq!(part.status, 206);
    assert_eq!(part.header("content-range"), format!("bytes 100-199/{}", big.len()));
    assert_eq!(part.header("content-length"), "100");
    assert_eq!(part.body, &big[100..200]);
    assert_eq!(part.header("x-content-sha256"), digest(&big));

    let resume_from = big.len() / 2;
    let mut resume = bearer(&token);
    resume.push(("Range", format!("bytes={resume_from}-")));
    let tail = http(relay.worker, "GET", path, &resume, b"");
    assert_eq!(tail.status, 206);
    let mut joined = big[..resume_from].to_vec();
    joined.extend_from_slice(&tail.body);
    assert_eq!(joined, big, "resumed download reassembles the file");

    let mut suffix = bearer(&token);
    suffix.push(("Range", "bytes=-5".to_string()));
    assert_eq!(http(relay.worker, "GET", path, &suffix, b"").body, &big[big.len() - 5..]);

    for bad in ["bytes=99999999-", "bytes=abc", "bytes=5-2", "bytes=0-1,3-4"] {
        let mut headers = bearer(&token);
        headers.push(("Range", bad.to_string()));
        let rejected = http(relay.worker, "GET", path, &headers, b"");
        assert_eq!(rejected.status, 416, "{bad}");
        assert_eq!(rejected.header("content-range"), format!("bytes */{}", big.len()));
    }
    relay.stop();
}

#[test]
fn tokens_are_job_scoped_expire_and_can_be_revoked() {
    let relay = start_relay(|_| {});
    relay.put_drive_file("one/a.txt", b"one");
    relay.put_drive_file("two/b.txt", b"two");
    let token_one = relay.stage("j-one", json!({"drive_sources": ["one"]}))["token"].as_str().unwrap().to_string();
    let token_two = relay.stage("j-two", json!({"drive_sources": ["two"]}))["token"].as_str().unwrap().to_string();

    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/manifest", &[], b"").status, 401);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/manifest", &bearer("frx_deadbeef"), b"").status, 401);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/manifest", &bearer(ADMIN_TOKEN), b"").status, 401);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/manifest", &bearer(&token_one), b"").status, 200);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-two/manifest", &bearer(&token_one), b"").status, 403);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/staging/a.txt", &bearer(&token_two), b"").status, 403);
    assert_eq!(put_results(&relay, &token_two, "j-one", "x.bin", b"x").status, 403);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/bad%20id/manifest", &bearer(&token_one), b"").status, 400);

    relay
        .database()
        .execute("update jobs set expires_at=?1 where job_id='j-one'", params![fornax::util::now_ts() as i64 - 5])
        .unwrap();
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-one/manifest", &bearer(&token_one), b"").status, 401, "expired");

    let revoke = http(relay.admin, "POST", "/admin/jobs/j-two/revoke", &admin_headers(), b"{}");
    assert_eq!(revoke.status, 200);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-two/manifest", &bearer(&token_two), b"").status, 401, "revoked");
    assert_eq!(http(relay.admin, "POST", "/admin/jobs/unknown/revoke", &admin_headers(), b"{}").status, 404);

    let renewed = relay.stage("j-two", json!({"drive_sources": ["two"]}))["token"].as_str().unwrap().to_string();
    assert_ne!(renewed, token_two);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-two/manifest", &bearer(&renewed), b"").status, 200);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j-two/manifest", &bearer(&token_two), b"").status, 401, "old token dies on restage");
    relay.stop();
}

#[test]
fn shared_reads_are_limited_to_granted_prefixes() {
    let relay = start_relay(|_| {});
    relay.put_drive_file("models/base/weights.bin", b"base-weights");
    relay.put_drive_file("models/base/cfg/config.json", b"{}");
    relay.put_drive_file("models/other/secret.bin", b"other-weights");
    relay.put_drive_file("models/base-evil/x.bin", b"evil");
    let granted = relay.stage("j-a", json!({"shared_drive_sources": ["models/base/"]}));
    let token = granted["token"].as_str().unwrap().to_string();
    relay.stage("j-b", json!({"shared_drive_sources": ["models/other", "models/base-evil"]}));
    assert_eq!(granted["shared_prefixes"], json!(["models/base"]));

    let manifest = http(relay.worker, "GET", "/v1/jobs/j-a/manifest", &bearer(&token), b"").json();
    let shared_paths: Vec<&str> = manifest["shared"].as_array().unwrap().iter().map(|entry| entry["path"].as_str().unwrap()).collect();
    assert_eq!(shared_paths, vec!["models/base/cfg/config.json", "models/base/weights.bin"]);

    let allowed = http(relay.worker, "GET", "/v1/jobs/j-a/shared/models/base/weights.bin", &bearer(&token), b"");
    assert_eq!(allowed.status, 200);
    assert_eq!(allowed.body, b"base-weights");
    assert_eq!(allowed.header("x-content-sha256"), digest(b"base-weights"));
    for denied in [
        "/v1/jobs/j-a/shared/models/other/secret.bin",
        "/v1/jobs/j-a/shared/models/base-evil/x.bin",
        "/v1/jobs/j-a/shared/models",
        "/v1/jobs/j-a/shared/anything",
    ] {
        assert_eq!(http(relay.worker, "GET", denied, &bearer(&token), b"").status, 403, "{denied}");
    }
    for traversal in [
        "/v1/jobs/j-a/shared/models/base/%2e%2e/other/secret.bin",
        "/v1/jobs/j-a/shared/models/base/../other/secret.bin",
    ] {
        assert_eq!(http(relay.worker, "GET", traversal, &bearer(&token), b"").status, 400, "{traversal}");
    }
    relay.stop();
}

#[test]
fn results_upload_streams_to_disk_and_verifies_sha256() {
    let relay = start_relay(|_| {});
    let token = relay.stage("j-up", json!({}))["token"].as_str().unwrap().to_string();
    let body = pseudo_random(5 * 1024 * 1024 + 17, 3);

    let stored = put_results(&relay, &token, "j-up", "out/model.bin", &body);
    assert_eq!(stored.status, 200, "{}", stored.text());
    assert_eq!(stored.json()["sha256"], digest(&body));
    let on_disk = relay.job_dir("j-up").join("results/out/model.bin");
    assert_eq!(std::fs::read(&on_disk).unwrap(), body);
    assert_eq!(std::fs::metadata(&on_disk).unwrap().permissions().mode() & 0o777, 0o600);
    assert!(leftover_parts(&relay.job_dir("j-up")).is_empty());

    let mut wrong = bearer(&token);
    wrong.push(("X-Content-SHA256", digest(b"something else")));
    let mismatch = http(relay.worker, "PUT", "/v1/jobs/j-up/results/out/bad.bin", &wrong, &body);
    assert_eq!(mismatch.status, 400);
    assert!(mismatch.text().contains("sha256 mismatch"));
    assert!(!relay.job_dir("j-up").join("results/out/bad.bin").exists());
    assert!(leftover_parts(&relay.job_dir("j-up")).is_empty(), "temp file removed after mismatch");

    let mut malformed = bearer(&token);
    malformed.push(("X-Content-SHA256", "nothex".to_string()));
    assert_eq!(http(relay.worker, "PUT", "/v1/jobs/j-up/results/x.bin", &malformed, b"abc").status, 400);

    let missing_sha = http(relay.worker, "PUT", "/v1/jobs/j-up/results/no-sha.bin", &bearer(&token), b"abcd");
    assert_eq!(missing_sha.status, 400);
    assert!(missing_sha.text().contains("X-Content-SHA256"));
    assert!(!relay.job_dir("j-up").join("results/no-sha.bin").exists());

    let status = http(relay.admin, "GET", "/admin/jobs/j-up/status", &admin_headers(), b"").json();
    assert_eq!(status["results"].as_array().unwrap().len(), 1);
    assert_eq!(status["total_results_bytes"], json!(body.len()));
    assert_eq!(status["revoked"], json!(false));

    let overwrite = put_results(&relay, &token, "j-up", "out/model.bin", b"small");
    assert_eq!(overwrite.status, 200);
    assert_eq!(std::fs::read(&on_disk).unwrap(), b"small");

    let mut no_length = TcpStream::connect(relay.worker).unwrap();
    no_length
        .write_all(format!("PUT /v1/jobs/j-up/results/n.bin HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\n\r\n").as_bytes())
        .unwrap();
    assert_eq!(read_reply(&mut no_length).status, 411);
    let mut chunked = TcpStream::connect(relay.worker).unwrap();
    chunked
        .write_all(format!("PUT /v1/jobs/j-up/results/n.bin HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n").as_bytes())
        .unwrap();
    assert_eq!(read_reply(&mut chunked).status, 411);

    let mut truncated = TcpStream::connect(relay.worker).unwrap();
    let expected_full = digest(&vec![b'x'; 1000]);
    truncated
        .write_all(format!("PUT /v1/jobs/j-up/results/cut.bin HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nContent-Length: 1000\r\nX-Content-SHA256: {expected_full}\r\n\r\n{}", "x".repeat(100)).as_bytes())
        .unwrap();
    truncated.shutdown(Shutdown::Write).unwrap();
    let truncated_reply = read_reply(&mut truncated);
    assert_eq!(truncated_reply.status, 400);
    assert!(truncated_reply.text().contains("upload interrupted"));
    assert!(!relay.job_dir("j-up").join("results/cut.bin").exists());
    assert!(leftover_parts(&relay.job_dir("j-up")).is_empty(), "temp file removed after interrupted upload");

    for reserved in ["x.part", "sha256sums.txt"] {
        assert_eq!(put_results(&relay, &token, "j-up", reserved, b"x").status, 400, "{reserved}");
    }
    relay.stop();
}

#[test]
fn upload_limits_return_413_and_507() {
    let relay = start_relay(|config| config.max_file_bytes = 1024);
    let token = relay.stage("j", json!({}))["token"].as_str().unwrap().to_string();
    assert_eq!(put_results(&relay, &token, "j", "ok.bin", &[7u8; 1024]).status, 200);
    let mut headers = bearer(&token);
    headers.push(("Content-Length", "2048".to_string()));
    assert_eq!(http(relay.worker, "PUT", "/v1/jobs/j/results/big.bin", &headers, b"").status, 413);
    assert!(!relay.job_dir("j").join("results/big.bin").exists());
    relay.stop();

    let starved = start_relay(|config| config.min_free_gb = 1 << 40);
    let token = starved.stage("j", json!({}))["token"].as_str().unwrap().to_string();
    let rejected = put_results(&starved, &token, "j", "x.bin", b"abc");
    assert_eq!(rejected.status, 507);
    assert!(!starved.job_dir("j").join("results/x.bin").exists());
    let mut admin_put = admin_headers();
    admin_put.push(("Content-Length", "3".to_string()));
    admin_put.push(("X-Content-SHA256", digest(b"abc")));
    assert_eq!(http(starved.admin, "PUT", "/admin/jobs/j/staging/y.bin", &admin_put, b"abc").status, 507);
    starved.stop();
}

#[test]
fn path_traversal_and_symlink_escapes_are_rejected() {
    let relay = start_relay(|_| {});
    let token = relay.stage("j", json!({}))["token"].as_str().unwrap().to_string();
    for bad in [
        "../escape.txt",
        "%2e%2e/escape.txt",
        "a/%2E%2E/escape.txt",
        "a/./b.txt",
        "/etc/passwd",
        "a//b.txt",
        "a%5Cb.txt",
        "a%00b.txt",
        "a%0Ab.txt",
        ".",
    ] {
        let reply = http(relay.worker, "PUT", &format!("/v1/jobs/j/results/{bad}"), &bearer(&token), b"x");
        assert_eq!(reply.status, 400, "PUT {bad:?}: {}", reply.text());
        let read = http(relay.worker, "GET", &format!("/v1/jobs/j/staging/{bad}"), &bearer(&token), b"");
        assert_eq!(read.status, 400, "GET {bad:?}");
    }
    assert!(!relay.job_dir("j").join("escape.txt").exists());
    assert!(!relay.job_dir("escape.txt").exists());

    let outside = relay.dir.path.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.txt"), b"top secret").unwrap();
    std::os::unix::fs::symlink(&outside, relay.job_dir("j").join("results/link")).unwrap();
    std::os::unix::fs::symlink(&outside, relay.job_dir("j").join("staging/dirlink")).unwrap();
    std::os::unix::fs::symlink(outside.join("secret.txt"), relay.job_dir("j").join("staging/filelink")).unwrap();

    assert_eq!(put_results(&relay, &token, "j", "link/evil.txt", b"evil").status, 403);
    assert!(!outside.join("evil.txt").exists(), "write must not follow a directory symlink");
    for path in ["staging/filelink", "staging/dirlink/secret.txt"] {
        let reply = http(relay.worker, "GET", &format!("/v1/jobs/j/{path}"), &bearer(&token), b"");
        assert_eq!(reply.status, 403, "{path}");
        assert!(!reply.text().contains("top secret"));
    }
    let manifest = http(relay.worker, "GET", "/v1/jobs/j/manifest", &bearer(&token), b"").json();
    assert_eq!(manifest["staging"], json!([]), "symlinks never appear in manifests");

    std::os::unix::fs::symlink(outside.join("secret.txt"), relay.job_dir("j").join("results/victim.txt")).unwrap();
    assert_eq!(put_results(&relay, &token, "j", "victim.txt", b"overwrite").status, 403);
    assert_eq!(std::fs::read(outside.join("secret.txt")).unwrap(), b"top secret");

    let mut admin_put = admin_headers();
    admin_put.push(("Content-Length", "1".to_string()));
    admin_put.push(("X-Content-SHA256", digest(b"x")));
    assert_eq!(http(relay.admin, "PUT", "/admin/jobs/j/staging/dirlink/evil.txt", &admin_put, b"x").status, 403);
    assert_eq!(http(relay.admin, "PUT", "/admin/jobs/j/staging/%2e%2e/evil.txt", &admin_put, b"x").status, 400);
    relay.stop();
}

#[test]
fn stage_rejects_unsafe_drive_paths_and_reports_rclone_failures_without_minting() {
    let relay = start_relay(|_| {});
    for bad in ["", "/abs", "-flag", "a/../b", "bad\u{7}ctl", ".."] {
        let reply = http(relay.admin, "POST", "/admin/jobs/j/stage", &admin_headers(), json!({"drive_sources": [bad]}).to_string().as_bytes());
        assert_eq!(reply.status, 400, "drive_sources {bad:?}");
        let reply = http(relay.admin, "POST", "/admin/jobs/j/stage", &admin_headers(), json!({"shared_drive_sources": [bad]}).to_string().as_bytes());
        assert_eq!(reply.status, 400, "shared_drive_sources {bad:?}");
    }
    let missing = http(relay.admin, "POST", "/admin/jobs/j/stage", &admin_headers(), json!({"drive_sources": ["does/not/exist"]}).to_string().as_bytes());
    assert_eq!(missing.status, 502);
    assert!(missing.text().contains("rclone copy"));
    let minted: i64 = relay.database().query_row("select count(*) from jobs", [], |row| row.get(0)).unwrap();
    assert_eq!(minted, 0, "a failed stage must not mint a token");
    assert_eq!(http(relay.admin, "POST", "/admin/jobs/bad%20id/stage", &admin_headers(), b"{}").status, 400);
    assert_eq!(http(relay.admin, "POST", "/admin/jobs/j/stage", &admin_headers(), b"{not json").status, 400);
    relay.stop();
}

#[test]
fn admin_staging_upload_status_and_delete() {
    let relay = start_relay(|_| {});
    let mut headers = admin_headers();
    headers.push(("X-Content-SHA256", digest(b"print('hi')")));
    let stored = http(relay.admin, "PUT", "/admin/jobs/j/staging/code/run.py", &headers, b"print('hi')");
    assert_eq!(stored.status, 200, "{}", stored.text());
    let sums = std::fs::read_to_string(relay.job_dir("j").join("staging/sha256sums.txt")).unwrap();
    assert!(sums.contains(&format!("{}  code/run.py", digest(b"print('hi')"))));

    let status = http(relay.admin, "GET", "/admin/jobs/j/status", &admin_headers(), b"").json();
    assert_eq!(status["staging"][0]["path"], "code/run.py");
    assert_eq!(status["total_staging_bytes"], 11);
    assert_eq!(status["expires_at"], Value::Null);

    let token = relay.stage("j", json!({}))["token"].as_str().unwrap().to_string();
    let manifest = http(relay.worker, "GET", "/v1/jobs/j/manifest", &bearer(&token), b"").json();
    assert_eq!(manifest["staging"][0]["path"], "code/run.py");

    let mut wrong = admin_headers();
    wrong.push(("X-Content-SHA256", digest(b"nope")));
    assert_eq!(http(relay.admin, "PUT", "/admin/jobs/j/staging/code/bad.py", &wrong, b"print('hi')").status, 400);

    let admin_no_sha = http(relay.admin, "PUT", "/admin/jobs/j/staging/code/nosha.py", &admin_headers(), b"print('hi')");
    assert_eq!(admin_no_sha.status, 400);
    assert!(admin_no_sha.text().contains("X-Content-SHA256"));
    assert!(!relay.job_dir("j").join("staging/code/nosha.py").exists());

    assert_eq!(http(relay.admin, "DELETE", "/admin/jobs/bad%20id", &admin_headers(), b"").status, 400);
    let deleted = http(relay.admin, "DELETE", "/admin/jobs/j", &admin_headers(), b"");
    assert_eq!(deleted.status, 200);
    assert!(!relay.job_dir("j").exists());
    assert_eq!(http(relay.admin, "GET", "/admin/jobs/j/status", &admin_headers(), b"").status, 404);
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j/manifest", &bearer(&token), b"").status, 401);
    assert_eq!(http(relay.admin, "DELETE", "/admin/jobs/j", &admin_headers(), b"").status, 404);
    relay.stop();
}

#[test]
fn sync_drive_copies_verifies_and_cleans_up_only_after_verification() {
    let relay = start_relay(|_| {});
    let token = relay.stage("j", json!({}))["token"].as_str().unwrap().to_string();
    assert_eq!(put_results(&relay, &token, "j", "model/a.bin", b"weights-a").status, 200);

    for bad in ["../x", "/abs", "-flag", ""] {
        let reply = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": bad}).to_string().as_bytes());
        assert_eq!(reply.status, 400, "{bad:?}");
    }
    assert_eq!(http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), b"{}").status, 400);

    let synced = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j"}).to_string().as_bytes());
    assert_eq!(synced.status, 200, "{}", synced.text());
    let report = synced.json();
    assert_eq!(report["verification"], "hash");
    assert_eq!(report["verified"], json!(true));
    assert_eq!(report["cleaned_up"], json!(false));
    assert_eq!(std::fs::read(relay.drive.join("out/j/model/a.bin")).unwrap(), b"weights-a");
    let sums = std::fs::read_to_string(relay.drive.join("out/j/sha256sums.txt")).unwrap();
    assert!(sums.contains(&format!("{}  model/a.bin", digest(b"weights-a"))));
    assert!(relay.job_dir("j").exists());

    std::fs::write(relay.dir.path.join("hash-unavailable"), b"").unwrap();
    let size_only = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j", "cleanup": true}).to_string().as_bytes()).json();
    assert_eq!(size_only["verification"], "size_only");
    assert_eq!(size_only["verified"], json!(true));
    assert_eq!(size_only["cleaned_up"], json!(false));
    assert!(relay.job_dir("j").exists(), "size_only verification must not auto-delete local files");
    std::fs::remove_file(relay.dir.path.join("hash-unavailable")).unwrap();

    std::fs::write(relay.dir.path.join("hash-unavailable-exit0"), b"").unwrap();
    let crypt_size_only = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j", "cleanup": true}).to_string().as_bytes()).json();
    assert_eq!(crypt_size_only["verification"], "size_only");
    assert_eq!(crypt_size_only["verified"], json!(true));
    assert_eq!(crypt_size_only["cleaned_up"], json!(false));
    assert!(relay.job_dir("j").exists(), "exit-0 no-common-hash must report size_only and not auto-delete");
    std::fs::remove_file(relay.dir.path.join("hash-unavailable-exit0")).unwrap();

    std::fs::write(relay.dir.path.join("hash-mismatch-same-size"), b"").unwrap();
    let corrupted = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j", "cleanup": true}).to_string().as_bytes()).json();
    assert_eq!(corrupted["verification"], "failed");
    assert_eq!(corrupted["verified"], json!(false));
    assert_eq!(corrupted["cleaned_up"], json!(false));
    assert!(relay.job_dir("j").exists(), "same-size checksum mismatch must never fall back to size_only or delete local files");
    std::fs::remove_file(relay.dir.path.join("hash-mismatch-same-size")).unwrap();

    std::fs::write(relay.dir.path.join("check-fails"), b"").unwrap();
    let unverified = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j", "cleanup": true}).to_string().as_bytes()).json();
    assert_eq!(unverified["verification"], "failed");
    assert_eq!(unverified["verified"], json!(false));
    assert_eq!(unverified["cleaned_up"], json!(false));
    assert!(relay.job_dir("j").exists(), "unverified results must never be deleted");
    std::fs::remove_file(relay.dir.path.join("check-fails")).unwrap();

    let cleaned = http(relay.admin, "POST", "/admin/jobs/j/sync-drive", &admin_headers(), json!({"drive_dest": "out/j", "cleanup": true}).to_string().as_bytes()).json();
    assert_eq!(cleaned["cleaned_up"], json!(true));
    assert!(!relay.job_dir("j").exists());
    assert_eq!(http(relay.worker, "GET", "/v1/jobs/j/manifest", &bearer(&token), b"").status, 401);
    relay.stop();
}

#[test]
fn sweeper_removes_jobs_only_after_retention() {
    let relay = start_relay(|config| config.retention_sec = 100);
    relay.stage("j-old", json!({}));
    relay.stage("j-recent", json!({}));
    let now = fornax::util::now_ts() as i64;
    let database = relay.database();
    database.execute("update jobs set expires_at=?1 where job_id='j-old'", params![now - 500]).unwrap();
    database.execute("update jobs set expires_at=?1 where job_id='j-recent'", params![now - 10]).unwrap();
    let removed = sweep_expired(relay.state(), now);
    assert_eq!(removed, 1);
    assert!(!relay.job_dir("j-old").exists());
    assert!(relay.job_dir("j-recent").exists());
    let remaining: i64 = database.query_row("select count(*) from jobs", [], |row| row.get(0)).unwrap();
    assert_eq!(remaining, 1);
    assert_eq!(sweep_expired(relay.state(), now + 1000), 1);
    assert!(!relay.job_dir("j-recent").exists());
    relay.stop();
}

fn run_helper(relay: &Relay, args: &[&str], token: &str, job_id: &str) -> (i32, Value) {
    let script = relay.dir.path.join("fornax_transfer.py");
    std::fs::write(&script, fornax::relay_helper::TRANSFER_HELPER_PY).unwrap();
    let output = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .args(args)
        .env("FORNAX_RELAY_URL", format!("http://{}", relay.worker))
        .env("FORNAX_RELAY_TOKEN", token)
        .env("FORNAX_RELAY_JOB_ID", job_id)
        .env("FORNAX_RELAY_CONFIG", relay.dir.path.join("absent-config.json"))
        .output()
        .expect("python3 available");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let parsed = serde_json::from_str(stdout.lines().last().unwrap_or("{}")).unwrap_or_else(|_| json!({"raw": stdout}));
    assert!(!String::from_utf8_lossy(&output.stderr).contains(token), "helper must never print the token");
    (output.status.code().unwrap_or(-1), parsed)
}

#[test]
fn python_helper_pulls_with_resume_and_pushes_against_a_real_relay() {
    let relay = start_relay(|_| {});
    let big = pseudo_random(2 * 1024 * 1024 + 99, 11);
    relay.put_drive_file("job/config/train.yaml", b"lr: 0.1\n");
    relay.put_drive_file("job/data/big.bin", &big);
    relay.put_drive_file("job/data/with space+plus/é.txt", b"unicode name");
    relay.put_drive_file("models/base/weights.bin", b"shared-weights");
    let staged = relay.stage("j-py", json!({"drive_sources": ["job"], "shared_drive_sources": ["models/base"]}));
    let token = staged["token"].as_str().unwrap().to_string();

    let destination = relay.dir.path.join("vm/data");
    std::fs::create_dir_all(destination.join("data")).unwrap();
    let half = big.len() / 2;
    std::fs::write(destination.join("data/big.bin.part"), &big[..half]).unwrap();

    let (code, report) = run_helper(&relay, &["pull", destination.to_str().unwrap(), "--workers", "3"], &token, "j-py");
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["ok"], json!(true));
    assert_eq!(report["totals"]["resumed_bytes"], json!(half), "HTTP Range resume reused the partial download");
    assert_eq!(std::fs::read(destination.join("data/big.bin")).unwrap(), big);
    assert_eq!(std::fs::read(destination.join("config/train.yaml")).unwrap(), b"lr: 0.1\n");
    assert_eq!(std::fs::read(destination.join("data/with space+plus/é.txt")).unwrap(), b"unicode name");
    assert_eq!(std::fs::read(destination.join("shared/models/base/weights.bin")).unwrap(), b"shared-weights");
    assert!(leftover_parts(&destination).is_empty());

    let (code, again) = run_helper(&relay, &["pull", destination.to_str().unwrap()], &token, "j-py");
    assert_eq!(code, 0);
    assert_eq!(again["totals"]["files"].as_u64().unwrap_or(0), 0, "second pull skips verified files: {again}");
    assert!(again["totals"]["skipped"].as_u64().unwrap() >= 4);

    let corrupt_destination = relay.dir.path.join("vm/corrupt");
    std::fs::create_dir_all(corrupt_destination.join("data")).unwrap();
    std::fs::write(corrupt_destination.join("data/big.bin.part"), pseudo_random(half, 99)).unwrap();
    let (code, healed) = run_helper(&relay, &["pull", corrupt_destination.to_str().unwrap(), "--skip-shared"], &token, "j-py");
    assert_eq!(code, 0, "{healed}");
    assert_eq!(std::fs::read(corrupt_destination.join("data/big.bin")).unwrap(), big, "corrupt partial is discarded and re-downloaded");
    assert!(!corrupt_destination.join("shared").exists());

    let outputs = relay.dir.path.join("vm/out");
    std::fs::create_dir_all(outputs.join("ckpt/step1")).unwrap();
    let checkpoint = pseudo_random(3 * 1024 * 1024 + 5, 21);
    std::fs::write(outputs.join("ckpt/step1/model.safetensors"), &checkpoint).unwrap();
    std::fs::write(outputs.join("metrics.json"), b"{\"loss\": 0.1}").unwrap();
    std::os::unix::fs::symlink("/etc/hosts", outputs.join("link-is-skipped")).unwrap();
    let (code, pushed) = run_helper(&relay, &["push", outputs.to_str().unwrap(), "--workers", "2"], &token, "j-py");
    assert_eq!(code, 0, "{pushed}");
    assert_eq!(pushed["totals"]["files"], 2);
    let results = relay.job_dir("j-py").join("results");
    assert_eq!(std::fs::read(results.join("ckpt/step1/model.safetensors")).unwrap(), checkpoint);
    assert_eq!(std::fs::read(results.join("metrics.json")).unwrap(), b"{\"loss\": 0.1}");
    assert!(!results.join("link-is-skipped").exists());

    let (code, denied) = run_helper(&relay, &["pull", relay.dir.path.join("vm/denied").to_str().unwrap()], "frx_0000000000000000000000000000000000000000", "j-py");
    assert_eq!(code, 1);
    assert_eq!(denied["ok"], json!(false));
    relay.stop();
}

#[test]
fn python_helper_reads_the_vm_config_file_and_refuses_plain_http_to_public_hosts() {
    let relay = start_relay(|_| {});
    relay.put_drive_file("src/a.txt", b"from config file");
    let token = relay.stage("j-cfg", json!({"drive_sources": ["src"]}))["token"].as_str().unwrap().to_string();
    let config_path = relay.dir.path.join("relay-config.json");
    std::fs::write(&config_path, fornax::relay_helper::render_relay_config(&format!("http://{}", relay.worker), &token, "j-cfg")).unwrap();
    let script = relay.dir.path.join("fornax_transfer.py");
    std::fs::write(&script, fornax::relay_helper::TRANSFER_HELPER_PY).unwrap();
    let destination = relay.dir.path.join("vm/cfg");
    let output = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .args(["pull", destination.to_str().unwrap()])
        .env("FORNAX_RELAY_CONFIG", &config_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
    assert_eq!(std::fs::read(destination.join("a.txt")).unwrap(), b"from config file");

    let refused = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .args(["pull", destination.to_str().unwrap()])
        .env("FORNAX_RELAY_URL", "http://203.0.113.9:8768")
        .env("FORNAX_RELAY_TOKEN", "frx_x")
        .env("FORNAX_RELAY_JOB_ID", "j")
        .env("FORNAX_RELAY_CONFIG", relay.dir.path.join("absent.json"))
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stdout).contains("plain http"));
    relay.stop();
}

#[test]
fn preserve_shared_keeps_prefixes_without_rclone_and_rotates_token() {
    let mut rclone_log_path = PathBuf::new();
    let relay = start_relay(|config| {
        let base_dir = config.data_dir.parent().unwrap().to_path_buf();
        let original_rclone = PathBuf::from(&config.rclone_bin);
        let log_path = base_dir.join("rclone.log");
        let wrapper = base_dir.join("rclone-logged");
        std::fs::write(
            &wrapper,
            format!(
                "#!/bin/bash\necho \"$@\" >> \"{}\"\nexec \"{}\" \"$@\"\n",
                log_path.display(),
                original_rclone.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
        config.rclone_bin = wrapper.to_string_lossy().into_owned();
        rclone_log_path = log_path;
    });
    relay.put_drive_file("job-data/train.csv", b"a,b\n1,2\n");
    relay.put_drive_file("models/base/config.json", b"{\"layers\": 4}");

    let first = relay.stage(
        "j-ps",
        json!({"drive_sources": ["job-data"], "shared_drive_sources": ["models/base"]}),
    );
    let first_token = first["token"].as_str().unwrap().to_string();
    assert_eq!(first["shared_prefixes"], json!(["models/base"]));
    assert_eq!(first["manifest"]["shared"][0]["path"], "models/base/config.json");
    let logged_after_first = std::fs::read_to_string(&rclone_log_path).unwrap();
    let first_call_count = logged_after_first.lines().count();
    let first_copy_count = logged_after_first.lines().filter(|line| line.starts_with("copy ")).count();
    assert_eq!(first_copy_count, 2);

    let second = relay.stage("j-ps", json!({"preserve_shared": true}));
    let second_token = second["token"].as_str().unwrap().to_string();
    assert_ne!(second_token, first_token);
    assert_eq!(second["shared_prefixes"], json!(["models/base"]));
    assert_eq!(second["manifest"]["shared"][0]["path"], "models/base/config.json");
    let logged_after_second = std::fs::read_to_string(&rclone_log_path).unwrap();
    assert_eq!(logged_after_second.lines().count(), first_call_count, "{logged_after_second}");

    let old_reply = http(relay.worker, "GET", "/v1/jobs/j-ps/manifest", &bearer(&first_token), &[]);
    assert_eq!(old_reply.status, 401, "{}", old_reply.text());

    let new_reply = http(relay.worker, "GET", "/v1/jobs/j-ps/manifest", &bearer(&second_token), &[]);
    assert_eq!(new_reply.status, 200, "{}", new_reply.text());
    let manifest = new_reply.json();
    assert_eq!(manifest["shared"][0]["path"], "models/base/config.json");
    relay.stop();
}
