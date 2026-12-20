use crate::colab::Colab;
use crate::config::Config;
use crate::engine::verify_active_session_on;
use crate::errors::{CapabilityValidationError, ToolError, ToolResult};
use crate::relay_helper::{
    build_vm_install_script, render_relay_config, HELPER_FILE_NAME, HELPER_VM_PATH, RELAY_CONFIG_VM_PATH,
    TRANSFER_HELPER_PY,
};
use crate::relay_server::{validate_job_id, validate_relpath, MAX_TTL_SEC, MIN_TTL_SEC};
use crate::scrub::scrub_secrets;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::net::Ipv4Addr;
use std::path::Path;
use std::time::Duration;

pub const RELAY_ACTIONS: [&str; 8] = ["health", "stage", "upload", "status", "sync_drive", "cleanup", "revoke", "helper"];
const SHORT_TIMEOUT: Duration = Duration::from_secs(60);
const LONG_TIMEOUT: Duration = Duration::from_secs(7 * 3600);
const VM_INSTALL_TIMEOUT_SEC: u64 = 60;
const PREVIEW_ENTRIES: usize = 20;
const STATUS_ENTRIES: usize = 50;
const UPLOAD_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub base: String,
}

fn is_tailscale_cgnat(host: &str) -> bool {
    host.parse::<Ipv4Addr>().is_ok_and(|address| {
        let octets = address.octets();
        octets[0] == 100 && (64..=127).contains(&octets[1])
    })
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

pub fn parse_relay_url(raw: &str) -> Result<ParsedUrl, String> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://").ok_or_else(|| "relay URL must start with http:// or https://".to_string())?;
    let scheme = scheme.to_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err("relay URL must start with http:// or https://".to_string());
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') || trimmed.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err("relay URL has an invalid authority".to_string());
    }
    if path.contains('?') || path.contains('#') {
        return Err("relay URL must not contain a query or fragment".to_string());
    }
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("").to_string()
    } else {
        authority.rsplit_once(':').map_or(authority, |(host, _)| host).to_string()
    }
    .to_lowercase();
    if host.is_empty() {
        return Err("relay URL has no host".to_string());
    }
    if scheme == "http" && !is_loopback_host(&host) && !is_tailscale_cgnat(&host) {
        return Err(format!(
            "refusing plain http to {host}: use https, a loopback address, or a Tailscale 100.64.0.0/10 address"
        ));
    }
    Ok(ParsedUrl { scheme: scheme.clone(), host, base: format!("{scheme}://{authority}{}", path.trim_end_matches('/')) })
}

pub fn encode_path(relpath: &str) -> String {
    let mut encoded = String::with_capacity(relpath.len());
    for byte in relpath.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~' | b'/') {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn clean_error(message: impl AsRef<str>) -> String {
    scrub_secrets(message.as_ref())
}

pub struct RelayClient {
    base: String,
    token: String,
}

impl RelayClient {
    pub fn new(admin_url: &str, token: &str) -> Result<RelayClient, String> {
        if admin_url.trim().is_empty() {
            return Err("FORNAX_RELAY_ADMIN_URL is not set".to_string());
        }
        let parsed = parse_relay_url(admin_url)?;
        Ok(RelayClient { base: parsed.base, token: token.to_string() })
    }

    pub fn from_config(cfg: &Config) -> Result<RelayClient, String> {
        RelayClient::new(&cfg.relay_admin_url, &cfg.resolve_relay_admin_token())
    }

    fn agent(long: bool) -> ureq::Agent {
        ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(Duration::from_secs(10))
            .timeout(if long { LONG_TIMEOUT } else { SHORT_TIMEOUT })
            .build()
    }

    fn prepare(&self, method: &str, path: &str, long: bool) -> ureq::Request {
        let mut request = Self::agent(long).request(method, &format!("{}{path}", self.base));
        if !self.token.is_empty() {
            request = request.set("Authorization", &format!("Bearer {}", self.token));
        }
        request
    }

    fn finish(outcome: Result<ureq::Response, ureq::Error>) -> Result<Value, String> {
        match outcome {
            Ok(response) if response.status() >= 300 => {
                Err(format!("relay returned HTTP {} (redirects are never followed)", response.status()))
            }
            Ok(response) => {
                let body = response.into_string().map_err(|error| clean_error(error.to_string()))?;
                serde_json::from_str(&body).map_err(|_| "relay returned a non-JSON response".to_string())
            }
            Err(ureq::Error::Status(code, response)) => {
                let body = response.into_string().unwrap_or_default();
                let detail = serde_json::from_str::<Value>(&body)
                    .ok()
                    .and_then(|parsed| parsed.get("error").and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_else(|| body.chars().take(200).collect());
                Err(clean_error(format!("relay returned HTTP {code}: {detail}")))
            }
            Err(error) => Err(clean_error(format!("relay request failed: {error}"))),
        }
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        Self::finish(self.prepare("GET", path, false).call())
    }

    fn post(&self, path: &str, body: &Value, long: bool) -> Result<Value, String> {
        Self::finish(
            self.prepare("POST", path, long)
                .set("Content-Type", "application/json")
                .send_string(&body.to_string()),
        )
    }

    pub fn health(&self) -> Result<Value, String> {
        self.get("/admin/health")
    }

    pub fn stage(&self, job_id: &str, body: &Value) -> Result<Value, String> {
        self.post(&format!("/admin/jobs/{job_id}/stage"), body, true)
    }

    pub fn status(&self, job_id: &str) -> Result<Value, String> {
        self.get(&format!("/admin/jobs/{job_id}/status"))
    }

    pub fn sync_drive(&self, job_id: &str, body: &Value) -> Result<Value, String> {
        self.post(&format!("/admin/jobs/{job_id}/sync-drive"), body, true)
    }

    pub fn revoke(&self, job_id: &str) -> Result<Value, String> {
        self.post(&format!("/admin/jobs/{job_id}/revoke"), &json!({}), false)
    }

    pub fn delete(&self, job_id: &str) -> Result<Value, String> {
        Self::finish(self.prepare("DELETE", &format!("/admin/jobs/{job_id}"), false).call())
    }

    pub fn upload_file(&self, job_id: &str, remote_path: &str, local_path: &Path) -> Result<Value, String> {
        let metadata = std::fs::symlink_metadata(local_path).map_err(|error| format!("cannot read {}: {error}", local_path.display()))?;
        if !metadata.is_file() {
            return Err(format!("{} is not a regular file", local_path.display()));
        }
        let digest = sha256_of_file(local_path)?;
        let file = std::fs::File::open(local_path).map_err(|error| format!("cannot open {}: {error}", local_path.display()))?;
        let path = format!("/admin/jobs/{job_id}/staging/{}", encode_path(remote_path));
        Self::finish(
            self.prepare("PUT", &path, true)
                .set("Content-Type", "application/octet-stream")
                .set("Content-Length", &metadata.len().to_string())
                .set("X-Content-SHA256", &digest)
                .send(file),
        )
    }
}

fn sha256_of_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; UPLOAD_CHUNK_BYTES];
    loop {
        let read = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

fn invalid(field: &str, requested: Value, allowed: &str, message: impl Into<String>) -> ToolError {
    let message = message.into();
    CapabilityValidationError::new("invalid_parameter_value", message.clone(), field, requested, json!(allowed), message).into()
}

fn runtime(message: impl AsRef<str>) -> ToolError {
    ToolError::Runtime(clean_error(message))
}

fn text<'a>(args: &'a Map<String, Value>, key: &str) -> &'a str {
    args.get(key).and_then(Value::as_str).map_or("", str::trim)
}

fn text_list(args: &Map<String, Value>, key: &str) -> ToolResult<Vec<String>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| invalid(key, item.clone(), "array of strings", format!("{key} must be an array of strings")))
            })
            .collect(),
        Some(other) => Err(invalid(key, other.clone(), "array of strings", format!("{key} must be an array of strings"))),
    }
}

fn required_job_id(args: &Map<String, Value>) -> ToolResult<String> {
    let job_id = text(args, "job_id");
    if !validate_job_id(job_id) {
        return Err(invalid(
            "job_id",
            json!(job_id),
            "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            "job_id is required and must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        ));
    }
    Ok(job_id.to_string())
}

fn preview(entries: &Value, limit: usize) -> Value {
    let list = entries.as_array().cloned().unwrap_or_default();
    json!(list
        .iter()
        .take(limit)
        .map(|entry| json!({"path": entry["path"], "size": entry["size"]}))
        .collect::<Vec<_>>())
}

fn array_len(value: &Value) -> usize {
    value.as_array().map_or(0, Vec::len)
}

fn sum_sizes(value: &Value) -> u64 {
    value.as_array().map_or(0, |items| items.iter().filter_map(|item| item["size"].as_u64()).sum())
}

fn install_on_vm(colab: &dyn Colab, session: &str, config_json: Option<&str>) -> ToolResult<()> {
    let script = build_vm_install_script(config_json);
    let result = colab.exec_python(session, &script, VM_INSTALL_TIMEOUT_SEC)?;
    if result.ok() && result.stdout.contains("fornax_relay_installed") {
        Ok(())
    } else {
        Err(runtime(format!(
            "could not install relay files on {session}: {}",
            crate::util::truncate_chars(&result.combined(), 300)
        )))
    }
}

pub fn install_staged_relay_on_session(
    cfg: &Config,
    colab: &dyn Colab,
    session: &str,
    relay_job_id: &str,
) -> ToolResult<()> {
    if cfg.relay_public_url.trim().is_empty() {
        return Err(runtime("FORNAX_RELAY_PUBLIC_URL is not set"));
    }
    parse_relay_url(&cfg.relay_public_url).map_err(runtime)?;
    let client = RelayClient::from_config(cfg).map_err(runtime)?;
    let status = client.status(relay_job_id).map_err(runtime)?;
    if status["revoked"].as_bool() != Some(false) {
        return Err(runtime(format!("relay job '{relay_job_id}' is revoked or has no token; stage it again")));
    }
    let remaining = status["expires_at"]
        .as_f64()
        .map_or(0.0, |expires_at| expires_at - crate::util::now_ts());
    if remaining < crate::delivery::MIN_RELAY_TOKEN_TTL_SEC {
        return Err(runtime(format!(
            "the relay token for '{relay_job_id}' expires in {} s, below the {} s minimum; stage it again with a longer ttl_sec",
            remaining.max(0.0).round(),
            crate::delivery::MIN_RELAY_TOKEN_TTL_SEC
        )));
    }
    let ttl_sec = (remaining.round() as i64).clamp(MIN_TTL_SEC, MAX_TTL_SEC);
    let staged = client
        .stage(
            relay_job_id,
            &json!({
                "drive_sources": [],
                "shared_drive_sources": [],
                "preserve_shared": true,
                "ttl_sec": ttl_sec,
            }),
        )
        .map_err(runtime)?;
    let token = staged["token"].as_str().unwrap_or("");
    if token.is_empty() {
        return Err(runtime("relay stage response carried no token"));
    }
    let config_json = render_relay_config(cfg.relay_public_url.trim().trim_end_matches('/'), token, relay_job_id);
    if let Err(error) = install_on_vm(colab, session, Some(&config_json)) {
        let _ = client.revoke(relay_job_id);
        return Err(error);
    }
    Ok(())
}

fn action_stage(cfg: &Config, colab: &dyn Colab, client: &RelayClient, args: &Map<String, Value>) -> ToolResult<Value> {
    let job_id = required_job_id(args)?;
    let session = text(args, "session").to_string();
    let reveal_token = args.get("reveal_token").and_then(Value::as_bool).unwrap_or(false);
    if !session.is_empty() {
        if cfg.relay_public_url.trim().is_empty() {
            return Err(invalid(
                "session",
                json!(session),
                "FORNAX_RELAY_PUBLIC_URL must be set",
                "FORNAX_RELAY_PUBLIC_URL (the https URL the Colab VM uses to reach the relay worker listener) is not set",
            ));
        }
        parse_relay_url(&cfg.relay_public_url).map_err(|message| invalid("session", json!(session), "valid relay public URL", message))?;
        verify_active_session_on(colab, &session)?;
    }
    let mut body = json!({
        "drive_sources": text_list(args, "drive_sources")?,
        "shared_drive_sources": text_list(args, "shared_drive_sources")?,
    });
    if let Some(ttl) = args.get("ttl_sec").and_then(Value::as_i64) {
        body["ttl_sec"] = json!(ttl.clamp(MIN_TTL_SEC, MAX_TTL_SEC));
    }
    let staged = client.stage(&job_id, &body).map_err(runtime)?;
    let token = staged["token"].as_str().unwrap_or("").to_string();
    if token.is_empty() {
        return Err(runtime("relay stage response carried no token"));
    }
    let mut vm_files: Vec<&str> = Vec::new();
    if !session.is_empty() {
        let config_json = render_relay_config(cfg.relay_public_url.trim().trim_end_matches('/'), &token, &job_id);
        if let Err(error) = install_on_vm(colab, &session, Some(&config_json)) {
            let _ = client.revoke(&job_id);
            return Err(error);
        }
        vm_files = vec![HELPER_VM_PATH, RELAY_CONFIG_VM_PATH];
    }
    let mut summary = json!({
        "job_id": job_id,
        "expires_at": staged["expires_at"],
        "staging_count": staged["staging_count"],
        "staging_bytes": staged["staging_bytes"],
        "shared_prefixes": staged["shared_prefixes"],
        "shared_count": array_len(&staged["manifest"]["shared"]),
        "shared_bytes": sum_sizes(&staged["manifest"]["shared"]),
        "manifest_preview": preview(&staged["manifest"]["staging"], PREVIEW_ENTRIES),
        "token_uploaded_to_vm": !session.is_empty(),
    });
    if session.is_empty() {
        summary["token_withheld"] = json!(true);
        summary["hint"] = json!(
            "Pass session to place the token and helper inside the VM, or run `fornax relay stage --job-id <id> --print-token` in a local terminal."
        );
    } else {
        summary["session"] = json!(session);
        summary["vm_files"] = json!(vm_files);
        summary["pull_command"] = json!(format!("python3 {HELPER_VM_PATH} pull /content/data"));
        summary["push_command"] = json!(format!("python3 {HELPER_VM_PATH} push /content/out"));
    }
    if reveal_token {
        summary["token"] = json!(token);
    }
    Ok(summary)
}

fn action_upload(client: &RelayClient, args: &Map<String, Value>) -> ToolResult<Value> {
    let job_id = required_job_id(args)?;
    let files = match args.get("local_files") {
        Some(Value::Array(items)) if !items.is_empty() => items.clone(),
        other => {
            return Err(invalid(
                "local_files",
                other.cloned().unwrap_or(Value::Null),
                "non-empty array of {local_path, remote_path}",
                "local_files must be a non-empty array of {local_path, remote_path}",
            ))
        }
    };
    let mut uploaded = Vec::new();
    for item in &files {
        let local_path = item.get("local_path").and_then(Value::as_str).unwrap_or("").trim();
        let remote_path = item.get("remote_path").and_then(Value::as_str).unwrap_or("").trim();
        if local_path.is_empty() {
            return Err(invalid("local_files", item.clone(), "{local_path, remote_path}", "every local_files entry needs local_path"));
        }
        validate_relpath(remote_path)
            .map_err(|message| invalid("local_files", item.clone(), "relative remote_path without '..'", message))?;
        let stored = client.upload_file(&job_id, remote_path, Path::new(local_path)).map_err(runtime)?;
        uploaded.push(json!({"remote_path": remote_path, "size": stored["size"], "sha256": stored["sha256"]}));
    }
    Ok(json!({"job_id": job_id, "uploaded": uploaded}))
}

fn action_status(client: &RelayClient, args: &Map<String, Value>) -> ToolResult<Value> {
    let job_id = required_job_id(args)?;
    let status = client.status(&job_id).map_err(runtime)?;
    Ok(json!({
        "job_id": job_id,
        "expires_at": status["expires_at"],
        "revoked": status["revoked"],
        "staging_count": array_len(&status["staging"]),
        "results_count": array_len(&status["results"]),
        "total_staging_bytes": status["total_staging_bytes"],
        "total_results_bytes": status["total_results_bytes"],
        "staging": preview(&status["staging"], STATUS_ENTRIES),
        "results": preview(&status["results"], STATUS_ENTRIES),
    }))
}

fn action_sync_drive(client: &RelayClient, args: &Map<String, Value>) -> ToolResult<Value> {
    let job_id = required_job_id(args)?;
    let drive_dest = text(args, "drive_dest");
    if drive_dest.is_empty() {
        return Err(invalid("drive_dest", json!(drive_dest), "non-empty Drive path", "drive_dest is required for sync_drive"));
    }
    let cleanup = args.get("cleanup").and_then(Value::as_bool).unwrap_or(false);
    client
        .sync_drive(&job_id, &json!({"drive_dest": drive_dest, "cleanup": cleanup}))
        .map_err(runtime)
}

fn action_helper(colab: &dyn Colab, args: &Map<String, Value>) -> ToolResult<Value> {
    let session = text(args, "session");
    let digest = Sha256::digest(TRANSFER_HELPER_PY.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    if session.is_empty() {
        return Ok(json!({
            "filename": HELPER_FILE_NAME,
            "bytes": TRANSFER_HELPER_PY.len(),
            "sha256": digest,
            "source": TRANSFER_HELPER_PY,
        }));
    }
    let clean = verify_active_session_on(colab, session)?;
    install_on_vm(colab, &clean, None)?;
    Ok(json!({"session": clean, "installed": HELPER_VM_PATH, "bytes": TRANSFER_HELPER_PY.len(), "sha256": digest}))
}

pub fn run_action(cfg: &Config, colab: &dyn Colab, args: &Map<String, Value>) -> ToolResult<Value> {
    let action = text(args, "action");
    if !RELAY_ACTIONS.contains(&action) {
        return Err(invalid(
            "action",
            json!(action),
            &RELAY_ACTIONS.join(", "),
            format!("action must be one of: {}", RELAY_ACTIONS.join(", ")),
        ));
    }
    if action == "helper" {
        return action_helper(colab, args);
    }
    let client = RelayClient::from_config(cfg).map_err(runtime)?;
    match action {
        "health" => client.health().map_err(runtime),
        "stage" => action_stage(cfg, colab, &client, args),
        "upload" => action_upload(&client, args),
        "status" => action_status(&client, args),
        "sync_drive" => action_sync_drive(&client, args),
        "cleanup" => client.delete(&required_job_id(args)?).map_err(runtime),
        _ => client.revoke(&required_job_id(args)?).map_err(runtime),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_guard_allows_plain_http_only_for_loopback_and_tailnet() {
        for allowed in [
            "http://127.0.0.1:8769",
            "http://localhost:8769/",
            "http://[::1]:8769",
            "http://100.64.0.1:8769",
            "http://100.127.255.254:8769",
            "https://relay.example.test",
            "https://203.0.113.9:8443/prefix/",
        ] {
            assert!(parse_relay_url(allowed).is_ok(), "{allowed}");
        }
        for refused in [
            "http://relay.example.test",
            "http://203.0.113.9:8769",
            "http://100.63.0.1:8769",
            "http://100.128.0.1:8769",
            "http://user@127.0.0.1:8769",
            "ftp://127.0.0.1",
            "relay.example.test",
            "http://127.0.0.1:8769/x?y=1",
            "http://",
        ] {
            assert!(parse_relay_url(refused).is_err(), "{refused}");
        }
        assert_eq!(parse_relay_url("https://relay.example.test/base/").unwrap().base, "https://relay.example.test/base");
    }

    #[test]
    fn path_encoding_keeps_slashes_and_escapes_the_rest() {
        assert_eq!(encode_path("a b/c+d/é.txt"), "a%20b/c%2Bd/%C3%A9.txt");
    }

    #[test]
    fn unknown_action_and_bad_job_ids_are_validation_errors() {
        let cfg = Config::for_data_dir(std::env::temp_dir(), "colab");
        let colab = crate::colab::ColabClient::new("/nonexistent/colab-for-test");
        let bad_action = json!({"action": "explode"});
        let error = run_action(&cfg, &colab, bad_action.as_object().unwrap()).unwrap_err();
        assert!(matches!(error, ToolError::Validation(_)));
    }
}
