use crate::config::T3_LOGIN_KEYCHAIN_SERVICE;
use crate::http::constant_time_eq;
use crate::scrub::scrub_secrets;
use crate::secrets::{self, configured_reference};
use crate::util::{iso_utc, now_ts, random_hex, run_process, truncate_chars};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_T3_ORIGIN: &str = "http://127.0.0.1:3773";
pub const T3_MCP_PROTOCOL_VERSION: &str = "2025-06-18";
pub const T3_OAUTH_SCOPE: &str = "orchestration:read orchestration:operate";
pub const T3_EXPIRY_WARNING_SEC: f64 = 3.0 * 86_400.0;
pub const T3_LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const MCP_TIMEOUT: Duration = Duration::from_secs(15);
const OAUTH_TIMEOUT: Duration = Duration::from_secs(15);
const KEYCHAIN_HIT_TTL: Duration = Duration::from_secs(60);
const KEYCHAIN_MISS_TTL: Duration = Duration::from_secs(5);
const KEYCHAIN_SECURITY_TIMEOUT: Duration = Duration::from_secs(5);
const ONEPASSWORD_TIMEOUT: Duration = Duration::from_secs(10);
const KEYCHAIN_REFRESH_WAIT: Duration = Duration::from_secs(10);
const KEYCHAIN_REFRESH_READS: u32 = 3;
const MAX_THREAD_ID_LEN: usize = 200;
const KEYCHAIN_ACCOUNT: &str = "fornax";

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NotifyThread(String);

impl NotifyThread {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_THREAD_ID_LEN {
            return Err("T3 thread id must be 1..=200 characters matching ^[A-Za-z0-9:%._-]{1,200}$".to_string());
        }
        if !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b':' | b'%' | b'.' | b'_' | b'-'))
        {
            return Err("T3 thread id contains unsupported characters".to_string());
        }
        Ok(NotifyThread(trimmed.to_string()))
    }

    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("T3CODE_THREAD_ID").ok()?;
        if raw.trim().is_empty() {
            return None;
        }
        match NotifyThread::parse(&raw) {
            Ok(thread) => Some(thread),
            Err(error) => {
                eprintln!("fornax ignored invalid T3CODE_THREAD_ID: {error}");
                None
            }
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, PartialEq)]
pub struct T3Login {
    pub origin: String,
    pub client_id: String,
    pub access_token: String,
    pub expires_at: f64,
}

impl fmt::Debug for T3Login {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("T3Login")
            .field("origin", &self.origin)
            .field("client_id", &self.client_id)
            .field("access_token", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

impl T3Login {
    pub fn to_json(&self) -> Value {
        json!({
            "origin": self.origin,
            "client_id": self.client_id,
            "access_token": self.access_token,
            "expires_at": self.expires_at,
        })
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        let origin = parse_t3_origin(value.get("origin")?.as_str()?).ok()?;
        let client_id = value.get("client_id")?.as_str()?.trim().to_string();
        let access_token = value.get("access_token")?.as_str()?.to_string();
        let expires_at = value.get("expires_at")?.as_f64().filter(|ts| ts.is_finite())?;
        if client_id.is_empty() || access_token.is_empty() || has_control_chars(&client_id) || has_control_chars(&access_token) {
            return None;
        }
        Some(T3Login { origin, client_id, access_token, expires_at })
    }

    pub fn mcp_url(&self) -> String {
        format!("{}/mcp", self.origin.trim_end_matches('/'))
    }

    pub fn fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.origin.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.client_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.access_token.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.expires_at.to_bits().to_le_bytes());
        hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

fn has_control_chars(text: &str) -> bool {
    text.chars().any(char::is_control)
}

#[derive(Debug, Clone, PartialEq)]
pub enum T3LoginState {
    Missing,
    Expired { expired_at: f64 },
    Rejected,
    Valid { expires_at: f64, days_left: f64 },
}

impl T3LoginState {
    pub fn from_login(login: Option<&T3Login>, now: f64) -> Self {
        let Some(login) = login else {
            return T3LoginState::Missing;
        };
        if login.expires_at <= now {
            return T3LoginState::Expired { expired_at: login.expires_at };
        }
        let days_left = (((login.expires_at - now) / 86_400.0) * 10.0).round() / 10.0;
        T3LoginState::Valid { expires_at: login.expires_at, days_left }
    }

    pub fn is_valid(&self) -> bool {
        matches!(self, T3LoginState::Valid { .. })
    }

    pub fn overview_value(&self) -> Value {
        match self {
            T3LoginState::Missing => json!("missing"),
            T3LoginState::Expired { .. } => json!("expired"),
            T3LoginState::Rejected => json!("rejected"),
            T3LoginState::Valid { days_left, .. } => json!(days_left),
        }
    }

    pub fn attention_entry(&self) -> Option<Value> {
        match self {
            T3LoginState::Missing => Some(json!({
                "why": "t3_login_missing",
                "action": "run fornax t3-login",
            })),
            T3LoginState::Expired { .. } => Some(json!({
                "why": "t3_login_expired",
                "action": "run fornax t3-login",
            })),
            T3LoginState::Rejected => Some(json!({
                "why": "t3_login_rejected",
                "action": "run fornax t3-login",
            })),
            T3LoginState::Valid { expires_at: _, days_left } if *days_left <= 3.0 => Some(json!({
                "why": "t3_login_expiring",
                "days_left": days_left,
                "action": "run fornax t3-login",
            })),
            T3LoginState::Valid { .. } => None,
        }
    }

    pub fn status_json(&self) -> Value {
        match self {
            T3LoginState::Missing => json!({"state": "missing", "days_left": null}),
            T3LoginState::Expired { expired_at } => json!({
                "state": "expired",
                "days_left": 0.0,
                "expires_at": iso_utc(*expired_at),
            }),
            T3LoginState::Rejected => json!({"state": "rejected", "days_left": null}),
            T3LoginState::Valid { expires_at, days_left } => json!({
                "state": "valid",
                "days_left": days_left,
                "expires_at": iso_utc(*expires_at),
            }),
        }
    }
}

pub trait T3LoginStore: Send + Sync {
    fn load(&self) -> Option<T3Login>;
    fn save(&self, login: &T3Login) -> Result<(), String>;
    fn invalidate(&self) {}
}

struct CachedT3Login {
    fetched_at: Instant,
    login: Option<T3Login>,
}

#[derive(Default)]
struct KeychainCacheState {
    entry: Option<CachedT3Login>,
    refused: Option<T3Login>,
    mutations: u64,
    refreshing: bool,
    waiters: usize,
}

struct RefreshGuard<'a> {
    store: &'a StoredT3LoginStore,
    finished: bool,
}

impl Drop for RefreshGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.store.cache_state().refreshing = false;
            self.store.refreshed.notify_all();
        }
    }
}

fn succeeded(output: &crate::util::RunOutput) -> bool {
    !output.spawn_failed && !output.timed_out && output.code == Some(0)
}

type SecurityRunner = Arc<dyn Fn(&[String], Option<&str>, Duration) -> crate::util::RunOutput + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LoginItem {
    Keychain { service: String },
    OnePassword { reference: String },
    Unusable { reason: String },
}

impl LoginItem {
    fn configured() -> Self {
        match configured_reference("FORNAX_T3_LOGIN") {
            Ok(Some(reference)) => LoginItem::OnePassword { reference },
            Ok(None) => LoginItem::Keychain { service: T3_LOGIN_KEYCHAIN_SERVICE.to_string() },
            Err(reason) => LoginItem::Unusable { reason },
        }
    }

    fn program(&self) -> String {
        match self {
            LoginItem::Keychain { .. } => "security".to_string(),
            LoginItem::OnePassword { .. } | LoginItem::Unusable { .. } => secrets::op_binary(),
        }
    }

    fn label(&self) -> &'static str {
        match self {
            LoginItem::Keychain { .. } => "Keychain",
            LoginItem::OnePassword { .. } | LoginItem::Unusable { .. } => "1Password",
        }
    }

    fn timeout(&self) -> Duration {
        match self {
            LoginItem::Keychain { .. } => KEYCHAIN_SECURITY_TIMEOUT,
            LoginItem::OnePassword { .. } | LoginItem::Unusable { .. } => ONEPASSWORD_TIMEOUT,
        }
    }

    fn read_arguments(&self) -> Vec<String> {
        match self {
            LoginItem::Keychain { service } => {
                vec!["find-generic-password".to_string(), "-s".to_string(), service.clone(), "-w".to_string()]
            }
            LoginItem::OnePassword { reference } => secrets::read_arguments(reference),
            LoginItem::Unusable { .. } => Vec::new(),
        }
    }

    fn cache_ttl(&self, login: Option<&T3Login>) -> Duration {
        match self {
            LoginItem::Keychain { .. } if login.is_some() => KEYCHAIN_HIT_TTL,
            LoginItem::Keychain { .. } => KEYCHAIN_MISS_TTL,
            LoginItem::OnePassword { .. } if login.is_some_and(|held| held.expires_at > now_ts()) => secrets::HIT_TTL,
            LoginItem::OnePassword { .. } | LoginItem::Unusable { .. } => secrets::MISS_TTL,
        }
    }
}

fn replace_item_field(item_json: &str, section: Option<&str>, field: &str, value: &str) -> Option<String> {
    let mut item: Value = serde_json::from_str(item_json).ok()?;
    let target = item
        .get_mut("fields")?
        .as_array_mut()?
        .iter_mut()
        .find(|candidate| {
            let names_match = |part: &Value, name: &str| part["id"] == name || part["label"] == name;
            let section_matches = match section {
                Some(name) => names_match(&candidate["section"], name),
                None => candidate["section"].is_null(),
            };
            names_match(candidate, field) && section_matches
        })?;
    target["value"] = json!(value);
    Some(item.to_string())
}

pub struct StoredT3LoginStore {
    item: LoginItem,
    cache: Mutex<KeychainCacheState>,
    refreshed: Condvar,
    runner: SecurityRunner,
}

impl StoredT3LoginStore {
    pub fn new() -> Self {
        let item = LoginItem::configured();
        let program = item.program();
        StoredT3LoginStore {
            item,
            cache: Mutex::new(KeychainCacheState::default()),
            refreshed: Condvar::new(),
            runner: Arc::new(move |args, stdin_text, timeout| run_process(&program, args, stdin_text, timeout)),
        }
    }

    #[cfg(test)]
    fn with_runner(service: &str, runner: SecurityRunner) -> Self {
        StoredT3LoginStore::with_item_runner(LoginItem::Keychain { service: service.to_string() }, runner)
    }

    #[cfg(test)]
    fn with_item_runner(item: LoginItem, runner: SecurityRunner) -> Self {
        StoredT3LoginStore {
            item,
            cache: Mutex::new(KeychainCacheState::default()),
            refreshed: Condvar::new(),
            runner,
        }
    }

    pub fn check_usable(&self) -> Result<(), String> {
        match &self.item {
            LoginItem::Unusable { reason } => Err(reason.clone()),
            _ => Ok(()),
        }
    }

    fn read_item(&self) -> Option<T3Login> {
        self.check_usable().ok()?;
        let output = (self.runner)(&self.item.read_arguments(), None, self.item.timeout());
        if !succeeded(&output) {
            return None;
        }
        let raw = output.stdout.trim();
        if raw.is_empty() {
            return None;
        }
        let parsed: Value = serde_json::from_str(raw).ok()?;
        T3Login::from_json(&parsed)
    }

    fn cache_state(&self) -> std::sync::MutexGuard<'_, KeychainCacheState> {
        self.cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(test)]
    fn refresh_waiters(&self) -> usize {
        self.cache_state().waiters
    }

    fn write_to_keychain(&self, service: &str, encoded: &str) -> bool {
        let command = format!(
            "add-generic-password -U -a {KEYCHAIN_ACCOUNT} -s {} -w {}\n",
            Self::escape_security_arg(service),
            Self::escape_security_arg(encoded)
        );
        let output = (self.runner)(&["-i".to_string()], Some(&command), self.item.timeout());
        succeeded(&output) && !output.stderr.to_lowercase().contains("error")
    }

    fn write_to_onepassword(&self, reference: &str, encoded: &str) -> bool {
        let segments: Vec<&str> =
            reference.strip_prefix(secrets::REFERENCE_PREFIX).unwrap_or_default().split('/').collect();
        if segments.contains(&"") {
            return false;
        }
        let (vault, item, section, field) = match segments[..] {
            [vault, item, field] => (vault, item, None, field),
            [vault, item, section, field] => (vault, item, Some(section), field),
            _ => return false,
        };
        let arguments = |action: &str| ["item", action, item, "--vault", vault, "--format", "json"].map(str::to_string);
        let current = (self.runner)(&arguments("get"), None, self.item.timeout());
        if !succeeded(&current) {
            return false;
        }
        let Some(updated) = replace_item_field(&current.stdout, section, field, encoded) else {
            return false;
        };
        succeeded(&(self.runner)(&arguments("edit"), Some(&updated), self.item.timeout()))
    }

    fn escape_security_arg(value: &str) -> String {
        let mut escaped = String::with_capacity(value.len() + 2);
        escaped.push('"');
        for ch in value.chars() {
            if ch == '\\' || ch == '"' {
                escaped.push('\\');
            }
            escaped.push(ch);
        }
        escaped.push('"');
        escaped
    }
}

impl Default for StoredT3LoginStore {
    fn default() -> Self {
        StoredT3LoginStore::new()
    }
}

impl T3LoginStore for StoredT3LoginStore {
    fn load(&self) -> Option<T3Login> {
        let wait_deadline = Instant::now() + KEYCHAIN_REFRESH_WAIT;
        let mut state = self.cache_state();
        loop {
            if let Some(cached) = state.entry.as_ref() {
                let accepted = cached.login.as_ref().filter(|login| state.refused.as_ref() != Some(*login));
                let ttl = self.item.cache_ttl(accepted);
                if cached.fetched_at.elapsed() < ttl || state.refreshing {
                    return cached.login.clone();
                }
            }
            if !state.refreshing {
                break;
            }
            let remaining = wait_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            state.waiters += 1;
            state = self
                .refreshed
                .wait_timeout_while(state, remaining, |pending| pending.refreshing)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
            state.waiters -= 1;
        }
        state.refreshing = true;
        let mut mutations = state.mutations;
        drop(state);
        let mut refresh_guard = RefreshGuard { store: self, finished: false };
        let mut reads = 0;
        let (mut state, resolved) = loop {
            let read = self.read_item();
            reads += 1;
            let mut state = self.cache_state();
            if state.mutations == mutations {
                state.entry = Some(CachedT3Login { fetched_at: Instant::now(), login: read.clone() });
                break (state, read);
            }
            if let Some(saved) = state.entry.as_ref().map(|cached| cached.login.clone()) {
                break (state, saved);
            }
            if reads >= KEYCHAIN_REFRESH_READS {
                break (state, read);
            }
            mutations = state.mutations;
        };
        state.refreshing = false;
        refresh_guard.finished = true;
        drop(state);
        self.refreshed.notify_all();
        resolved
    }

    fn save(&self, login: &T3Login) -> Result<(), String> {
        if has_control_chars(&login.origin) || has_control_chars(&login.client_id) || has_control_chars(&login.access_token) {
            return Err("refusing to store T3 login containing control characters".to_string());
        }
        self.check_usable()?;
        let encoded = login.to_json().to_string();
        let written = match &self.item {
            LoginItem::Keychain { service } => self.write_to_keychain(service, &encoded),
            LoginItem::OnePassword { reference } => self.write_to_onepassword(reference, &encoded),
            LoginItem::Unusable { .. } => false,
        };
        if !written {
            return Err(format!("failed to save T3 login to {}", self.item.label()));
        }
        let readback = self.read_item();
        if readback.as_ref() != Some(login) {
            self.invalidate();
            return Err(format!("failed to verify T3 login saved to {}", self.item.label()));
        }
        let mut state = self.cache_state();
        state.mutations = state.mutations.wrapping_add(1);
        state.entry = Some(CachedT3Login { fetched_at: Instant::now(), login: Some(login.clone()) });
        Ok(())
    }

    fn invalidate(&self) {
        let mut state = self.cache_state();
        state.mutations = state.mutations.wrapping_add(1);
        if let Some(login) = state.entry.take().and_then(|cached| cached.login) {
            state.refused = Some(login);
        }
    }
}

#[derive(Default)]
pub struct MemoryT3LoginStore {
    slot: Mutex<Option<T3Login>>,
}

impl MemoryT3LoginStore {
    pub fn new(login: Option<T3Login>) -> Arc<Self> {
        Arc::new(MemoryT3LoginStore { slot: Mutex::new(login) })
    }

    pub fn set(&self, login: Option<T3Login>) {
        *self.slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = login;
    }
}

impl T3LoginStore for MemoryT3LoginStore {
    fn load(&self) -> Option<T3Login> {
        self.slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }

    fn save(&self, login: &T3Login) -> Result<(), String> {
        self.set(Some(login.clone()));
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    Started,
    Steered,
    Queued,
}

impl Delivery {
    pub fn as_str(self) -> &'static str {
        match self {
            Delivery::Started => "started",
            Delivery::Steered => "steered",
            Delivery::Queued => "queued",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeError {
    LoginMissing,
    LoginExpired,
    Unauthorized { login_fingerprint: String },
    ToolFailed(String, String),
    Unreachable(String),
}

impl WakeError {
    pub fn summary(&self) -> String {
        match self {
            WakeError::LoginMissing => "login_missing: run fornax t3-login".to_string(),
            WakeError::LoginExpired => "login_expired: run fornax t3-login".to_string(),
            WakeError::Unauthorized { .. } => "unauthorized: T3 rejected the login token; run fornax t3-login".to_string(),
            WakeError::ToolFailed(code, message) => truncate_chars(&scrub_secrets(&format!("{code}: {message}")), 400),
            WakeError::Unreachable(detail) => truncate_chars(&scrub_secrets(&format!("unreachable: {detail}")), 400),
        }
    }
}

pub trait ThreadWaker: Send + Sync {
    fn wake(&self, thread: &NotifyThread, message: &str) -> Result<Delivery, WakeError>;
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" {
        443
    } else {
        80
    }
}

fn parse_authority_origin(scheme: &str, authority: &str) -> Result<(String, String, u16), String> {
    if authority.is_empty() || authority.contains('@') {
        return Err("URL has an invalid authority".to_string());
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let (inner, after) = rest
            .split_once(']')
            .ok_or_else(|| "URL has an invalid IPv6 host".to_string())?;
        let port = if after.is_empty() {
            default_port(scheme)
        } else if let Some(raw_port) = after.strip_prefix(':') {
            raw_port.parse::<u16>().map_err(|_| "URL has an invalid port".to_string())?
        } else {
            return Err("URL has an invalid authority".to_string());
        };
        (inner.to_lowercase(), port)
    } else if let Some((host, raw_port)) = authority.rsplit_once(':') {
        let port = raw_port.parse::<u16>().map_err(|_| "URL has an invalid port".to_string())?;
        (host.to_lowercase(), port)
    } else {
        (authority.to_lowercase(), default_port(scheme))
    };
    if host.is_empty() {
        return Err("URL has no host".to_string());
    }
    if scheme == "http" && !is_loopback_host(&host) {
        return Err(format!("refusing plain http to non-loopback host {host}"));
    }
    Ok((scheme.to_string(), host, port))
}

fn split_origin_tuple(raw: &str) -> Result<(String, String, u16), String> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| "URL must start with http:// or https://".to_string())?;
    let scheme = scheme.to_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err("URL must start with http:// or https://".to_string());
    }
    if trimmed.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err("URL contains invalid characters".to_string());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    parse_authority_origin(&scheme, authority)
}

pub fn parse_t3_origin(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let (scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| "T3 origin must start with http:// or https://".to_string())?;
    let scheme = scheme.to_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err("T3 origin must start with http:// or https://".to_string());
    }
    if rest.is_empty() || rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') || trimmed.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err("T3 origin must be scheme://host[:port] without path, query, or userinfo".to_string());
    }
    parse_authority_origin(&scheme, rest)?;
    Ok(format!("{scheme}://{rest}"))
}

fn parse_endpoint_url(raw: &str, expected_origin: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let endpoint_origin = split_origin_tuple(trimmed)?;
    let configured_origin = split_origin_tuple(expected_origin)?;
    if endpoint_origin != configured_origin {
        return Err(format!(
            "OAuth endpoint origin does not match configured origin {expected_origin}"
        ));
    }
    Ok(trimmed.to_string())
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(Duration::from_secs(5))
        .timeout(timeout)
        .build()
}

pub fn parse_mcp_body(content_type: &str, body: &str, expected_id: Option<i64>) -> Result<Value, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err("empty MCP response body".to_string());
    }
    let is_sse = content_type.to_lowercase().contains("text/event-stream")
        || trimmed.starts_with("data:")
        || trimmed.starts_with("event:");
    if !is_sse {
        return serde_json::from_str::<Value>(trimmed).map_err(|_| "MCP server returned invalid JSON".to_string());
    }
    let mut normalized = trimmed.replace("\r\n", "\n");
    normalized.push_str("\n\n");
    let mut matched = None;
    let mut fallback = None;
    for block in normalized.split("\n\n") {
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                let value = rest.strip_prefix(' ').unwrap_or(rest);
                data_lines.push(value);
            }
        }
        if data_lines.is_empty() {
            continue;
        }
        let joined = data_lines.join("\n");
        let payload_text = joined.trim();
        if payload_text.is_empty() || payload_text == "[DONE]" {
            continue;
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(payload_text) {
            if expected_id.is_some() && parsed.get("id").and_then(Value::as_i64) == expected_id {
                matched = Some(parsed);
            } else if parsed.get("result").is_some() || parsed.get("error").is_some() {
                fallback = Some(parsed);
            }
        }
    }
    matched
        .or(fallback)
        .ok_or_else(|| "MCP SSE stream contained no JSON-RPC response".to_string())
}

fn extract_tool_error(payload: &Value) -> (String, String) {
    let candidate = payload
        .get("structuredContent")
        .filter(|value| value.is_object())
        .cloned()
        .or_else(|| {
            payload
                .get("content")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
                .and_then(|item| item.get("text"))
                .and_then(Value::as_str)
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
        });
    if let Some(structured) = candidate {
        let code = structured
            .get("code")
            .or_else(|| structured.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("tool_error")
            .to_string();
        let message = structured
            .get("message")
            .or_else(|| structured.get("error"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| structured.to_string());
        return (code, scrub_secrets(&message));
    }
    let raw_text = payload
        .get("content")
        .and_then(Value::as_array)
        .and_then(|items| items.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("tool call failed");
    let code = if raw_text.contains("runtime_mode_escalation_denied") {
        "runtime_mode_escalation_denied"
    } else {
        "tool_error"
    };
    (code.to_string(), scrub_secrets(raw_text))
}

fn parse_delivery_disposition(result: &Value) -> Delivery {
    let candidate = result
        .get("structuredContent")
        .filter(|value| value.is_object())
        .cloned()
        .or_else(|| {
            result
                .get("content")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
                .and_then(|item| item.get("text"))
                .and_then(Value::as_str)
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
        });
    if let Some(object) = candidate.as_ref().and_then(Value::as_object) {
        for key in ["delivery", "disposition", "outcome", "action", "mode", "status"] {
            let Some(raw) = object.get(key).and_then(Value::as_str) else {
                continue;
            };
            match raw.to_lowercase().as_str() {
                "started" | "start" | "turn_started" => return Delivery::Started,
                "steered" | "steer" => return Delivery::Steered,
                "queued" | "queue" => return Delivery::Queued,
                _ => {}
            }
        }
    }
    Delivery::Queued
}

fn rpc_error_to_wake_error(error: &Value) -> WakeError {
    let raw_code = error
        .get("data")
        .and_then(|data| data.get("code"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| error.get("code").and_then(Value::as_str).map(str::to_string))
        .or_else(|| error.get("code").and_then(Value::as_i64).map(|code| code.to_string()))
        .unwrap_or_else(|| "rpc_error".to_string());
    let message = error.get("message").and_then(Value::as_str).unwrap_or("JSON-RPC error");
    let code = if message.contains("runtime_mode_escalation_denied") {
        "runtime_mode_escalation_denied".to_string()
    } else {
        raw_code
    };
    WakeError::ToolFailed(code, scrub_secrets(message))
}

pub struct T3McpWaker {
    store: Arc<dyn T3LoginStore>,
    clock: Arc<dyn Fn() -> f64 + Send + Sync>,
}

impl T3McpWaker {
    pub fn new(store: Arc<dyn T3LoginStore>) -> Self {
        T3McpWaker {
            store,
            clock: Arc::new(now_ts),
        }
    }

    pub fn with_clock(store: Arc<dyn T3LoginStore>, clock: Arc<dyn Fn() -> f64 + Send + Sync>) -> Self {
        T3McpWaker { store, clock }
    }

    fn post_rpc(
        &self,
        agent: &ureq::Agent,
        mcp_url: &str,
        login: &T3Login,
        session_id: Option<&str>,
        body: &Value,
    ) -> Result<(Option<String>, String, String), WakeError> {
        let mut request = agent
            .post(mcp_url)
            .set("Authorization", &format!("Bearer {}", login.access_token))
            .set("Content-Type", "application/json")
            .set("Accept", "application/json, text/event-stream")
            .set("mcp-protocol-version", T3_MCP_PROTOCOL_VERSION);
        if let Some(session_id) = session_id {
            request = request.set("mcp-session-id", session_id);
        }
        match request.send_string(&body.to_string()) {
            Ok(response) => {
                let status = response.status();
                if status >= 300 {
                    return Err(WakeError::Unreachable(format!("unexpected HTTP {status} redirect from T3 MCP")));
                }
                let next_session = response.header("mcp-session-id").map(str::to_string);
                let content_type = response.header("content-type").unwrap_or("").to_string();
                let text = response
                    .into_string()
                    .map_err(|error| WakeError::Unreachable(scrub_secrets(&error.to_string())))?;
                Ok((next_session, content_type, text))
            }
            Err(ureq::Error::Status(401, _)) => {
                self.store.invalidate();
                Err(WakeError::Unauthorized { login_fingerprint: login.fingerprint() })
            }
            Err(ureq::Error::Status(status, response)) => {
                let body = response.into_string().unwrap_or_default();
                let clean = scrub_secrets(&truncate_chars(&body, 300));
                if status >= 500 {
                    Err(WakeError::Unreachable(format!("HTTP {status}: {clean}")))
                } else {
                    let code = if clean.contains("runtime_mode_escalation_denied") {
                        "runtime_mode_escalation_denied".to_string()
                    } else {
                        format!("http_{status}")
                    };
                    Err(WakeError::ToolFailed(code, clean))
                }
            }
            Err(error) => Err(WakeError::Unreachable(scrub_secrets(&error.to_string()))),
        }
    }
}

impl ThreadWaker for T3McpWaker {
    fn wake(&self, thread: &NotifyThread, message: &str) -> Result<Delivery, WakeError> {
        let login = self.store.load().ok_or(WakeError::LoginMissing)?;
        if login.expires_at <= (self.clock)() {
            return Err(WakeError::LoginExpired);
        }
        let origin = parse_t3_origin(&login.origin).map_err(WakeError::Unreachable)?;
        let mcp_url = format!("{origin}/mcp");
        let agent = http_agent(MCP_TIMEOUT);

        let init_body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": T3_MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "fornax", "version": env!("CARGO_PKG_VERSION")},
            },
        });
        let (session_id, init_type, init_text) = self.post_rpc(&agent, &mcp_url, &login, None, &init_body)?;
        let init_json = parse_mcp_body(&init_type, &init_text, Some(1)).map_err(WakeError::Unreachable)?;
        if let Some(error) = init_json.get("error") {
            return Err(rpc_error_to_wake_error(error));
        }

        let initialized_body = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        let _ = self.post_rpc(&agent, &mcp_url, &login, session_id.as_deref(), &initialized_body)?;

        let call_body = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "t3_thread_send",
                "arguments": {
                    "threadId": thread.as_str(),
                    "message": message,
                    "mode": "auto",
                },
            },
        });
        let (_, call_type, call_text) =
            self.post_rpc(&agent, &mcp_url, &login, session_id.as_deref(), &call_body)?;
        let call_json = parse_mcp_body(&call_type, &call_text, Some(2)).map_err(WakeError::Unreachable)?;
        if let Some(error) = call_json.get("error") {
            return Err(rpc_error_to_wake_error(error));
        }
        let result = call_json.get("result").unwrap_or(&Value::Null);
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            let (code, detail) = extract_tool_error(result);
            return Err(WakeError::ToolFailed(code, detail));
        }
        Ok(parse_delivery_disposition(result))
    }
}

pub fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut output = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let first = u32::from(chunk[0]);
        let second = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let third = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (first << 16) | (second << 8) | third;
        output.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        output.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            output.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        }
        if chunk.len() > 2 {
            output.push(char::from(TABLE[(triple & 0x3f) as usize]));
        }
    }
    output
}

fn random_bytes(count: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; count];
    if fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(&mut bytes)).is_ok() {
        return bytes;
    }
    let hex = random_hex(count);
    (0..count)
        .filter_map(|index| u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).ok())
        .collect()
}

pub fn pkce_pair() -> (String, String) {
    let verifier = base64url_encode(&random_bytes(32));
    let challenge = pkce_challenge(&verifier);
    (verifier, challenge)
}

pub fn pkce_challenge(verifier: &str) -> String {
    base64url_encode(&Sha256::digest(verifier.as_bytes()))
}

fn encode_query_component(raw: &str) -> String {
    let mut encoded = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn encode_form_pairs(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(key, value)| format!("{}={}", encode_query_component(key), encode_query_component(value)))
        .collect::<Vec<_>>()
        .join("&")
}

#[derive(Debug, Clone)]
pub struct OAuthMetadata {
    pub registration_endpoint: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
}

#[derive(Debug, Clone)]
pub struct LoginOutcome {
    pub expires_at: f64,
    pub scope: String,
}

fn discover_oauth(agent: &ureq::Agent, origin: &str) -> Result<OAuthMetadata, String> {
    let url = format!("{origin}/.well-known/oauth-authorization-server");
    let response = agent
        .get(&url)
        .call()
        .map_err(|error| format!("OAuth discovery failed: {}", scrub_secrets(&error.to_string())))?;
    let body = response.into_string().map_err(|error| scrub_secrets(&error.to_string()))?;
    let parsed: Value = serde_json::from_str(&body).map_err(|_| "OAuth discovery returned invalid JSON".to_string())?;
    let field = |name: &str| -> Result<String, String> {
        let raw = parsed
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("OAuth discovery missing {name}"))?;
        parse_endpoint_url(raw, origin)
    };
    Ok(OAuthMetadata {
        registration_endpoint: field("registration_endpoint")?,
        authorization_endpoint: field("authorization_endpoint")?,
        token_endpoint: field("token_endpoint")?,
    })
}

fn register_client(agent: &ureq::Agent, registration_endpoint: &str, redirect_uri: &str) -> Result<String, String> {
    let payload = json!({
        "client_name": "fornax",
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    });
    let response = agent
        .post(registration_endpoint)
        .set("Content-Type", "application/json")
        .send_string(&payload.to_string())
        .map_err(|error| format!("OAuth client registration failed: {}", scrub_secrets(&error.to_string())))?;
    let body = response.into_string().map_err(|error| scrub_secrets(&error.to_string()))?;
    let parsed: Value = serde_json::from_str(&body).map_err(|_| "OAuth registration returned invalid JSON".to_string())?;
    let client_id = parsed
        .get("client_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "OAuth registration response missing client_id".to_string())?;
    Ok(client_id.to_string())
}

fn respond_callback(stream: &mut TcpStream, status: u16, body: &str) {
    let status_text = crate::http::status_text(status);
    let content = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(content.as_bytes());
    let _ = stream.flush();
}

fn wait_for_oauth_code(listener: &TcpListener, expected_state: &str, timeout: Duration) -> Result<(String, TcpStream), String> {
    listener.set_nonblocking(true).map_err(|error| error.to_string())?;
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let request = match crate::http::read_request(&mut stream) {
                    Ok(request) => request,
                    Err(_) => continue,
                };
                if request.path != "/callback" {
                    respond_callback(&mut stream, 404, "<p>Not found.</p>");
                    continue;
                }
                let received_state = request.query.get("state").map(String::as_str).unwrap_or("");
                if !constant_time_eq(received_state.as_bytes(), expected_state.as_bytes()) {
                    respond_callback(&mut stream, 400, "<p>Invalid state parameter.</p>");
                    continue;
                }
                if let Some(error_code) = request.query.get("error").filter(|value| !value.is_empty()) {
                    respond_callback(&mut stream, 400, "<p>Authorization failed. You can close this tab.</p>");
                    return Err(format!("OAuth authorization denied: {}", scrub_secrets(error_code)));
                }
                let code = request
                    .query
                    .get("code")
                    .map(String::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let Some(code) = code else {
                    respond_callback(&mut stream, 400, "<p>Missing authorization code.</p>");
                    return Err("OAuth callback missing code".to_string());
                };
                return Ok((code.to_string(), stream));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(25));
            }
            Err(error) => return Err(format!("callback listener error: {error}")),
        }
    }
    Err("timed out waiting for OAuth callback".to_string())
}

fn exchange_code(
    agent: &ureq::Agent,
    token_endpoint: &str,
    code: &str,
    redirect_uri: &str,
    client_id: &str,
    code_verifier: &str,
    resource: &str,
) -> Result<(String, f64, String), String> {
    let body = encode_form_pairs(&[
        ("grant_type", "authorization_code"),
        ("code", code),
        ("redirect_uri", redirect_uri),
        ("client_id", client_id),
        ("code_verifier", code_verifier),
        ("resource", resource),
    ]);
    let response = agent
        .post(token_endpoint)
        .set("Content-Type", "application/x-www-form-urlencoded")
        .send_string(&body)
        .map_err(|error| format!("OAuth token exchange failed: {}", scrub_secrets(&error.to_string())))?;
    let text = response.into_string().map_err(|error| scrub_secrets(&error.to_string()))?;
    let parsed: Value = serde_json::from_str(&text).map_err(|_| "OAuth token endpoint returned invalid JSON".to_string())?;
    let access_token = parsed
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "OAuth token response missing access_token".to_string())?
        .to_string();
    let expires_in = parsed
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| "OAuth token response missing valid expires_in".to_string())?;
    let scope = parsed
        .get("scope")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("scope not reported")
        .to_string();
    Ok((access_token, expires_in, scope))
}

pub fn run_t3_login_with(
    raw_origin: &str,
    store: &dyn T3LoginStore,
    timeout: Duration,
    now: f64,
    open_browser: &dyn Fn(&str) -> Result<(), String>,
) -> Result<LoginOutcome, String> {
    let origin = parse_t3_origin(raw_origin)?;
    let resource = format!("{origin}/mcp");
    let agent = http_agent(OAUTH_TIMEOUT);
    let metadata = discover_oauth(&agent, &origin)?;
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|error| format!("cannot bind loopback callback: {error}"))?;
    let port = listener.local_addr().map_err(|error| error.to_string())?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");
    let client_id = register_client(&agent, &metadata.registration_endpoint, &redirect_uri)?;
    let (verifier, challenge) = pkce_pair();
    let state = random_hex(32);
    let separator = if metadata.authorization_endpoint.contains('?') { "&" } else { "?" };
    let query = encode_form_pairs(&[
        ("response_type", "code"),
        ("client_id", &client_id),
        ("redirect_uri", &redirect_uri),
        ("scope", T3_OAUTH_SCOPE),
        ("code_challenge", &challenge),
        ("code_challenge_method", "S256"),
        ("state", &state),
        ("resource", &resource),
    ]);
    let authorize_url = format!("{}{separator}{query}", metadata.authorization_endpoint);
    open_browser(&authorize_url)?;
    let (code, mut callback_stream) = wait_for_oauth_code(&listener, &state, timeout)?;
    let outcome = (|| -> Result<LoginOutcome, String> {
        let (access_token, expires_in, scope) = exchange_code(
            &agent,
            &metadata.token_endpoint,
            &code,
            &redirect_uri,
            &client_id,
            &verifier,
            &resource,
        )?;
        let expires_at = now + expires_in;
        store.save(&T3Login { origin, client_id, access_token, expires_at })?;
        Ok(LoginOutcome { expires_at, scope })
    })();
    match outcome {
        Ok(outcome) => {
            respond_callback(&mut callback_stream, 200, "<p>Fornax login complete. You can close this tab.</p>");
            Ok(outcome)
        }
        Err(error) => {
            respond_callback(
                &mut callback_stream,
                502,
                "<p>Fornax login failed. Check the terminal and try again.</p>",
            );
            Err(error)
        }
    }
}

pub fn open_url_in_browser(url: &str) -> Result<(), String> {
    Command::new("open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("failed to launch browser with open: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notify_thread_validates_pattern_and_length() {
        assert!(NotifyThread::parse("thread-1:abc_2.3%4").is_ok());
        assert!(NotifyThread::parse(&"a".repeat(200)).is_ok());
        assert!(NotifyThread::parse("").is_err());
        assert!(NotifyThread::parse("   ").is_err());
        assert!(NotifyThread::parse(&"a".repeat(201)).is_err());
        assert!(NotifyThread::parse("bad thread").is_err());
        assert!(NotifyThread::parse("bad/thread").is_err());
        assert!(NotifyThread::parse("bad\nthread").is_err());
    }

    #[test]
    fn t3_login_debug_redacts_token_and_validates_origin() {
        let login = T3Login {
            origin: "http://127.0.0.1:3773".to_string(),
            client_id: "client-1".to_string(),
            access_token: "secret-access-token-value".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let debug = format!("{login:?}");
        assert!(!debug.contains("secret-access-token-value"));
        assert!(debug.contains("[REDACTED]"));
        assert_eq!(T3Login::from_json(&login.to_json()).unwrap().access_token, "secret-access-token-value");
        assert!(parse_t3_origin("http://127.0.0.1:3773").is_ok());
        assert!(parse_t3_origin("http://localhost:3773/").is_ok());
        assert!(parse_t3_origin("https://t3.example.test").is_ok());
        assert!(parse_t3_origin("http://t3.example.test").is_err());
        assert!(parse_t3_origin("http://127.0.0.1:3773/mcp").is_err());
        assert!(parse_endpoint_url("http://127.0.0.1:3773/oauth/mcp/token", "http://127.0.0.1:3773").is_ok());
        assert!(parse_endpoint_url("https://t3.example.test:443/oauth/mcp/token", "https://t3.example.test").is_ok());
        assert!(parse_endpoint_url("http://127.0.0.1:9999/oauth/mcp/token", "http://127.0.0.1:3773").is_err());
        assert!(parse_endpoint_url("https://127.0.0.1:3773/oauth/mcp/token", "http://127.0.0.1:3773").is_err());
        assert!(parse_endpoint_url("http://127.0.0.1:3773?redirect=evil", "http://127.0.0.1:3773").is_ok());
        assert!(parse_endpoint_url("http://evil.test#http://127.0.0.1:3773", "http://127.0.0.1:3773").is_err());
    }

    #[test]
    fn login_state_reports_missing_expired_expiring_and_valid() {
        let missing = T3LoginState::from_login(None, 1000.0);
        assert_eq!(missing.overview_value(), json!("missing"));
        assert_eq!(missing.attention_entry().unwrap()["why"], "t3_login_missing");

        let expired = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c".to_string(),
            access_token: "tok".to_string(),
            expires_at: 1000.0,
        };
        let state = T3LoginState::from_login(Some(&expired), 1000.0);
        assert_eq!(state.overview_value(), json!("expired"));
        assert_eq!(state.attention_entry().unwrap()["why"], "t3_login_expired");

        let expiring = T3Login { expires_at: 1000.0 + 3.0 * 86_400.0, ..expired.clone() };
        let state = T3LoginState::from_login(Some(&expiring), 1000.0);
        assert_eq!(state.overview_value(), json!(3.0));
        assert_eq!(state.attention_entry().unwrap()["why"], "t3_login_expiring");
        assert!(state.attention_entry().unwrap()["action"].as_str().unwrap().contains("fornax t3-login"));

        let healthy = T3Login { expires_at: 1000.0 + 3.1 * 86_400.0, ..expired };
        let state = T3LoginState::from_login(Some(&healthy), 1000.0);
        assert_eq!(state.overview_value(), json!(3.1));
        assert!(state.attention_entry().is_none());

        let rejected = T3LoginState::Rejected;
        assert!(!rejected.is_valid());
        assert_eq!(rejected.overview_value(), json!("rejected"));
        assert_eq!(rejected.attention_entry().unwrap()["why"], "t3_login_rejected");
        assert!(rejected.attention_entry().unwrap()["action"].as_str().unwrap().contains("fornax t3-login"));
        assert_eq!(rejected.status_json()["state"], json!("rejected"));
    }

    #[test]
    fn pkce_challenge_matches_rfc7636_vector() {
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        assert_eq!(pkce_challenge(verifier), "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM");
    }

    #[test]
    fn parse_mcp_body_handles_json_and_sse() {
        let json_body = r#"{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"{\"delivery\":\"steered\"}"}]}}"#;
        let parsed = parse_mcp_body("application/json", json_body, Some(2)).unwrap();
        assert_eq!(parse_delivery_disposition(&parsed["result"]), Delivery::Steered);

        let sse_body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"delivery\\\":\\\"started\\\"}\"}]}}\n\n";
        let parsed = parse_mcp_body("text/event-stream", sse_body, Some(2)).unwrap();
        assert_eq!(parse_delivery_disposition(&parsed["result"]), Delivery::Started);
    }

    #[test]
    fn security_arg_escaping_handles_quotes_and_backslashes() {
        assert_eq!(StoredT3LoginStore::escape_security_arg(r#"{"a":"b\c"}"#), r#""{\"a\":\"b\\c\"}""#);
    }

    fn onepassword_store(
        edited: Arc<Mutex<Option<Value>>>,
        accept_edit: bool,
    ) -> StoredT3LoginStore {
        StoredT3LoginStore::with_item_runner(
            LoginItem::OnePassword { reference: "op://vault/login/credential".to_string() },
            Arc::new(move |args, stdin, _timeout| {
                let stdout = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
                    ["item", "get", "login", "--vault", "vault", "--format", "json"] => {
                        json!({"title": "login", "fields": [{"id": "username", "value": "kept"}, {"id": "credential", "value": "old"}]}).to_string()
                    }
                    ["item", "edit", "login", "--vault", "vault", "--format", "json"] if accept_edit => {
                        *edited.lock().unwrap() = serde_json::from_str(stdin.unwrap()).ok();
                        String::new()
                    }
                    ["read", "--no-newline", "op://vault/login/credential"] => edited
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|item| item["fields"][1]["value"].as_str().unwrap().to_string())
                        .unwrap_or_default(),
                    _ => return crate::util::RunOutput { code: Some(1), ..Default::default() },
                };
                crate::util::RunOutput { code: Some(0), stdout, ..Default::default() }
            }),
        )
    }

    fn login_expiring_at(expires_at: f64) -> T3Login {
        T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-onepassword".to_string(),
            expires_at,
        }
    }

    #[test]
    fn onepassword_save_replaces_only_the_login_field_and_loads_it_back() {
        let login = login_expiring_at(2_000_000_000.0);
        let edited = Arc::new(Mutex::new(None));
        let store = onepassword_store(edited.clone(), true);
        assert_eq!(store.load(), None);
        store.save(&login).unwrap();
        assert_eq!(store.load(), Some(login));
        assert_eq!(edited.lock().unwrap().as_ref().unwrap()["fields"][0]["value"], "kept");
    }

    #[test]
    fn onepassword_section_reference_updates_the_field_of_that_section() {
        let item = json!({"fields": [
            {"id": "f1", "label": "credential", "section": {"id": "s1", "label": "old"}, "value": "a"},
            {"id": "f2", "label": "credential", "section": {"id": "s2", "label": "t3"}, "value": "b"},
        ]});
        let updated: Value =
            serde_json::from_str(&replace_item_field(&item.to_string(), Some("t3"), "credential", "new").unwrap()).unwrap();
        assert_eq!(updated["fields"][0]["value"], "a");
        assert_eq!(updated["fields"][1]["value"], "new");
        assert!(replace_item_field(&item.to_string(), Some("absent"), "credential", "new").is_none());
        assert!(replace_item_field(&item.to_string(), None, "credential", "new").is_none());
    }

    #[test]
    fn unusable_login_setting_never_runs_a_command() {
        let store = StoredT3LoginStore::with_item_runner(
            LoginItem::Unusable { reason: "not a reference".to_string() },
            Arc::new(|_args, _stdin, _timeout| panic!("no command may run")),
        );
        assert_eq!(store.load(), None);
        assert_eq!(store.save(&login_expiring_at(4_000_000_000.0)), Err("not a reference".to_string()));
        assert!(store.check_usable().is_err());
    }

    #[test]
    fn onepassword_login_refused_by_t3_is_read_again_after_the_short_ttl() {
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = reads.clone();
        let encoded = login_expiring_at(4_000_000_000.0).to_json().to_string();
        let store = StoredT3LoginStore::with_item_runner(
            LoginItem::OnePassword { reference: "op://vault/login/credential".to_string() },
            Arc::new(move |_args, _stdin, _timeout| {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                crate::util::RunOutput { code: Some(0), stdout: encoded.clone(), ..Default::default() }
            }),
        );
        let age_cache = |store: &StoredT3LoginStore| {
            let aged = Instant::now().checked_sub(secrets::MISS_TTL + Duration::from_secs(1)).unwrap();
            store.cache_state().entry.as_mut().unwrap().fetched_at = aged;
        };
        store.load();
        age_cache(&store);
        store.load();
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 1);
        store.invalidate();
        store.load();
        age_cache(&store);
        store.load();
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn onepassword_save_reports_a_refused_edit() {
        let store = onepassword_store(Arc::new(Mutex::new(None)), false);
        let message = store.save(&login_expiring_at(2_000_000_000.0)).unwrap_err();
        assert!(message.contains("1Password"), "{message}");
    }

    #[test]
    fn onepassword_rereads_an_expired_login_sooner_than_a_valid_one() {
        let item = LoginItem::OnePassword { reference: "op://vault/login/credential".to_string() };
        assert_eq!(item.cache_ttl(Some(&login_expiring_at(now_ts() + 60.0))), secrets::HIT_TTL);
        assert_eq!(item.cache_ttl(Some(&login_expiring_at(now_ts() - 60.0))), secrets::MISS_TTL);
        assert_eq!(item.cache_ttl(None), secrets::MISS_TTL);
    }

    #[test]
    fn keychain_save_reads_back_uncached_and_fails_on_mismatch() {
        let login = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-write".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let wrong = T3Login { access_token: "tok-stale".to_string(), ..login.clone() };
        let readback_payload = Arc::new(Mutex::new(Some(wrong.to_json().to_string())));
        let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let readback_reader = readback_payload.clone();
        let calls_writer = calls.clone();
        let store = StoredT3LoginStore::with_runner(
            "test-fornax-t3-mcp",
            Arc::new(move |args, _stdin, _timeout| {
                calls_writer.lock().unwrap().push(args.to_vec());
                if args.first().map(String::as_str) == Some("-i") {
                    crate::util::RunOutput { code: Some(0), ..Default::default() }
                } else {
                    match readback_reader.lock().unwrap().clone() {
                        Some(stdout) => crate::util::RunOutput { code: Some(0), stdout, ..Default::default() },
                        None => crate::util::RunOutput { code: Some(44), ..Default::default() },
                    }
                }
            }),
        );

        assert!(store.save(&login).is_err());
        assert_eq!(calls.lock().unwrap().len(), 2);
        assert_eq!(calls.lock().unwrap()[1][0], "find-generic-password");

        *readback_payload.lock().unwrap() = None;
        assert!(store.save(&login).is_err());

        *readback_payload.lock().unwrap() = Some(login.to_json().to_string());
        assert!(store.save(&login).is_ok());
        assert_eq!(store.load(), Some(login));
    }

    fn wait_for_refresh_waiters(store: &StoredT3LoginStore, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while store.refresh_waiters() < expected {
            assert!(Instant::now() < deadline, "loader never waited for the refresh");
            thread::yield_now();
        }
    }

    #[test]
    fn keychain_cold_refresh_shares_its_result_and_rereads_after_invalidate() {
        let login = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-concurrent".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let encoded = login.to_json().to_string();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let call_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_for_runner = call_count.clone();
        let store = Arc::new(StoredT3LoginStore::with_runner(
            "test-fornax-lock",
            Arc::new(move |_args, _stdin, _timeout| {
                let n = calls_for_runner.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    let _ = entered_tx.send(());
                    let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(5));
                }
                crate::util::RunOutput {
                    code: Some(0),
                    stdout: encoded.clone(),
                    ..Default::default()
                }
            }),
        ));

        let store_a = store.clone();
        let handle_a = thread::spawn(move || store_a.load());
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("thread A entered security");

        let store_b = store.clone();
        let (b_tx, b_rx) = std::sync::mpsc::channel();
        let handle_b = thread::spawn(move || {
            let _ = b_tx.send(store_b.load());
        });
        wait_for_refresh_waiters(&store, 1);

        let store_inv = store.clone();
        let (inv_tx, inv_rx) = std::sync::mpsc::channel();
        let handle_inv = thread::spawn(move || {
            store_inv.invalidate();
            let _ = inv_tx.send(());
        });
        let inv_done = inv_rx.recv_timeout(Duration::from_secs(1));

        let _ = release_tx.send(());
        let result_a = handle_a.join().unwrap();
        let result_b = b_rx.recv_timeout(Duration::from_secs(5));
        let _ = handle_b.join();
        let _ = handle_inv.join();

        assert!(inv_done.is_ok(), "invalidate must not block on Keychain");
        assert_eq!(result_b.expect("concurrent load returns within the bounded wait"), Some(login.clone()));
        assert_eq!(result_a, Some(login.clone()));
        assert_eq!(call_count.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(store.load(), Some(login));
        assert_eq!(call_count.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    fn blocking_keychain_store(
        service: &str,
        first_read: &T3Login,
        later_reads: &T3Login,
    ) -> (Arc<StoredT3LoginStore>, std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>, Arc<std::sync::atomic::AtomicUsize>) {
        let first_encoded = first_read.to_json().to_string();
        let later_encoded = later_reads.to_json().to_string();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let find_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let finds_for_runner = find_calls.clone();
        let store = Arc::new(StoredT3LoginStore::with_runner(
            service,
            Arc::new(move |args, _stdin, _timeout| {
                if args.first().map(String::as_str) == Some("-i") {
                    return crate::util::RunOutput { code: Some(0), ..Default::default() };
                }
                let n = finds_for_runner.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    let _ = entered_tx.send(());
                    let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(5));
                    return crate::util::RunOutput { code: Some(0), stdout: first_encoded.clone(), ..Default::default() };
                }
                crate::util::RunOutput { code: Some(0), stdout: later_encoded.clone(), ..Default::default() }
            }),
        ));
        (store, entered_rx, release_tx, find_calls)
    }

    #[test]
    fn keychain_save_then_invalidate_during_cold_refresh_rereads_after_the_invalidate() {
        let stale = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-stale".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let fresh = T3Login { access_token: "tok-fresh".to_string(), ..stale.clone() };
        let (store, entered_rx, release_tx, find_calls) = blocking_keychain_store("test-fornax-save-invalidate", &stale, &fresh);

        let store_a = store.clone();
        let handle_a = thread::spawn(move || store_a.load());
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("thread A entered security");
        assert!(store.save(&fresh).is_ok());
        store.invalidate();
        let _ = release_tx.send(());

        assert_eq!(handle_a.join().unwrap(), Some(fresh.clone()));
        let finds_before_cached_load = find_calls.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(store.load(), Some(fresh));
        assert_eq!(find_calls.load(std::sync::atomic::Ordering::SeqCst), finds_before_cached_load);
    }

    #[test]
    fn keychain_refresh_overlapped_by_every_read_stops_after_bounded_rereads() {
        let login = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-current".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let encoded = login.to_json().to_string();
        let find_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let store_slot: Arc<Mutex<Option<std::sync::Weak<StoredT3LoginStore>>>> = Arc::new(Mutex::new(None));
        let runner_calls = find_calls.clone();
        let runner_slot = store_slot.clone();
        let store = Arc::new(StoredT3LoginStore::with_runner(
            "test-fornax-endless-invalidate",
            Arc::new(move |_args, _stdin, _timeout| {
                let calls = runner_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                if calls <= 10 {
                    if let Some(store) = runner_slot.lock().unwrap().as_ref().and_then(std::sync::Weak::upgrade) {
                        store.invalidate();
                    }
                }
                crate::util::RunOutput { code: Some(0), stdout: encoded.clone(), ..Default::default() }
            }),
        ));
        *store_slot.lock().unwrap() = Some(Arc::downgrade(&store));

        assert_eq!(store.load(), Some(login));
        assert_eq!(find_calls.load(std::sync::atomic::Ordering::SeqCst), KEYCHAIN_REFRESH_READS);
        assert!(store.cache_state().entry.is_none());
        assert!(!store.cache_state().refreshing);
    }

    fn keychain_store_holding(service: &str, item: Option<&T3Login>) -> Arc<StoredT3LoginStore> {
        let encoded = item.map(|login| login.to_json().to_string());
        Arc::new(StoredT3LoginStore::with_runner(
            service,
            Arc::new(move |args, _stdin, _timeout| {
                if args.first().map(String::as_str) == Some("-i") {
                    return crate::util::RunOutput { code: Some(0), ..Default::default() };
                }
                match &encoded {
                    Some(stdout) => crate::util::RunOutput { code: Some(0), stdout: stdout.clone(), ..Default::default() },
                    None => crate::util::RunOutput { code: Some(44), ..Default::default() },
                }
            }),
        ))
    }

    fn start_waiter_on_unfinished_refresh(store: &Arc<StoredT3LoginStore>) -> thread::JoinHandle<Option<T3Login>> {
        store.cache_state().refreshing = true;
        let waiter_store = store.clone();
        let waiter = thread::spawn(move || waiter_store.load());
        wait_for_refresh_waiters(store, 1);
        waiter
    }

    fn record_refresh_result_keeping_waiters_asleep(store: &StoredT3LoginStore, login: &T3Login) {
        let mut state = store.cache_state();
        state.entry = Some(CachedT3Login { fetched_at: Instant::now(), login: Some(login.clone()) });
    }

    fn wake_refresh_waiters(store: &StoredT3LoginStore) {
        store.cache_state().refreshing = false;
        store.refreshed.notify_all();
    }

    #[test]
    fn keychain_waiter_never_returns_a_login_invalidated_after_the_refresh() {
        let rejected = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-rejected".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let store = keychain_store_holding("test-fornax-invalidate-after-refresh", None);
        let waiter = start_waiter_on_unfinished_refresh(&store);

        record_refresh_result_keeping_waiters_asleep(&store, &rejected);
        store.invalidate();
        wake_refresh_waiters(&store);

        assert_eq!(waiter.join().unwrap(), None);
    }

    #[test]
    fn keychain_waiter_returns_a_login_saved_after_the_refresh() {
        let stale = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-stale".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let fresh = T3Login { access_token: "tok-fresh".to_string(), ..stale.clone() };
        let store = keychain_store_holding("test-fornax-save-after-refresh", Some(&fresh));
        let waiter = start_waiter_on_unfinished_refresh(&store);

        record_refresh_result_keeping_waiters_asleep(&store, &stale);
        assert!(store.save(&fresh).is_ok());
        wake_refresh_waiters(&store);

        assert_eq!(waiter.join().unwrap(), Some(fresh));
    }

    #[test]
    fn keychain_save_during_cold_refresh_supersedes_the_value_read() {
        let stale = T3Login {
            origin: DEFAULT_T3_ORIGIN.to_string(),
            client_id: "c1".to_string(),
            access_token: "tok-stale".to_string(),
            expires_at: 2_000_000_000.0,
        };
        let fresh = T3Login { access_token: "tok-fresh".to_string(), ..stale.clone() };
        let (store, entered_rx, release_tx, find_calls) = blocking_keychain_store("test-fornax-save-race", &stale, &fresh);

        let store_a = store.clone();
        let handle_a = thread::spawn(move || store_a.load());
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("thread A entered security");
        let store_b = store.clone();
        let handle_b = thread::spawn(move || store_b.load());
        wait_for_refresh_waiters(&store, 1);

        assert!(store.save(&fresh).is_ok());
        let _ = release_tx.send(());

        assert_eq!(handle_a.join().unwrap(), Some(fresh.clone()));
        assert_eq!(handle_b.join().unwrap(), Some(fresh.clone()));
        let finds_before_cached_load = find_calls.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(store.load(), Some(fresh));
        assert_eq!(find_calls.load(std::sync::atomic::Ordering::SeqCst), finds_before_cached_load);
    }
}
