use crate::capabilities::{
    probe_cli_capabilities, validate_existing_session_arg, validate_runtime_request,
    validate_session_name, CliCapabilities,
};
use crate::errors::{CapabilityValidationError, ToolResult, ValidationResult};
use crate::scrub::scrub_colab_output;
use crate::util::{random_hex, run_process, truncate_chars, which};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::sync::LazyLock;
use std::time::Duration;

fn ci(pattern: &str) -> Regex {
    Regex::new(&format!("(?i){pattern}")).expect("static regex compiles")
}

static CAPACITY_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r"(cannot connect to gpu backend|no backend with|capacity|service unavailable|\bhttp[ \t]*(?:429|503)\b|\b(?:status|code|error)[ \t:=]+(?:429|503)\b|resource exhausted|currently unavailable|too many sessions|assignment failed)")
});
static QUOTA_ERROR_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"(usage limit|quota exceeded|insufficient compute units|billing)"));
static AUTH_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r"(\bhttp[ \t]*(?:401|403)\b|\b(?:status|code|error)[ \t:=]+(?:401|403)\b|\bunauthorized\b|invalid_grant|re-?authenticate|login required)")
});
static INVALID_REQUEST_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r"(\b(?:http|httperror)[ \t]*400\b|\b(?:status|code|error)[ \t:=]+400\b|\bbad request\b|unsupported value|no such option)")
});
static BALANCE_PRIMARY_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"(?:balance|remaining)[^0-9\n]*([0-9][0-9,]*\.?[0-9]*)"));
static BALANCE_FALLBACK_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"([0-9][0-9,]*\.?[0-9]*)[ \t]+compute units?\b"));
static ASSIGNMENTS_PRIMARY_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"active[ \t]+assignments?[^0-9\n]*(\d+)"));
static ASSIGNMENTS_FALLBACK_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"\b(\d+)[ \t]+active[ \t]+assignments?\b"));
static USAGE_RATE_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"usage[ \t]+rate[^0-9\n]*([0-9]+(?:\.[0-9]+)?)[ \t]*/[ \t]*h(?:r|our)?"));
static TIER_RATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r"\b(H100|G4|A100|L4|T4|v5e1|v6e1|CPU)\b[^\n]*?([0-9]+\.[0-9]+)[ \t]*(?:u/h|cu/h|units?/h|/hr)")
});
static ENDPOINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$").expect("endpoint regex"));
static HARDWARE_RE: LazyLock<Regex> = LazyLock::new(|| ci(r"\bhardware:[ \t]*([A-Za-z0-9_-]+)"));
static BRACKET_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[([^\]]+)\]\s*(.*)$").expect("bracket regex"));
static STATUS_STOPPED_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"\b(stopped|terminated|dead|expired)\b"));
static STATUS_STARTING_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"\b(starting|provisioning|pending)\b"));
static TIER_WORD_RES: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    ["H100", "G4", "A100", "L4", "T4", "v6e1", "v5e1"]
        .iter()
        .map(|tier| (*tier, ci(&format!(r"\b{}\b", regex::escape(tier)))))
        .collect()
});

const LOG_LEVEL_BRACKETS: [&str; 7] = ["INFO", "WARN", "WARNING", "ERROR", "DEBUG", "TRACE", "COLAB"];

#[derive(Debug, Clone)]
pub struct CommandResult {
    pub returncode: i32,
    pub stdout: String,
    pub stderr: String,
}

impl CommandResult {
    pub fn ok(&self) -> bool {
        self.returncode == 0
    }

    pub fn combined(&self) -> String {
        [self.stdout.as_str(), self.stderr.as_str()]
            .iter()
            .filter(|part| !part.is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string()
    }
}

#[derive(Debug, Clone, Default)]
pub struct UsageInfo {
    pub ok: bool,
    pub error: Option<String>,
    pub balance_cu: Option<f64>,
    pub active_assignments: Option<i64>,
    pub usage_rate_cu_per_hour: Option<f64>,
    pub rates_cu_per_hour: Map<String, Value>,
    pub raw: String,
}

impl UsageInfo {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "error": self.error,
            "balance_cu": self.balance_cu,
            "active_assignments": self.active_assignments,
            "usage_rate_cu_per_hour": self.usage_rate_cu_per_hour,
            "rates_cu_per_hour": self.rates_cu_per_hour,
            "raw": self.raw,
        })
    }

    pub fn to_compact_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "error": self.error,
            "balance_cu": self.balance_cu,
            "active_assignments": self.active_assignments,
            "usage_rate_cu_per_hour": self.usage_rate_cu_per_hour,
            "rates_cu_per_hour": self.rates_cu_per_hour,
        })
    }
}

pub fn rate_key(tier: &str) -> String {
    tier.trim().to_uppercase()
}

pub fn parse_usage_output(text: &str) -> UsageInfo {
    let mut info = UsageInfo {
        raw: truncate_chars(text, 2000),
        ..UsageInfo::default()
    };
    for line in text.lines() {
        if info.balance_cu.is_none() {
            let found = BALANCE_PRIMARY_RE
                .captures(line)
                .or_else(|| BALANCE_FALLBACK_RE.captures(line));
            if let Some(captures) = found {
                info.balance_cu = captures[1].replace(',', "").parse::<f64>().ok();
            }
        }
        if info.active_assignments.is_none() {
            let found = ASSIGNMENTS_PRIMARY_RE
                .captures(line)
                .or_else(|| ASSIGNMENTS_FALLBACK_RE.captures(line));
            if let Some(captures) = found {
                info.active_assignments = captures[1].parse::<i64>().ok();
            }
        }
        if info.usage_rate_cu_per_hour.is_none() {
            if let Some(captures) = USAGE_RATE_RE.captures(line) {
                info.usage_rate_cu_per_hour = captures[1].parse::<f64>().ok();
            }
        }
        if let Some(captures) = TIER_RATE_RE.captures(line) {
            if let Ok(rate) = captures[2].parse::<f64>() {
                info.rates_cu_per_hour.insert(rate_key(&captures[1]), json!(rate));
            }
        }
    }
    info
}

pub const ORPHAN_SESSION_NAME: &str = "?";
pub const CREATE_TIMEOUT_SEC: u64 = 300;
const RELEASE_TIMEOUT_SEC: u64 = 180;
const RELEASED_MARKER: &str = "fornax-released ";
const NONE_MARKER: &str = "fornax-no-assignment";
const NAMED_MARKER: &str = "fornax-named ";
const SESSION_LIMIT_MESSAGE: &str = "Allocation refused (precondition failed)";
const REFUSAL_MARKER: &str = "fornax-refusal ";
const PINNED_NEW_SCRIPT: &str = r#"import json, sys
sys.path = [entry for entry in sys.path if entry]
import uuid
import colab_cli.client as colab_client
import colab_cli.commands.session as session_command
pinned = uuid.UUID(sys.argv[1])
class PinnedUuid:
    def __getattr__(self, name):
        return getattr(uuid, name)
    def uuid4(self):
        return pinned
session_command.uuid = PinnedUuid()
original_post_assignment = colab_client.Client._post_assignment
def wrapped_post_assignment(self, *args, **kwargs):
    try:
        return original_post_assignment(self, *args, **kwargs)
    except colab_client.ColabRequestError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 412:
            body = str(getattr(error, "response_body", None) or "")[:2000]
            print("fornax-refusal " + json.dumps({"status": 412, "body": body}), file=sys.stderr, flush=True)
        raise
colab_client.Client._post_assignment = wrapped_post_assignment
from colab_cli.cli import main
sys.argv = ["colab"] + sys.argv[2:]
sys.exit(main())
"#;
const RELEASE_OWN_SCRIPT: &str = r#"import sys
sys.path = [entry for entry in sys.path if entry]
import os, time, uuid
os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "20"
from colab_cli.common import state
from colab_cli.client import Assignment
from colab_cli.commands.session import resolve_runtime_options
notebook_hash = uuid.UUID(sys.argv[1])
flag, value, high_mem = sys.argv[2], sys.argv[3], sys.argv[4] == "1"
gpu = value if flag == "--gpu" else None
tpu = value if flag == "--tpu" else None
variant, accelerator, shape = resolve_runtime_options(gpu, tpu, high_mem=high_mem)
last_error = None
for attempt in range(4):
    if attempt:
        time.sleep(15)
    try:
        found = state.client._get_assignment(notebook_hash, variant, accelerator, shape)
        last_error = None
        if not isinstance(found, Assignment):
            continue
        named = [s.name for s in state.store.list().values() if s.endpoint == found.endpoint]
        if named:
            print("fornax-named " + found.endpoint + " " + named[0])
            sys.exit(0)
        state.client.unassign(found.endpoint)
        print("fornax-released " + found.endpoint)
        sys.exit(0)
    except Exception as error:
        last_error = type(error).__name__ + ": " + str(error)[:200]
if last_error:
    print(last_error, file=sys.stderr)
    sys.exit(1)
print("fornax-no-assignment")
"#;

#[derive(Debug, Clone, PartialEq)]
pub enum ReleaseOutcome {
    Released { endpoint: String },
    NoAssignment,
    Named { endpoint: String, session: String },
    Failed { output: String },
}

impl ReleaseOutcome {
    pub fn note(&self) -> String {
        match self {
            ReleaseOutcome::Released { endpoint } => format!("orphan_released:{endpoint}"),
            ReleaseOutcome::NoAssignment => String::from("no_assignment_for_request"),
            ReleaseOutcome::Named { endpoint, session } => format!("assignment_named:{endpoint} as {session}"),
            ReleaseOutcome::Failed { output } => {
                format!("orphan_release_failed: {}", truncate_chars(&output.replace('\n', " | "), 160))
            }
        }
    }
}

fn parse_release_output(result: &CommandResult) -> ReleaseOutcome {
    if !result.ok() {
        return ReleaseOutcome::Failed { output: result.combined() };
    }
    let lines = result.stdout.lines().map(str::trim);
    for line in lines {
        if let Some(endpoint) = line.strip_prefix(RELEASED_MARKER) {
            return ReleaseOutcome::Released { endpoint: endpoint.to_string() };
        }
        if line == NONE_MARKER {
            return ReleaseOutcome::NoAssignment;
        }
        if let Some(rest) = line.strip_prefix(NAMED_MARKER) {
            let (endpoint, session) = rest.split_once(' ').unwrap_or((rest, ""));
            return ReleaseOutcome::Named { endpoint: endpoint.to_string(), session: session.to_string() };
        }
    }
    ReleaseOutcome::Failed { output: result.combined() }
}

fn notebook_hash() -> String {
    let hex = random_hex(16);
    format!("{}-{}-{}-{}-{}", &hex[0..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..32])
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveSession {
    pub name: String,
    pub accelerator: String,
    pub status: String,
    pub details: String,
    pub endpoint: String,
}

impl LiveSession {
    pub fn is_active(&self) -> bool {
        self.status != "stopped"
    }

    pub fn is_orphan(&self) -> bool {
        self.name == ORPHAN_SESSION_NAME
    }

    pub fn key(&self) -> String {
        if self.is_orphan() && !self.endpoint.is_empty() {
            format!("{ORPHAN_SESSION_NAME}:{}", self.endpoint)
        } else {
            self.name.clone()
        }
    }
}

fn leading_endpoint(rest: &str) -> String {
    let candidate = rest.split(['|', '│']).next().unwrap_or_default().trim();
    if ENDPOINT_RE.is_match(candidate) {
        candidate.to_string()
    } else {
        String::new()
    }
}

fn detect_status(rest: &str) -> String {
    if STATUS_STOPPED_RE.is_match(rest) {
        "stopped"
    } else if STATUS_STARTING_RE.is_match(rest) {
        "starting"
    } else {
        "running"
    }
    .to_string()
}

fn known_tier(text: &str) -> Option<String> {
    for (tier, pattern) in TIER_WORD_RES.iter() {
        if pattern.is_match(text) {
            return Some(if tier.starts_with('v') { tier.to_lowercase() } else { tier.to_uppercase() });
        }
    }
    text.to_lowercase().contains("rtx pro 6000").then(|| "G4".to_string())
}

fn detect_accelerator(text: &str) -> String {
    if let Some(captures) = HARDWARE_RE.captures(text) {
        let hardware = &captures[1];
        if hardware.eq_ignore_ascii_case("none") {
            return "CPU".to_string();
        }
        return known_tier(hardware).unwrap_or_else(|| hardware.to_uppercase());
    }
    known_tier(text).unwrap_or_else(|| "CPU".to_string())
}

pub fn parse_sessions_output(text: &str) -> Vec<LiveSession> {
    let mut sessions: Vec<LiveSession> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in text.lines() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        if let Some(captures) = BRACKET_LINE_RE.captures(stripped) {
            let name = captures[1].trim().to_string();
            let rest = captures[2].trim().to_string();
            if name.is_empty() || LOG_LEVEL_BRACKETS.contains(&name.to_uppercase().as_str()) {
                continue;
            }
            let session = LiveSession {
                name,
                accelerator: detect_accelerator(&rest),
                status: detect_status(&rest),
                details: truncate_chars(&rest, 240),
                endpoint: leading_endpoint(&rest),
            };
            if seen.insert(session.key()) {
                sessions.push(session);
            }
            continue;
        }
        let has_separator = stripped.contains('|') || stripped.contains('│');
        let is_border = ["─", "┌", "└", "├", "╭", "╰", "+"].iter().any(|prefix| stripped.starts_with(prefix));
        if has_separator && !is_border {
            let separator = if stripped.contains('│') && !stripped.contains('|') { '│' } else { '|' };
            let columns: Vec<String> = stripped
                .trim_matches(separator)
                .split(separator)
                .map(|column| column.trim().to_string())
                .collect();
            if columns.len() >= 2 && !["name", "session", "id"].contains(&columns[0].to_lowercase().as_str()) {
                let name = columns[0].clone();
                if !name.is_empty() && !seen.contains(&name) {
                    seen.insert(name.clone());
                    let rest = columns[1..].join(" ");
                    sessions.push(LiveSession {
                        name,
                        accelerator: detect_accelerator(&rest),
                        status: detect_status(&rest),
                        details: truncate_chars(&rest, 240),
                        endpoint: String::new(),
                    });
                }
            }
        }
    }
    sessions
}

#[derive(Debug, Clone, Default)]
pub struct SessionList {
    pub ok: bool,
    pub error: Option<String>,
    pub sessions: Vec<LiveSession>,
}

impl SessionList {
    pub fn active_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .sessions
            .iter()
            .filter(|session| session.is_active())
            .map(|session| session.name.clone())
            .collect();
        names.sort();
        names
    }

    pub fn find_active(&self, name: &str) -> Option<&LiveSession> {
        self.sessions.iter().find(|session| session.name == name && session.is_active())
    }

}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub body: String,
}

pub fn parse_refusal(stderr: &str) -> Option<Refusal> {
    for line in stderr.lines().map(str::trim) {
        let Some(raw) = line.strip_prefix(REFUSAL_MARKER) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(raw) else {
            continue;
        };
        let Some(status) = value
            .get("status")
            .and_then(Value::as_u64)
            .and_then(|code| u16::try_from(code).ok())
        else {
            continue;
        };
        let body = value.get("body").and_then(Value::as_str).unwrap_or("").to_string();
        return Some(Refusal { status, body });
    }
    None
}

#[derive(Debug, Clone)]
pub struct CreateOutcome {
    pub ok: bool,
    pub returncode: i32,
    pub session: String,
    pub accelerator: String,
    pub high_mem: bool,
    pub capacity_limited: bool,
    pub invalid_request: bool,
    pub quota_exceeded: bool,
    pub auth_required: bool,
    pub timed_out: bool,
    pub output: String,
    pub notebook_hash: Option<String>,
    pub runtime_args: Vec<String>,
    pub refusal: Option<Refusal>,
}

impl CreateOutcome {
    pub fn too_many_sessions(&self) -> bool {
        let refused = self.refusal.as_ref().is_some_and(|refusal| refusal.status == 412)
            || self.output.contains(SESSION_LIMIT_MESSAGE);
        refused && !self.ok && !self.quota_exceeded && !self.auth_required
    }

    pub fn success(session: &str, accelerator: &str) -> Self {
        CreateOutcome {
            ok: true,
            returncode: 0,
            session: session.to_string(),
            accelerator: accelerator.to_string(),
            high_mem: false,
            capacity_limited: false,
            invalid_request: false,
            quota_exceeded: false,
            auth_required: false,
            timed_out: false,
            output: "ok".to_string(),
            notebook_hash: None,
            runtime_args: Vec::new(),
            refusal: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StopOutcome {
    pub ok: bool,
    pub session: String,
    pub output: String,
}

impl StopOutcome {
    pub fn to_json(&self) -> Value {
        json!({"ok": self.ok, "session": self.session, "output": self.output})
    }
}

pub trait Colab: Send + Sync {
    fn colab_bin(&self) -> String;
    fn usage(&self) -> UsageInfo;
    fn list_sessions(&self) -> SessionList;
    fn capabilities(&self) -> CliCapabilities;
    fn create_session(&self, name: &str, accelerator: &str, high_mem: bool) -> ValidationResult<CreateOutcome>;
    fn stop_session(&self, name: &str) -> ValidationResult<StopOutcome>;
    fn release_own_assignment(&self, outcome: &CreateOutcome) -> ReleaseOutcome;
    fn exec_python(&self, session: &str, code: &str, timeout_sec: u64) -> ValidationResult<CommandResult>;
}

pub struct ColabClient {
    colab_bin: String,
}

impl ColabClient {
    pub fn new(colab_bin: impl Into<String>) -> Self {
        ColabClient { colab_bin: colab_bin.into() }
    }

    fn run(&self, args: Vec<String>, timeout_sec: u64, stdin_text: Option<&str>) -> CommandResult {
        run_command(&self.colab_bin, &args, timeout_sec, stdin_text)
    }

    fn run_new(&self, args: Vec<String>) -> (CommandResult, Option<String>) {
        let Some(python) = python_behind_launcher(&self.colab_bin) else {
            return (self.run(args, CREATE_TIMEOUT_SEC, None), None);
        };
        let hash = notebook_hash();
        let mut pinned = vec!["-E".to_string(), "-c".to_string(), PINNED_NEW_SCRIPT.to_string(), hash.clone()];
        pinned.extend(args);
        (run_command(&python, &pinned, CREATE_TIMEOUT_SEC, None), Some(hash))
    }
}

pub fn python_behind_launcher(colab_bin: &str) -> Option<String> {
    let script = std::fs::canonicalize(which(colab_bin)?).ok()?;
    let text = std::fs::read_to_string(script).ok()?;
    let interpreter = text.lines().next()?.strip_prefix("#!")?.trim();
    let path = std::path::Path::new(interpreter);
    let is_python = path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("python"));
    let runs_colab_cli = text.contains("from colab_cli.cli import main");
    (path.is_absolute() && is_python && runs_colab_cli && path.is_file()).then(|| interpreter.to_string())
}

fn run_command(program: &str, args: &[String], timeout_sec: u64, stdin_text: Option<&str>) -> CommandResult {
    let output = run_process(program, args, stdin_text, Duration::from_secs(timeout_sec));
    if output.spawn_failed {
        return CommandResult {
            returncode: 127,
            stdout: String::new(),
            stderr: format!("binary not found: {program}"),
        };
    }
    let stdout = scrub_colab_output(&output.stdout);
    let stderr = scrub_colab_output(&output.stderr);
    if output.timed_out {
        return CommandResult {
            returncode: 124,
            stdout,
            stderr: format!("{stderr}\ncommand timed out").trim().to_string(),
        };
    }
    CommandResult {
        returncode: output.code.unwrap_or(-1),
        stdout,
        stderr,
    }
}

impl Colab for ColabClient {
    fn colab_bin(&self) -> String {
        self.colab_bin.clone()
    }

    fn usage(&self) -> UsageInfo {
        let result = self.run(vec!["usage".to_string()], 30, None);
        let mut info = parse_usage_output(&result.combined());
        info.ok = result.ok();
        info.error = (!result.ok()).then(|| truncate_chars(&result.combined(), 400));
        info
    }

    fn list_sessions(&self) -> SessionList {
        let result = self.run(vec!["sessions".to_string()], 30, None);
        if !result.ok() {
            return SessionList {
                ok: false,
                error: Some(truncate_chars(&result.combined(), 400)),
                sessions: Vec::new(),
            };
        }
        SessionList {
            ok: true,
            error: None,
            sessions: parse_sessions_output(&result.stdout),
        }
    }

    fn capabilities(&self) -> CliCapabilities {
        probe_cli_capabilities(&self.colab_bin)
    }

    fn create_session(&self, name: &str, accelerator: &str, high_mem: bool) -> ValidationResult<CreateOutcome> {
        let clean_name = validate_session_name(name)?;
        let caps = self.capabilities();
        let canonical = validate_runtime_request(&[accelerator.to_string()], high_mem, Some(&caps))?
            .remove(0);
        let spec = caps.spec_named(&canonical).cloned();
        let mut runtime_args = Vec::new();
        if let Some(spec) = &spec {
            if !spec.cli_flag.is_empty() {
                runtime_args.push(spec.cli_flag.clone());
                runtime_args.push(canonical.clone());
            }
            if high_mem && spec.supports_high_mem {
                runtime_args.push("--high-mem".to_string());
            }
        }
        let mut args = vec!["new".to_string(), "-s".to_string(), clean_name.clone()];
        args.extend(runtime_args.iter().cloned());
        let (result, notebook_hash) = self.run_new(args);
        let refusal = parse_refusal(&result.stderr);
        let combined = result.combined();
        let failed = !result.ok();
        let is_quota = failed && QUOTA_ERROR_RE.is_match(&combined);
        let is_auth = failed && AUTH_ERROR_RE.is_match(&combined);
        let is_capacity = failed && !is_quota && !is_auth && CAPACITY_ERROR_RE.is_match(&combined);
        let is_invalid =
            failed && !is_quota && !is_auth && !is_capacity && INVALID_REQUEST_ERROR_RE.is_match(&combined);
        Ok(CreateOutcome {
            ok: result.ok(),
            returncode: result.returncode,
            session: clean_name,
            accelerator: canonical,
            high_mem,
            capacity_limited: is_capacity,
            invalid_request: is_invalid,
            quota_exceeded: is_quota,
            auth_required: is_auth,
            timed_out: result.returncode == 124,
            output: truncate_chars(&combined, 600),
            notebook_hash,
            runtime_args,
            refusal,
        })
    }

    fn stop_session(&self, name: &str) -> ValidationResult<StopOutcome> {
        let clean_name = validate_existing_session_arg(name)?;
        let result = self.run(vec!["stop".to_string(), "-s".to_string(), clean_name.clone()], 60, None);
        Ok(StopOutcome {
            ok: result.ok(),
            session: clean_name,
            output: truncate_chars(&result.combined(), 400),
        })
    }

    fn release_own_assignment(&self, outcome: &CreateOutcome) -> ReleaseOutcome {
        let Some(hash) = &outcome.notebook_hash else {
            return ReleaseOutcome::Failed { output: String::from("the request carried no notebook hash") };
        };
        let Some(python) = python_behind_launcher(&self.colab_bin) else {
            return ReleaseOutcome::Failed {
                output: format!("cannot find the Python interpreter that runs {}", self.colab_bin),
            };
        };
        let flag = outcome.runtime_args.first().cloned().unwrap_or_default();
        let value = outcome.runtime_args.get(1).filter(|_| flag.starts_with("--")).cloned().unwrap_or_default();
        let high_mem = if outcome.runtime_args.iter().any(|arg| arg == "--high-mem") { "1" } else { "0" };
        let args = [
            "-E".to_string(),
            "-c".to_string(),
            RELEASE_OWN_SCRIPT.to_string(),
            hash.clone(),
            flag,
            value,
            high_mem.to_string(),
        ];
        parse_release_output(&run_command(&python, &args, RELEASE_TIMEOUT_SEC, None))
    }

    fn exec_python(&self, session: &str, code: &str, timeout_sec: u64) -> ValidationResult<CommandResult> {
        let clean_session = validate_existing_session_arg(session)?;
        Ok(self.run(
            vec![
                "exec".to_string(),
                "-s".to_string(),
                clean_session,
                "--timeout".to_string(),
                timeout_sec.to_string(),
            ],
            timeout_sec + 15,
            Some(code),
        ))
    }
}

fn session_not_found(requested: &str, active: Vec<String>) -> CapabilityValidationError {
    let hint = if active.is_empty() {
        "No active Colab sessions exist. Allocate one first with fornax_wait_gpu.".to_string()
    } else {
        format!("Active sessions: {}. Allocate one first with fornax_wait_gpu.", active.join(", "))
    };
    CapabilityValidationError::new(
        "session_not_found",
        format!("active Colab session '{requested}' does not exist"),
        "session",
        json!(requested),
        json!(active),
        hint,
    )
}

pub fn verify_active_session_on(colab: &dyn Colab, session: &str) -> ToolResult<String> {
    let clean_session = validate_existing_session_arg(session)?;
    let listed = colab.list_sessions();
    if listed.ok && listed.find_active(&clean_session).is_none() {
        return Err(session_not_found(&clean_session, listed.active_names()).into());
    }
    Ok(clean_session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_usage() {
        let usage = parse_usage_output(
            "Remaining balance: 1,896.26 compute units\nUsage rate: 9.59/hr\nActive assignments: 1\nG4  10.05 u/h",
        );
        assert_eq!(usage.balance_cu, Some(1896.26));
        assert_eq!(usage.usage_rate_cu_per_hour, Some(9.59));
        assert_eq!(usage.active_assignments, Some(1));
        assert_eq!(usage.rates_cu_per_hour["G4"], json!(10.05));
    }

    #[test]
    fn parses_sessions() {
        let sessions = parse_sessions_output("[WARN] ignore me\n[train-1] GPU A100 running\n| old-1 | T4 | stopped |");
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].name, "train-1");
        assert_eq!(sessions[0].accelerator, "A100");
        assert_eq!(sessions[1].status, "stopped");
        let boxed = parse_sessions_output("│ train-box │ G4 │ running │");
        assert_eq!(boxed.len(), 1);
        assert_eq!(boxed[0].name, "train-box");
        assert_eq!(boxed[0].accelerator, "G4");
    }

    #[test]
    fn the_unassign_interpreter_comes_from_the_launchers_python_shebang() {
        let dir = std::env::temp_dir().join(format!("fornax-launcher-{}", crate::util::random_hex(5)));
        std::fs::create_dir_all(dir.join("venv bin")).unwrap();
        let python = dir.join("venv bin").join("python3");
        std::fs::write(&python, "").unwrap();
        let launcher = dir.join("colab-real");
        std::fs::write(&launcher, format!("#!{}\nfrom colab_cli.cli import main\n", python.display())).unwrap();
        let wrapper = dir.join("colab-wrapper");
        std::fs::write(&wrapper, format!("#!{}\nimport subprocess\n", python.display())).unwrap();
        let linked = dir.join("colab");
        std::os::unix::fs::symlink(&launcher, &linked).unwrap();
        let shell = dir.join("colab-sh");
        std::fs::write(&shell, "#!/bin/sh\n'''exec' '/x/python3' \"$0\"\n").unwrap();
        let env = dir.join("colab-env");
        std::fs::write(&env, "#!/usr/bin/env python3\n").unwrap();

        let found = (
            python_behind_launcher(&linked.to_string_lossy()),
            python_behind_launcher(&shell.to_string_lossy()),
            python_behind_launcher(&env.to_string_lossy()),
            python_behind_launcher(&dir.join("missing").to_string_lossy()),
            python_behind_launcher(&wrapper.to_string_lossy()),
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(found, (Some(python.to_string_lossy().into_owned()), None, None, None, None));
    }

    #[test]
    fn release_script_output_maps_to_one_outcome() {
        let result = |stdout: &str, returncode: i32| CommandResult {
            returncode,
            stdout: stdout.to_string(),
            stderr: "Traceback".to_string(),
        };
        assert_eq!(
            parse_release_output(&result("[colab] noise\nfornax-released gpu-l4-x\n", 0)),
            ReleaseOutcome::Released { endpoint: "gpu-l4-x".to_string() }
        );
        assert_eq!(parse_release_output(&result("fornax-no-assignment\n", 0)), ReleaseOutcome::NoAssignment);
        assert_eq!(
            parse_release_output(&result("fornax-named gpu-l4-x train\n", 0)),
            ReleaseOutcome::Named { endpoint: "gpu-l4-x".to_string(), session: "train".to_string() }
        );
        assert_eq!(
            parse_release_output(&result("", 1)),
            ReleaseOutcome::Failed { output: "Traceback".to_string() }
        );
        assert_eq!(
            parse_release_output(&result("fornax-released gpu-l4-x\n", 124)),
            ReleaseOutcome::Failed { output: "fornax-released gpu-l4-x\n\nTraceback".to_string() }
        );
    }

    #[test]
    fn notebook_hashes_are_fresh_uuids() {
        let first = notebook_hash();
        let shape: Vec<usize> = first.split('-').map(str::len).collect();
        assert_eq!(shape, vec![8, 4, 4, 4, 12]);
        assert!(first.chars().all(|c| c == '-' || c.is_ascii_hexdigit()));
        assert_ne!(first, notebook_hash());
    }

    #[test]
    fn missing_binary_reports_127_and_blocks_invalid_flags() {
        let client = ColabClient::new("/nonexistent/colab-bin-for-test");
        let error = client.create_session("s-g4", "G4", true).unwrap_err();
        assert_eq!(error.code, "unsupported_flag_for_accelerator");
        let result = client.exec_python("sess", "print(1)", 5).unwrap();
        assert_eq!(result.returncode, 127);
    }

    struct StubColabCli {
        dir: std::path::PathBuf,
    }

    impl Drop for StubColabCli {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    const STUB_INIT: &str = "import time\ntime.sleep = lambda seconds: None\n";
    const STUB_CLIENT: &str = r#"import json, os
class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code
class ColabRequestError(Exception):
    def __init__(self, message, request=None, response=None, response_body=None):
        super().__init__(message)
        self.request = request
        self.response = response
        self.response_body = response_body
class Assignment:
    def __init__(self, endpoint):
        self.endpoint = endpoint
class Client:
    def _post_assignment(self, *args, **kwargs):
        plan = json.load(open(os.path.join(os.path.dirname(__file__), "plan.json")))
        refusal = plan.get("post_refusal")
        if refusal:
            raise ColabRequestError("failed", response=FakeResponse(refusal["status"]), response_body=refusal["body"])
        return None
"#;
    const STUB_SESSION: &str = "import uuid\ndef resolve_runtime_options(gpu=None, tpu=None, *, high_mem=False):\n    return ('variant', [gpu, tpu, high_mem], 'shape')\n";
    const STUB_CLI: &str = r#"import json, os, sys
from colab_cli.client import Client
from colab_cli.commands import session
def main():
    plan = json.load(open(os.path.join(os.path.dirname(__file__), "plan.json")))
    if plan.get("post_refusal"):
        Client()._post_assignment()
    print('nbh', session.uuid.uuid4(), sys.argv[1:])
    return 0
"#;
    const STUB_COMMON: &str = r#"import json, os
from colab_cli.client import Assignment
here = os.path.dirname(__file__)
plan = json.load(open(os.path.join(here, "plan.json")))
def log(line):
    with open(os.path.join(here, "calls.log"), "a") as handle:
        handle.write(line + "\n")
class Named:
    def __init__(self, name, endpoint):
        self.name, self.endpoint = name, endpoint
class Store:
    def list(self):
        return {name: Named(name, endpoint) for name, endpoint in plan.get("local", {}).items()}
class Client:
    def _get_assignment(self, notebook_hash, variant, accelerator, shape):
        log("get " + str(notebook_hash) + " " + json.dumps([variant, accelerator, shape, os.environ.get("COLAB_CLI_REQUEST_TIMEOUT"), "" in __import__("sys").path]))
        answers = plan["answers"]
        answer = answers.pop(0) if answers else None
        if answer == "error":
            raise RuntimeError("HTTP 503")
        return Assignment(answer) if answer else object()
    def unassign(self, endpoint):
        log("unassign " + endpoint)
class State:
    client = Client()
    store = Store()
state = State()
"#;

    impl StubColabCli {
        fn new(plan: Value) -> StubColabCli {
            let dir = std::env::temp_dir().join(format!("fornax-stub-colab-{}", crate::util::random_hex(5)));
            let package = dir.join("colab_cli");
            std::fs::create_dir_all(package.join("commands")).unwrap();
            for (path, text) in [
                ("__init__.py", STUB_INIT),
                ("client.py", STUB_CLIENT),
                ("common.py", STUB_COMMON),
                ("cli.py", STUB_CLI),
                ("commands/__init__.py", ""),
                ("commands/session.py", STUB_SESSION),
                ("plan.json", &plan.to_string()),
            ] {
                std::fs::write(package.join(path), text).unwrap();
            }
            StubColabCli { dir }
        }

        fn run(&self, script: &str, args: &[&str]) -> CommandResult {
            let python = which("python3").expect("python3 on PATH for script tests");
            let mut command_args = vec![
                "-E".to_string(),
                "-c".to_string(),
                format!(
                    "import sys\nsys.path.insert(0, {:?})\nsys.path.insert(0, '')\nexec(compile({:?}, 'script', 'exec'))",
                    self.dir.display().to_string(),
                    script
                ),
            ];
            command_args.extend(args.iter().map(|arg| arg.to_string()));
            run_command(&python.to_string_lossy(), &command_args, 30, None)
        }

        fn calls(&self) -> Vec<String> {
            std::fs::read_to_string(self.dir.join("colab_cli").join("calls.log"))
                .unwrap_or_default()
                .lines()
                .map(str::to_string)
                .collect()
        }
    }

    const HASH: &str = "0123abcd-0000-4000-8000-00000000abcd";

    #[test]
    fn the_pinned_script_hands_its_hash_to_the_assignment_and_passes_the_cli_arguments() {
        let stub = StubColabCli::new(json!({"answers": []}));
        let result = stub.run(PINNED_NEW_SCRIPT, &[HASH, "new", "-s", "job", "--gpu", "L4"]);
        assert!(result.ok(), "{}", result.combined());
        assert_eq!(result.stdout.trim(), format!("nbh {HASH} ['new', '-s', 'job', '--gpu', 'L4']"));
    }

    #[test]
    fn the_release_script_releases_only_the_hashs_unnamed_assignment() {
        let stub = StubColabCli::new(json!({"answers": ["gpu-l4-ours"], "local": {"other": "gpu-l4-other"}}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--gpu", "L4", "0"]);
        assert_eq!(parse_release_output(&result), ReleaseOutcome::Released { endpoint: "gpu-l4-ours".to_string() });
        assert_eq!(
            stub.calls(),
            vec![
                format!("get {HASH} [\"variant\", [\"L4\", null, false], \"shape\", \"20\", false]"),
                "unassign gpu-l4-ours".to_string()
            ]
        );
    }

    #[test]
    fn the_release_script_keeps_an_assignment_that_has_a_local_name() {
        let stub = StubColabCli::new(json!({"answers": ["gpu-l4-ours"], "local": {"job": "gpu-l4-ours"}}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--tpu", "V6E1", "1"]);
        assert_eq!(
            parse_release_output(&result),
            ReleaseOutcome::Named { endpoint: "gpu-l4-ours".to_string(), session: "job".to_string() }
        );
        assert_eq!(stub.calls(), vec![format!("get {HASH} [\"variant\", [null, \"V6E1\", true], \"shape\", \"20\", false]")]);
    }

    #[test]
    fn the_release_script_asks_four_times_then_reports_no_assignment() {
        let stub = StubColabCli::new(json!({"answers": []}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "", "", "0"]);
        assert_eq!(parse_release_output(&result), ReleaseOutcome::NoAssignment);
        assert_eq!(stub.calls().len(), 4);
        assert!(stub.calls().iter().all(|call| call.contains("[null, null, false]")), "{:?}", stub.calls());
    }

    #[test]
    fn the_release_script_survives_a_transient_error_and_finds_a_late_assignment() {
        let stub = StubColabCli::new(json!({"answers": ["error", null, "gpu-l4-late"]}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--gpu", "L4", "0"]);
        assert_eq!(parse_release_output(&result), ReleaseOutcome::Released { endpoint: "gpu-l4-late".to_string() });
        assert_eq!(stub.calls().len(), 4);
    }

    #[test]
    fn an_error_followed_by_clean_lookups_means_no_assignment() {
        let stub = StubColabCli::new(json!({"answers": ["error", null, null, null]}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--gpu", "L4", "0"]);
        assert_eq!(parse_release_output(&result), ReleaseOutcome::NoAssignment);
    }

    #[test]
    fn a_failing_last_lookup_is_a_failure() {
        let stub = StubColabCli::new(json!({"answers": [null, null, null, "error"]}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--gpu", "L4", "0"]);
        assert!(matches!(parse_release_output(&result), ReleaseOutcome::Failed { .. }));
    }

    #[test]
    fn the_release_script_fails_loudly_when_every_lookup_errors() {
        let stub = StubColabCli::new(json!({"answers": ["error", "error", "error", "error"]}));
        let result = stub.run(RELEASE_OWN_SCRIPT, &[HASH, "--gpu", "L4", "0"]);
        assert_eq!(result.returncode, 1);
        let ReleaseOutcome::Failed { output } = parse_release_output(&result) else { panic!("expected a failure") };
        assert!(output.contains("RuntimeError: HTTP 503"), "{output}");
    }

    #[test]
    fn the_pinned_script_reports_412_refusals_truncated_to_2000_chars_and_reraises() {
        let body = "x".repeat(2500);
        let stub = StubColabCli::new(json!({"answers": [], "post_refusal": {"status": 412, "body": body}}));
        let result = stub.run(PINNED_NEW_SCRIPT, &[HASH, "new", "-s", "job", "--gpu", "L4"]);
        assert!(!result.ok());
        assert!(result.stderr.contains("ColabRequestError"), "{}", result.stderr);
        let refusal = parse_refusal(&result.stderr).expect("refusal parsed");
        assert_eq!(refusal.status, 412);
        assert_eq!(refusal.body.len(), 2000);

        let other = StubColabCli::new(json!({"answers": [], "post_refusal": {"status": 503, "body": "busy"}}));
        let other_result = other.run(PINNED_NEW_SCRIPT, &[HASH, "new", "-s", "job", "--gpu", "L4"]);
        assert!(!other_result.ok());
        assert!(other_result.stderr.contains("ColabRequestError"), "{}", other_result.stderr);
        assert_eq!(parse_refusal(&other_result.stderr), None);
    }

    #[test]
    fn parse_refusal_ignores_missing_and_malformed_lines() {
        assert_eq!(parse_refusal("plain error"), None);
        assert_eq!(parse_refusal("fornax-refusal {bad json}"), None);
        assert_eq!(parse_refusal("fornax-refusal {\"body\":\"no status\"}"), None);
        assert_eq!(
            parse_refusal("noise\nfornax-refusal {\"status\":412,\"body\":\"limit\"}\nmore"),
            Some(Refusal { status: 412, body: "limit".to_string() })
        );
    }

}
