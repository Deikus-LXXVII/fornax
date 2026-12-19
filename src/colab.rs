use crate::capabilities::{
    probe_cli_capabilities, validate_existing_session_arg, validate_runtime_request,
    validate_session_name, CliCapabilities,
};
use crate::errors::{CapabilityValidationError, ValidationResult};
use crate::scrub::scrub_colab_output;
use crate::util::{run_process, truncate_chars, which};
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
const UNASSIGN_TIMEOUT_SEC: u64 = 60;
const UNASSIGN_SCRIPT: &str =
    "import sys\nfrom colab_cli.common import state\nstate.client.unassign(sys.argv[1])\nprint('[colab] Assignment released.')\n";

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

pub fn validate_endpoint(endpoint: &str) -> ValidationResult<String> {
    let cleaned = endpoint.trim();
    if ENDPOINT_RE.is_match(cleaned) {
        return Ok(cleaned.to_string());
    }
    Err(CapabilityValidationError::new(
        "invalid_endpoint",
        format!("'{cleaned}' is not a Colab assignment endpoint"),
        "endpoint",
        json!(cleaned),
        json!("letters, digits, '.', '_' or '-', starting with a letter or digit"),
        "Pass the endpoint shown after '[?]' in 'colab sessions'.",
    ))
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

    pub fn active_endpoints(&self) -> HashSet<String> {
        self.sessions
            .iter()
            .filter(|session| session.is_active() && !session.endpoint.is_empty())
            .map(|session| session.endpoint.clone())
            .collect()
    }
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
}

impl CreateOutcome {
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
    fn unassign_endpoint(&self, endpoint: &str) -> ValidationResult<StopOutcome>;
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

}

pub fn python_behind_launcher(colab_bin: &str) -> Option<String> {
    let script = std::fs::canonicalize(which(colab_bin)?).ok()?;
    let text = std::fs::read_to_string(script).ok()?;
    let interpreter = text.lines().next()?.strip_prefix("#!")?.trim();
    let path = std::path::Path::new(interpreter);
    let is_python = path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("python"));
    (path.is_absolute() && is_python && path.is_file()).then(|| interpreter.to_string())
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
        let mut args = vec!["new".to_string(), "-s".to_string(), clean_name.clone()];
        if let Some(spec) = &spec {
            if !spec.cli_flag.is_empty() {
                args.push(spec.cli_flag.clone());
                args.push(canonical.clone());
            }
            if high_mem && spec.supports_high_mem {
                args.push("--high-mem".to_string());
            }
        }
        let result = self.run(args, CREATE_TIMEOUT_SEC, None);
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

    fn unassign_endpoint(&self, endpoint: &str) -> ValidationResult<StopOutcome> {
        let clean_endpoint = validate_endpoint(endpoint)?;
        let Some(python) = python_behind_launcher(&self.colab_bin) else {
            return Ok(StopOutcome {
                ok: false,
                session: clean_endpoint,
                output: format!("cannot find the Python interpreter that runs {}", self.colab_bin),
            });
        };
        let args = ["-E".to_string(), "-P".to_string(), "-c".to_string(), UNASSIGN_SCRIPT.to_string(), clean_endpoint.clone()];
        let result = run_command(&python, &args, UNASSIGN_TIMEOUT_SEC, None);
        Ok(StopOutcome {
            ok: result.ok(),
            session: clean_endpoint,
            output: truncate_chars(&result.combined(), 400),
        })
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
        std::fs::write(&launcher, format!("#!{}\nimport colab_cli\n", python.display())).unwrap();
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
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(found, (Some(python.to_string_lossy().into_owned()), None, None, None));
    }

    #[test]
    fn endpoints_must_be_plain_tokens() {
        assert_eq!(validate_endpoint(" gpu-l4-s-ut-ass1a0 ").unwrap(), "gpu-l4-s-ut-ass1a0");
        for bad in ["", "-flag", "../x", "a/b", "a b", "a?b"] {
            assert_eq!(validate_endpoint(bad).unwrap_err().code, "invalid_endpoint", "{bad}");
        }
    }

    #[test]
    fn missing_binary_reports_127_and_blocks_invalid_flags() {
        let client = ColabClient::new("/nonexistent/colab-bin-for-test");
        let error = client.create_session("s-g4", "G4", true).unwrap_err();
        assert_eq!(error.code, "unsupported_flag_for_accelerator");
        let result = client.exec_python("sess", "print(1)", 5).unwrap();
        assert_eq!(result.returncode, 127);
    }
}
