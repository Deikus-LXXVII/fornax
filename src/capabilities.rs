use crate::errors::{CapabilityValidationError, ValidationResult};
use crate::util::{run_process, which};
use regex::Regex;
use serde_json::{json, Map, Number, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, UNIX_EPOCH};

pub static SESSION_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$").expect("session regex"));
static ANSI_ESCAPE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*[A-Za-z]").expect("ansi regex"));
static BOX_BORDER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[│╭╮╰╯─]+").expect("box regex"));
static OPTION_FLAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"--[a-z][a-z0-9-]*").expect("flag regex"));
static NEXT_OPTION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n[ \t]*--[a-z][a-z0-9-]*\b").expect("option regex"));
static SUPPORTED_LIST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)Supported:\s*([A-Za-z0-9_, \t\n-]+?)(?:\.|\n\s*\n|\z)").expect("supported regex")
});
static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z0-9_]+").expect("token regex"));
static NESTED_QUANTIFIER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\([^)]*[+*?]\)[+*?{]").expect("nested regex"));

pub const CANONICAL_ACCELERATORS: [&str; 8] = ["H100", "G4", "A100", "L4", "T4", "v6e1", "v5e1", "CPU"];
pub const PRECISIONS: [&str; 6] = ["bf16", "fp16", "fp32", "fp8", "int4", "int8"];

#[derive(Debug, Clone, PartialEq)]
pub struct AcceleratorSpec {
    pub name: String,
    pub kind: String,
    pub cli_flag: String,
    pub supports_high_mem: bool,
    pub shapes: Vec<String>,
    pub vram_gb: Option<u32>,
    pub notes: String,
}

impl AcceleratorSpec {
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "kind": self.kind,
            "cli_flag": if self.cli_flag.is_empty() { Value::Null } else { Value::String(self.cli_flag.clone()) },
            "supports_high_mem": self.supports_high_mem,
            "shapes": self.shapes,
            "vram_gb": self.vram_gb,
            "notes": self.notes,
        })
    }
}

fn spec(
    name: &str,
    kind: &str,
    cli_flag: &str,
    supports_high_mem: bool,
    vram_gb: Option<u32>,
    notes: &str,
) -> AcceleratorSpec {
    let shapes: &[&str] = if supports_high_mem { &["standard", "high_mem"] } else { &["single"] };
    AcceleratorSpec {
        name: name.to_string(),
        kind: kind.to_string(),
        cli_flag: cli_flag.to_string(),
        supports_high_mem,
        shapes: shapes.iter().map(|shape| shape.to_string()).collect(),
        vram_gb,
        notes: notes.to_string(),
    }
}

pub fn builtin_specs() -> Vec<AcceleratorSpec> {
    vec![
        spec("H100", "gpu", "--gpu", false, Some(80), "NVIDIA H100; single fixed machine shape, does not accept --high-mem."),
        spec("G4", "gpu", "--gpu", false, Some(96), "NVIDIA RTX PRO 6000 (96 GB VRAM); single fixed machine shape, does not accept --high-mem."),
        spec("A100", "gpu", "--gpu", true, Some(40), "NVIDIA A100; supports standard and --high-mem shapes."),
        spec("L4", "gpu", "--gpu", false, Some(24), "NVIDIA L4; single fixed machine shape, does not accept --high-mem."),
        spec("T4", "gpu", "--gpu", true, Some(16), "NVIDIA T4; supports standard and --high-mem shapes."),
        spec("v6e1", "tpu", "--tpu", false, None, "Cloud TPU v6e-1; single fixed machine shape, does not accept --high-mem."),
        spec("v5e1", "tpu", "--tpu", false, None, "Cloud TPU v5e-1; single fixed machine shape, does not accept --high-mem."),
        spec("CPU", "cpu", "", true, None, "CPU runtime (omit --gpu/--tpu); supports standard and --high-mem shapes."),
    ]
}

pub fn canonical_accelerator(raw: &str) -> Option<&'static str> {
    let needle = raw.trim().to_lowercase();
    CANONICAL_ACCELERATORS
        .iter()
        .copied()
        .find(|name| name.to_lowercase() == needle)
}

#[derive(Debug, Clone)]
pub struct CliCapabilities {
    pub colab_bin: String,
    pub probed: bool,
    pub supported: HashSet<String>,
    pub has_high_mem: bool,
    pub flags: BTreeSet<String>,
    pub specs: Vec<AcceleratorSpec>,
}

impl CliCapabilities {
    pub fn spec_named(&self, name: &str) -> Option<&AcceleratorSpec> {
        self.specs.iter().find(|candidate| candidate.name == name)
    }

    pub fn spec_for(&self, raw: &str) -> Option<&AcceleratorSpec> {
        let needle = raw.trim().to_lowercase();
        self.specs
            .iter()
            .find(|candidate| candidate.name.to_lowercase() == needle && self.supported.contains(&candidate.name))
    }

    pub fn ordered_supported_names(&self) -> Vec<String> {
        let mut ordered: Vec<String> = CANONICAL_ACCELERATORS
            .iter()
            .filter(|name| self.supported.contains(**name))
            .map(|name| name.to_string())
            .collect();
        let mut extras: Vec<String> = self
            .supported
            .iter()
            .filter(|name| !CANONICAL_ACCELERATORS.contains(&name.as_str()))
            .cloned()
            .collect();
        extras.sort();
        ordered.extend(extras);
        ordered
    }

    pub fn high_mem_tiers(&self) -> Vec<String> {
        let mut tiers: Vec<String> = self
            .ordered_supported_names()
            .into_iter()
            .filter(|name| self.spec_named(name).is_some_and(|spec| spec.supports_high_mem))
            .collect();
        tiers.sort();
        tiers
    }

    pub fn single_shape_tiers(&self) -> Vec<String> {
        let mut tiers: Vec<String> = self
            .ordered_supported_names()
            .into_iter()
            .filter(|name| self.spec_named(name).is_some_and(|spec| !spec.supports_high_mem))
            .collect();
        tiers.sort();
        tiers
    }

    pub fn to_json(&self) -> Value {
        let ordered = self.ordered_supported_names();
        let spec_list: Vec<Value> = ordered
            .iter()
            .filter_map(|name| self.spec_named(name))
            .map(AcceleratorSpec::to_json)
            .collect();
        let high_mem = if self.has_high_mem { self.high_mem_tiers() } else { Vec::new() };
        json!({
            "colab_bin": self.colab_bin,
            "cli_probed": self.probed,
            "has_high_mem_flag": self.has_high_mem,
            "cli_flags": self.flags.iter().collect::<Vec<_>>(),
            "accelerators": spec_list,
            "supported_tiers": ordered,
            "high_mem_supported_tiers": high_mem,
            "single_shape_tiers": self.single_shape_tiers(),
        })
    }
}

pub fn default_cli_capabilities(colab_bin: &str) -> CliCapabilities {
    CliCapabilities {
        colab_bin: colab_bin.to_string(),
        probed: false,
        supported: CANONICAL_ACCELERATORS.iter().map(|name| name.to_string()).collect(),
        has_high_mem: true,
        flags: ["--session", "--gpu", "--tpu", "--high-mem"].iter().map(|flag| flag.to_string()).collect(),
        specs: builtin_specs(),
    }
}

fn extract_option_block<'a>(cleaned_help: &'a str, option_flag: &str) -> &'a str {
    let start_pattern = format!(r"(?:^|\n)[ \t]*{}\b", regex::escape(option_flag));
    let Ok(start_regex) = Regex::new(&start_pattern) else {
        return "";
    };
    let Some(start) = start_regex.find(cleaned_help) else {
        return "";
    };
    let rest = &cleaned_help[start.end()..];
    let end = NEXT_OPTION_RE.find(rest).map_or(rest.len(), |next| next.start());
    &rest[..end]
}

fn upsert_spec(specs: &mut Vec<AcceleratorSpec>, new_spec: AcceleratorSpec) {
    match specs.iter_mut().find(|existing| existing.name == new_spec.name) {
        Some(existing) => *existing = new_spec,
        None => specs.push(new_spec),
    }
}

pub fn parse_colab_new_help(help_text: &str, colab_bin: &str) -> CliCapabilities {
    let without_ansi = ANSI_ESCAPE_RE.replace_all(help_text, "");
    let cleaned = BOX_BORDER_RE.replace_all(&without_ansi, " ").into_owned();
    let flags: BTreeSet<String> = OPTION_FLAG_RE
        .find_iter(&cleaned)
        .map(|found| found.as_str().to_string())
        .collect();
    if flags.is_empty() {
        return default_cli_capabilities(colab_bin);
    }

    let has_high_mem = flags.contains("--high-mem");
    let mut specs = builtin_specs();
    let mut supported: HashSet<String> = HashSet::from(["CPU".to_string()]);
    let builtin = builtin_specs();

    for (option_flag, kind) in [("--gpu", "gpu"), ("--tpu", "tpu")] {
        let block = extract_option_block(&cleaned, option_flag);
        let supported_match = if block.is_empty() { None } else { SUPPORTED_LIST_RE.captures(block) };
        let Some(captures) = supported_match else {
            if flags.contains(option_flag) {
                for builtin_spec in builtin.iter().filter(|candidate| candidate.kind == kind) {
                    supported.insert(builtin_spec.name.clone());
                }
            }
            continue;
        };
        let mut parsed_family = false;
        for token in TOKEN_RE.find_iter(&captures[1]) {
            let token = token.as_str();
            match canonical_accelerator(token) {
                Some(canonical)
                    if builtin.iter().any(|candidate| candidate.name == canonical && candidate.kind == kind) =>
                {
                    supported.insert(canonical.to_string());
                }
                _ => {
                    let normalized = if kind == "gpu" { token.to_uppercase() } else { token.to_lowercase() };
                    upsert_spec(
                        &mut specs,
                        AcceleratorSpec {
                            name: normalized.clone(),
                            kind: kind.to_string(),
                            cli_flag: option_flag.to_string(),
                            supports_high_mem: false,
                            shapes: vec!["single".to_string()],
                            vram_gb: None,
                            notes: format!("Discovered from installed colab CLI ({option_flag} {normalized})."),
                        },
                    );
                    supported.insert(normalized);
                }
            }
            parsed_family = true;
        }
        if !parsed_family && flags.contains(option_flag) {
            for builtin_spec in builtin.iter().filter(|candidate| candidate.kind == kind) {
                supported.insert(builtin_spec.name.clone());
            }
        }
    }

    CliCapabilities {
        colab_bin: colab_bin.to_string(),
        probed: true,
        supported,
        has_high_mem,
        flags,
        specs,
    }
}

static PROBE_CACHE: LazyLock<Mutex<HashMap<(String, u128), CliCapabilities>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn probe_cli_capabilities(colab_bin: &str) -> CliCapabilities {
    let resolved = which(colab_bin)
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| colab_bin.to_string());
    let modified_ns = std::fs::metadata(&resolved)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |elapsed| elapsed.as_nanos());
    let cache_key = (resolved.clone(), modified_ns);
    if modified_ns != 0 {
        if let Some(cached) = PROBE_CACHE.lock().ok().and_then(|cache| cache.get(&cache_key).cloned()) {
            return cached;
        }
    }
    let output = run_process(
        &resolved,
        &["new".to_string(), "--help".to_string()],
        None,
        Duration::from_secs(10),
    );
    let capabilities = if output.code == Some(0) {
        parse_colab_new_help(&format!("{}\n{}", output.stdout, output.stderr), &resolved)
    } else {
        default_cli_capabilities(&resolved)
    };
    if capabilities.probed && modified_ns != 0 {
        if let Ok(mut cache) = PROBE_CACHE.lock() {
            cache.insert(cache_key, capabilities.clone());
        }
    }
    capabilities
}

const SESSION_NAME_RULE: &str = "1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$";

pub fn validate_session_name(name: &str) -> ValidationResult<String> {
    let cleaned = name.trim();
    if cleaned.is_empty() {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            "session must be a non-empty string",
            "session",
            json!(name),
            json!(SESSION_NAME_RULE),
            "Pass a short alphanumeric session name such as 'train-g4' (no leading '-' or spaces).",
        ));
    }
    if !SESSION_NAME_RE.is_match(cleaned) {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            format!("invalid session name '{cleaned}'"),
            "session",
            json!(cleaned),
            json!(SESSION_NAME_RULE),
            "Use letters, digits, '.', '_' or '-' and start with an alphanumeric character.",
        ));
    }
    Ok(cleaned.to_string())
}

pub fn validate_existing_session_arg(name: &str) -> ValidationResult<String> {
    let allowed = "non-empty session name not starting with '-'";
    let cleaned = name.trim();
    if cleaned.is_empty() {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            "session must be a non-empty string",
            "session",
            json!(name),
            json!(allowed),
            "Pass the name of an active Colab session.",
        ));
    }
    if cleaned.starts_with('-') || cleaned.contains('\n') || cleaned.contains('\r') || cleaned.contains('\0') {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            format!("invalid session name '{cleaned}'"),
            "session",
            json!(cleaned),
            json!(allowed),
            "Session names cannot start with '-' or contain control characters.",
        ));
    }
    Ok(cleaned.to_string())
}

fn proc_pattern_error(message: String, requested: Value, allowed: &str, hint: &str) -> CapabilityValidationError {
    CapabilityValidationError::new(
        "invalid_parameter_value",
        message,
        "proc_pattern",
        requested,
        json!(allowed),
        hint,
    )
}

pub fn validate_proc_pattern(pattern: &str) -> ValidationResult<String> {
    let cleaned = pattern.trim();
    if cleaned.is_empty() {
        return Ok(String::new());
    }
    let length = cleaned.chars().count();
    if length > 256 {
        return Err(proc_pattern_error(
            format!("proc_pattern is too long ({length} chars, max 256)"),
            json!(cleaned.chars().take(80).collect::<String>()),
            "regex string <= 256 characters",
            "Shorten proc_pattern or omit it to track the launched job's PID/PGID automatically.",
        ));
    }
    if NESTED_QUANTIFIER_RE.is_match(cleaned) {
        return Err(proc_pattern_error(
            format!("proc_pattern '{cleaned}' contains nested quantifiers that can cause slow regex backtracking"),
            json!(cleaned),
            "linear-time regex without nested quantifiers",
            "Simplify proc_pattern (e.g. 'train_s2|arachne_s2') or omit it to rely on automatic PID/PGID tracking.",
        ));
    }
    let compiled = Regex::new(cleaned).map_err(|error| {
        proc_pattern_error(
            format!("invalid regex in proc_pattern '{cleaned}': {error}"),
            json!(cleaned),
            "valid regular expression (linear-time syntax without lookaround or backreferences)",
            "Fix the regular expression syntax in proc_pattern or omit it to rely on automatic PID/PGID tracking.",
        )
    })?;
    if compiled.is_match("") {
        return Err(proc_pattern_error(
            format!("proc_pattern '{cleaned}' matches the empty string and would falsely report dead jobs as alive"),
            json!(cleaned),
            "non-empty-matching regex (no trailing '|', '.*', or optional-only pattern)",
            "Remove trailing '|' or optional-only quantifiers in proc_pattern, or omit it to track PID/PGID automatically.",
        ));
    }
    let ci_compiled = Regex::new(&format!("(?i){cleaned}")).unwrap_or(compiled);
    const GENERIC_VM_CMDLINES: [&str; 7] = [
        "python",
        "python3",
        "/usr/bin/python3 -c pass",
        "/usr/bin/python3 -m colab",
        "/bin/bash -lc true",
        "/bin/sh -c true",
        "systemd",
    ];
    if GENERIC_VM_CMDLINES.iter().any(|sample| ci_compiled.is_match(sample)) {
        return Err(proc_pattern_error(
            format!("proc_pattern '{cleaned}' is too generic and matches background VM processes"),
            json!(cleaned),
            "job-specific script or module name regex (must not match bare python, bash, sh, or wildcard '.')",
            "Use a job-specific script or module name in proc_pattern (e.g. 'train_s2.py|eval_s2.py'), or omit it to track PID/PGID automatically.",
        ));
    }
    Ok(cleaned.to_string())
}

pub fn validate_runtime_request(
    tiers: &[String],
    high_mem: bool,
    cli_caps: Option<&CliCapabilities>,
) -> ValidationResult<Vec<String>> {
    if tiers.is_empty() {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_value",
            "tiers must be a non-empty list of supported accelerators",
            "tiers",
            json!(tiers),
            json!(CANONICAL_ACCELERATORS),
            "Pass an ordered list such as ['G4', 'A100', 'L4'].",
        ));
    }
    let default_caps;
    let caps = match cli_caps {
        Some(caps) => caps,
        None => {
            default_caps = default_cli_capabilities("colab");
            &default_caps
        }
    };
    let allowed_tiers = caps.ordered_supported_names();
    let mut normalized: Vec<String> = Vec::new();
    for raw in tiers {
        if raw.trim().is_empty() {
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("tier entry must be a non-empty string, got '{raw}'"),
                "tiers",
                json!(tiers),
                json!(allowed_tiers),
                format!("Use only supported accelerators: {}.", allowed_tiers.join(", ")),
            ));
        }
        let Some(found) = caps.spec_for(raw) else {
            return Err(CapabilityValidationError::new(
                "unknown_accelerator",
                format!("unsupported accelerator '{raw}'"),
                "tiers",
                json!(raw),
                json!(allowed_tiers),
                format!("Choose only from supported Colab accelerators: {}.", allowed_tiers.join(", ")),
            ));
        };
        if !normalized.contains(&found.name) {
            normalized.push(found.name.clone());
        }
    }

    if high_mem {
        if !caps.has_high_mem {
            return Err(CapabilityValidationError::new(
                "unsupported_flag_for_accelerator",
                "installed colab CLI does not support --high-mem",
                "high_mem",
                json!({"tiers": normalized, "high_mem": true}),
                json!({"has_high_mem_flag": false}),
                "Retry with high_mem=false.",
            ));
        }
        let incompatible: Vec<String> = normalized
            .iter()
            .filter(|tier| caps.spec_named(tier).is_none_or(|spec| !spec.supports_high_mem))
            .cloned()
            .collect();
        if !incompatible.is_empty() {
            let mut high_mem_tiers: Vec<String> = allowed_tiers
                .iter()
                .filter(|tier| caps.spec_named(tier).is_some_and(|spec| spec.supports_high_mem))
                .cloned()
                .collect();
            high_mem_tiers.sort();
            let mut single_shape_tiers: Vec<String> = allowed_tiers
                .iter()
                .filter(|tier| caps.spec_named(tier).is_some_and(|spec| !spec.supports_high_mem))
                .cloned()
                .collect();
            single_shape_tiers.sort();
            let joined = incompatible.join(", ");
            return Err(CapabilityValidationError::new(
                "unsupported_flag_for_accelerator",
                format!(
                    "high_mem=true is not valid for {joined}: these accelerators use a single fixed machine shape and do not accept --high-mem"
                ),
                "high_mem",
                json!({"tiers": normalized, "high_mem": true}),
                json!({
                    "high_mem_supported_tiers": high_mem_tiers,
                    "single_shape_tiers": single_shape_tiers,
                }),
                format!(
                    "Do not assume {joined} is unavailable on the account; passing --high-mem on single-shape GPUs can trigger HTTP 400. Retry with high_mem=false for {joined}, or use high_mem=true only with {}.",
                    high_mem_tiers.join(", ")
                ),
            ));
        }
    }
    Ok(normalized)
}

fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn check_and_coerce_json_type(field: &str, value: &Value, expected: &str) -> ValidationResult<Value> {
    let acceptable = match expected {
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "integer" => match value {
            Value::Number(number) if number.is_i64() || number.is_u64() => true,
            Value::Number(number) => {
                if let Some(float) = number.as_f64().filter(|float| float.is_finite() && float.fract() == 0.0) {
                    return Ok(Value::Number(Number::from(float as i64)));
                }
                false
            }
            _ => false,
        },
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => true,
    };
    if acceptable {
        return Ok(value.clone());
    }
    Err(CapabilityValidationError::new(
        "invalid_parameter_type",
        format!("parameter '{field}' must be {expected}, got {}", python_type_name(value)),
        field,
        value.clone(),
        json!(expected),
        format!("Pass '{field}' as a JSON {expected}."),
    ))
}

pub fn validate_tool_arguments(tool_schema: &Value, arguments: &Value) -> ValidationResult<Map<String, Value>> {
    let Some(arguments) = arguments.as_object() else {
        return Err(CapabilityValidationError::new(
            "invalid_parameter_type",
            "tool arguments must be a JSON object",
            "arguments",
            arguments.clone(),
            json!("object"),
            "Pass arguments as a JSON object matching the tool schema.",
        ));
    };
    let tool_name = tool_schema.get("name").and_then(Value::as_str).unwrap_or("tool");
    let schema = tool_schema.get("inputSchema").cloned().unwrap_or_else(|| json!({}));
    let empty_props = Map::new();
    let props = schema.get("properties").and_then(Value::as_object).unwrap_or(&empty_props);
    let required: Vec<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let mut unknown: Vec<String> = arguments.keys().filter(|key| !props.contains_key(*key)).cloned().collect();
    unknown.sort();
    if !unknown.is_empty() {
        let mut allowed: Vec<String> = props.keys().cloned().collect();
        allowed.sort();
        let allowed_text = if allowed.is_empty() { "(none)".to_string() } else { allowed.join(", ") };
        return Err(CapabilityValidationError::new(
            "unknown_parameter",
            format!("unknown parameter(s) for {tool_name}: {}", unknown.join(", ")),
            &unknown[0],
            json!(unknown),
            json!(allowed),
            format!(
                "Remove unsupported parameter(s) ({}). Allowed parameters: {allowed_text}.",
                unknown.join(", ")
            ),
        ));
    }

    for required_key in &required {
        if arguments.get(*required_key).is_none_or(Value::is_null) {
            let expected = props
                .get(*required_key)
                .and_then(|spec| spec.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("any");
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("missing required parameter '{required_key}'"),
                required_key,
                Value::Null,
                json!(format!("required ({expected})")),
                format!("Provide required parameter '{required_key}'."),
            ));
        }
    }

    let mut cleaned = Map::new();
    for (key, raw_value) in arguments {
        if raw_value.is_null() && !required.contains(&key.as_str()) {
            continue;
        }
        let key_spec = &props[key];
        let expected_type = key_spec.get("type").and_then(Value::as_str);
        let mut value = match expected_type {
            Some(expected) => check_and_coerce_json_type(key, raw_value, expected)?,
            None => raw_value.clone(),
        };
        match expected_type {
            Some("integer") => validate_integer_bounds(key, &value, key_spec)?,
            Some("string") => validate_string_rules(key, &value, key_spec)?,
            Some("array") => value = validate_array_rules(key, &value, key_spec)?,
            _ => {}
        }
        cleaned.insert(key.clone(), value);
    }
    Ok(cleaned)
}

fn validate_integer_bounds(key: &str, value: &Value, key_spec: &Value) -> ValidationResult<()> {
    let number = value.as_i64().unwrap_or(0);
    if let Some(minimum) = key_spec.get("minimum").and_then(Value::as_i64) {
        if number < minimum {
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("parameter '{key}' must be >= {minimum}, got {number}"),
                key,
                value.clone(),
                json!({"minimum": minimum, "maximum": key_spec.get("maximum")}),
                format!("Set '{key}' to at least {minimum}."),
            ));
        }
    }
    if let Some(maximum) = key_spec.get("maximum").and_then(Value::as_i64) {
        if number > maximum {
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("parameter '{key}' must be <= {maximum}, got {number}"),
                key,
                value.clone(),
                json!({"minimum": key_spec.get("minimum"), "maximum": maximum}),
                format!("Set '{key}' to at most {maximum}."),
            ));
        }
    }
    Ok(())
}

fn validate_string_rules(key: &str, value: &Value, key_spec: &Value) -> ValidationResult<()> {
    let text = value.as_str().unwrap_or("");
    if let Some(min_length) = key_spec.get("minLength").and_then(Value::as_u64).filter(|length| *length > 0) {
        if (text.trim().chars().count() as u64) < min_length {
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("parameter '{key}' must be non-empty"),
                key,
                value.clone(),
                json!(format!("non-empty string (minLength={min_length})")),
                format!("Provide a non-empty string for '{key}'."),
            ));
        }
    }
    if let Some(options) = key_spec.get("enum").and_then(Value::as_array) {
        if !options.iter().any(|option| option == value) {
            let names: Vec<String> = options
                .iter()
                .map(|option| option.as_str().map_or_else(|| option.to_string(), str::to_string))
                .collect();
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("unsupported value '{text}' for '{key}'"),
                key,
                value.clone(),
                json!(options),
                format!("Choose one of: {}.", names.join(", ")),
            ));
        }
    }
    Ok(())
}

fn validate_array_rules(key: &str, value: &Value, key_spec: &Value) -> ValidationResult<Value> {
    let items = value.as_array().cloned().unwrap_or_default();
    if let Some(min_items) = key_spec.get("minItems").and_then(Value::as_u64).filter(|count| *count > 0) {
        if (items.len() as u64) < min_items {
            return Err(CapabilityValidationError::new(
                "invalid_parameter_value",
                format!("parameter '{key}' must contain at least {min_items} item(s)"),
                key,
                value.clone(),
                json!(format!("array with minItems={min_items}")),
                format!("Pass at least {min_items} item(s) in '{key}'."),
            ));
        }
    }
    let item_type = key_spec
        .get("items")
        .and_then(|item_spec| item_spec.get("type"))
        .and_then(Value::as_str);
    let mut coerced = Vec::with_capacity(items.len());
    for (index, element) in items.iter().enumerate() {
        coerced.push(match item_type {
            Some(expected) => check_and_coerce_json_type(&format!("{key}[{index}]"), element, expected)?,
            None => element.clone(),
        });
    }
    Ok(Value::Array(coerced))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiers(list: &[&str]) -> Vec<String> {
        list.iter().map(|tier| tier.to_string()).collect()
    }

    #[test]
    fn high_mem_rejected_on_single_shape_tiers() {
        let err = validate_runtime_request(&tiers(&["G4", "A100"]), true, None).unwrap_err();
        assert_eq!(err.code, "unsupported_flag_for_accelerator");
        assert_eq!(err.invalid_field, "high_mem");
        assert_eq!(
            validate_runtime_request(&tiers(&["a100", "T4", "cpu"]), true, None).unwrap(),
            tiers(&["A100", "T4", "CPU"])
        );
    }

    #[test]
    fn unknown_accelerator_and_old_cli_help() {
        let err = validate_runtime_request(&tiers(&["RTX5090"]), false, None).unwrap_err();
        assert_eq!(err.code, "unknown_accelerator");
        let old_help = "Usage: colab new [OPTIONS]\n\
            │ --session -s <str> Session name │\n\
            │ --gpu <str> GPU accelerator variant. Supported: T4, L4, A100. If omitted (along with --tpu), CPU. │\n\
            │ --tpu <str> TPU accelerator variant. Supported: V5E1. │\n\
            │ --high-mem <bool> High RAM │\n";
        let caps = parse_colab_new_help(old_help, "/fake/colab");
        assert!(caps.probed);
        assert!(!caps.supported.contains("G4"));
        assert!(caps.supported.contains("v5e1"));
        let err = validate_runtime_request(&tiers(&["G4"]), false, Some(&caps)).unwrap_err();
        assert_eq!(err.code, "unknown_accelerator");
    }

    #[test]
    fn future_cli_discovers_new_gpu() {
        let help = "Usage: colab new [OPTIONS]\n│ --gpu <str> Supported: T4, G4, B200. │\n│ --high-mem <bool> High RAM │\n";
        let caps = parse_colab_new_help(help, "/fake/colab");
        assert_eq!(validate_runtime_request(&tiers(&["b200"]), false, Some(&caps)).unwrap(), tiers(&["B200"]));
        assert!(caps.ordered_supported_names().contains(&"B200".to_string()));
    }

    #[test]
    fn proc_pattern_rules() {
        assert_eq!(validate_proc_pattern("[unclosed").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern("train\\.py|").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern("(a+)+$").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern("  ").unwrap(), "");
        assert_eq!(validate_proc_pattern("train_s2|arachne_s2").unwrap(), "train_s2|arachne_s2");
        assert!(validate_proc_pattern(&"a".repeat(300)).is_err());
        assert_eq!(validate_proc_pattern("python").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern("python3").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern(".").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern(".+").unwrap_err().invalid_field, "proc_pattern");
        assert_eq!(validate_proc_pattern("bash").unwrap_err().invalid_field, "proc_pattern");
    }

    #[test]
    fn session_name_rules() {
        assert!(validate_session_name("--evil").is_err());
        assert_eq!(validate_session_name(" train-g4 ").unwrap(), "train-g4");
        assert!(validate_existing_session_arg("--evil").is_err());
        assert_eq!(validate_existing_session_arg("my session").unwrap(), "my session");
    }

    #[test]
    fn tool_argument_validation() {
        let schema = json!({
            "name": "demo",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hours": {"type": "integer", "minimum": 1, "maximum": 10},
                    "name": {"type": "string", "minLength": 1},
                    "flag": {"type": "boolean"},
                },
                "required": ["name"],
                "additionalProperties": false,
            },
        });
        let cleaned = validate_tool_arguments(&schema, &json!({"name": "x", "hours": 4.0})).unwrap();
        assert_eq!(cleaned["hours"], json!(4));
        assert_eq!(validate_tool_arguments(&schema, &json!({"name": "x", "hours": true})).unwrap_err().code, "invalid_parameter_type");
        assert_eq!(validate_tool_arguments(&schema, &json!({"name": "x", "extra": 1})).unwrap_err().code, "unknown_parameter");
        assert_eq!(validate_tool_arguments(&schema, &json!({"hours": 2})).unwrap_err().code, "invalid_parameter_value");
        assert_eq!(validate_tool_arguments(&schema, &json!({"name": "x", "hours": 11})).unwrap_err().code, "invalid_parameter_value");
        assert!(validate_tool_arguments(&schema, &json!({"name": "x", "flag": null})).is_ok());
        assert_eq!(validate_tool_arguments(&schema, &json!([])).unwrap_err().code, "invalid_parameter_type");
    }

    #[test]
    fn capabilities_json_lists_expected_tiers() {
        let caps = default_cli_capabilities("fake");
        let rendered = caps.to_json();
        assert_eq!(rendered["high_mem_supported_tiers"], json!(["A100", "CPU", "T4"]));
        assert!(rendered["single_shape_tiers"].as_array().unwrap().contains(&json!("G4")));
    }
}
