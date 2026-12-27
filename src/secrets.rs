use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use crate::util::{expand_home, home_dir, run_process};

pub const REFERENCE_PREFIX: &str = "op://";
pub const HIT_TTL: Duration = Duration::from_secs(3600);
pub const MISS_TTL: Duration = Duration::from_secs(300);
const READ_TIMEOUT: Duration = Duration::from_secs(10);
const REFERENCES_FILE_VARIABLE: &str = "FORNAX_SECRETS_FILE";
const OP_BINARY_VARIABLE: &str = "FORNAX_OP_BIN";

struct CachedRead {
    fetched_at: Instant,
    value: Option<String>,
}

static READS: LazyLock<Mutex<HashMap<String, CachedRead>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn is_reference(value: &str) -> bool {
    value.starts_with(REFERENCE_PREFIX)
}

fn environment_setting(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn secrets_file() -> PathBuf {
    if let Some(explicit) = environment_setting(REFERENCES_FILE_VARIABLE) {
        return expand_home(&explicit);
    }
    environment_setting("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".config"))
        .join("fornax")
        .join("secrets.env")
}

fn setting_in(text: &str, name: &str) -> Option<String> {
    text.lines()
        .filter_map(|line| line.trim().split_once('='))
        .find(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().trim_matches(['"', '\'']).to_string())
        .filter(|value| !value.is_empty())
}

fn file_setting(name: &str) -> Option<String> {
    setting_in(&std::fs::read_to_string(secrets_file()).ok()?, name)
}

pub fn op_binary() -> String {
    environment_setting(OP_BINARY_VARIABLE)
        .or_else(|| file_setting(OP_BINARY_VARIABLE))
        .map(|raw| expand_home(&raw).to_string_lossy().into_owned())
        .unwrap_or_else(|| "op".to_string())
}

pub fn read_arguments(reference: &str) -> Vec<String> {
    ["read", "--no-newline", reference].map(str::to_string).to_vec()
}

fn read_reference(reference: &str) -> Option<String> {
    let output = run_process(&op_binary(), &read_arguments(reference), None, READ_TIMEOUT);
    if output.code != Some(0) {
        return None;
    }
    Some(output.stdout.trim().to_string()).filter(|secret| !secret.is_empty())
}

fn read_cached(reference: &str) -> Option<String> {
    let mut reads = READS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(cached) = reads.get(reference) {
        let ttl = if cached.value.is_some() { HIT_TTL } else { MISS_TTL };
        if cached.fetched_at.elapsed() < ttl {
            return cached.value.clone();
        }
    }
    let value = read_reference(reference);
    if value.is_none() {
        eprintln!("1Password could not read {reference}; the next try is in {} seconds", MISS_TTL.as_secs());
    }
    reads.insert(reference.to_string(), CachedRead { fetched_at: Instant::now(), value: value.clone() });
    value
}

pub fn resolve_value(value: &str) -> String {
    if is_reference(value) {
        read_cached(value).unwrap_or_default()
    } else {
        value.to_string()
    }
}

pub fn configured_reference(name: &str) -> Option<String> {
    environment_setting(name).or_else(|| file_setting(name)).filter(|value| is_reference(value))
}

pub fn configured_secret(name: &str) -> Option<String> {
    if let Some(value) = environment_setting(name) {
        return Some(resolve_value(&value));
    }
    let value = file_setting(name)?;
    if !is_reference(&value) {
        eprintln!("{name} in {} is not an {REFERENCE_PREFIX} reference and is ignored", secrets_file().display());
        return Some(String::new());
    }
    Some(resolve_value(&value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_file_lines_are_matched_by_exact_name() {
        let text = "OTHER_NAME=op://v/other/f\n NAME = \"op://v/item/f\" \nEMPTY=\n";
        assert_eq!(setting_in(text, "NAME").as_deref(), Some("op://v/item/f"));
        assert_eq!(setting_in(text, "EMPTY"), None);
        assert_eq!(setting_in(text, "AME"), None);
    }

    #[test]
    fn plain_values_are_never_sent_to_the_onepassword_command() {
        assert_eq!(resolve_value("plain"), "plain");
    }
}
