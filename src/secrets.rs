use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex, MutexGuard};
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
    fresh: bool,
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
        .filter(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().trim_matches(['"', '\'']).to_string())
        .rfind(|value| !value.is_empty())
}

fn file_setting(name: &str) -> Result<Option<String>, String> {
    let path = secrets_file();
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(setting_in(&text, name)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("cannot read {}: {error}", path.display())),
    }
}

pub fn op_binary() -> String {
    environment_setting(OP_BINARY_VARIABLE)
        .or_else(|| file_setting(OP_BINARY_VARIABLE).ok().flatten())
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

fn cached_reads() -> MutexGuard<'static, HashMap<String, CachedRead>> {
    READS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn read_cached(reference: &str) -> Option<String> {
    if let Some(cached) = cached_reads().get(reference) {
        let ttl = if cached.fresh { HIT_TTL } else { MISS_TTL };
        if cached.fetched_at.elapsed() < ttl {
            return cached.value.clone();
        }
    }
    let read = read_reference(reference);
    let fresh = read.is_some();
    if !fresh {
        eprintln!("1Password could not read {reference}; the next try is in {} seconds", MISS_TTL.as_secs());
    }
    let mut reads = cached_reads();
    let value = read.or_else(|| reads.get(reference).and_then(|cached| cached.value.clone()));
    reads.insert(reference.to_string(), CachedRead { fetched_at: Instant::now(), fresh, value: value.clone() });
    value
}

pub fn resolve_value(value: &str) -> Result<String, String> {
    if !is_reference(value) {
        return Ok(value.to_string());
    }
    read_cached(value).ok_or_else(|| format!("1Password could not read {value}"))
}

pub fn reference_segments(reference: &str) -> Option<Vec<&str>> {
    let segments: Vec<&str> = reference.strip_prefix(REFERENCE_PREFIX)?.split('/').collect();
    let complete = matches!(segments.len(), 3 | 4) && !segments.contains(&"");
    complete.then_some(segments)
}

pub fn configured_reference(name: &str) -> Result<Option<String>, String> {
    let configured = match environment_setting(name) {
        Some(value) => Some(value),
        None => file_setting(name)?,
    };
    match configured {
        Some(value) if reference_segments(&value).is_none() => {
            Err(format!("{name} is not an {REFERENCE_PREFIX}vault/item/field reference"))
        }
        reference => Ok(reference),
    }
}

pub fn configured_secret(name: &str) -> Result<Option<String>, String> {
    if let Some(value) = environment_setting(name) {
        return resolve_value(&value).map(Some);
    }
    match file_setting(name)? {
        None => Ok(None),
        Some(value) if is_reference(&value) => resolve_value(&value).map(Some),
        Some(_) => Err(format!("{name} in {} is not an {REFERENCE_PREFIX} reference", secrets_file().display())),
    }
}

pub fn configured_secret_or(name: &str, fallback: impl FnOnce() -> String) -> String {
    match configured_secret(name) {
        Ok(configured) => configured.unwrap_or_else(fallback),
        Err(message) => {
            eprintln!("{message}");
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_file_lines_are_matched_by_exact_name() {
        let text = "OTHER_NAME=op://v/other/f\n NAME = \"op://v/item/f\" \nEMPTY=\n";
        assert_eq!(setting_in(text, "NAME").as_deref(), Some("op://v/item/f"));
        assert_eq!(setting_in("NAME=\nNAME=first\nNAME=last\nNAME=\n", "NAME").as_deref(), Some("last"));
        assert_eq!(setting_in(text, "EMPTY"), None);
        assert_eq!(setting_in(text, "AME"), None);
    }

    #[test]
    fn references_need_a_vault_an_item_and_a_field() {
        assert_eq!(reference_segments("op://v/i/f").unwrap(), ["v", "i", "f"]);
        assert_eq!(reference_segments("op://v/i/s/f").unwrap(), ["v", "i", "s", "f"]);
        for broken in ["op://", "op://v/i", "op://v//f", "op://v/i/s/f/x", "v/i/f"] {
            assert_eq!(reference_segments(broken), None, "{broken}");
        }
    }

    #[test]
    fn plain_values_are_never_sent_to_the_onepassword_command() {
        assert_eq!(resolve_value("plain").as_deref(), Ok("plain"));
    }
}
