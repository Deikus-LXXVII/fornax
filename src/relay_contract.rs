pub const MIN_TTL_SEC: i64 = 300;
pub const MAX_TTL_SEC: i64 = 86_400;
pub const MIN_RELAY_TOKEN_TTL_SEC: f64 = 3600.0;
const MAX_PATH_CHARS: usize = 1024;

pub fn validate_job_id(job_id: &str) -> bool {
    let mut chars = job_id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    job_id.len() <= 64
        && first.is_ascii_alphanumeric()
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

pub fn validate_relpath(relpath: &str) -> Result<Vec<&str>, String> {
    if relpath.is_empty() || relpath.chars().count() > MAX_PATH_CHARS {
        return Err("path must be 1-1024 characters".to_string());
    }
    if relpath.starts_with('/') || relpath.contains('\\') || relpath.chars().any(char::is_control) {
        return Err("path must be relative and free of backslashes and control characters".to_string());
    }
    let components: Vec<&str> = relpath.split('/').collect();
    if components.iter().any(|part| matches!(*part, "" | "." | "..")) {
        return Err("path must not contain empty, '.' or '..' components".to_string());
    }
    Ok(components)
}

pub fn validate_drive_path(drive_path: &str) -> Result<(), String> {
    if drive_path.trim().is_empty() || drive_path.chars().count() > MAX_PATH_CHARS {
        return Err("drive path must be 1-1024 characters".to_string());
    }
    if drive_path.starts_with('/') || drive_path.starts_with('-') {
        return Err("drive path must not start with '/' or '-'".to_string());
    }
    if drive_path.chars().any(char::is_control) {
        return Err("drive path must not contain control characters".to_string());
    }
    if drive_path.split('/').any(|part| part == "..") {
        return Err("drive path must not contain '..'".to_string());
    }
    Ok(())
}
