use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const REPO: &str = default_repo();
const fn default_repo() -> &'static str {
    let url = env!("CARGO_PKG_REPOSITORY").as_bytes();
    let prefix = "https://github.com/".len();
    let (_, slug) = url.split_at(prefix);
    match std::str::from_utf8(slug) {
        Ok(text) => text,
        Err(_) => "",
    }
}

const MAX_DOWNLOAD_BYTES: u64 = 200 * 1024 * 1024;

pub fn parse_version(tag: &str) -> Option<(u64, u64, u64)> {
    let trimmed = tag.trim().strip_prefix('v').unwrap_or(tag.trim());
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

pub fn asset_name_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("macos", "aarch64") => Some("fornax-macos-aarch64"),
        ("linux", "x86_64") => Some("fornax-linux-x86_64"),
        _ => None,
    }
}

pub fn current_asset_name() -> Option<&'static str> {
    asset_name_for(std::env::consts::OS, std::env::consts::ARCH)
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_secs(120)).build()
}

pub fn check_for_update(repo: &str, current_version: &str) -> Result<Value, String> {
    let url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let response = agent()
        .get(&url)
        .set("Accept", "application/vnd.github+json")
        .set("User-Agent", &format!("fornax/{current_version}"))
        .call();
    match response {
        Ok(reply) => {
            let text = reply.into_string().map_err(|error| format!("GitHub API error: {error}"))?;
            let data: Value = serde_json::from_str(&text).map_err(|error| format!("GitHub API error: {error}"))?;
            let tag = data["tag_name"].as_str().unwrap_or("").trim().to_string();
            let current = parse_version(current_version);
            let latest = parse_version(&tag);
            Ok(json!({
                "repo": repo,
                "current_version": current_version,
                "latest_tag": tag,
                "update_available": matches!((current, latest), (Some(cur), Some(new)) if new > cur),
                "html_url": data["html_url"].as_str().unwrap_or(""),
            }))
        }
        Err(ureq::Error::Status(404, _)) => Ok(json!({
            "repo": repo,
            "current_version": current_version,
            "latest_tag": null,
            "update_available": false,
            "status": "no_releases_published",
        })),
        Err(ureq::Error::Status(code, _)) => Err(format!("GitHub API HTTP {code}")),
        Err(_) => Err("GitHub API request failed".to_string()),
    }
}

fn download(url: &str) -> Result<Vec<u8>, String> {
    let reply = agent()
        .get(url)
        .set("User-Agent", "fornax-updater")
        .call()
        .map_err(|error| match error {
            ureq::Error::Status(code, _) => format!("download failed with HTTP {code}"),
            ureq::Error::Transport(_) => "download failed".to_string(),
        })?;
    let mut bytes = Vec::new();
    reply
        .into_reader()
        .take(MAX_DOWNLOAD_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("download interrupted: {error}"))?;
    Ok(bytes)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn expected_digest(checksum_file: &str) -> Option<String> {
    checksum_file
        .split_whitespace()
        .next()
        .map(str::to_lowercase)
        .filter(|digest| digest.len() == 64 && digest.chars().all(|ch| ch.is_ascii_hexdigit()))
}

pub fn install_binary(bytes: &[u8], target: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut staged: PathBuf = target.to_path_buf();
    let mut staged_name = staged.file_name().map(|name| name.to_os_string()).unwrap_or_default();
    staged_name.push(".new");
    staged.set_file_name(staged_name);
    std::fs::write(&staged, bytes).map_err(|error| format!("cannot write update: {error}"))?;
    std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755))
        .map_err(|error| format!("cannot mark update executable: {error}"))?;
    std::fs::rename(&staged, target).map_err(|error| {
        let _ = std::fs::remove_file(&staged);
        format!("cannot replace binary: {error}")
    })
}

pub fn apply_update(repo: &str, current_version: &str) -> Result<Value, String> {
    let info = check_for_update(repo, current_version)?;
    let tag = info["latest_tag"].as_str().unwrap_or("").to_string();
    if info["update_available"] != json!(true) || tag.is_empty() {
        let mut result = info;
        result["action"] = json!("up_to_date");
        return Ok(result);
    }
    let asset = current_asset_name().ok_or_else(|| "no prebuilt binary for this platform".to_string())?;
    let base = format!("https://github.com/{repo}/releases/download/{tag}");
    let binary = download(&format!("{base}/{asset}"))?;
    let checksum_text = String::from_utf8_lossy(&download(&format!("{base}/{asset}.sha256"))?).into_owned();
    let expected = expected_digest(&checksum_text).ok_or_else(|| "release checksum file is malformed".to_string())?;
    if sha256_hex(&binary) != expected {
        return Err("downloaded binary failed sha256 verification".to_string());
    }
    let target = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|error| format!("cannot locate current binary: {error}"))?;
    install_binary(&binary, &target)?;
    let mut result = info;
    result["action"] = json!("updated");
    result["tag"] = json!(tag);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_parsing() {
        assert_eq!(parse_version("v1.0.0"), Some((1, 0, 0)));
        assert_eq!(parse_version("0.2.1"), Some((0, 2, 1)));
        assert_eq!(parse_version("v0.2.1-bad"), None);
        assert_eq!(parse_version("v1.0"), None);
        assert!(parse_version("v1.0.1") > parse_version("v1.0.0"));
    }

    #[test]
    fn asset_names_cover_supported_targets() {
        assert_eq!(asset_name_for("macos", "aarch64"), Some("fornax-macos-aarch64"));
        assert_eq!(asset_name_for("linux", "x86_64"), Some("fornax-linux-x86_64"));
        assert_eq!(asset_name_for("windows", "x86_64"), None);
    }

    #[test]
    fn checksum_verification_helpers() {
        let digest = sha256_hex(b"fornax");
        assert_eq!(digest.len(), 64);
        assert_eq!(expected_digest(&format!("{} fornax-linux-x86_64\n", digest.to_uppercase())), Some(digest));
        assert_eq!(expected_digest("not-a-digest file"), None);
    }

    #[test]
    fn install_replaces_binary_atomically() {
        let dir = std::env::temp_dir().join(format!("fornax-upd-{}", crate::util::random_hex(4)));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("fornax");
        std::fs::write(&target, b"old").unwrap();
        install_binary(b"new", &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"new");
        assert!(!dir.join("fornax.new").exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
