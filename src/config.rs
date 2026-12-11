use crate::util::{home_dir, which};
use std::path::PathBuf;

pub const GPU_FALLBACK_ORDER: [&str; 6] = ["H100", "G4", "A100", "L4", "T4", "CPU"];
pub const DEFAULT_PORT: u16 = 8765;
pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_KEYCHAIN_SERVICE: &str = "fornax-token";
pub const WEBHOOK_KEYCHAIN_SERVICE: &str = "fornax-webhook";

#[derive(Debug, Clone)]
pub struct Config {
    pub data_dir: PathBuf,
    pub colab_bin: String,
    pub bind_host: String,
    pub bind_port: u16,
}

fn env_trimmed(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn resolve_colab_bin() -> String {
    if let Some(configured) = env_trimmed("FORNAX_COLAB_BIN") {
        return configured;
    }
    if let Some(found) = which("colab") {
        return found.to_string_lossy().into_owned();
    }
    let home = home_dir();
    [
        home.join(".local/bin/colab"),
        PathBuf::from("/opt/homebrew/bin/colab"),
        PathBuf::from("/usr/local/bin/colab"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
    .map_or_else(|| "colab".to_string(), |path| path.to_string_lossy().into_owned())
}

pub fn default_data_dir() -> PathBuf {
    if let Some(explicit) = env_trimmed("FORNAX_DATA_DIR") {
        return expand_home(&explicit);
    }
    let base = env_trimmed("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local/share"));
    base.join("fornax")
}

fn expand_home(raw: &str) -> PathBuf {
    match raw.strip_prefix("~/") {
        Some(rest) => home_dir().join(rest),
        None => PathBuf::from(raw),
    }
}

impl Config {
    pub fn from_env() -> Config {
        Config {
            data_dir: default_data_dir(),
            colab_bin: resolve_colab_bin(),
            bind_host: env_trimmed("FORNAX_HOST").unwrap_or_else(|| DEFAULT_HOST.to_string()),
            bind_port: env_trimmed("FORNAX_PORT")
                .and_then(|raw| raw.parse().ok())
                .unwrap_or(DEFAULT_PORT),
        }
    }

    pub fn for_data_dir(data_dir: PathBuf, colab_bin: &str) -> Config {
        Config {
            data_dir,
            colab_bin: colab_bin.to_string(),
            bind_host: DEFAULT_HOST.to_string(),
            bind_port: DEFAULT_PORT,
        }
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("state.sqlite")
    }

    pub fn socket_path(&self) -> PathBuf {
        self.data_dir.join("daemon.sock")
    }

    pub fn log_path(&self) -> PathBuf {
        self.data_dir.join("daemon.log")
    }

    pub fn experiments_dir(&self) -> PathBuf {
        self.data_dir.join("experiments")
    }
}
