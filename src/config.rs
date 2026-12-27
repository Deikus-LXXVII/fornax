use crate::secrets::{configured_secret, is_reference};
use crate::util::{expand_home, home_dir, keychain_secret, which};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const GPU_FALLBACK_ORDER: [&str; 6] = ["H100", "G4", "A100", "L4", "T4", "CPU"];
pub const DEFAULT_PORT: u16 = 8765;
pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_KEYCHAIN_SERVICE: &str = "fornax-token";
pub const T3_LOGIN_KEYCHAIN_SERVICE: &str = "fornax-t3-mcp";
pub const RELAY_ADMIN_KEYCHAIN_SERVICE: &str = "fornax-relay-admin";
const KEYCHAIN_HIT_TTL: Duration = Duration::from_secs(300);
const KEYCHAIN_MISS_TTL: Duration = Duration::from_secs(5);

struct CachedSecret {
    fetched_at: Instant,
    value: Option<String>,
}

static RELAY_ADMIN_SECRET_CACHE: Mutex<Option<CachedSecret>> = Mutex::new(None);

#[derive(Debug, Clone)]
pub struct Config {
    pub data_dir: PathBuf,
    pub colab_bin: String,
    pub bind_host: String,
    pub bind_port: u16,
    pub relay_admin_url: String,
    pub relay_public_url: String,
    pub relay_admin_token: String,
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

impl Config {
    pub fn from_env() -> Config {
        Config {
            data_dir: default_data_dir(),
            colab_bin: resolve_colab_bin(),
            bind_host: env_trimmed("FORNAX_HOST").unwrap_or_else(|| DEFAULT_HOST.to_string()),
            bind_port: env_trimmed("FORNAX_PORT")
                .and_then(|raw| raw.parse().ok())
                .unwrap_or(DEFAULT_PORT),
            relay_admin_url: env_trimmed("FORNAX_RELAY_ADMIN_URL").unwrap_or_default(),
            relay_public_url: env_trimmed("FORNAX_RELAY_PUBLIC_URL").unwrap_or_default(),
            relay_admin_token: env_trimmed("FORNAX_RELAY_ADMIN_TOKEN")
                .filter(|value| !is_reference(value))
                .unwrap_or_default(),
        }
    }

    pub fn for_data_dir(data_dir: PathBuf, colab_bin: &str) -> Config {
        Config {
            data_dir,
            colab_bin: colab_bin.to_string(),
            bind_host: DEFAULT_HOST.to_string(),
            bind_port: DEFAULT_PORT,
            relay_admin_url: String::new(),
            relay_public_url: String::new(),
            relay_admin_token: String::new(),
        }
    }

    pub fn resolve_relay_admin_token(&self) -> String {
        if !self.relay_admin_token.is_empty() {
            return self.relay_admin_token.clone();
        }
        if let Some(configured) = configured_secret("FORNAX_RELAY_ADMIN_TOKEN") {
            return configured;
        }
        let mut cache = RELAY_ADMIN_SECRET_CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.as_ref() {
            let ttl = if cached.value.is_some() { KEYCHAIN_HIT_TTL } else { KEYCHAIN_MISS_TTL };
            if cached.fetched_at.elapsed() < ttl {
                return cached.value.clone().unwrap_or_default();
            }
        }
        let value = keychain_secret(RELAY_ADMIN_KEYCHAIN_SERVICE);
        *cache = Some(CachedSecret { fetched_at: Instant::now(), value: value.clone() });
        value.unwrap_or_default()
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
