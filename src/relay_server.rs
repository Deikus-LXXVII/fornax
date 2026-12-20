use crate::config::{default_data_dir, expand_home};
use crate::http::{constant_time_eq, percent_decode, write_response, MAX_BODY_BYTES, MAX_HEADER_BYTES};
use crate::scrub::scrub_colab_output;
use crate::server::LOOPBACK_HOSTS;
use crate::util::{ensure_private_dir, now_ts, run_process, truncate_chars, which};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

pub const STREAM_CHUNK_BYTES: usize = 64 * 1024;
pub const SUMS_FILE_NAME: &str = "sha256sums.txt";
pub const TOKEN_PREFIX: &str = "frx_";
pub const DEFAULT_TTL_SEC: i64 = 43_200;
pub const MIN_TTL_SEC: i64 = 300;
pub const MAX_TTL_SEC: i64 = 86_400;
const DEFAULT_MAX_FILE_BYTES: u64 = 25 * 1024 * 1024 * 1024;
const DEFAULT_MIN_FREE_GB: u64 = 20;
const DEFAULT_RETENTION_SEC: u64 = 86_400;
const DEFAULT_SWEEP_INTERVAL_SEC: u64 = 900;
const DEFAULT_RCLONE_TIMEOUT_SEC: u64 = 6 * 3600;
const IO_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_WORKER_CONNECTIONS: usize = 128;
const MAX_ADMIN_CONNECTIONS: usize = 32;
const MAX_PATH_CHARS: usize = 1024;
const LINGER_DRAIN_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
pub struct RelayServerConfig {
    pub data_dir: PathBuf,
    pub worker_host: String,
    pub worker_port: u16,
    pub admin_hosts: Vec<String>,
    pub admin_port: u16,
    pub admin_token: String,
    pub max_file_bytes: u64,
    pub min_free_gb: u64,
    pub retention_sec: u64,
    pub sweep_interval_sec: u64,
    pub rclone_bin: String,
    pub rclone_remote: String,
    pub rclone_config: Option<PathBuf>,
    pub rclone_timeout_sec: u64,
}

fn env_text(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|value| value.trim().to_string()).filter(|value| !value.is_empty())
}

fn env_number<T: std::str::FromStr>(name: &str, default: T) -> T {
    env_text(name).and_then(|raw| raw.parse().ok()).unwrap_or(default)
}

impl RelayServerConfig {
    pub fn for_data_dir(data_dir: PathBuf) -> RelayServerConfig {
        RelayServerConfig {
            data_dir,
            worker_host: "127.0.0.1".to_string(),
            worker_port: 8768,
            admin_hosts: vec!["127.0.0.1".to_string()],
            admin_port: 8769,
            admin_token: String::new(),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            min_free_gb: DEFAULT_MIN_FREE_GB,
            retention_sec: DEFAULT_RETENTION_SEC,
            sweep_interval_sec: DEFAULT_SWEEP_INTERVAL_SEC,
            rclone_bin: "rclone".to_string(),
            rclone_remote: String::new(),
            rclone_config: None,
            rclone_timeout_sec: DEFAULT_RCLONE_TIMEOUT_SEC,
        }
    }

    pub fn from_env() -> RelayServerConfig {
        let data_dir = env_text("FORNAX_RELAY_DATA_DIR")
            .map(|raw| expand_home(&raw))
            .unwrap_or_else(|| default_data_dir().join("relay"));
        let mut config = RelayServerConfig::for_data_dir(data_dir);
        config.worker_host = env_text("FORNAX_RELAY_WORKER_HOST").unwrap_or(config.worker_host);
        config.worker_port = env_number("FORNAX_RELAY_WORKER_PORT", config.worker_port);
        if let Some(raw_hosts) = env_text("FORNAX_RELAY_ADMIN_HOST") {
            config.admin_hosts = raw_hosts
                .split(',')
                .map(|host| host.trim().to_string())
                .filter(|host| !host.is_empty())
                .collect();
        }
        config.admin_port = env_number("FORNAX_RELAY_ADMIN_PORT", config.admin_port);
        config.admin_token = env_text("FORNAX_RELAY_ADMIN_TOKEN").unwrap_or_default();
        config.max_file_bytes = env_number("FORNAX_RELAY_MAX_FILE_BYTES", config.max_file_bytes);
        config.min_free_gb = env_number("FORNAX_RELAY_MIN_FREE_GB", config.min_free_gb);
        config.retention_sec = env_number("FORNAX_RELAY_RETENTION_SEC", config.retention_sec);
        config.rclone_bin = env_text("FORNAX_RELAY_RCLONE_BIN").unwrap_or(config.rclone_bin);
        config.rclone_remote = env_text("FORNAX_RELAY_RCLONE_REMOTE").unwrap_or_default();
        config.rclone_config = env_text("FORNAX_RELAY_RCLONE_CONFIG").map(|raw| expand_home(&raw));
        config
    }
}

#[derive(Debug)]
pub struct ApiError {
    code: u16,
    message: String,
    headers: Vec<(&'static str, String)>,
}

fn api_error(code: u16, message: impl Into<String>) -> ApiError {
    ApiError { code, message: message.into(), headers: Vec::new() }
}

fn internal_error(error: impl std::fmt::Display) -> ApiError {
    api_error(500, format!("internal error: {error}"))
}

#[cfg(all(target_pointer_width = "64", any(target_os = "macos", target_os = "linux")))]
mod disk {
    use std::ffi::{c_char, c_int, c_ulong, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    #[cfg(target_os = "macos")]
    type BlockCount = u32;
    #[cfg(target_os = "linux")]
    type BlockCount = u64;

    #[repr(C)]
    #[derive(Default)]
    struct StatVfsRaw {
        block_size: c_ulong,
        fragment_size: c_ulong,
        blocks: BlockCount,
        blocks_free: BlockCount,
        blocks_available: BlockCount,
        files: BlockCount,
        files_free: BlockCount,
        files_available: BlockCount,
        filesystem_id: c_ulong,
        flags: c_ulong,
        name_max: c_ulong,
        reserved: [u64; 16],
    }

    extern "C" {
        fn statvfs(path: *const c_char, buffer: *mut StatVfsRaw) -> c_int;
    }

    #[allow(clippy::useless_conversion)]
    pub fn free_bytes(path: &Path) -> Option<u64> {
        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut raw = StatVfsRaw::default();
        let status = unsafe { statvfs(c_path.as_ptr(), &mut raw) };
        if status != 0 {
            return None;
        }
        let unit: u64 = if raw.fragment_size > 0 { raw.fragment_size } else { raw.block_size };
        Some(u64::from(raw.blocks_available).saturating_mul(unit))
    }
}

#[cfg(not(all(target_pointer_width = "64", any(target_os = "macos", target_os = "linux"))))]
mod disk {
    use std::path::Path;

    pub fn free_bytes(_path: &Path) -> Option<u64> {
        None
    }
}

pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    disk::free_bytes(path)
}

pub struct RelayState {
    pub config: RelayServerConfig,
    database: Mutex<Connection>,
    busy_jobs: Mutex<HashSet<String>>,
    started_at: Instant,
}

struct BusyGuard<'a> {
    state: &'a RelayState,
    job_id: String,
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.state
            .busy_jobs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.job_id);
    }
}

const SCHEMA: &str = "
create table if not exists jobs(
    job_id text primary key,
    token_hash text not null,
    created_at integer not null,
    expires_at integer not null,
    shared_prefixes_json text not null default '[]',
    revoked integer not null default 0
);
create unique index if not exists idx_jobs_token_hash on jobs(token_hash);
create table if not exists file_hashes(
    scope text not null,
    area text not null,
    relpath text not null,
    size integer not null,
    mtime_ns integer not null,
    sha256 text not null,
    primary key(scope, area, relpath)
);
";

impl RelayState {
    pub fn open(config: RelayServerConfig) -> Result<RelayState, String> {
        ensure_private_dir(&config.data_dir).map_err(|error| format!("cannot create relay data dir: {error}"))?;
        ensure_private_dir(&config.data_dir.join("jobs")).map_err(|error| format!("cannot create jobs dir: {error}"))?;
        ensure_private_dir(&config.data_dir.join("shared")).map_err(|error| format!("cannot create shared dir: {error}"))?;
        let database_path = config.data_dir.join("relay.sqlite");
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&database_path)
            .map_err(|error| format!("cannot create relay database: {error}"))?;
        crate::util::set_private_file(&database_path).map_err(|error| error.to_string())?;
        let connection = Connection::open(&database_path).map_err(|error| error.to_string())?;
        connection.busy_timeout(Duration::from_secs(30)).map_err(|error| error.to_string())?;
        connection.pragma_update(None, "journal_mode", "WAL").map_err(|error| error.to_string())?;
        connection.execute_batch(SCHEMA).map_err(|error| error.to_string())?;
        Ok(RelayState {
            config,
            database: Mutex::new(connection),
            busy_jobs: Mutex::new(HashSet::new()),
            started_at: Instant::now(),
        })
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        self.database.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn jobs_dir(&self) -> PathBuf {
        self.config.data_dir.join("jobs")
    }

    fn job_dir(&self, job_id: &str) -> PathBuf {
        self.jobs_dir().join(job_id)
    }

    fn shared_dir(&self) -> PathBuf {
        self.config.data_dir.join("shared")
    }

    fn acquire_job(&self, job_id: &str) -> Result<BusyGuard<'_>, ApiError> {
        let mut busy = self.busy_jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if !busy.insert(job_id.to_string()) {
            return Err(api_error(409, "another operation is already running for this job"));
        }
        Ok(BusyGuard { state: self, job_id: job_id.to_string() })
    }
}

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

fn secure_random_hex(byte_count: usize) -> Result<String, String> {
    let mut bytes = vec![0u8; byte_count];
    fs::File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut bytes))
        .map_err(|error| format!("cannot read /dev/urandom: {error}"))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

fn mtime_ns(metadata: &fs::Metadata) -> i64 {
    metadata.mtime().saturating_mul(1_000_000_000).saturating_add(metadata.mtime_nsec())
}

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

impl FileEntry {
    fn to_json(&self) -> Value {
        json!({"path": self.path, "size": self.size, "sha256": self.sha256})
    }
}

fn entries_json(entries: &[FileEntry]) -> Value {
    Value::Array(entries.iter().map(FileEntry::to_json).collect())
}

fn total_bytes(entries: &[FileEntry]) -> u64 {
    entries.iter().map(|entry| entry.size).sum()
}

struct DiskFile {
    relpath: String,
    path: PathBuf,
    metadata: fs::Metadata,
}

fn walk_regular_files(root: &Path, prefix: &str, skip_root_sums: bool) -> Vec<DiskFile> {
    let mut found = Vec::new();
    let mut pending = vec![(root.to_path_buf(), prefix.to_string())];
    while let Some((directory, relative_prefix)) = pending.pop() {
        let Ok(listing) = fs::read_dir(&directory) else {
            continue;
        };
        for entry in listing.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let relative = if relative_prefix.is_empty() { name.clone() } else { format!("{relative_prefix}/{name}") };
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                pending.push((entry.path(), relative));
                continue;
            }
            if !file_type.is_file() || name.ends_with(".part") {
                continue;
            }
            if skip_root_sums && directory == root && name == SUMS_FILE_NAME {
                continue;
            }
            if let Ok(metadata) = entry.metadata() {
                found.push(DiskFile { relpath: relative, path: entry.path(), metadata });
            }
        }
    }
    found.sort_by(|left, right| left.relpath.cmp(&right.relpath));
    found
}

fn hash_with_cache(
    state: &RelayState,
    scope: &str,
    area: &str,
    relpath: &str,
    path: &Path,
    metadata: &fs::Metadata,
) -> std::io::Result<String> {
    let size = i64::try_from(metadata.len()).unwrap_or(i64::MAX);
    let modified = mtime_ns(metadata);
    let cached: Option<String> = state
        .db()
        .query_row(
            "select sha256 from file_hashes where scope=?1 and area=?2 and relpath=?3 and size=?4 and mtime_ns=?5",
            params![scope, area, relpath, size, modified],
            |row| row.get(0),
        )
        .optional()
        .unwrap_or(None);
    if let Some(found) = cached {
        return Ok(found);
    }
    let digest = hash_file(path)?;
    let _ = state.db().execute(
        "insert or replace into file_hashes(scope, area, relpath, size, mtime_ns, sha256) values(?1,?2,?3,?4,?5,?6)",
        params![scope, area, relpath, size, modified, digest],
    );
    Ok(digest)
}

fn build_manifest(
    state: &RelayState,
    scope: &str,
    area: &str,
    root: &Path,
    prefix: &str,
    skip_root_sums: bool,
) -> Result<Vec<FileEntry>, ApiError> {
    let mut entries = Vec::new();
    for file in walk_regular_files(root, prefix, skip_root_sums) {
        let digest = hash_with_cache(state, scope, area, &file.relpath, &file.path, &file.metadata).map_err(internal_error)?;
        entries.push(FileEntry { path: file.relpath, size: file.metadata.len(), sha256: digest });
    }
    Ok(entries)
}

fn write_sums_file(directory: &Path, entries: &[FileEntry]) -> Result<(), ApiError> {
    let mut body = String::new();
    for entry in entries {
        body.push_str(&format!("{}  {}\n", entry.sha256, entry.path));
    }
    let temporary = directory.join(format!(".{SUMS_FILE_NAME}.{}.part", secure_random_hex(4).map_err(internal_error)?));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)
        .map_err(internal_error)?;
    file.write_all(body.as_bytes()).map_err(internal_error)?;
    drop(file);
    fs::rename(&temporary, directory.join(SUMS_FILE_NAME)).map_err(internal_error)
}

fn real_directory(path: &Path) -> Result<bool, ApiError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(api_error(403, "symlinks are not allowed")),
        Ok(metadata) => Ok(metadata.is_dir()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(internal_error(error)),
    }
}

fn ensure_real_directory(path: &Path) -> Result<(), ApiError> {
    if real_directory(path)? {
        return Ok(());
    }
    if fs::symlink_metadata(path).is_ok() {
        return Err(api_error(403, "path component is not a directory"));
    }
    ensure_private_dir(path).map_err(internal_error)
}

fn ensure_job_dirs(state: &RelayState, job_id: &str) -> Result<PathBuf, ApiError> {
    let job_dir = state.job_dir(job_id);
    ensure_real_directory(&state.jobs_dir())?;
    ensure_real_directory(&job_dir)?;
    ensure_real_directory(&job_dir.join("staging"))?;
    ensure_real_directory(&job_dir.join("results"))?;
    Ok(job_dir)
}

fn resolve_regular_file(base: &Path, relpath: &str) -> Result<(PathBuf, fs::Metadata), ApiError> {
    let components = validate_relpath(relpath).map_err(|message| api_error(400, message))?;
    if !real_directory(base)? {
        return Err(api_error(404, "not found"));
    }
    let mut current = base.to_path_buf();
    for (index, component) in components.iter().enumerate() {
        current.push(component);
        let metadata = match fs::symlink_metadata(&current) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Err(api_error(404, "not found")),
            Err(error) => return Err(internal_error(error)),
        };
        if metadata.file_type().is_symlink() {
            return Err(api_error(403, "symlinks are not allowed"));
        }
        let last = index + 1 == components.len();
        if last && !metadata.is_file() {
            return Err(api_error(404, "not found"));
        }
        if !last && !metadata.is_dir() {
            return Err(api_error(404, "not found"));
        }
        if last {
            return Ok((current, metadata));
        }
    }
    Err(api_error(404, "not found"))
}

fn prepare_upload_target(base: &Path, relpath: &str) -> Result<PathBuf, ApiError> {
    let components = validate_relpath(relpath).map_err(|message| api_error(400, message))?;
    let file_name = components[components.len() - 1];
    if file_name.ends_with(".part") || (components.len() == 1 && file_name == SUMS_FILE_NAME) {
        return Err(api_error(400, "reserved file name"));
    }
    ensure_real_directory(base)?;
    let mut current = base.to_path_buf();
    for component in &components[..components.len() - 1] {
        current.push(component);
        ensure_real_directory(&current)?;
    }
    current.push(file_name);
    if let Ok(metadata) = fs::symlink_metadata(&current) {
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(api_error(403, "target is not a regular file"));
        }
    }
    Ok(current)
}

#[derive(Debug)]
struct RequestHead {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

impl RequestHead {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

fn decode_path(raw: &str) -> String {
    percent_decode(&raw.replace('+', "%2B"))
}

fn read_head(reader: &mut BufReader<TcpStream>) -> Result<RequestHead, ApiError> {
    let mut total = 0usize;
    let mut lines: Vec<String> = Vec::new();
    loop {
        let mut raw = Vec::new();
        let limit = (MAX_HEADER_BYTES + 1).saturating_sub(total) as u64;
        let read = reader
            .by_ref()
            .take(limit)
            .read_until(b'\n', &mut raw)
            .map_err(|error| api_error(400, format!("cannot read request: {error}")))?;
        if read == 0 {
            return Err(api_error(400, "connection closed before request completed"));
        }
        total += read;
        if total > MAX_HEADER_BYTES {
            return Err(api_error(400, "request headers too large"));
        }
        let line = String::from_utf8_lossy(&raw).trim_end_matches(['\r', '\n']).to_string();
        if line.is_empty() {
            if lines.is_empty() {
                continue;
            }
            break;
        }
        lines.push(line);
    }
    let mut parts = lines[0].split_whitespace();
    let method = parts.next().ok_or_else(|| api_error(400, "missing method"))?.to_uppercase();
    let target = parts.next().ok_or_else(|| api_error(400, "missing target"))?;
    let raw_path = target.split_once('?').map_or(target, |(path, _)| path);
    let mut headers = HashMap::new();
    for line in &lines[1..] {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_lowercase(), value.trim().to_string());
        }
    }
    if headers.contains_key("transfer-encoding") {
        return Err(api_error(411, "chunked transfer encoding is not supported; send Content-Length"));
    }
    Ok(RequestHead { method, path: decode_path(raw_path), headers })
}

fn path_segments(path: &str) -> Vec<&str> {
    path.trim_start_matches('/').split('/').collect()
}

fn write_head(writer: &mut TcpStream, code: u16, headers: &[(&str, String)]) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {code} {}\r\n", crate::http::status_text(code));
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Cache-Control: no-store\r\nConnection: close\r\n\r\n");
    writer.write_all(head.as_bytes())
}

fn send_json(writer: &mut TcpStream, code: u16, payload: &Value) {
    let _ = write_response(writer, code, "application/json; charset=utf-8", payload.to_string().as_bytes());
}

fn send_error(writer: &mut TcpStream, error: &ApiError) {
    let body = json!({"error": error.message}).to_string();
    let mut headers: Vec<(&str, String)> = vec![
        ("Content-Type", "application/json; charset=utf-8".to_string()),
        ("Content-Length", body.len().to_string()),
    ];
    headers.extend(error.headers.iter().map(|(name, value)| (*name, value.clone())));
    if write_head(writer, error.code, &headers).is_ok() {
        let _ = writer.write_all(body.as_bytes());
        let _ = writer.flush();
    }
}

fn linger_close(reader: &mut BufReader<TcpStream>, writer: &TcpStream) {
    let _ = writer.shutdown(Shutdown::Write);
    let _ = reader.get_ref().set_read_timeout(Some(Duration::from_millis(500)));
    let mut sink = [0u8; 8192];
    let mut drained = 0usize;
    while drained < LINGER_DRAIN_BYTES {
        match reader.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(count) => drained += count,
        }
    }
}

fn read_json_body(head: &RequestHead, reader: &mut BufReader<TcpStream>) -> Result<Value, ApiError> {
    let length = match head.header("content-length") {
        None => 0,
        Some(raw) => raw.parse::<usize>().map_err(|_| api_error(400, "invalid Content-Length"))?,
    };
    if length > MAX_BODY_BYTES {
        return Err(api_error(413, "request body too large"));
    }
    if length == 0 {
        return Ok(json!({}));
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).map_err(|_| api_error(400, "connection closed before body completed"))?;
    serde_json::from_slice(&body).map_err(|_| api_error(400, "invalid JSON body"))
}

fn bearer_token(head: &RequestHead) -> Option<&str> {
    let value = head.header("authorization")?;
    let (scheme, token) = value.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token.trim())
}

#[derive(Debug)]
struct JobGrant {
    expires_at: i64,
    shared_prefixes: Vec<String>,
}

fn parse_prefixes(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn authorize_worker(state: &RelayState, head: &RequestHead, job_id: &str) -> Result<JobGrant, ApiError> {
    let unauthorized = || api_error(401, "unauthorized");
    let token = bearer_token(head).ok_or_else(unauthorized)?;
    if !token.starts_with(TOKEN_PREFIX) || token.len() > 128 {
        return Err(unauthorized());
    }
    let presented_hash = sha256_hex(token.as_bytes());
    let row: Option<(String, String, i64, String, i64)> = state
        .db()
        .query_row(
            "select job_id, token_hash, expires_at, shared_prefixes_json, revoked from jobs where token_hash=?1",
            params![presented_hash],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
        )
        .optional()
        .map_err(internal_error)?;
    let Some((row_job, stored_hash, expires_at, prefixes_json, revoked)) = row else {
        return Err(unauthorized());
    };
    if !constant_time_eq(presented_hash.as_bytes(), stored_hash.as_bytes()) {
        return Err(unauthorized());
    }
    if revoked != 0 || expires_at <= now_ts() as i64 {
        return Err(unauthorized());
    }
    if row_job != job_id {
        return Err(api_error(403, "token is not valid for this job"));
    }
    Ok(JobGrant { expires_at, shared_prefixes: parse_prefixes(&prefixes_json) })
}

#[derive(Debug, PartialEq, Eq)]
pub struct UnsatisfiableRange;

pub fn parse_range(header: Option<&str>, size: u64) -> Result<Option<(u64, u64)>, UnsatisfiableRange> {
    let Some(raw) = header else {
        return Ok(None);
    };
    let Some(spec) = raw.trim().strip_prefix("bytes=") else {
        return Ok(None);
    };
    if spec.contains(',') || size == 0 {
        return Err(UnsatisfiableRange);
    }
    let (first, last) = spec.split_once('-').ok_or(UnsatisfiableRange)?;
    let (start, end) = match (first.trim(), last.trim()) {
        ("", suffix) => {
            let count: u64 = suffix.parse().map_err(|_| UnsatisfiableRange)?;
            if count == 0 {
                return Err(UnsatisfiableRange);
            }
            (size.saturating_sub(count), size - 1)
        }
        (begin, "") => (begin.parse::<u64>().map_err(|_| UnsatisfiableRange)?, size - 1),
        (begin, finish) => {
            let begin: u64 = begin.parse().map_err(|_| UnsatisfiableRange)?;
            let finish: u64 = finish.parse().map_err(|_| UnsatisfiableRange)?;
            if finish < begin {
                return Err(UnsatisfiableRange);
            }
            (begin, finish.min(size - 1))
        }
    };
    if start >= size {
        return Err(UnsatisfiableRange);
    }
    Ok(Some((start, end)))
}

fn serve_file(
    state: &RelayState,
    head: &RequestHead,
    writer: &mut TcpStream,
    scope: &str,
    area: &str,
    base: &Path,
    relpath: &str,
) -> Result<(), ApiError> {
    let (path, metadata) = resolve_regular_file(base, relpath)?;
    let digest = hash_with_cache(state, scope, area, relpath, &path, &metadata).map_err(internal_error)?;
    let size = metadata.len();
    let range = parse_range(head.header("range"), size).map_err(|_| ApiError {
        code: 416,
        message: "range not satisfiable".to_string(),
        headers: vec![("Content-Range", format!("bytes */{size}"))],
    })?;
    let (start, end, code) = match range {
        Some((start, end)) => (start, end, 206),
        None => (0, size.saturating_sub(1), 200),
    };
    let length = if size == 0 { 0 } else { end - start + 1 };
    let mut headers = vec![
        ("Content-Type", "application/octet-stream".to_string()),
        ("Content-Length", length.to_string()),
        ("Accept-Ranges", "bytes".to_string()),
        ("X-Content-SHA256", digest),
    ];
    if code == 206 {
        headers.push(("Content-Range", format!("bytes {start}-{end}/{size}")));
    }
    let mut file = fs::File::open(&path).map_err(internal_error)?;
    file.seek(SeekFrom::Start(start)).map_err(internal_error)?;
    write_head(writer, code, &headers).map_err(internal_error)?;
    let mut remaining = length;
    let mut buffer = vec![0u8; STREAM_CHUNK_BYTES];
    while remaining > 0 {
        let wanted = usize::try_from(remaining.min(STREAM_CHUNK_BYTES as u64)).unwrap_or(STREAM_CHUNK_BYTES);
        let read = file.read(&mut buffer[..wanted]).map_err(internal_error)?;
        if read == 0 {
            break;
        }
        writer.write_all(&buffer[..read]).map_err(internal_error)?;
        remaining -= read as u64;
    }
    writer.flush().map_err(internal_error)
}

fn shared_prefix_granted(prefixes: &[String], relpath: &str) -> bool {
    prefixes
        .iter()
        .any(|prefix| relpath == prefix || relpath.strip_prefix(prefix.as_str()).is_some_and(|rest| rest.starts_with('/')))
}

fn shared_manifest(state: &RelayState, prefixes: &[String]) -> Result<Vec<FileEntry>, ApiError> {
    let mut entries: Vec<FileEntry> = Vec::new();
    for prefix in prefixes {
        let components = validate_relpath(prefix).map_err(|message| api_error(400, message))?;
        let mut directory = state.shared_dir();
        let mut reachable = true;
        for component in components {
            directory.push(component);
            match real_directory(&directory) {
                Ok(true) => {}
                _ => {
                    reachable = false;
                    break;
                }
            }
        }
        if reachable {
            entries.extend(build_manifest(state, "", "shared", &directory, prefix, false)?);
        }
    }
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    entries.dedup_by(|left, right| left.path == right.path);
    Ok(entries)
}

struct PartFile {
    path: PathBuf,
    armed: bool,
}

impl Drop for PartFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn ensure_free_space(state: &RelayState, incoming: u64) -> Result<(), ApiError> {
    let reserve = state.config.min_free_gb.saturating_mul(1024 * 1024 * 1024);
    match free_disk_bytes(&state.config.data_dir) {
        Some(free) if free >= incoming && free - incoming >= reserve => Ok(()),
        _ => Err(api_error(507, "insufficient storage on relay host")),
    }
}

struct UploadTarget<'a> {
    scope: &'a str,
    area: &'a str,
    base: &'a Path,
    relpath: &'a str,
}

fn receive_upload(
    state: &RelayState,
    head: &RequestHead,
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
    target: &UploadTarget<'_>,
) -> Result<FileEntry, ApiError> {
    validate_relpath(target.relpath).map_err(|message| api_error(400, message))?;
    let length = head
        .header("content-length")
        .ok_or_else(|| api_error(411, "Content-Length is required"))?
        .parse::<u64>()
        .map_err(|_| api_error(400, "invalid Content-Length"))?;
    if length > state.config.max_file_bytes {
        return Err(api_error(413, "file exceeds FORNAX_RELAY_MAX_FILE_BYTES"));
    }
    let expected_hash = match head.header("x-content-sha256") {
        None => return Err(api_error(400, "X-Content-SHA256 header is required")),
        Some(raw) => {
            let lowered = raw.trim().to_lowercase();
            if lowered.len() != 64 || !lowered.chars().all(|ch| ch.is_ascii_hexdigit()) {
                return Err(api_error(400, "X-Content-SHA256 must be 64 hex characters"));
            }
            lowered
        }
    };
    ensure_free_space(state, length)?;
    let destination = prepare_upload_target(target.base, target.relpath)?;
    let temporary = destination.with_file_name(format!(
        "{}.{}.part",
        destination.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default(),
        secure_random_hex(4).map_err(internal_error)?
    ));
    let output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)
        .map_err(internal_error)?;
    let mut part = PartFile { path: temporary.clone(), armed: true };
    if head.header("expect").is_some_and(|value| value.eq_ignore_ascii_case("100-continue")) {
        writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(internal_error)?;
    }
    let mut output = output;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; STREAM_CHUNK_BYTES];
    let mut remaining = length;
    while remaining > 0 {
        let wanted = usize::try_from(remaining.min(STREAM_CHUNK_BYTES as u64)).unwrap_or(STREAM_CHUNK_BYTES);
        let read = reader
            .read(&mut buffer[..wanted])
            .map_err(|error| api_error(400, format!("upload interrupted: {error}")))?;
        if read == 0 {
            return Err(api_error(400, "upload interrupted: connection closed early"));
        }
        digest.update(&buffer[..read]);
        output.write_all(&buffer[..read]).map_err(internal_error)?;
        remaining -= read as u64;
    }
    output.flush().map_err(internal_error)?;
    drop(output);
    let computed: String = digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
    if !constant_time_eq(expected_hash.as_bytes(), computed.as_bytes()) {
        return Err(api_error(400, "sha256 mismatch between X-Content-SHA256 and received bytes"));
    }
    fs::rename(&temporary, &destination).map_err(internal_error)?;
    part.armed = false;
    if let Ok(metadata) = fs::symlink_metadata(&destination) {
        let _ = state.db().execute(
            "insert or replace into file_hashes(scope, area, relpath, size, mtime_ns, sha256) values(?1,?2,?3,?4,?5,?6)",
            params![
                target.scope,
                target.area,
                target.relpath,
                i64::try_from(length).unwrap_or(i64::MAX),
                mtime_ns(&metadata),
                computed
            ],
        );
    }
    Ok(FileEntry { path: target.relpath.to_string(), size: length, sha256: computed })
}

fn worker_manifest(state: &RelayState, writer: &mut TcpStream, job_id: &str, grant: &JobGrant) -> Result<(), ApiError> {
    let job_dir = state.job_dir(job_id);
    let staging = build_manifest(state, job_id, "staging", &job_dir.join("staging"), "", true)?;
    let shared = shared_manifest(state, &grant.shared_prefixes)?;
    send_json(
        writer,
        200,
        &json!({
            "job_id": job_id,
            "expires_at": grant.expires_at,
            "staging": entries_json(&staging),
            "shared": entries_json(&shared),
        }),
    );
    Ok(())
}

fn handle_worker(
    state: &RelayState,
    head: &RequestHead,
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
) -> Result<(), ApiError> {
    let segments = path_segments(&head.path);
    match segments.as_slice() {
        ["health"] if head.method == "GET" => {
            send_json(writer, 200, &json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")}));
            Ok(())
        }
        ["v1", "jobs", job_id, action @ ..] => {
            if !validate_job_id(job_id) {
                return Err(api_error(400, "invalid job id"));
            }
            let grant = authorize_worker(state, head, job_id)?;
            let method = head.method.as_str();
            match (method, action) {
                ("GET", ["manifest"]) => worker_manifest(state, writer, job_id, &grant),
                ("GET", ["staging", rel @ ..]) if !rel.is_empty() => {
                    let base = state.job_dir(job_id).join("staging");
                    serve_file(state, head, writer, job_id, "staging", &base, &rel.join("/"))
                }
                ("GET", ["shared", rel @ ..]) if !rel.is_empty() => {
                    let relpath = rel.join("/");
                    validate_relpath(&relpath).map_err(|message| api_error(400, message))?;
                    if !shared_prefix_granted(&grant.shared_prefixes, &relpath) {
                        return Err(api_error(403, "shared path is not granted to this job"));
                    }
                    serve_file(state, head, writer, "", "shared", &state.shared_dir(), &relpath)
                }
                ("PUT", ["results", rel @ ..]) if !rel.is_empty() => {
                    let relpath = rel.join("/");
                    let base = state.job_dir(job_id).join("results");
                    ensure_job_dirs(state, job_id)?;
                    let stored = receive_upload(
                        state,
                        head,
                        reader,
                        writer,
                        &UploadTarget { scope: job_id, area: "results", base: &base, relpath: &relpath },
                    )?;
                    send_json(writer, 200, &stored.to_json());
                    Ok(())
                }
                (_, ["manifest"] | ["staging", ..] | ["shared", ..] | ["results", ..]) => {
                    Err(api_error(405, "method not allowed"))
                }
                _ => Err(api_error(404, "not found")),
            }
        }
        _ => Err(api_error(404, "not found")),
    }
}

fn allowed_admin_hosts(config: &RelayServerConfig) -> HashSet<String> {
    let mut allowed: HashSet<String> = LOOPBACK_HOSTS.iter().map(|host| (*host).to_string()).collect();
    allowed.extend(config.admin_hosts.iter().map(|host| host.to_lowercase()));
    allowed
}

fn check_admin_access(state: &RelayState, head: &RequestHead) -> Result<(), ApiError> {
    let token_empty = state.config.admin_token.is_empty();
    let header = head.header("host").unwrap_or("").trim().to_lowercase();
    if !header.is_empty() {
        let host_only = if let Some(stripped) = header.strip_prefix('[') {
            stripped.split(']').next().unwrap_or("").to_string()
        } else {
            header.rsplit_once(':').map_or(header.clone(), |(host, _)| host.to_string())
        };
        let allowed = allowed_admin_hosts(&state.config);
        let wildcard = allowed.contains("0.0.0.0") || allowed.contains("::");
        if !wildcard && !allowed.contains(&host_only) && (head.header("origin").is_some() || token_empty) {
            return Err(api_error(403, "forbidden host"));
        }
    }
    if matches!(head.method.as_str(), "POST" | "PUT" | "DELETE") && head.header("origin").is_some() {
        return Err(api_error(403, "cross-origin request blocked"));
    }
    if token_empty {
        return Ok(());
    }
    let provided = head.header("authorization").unwrap_or("");
    let expected = format!("Bearer {}", state.config.admin_token);
    if constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
        Ok(())
    } else {
        Err(api_error(401, "unauthorized"))
    }
}

fn directory_size(root: &Path) -> u64 {
    walk_regular_files(root, "", false).iter().map(|file| file.metadata.len()).sum()
}

fn rclone_ready(config: &RelayServerConfig) -> bool {
    !config.rclone_remote.is_empty() && which(&config.rclone_bin).is_some()
}

fn active_job_count(state: &RelayState) -> i64 {
    state
        .db()
        .query_row(
            "select count(*) from jobs where revoked=0 and expires_at>?1",
            params![now_ts() as i64],
            |row| row.get(0),
        )
        .unwrap_or(0)
}

fn admin_health(state: &RelayState, writer: &mut TcpStream) {
    let free = free_disk_bytes(&state.config.data_dir);
    let relay_bytes = directory_size(&state.jobs_dir()) + directory_size(&state.shared_dir());
    send_json(
        writer,
        200,
        &json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_sec": state.started_at.elapsed().as_secs(),
            "disk_free_gb": free.map(|bytes| (bytes as f64 / 1_073_741_824.0 * 100.0).round() / 100.0),
            "relay_bytes": relay_bytes,
            "active_jobs": active_job_count(state),
            "rclone_ready": rclone_ready(&state.config),
        }),
    );
}

fn run_rclone(state: &RelayState, subcommand_args: &[String]) -> crate::util::RunOutput {
    let mut command: Vec<String> = Vec::new();
    if let Some(nice) = which("nice") {
        command.extend([nice.to_string_lossy().into_owned(), "-n".to_string(), "19".to_string()]);
    }
    if let Some(ionice) = which("ionice") {
        command.extend([ionice.to_string_lossy().into_owned(), "-c3".to_string()]);
    }
    command.push(state.config.rclone_bin.clone());
    command.extend(subcommand_args.iter().cloned());
    let program = command.remove(0);
    run_process(&program, &command, None, Duration::from_secs(state.config.rclone_timeout_sec))
}

fn rclone_transfer_args(state: &RelayState, source: &str, destination: &str) -> Vec<String> {
    let mut args: Vec<String> = ["copy", "--drive-chunk-size", "64M", "--transfers", "4", "--fast-list"]
        .iter()
        .map(|part| (*part).to_string())
        .collect();
    if let Some(config_path) = &state.config.rclone_config {
        args.extend(["--config".to_string(), config_path.to_string_lossy().into_owned()]);
    }
    args.extend([source.to_string(), destination.to_string()]);
    args
}

fn rclone_check_args(state: &RelayState, source: &str, destination: &str, size_only: bool) -> Vec<String> {
    let mut args: Vec<String> = vec!["check".to_string(), "--one-way".to_string()];
    if size_only {
        args.push("--size-only".to_string());
    }
    if let Some(config_path) = &state.config.rclone_config {
        args.extend(["--config".to_string(), config_path.to_string_lossy().into_owned()]);
    }
    args.extend([source.to_string(), destination.to_string()]);
    args
}

fn has_nonzero_differences(text: &str) -> bool {
    let mut rest = text;
    while let Some(pos) = rest.find("differences found") {
        let prefix = rest[..pos].trim_end();
        if let Some(token) = prefix.split_whitespace().last() {
            if let Ok(count) = token.parse::<u64>() {
                if count > 0 {
                    return true;
                }
            }
        }
        rest = &rest[pos + "differences found".len()..];
    }
    false
}

fn has_differ_word(text: &str) -> bool {
    let bytes = text.as_bytes();
    let needle = b"differ";
    let mut offset = 0;
    while let Some(rel) = text[offset..].find("differ") {
        let start = offset + rel;
        let end = start + needle.len();
        let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before_ok && after_ok {
            return true;
        }
        offset = end;
    }
    false
}

fn rclone_mentions_no_common_hash(output: &crate::util::RunOutput) -> bool {
    if output.spawn_failed || output.timed_out {
        return false;
    }
    let text = format!("{}\n{}", output.stderr, output.stdout).to_lowercase();
    let no_hash_markers = [
        "no common hash",
        "hashes could not be checked",
        "hash could not be checked",
        "hash not supported",
        "hashes not supported",
        "could not check without hash",
    ];
    no_hash_markers.iter().any(|marker| text.contains(marker))
}

fn rclone_has_check_error(text: &str) -> bool {
    if has_nonzero_differences(text) || has_differ_word(text) {
        return true;
    }
    let error_markers = [
        "corrupt",
        "file not in",
        "checksum mismatch",
        "error :",
        "error:",
        "critical:",
        "errors while checking",
        "failed to ",
    ];
    text.lines()
        .filter(|line| !line.contains("no common hash"))
        .any(|line| error_markers.iter().any(|marker| line.contains(marker)))
}

fn rclone_lacks_common_hash(output: &crate::util::RunOutput) -> bool {
    if !rclone_mentions_no_common_hash(output) {
        return false;
    }
    let text = format!("{}\n{}", output.stderr, output.stdout).to_lowercase();
    !rclone_has_check_error(&text)
}

fn rclone_failure(label: &str, output: &crate::util::RunOutput) -> ApiError {
    let detail = if output.spawn_failed {
        "rclone binary could not be started".to_string()
    } else if output.timed_out {
        "rclone timed out".to_string()
    } else {
        truncate_chars(&scrub_colab_output(&format!("{} {}", output.stderr, output.stdout)).replace('\n', " | "), 300)
    };
    api_error(502, format!("{label} failed (exit {:?}): {detail}", output.code))
}

fn require_rclone(state: &RelayState) -> Result<(), ApiError> {
    if rclone_ready(&state.config) {
        Ok(())
    } else {
        Err(api_error(503, "rclone is not ready: set FORNAX_RELAY_RCLONE_REMOTE and install rclone"))
    }
}

fn string_list(body: &Value, key: &str) -> Result<Vec<String>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| api_error(400, format!("{key} must be an array of strings")))
            })
            .collect(),
        Some(_) => Err(api_error(400, format!("{key} must be an array of strings"))),
    }
}

fn mint_token() -> Result<String, ApiError> {
    secure_random_hex(24).map(|hex| format!("{TOKEN_PREFIX}{hex}")).map_err(internal_error)
}

fn stage_job(state: &RelayState, job_id: &str, body: &Value) -> Result<Value, ApiError> {
    let drive_sources = string_list(body, "drive_sources")?;
    let shared_sources = string_list(body, "shared_drive_sources")?;
    let preserve_shared = body.get("preserve_shared").and_then(Value::as_bool).unwrap_or(false);
    let ttl_sec = body.get("ttl_sec").and_then(Value::as_i64).unwrap_or(DEFAULT_TTL_SEC).clamp(MIN_TTL_SEC, MAX_TTL_SEC);
    for source in drive_sources.iter().chain(shared_sources.iter()) {
        validate_drive_path(source).map_err(|message| api_error(400, format!("{source:?}: {message}")))?;
    }
    let mut shared_prefixes: Vec<String> = Vec::new();
    for source in &shared_sources {
        let trimmed = source.trim_end_matches('/').to_string();
        validate_relpath(&trimmed).map_err(|message| api_error(400, format!("{source:?}: {message}")))?;
        if !shared_prefixes.contains(&trimmed) {
            shared_prefixes.push(trimmed);
        }
    }
    let _busy = state.acquire_job(job_id)?;
    if preserve_shared && shared_prefixes.is_empty() {
        let existing: Option<String> = state
            .db()
            .query_row("select shared_prefixes_json from jobs where job_id=?1", params![job_id], |row| row.get(0))
            .optional()
            .map_err(internal_error)?;
        if let Some(raw) = existing {
            if let Ok(parsed) = serde_json::from_str::<Vec<String>>(&raw) {
                shared_prefixes = parsed;
            }
        }
    }
    if !drive_sources.is_empty() || !shared_sources.is_empty() {
        require_rclone(state)?;
    }
    let job_dir = ensure_job_dirs(state, job_id)?;
    let staging_dir = job_dir.join("staging");
    for source in &drive_sources {
        let remote_path = format!("{}{}", state.config.rclone_remote, source);
        let output = run_rclone(state, &rclone_transfer_args(state, &remote_path, &staging_dir.to_string_lossy()));
        if output.code != Some(0) {
            return Err(rclone_failure(&format!("rclone copy of {source:?}"), &output));
        }
    }
    for prefix in &shared_prefixes {
        let mut destination = state.shared_dir();
        for component in prefix.split('/') {
            destination.push(component);
            ensure_real_directory(&destination)?;
        }
        let remote_path = format!("{}{}", state.config.rclone_remote, prefix);
        let output = run_rclone(state, &rclone_transfer_args(state, &remote_path, &destination.to_string_lossy()));
        if output.code != Some(0) {
            return Err(rclone_failure(&format!("rclone copy of shared {prefix:?}"), &output));
        }
    }
    let staging = build_manifest(state, job_id, "staging", &staging_dir, "", true)?;
    write_sums_file(&staging_dir, &staging)?;
    let shared = shared_manifest(state, &shared_prefixes)?;
    let token = mint_token()?;
    let now = now_ts() as i64;
    let expires_at = now + ttl_sec;
    state
        .db()
        .execute(
            "insert into jobs(job_id, token_hash, created_at, expires_at, shared_prefixes_json, revoked) values(?1,?2,?3,?4,?5,0)
             on conflict(job_id) do update set token_hash=excluded.token_hash, expires_at=excluded.expires_at,
             shared_prefixes_json=excluded.shared_prefixes_json, revoked=0",
            params![job_id, sha256_hex(token.as_bytes()), now, expires_at, json!(shared_prefixes).to_string()],
        )
        .map_err(internal_error)?;
    Ok(json!({
        "job_id": job_id,
        "token": token,
        "expires_at": expires_at,
        "manifest": {"staging": entries_json(&staging), "shared": entries_json(&shared)},
        "staging_count": staging.len(),
        "staging_bytes": total_bytes(&staging),
        "shared_prefixes": shared_prefixes,
    }))
}

fn job_row(state: &RelayState, job_id: &str) -> Result<Option<(i64, i64)>, ApiError> {
    state
        .db()
        .query_row("select expires_at, revoked from jobs where job_id=?1", params![job_id], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()
        .map_err(internal_error)
}

fn job_status(state: &RelayState, job_id: &str) -> Result<Value, ApiError> {
    let row = job_row(state, job_id)?;
    let job_dir = state.job_dir(job_id);
    if row.is_none() && !real_directory(&job_dir)? {
        return Err(api_error(404, "job not found"));
    }
    let staging = build_manifest(state, job_id, "staging", &job_dir.join("staging"), "", true)?;
    let results = build_manifest(state, job_id, "results", &job_dir.join("results"), "", true)?;
    Ok(json!({
        "job_id": job_id,
        "expires_at": row.map(|(expires_at, _)| expires_at),
        "purge_at": row.map(|(expires_at, _)| expires_at.saturating_add(i64::try_from(state.config.retention_sec).unwrap_or(i64::MAX))),
        "retention_sec": state.config.retention_sec,
        "revoked": row.is_none_or(|(_, revoked)| revoked != 0),
        "staging": entries_json(&staging),
        "results": entries_json(&results),
        "total_staging_bytes": total_bytes(&staging),
        "total_results_bytes": total_bytes(&results),
    }))
}

fn revoke_job(state: &RelayState, job_id: &str) -> Result<bool, ApiError> {
    let changed = state
        .db()
        .execute("update jobs set revoked=1 where job_id=?1", params![job_id])
        .map_err(internal_error)?;
    Ok(changed > 0)
}

fn remove_job(state: &RelayState, job_id: &str) -> Result<bool, ApiError> {
    let job_dir = state.job_dir(job_id);
    let existed_on_disk = match fs::symlink_metadata(&job_dir) {
        Ok(metadata) if metadata.file_type().is_symlink() => return Err(api_error(403, "symlinks are not allowed")),
        Ok(_) => {
            fs::remove_dir_all(&job_dir).map_err(internal_error)?;
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(internal_error(error)),
    };
    let removed_rows = {
        let database = state.db();
        let _ = database.execute("delete from file_hashes where scope=?1", params![job_id]);
        database.execute("delete from jobs where job_id=?1", params![job_id]).map_err(internal_error)?
    };
    Ok(existed_on_disk || removed_rows > 0)
}

fn sync_drive(state: &RelayState, job_id: &str, body: &Value) -> Result<Value, ApiError> {
    let drive_dest = body
        .get("drive_dest")
        .and_then(Value::as_str)
        .ok_or_else(|| api_error(400, "drive_dest is required"))?
        .to_string();
    validate_drive_path(&drive_dest).map_err(|message| api_error(400, message))?;
    let cleanup = body.get("cleanup").and_then(Value::as_bool).unwrap_or(false);
    let _busy = state.acquire_job(job_id)?;
    require_rclone(state)?;
    let job_dir = state.job_dir(job_id);
    let results_dir = job_dir.join("results");
    if !real_directory(&results_dir)? {
        return Err(api_error(404, "job has no results directory"));
    }
    let results = build_manifest(state, job_id, "results", &results_dir, "", true)?;
    write_sums_file(&results_dir, &results)?;
    let remote_destination = format!("{}{}", state.config.rclone_remote, drive_dest);
    let results_path = results_dir.to_string_lossy().into_owned();
    let copied = run_rclone(state, &rclone_transfer_args(state, &results_path, &remote_destination));
    if copied.code != Some(0) {
        return Err(rclone_failure("rclone copy to Drive", &copied));
    }
    let hash_check = run_rclone(state, &rclone_check_args(state, &results_path, &remote_destination, false));
    let verification = if hash_check.code == Some(0) {
        if rclone_mentions_no_common_hash(&hash_check) { "size_only" } else { "hash" }
    } else if rclone_lacks_common_hash(&hash_check)
        && run_rclone(state, &rclone_check_args(state, &results_path, &remote_destination, true)).code == Some(0)
    {
        "size_only"
    } else {
        "failed"
    };
    let cleaned_up = cleanup && verification == "hash";
    if cleaned_up {
        revoke_job(state, job_id)?;
        remove_job(state, job_id)?;
    }
    Ok(json!({
        "job_id": job_id,
        "synced": true,
        "verified": verification != "failed",
        "verification": verification,
        "results_count": results.len(),
        "results_bytes": total_bytes(&results),
        "drive_dest": drive_dest,
        "cleaned_up": cleaned_up,
    }))
}

fn handle_admin(
    state: &RelayState,
    head: &RequestHead,
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
) -> Result<(), ApiError> {
    let segments = path_segments(&head.path);
    if segments.first() != Some(&"admin") {
        return Err(api_error(404, "not found"));
    }
    check_admin_access(state, head)?;
    let method = head.method.as_str();
    match (method, &segments[1..]) {
        ("GET", ["health"]) => {
            admin_health(state, writer);
            Ok(())
        }
        (_, ["jobs", job_id, ..]) if !validate_job_id(job_id) => Err(api_error(400, "invalid job id")),
        ("POST", ["jobs", job_id, "stage"]) => {
            let body = read_json_body(head, reader)?;
            send_json(writer, 200, &stage_job(state, job_id, &body)?);
            Ok(())
        }
        ("PUT", ["jobs", job_id, "staging", rel @ ..]) if !rel.is_empty() => {
            let relpath = rel.join("/");
            let job_dir = ensure_job_dirs(state, job_id)?;
            let staging_dir = job_dir.join("staging");
            let stored = receive_upload(
                state,
                head,
                reader,
                writer,
                &UploadTarget { scope: job_id, area: "staging", base: &staging_dir, relpath: &relpath },
            )?;
            let manifest = build_manifest(state, job_id, "staging", &staging_dir, "", true)?;
            write_sums_file(&staging_dir, &manifest)?;
            send_json(writer, 200, &stored.to_json());
            Ok(())
        }
        ("GET", ["jobs", job_id, "status"]) => {
            send_json(writer, 200, &job_status(state, job_id)?);
            Ok(())
        }
        ("POST", ["jobs", job_id, "sync-drive"]) => {
            let body = read_json_body(head, reader)?;
            send_json(writer, 200, &sync_drive(state, job_id, &body)?);
            Ok(())
        }
        ("POST", ["jobs", job_id, "revoke"]) => {
            if !revoke_job(state, job_id)? {
                return Err(api_error(404, "job has no token"));
            }
            send_json(writer, 200, &json!({"job_id": job_id, "revoked": true}));
            Ok(())
        }
        ("DELETE", ["jobs", job_id]) => {
            let _busy = state.acquire_job(job_id)?;
            revoke_job(state, job_id)?;
            if !remove_job(state, job_id)? {
                return Err(api_error(404, "job not found"));
            }
            send_json(writer, 200, &json!({"job_id": job_id, "deleted": true}));
            Ok(())
        }
        (_, ["health"] | ["jobs", ..]) => Err(api_error(405, "method not allowed")),
        _ => Err(api_error(404, "not found")),
    }
}

#[derive(Clone, Copy)]
enum Listener {
    Worker,
    Admin,
}

fn serve_connection(state: &RelayState, stream: TcpStream, listener: Listener) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(STREAM_CHUNK_BYTES, stream);
    let outcome = read_head(&mut reader).and_then(|head| match listener {
        Listener::Worker => handle_worker(state, &head, &mut reader, &mut writer),
        Listener::Admin => handle_admin(state, &head, &mut reader, &mut writer),
    });
    if let Err(error) = outcome {
        send_error(&mut writer, &error);
    }
    linger_close(&mut reader, &writer);
}

fn accept_loop(
    listener: TcpListener,
    state: Arc<RelayState>,
    stop: Arc<AtomicBool>,
    active: Arc<AtomicUsize>,
    kind: Listener,
    limit: usize,
) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                if active.fetch_add(1, Ordering::SeqCst) >= limit {
                    active.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
                let (state, counter) = (state.clone(), active.clone());
                thread::spawn(move || {
                    serve_connection(&state, stream, kind);
                    counter.fetch_sub(1, Ordering::SeqCst);
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(10)),
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
}

pub fn sweep_expired(state: &RelayState, now: i64) -> usize {
    let retention = i64::try_from(state.config.retention_sec).unwrap_or(i64::MAX);
    let expired: Vec<String> = {
        let database = state.db();
        let Ok(mut statement) = database.prepare("select job_id from jobs where expires_at + ?1 < ?2") else {
            return 0;
        };
        let Ok(rows) = statement.query_map(params![retention, now], |row| row.get::<_, String>(0)) else {
            return 0;
        };
        rows.flatten().collect()
    };
    let mut removed = 0;
    for job_id in &expired {
        let Ok(_busy) = state.acquire_job(job_id) else {
            continue;
        };
        if remove_job(state, job_id).is_ok() {
            removed += 1;
        }
    }
    let known: HashSet<String> = {
        let database = state.db();
        let Ok(mut statement) = database.prepare("select job_id from jobs") else {
            return removed;
        };
        let Ok(rows) = statement.query_map([], |row| row.get::<_, String>(0)) else {
            return removed;
        };
        rows.flatten().collect()
    };
    if let Ok(listing) = fs::read_dir(state.jobs_dir()) {
        for entry in listing.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            let stale = metadata.mtime().saturating_add(retention) < now;
            if metadata.is_dir() && !metadata.file_type().is_symlink() && !known.contains(&name) && stale {
                if let Ok(_busy) = state.acquire_job(&name) {
                    if fs::remove_dir_all(entry.path()).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
    }
    removed
}

fn sweeper_loop(state: Arc<RelayState>, stop: Arc<AtomicBool>) {
    let interval = Duration::from_secs(state.config.sweep_interval_sec.max(1));
    let mut waited = Duration::ZERO;
    while !stop.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(100));
        waited += Duration::from_millis(100);
        if waited >= interval {
            waited = Duration::ZERO;
            sweep_expired(&state, now_ts() as i64);
        }
    }
}

pub struct RunningRelay {
    pub worker_addrs: Vec<SocketAddr>,
    pub admin_addrs: Vec<SocketAddr>,
    pub state: Arc<RelayState>,
    stop: Arc<AtomicBool>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl RunningRelay {
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningRelay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn bind(host: &str, port: u16) -> Result<TcpListener, String> {
    let listener = TcpListener::bind((host, port)).map_err(|error| format!("cannot bind {host}:{port}: {error}"))?;
    listener.set_nonblocking(true).map_err(|error| format!("cannot configure listener: {error}"))?;
    Ok(listener)
}

pub fn start(mut config: RelayServerConfig) -> Result<RunningRelay, String> {
    if config.admin_hosts.is_empty() {
        config.admin_hosts = vec!["127.0.0.1".to_string()];
    }
    if config.admin_token.is_empty() && config.admin_hosts.iter().any(|host| !LOOPBACK_HOSTS.contains(&host.as_str())) {
        return Err("Refusing to bind a non-loopback admin address without FORNAX_RELAY_ADMIN_TOKEN.".to_string());
    }
    let worker_listener = bind(&config.worker_host, config.worker_port)?;
    let mut admin_listeners = Vec::new();
    for host in &config.admin_hosts {
        admin_listeners.push(bind(host, config.admin_port)?);
    }
    let state = Arc::new(RelayState::open(config)?);
    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    let worker_addrs = vec![worker_listener.local_addr().map_err(|error| error.to_string())?];
    let mut admin_addrs = Vec::new();
    {
        let (state, stop) = (state.clone(), stop.clone());
        let active = Arc::new(AtomicUsize::new(0));
        handles.push(thread::spawn(move || {
            accept_loop(worker_listener, state, stop, active, Listener::Worker, MAX_WORKER_CONNECTIONS);
        }));
    }
    let admin_active = Arc::new(AtomicUsize::new(0));
    for listener in admin_listeners {
        admin_addrs.push(listener.local_addr().map_err(|error| error.to_string())?);
        let (state, stop, active) = (state.clone(), stop.clone(), admin_active.clone());
        handles.push(thread::spawn(move || {
            accept_loop(listener, state, stop, active, Listener::Admin, MAX_ADMIN_CONNECTIONS);
        }));
    }
    {
        let (state, stop) = (state.clone(), stop.clone());
        handles.push(thread::spawn(move || sweeper_loop(state, stop)));
    }
    Ok(RunningRelay { worker_addrs, admin_addrs, state, stop, handles })
}

pub fn run_from_env() -> i32 {
    let config = RelayServerConfig::from_env();
    let running = match start(config.clone()) {
        Ok(running) => running,
        Err(message) => {
            eprintln!("{message}");
            return 1;
        }
    };
    for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        if let Err(error) = signal_hook::flag::register(signal, running.stop_flag()) {
            eprintln!("cannot register signal: {error}");
            return 1;
        }
    }
    println!(
        "fornax-relay {} worker={} admin={} data_dir={}",
        env!("CARGO_PKG_VERSION"),
        running.worker_addrs.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
        running.admin_addrs.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
        config.data_dir.display()
    );
    let _ = std::io::stdout().flush();
    let stop = running.stop_flag();
    while !stop.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(100));
    }
    running.shutdown();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_ids_and_relpaths_are_validated_strictly() {
        assert!(validate_job_id("job-1.a_b"));
        assert!(!validate_job_id(""));
        assert!(!validate_job_id("-lead"));
        assert!(!validate_job_id("a/b"));
        assert!(!validate_job_id(&"a".repeat(65)));
        assert!(validate_relpath("a/b/c.txt").is_ok());
        for bad in ["", "/abs", "a//b", "a/../b", "..", ".", "a/./b", "a\\b", "a\0b", "a\nb", "a/"] {
            assert!(validate_relpath(bad).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn drive_paths_reject_traversal_flags_and_control_chars() {
        assert!(validate_drive_path("Colab-Jobs/p/job/staging").is_ok());
        for bad in ["", "  ", "/abs", "-flag", "a/../b", "a\u{7}b", ".."] {
            assert!(validate_drive_path(bad).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn range_parser_covers_open_closed_suffix_and_invalid() {
        assert_eq!(parse_range(None, 10), Ok(None));
        assert_eq!(parse_range(Some("bytes=2-4"), 10), Ok(Some((2, 4))));
        assert_eq!(parse_range(Some("bytes=2-"), 10), Ok(Some((2, 9))));
        assert_eq!(parse_range(Some("bytes=-3"), 10), Ok(Some((7, 9))));
        assert_eq!(parse_range(Some("bytes=-30"), 10), Ok(Some((0, 9))));
        assert_eq!(parse_range(Some("bytes=5-99"), 10), Ok(Some((5, 9))));
        assert_eq!(parse_range(Some("items=1-2"), 10), Ok(None));
        for bad in ["bytes=10-", "bytes=4-2", "bytes=a-b", "bytes=0-1,3-4", "bytes=-0", "bytes=x"] {
            assert_eq!(parse_range(Some(bad), 10), Err(UnsatisfiableRange), "{bad}");
        }
        assert_eq!(parse_range(Some("bytes=0-0"), 0), Err(UnsatisfiableRange));
    }

    #[test]
    fn shared_prefix_matching_requires_a_path_boundary() {
        let prefixes = vec!["models/base".to_string()];
        assert!(shared_prefix_granted(&prefixes, "models/base"));
        assert!(shared_prefix_granted(&prefixes, "models/base/w.bin"));
        assert!(!shared_prefix_granted(&prefixes, "models/base-evil/w.bin"));
        assert!(!shared_prefix_granted(&prefixes, "models"));
    }

    #[test]
    fn free_bytes_matches_df() {
        let directory = std::env::temp_dir();
        let reported = free_disk_bytes(&directory).expect("statvfs works on this platform");
        let output = std::process::Command::new("df").args(["-Pk"]).arg(&directory).output().expect("df runs");
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        let available_kib: u64 = text
            .lines()
            .nth(1)
            .and_then(|line| line.split_whitespace().nth(3))
            .and_then(|value| value.parse().ok())
            .expect("df output parses");
        let expected = available_kib * 1024;
        let tolerance = 2 * 1024 * 1024 * 1024;
        assert!(reported.abs_diff(expected) < tolerance, "statvfs {reported} vs df {expected}");
    }

    #[test]
    fn rclone_hash_check_classifier_handles_modern_rclone_notices() {
        let make = |code: Option<i32>, stderr: &str| crate::util::RunOutput {
            code,
            stdout: String::new(),
            stderr: stderr.to_string(),
            timed_out: false,
            spawn_failed: false,
        };
        let crypt_ok = make(
            Some(0),
            "2026/12/12 10:00:00 ERROR : No common hash found - not using a hash for checks\n\
             2026/12/12 10:00:00 NOTICE: Encrypted drive 'crypt:': 0 differences found\n\
             2026/12/12 10:00:00 NOTICE: Encrypted drive 'crypt:': 2 hashes could not be checked\n\
             2026/12/12 10:00:00 NOTICE: Encrypted drive 'crypt:': 2 matching files\n",
        );
        assert!(rclone_mentions_no_common_hash(&crypt_ok));
        assert!(rclone_lacks_common_hash(&crypt_ok));

        let gdrive_ok = make(
            Some(0),
            "2026/12/12 10:00:00 NOTICE: Google drive: 0 differences found\n\
             2026/12/12 10:00:00 NOTICE: Google drive: 2 matching files\n",
        );
        assert!(!rclone_lacks_common_hash(&gdrive_ok));

        let md5_mismatch = make(
            Some(1),
            "2026/12/12 10:00:00 ERROR : model/a.bin: md5 differ\n\
             2026/12/12 10:00:00 NOTICE: Google drive: 1 differences found\n\
             2026/12/12 10:00:00 CRITICAL: Failed to check with 1 errors: 1 differences found\n",
        );
        assert!(!rclone_lacks_common_hash(&md5_mismatch));

        let conn_refused = make(
            Some(5),
            "2026/12/12 10:00:00 NOTICE: http: No common hash found - not using a hash for checks\n\
             2026/12/12 10:00:00 ERROR : : error reading destination root directory: connection refused\n\
             2026/12/12 10:00:00 NOTICE: http: 0 differences found\n\
             2026/12/12 10:00:00 CRITICAL: Failed to check with 1 errors\n",
        );
        assert!(!rclone_lacks_common_hash(&conn_refused));
    }
}
