use crate::config::{Config, DEFAULT_KEYCHAIN_SERVICE};
use crate::engine::Engine;
use crate::http::LOOPBACK_HOSTS;
use crate::ipc;
use crate::runtime::build_engine;
use crate::server::{serve_connection, Origin, ServerContext};
use crate::secrets::configured_secret;
use crate::util::{iso_utc, keychain_secret, now_ts};
use std::fs;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

pub const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 64;
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);

pub struct DaemonLog {
    path: PathBuf,
    max_bytes: u64,
    guard: Mutex<()>,
}

impl DaemonLog {
    pub fn new(path: PathBuf, max_bytes: u64) -> Self {
        DaemonLog { path, max_bytes, guard: Mutex::new(()) }
    }

    pub fn rotated_path(&self) -> PathBuf {
        let mut name = self.path.file_name().map(|name| name.to_os_string()).unwrap_or_default();
        name.push(".1");
        self.path.with_file_name(name)
    }

    pub fn write(&self, message: &str) {
        let _lock = self.guard.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let line = format!("{} {message}\n", iso_utc(now_ts()));
        if fs::metadata(&self.path).is_ok_and(|meta| meta.len() + line.len() as u64 > self.max_bytes) {
            let _ = fs::rename(&self.path, self.rotated_path());
        }
        let _ = crate::util::append_private_line(&self.path, line.trim_end_matches('\n'));
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|value| matches!(value.trim().to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

pub fn resolve_auth_token() -> Result<String, String> {
    if let Some(configured) = configured_secret("FORNAX_TOKEN")? {
        return Ok(configured);
    }
    if env_flag("FORNAX_USE_KEYCHAIN") {
        let service = std::env::var("FORNAX_KEYCHAIN_SERVICE")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_KEYCHAIN_SERVICE.to_string());
        return Ok(keychain_secret(&service).unwrap_or_default());
    }
    Ok(String::new())
}

pub fn bind_unix_socket(path: &Path) -> Result<UnixListener, String> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if !metadata.file_type().is_socket() {
            return Err(format!("{} exists and is not a socket", path.display()));
        }
        if ipc::daemon_running(path) {
            return Err(format!("another fornax-daemon already listens on {}", path.display()));
        }
        fs::remove_file(path).map_err(|error| format!("cannot remove stale socket: {error}"))?;
    }
    let listener = UnixListener::bind(path).map_err(|error| format!("cannot bind unix socket: {error}"))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|error| format!("cannot secure unix socket: {error}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| format!("cannot configure unix socket: {error}"))?;
    Ok(listener)
}

fn bind_tcp(hosts: &[String], port: u16) -> Result<Vec<TcpListener>, String> {
    let mut listeners = Vec::new();
    for host in hosts {
        let listener =
            TcpListener::bind((host.as_str(), port)).map_err(|error| format!("cannot bind {host}:{port}: {error}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|error| format!("cannot configure listener: {error}"))?;
        listeners.push(listener);
    }
    Ok(listeners)
}

fn spawn_connection<F>(active: &Arc<AtomicUsize>, task: F)
where
    F: FnOnce() + Send + 'static,
{
    if active.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
        active.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    let counter = active.clone();
    thread::spawn(move || {
        task();
        counter.fetch_sub(1, Ordering::SeqCst);
    });
}

fn accept_tcp_loop(listener: TcpListener, context: Arc<ServerContext>, stop: Arc<AtomicBool>, active: Arc<AtomicUsize>) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let context = context.clone();
                spawn_connection(&active, move || handle_tcp(stream, &context));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(50)),
            Err(_) => thread::sleep(Duration::from_millis(200)),
        }
    }
}

fn handle_tcp(mut stream: TcpStream, context: &ServerContext) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(REQUEST_READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(REQUEST_READ_TIMEOUT));
    serve_connection(&mut stream, context, Origin::Tcp);
}

fn accept_unix_loop(listener: UnixListener, context: Arc<ServerContext>, stop: Arc<AtomicBool>, active: Arc<AtomicUsize>) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let context = context.clone();
                spawn_connection(&active, move || handle_unix(stream, &context));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(50)),
            Err(_) => thread::sleep(Duration::from_millis(200)),
        }
    }
}

fn handle_unix(mut stream: UnixStream, context: &ServerContext) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(REQUEST_READ_TIMEOUT));
    serve_connection(&mut stream, context, Origin::Unix);
}

fn poll_loop(engine: Arc<Engine>, stop: Arc<AtomicBool>, log: Arc<DaemonLog>) {
    while !stop.load(Ordering::SeqCst) {
        match engine.poll_now() {
            Ok(summary) => {
                let stopped = summary["auto_stopped"].as_array().map_or(0, Vec::len);
                if stopped > 0 {
                    log.write(&format!("auto-stopped sessions: {}", summary["auto_stopped"]));
                }
            }
            Err(error) => log.write(&format!("poll error: {error}")),
        }
        let interval = engine.desired_poll_interval().unwrap_or(60);
        engine.waker.wait(Duration::from_secs(interval));
    }
}

fn queue_loop(engine: Arc<Engine>, stop: Arc<AtomicBool>, log: Arc<DaemonLog>) {
    while !stop.load(Ordering::SeqCst) {
        if let Err(error) = engine.process_queue_now() {
            log.write(&format!("queue error: {error}"));
        }
        let queued = engine.store.activity().map_or(0, |activity| activity.queued_waits);
        let pause = if queued > 0 { 5 } else { 60 };
        engine.queue_waker.wait(Duration::from_secs(pause));
    }
}

fn delivery_loop(engine: Arc<Engine>, stop: Arc<AtomicBool>, log: Arc<DaemonLog>) {
    while !stop.load(Ordering::SeqCst) {
        if let Err(error) = engine.spawn_due_deliveries(now_ts()) {
            log.write(&format!("delivery error: {error}"));
        }
        let pause = if engine.store.has_unsettled_deliveries().unwrap_or(false) { 5 } else { 60 };
        engine.delivery_waker.wait(Duration::from_secs(pause));
    }
}

fn notification_loop(engine: Arc<Engine>, stop: Arc<AtomicBool>, log: Arc<DaemonLog>) {
    while !stop.load(Ordering::SeqCst) {
        let now = now_ts();
        let waiting_for_login = match engine.deliver_due_notifications(now) {
            Ok(outcome) => outcome.waiting_for_login,
            Err(error) => {
                log.write(&format!("notification error: {error}"));
                false
            }
        };
        let pause = engine.next_notification_wait(now_ts(), waiting_for_login);
        engine.notification_waker.wait(pause);
    }
}

pub fn run_daemon(cfg: Config) -> Result<(), String> {
    let auth_token = resolve_auth_token()
        .map_err(|message| format!("Refusing to start without the configured FORNAX_TOKEN: {message}"))?;
    let hosts: Vec<String> = cfg
        .bind_host
        .split(',')
        .map(|host| host.trim().to_string())
        .filter(|host| !host.is_empty())
        .collect();
    let hosts = if hosts.is_empty() { vec!["127.0.0.1".to_string()] } else { hosts };
    if auth_token.is_empty()
        && hosts.iter().any(|host| !LOOPBACK_HOSTS.contains(&host.as_str()))
        && !env_flag("FORNAX_ALLOW_UNAUTH_REMOTE")
    {
        return Err("Refusing to bind non-loopback address without FORNAX_TOKEN. Set FORNAX_TOKEN, FORNAX_USE_KEYCHAIN=1, or FORNAX_ALLOW_UNAUTH_REMOTE=1.".to_string());
    }

    let engine = build_engine(cfg.clone())?;
    engine.set_queue_processor_active(true);
    engine.hold_messages_of_interrupted_launches(now_ts()).map_err(|error| error.to_string())?;
    let log = Arc::new(DaemonLog::new(cfg.log_path(), MAX_LOG_BYTES));
    let tcp_listeners = bind_tcp(&hosts, cfg.bind_port)?;
    let unix_listener = bind_unix_socket(&cfg.socket_path())?;

    let stop = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(signal, stop.clone()).map_err(|error| format!("cannot register signal: {error}"))?;
    }

    let context = Arc::new(ServerContext::new(engine.clone(), &auth_token, &hosts));
    let active = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for listener in tcp_listeners {
        let (context, stop, active) = (context.clone(), stop.clone(), active.clone());
        handles.push(thread::spawn(move || accept_tcp_loop(listener, context, stop, active)));
    }
    {
        let (context, stop, active) = (context.clone(), stop.clone(), active.clone());
        handles.push(thread::spawn(move || accept_unix_loop(unix_listener, context, stop, active)));
    }
    {
        let (engine, stop, log) = (engine.clone(), stop.clone(), log.clone());
        handles.push(thread::spawn(move || poll_loop(engine, stop, log)));
    }
    {
        let (engine, stop, log) = (engine.clone(), stop.clone(), log.clone());
        handles.push(thread::spawn(move || queue_loop(engine, stop, log)));
    }

    {
        let (engine, stop, log) = (engine.clone(), stop.clone(), log.clone());
        handles.push(thread::spawn(move || delivery_loop(engine, stop, log)));
    }
    {
        let (engine, stop, log) = (engine.clone(), stop.clone(), log.clone());
        handles.push(thread::spawn(move || notification_loop(engine, stop, log)));
    }

    let banner = format!(
        "fornax-daemon {} listening on {} port {} socket={} db={}",
        env!("CARGO_PKG_VERSION"),
        hosts.join(","),
        cfg.bind_port,
        cfg.socket_path().display(),
        cfg.db_path().display()
    );
    log.write(&banner);
    println!("{banner}");
    let _ = std::io::stdout().flush();

    while !stop.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(100));
    }
    engine.waker.wake();
    engine.queue_waker.wake();
    engine.delivery_waker.wake();
    engine.notification_waker.wake();
    for handle in handles {
        let _ = handle.join();
    }
    let _ = fs::remove_file(cfg.socket_path());
    log.write("fornax-daemon stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_rotates_before_exceeding_limit() {
        let dir = std::env::temp_dir().join(format!("fornax-log-{}", crate::util::random_hex(4)));
        fs::create_dir_all(&dir).unwrap();
        let log = DaemonLog::new(dir.join("daemon.log"), 400);
        for index in 0..40 {
            log.write(&format!("message number {index} with some padding text"));
        }
        let current = fs::metadata(dir.join("daemon.log")).unwrap().len();
        assert!(current <= 400, "current log grew to {current}");
        assert!(log.rotated_path().exists());
        let _ = fs::remove_dir_all(dir);
    }
}
