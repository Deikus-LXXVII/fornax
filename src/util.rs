use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn utc_hour(ts: f64) -> i64 {
    ((ts.max(0.0) as i64) / 3600) % 24
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let shifted = days_since_epoch + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

pub fn iso_utc(ts: f64) -> String {
    let secs = ts.max(0.0) as i64;
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let in_day = secs.rem_euclid(86_400);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        in_day / 3600,
        (in_day % 3600) / 60,
        in_day % 60
    )
}

pub fn year_month(ts: f64) -> String {
    let (year, month, _) = civil_from_days((ts.max(0.0) as i64).div_euclid(86_400));
    format!("{year:04}-{month:02}")
}

pub fn random_hex(byte_count: usize) -> String {
    let mut bytes = vec![0u8; byte_count];
    let filled = fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();
    if !filled {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
        let seed = hasher.finish().to_le_bytes();
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = seed[index % seed.len()].wrapping_add(index as u8);
        }
    }
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn random_unit() -> f64 {
    let hex = random_hex(4);
    let value = u32::from_str_radix(&hex, 16).unwrap_or(0);
    f64::from(value) / f64::from(u32::MAX)
}

pub fn stable_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

pub fn which(program: &str) -> Option<PathBuf> {
    if program.contains('/') {
        let path = PathBuf::from(program);
        return path.is_file().then_some(path);
    }
    let search_path = std::env::var_os("PATH")?;
    std::env::split_paths(&search_path)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn expand_home(raw: &str) -> PathBuf {
    match raw.strip_prefix("~/") {
        Some(rest) => home_dir().join(rest),
        None => PathBuf::from(raw),
    }
}

pub fn keychain_secret(service: &str) -> Option<String> {
    let output = run_process(
        "security",
        &["find-generic-password".to_string(), "-s".to_string(), service.to_string(), "-w".to_string()],
        None,
        Duration::from_secs(5),
    );
    if output.code != Some(0) {
        return None;
    }
    let secret = output.stdout.trim().to_string();
    (!secret.is_empty()).then_some(secret)
}

pub fn ensure_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    fs::DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

pub fn set_private_file(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

pub fn append_private_line(path: &Path, line: &str) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)?;
    set_private_file(path)?;
    file.write_all(line.as_bytes())?;
    file.write_all(b"\n")
}

#[derive(Debug, Clone, Default)]
pub struct RunOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub spawn_failed: bool,
}

fn drain_pipe<R: Read + Send + 'static>(pipe: Option<R>) -> mpsc::Receiver<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut reader) = pipe {
            let _ = reader.read_to_end(&mut buffer);
        }
        let _ = sender.send(buffer);
    });
    receiver
}

pub fn run_process(
    program: &str,
    args: &[String],
    stdin_text: Option<&str>,
    timeout: Duration,
) -> RunOutput {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(if stdin_text.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(_) => {
            return RunOutput {
                spawn_failed: true,
                ..RunOutput::default()
            }
        }
    };
    if let (Some(text), Some(mut pipe)) = (stdin_text, child.stdin.take()) {
        let payload = text.as_bytes().to_vec();
        thread::spawn(move || {
            let _ = pipe.write_all(&payload);
        });
    }
    let stdout_rx = drain_pipe(child.stdout.take());
    let stderr_rx = drain_pipe(child.stderr.take());
    let started = Instant::now();
    let mut timed_out = false;
    let mut code = None;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                code = Some(status.code().unwrap_or(-1));
                break;
            }
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(_) => break,
        }
    }
    let collect = |receiver: mpsc::Receiver<Vec<u8>>| {
        receiver
            .recv_timeout(Duration::from_secs(2))
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default()
    };
    RunOutput {
        code,
        stdout: collect(stdout_rx),
        stderr: collect(stderr_rx),
        timed_out,
        spawn_failed: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_and_year_month_match_known_epochs() {
        assert_eq!(iso_utc(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_utc(1_781_000_000.0), "2026-06-09T10:13:20Z");
        assert_eq!(year_month(1_798_761_600.0), "2027-01");
        assert_eq!(year_month(1_798_761_599.0), "2026-12");
    }

    #[test]
    fn run_process_captures_and_times_out() {
        let ok = run_process("echo", &["hi".to_string()], None, Duration::from_secs(5));
        assert_eq!(ok.code, Some(0));
        assert_eq!(ok.stdout.trim(), "hi");
        let slow = run_process("sleep", &["5".to_string()], None, Duration::from_millis(200));
        assert!(slow.timed_out);
        let missing = run_process("/nonexistent/binary-xyz", &[], None, Duration::from_secs(1));
        assert!(missing.spawn_failed);
    }

    #[test]
    fn stable_hash_is_deterministic() {
        assert_eq!(stable_hash("a"), stable_hash("a"));
        assert_ne!(stable_hash("a"), stable_hash("b"));
    }
}
