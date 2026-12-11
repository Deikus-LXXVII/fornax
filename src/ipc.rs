use std::io::{Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

const MAX_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

extern "C" {
    fn geteuid() -> u32;
}

fn current_euid() -> u32 {
    unsafe { geteuid() }
}

pub fn is_private_socket(socket: &Path) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(socket) else {
        return false;
    };
    metadata.file_type().is_socket()
        && metadata.uid() == current_euid()
        && (metadata.mode() & 0o077) == 0
}

#[derive(Debug)]
pub enum IpcError {
    NotRunning,
    Io(String),
}

pub fn request(
    socket: &Path,
    method: &str,
    path: &str,
    body: Option<&str>,
    read_timeout: Option<Duration>,
) -> Result<(u16, String), IpcError> {
    if !is_private_socket(socket) {
        return Err(IpcError::NotRunning);
    }
    let mut stream = UnixStream::connect(socket).map_err(|_| IpcError::NotRunning)?;
    stream
        .set_read_timeout(read_timeout)
        .map_err(|error| IpcError::Io(error.to_string()))?;
    stream
        .set_write_timeout(Some(WRITE_TIMEOUT))
        .map_err(|error| IpcError::Io(error.to_string()))?;
    let payload = body.unwrap_or("");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: fornax\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| IpcError::Io(error.to_string()))?;
    let mut raw = Vec::new();
    stream
        .take(MAX_RESPONSE_BYTES)
        .read_to_end(&mut raw)
        .map_err(|error| IpcError::Io(error.to_string()))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, response_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| IpcError::Io("malformed response from daemon".to_string()))?;
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| IpcError::Io("malformed status line from daemon".to_string()))?;
    Ok((status, response_body.to_string()))
}

pub fn daemon_running(socket: &Path) -> bool {
    is_private_socket(socket) && UnixStream::connect(socket).is_ok()
}

pub fn wake_daemon(socket: &Path) -> bool {
    matches!(
        request(socket, "POST", "/api/wake", Some("{}"), Some(Duration::from_secs(3))),
        Ok((200, _))
    )
}
