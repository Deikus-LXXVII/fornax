use serde_json::json;

pub const HELPER_VM_PATH: &str = "/content/fornax_transfer.py";
pub const RELAY_CONFIG_VM_PATH: &str = "/dev/shm/.fornax_relay.json";
pub const HELPER_FILE_NAME: &str = "fornax_transfer.py";

pub const TRANSFER_HELPER_PY: &str = r####"import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import ssl
import sys
import time
import urllib.parse

CHUNK_BYTES = 1024 * 1024
MAX_ATTEMPTS = 5
DEFAULT_CONFIG_PATH = "/dev/shm/.fornax_relay.json"
FATAL_STATUSES = (401, 403, 404, 405, 411, 413, 416, 507)


class RelayError(Exception):
    pass


def is_private_http_host(host):
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    pieces = host.split(".")
    if len(pieces) == 4 and all(piece.isdigit() for piece in pieces):
        first, second = int(pieces[0]), int(pieces[1])
        return first == 100 and 64 <= second <= 127
    return False


def load_settings():
    path = os.environ.get("FORNAX_RELAY_CONFIG", DEFAULT_CONFIG_PATH)
    stored = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
    settings = {
        "url": os.environ.get("FORNAX_RELAY_URL") or stored.get("url") or "",
        "token": os.environ.get("FORNAX_RELAY_TOKEN") or stored.get("token") or "",
        "job_id": os.environ.get("FORNAX_RELAY_JOB_ID") or stored.get("job_id") or "",
    }
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise RelayError("missing relay settings: " + ", ".join(missing))
    parts = urllib.parse.urlsplit(settings["url"])
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise RelayError("relay url must be http(s)://host[:port][/prefix]")
    if parts.scheme == "http" and not is_private_http_host(parts.hostname):
        raise RelayError("plain http is allowed only for loopback or private tailnet hosts")
    settings["scheme"] = parts.scheme
    settings["host"] = parts.hostname
    settings["port"] = parts.port
    settings["prefix"] = parts.path.rstrip("/")
    return settings


def open_connection(settings, timeout):
    if settings["scheme"] == "https":
        return http.client.HTTPSConnection(
            settings["host"], settings["port"] or 443, timeout=timeout, context=ssl.create_default_context()
        )
    return http.client.HTTPConnection(settings["host"], settings["port"] or 80, timeout=timeout)


def job_path(settings, suffix):
    job = urllib.parse.quote(settings["job_id"], safe="")
    return settings["prefix"] + "/v1/jobs/" + job + suffix


def file_path(settings, area, relative):
    return job_path(settings, "/" + area + "/" + urllib.parse.quote(relative, safe="/"))


def auth_headers(settings):
    return {"Authorization": "Bearer " + settings["token"]}


def check_relative(relative):
    if not relative or relative.startswith("/") or "\\" in relative or "\x00" in relative:
        raise RelayError("unsafe relative path: " + repr(relative))
    for segment in relative.split("/"):
        if segment in ("", ".", ".."):
            raise RelayError("unsafe relative path: " + repr(relative))


def backoff(attempt):
    time.sleep(min(2 ** attempt, 15) * 0.25)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def fetch_manifest(settings):
    last_error = "no attempt made"
    for attempt in range(MAX_ATTEMPTS):
        connection = open_connection(settings, 60)
        try:
            connection.request("GET", job_path(settings, "/manifest"), headers=auth_headers(settings))
            response = connection.getresponse()
            body = response.read()
            if response.status == 200:
                return json.loads(body)
            last_error = "manifest http " + str(response.status)
            if response.status in FATAL_STATUSES:
                raise RelayError(last_error)
        except (OSError, http.client.HTTPException, ValueError) as error:
            last_error = type(error).__name__
        finally:
            connection.close()
        backoff(attempt)
    raise RelayError(last_error)


def stream_into(response, part_path, append):
    written = 0
    with open(part_path, "ab" if append else "wb") as handle:
        while True:
            block = response.read(CHUNK_BYTES)
            if not block:
                break
            handle.write(block)
            written += len(block)
    return written


def download_file(settings, area, entry, destination_root):
    relative = entry["path"]
    check_relative(relative)
    expected_size = int(entry["size"])
    expected_hash = entry["sha256"]
    target = destination_root.joinpath(*relative.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == expected_size and sha256_file(target) == expected_hash:
        return {"files": 0, "skipped": 1, "bytes": 0, "resumed_bytes": 0}
    part = target.with_name(target.name + ".part")
    resumed_total = 0
    last_error = "no attempt made"
    for attempt in range(MAX_ATTEMPTS):
        offset = part.stat().st_size if part.exists() else 0
        if offset > expected_size:
            part.unlink()
            offset = 0
        connection = open_connection(settings, 120)
        try:
            if offset < expected_size or expected_size == 0:
                headers = auth_headers(settings)
                if offset > 0:
                    headers["Range"] = "bytes=%d-" % offset
                connection.request("GET", file_path(settings, area, relative), headers=headers)
                response = connection.getresponse()
                if response.status == 206 and offset > 0:
                    resumed_total += offset
                    stream_into(response, part, True)
                elif response.status == 200:
                    stream_into(response, part, False)
                else:
                    response.read()
                    last_error = "download http " + str(response.status)
                    if response.status == 416 and part.exists():
                        part.unlink()
                    elif response.status in FATAL_STATUSES:
                        raise RelayError(last_error + " for " + relative)
                    backoff(attempt)
                    continue
            if part.exists() and part.stat().st_size == expected_size:
                if sha256_file(part) == expected_hash:
                    os.replace(part, target)
                    return {"files": 1, "skipped": 0, "bytes": expected_size, "resumed_bytes": resumed_total}
                part.unlink()
                last_error = "sha256 mismatch"
            else:
                last_error = "incomplete transfer"
        except (OSError, http.client.HTTPException) as error:
            last_error = type(error).__name__
        finally:
            connection.close()
        backoff(attempt)
    raise RelayError("giving up on " + relative + ": " + last_error)


def upload_file(settings, source_root, relative):
    check_relative(relative)
    source = source_root.joinpath(*relative.split("/"))
    size = source.stat().st_size
    digest = sha256_file(source)
    last_error = "no attempt made"
    for attempt in range(MAX_ATTEMPTS):
        connection = open_connection(settings, 300)
        try:
            connection.putrequest("PUT", file_path(settings, "results", relative), skip_accept_encoding=True)
            connection.putheader("Authorization", "Bearer " + settings["token"])
            connection.putheader("Content-Type", "application/octet-stream")
            connection.putheader("Content-Length", str(size))
            connection.putheader("X-Content-SHA256", digest)
            connection.endheaders()
            with open(source, "rb") as handle:
                while True:
                    block = handle.read(CHUNK_BYTES)
                    if not block:
                        break
                    connection.send(block)
            response = connection.getresponse()
            response.read()
            if 200 <= response.status < 300:
                return {"files": 1, "bytes": size}
            last_error = "upload http " + str(response.status)
            if response.status in FATAL_STATUSES:
                raise RelayError(last_error + " for " + relative)
        except (OSError, http.client.HTTPException) as error:
            last_error = type(error).__name__
        finally:
            connection.close()
        backoff(attempt)
    raise RelayError("giving up on " + relative + ": " + last_error)


def run_parallel(jobs, workers):
    totals = {}
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job) for job in jobs]
        for future in futures:
            try:
                for key, value in future.result().items():
                    totals[key] = totals.get(key, 0) + value
            except RelayError as error:
                failures.append(str(error))
    return totals, failures


def pull(settings, destination, workers, include_shared):
    manifest = fetch_manifest(settings)
    root = pathlib.Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for entry in manifest.get("staging", []):
        jobs.append(lambda entry=entry: download_file(settings, "staging", entry, root))
    if include_shared:
        for entry in manifest.get("shared", []):
            jobs.append(lambda entry=entry: download_file(settings, "shared", entry, root / "shared"))
    return run_parallel(jobs, workers)


def push(settings, source, workers):
    root = pathlib.Path(source)
    if not root.is_dir():
        raise RelayError("not a directory: " + source)
    relatives = []
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        subdirectories[:] = [name for name in subdirectories if not os.path.islink(os.path.join(directory, name))]
        for name in names:
            full = os.path.join(directory, name)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            relatives.append(pathlib.PurePath(os.path.relpath(full, root)).as_posix())
    jobs = [lambda relative=relative: upload_file(settings, root, relative) for relative in sorted(relatives)]
    return run_parallel(jobs, workers)


def parse_arguments(argv):
    if len(argv) < 2 or argv[0] not in ("pull", "push"):
        raise RelayError("usage: fornax_transfer.py pull|push <directory> [--workers N] [--skip-shared]")
    workers = 4
    include_shared = True
    rest = argv[2:]
    index = 0
    while index < len(rest):
        if rest[index] == "--workers" and index + 1 < len(rest):
            workers = max(1, min(32, int(rest[index + 1])))
            index += 2
        elif rest[index] == "--skip-shared":
            include_shared = False
            index += 1
        else:
            raise RelayError("unknown argument: " + rest[index])
    return argv[0], argv[1], workers, include_shared


def main(argv):
    try:
        command, directory, workers, include_shared = parse_arguments(argv)
        settings = load_settings()
        if command == "pull":
            totals, failures = pull(settings, directory, workers, include_shared)
        else:
            totals, failures = push(settings, directory, workers)
    except (RelayError, OSError, ValueError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({"ok": not failures, "command": command, "totals": totals, "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
"####;

pub fn render_relay_config(relay_public_url: &str, token: &str, job_id: &str) -> String {
    json!({"url": relay_public_url, "token": token, "job_id": job_id}).to_string()
}

pub fn helper_install_code() -> String {
    let helper_literal = serde_json::to_string(TRANSFER_HELPER_PY).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "import os\nhelper_source = {helper_literal}\nwith open({helper_path}, 'w', encoding='utf-8') as handle:\n    handle.write(helper_source)\nos.chmod({helper_path}, 0o700)\n",
        helper_path = json!(HELPER_VM_PATH),
    )
}

pub fn build_vm_install_script(config_json: Option<&str>) -> String {
    let mut script = helper_install_code();
    if let Some(config) = config_json {
        let config_literal = serde_json::to_string(config).unwrap_or_else(|_| "\"\"".to_string());
        script.push_str(&format!(
            "config_path = {config_path}\ntry:\n    os.unlink(config_path)\nexcept FileNotFoundError:\n    pass\ndescriptor = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)\nwith os.fdopen(descriptor, 'w', encoding='utf-8') as handle:\n    handle.write({config_literal})\n",
            config_path = json!(RELAY_CONFIG_VM_PATH),
        ));
    }
    script.push_str("print('fornax_relay_installed')\n");
    script
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_is_stdlib_only_and_comment_free() {
        let allowed = [
            "concurrent.futures", "hashlib", "http.client", "json", "os", "pathlib", "ssl", "sys", "time", "urllib.parse",
        ];
        for line in TRANSFER_HELPER_PY.lines().filter(|line| line.starts_with("import ")) {
            let module = line.trim_start_matches("import ").trim();
            assert!(allowed.contains(&module), "unexpected import {module}");
        }
        assert!(!TRANSFER_HELPER_PY.lines().any(|line| line.trim_start().starts_with('#')));
    }

    #[test]
    fn install_script_embeds_helper_and_private_config() {
        let config = render_relay_config("https://relay.example.test", "frx_abc", "job-1");
        let script = build_vm_install_script(Some(&config));
        assert!(script.contains(HELPER_VM_PATH));
        assert!(script.contains(RELAY_CONFIG_VM_PATH));
        assert!(script.contains("0o600"));
        assert!(script.contains("frx_abc"));
        assert!(!build_vm_install_script(None).contains("frx_"));
    }
}
