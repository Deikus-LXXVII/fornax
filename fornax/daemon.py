"""Background Colab monitor daemon and HTTP/SSE/Prometheus telemetry server."""

import hmac
import json
import os
import signal
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from fornax import __version__
from fornax.capabilities import default_cli_capabilities
from fornax.colab_client import ColabClient
from fornax.config import FornaxConfig
from fornax.jobs import FornaxStore, poll_cluster_once
from fornax.metrics import render_prometheus_metrics

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class PollLoop:
    def __init__(self, client: ColabClient, store: FornaxStore, interval_sec: int = 60):
        self.client = client
        self.store = store
        self.interval_sec = max(10, int(interval_sec))
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._last_poll: dict = {"ts": None, "result": None, "error": None}

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fornax-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def trigger(self) -> None:
        self._wakeup.set()

    def poll_now(self) -> dict:
        if not self._poll_lock.acquire(blocking=False):
            return {"status": "poll_in_progress", **self.status()}
        try:
            result = poll_cluster_once(self.client, self.store)
            with self._status_lock:
                self._last_poll = {"ts": time.time(), "result": result, "error": None}
            return result
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            with self._status_lock:
                self._last_poll = {"ts": time.time(), "result": None, "error": err}
            return {"error": err}
        finally:
            self._poll_lock.release()

    def status(self) -> dict:
        with self._status_lock:
            return dict(self._last_poll)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wakeup.clear()
            self.poll_now()
            self._wakeup.wait(timeout=self.interval_sec)


def build_overview(store: FornaxStore, poller: PollLoop | None = None) -> dict:
    sessions = store.list_sessions(active_only=True)
    jobs = store.list_jobs()
    active_jobs = [j for j in jobs if j["status"] == "running"]
    usage = store.latest_usage()
    capacity = store.capacity_summary(hours=168)
    return {
        "version": __version__,
        "ts": time.time(),
        "usage": usage,
        "active_sessions_count": len(sessions),
        "active_jobs_count": len(active_jobs),
        "sessions": sessions,
        "jobs": jobs[:30],
        "capacity": capacity,
        "poller": poller.status() if poller else None,
    }


def make_handler(
    store: FornaxStore,
    poller: PollLoop,
    started_at: float,
    auth_token: str = "",
    allowed_hosts: set[str] | None = None,
):
    allowed = set(LOOPBACK_HOSTS) | (allowed_hosts or set())

    class FornaxHandler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, fmt, *args):
            sys.stdout.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.address_string()} {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, code: int, text: str, content_type: str) -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                return True
            host_only = host_hdr[1:].split("]", 1)[0] if host_hdr.startswith("[") else host_hdr.rsplit(":", 1)[0]
            if "0.0.0.0" in allowed or "::" in allowed or host_only in allowed:
                return True
            if self.headers.get("Origin") or not auth_token:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return False
            return True

        def _check_auth(self) -> bool:
            if not self._check_host():
                return False
            if not auth_token:
                return True
            header = (self.headers.get("Authorization") or "").encode("utf-8", errors="ignore")
            expected = f"Bearer {auth_token}".encode("utf-8")
            if hmac.compare_digest(header, expected):
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return False

        def do_GET(self):
            try:
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    payload = {
                        "status": "ok",
                        "version": __version__,
                        "uptime_sec": round(time.time() - started_at, 1),
                    }
                    if not auth_token:
                        payload["poller"] = poller.status()
                    self._send_json(HTTPStatus.OK, payload)
                    return
                if not self._check_auth():
                    return
                if parsed.path == "/metrics":
                    self._send_text(
                        HTTPStatus.OK,
                        render_prometheus_metrics(store),
                        "text/plain; version=0.0.4; charset=utf-8",
                    )
                    return
                if parsed.path == "/api/overview":
                    self._send_json(HTTPStatus.OK, build_overview(store, poller))
                    return
                if parsed.path == "/api/capabilities":
                    caps = poller.client.capabilities() if hasattr(poller.client, "capabilities") else default_cli_capabilities()
                    self._send_json(HTTPStatus.OK, caps.to_dict())
                    return
                if parsed.path == "/api/sessions":
                    qs = parse_qs(parsed.query)
                    active_only = qs.get("active_only", ["0"])[0].lower() in ("1", "true", "yes")
                    items = store.list_sessions(active_only=active_only)
                    self._send_json(HTTPStatus.OK, {"count": len(items), "sessions": items})
                    return
                if parsed.path == "/api/jobs":
                    qs = parse_qs(parsed.query)
                    status_filter = qs.get("status", [""])[0].strip()
                    items = store.list_jobs(status=status_filter)
                    self._send_json(HTTPStatus.OK, {"count": len(items), "jobs": items})
                    return
                if parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/logs"):
                    job_id = unquote(parsed.path.removeprefix("/api/jobs/").removesuffix("/logs")).strip()
                    job = store.get_job(job_id)
                    if not job:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "job not found"})
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "job_id": job["job_id"],
                            "status": job["status"],
                            "progress_pct": job["progress_pct"],
                            "alerts": job["alerts"],
                            "log_tail": job["log_tail"],
                        },
                    )
                    return
                if parsed.path == "/api/capacity":
                    qs = parse_qs(parsed.query)
                    try:
                        hours = max(1, min(int(qs.get("hours", ["168"])[0]), 24 * 90))
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "hours must be an integer"})
                        return
                    self._send_json(HTTPStatus.OK, store.capacity_summary(hours=hours))
                    return
                if parsed.path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    payload = json.dumps(build_overview(store, poller), ensure_ascii=False)
                    self.wfile.write(f"event: overview\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            try:
                if not self._check_auth():
                    return
                if self.headers.get("Origin"):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "cross-origin POST blocked"})
                    return
                parsed = urlparse(self.path)
                if parsed.path == "/api/poll":
                    result = poller.poll_now()
                    self._send_json(HTTPStatus.OK, {"status": "ok", "poll": result})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    return FornaxHandler


def run_daemon(config: FornaxConfig | None = None) -> None:
    cfg = config or FornaxConfig()
    auth_token = os.environ.get("FORNAX_TOKEN", "").strip()
    allow_unauth_remote = os.environ.get("FORNAX_ALLOW_UNAUTH_REMOTE", "").strip().lower() in ("1", "true", "yes")
    hosts = [h.strip() for h in cfg.bind_host.split(",") if h.strip()] or ["127.0.0.1"]
    if not auth_token and any(h not in LOOPBACK_HOSTS for h in hosts) and not allow_unauth_remote:
        raise SystemExit(
            "Refusing to bind non-loopback address without FORNAX_TOKEN. "
            "Set FORNAX_TOKEN or pass FORNAX_ALLOW_UNAUTH_REMOTE=1."
        )

    started_at = time.time()
    store = FornaxStore(cfg.db_path)
    client = ColabClient(cfg.colab_bin)
    poller = PollLoop(client, store, interval_sec=cfg.poll_interval_sec)
    handler = make_handler(store, poller, started_at, auth_token=auth_token, allowed_hosts={h.lower() for h in hosts})
    servers: list[ThreadingHTTPServer] = []
    try:
        for host in hosts:
            cls = _IPv6ThreadingHTTPServer if ":" in host else ThreadingHTTPServer
            servers.append(cls((host, cfg.bind_port), handler))
    except Exception:
        for srv in servers:
            srv.server_close()
        store.close()
        raise

    started_servers: list[ThreadingHTTPServer] = []
    started_lock = threading.Lock()
    stop_requested = threading.Event()

    def shutdown_handler(_signum, _frame):
        stop_requested.set()
        with started_lock:
            targets = list(started_servers)
        for srv in targets:
            threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown_handler)
    signal.signal(signal.SIGINT, shutdown_handler)

    poller.start()
    bound = ", ".join(f"http://[{h}]:{cfg.bind_port}" if ":" in h else f"http://{h}:{cfg.bind_port}" for h in hosts)
    print(f"fornax-daemon listening on {bound} poll={cfg.poll_interval_sec}s db={cfg.db_path}", flush=True)

    def serve_one(srv: ThreadingHTTPServer) -> None:
        with started_lock:
            if stop_requested.is_set():
                return
            started_servers.append(srv)
        srv.serve_forever()

    extra = [threading.Thread(target=serve_one, args=(srv,), daemon=True) for srv in servers[1:]]
    for th in extra:
        th.start()
    try:
        serve_one(servers[0])
    finally:
        with started_lock:
            targets = [s for s in started_servers if s is not servers[0]]
        for srv in targets:
            srv.shutdown()
        for th in extra:
            th.join(timeout=5)
        poller.stop()
        store.close()
        for srv in servers:
            srv.server_close()


if __name__ == "__main__":
    run_daemon()
