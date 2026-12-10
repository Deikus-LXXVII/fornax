"""SQLite state store for sessions, managed jobs, telemetry time-series, and GPU capacity history."""

import json
import re
import shlex
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from fornax.capabilities import (
    CapabilityValidationError,
    validate_existing_session_arg,
    validate_proc_pattern,
)
from fornax.colab_client import ColabClient, scrub_colab_output
from fornax.telemetry import build_vm_probe_script, parse_training_progress, parse_vm_probe_output

SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
MISSING_PROBE_THRESHOLD = 2
MISSING_PROBE_GRACE_SEC = 90.0


class FornaxStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
        self._con.execute("pragma journal_mode=WAL")
        self._con.execute("pragma synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._con.executescript(
                """
                create table if not exists usage_snapshots(
                    id integer primary key autoincrement,
                    ts real not null,
                    balance_cu real,
                    active_assignments int,
                    rates_json text
                );
                create index if not exists idx_usage_ts on usage_snapshots(ts desc);

                create table if not exists capacity_events(
                    id integer primary key autoincrement,
                    ts real not null,
                    hour_utc int not null,
                    accelerator text not null,
                    success int not null,
                    capacity_limited int not null,
                    wait_sec real not null default 0,
                    session_name text,
                    note text
                );
                create index if not exists idx_cap_accel_ts on capacity_events(accelerator, ts desc);

                create table if not exists sessions(
                    name text primary key,
                    accelerator text,
                    status text,
                    details text,
                    first_seen real,
                    last_seen real,
                    gpu_name text,
                    gpu_util_pct real,
                    vram_used_mb real,
                    vram_total_mb real,
                    temp_c real,
                    power_w real,
                    cpu_pct real,
                    ram_used_mb real,
                    ram_total_mb real,
                    disk_free_gb real,
                    top_procs_json text
                );

                create table if not exists jobs(
                    job_id text primary key,
                    name text not null,
                    session_name text not null,
                    command text not null,
                    progress_path text,
                    log_path text,
                    proc_pattern text,
                    done_marker text,
                    launcher_pid int,
                    missed_probes int not null default 0,
                    auto_stop int not null default 0,
                    stop_pending int not null default 0,
                    status text not null,
                    created_at real not null,
                    updated_at real not null,
                    finished_at real,
                    step int,
                    total_steps int,
                    progress_pct real,
                    epoch real,
                    loss real,
                    eval_loss real,
                    lr real,
                    eta_sec real,
                    alerts_json text,
                    last_line text,
                    log_tail_json text
                );
                create index if not exists idx_jobs_status on jobs(status, updated_at desc);
                """
            )
            cols = [c[1] for c in self._con.execute("pragma table_info(jobs)")]
            if "stop_pending" not in cols:
                self._con.execute("alter table jobs add column stop_pending int not null default 0")
            if "launcher_pid" not in cols:
                self._con.execute("alter table jobs add column launcher_pid int")
            if "missed_probes" not in cols:
                self._con.execute("alter table jobs add column missed_probes int not null default 0")
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def record_usage(self, usage: dict) -> None:
        if not usage.get("ok"):
            return
        with self._lock:
            self._con.execute(
                "insert into usage_snapshots(ts, balance_cu, active_assignments, rates_json) values(?,?,?,?)",
                (
                    time.time(),
                    usage.get("balance_cu"),
                    usage.get("active_assignments"),
                    json.dumps(usage.get("rates_cu_per_hour") or {}),
                ),
            )
            self._con.commit()

    def latest_usage(self) -> dict | None:
        with self._lock:
            row = self._con.execute(
                "select ts, balance_cu, active_assignments, rates_json from usage_snapshots order by ts desc limit 1"
            ).fetchone()
        if not row:
            return None
        return {
            "ts": row[0],
            "balance_cu": row[1],
            "active_assignments": row[2],
            "rates_cu_per_hour": json.loads(row[3]) if row[3] else {},
        }

    def record_capacity_event(
        self,
        accelerator: str,
        success: bool,
        capacity_limited: bool,
        wait_sec: float = 0.0,
        session_name: str = "",
        note: str = "",
    ) -> None:
        now = time.time()
        hour_utc = int(time.gmtime(now).tm_hour)
        with self._lock:
            self._con.execute(
                """insert into capacity_events(ts, hour_utc, accelerator, success, capacity_limited, wait_sec, session_name, note)
                   values(?,?,?,?,?,?,?,?)""",
                (
                    now,
                    hour_utc,
                    accelerator.upper() if not accelerator.lower().startswith("v") else accelerator.lower(),
                    1 if success else 0,
                    1 if capacity_limited else 0,
                    round(wait_sec, 2),
                    session_name,
                    scrub_colab_output(note)[:300],
                ),
            )
            self._con.commit()

    def capacity_summary(self, hours: int = 168) -> dict:
        cutoff = time.time() - max(1, hours) * 3600
        with self._lock:
            rows = self._con.execute(
                """
                select accelerator,
                       count(*) as attempts,
                       sum(success) as successes,
                       sum(capacity_limited) as busy_hits,
                       avg(case when success=1 then wait_sec end) as avg_wait_sec,
                       max(ts) as last_ts
                from capacity_events
                where ts >= ?
                group by accelerator
                order by attempts desc
                """,
                (cutoff,),
            ).fetchall()
            hourly = self._con.execute(
                """
                select accelerator, hour_utc, count(*) as attempts, sum(success) as successes
                from capacity_events
                where ts >= ?
                group by accelerator, hour_utc
                order by accelerator, hour_utc
                """,
                (cutoff,),
            ).fetchall()

        tiers = []
        for accel, attempts, successes, busy_hits, avg_wait, last_ts in rows:
            ratio = round(successes / attempts, 3) if attempts else 0.0
            if busy_hits == 0 and ratio >= 0.8:
                busyness = "low"
            elif ratio >= 0.4:
                busyness = "moderate"
            else:
                busyness = "high"
            tiers.append(
                {
                    "accelerator": accel,
                    "attempts": attempts,
                    "successes": successes,
                    "busy_hits": busy_hits,
                    "success_ratio": ratio,
                    "busyness": busyness,
                    "avg_wait_sec": round(avg_wait, 1) if avg_wait is not None else None,
                    "last_attempt_ts": last_ts,
                }
            )
        by_hour = [
            {
                "accelerator": accel,
                "hour_utc": hr,
                "attempts": att,
                "success_ratio": round(suc / att, 3) if att else 0.0,
            }
            for accel, hr, att, suc in hourly
        ]
        return {"window_hours": hours, "tiers": tiers, "by_hour_utc": by_hour}

    def upsert_sessions(self, live_sessions: list[dict], probes: dict[str, dict]) -> None:
        now = time.time()
        live_names = {s["name"] for s in live_sessions}
        with self._lock:
            for s in live_sessions:
                name = s["name"]
                probe = probes.get(name) or {}
                gpu = (probe.get("gpus") or [{}])[0] if probe.get("gpus") else {}
                existing = self._con.execute("select first_seen from sessions where name=?", (name,)).fetchone()
                first_seen = existing[0] if existing else now
                self._con.execute(
                    """insert or replace into sessions(
                           name, accelerator, status, details, first_seen, last_seen,
                           gpu_name, gpu_util_pct, vram_used_mb, vram_total_mb, temp_c, power_w,
                           cpu_pct, ram_used_mb, ram_total_mb, disk_free_gb, top_procs_json
                       ) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        name,
                        s.get("accelerator") or "CPU",
                        s.get("status") or "running",
                        s.get("details") or "",
                        first_seen,
                        now,
                        gpu.get("name"),
                        gpu.get("util_pct"),
                        gpu.get("vram_used_mb"),
                        gpu.get("vram_total_mb"),
                        gpu.get("temp_c"),
                        gpu.get("power_w"),
                        probe.get("cpu_pct"),
                        probe.get("ram_used_mb"),
                        probe.get("ram_total_mb"),
                        probe.get("disk_free_gb"),
                        json.dumps(probe.get("top_procs") or [], ensure_ascii=False),
                    ),
                )
            for (stored_name,) in self._con.execute("select name from sessions where status != 'stopped'").fetchall():
                if stored_name not in live_names:
                    self._con.execute(
                        "update sessions set status='stopped', last_seen=? where name=?",
                        (now, stored_name),
                    )
            self._con.commit()

    def list_sessions(self, active_only: bool = False) -> list[dict]:
        sql = "select * from sessions"
        if active_only:
            sql += " where status != 'stopped'"
        sql += " order by last_seen desc"
        with self._lock:
            cur = self._con.execute(sql)
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
        out = []
        for r in rows:
            item = dict(zip(cols, r))
            item["top_procs"] = json.loads(item.pop("top_procs_json") or "[]")
            out.append(item)
        return out

    def create_job(
        self,
        name: str,
        session_name: str,
        command: str,
        progress_path: str = "",
        log_path: str = "",
        proc_pattern: str = "",
        done_marker: str = "",
        auto_stop: bool = False,
        job_id: str | None = None,
        launcher_pid: int | None = None,
    ) -> dict:
        jid = job_id or f"job-{uuid.uuid4().hex[:10]}"
        now = time.time()
        safe_cmd = scrub_colab_output(command)
        with self._lock:
            self._con.execute(
                """insert into jobs(
                       job_id, name, session_name, command, progress_path, log_path,
                       proc_pattern, done_marker, launcher_pid, missed_probes, auto_stop, stop_pending,
                       status, created_at, updated_at, alerts_json, log_tail_json
                   ) values(?,?,?,?,?,?,?,?,?,0,?,0,'running',?,?,'[]','[]')""",
                (
                    jid,
                    name,
                    session_name,
                    safe_cmd,
                    progress_path,
                    log_path,
                    proc_pattern,
                    done_marker,
                    launcher_pid,
                    1 if auto_stop else 0,
                    now,
                    now,
                ),
            )
            self._con.commit()
        return self.get_job(jid)

    def _hydrate_job(self, cols: list[str], row: tuple) -> dict:
        item = dict(zip(cols, row))
        item["auto_stop"] = bool(item["auto_stop"])
        item["stop_pending"] = bool(item.get("stop_pending", 0))
        item["alerts"] = json.loads(item.pop("alerts_json") or "[]")
        item["log_tail"] = json.loads(item.pop("log_tail_json") or "[]")
        return item

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            cur = self._con.execute("select * from jobs where job_id=?", (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            cols = [c[0] for c in cur.description]
        return self._hydrate_job(cols, row)

    def list_jobs(self, status: str = "") -> list[dict]:
        with self._lock:
            if status:
                cur = self._con.execute("select * from jobs where status=? order by updated_at desc", (status,))
            else:
                cur = self._con.execute("select * from jobs order by updated_at desc limit 100")
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
        return [self._hydrate_job(cols, r) for r in rows]

    def list_stop_pending_sessions(self) -> list[str]:
        with self._lock:
            rows = self._con.execute(
                "select distinct session_name from jobs where stop_pending = 1"
            ).fetchall()
        return [r[0] for r in rows]

    def set_stop_pending(self, session_name: str, pending: bool) -> None:
        with self._lock:
            self._con.execute(
                "update jobs set stop_pending=? where session_name=? and auto_stop=1",
                (1 if pending else 0, session_name),
            )
            self._con.commit()

    def update_job_from_probe(self, job_id: str, job_probe: dict | None, session_alive: bool) -> dict | None:
        job = self.get_job(job_id)
        if not job:
            return None
        now = time.time()
        if not session_alive:
            status = "completed" if job.get("status") == "completed" else "session_lost"
            with self._lock:
                self._con.execute(
                    "update jobs set status=?, stop_pending=0, updated_at=?, finished_at=coalesce(finished_at, ?) where job_id=?",
                    (status, now, now, job_id),
                )
                self._con.commit()
            return self.get_job(job_id)

        if not job_probe:
            return job

        prog = parse_training_progress(
            job_probe.get("progress_tail") or [],
            job_probe.get("log_tail") or [],
            done_marker=job.get("done_marker") or "",
            job_id=job_id,
        )
        wrapper_alive = job_probe.get("wrapper_alive")
        proc_alive = job_probe.get("proc_alive")
        prev_missed = int(job.get("missed_probes") or 0)
        age_sec = max(0.0, now - float(job.get("created_at") or now))
        alerts = list(prog["alerts"])

        if prog["failed"]:
            status = "failed"
            missed_probes = 0
        elif prog["done"]:
            status = "completed"
            missed_probes = 0
        elif wrapper_alive is True or proc_alive is True or proc_alive is None:
            status = "running"
            missed_probes = 0
        else:
            missed_probes = prev_missed + 1
            if missed_probes >= MISSING_PROBE_THRESHOLD and age_sec >= MISSING_PROBE_GRACE_SEC:
                status = "failed"
                if "process_exited_without_marker" not in alerts:
                    alerts.append("process_exited_without_marker")
            else:
                status = "running"

        finished_at = now if status in ("completed", "failed") else None
        stop_pending = 1 if (job["auto_stop"] and status in ("completed", "failed")) else 0
        tail = [scrub_colab_output(ln) for ln in (job_probe.get("log_tail") or job_probe.get("progress_tail") or [])[-25:]]
        with self._lock:
            self._con.execute(
                """update jobs set
                       status=?, missed_probes=?, stop_pending=?, updated_at=?, finished_at=coalesce(finished_at, ?),
                       step=coalesce(?, step), total_steps=coalesce(?, total_steps),
                       progress_pct=coalesce(?, progress_pct), epoch=coalesce(?, epoch),
                       loss=coalesce(?, loss), eval_loss=coalesce(?, eval_loss),
                       lr=coalesce(?, lr), eta_sec=coalesce(?, eta_sec),
                       alerts_json=?, last_line=?, log_tail_json=?
                   where job_id=?""",
                (
                    status,
                    missed_probes,
                    stop_pending,
                    now,
                    finished_at,
                    prog["step"],
                    prog["total_steps"],
                    prog["progress_pct"],
                    prog["epoch"],
                    prog["loss"],
                    prog["eval_loss"],
                    prog["lr"],
                    prog["eta_sec"],
                    json.dumps(alerts),
                    scrub_colab_output(prog["last_line"]),
                    json.dumps(tail, ensure_ascii=False),
                    job_id,
                ),
            )
            self._con.commit()
        return self.get_job(job_id)


def verify_active_session(client: ColabClient, session_name: str) -> str:
    clean_session = validate_existing_session_arg(session_name)
    listed = client.list_sessions()
    if listed.get("ok"):
        active = sorted(
            s["name"]
            for s in (listed.get("sessions") or [])
            if s.get("name") and s.get("status") != "stopped"
        )
        if clean_session not in active:
            raise CapabilityValidationError(
                code="session_not_found",
                message=f"active Colab session {clean_session!r} does not exist",
                invalid_field="session",
                requested=clean_session,
                allowed=active,
                hint=(
                    f"Active sessions: {', '.join(active)}. Allocate one first with fornax_wait_gpu."
                    if active
                    else "No active Colab sessions exist. Allocate one first with fornax_wait_gpu."
                ),
            )
    return clean_session


def launch_detached_job(
    client: ColabClient,
    store: FornaxStore,
    session_name: str,
    name: str,
    command: str,
    progress_path: str = "",
    log_path: str = "",
    proc_pattern: str = "",
    done_marker: str = "",
    auto_stop: bool = False,
) -> dict:
    """Launch a detached shell command inside a verified active Colab VM with safe quoting and per-job markers."""
    clean_session = verify_active_session(client, session_name)
    if not isinstance(name, str) or not name.strip():
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message="job name must be a non-empty string",
            invalid_field="name",
            requested=name,
            allowed="non-empty string",
            hint="Provide a short descriptive job name such as 'train-lora'.",
        )
    if not isinstance(command, str) or not command.strip():
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message="command must be a non-empty string",
            invalid_field="command",
            requested=command,
            allowed="non-empty shell command string",
            hint="Provide the shell command to run inside the Colab VM.",
        )
    clean_pattern = validate_proc_pattern(proc_pattern)
    job_id = f"job-{uuid.uuid4().hex[:10]}"
    safe_slug = SAFE_SLUG_RE.sub("_", name).strip("_") or job_id
    log_target = log_path or f"/content/{safe_slug}.log"
    done_tag = done_marker or f"__FORNAX_DONE__:{job_id}"
    start_tag = f"__FORNAX_START__:{job_id}"
    fail_prefix = f"__FORNAX_FAILED__:{job_id}:"

    q_log = shlex.quote(log_target)
    q_start = shlex.quote(start_tag)
    q_done = shlex.quote(done_tag)
    q_fail = shlex.quote(fail_prefix)
    script_body = (
        f"printf '%s\\n' {q_start} >> {q_log}\n"
        f"{{\n{command}\n}} >> {q_log} 2>&1\n"
        "rc=$?\n"
        "if [ \"$rc\" -eq 0 ]; then\n"
        f"  printf '%s\\n' {q_done} >> {q_log}\n"
        "else\n"
        f"  printf '%s%s\\n' {q_fail} \"$rc\" >> {q_log}\n"
        "fi\n"
    )
    launcher = (
        "import json, subprocess\n"
        f"script = {script_body!r}\n"
        "proc = subprocess.Popen(['bash', '-lc', script], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)\n"
        f"print('__FORNAX_LAUNCH__' + json.dumps({{'pid': proc.pid, 'log_path': {log_target!r}}}))\n"
    )
    res = client.exec_python(clean_session, launcher, timeout=45)
    if not res.ok:
        raise RuntimeError(f"failed to launch detached job on {clean_session}: {res.combined[:400]}")
    launcher_pid = _parse_launcher_pid(res.stdout)
    job = store.create_job(
        name=name.strip(),
        session_name=clean_session,
        command=command,
        progress_path=progress_path,
        log_path=log_target,
        proc_pattern=clean_pattern,
        done_marker=done_tag,
        auto_stop=auto_stop,
        job_id=job_id,
        launcher_pid=launcher_pid,
    )
    return {"launched": True, "job": job, "output": res.stdout[:300]}


def _parse_launcher_pid(stdout: str) -> int | None:
    for line in reversed((stdout or "").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        raw = stripped.split("__FORNAX_LAUNCH__", 1)[1].strip() if "__FORNAX_LAUNCH__" in stripped else stripped
        if not raw.startswith("{"):
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("pid"), int) and not isinstance(payload.get("pid"), bool):
            if payload["pid"] > 0:
                return payload["pid"]
    return None


def poll_cluster_once(client: ColabClient, store: FornaxStore) -> dict:
    """Poll Colab usage, active sessions, GPU/CPU telemetry, and per-job progress."""
    usage = client.usage()
    if usage.get("ok"):
        store.record_usage(usage)

    sess_res = client.list_sessions()
    sessions_ok = bool(sess_res.get("ok"))
    live_sessions = sess_res.get("sessions", []) if sessions_ok else []
    live_names = {s["name"] for s in live_sessions}

    active_jobs = store.list_jobs(status="running")
    jobs_by_session: dict[str, list[dict]] = {}
    for j in active_jobs:
        jobs_by_session.setdefault(j["session_name"], []).append(j)

    probes: dict[str, dict] = {}
    if sessions_ok:
        for s in live_sessions:
            sname = s["name"]
            sjobs = jobs_by_session.get(sname) or []
            script = build_vm_probe_script(jobs=sjobs)
            try:
                res = client.exec_python(sname, script, timeout=40)
            except CapabilityValidationError:
                continue
            if res.ok:
                parsed = parse_vm_probe_output(res.stdout)
                if parsed:
                    probes[sname] = parsed
        store.upsert_sessions(live_sessions, probes)

        for j in active_jobs:
            sname = j["session_name"]
            session_probe = probes.get(sname) or {}
            job_probe = (session_probe.get("jobs") or {}).get(j["job_id"])
            store.update_job_from_probe(j["job_id"], job_probe, session_alive=(sname in live_names))

    auto_stopped: list[str] = []
    if sessions_ok:
        still_running_sessions = {j["session_name"] for j in store.list_jobs(status="running")}
        for sname in store.list_stop_pending_sessions():
            if sname in still_running_sessions:
                continue
            if sname not in live_names:
                store.set_stop_pending(sname, False)
                continue
            stop_res = client.stop_session(sname)
            if stop_res.get("ok"):
                store.set_stop_pending(sname, False)
                auto_stopped.append(sname)

    return {
        "usage_ok": usage.get("ok"),
        "sessions_ok": sessions_ok,
        "balance_cu": usage.get("balance_cu"),
        "active_sessions": len(live_sessions),
        "probed_sessions": len(probes),
        "active_jobs": len(active_jobs),
        "auto_stopped": auto_stopped,
    }
