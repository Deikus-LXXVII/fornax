"""Stdio MCP server exposing Google Colab orchestration, GPU waiting, and live monitoring to agents."""

import json
import sys

from fornax import __version__
from fornax.colab_client import ColabClient
from fornax.config import FornaxConfig
from fornax.daemon import build_overview
from fornax.jobs import FornaxStore, launch_detached_job, poll_cluster_once
from fornax.waiter import wait_for_runtime

SERVER_INFO = {"name": "fornax", "version": __version__}
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "fornax_overview",
        "description": "Return current Colab compute-unit balance, active VM telemetry, running jobs, and 7-day GPU capacity summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": False, "description": "Poll live Colab VMs before returning"},
            },
        },
    },
    {
        "name": "fornax_usage",
        "description": "Check live Google Colab compute-unit balance, active assignments, and hourly rates.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "fornax_sessions",
        "description": "List active Google Colab sessions with latest GPU utilization, VRAM, temperature, and CPU/RAM stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "fornax_wait_gpu",
        "description": "Allocate a Colab runtime, waiting with fallback tiers if scarce GPUs (H100/G4/A100) are busy.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Unique session name"},
                "tiers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered accelerator preference, e.g. ['G4', 'A100', 'L4']",
                },
                "high_mem": {"type": "boolean", "default": False},
                "max_wait_sec": {"type": "integer", "default": 900, "minimum": 10, "maximum": 14400},
                "poll_interval_sec": {"type": "integer", "default": 45, "minimum": 10, "maximum": 300},
            },
            "required": ["session", "tiers"],
        },
    },
    {
        "name": "fornax_launch_job",
        "description": "Launch a detached training or inference command on a Colab session and register progress monitoring.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string"},
                "name": {"type": "string"},
                "command": {"type": "string"},
                "progress_path": {"type": "string", "default": ""},
                "log_path": {"type": "string", "default": ""},
                "proc_pattern": {"type": "string", "default": ""},
                "auto_stop": {"type": "boolean", "default": False},
            },
            "required": ["session", "name", "command"],
        },
    },
    {
        "name": "fornax_job_status",
        "description": "Inspect tracked job status, training progress %, step, loss, alerts (OOM/NaN), and scrubbed tail logs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "default": ""},
                "refresh": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "fornax_stop_session",
        "description": "Stop an active Google Colab session to stop compute-unit billing.",
        "inputSchema": {
            "type": "object",
            "properties": {"session": {"type": "string"}},
            "required": ["session"],
        },
    },
    {
        "name": "fornax_capacity",
        "description": "Analyze Google Colab GPU/TPU availability, busyness level, and average wait times by tier and UTC hour.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hours": {"type": "integer", "default": 168, "minimum": 1, "maximum": 2160},
            },
        },
    },
]


def call_tool(name: str, arguments: dict, cfg: FornaxConfig | None = None, client: ColabClient | None = None, store: FornaxStore | None = None) -> dict:
    cfg = cfg or FornaxConfig()
    client = client or ColabClient(cfg.colab_bin)
    owned_store = store is None
    st = store or FornaxStore(cfg.db_path)
    try:
        if name == "fornax_overview":
            if arguments.get("refresh"):
                poll_cluster_once(client, st)
            data = build_overview(st)
        elif name == "fornax_usage":
            data = client.usage()
            if data.get("ok"):
                st.record_usage(data)
        elif name == "fornax_sessions":
            if arguments.get("refresh", True):
                poll_cluster_once(client, st)
            data = {"sessions": st.list_sessions(active_only=True)}
        elif name == "fornax_wait_gpu":
            max_wait = max(10, min(int(arguments.get("max_wait_sec", 900)), 14400))
            poll_int = max(10, min(int(arguments.get("poll_interval_sec", 45)), 300))
            data = wait_for_runtime(
                client,
                st,
                session_name=str(arguments["session"]),
                tiers=list(arguments["tiers"]),
                high_mem=bool(arguments.get("high_mem", False)),
                max_wait_sec=max_wait,
                poll_interval_sec=poll_int,
            )
        elif name == "fornax_launch_job":
            data = launch_detached_job(
                client,
                st,
                session_name=str(arguments["session"]),
                name=str(arguments["name"]),
                command=str(arguments["command"]),
                progress_path=str(arguments.get("progress_path") or ""),
                log_path=str(arguments.get("log_path") or ""),
                proc_pattern=str(arguments.get("proc_pattern") or ""),
                auto_stop=bool(arguments.get("auto_stop", False)),
            )
        elif name == "fornax_job_status":
            if arguments.get("refresh", True):
                poll_cluster_once(client, st)
            jid = str(arguments.get("job_id") or "").strip()
            data = st.get_job(jid) if jid else {"jobs": st.list_jobs()}
        elif name == "fornax_stop_session":
            data = client.stop_session(str(arguments["session"]))
        elif name == "fornax_capacity":
            data = st.capacity_summary(hours=int(arguments.get("hours", 168)))
        else:
            raise ValueError(f"unknown tool: {name}")
        return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]}
    finally:
        if owned_store:
            st.close()


def handle_request(msg, cfg: FornaxConfig | None = None, client: ColabClient | None = None, store: FornaxStore | None = None) -> dict | None:
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "initialize":
        req_ver = (msg.get("params") or {}).get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": req_ver,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            result = call_tool(params.get("name", ""), params.get("arguments") or {}, cfg=cfg, client=client, store=store)
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
    if msg_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        response = handle_request(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
