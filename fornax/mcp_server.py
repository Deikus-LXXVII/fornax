"""Stdio MCP server exposing Google Colab orchestration, GPU waiting, and live monitoring to agents."""

import copy
import json
import sys

from fornax import __version__
from fornax.capabilities import (
    CANONICAL_ACCELERATOR_LIST,
    CapabilityValidationError,
    validate_existing_session_arg,
    validate_tool_arguments,
)
from fornax.colab_client import ColabClient
from fornax.config import FornaxConfig
from fornax.daemon import build_overview
from fornax.jobs import FornaxStore, launch_detached_job, poll_cluster_once
from fornax.waiter import wait_for_runtime

SERVER_INFO = {"name": "fornax", "version": __version__}
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "fornax_capabilities",
        "description": (
            "Return supported Google Colab accelerators, VRAM, valid CLI flags (which tiers support high_mem vs single-shape tiers like G4/H100/L4), "
            "and strict tool parameter rules. Call before requesting unfamiliar hardware."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "fornax_overview",
        "description": "Return current Colab compute-unit balance, active VM telemetry, running jobs, and 7-day GPU capacity summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": False, "description": "Poll live Colab VMs before returning"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "fornax_usage",
        "description": "Check live Google Colab compute-unit balance, active assignments, and hourly rates.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "fornax_sessions",
        "description": "List active Google Colab sessions with latest GPU utilization, VRAM, temperature, and CPU/RAM stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "fornax_wait_gpu",
        "description": (
            "Allocate a Colab runtime, waiting with fallback tiers if scarce GPUs are busy. "
            "Validates accelerators and flags before calling Colab: high_mem=true is ONLY valid for CPU, T4, and A100 "
            "(G4, H100, L4, v5e1, and v6e1 use a single fixed shape and reject --high-mem)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "minLength": 1, "description": "Unique alphanumeric session name"},
                "tiers": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "enum": list(CANONICAL_ACCELERATOR_LIST)},
                    "description": "Ordered supported accelerator preference, e.g. ['G4', 'A100', 'L4']",
                },
                "high_mem": {
                    "type": "boolean",
                    "default": False,
                    "description": "Request High-RAM machine shape (valid ONLY for CPU, T4, A100; rejected for G4, H100, L4, v5e1, v6e1).",
                },
                "max_wait_sec": {"type": "integer", "default": 900, "minimum": 10, "maximum": 14400},
                "poll_interval_sec": {"type": "integer", "default": 45, "minimum": 10, "maximum": 300},
            },
            "required": ["session", "tiers"],
            "additionalProperties": False,
        },
    },
    {
        "name": "fornax_launch_job",
        "description": "Launch a detached training or inference command on an existing active Colab session and register progress monitoring.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "minLength": 1},
                "name": {"type": "string", "minLength": 1},
                "command": {"type": "string", "minLength": 1},
                "progress_path": {"type": "string", "default": ""},
                "log_path": {"type": "string", "default": ""},
                "proc_pattern": {
                    "type": "string",
                    "default": "",
                    "description": "Optional Python regex (e.g. 'train\\.py|run\\.sh') to match detached processes. Leave empty to track the launched job's PID/PGID automatically.",
                },
                "auto_stop": {"type": "boolean", "default": False},
            },
            "required": ["session", "name", "command"],
            "additionalProperties": False,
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
            "additionalProperties": False,
        },
    },
    {
        "name": "fornax_stop_session",
        "description": "Stop an active Google Colab session to stop compute-unit billing.",
        "inputSchema": {
            "type": "object",
            "properties": {"session": {"type": "string", "minLength": 1}},
            "required": ["session"],
            "additionalProperties": False,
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
            "additionalProperties": False,
        },
    },
]

TOOL_BY_NAME: dict[str, dict] = {tool["name"]: tool for tool in TOOLS}


def call_tool(name: str, arguments: dict, cfg: FornaxConfig | None = None, client: ColabClient | None = None, store: FornaxStore | None = None) -> dict:
    tool_schema = TOOL_BY_NAME.get(name)
    if tool_schema is None:
        raise CapabilityValidationError(
            code="unknown_tool",
            message=f"unknown tool: {name!r}",
            invalid_field="name",
            requested=name,
            allowed=sorted(TOOL_BY_NAME.keys()),
            hint=f"Call one of the supported tools: {', '.join(sorted(TOOL_BY_NAME.keys()))}.",
        )
    args = validate_tool_arguments(tool_schema, arguments)

    cfg = cfg or FornaxConfig()
    client = client or ColabClient(cfg.colab_bin)
    owned_store = store is None
    st = store or FornaxStore(cfg.db_path)
    try:
        if name == "fornax_capabilities":
            caps = client.capabilities() if hasattr(client, "capabilities") else ColabClient(cfg.colab_bin).capabilities()
            data = caps.to_dict()
        elif name == "fornax_overview":
            if args.get("refresh"):
                poll_cluster_once(client, st)
            data = build_overview(st)
        elif name == "fornax_usage":
            data = client.usage()
            if data.get("ok"):
                st.record_usage(data)
        elif name == "fornax_sessions":
            if args.get("refresh", True):
                poll_cluster_once(client, st)
            data = {"sessions": st.list_sessions(active_only=True)}
        elif name == "fornax_wait_gpu":
            max_wait = args.get("max_wait_sec", 900)
            poll_int = args.get("poll_interval_sec", 45)
            data = wait_for_runtime(
                client,
                st,
                session_name=args["session"],
                tiers=list(args["tiers"]),
                high_mem=args.get("high_mem", False),
                max_wait_sec=max_wait,
                poll_interval_sec=poll_int,
            )
        elif name == "fornax_launch_job":
            data = launch_detached_job(
                client,
                st,
                session_name=args["session"],
                name=args["name"],
                command=args["command"],
                progress_path=args.get("progress_path") or "",
                log_path=args.get("log_path") or "",
                proc_pattern=args.get("proc_pattern") or "",
                auto_stop=args.get("auto_stop", False),
            )
        elif name == "fornax_job_status":
            if args.get("refresh", True):
                poll_cluster_once(client, st)
            jid = (args.get("job_id") or "").strip()
            data = st.get_job(jid) if jid else {"jobs": st.list_jobs()}
        elif name == "fornax_stop_session":
            clean_session = validate_existing_session_arg(args["session"])
            data = client.stop_session(clean_session)
        elif name == "fornax_capacity":
            data = st.capacity_summary(hours=args.get("hours", 168))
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
        tools = copy.deepcopy(TOOLS)
        active_client = client or ColabClient((cfg or FornaxConfig()).colab_bin)
        if hasattr(active_client, "capabilities"):
            supported = active_client.capabilities().ordered_supported_names()
            for tool in tools:
                if tool["name"] == "fornax_wait_gpu":
                    tool["inputSchema"]["properties"]["tiers"]["items"]["enum"] = supported
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": tools}}
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            raw_args = params.get("arguments")
            result = call_tool(
                params.get("name", ""),
                {} if raw_args is None else raw_args,
                cfg=cfg,
                client=client,
                store=store,
            )
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except CapabilityValidationError as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(exc.to_dict(), ensure_ascii=False, indent=2)}],
                    "isError": True,
                },
            }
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
