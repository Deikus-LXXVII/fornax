"""Unified Fornax CLI for humans, agents, and external dashboards."""

import argparse
import json
import shutil
import sys

from fornax import __version__, updater
from fornax.capabilities import CapabilityValidationError, validate_existing_session_arg
from fornax.colab_client import ColabClient
from fornax.config import DEFAULT_API_URL, FornaxConfig
from fornax.daemon import build_overview, run_daemon
from fornax.jobs import FornaxStore, launch_detached_job, poll_cluster_once
from fornax.metrics import render_prometheus_metrics
from fornax.waiter import wait_for_runtime


def cmd_doctor(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    colab_exists = bool(shutil.which(cfg.colab_bin) or (cfg.colab_bin != "colab"))
    usage = client.usage() if colab_exists else {"ok": False, "error": "colab CLI not found"}
    caps = client.capabilities().to_dict() if colab_exists else None
    print(
        json.dumps(
            {
                "version": __version__,
                "python": sys.version.split()[0],
                "data_dir": str(cfg.data_dir),
                "colab_bin": cfg.colab_bin,
                "colab_ready": bool(usage.get("ok")),
                "balance_cu": usage.get("balance_cu"),
                "capabilities": caps,
                "error": usage.get("error"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_capabilities(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    print(json.dumps(client.capabilities().to_dict(), ensure_ascii=False, indent=2))


def cmd_setup_mcp(args):
    exe = shutil.which("fornax-mcp")
    entry = {"command": exe, "args": []} if exe else {"command": sys.executable, "args": ["-m", "fornax.mcp_server"]}
    if args.client == "codex" and not args.json:
        print(f'[mcp_servers.fornax]\ncommand = "{entry["command"]}"\nargs = {json.dumps(entry["args"])}\n', end="")
    else:
        print(json.dumps({"mcpServers": {"fornax": entry}}, ensure_ascii=False, indent=2))


def cmd_usage(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    store = FornaxStore(cfg.db_path)
    try:
        res = client.usage()
        if res.get("ok"):
            store.record_usage(res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        store.close()


def cmd_sessions(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    store = FornaxStore(cfg.db_path)
    try:
        if not args.cached:
            poll_cluster_once(client, store)
        print(json.dumps({"sessions": store.list_sessions(active_only=not args.all)}, ensure_ascii=False, indent=2))
    finally:
        store.close()


def cmd_wait(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    store = FornaxStore(cfg.db_path)
    if args.fallback is None:
        default_fb = "A100,T4" if args.high_mem else "A100,L4,T4"
        raw_fb = default_fb
    else:
        raw_fb = args.fallback
    tiers = [args.gpu] + [t.strip() for t in raw_fb.split(",") if t.strip()]
    try:
        res = wait_for_runtime(
            client,
            store,
            session_name=args.session,
            tiers=tiers,
            high_mem=args.high_mem,
            max_wait_sec=args.max_wait,
            poll_interval_sec=args.interval,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res.get("allocated") else 1)
    finally:
        store.close()


def cmd_launch(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    store = FornaxStore(cfg.db_path)
    try:
        res = launch_detached_job(
            client,
            store,
            session_name=args.session,
            name=args.name,
            command=args.command,
            progress_path=args.progress_path,
            log_path=args.log_path,
            proc_pattern=args.proc_pattern,
            auto_stop=args.auto_stop,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        store.close()


def cmd_status(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    store = FornaxStore(cfg.db_path)
    try:
        if args.refresh:
            poll_cluster_once(client, store)
        if args.prometheus:
            print(render_prometheus_metrics(store), end="")
        else:
            print(json.dumps(build_overview(store), ensure_ascii=False, indent=2))
    finally:
        store.close()


def cmd_capacity(args):
    cfg = FornaxConfig()
    store = FornaxStore(cfg.db_path)
    try:
        print(json.dumps(store.capacity_summary(hours=args.hours), ensure_ascii=False, indent=2))
    finally:
        store.close()


def cmd_stop(args):
    cfg = FornaxConfig()
    client = ColabClient(cfg.colab_bin)
    clean_session = validate_existing_session_arg(args.session)
    res = client.stop_session(clean_session)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("ok") else 1)


def cmd_serve(args):
    cfg = FornaxConfig(bind_host=args.host, bind_port=args.port, poll_interval_sec=args.interval)
    run_daemon(cfg)


def cmd_mcp(args):
    from fornax.mcp_server import main as run_mcp

    run_mcp()


def cmd_update(args):
    if args.yes and not args.check:
        print(json.dumps(updater.apply_update(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(updater.check_for_update(), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(prog="fornax")
    parser.add_argument("--version", action="version", version=f"fornax {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check colab CLI readiness and compute-unit balance").set_defaults(fn=cmd_doctor)
    sub.add_parser("capabilities", help="show supported Colab accelerators, VRAM, and valid flag rules").set_defaults(fn=cmd_capabilities)

    p_mcp_cfg = sub.add_parser("setup-mcp", help="print MCP config for coding agents")
    p_mcp_cfg.add_argument("--client", choices=("generic", "claude", "codex"), default="generic")
    p_mcp_cfg.add_argument("--json", action="store_true")
    p_mcp_cfg.set_defaults(fn=cmd_setup_mcp)

    sub.add_parser("usage", help="fetch live Colab compute-unit balance and rates").set_defaults(fn=cmd_usage)

    p_sess = sub.add_parser("sessions", help="list active Colab sessions and live hardware telemetry")
    p_sess.add_argument("--cached", action="store_true")
    p_sess.add_argument("--all", action="store_true")
    p_sess.set_defaults(fn=cmd_sessions)

    p_wait = sub.add_parser("wait", help="wait for a Colab GPU/TPU runtime with ordered fallback")
    p_wait.add_argument("-s", "--session", required=True)
    p_wait.add_argument("--gpu", default="G4", help="primary accelerator tier (H100/G4/A100/L4/T4/CPU/v5e1/v6e1)")
    p_wait.add_argument("--fallback", default=None, help="comma-separated fallback tiers (defaults to A100,T4 with --high-mem, else A100,L4,T4)")
    p_wait.add_argument("--high-mem", action="store_true")
    p_wait.add_argument("--max-wait", type=int, default=1800)
    p_wait.add_argument("--interval", type=int, default=45)
    p_wait.set_defaults(fn=cmd_wait)

    p_launch = sub.add_parser("launch", help="launch a detached job on a Colab session and track progress")
    p_launch.add_argument("-s", "--session", required=True)
    p_launch.add_argument("--name", required=True)
    p_launch.add_argument("--command", required=True)
    p_launch.add_argument("--progress-path", default="")
    p_launch.add_argument("--log-path", default="")
    p_launch.add_argument("--proc-pattern", default="")
    p_launch.add_argument("--auto-stop", action="store_true")
    p_launch.set_defaults(fn=cmd_launch)

    p_stat = sub.add_parser("status", help="print full cluster overview (JSON or Prometheus metrics)")
    p_stat.add_argument("--refresh", action="store_true")
    p_stat.add_argument("--prometheus", action="store_true")
    p_stat.set_defaults(fn=cmd_status)

    p_cap = sub.add_parser("capacity", help="analyze GPU tier availability and busyness history")
    p_cap.add_argument("--hours", type=int, default=168)
    p_cap.set_defaults(fn=cmd_capacity)

    p_stop = sub.add_parser("stop", help="stop an active Colab session")
    p_stop.add_argument("-s", "--session", required=True)
    p_stop.set_defaults(fn=cmd_stop)

    p_srv = sub.add_parser("serve", help="run background monitor + HTTP/SSE/Prometheus dashboard API")
    p_srv.add_argument("--host", default=FornaxConfig().bind_host)
    p_srv.add_argument("--port", type=int, default=FornaxConfig().bind_port)
    p_srv.add_argument("--interval", type=int, default=FornaxConfig().poll_interval_sec)
    p_srv.set_defaults(fn=cmd_serve)

    sub.add_parser("mcp", help="start stdio MCP server").set_defaults(fn=cmd_mcp)

    p_upd = sub.add_parser("update", help="check or apply GitHub Release updates")
    p_upd.add_argument("--check", action="store_true")
    p_upd.add_argument("--yes", action="store_true")
    p_upd.set_defaults(fn=cmd_update)

    args = parser.parse_args()
    try:
        args.fn(args)
    except CapabilityValidationError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
