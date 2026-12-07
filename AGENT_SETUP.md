# Fornax Agent Setup Playbook

Deterministic onboarding steps for AI coding agents. All commands output JSON.

## 1. Install and Verify

```bash
./install.sh
fornax doctor
```

Confirm `"colab_ready": true` and a live `"balance_cu"` value. If false, ask the user to authenticate `colab` interactively in their browser (`colab usage`).

## 2. Register MCP Server

```bash
fornax setup-mcp --client generic
# or: fornax setup-mcp --client claude | --client codex
```

Verify stdio MCP handshake:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | fornax-mcp
```

Expected: 8 tools (`fornax_overview`, `fornax_usage`, `fornax_sessions`, `fornax_wait_gpu`, `fornax_launch_job`, `fornax_job_status`, `fornax_stop_session`, `fornax_capacity`).

## 3. Recommended Agent Workflow

1. Call `fornax_usage` and `fornax_capacity` before choosing an accelerator tier.
2. Call `fornax_wait_gpu` with an ordered fallback list (`["G4", "A100", "L4"]`) instead of manual retry loops.
3. Call `fornax_launch_job` with `auto_stop: true` so completed or failed runs release the GPU automatically.
4. Poll progress via `fornax_job_status` or let `fornax serve` stream telemetry to Grafana or your custom dashboard.
5. Call `fornax_stop_session` if cancelling early.
