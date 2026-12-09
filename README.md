# Fornax

Agent-first Google Colab runtime orchestrator, GPU availability waiter, training progress monitor, Prometheus/Grafana exporter, and MCP server.

Fornax sits on top of the official `colab` CLI (`google-colab-cli`) and removes the friction AI coding agents hit when running real workloads on Google Colab: scarce GPU queues, silent idle-reaper kills, leaked runtime proxy tokens, blind log polling, and disconnected dashboards.

> **Disclaimer:** Fornax is an independent open-source project under the MIT License. It is not affiliated with, sponsored by, or endorsed by Google LLC. "Google Colab" is a trademark of Google LLC.

## Key Capabilities

- **Pre-flight capability guard (`fornax capabilities`, `fornax_capabilities`):** Validates accelerators, machine-shape flags, session names, active session existence, and MCP tool parameters before calling Colab. Blocks incompatible flags such as `--high-mem` on single-shape tiers (`G4`, `H100`, `L4`, `v5e1`, `v6e1`) so agents never misread HTTP 400 flag errors as account-level GPU unavailability.
- **GPU availability waiter & capacity analytics (`fornax wait`, `fornax capacity`):** Wait for scarce tiers (`H100`, `G4`, `A100`, `L4`, `T4`, `v5e1`, `v6e1`, `CPU`) with ordered fallback and jittered backoff. Every allocation attempt is recorded in SQLite so Fornax reports tier busyness (`low`/`moderate`/`high`), success ratio, average wait time, and congestion by UTC hour.
- **Live VM hardware telemetry (`fornax sessions`, `fornax-daemon`):** Polls active Colab VMs via bounded remote probes (`nvidia-smi` GPU %, VRAM used/total, temperature, power draw, CPU load, RAM, free disk, top ML processes) while acting as a natural keepalive heartbeat.
- **Detached job launcher & training progress monitor (`fornax launch`, `fornax status`):** Launches detached workloads cleanly (`setsid`), parses both structured `progress.jsonl` and standard HuggingFace/PyTorch/tqdm logs (`step`, `total_steps`, `progress_pct`, `epoch`, `loss`, `eval_loss`, `lr`, `eta_sec`), flags `CUDA OOM` and `NaN` immediately, and can auto-stop the VM on completion (`--auto-stop`) so idle GPUs stop burning compute units.
- **Automatic proxy token scrubbing:** Every stdout/stderr stream from `colab` passes through token redaction (`token=[REDACTED]`) before logging, storing, or returning to agents and dashboards.
- **External dashboard integration:**
  - **Grafana / Prometheus:** native `/metrics` endpoint + ready-to-import [deploy/grafana-dashboard.json](deploy/grafana-dashboard.json).
  - **Custom dashboards:** clean JSON REST API (`/api/overview`, `/api/sessions`, `/api/jobs`, `/api/jobs/{id}/logs`, `/api/capacity`, `POST /api/poll`) + Server-Sent Events (`/api/events`) with optional `FORNAX_TOKEN` Bearer auth.
- **9 MCP tools (`fornax-mcp`):** `fornax_capabilities`, `fornax_overview`, `fornax_usage`, `fornax_sessions`, `fornax_wait_gpu`, `fornax_launch_job`, `fornax_job_status`, `fornax_stop_session`, `fornax_capacity`.
- **Self-updater (`fornax update`):** Safe GitHub Releases check and clean git/pip upgrade.

## Quick Start

Requires Python 3.11+ and an authenticated `colab` CLI (`colab usage` working).

```bash
git clone https://github.com/Deikus-LXXVII/fornax.git
cd fornax
./install.sh
```

Wait for a GPU with automatic fallback:

```bash
fornax wait -s train-qwen --gpu G4 --fallback A100,L4 --max-wait 1800
```

Launch a detached training job with auto-stop on completion:

```bash
fornax launch -s train-qwen --name qwen-sft \
  --command "python train.py --out /content/out" \
  --progress-path /content/out/progress.jsonl \
  --auto-stop
```

Start the dashboard/telemetry daemon (`127.0.0.1:8765`):

```bash
fornax serve
```

## Connecting Dashboards

### Grafana + Prometheus

Add a scrape target in `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: fornax
    scrape_interval: 30s
    static_configs:
      - targets: ["127.0.0.1:8765"]
```

Import [deploy/grafana-dashboard.json](deploy/grafana-dashboard.json) into Grafana.

### Custom Web Panels

Proxy `/api/fornax/*` to `http://127.0.0.1:8765` (with `Authorization: Bearer $FORNAX_TOKEN` if `FORNAX_TOKEN` is set):

- `GET /health` — daemon status and last poll timestamp
- `GET /api/capabilities` — supported accelerators, VRAM, and valid flag combinations probed from the installed `colab` CLI
- `GET /api/overview` — compute-unit balance, active sessions, jobs, and 7-day GPU capacity summary
- `GET /api/sessions?active_only=1` — live GPU %, VRAM, temperature, power, CPU, RAM per VM
- `GET /api/jobs` — tracked jobs with progress %, step, loss, alerts, and status
- `GET /api/jobs/{job_id}/logs` — scrubbed tail logs and alerts
- `GET /api/capacity?hours=168` — allocation success ratio, busyness, and wait times per tier and UTC hour
- `GET /api/events` — Server-Sent Events (`event: overview`)
- `POST /api/poll` — trigger an immediate refresh

Non-loopback binds refuse to start without `FORNAX_TOKEN` (unless `FORNAX_ALLOW_UNAUTH_REMOTE=1` is set).

## Agent Integration (MCP)

Print ready-to-paste MCP config:

```bash
fornax setup-mcp --client generic   # or --client claude | --client codex
```

See [AGENT_SETUP.md](AGENT_SETUP.md) for the deterministic agent onboarding checklist.

## License

MIT — see [LICENSE](LICENSE).
