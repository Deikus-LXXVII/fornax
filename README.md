# Fornax

Agent-first Google Colab runtime orchestrator, GPU availability waiter, training watchdog, Prometheus/Grafana exporter, and MCP server. One static Rust binary.

Fornax sits on top of the official `colab` CLI (`google-colab-cli`) and removes the friction AI coding agents hit when running real workloads on Google Colab: scarce GPU queues, forgotten VMs that keep burning compute units, leaked runtime proxy tokens, blind log polling, wasted GPU headroom, and disconnected dashboards.

> **Disclaimer:** Fornax is an independent open-source project under the MIT License. It is not affiliated with, sponsored by, or endorsed by Google LLC. "Google Colab" is a trademark of Google LLC.

## Install

Requires an authenticated `colab` CLI (`colab usage` working) and Rust 1.82 or newer to build.

```bash
git clone https://github.com/Deikus-LXXVII/fornax.git
cd fornax
./install.sh
```

`install.sh` builds with `cargo build --release`, installs `~/.local/bin/fornax`, and symlinks `fornax-mcp` and `fornax-daemon` to it. The binary behaves according to the name it is invoked by:

| Name | Role |
| --- | --- |
| `fornax` | CLI: `capabilities`, `overview`, `usage`, `sessions`, `wait`, `launch`, `status`, `capacity`, `stop`, `serve`, `mcp`, `update`, `doctor`, `setup-mcp`, `--version` |
| `fornax-mcp` | stdio MCP server (thin client of the daemon) |
| `fornax-daemon` | background poller plus HTTP/SSE/Prometheus server and Unix socket |

Prebuilt `macos-aarch64` and `linux-x86_64` binaries are attached to each GitHub Release. `fornax update --yes` verifies the SHA-256 digest before replacing the binary.

## What it does

- **Capability guard.** Validates accelerators, `--high-mem` use, session names, regex patterns, and every MCP parameter before calling Colab. `high_mem=true` is valid only for `CPU`, `T4`, `A100`.
- **GPU waiter and queue.** Ordered fallback with jittered backoff. `async_wait=true` queues up to 12 hours in the daemon and notifies you with a `gpu_allocated` webhook. Capacity history gives busyness, wait times, and the best UTC window per tier.
- **Two-step allocation.** `fornax_wait_gpu` first returns a single-use `confirm_token`, hardware specs, and a checklist. The second call must repeat the same parameters with the token and a structured `preflight` (micro-batch, grad accumulation, expected VRAM, gradient checkpointing, precision, why not a smaller tier; or CPU workers and workload for CPU). Underusing an 80 to 96 GB GPU returns warnings and needs `acknowledge_underuse`. The `fornax wait` CLI is not gated.
- **Always-finite auto-stop.** `auto_stop` VMs stop 2 minutes after a job ends, 7 minutes when the T3 Code webhook was delivered. `extend_auto_stop_sec` (60 to 1800) moves the deadline to `now + N`; there is no cancel. A server-side dead-man's switch releases an exited job's VM if your machine goes offline.
- **Watchdogs.** Idle detection, divergence detection (NaN, loss spike, plateau), and an advisory GPU efficiency advisor (`low_gpu_utilization`, `low_vram_underuse`, with `efficiency_hint` and concrete tuning steps). Only idle detection can stop a VM, and only for `auto_stop` jobs.
- **Crash diagnosis and archive.** Failed jobs get a `diagnosis` (`cuda_oom`, `host_ram_oom`, `nan_gradient`, `missing_module`, `drive_mount_lost`, `disk_full`, `timeout`, `syntax_error`). Every finished job appends one scrubbed line to `$FORNAX_DATA_DIR/experiments/YYYY-MM.jsonl`.
- **Token scrubbing.** All `colab` output is redacted before it is stored, logged, or returned.
- **Compact MCP.** Nine tools, a static `tools/list`, and a default `fornax_overview` under 1.5 KB.

## Usage

```bash
fornax wait -s train-qwen --gpu G4 --fallback A100,L4 --max-wait 1800
fornax launch -s train-qwen --name qwen-sft \
  --command "python train.py --out /content/out" \
  --progress-path /content/out/progress.jsonl --auto-stop
fornax overview
fornax serve
```

## Daemon

`fornax-daemon` polls adaptively (5 s with a running job, 15 s with a pending stop or queued wait, 60 s with an idle VM, 300 s with nothing active; `colab usage` at most every 120 s), serves HTTP on `FORNAX_HOST:FORNAX_PORT` (default `127.0.0.1:8765`), and listens on `$FORNAX_DATA_DIR/daemon.sock` (`0600`). Its log, `$FORNAX_DATA_DIR/daemon.log`, rotates at 5 MB to `daemon.log.1`.

| Variable | Purpose |
| --- | --- |
| `FORNAX_DATA_DIR` | State directory (default `~/.local/share/fornax`) |
| `FORNAX_HOST`, `FORNAX_PORT` | Bind address (comma-separated hosts allowed) |
| `FORNAX_TOKEN` or `FORNAX_USE_KEYCHAIN=1` | Bearer token (Keychain service `fornax-token`); non-loopback binds refuse to start without one unless `FORNAX_ALLOW_UNAUTH_REMOTE=1` |
| `FORNAX_WEBHOOK_URL` | Local webhook URL; falls back to Keychain service `fornax-webhook`. Never stored, logged, or sent to a VM |
| `FORNAX_DEADMAN_SEC` | In-VM dead-man's switch heartbeat limit (default 2700, minimum 300) |
| `FORNAX_COLAB_BIN` | Path to the `colab` CLI |

### Webhook events

`job_completed`, `job_failed`, `idle_job_detected`, `training_diverged`, `low_gpu_utilization`, `low_vram_underuse`, `auto_stop_warning`, `gpu_allocated`, `gpu_wait_timed_out`, `gpu_wait_failed`. Each is a compact JSON `POST` (5 s timeout, one retry) with `event`, `job_id` or `wait_id`, `session`, `status`, `accelerator`, `auto_stop_in_sec`, `alerts`, `diagnosis`, `last_line`.

### HTTP API

`GET /health`, `/metrics`, `/api/overview`, `/api/capabilities`, `/api/sessions?active_only=1`, `/api/jobs?status=`, `/api/jobs/{id}/logs`, `/api/queue`, `/api/capacity?hours=168`, `/api/events` (SSE), and `POST /api/poll`. Send `Authorization: Bearer $FORNAX_TOKEN` when a token is set. Tool calls (`/mcp/call`) exist only on the Unix socket.

### Grafana and Prometheus

```yaml
scrape_configs:
  - job_name: fornax
    scrape_interval: 30s
    static_configs:
      - targets: ["127.0.0.1:8765"]
```

Import [deploy/grafana-dashboard.json](deploy/grafana-dashboard.json).

## Agent integration (MCP)

```bash
fornax setup-mcp --client generic   # or claude | codex
```

`fornax-mcp` forwards every tool call to the running daemon over `daemon.sock` and runs in-process only when the daemon is offline, so restarting the daemon upgrades behavior for every open agent session. See [AGENT_SETUP.md](AGENT_SETUP.md).

## Development

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

## License

MIT — see [LICENSE](LICENSE).
