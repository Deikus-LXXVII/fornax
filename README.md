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

`install.sh` builds with `cargo build --release`, installs `~/.local/bin/fornax`, and symlinks `fornax-mcp`, `fornax-daemon`, and `fornax-relay` to it. The binary behaves according to the name it is invoked by:

| Name | Role |
| --- | --- |
| `fornax` | CLI: `capabilities`, `overview`, `usage`, `sessions`, `wait`, `launch`, `status`, `capacity`, `stop`, `serve`, `mcp`, `t3-login`, `t3-status`, `t3-ping`, `relay`, `update`, `doctor`, `setup-mcp`, `--version` |
| `fornax-mcp` | stdio MCP server (thin client of the daemon) |
| `fornax-daemon` | background poller plus HTTP/SSE/Prometheus server and Unix socket |
| `fornax-relay` | VPS transfer relay: worker listener for Colab VMs, admin listener for the agent host |

Prebuilt `macos-aarch64` and `linux-x86_64` binaries are attached to each GitHub Release. `fornax update --yes` verifies the SHA-256 digest before replacing the binary.

## What it does

- **Capability guard.** Validates accelerators, `--high-mem` use, session names, regex patterns, and every MCP parameter before calling Colab. `high_mem=true` is valid only for `CPU`, `T4`, `A100`.
- **GPU waiter and queue.** Ordered fallback with jittered backoff. `async_wait=true` queues up to 12 hours in the daemon and returns immediately. Pass optional `launch` (`fornax_launch_job` arguments without `session` and `preflight`) and the daemon launches the job automatically on allocation (new or reused session), installing the relay helper and token for an already-staged `artifacts.relay_job_id` without pulling Drive again. Fornax wakes the calling T3 thread on every event with `t3_thread_send(mode:"auto")`. When the caller lists `L4`, Fornax asks for it before `G4`, `A100` and `H100`. Capacity history gives busyness, wait times, and the best UTC window per tier.
- **Waits held by your own VM.** Colab answers HTTP 412 when the account already runs as many VMs as it allows, and HTTP 503 when no GPU is free. If every tier of a queued wait gets 412, Fornax holds the wait: `held_by` names the running VMs, no requests go out, and `max_wait_sec` stops counting (at most 24 hours in total). The wait continues within seconds after Fornax stops one of those VMs, or within `poll_interval_sec` if a VM ends another way. Fornax also asks again every 15 minutes in case Colab allows a second VM. A synchronous wait returns at once with `held_by` instead. `fornax_capacity` counts these refusals in `own_vm_refusals` and leaves them out of the success ratios.
- **Two-step allocation.** `fornax_wait_gpu` first returns a single-use `confirm_token`, hardware specs, and a checklist. The second call must repeat the same parameters (including `launch`) with the token and a structured `preflight` (micro-batch, grad accumulation, expected VRAM, gradient checkpointing, precision, why not a smaller tier; or CPU workers and workload for CPU). Underusing an 80 to 96 GB GPU returns warnings and needs `acknowledge_underuse`. The `fornax wait` CLI is not gated.
- **Always-finite auto-stop.** `auto_stop` VMs stop 2 minutes after a job ends, 7 minutes when the job has a calling T3 thread and a valid T3 login. `extend_auto_stop_sec` (60 to 1800) moves the deadline to `now + N`; there is no cancel. A server-side dead-man's switch releases an exited job's VM if your machine goes offline.
- **Watchdogs.** Idle detection, divergence detection (NaN, loss spike, plateau), and an advisory GPU efficiency advisor (`low_gpu_utilization`, `low_vram_underuse`, with `efficiency_hint` and concrete tuning steps). Only idle detection can stop a VM, and only for `auto_stop` jobs.
- **Crash diagnosis and archive.** Failed jobs get a `diagnosis` (`cuda_oom`, `host_ram_oom`, `nan_gradient`, `missing_module`, `drive_mount_lost`, `disk_full`, `timeout`, `syntax_error`). Every finished job appends one scrubbed line to `$FORNAX_DATA_DIR/experiments/YYYY-MM.jsonl`.
- **Token scrubbing.** All `colab` output is redacted before it is stored, logged, or returned.
- **VPS transfer relay.** `fornax_relay` stages Drive data on a VPS and lets a Colab VM pull and push over plain HTTPS with a stdlib-only Python helper, so no `rclone` or `apt-get` runs inside the GPU VM. Job tokens are scoped, expiring, and never enter the agent transcript. See [Relay](#relay).
- **Experiment cards and planning.** Every finished job appends a `schema: 2` experiment card to the journal (script digest, accelerator, observed peak VRAM, average GPU utilisation, duration, estimated CU and how it was estimated, outcome). `launch` accepts optional `preflight` and `experiment` metadata. `fornax_plan_job` is a read-only MCP tool that recommends accelerator, `high_mem`, duration and CU from similar past cards (same script digest first, then same project), stored CU rates and capacity history. Confidence follows the samples that feed each estimate (`duration_samples`, `cu_samples`); fewer than 2 means low. `balance_delta` CU is used only when no other job or VM was active in the window and the balance did not rise. It never allocates a VM.
- **Compact MCP.** Eleven tools, a static `tools/list`, and a default `fornax_overview` under 1.5 KB.

## Usage

```bash
fornax wait -s train-qwen --gpu G4 --fallback A100,L4 --max-wait 1800
fornax launch -s train-qwen --name qwen-sft \
  --command "python train.py --out /content/out" \
  --progress-path /content/out/progress.jsonl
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
| `T3CODE_THREAD_ID` | Read once by `fornax-mcp` and forwarded to the daemon so `fornax_wait_gpu` and `fornax_launch_job` wake the calling T3 thread |
| `FORNAX_DEADMAN_SEC` | In-VM dead-man's switch heartbeat limit (default 2700, minimum 300) |
| `FORNAX_COLAB_BIN` | Path to the `colab` CLI |

### 1Password

`FORNAX_TOKEN`, `FORNAX_RELAY_ADMIN_TOKEN`, and `FORNAX_T3_LOGIN` accept a 1Password secret reference (`op://vault/item/field`) instead of the secret itself. The reference can also live in `~/.config/fornax/secrets.env`, which the daemon, the CLI, and the MCP server all read:

```bash
FORNAX_TOKEN=op://Private/fornax/credential
FORNAX_RELAY_ADMIN_TOKEN=op://Private/fornax-relay/credential
FORNAX_T3_LOGIN=op://Private/fornax-t3/credential
FORNAX_OP_BIN=op
```

- An environment variable wins over the file. The file accepts only `op://` references; a plain value there is an error, so no secret is stored in it.
- `FORNAX_OP_BIN` names the `op` binary or a wrapper that signs in with a service account (default `op`). `FORNAX_SECRETS_FILE` moves the file.
- A value is cached in memory for 1 hour and a failed read for 5 minutes, because 1Password limits service account requests per day. If a later read fails, the last value stays in use. Requests to other services use a rotated token after at most 1 hour. A server checks its own clients against the token it read at start, so restart it after a rotation.
- When a reference is set and cannot be read, a server refuses to start, also on loopback, and the macOS Keychain is not used as a fallback. Without a reference the Keychain lookup works as before.
- `FORNAX_T3_LOGIN` moves the T3 login item to 1Password. `fornax t3-login` then updates that field in the existing item, so the service account needs write access. A daemon that holds an expired login sees the new one within 5 minutes.

### T3 thread wake-up

Fornax delivers events from the `agent_notifications` SQLite outbox on a single daemon sender thread through T3's MCP tool `t3_thread_send(mode:"auto")`. A running turn is steered and an idle thread starts a turn. Agents should keep working or end their turn after queueing a wait or launching a job, and never sleep on a timer.

Authorize once with:

```bash
fornax t3-login            # optional: --origin http://127.0.0.1:3773
fornax t3-status           # shows missing, expired, or valid with days left
fornax t3-ping <thread-id> # sends one test wake-up message and prints delivery
```

`fornax t3-login` runs OAuth 2.0 authorization code flow with PKCE `S256` against the local T3 server (`/.well-known/oauth-authorization-server`), registers a public loopback client, saves one JSON item (`origin`, `client_id`, `access_token`, `expires_at`) in macOS Keychain under service `fornax-t3-mcp`, and prints only the expiry date and granted scope. Approve with `full-access` if you want Fornax to wake `full-access` threads.

Retries run at 30 s, 2 min, and 10 min, then stop and retain `last_error`. While login is missing or expired, outbox rows stay pending. `fornax_overview` reports `t3_login` (`missing`, `expired`, or days left) and adds an attention item starting 3 days before expiry (and when missing or expired) asking to run `fornax t3-login`.

Events: `gpu_allocated`, `gpu_wait_timed_out`, `gpu_wait_failed`, `job_completed`, `job_failed`, `job_session_lost`, `auto_stop_warning`, `idle_job_detected`, `low_gpu_utilization`, `low_vram_underuse`, `training_diverged`, `delivery_failed`. Each message has a `[fornax] <event>: <summary>` line, a `Next: <action>` line, and the compact JSON payload.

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

## Relay

Running `apt-get` or `rclone` inside a Colab GPU VM can trigger server-side container termination. `fornax-relay` moves that work to a host you control. The relay pulls Drive data with `rclone`, then the VM pulls it over HTTPS with `fornax_transfer.py` (Python standard library only) and pushes results back. The relay copies results to Drive and verifies them.

Two listeners keep the admin API off the public proxy.

| Listener | Default | Routes | Auth |
| --- | --- | --- | --- |
| Worker | `127.0.0.1:8768` | `GET /health`, `GET /v1/jobs/{job}/manifest`, `GET /v1/jobs/{job}/staging/{path}`, `GET /v1/jobs/{job}/shared/{path}`, `PUT /v1/jobs/{job}/results/{path}` | Job token `frx_...` (SHA-256 stored, scoped to one job, expiring, revocable) |
| Admin | `127.0.0.1:8769` | `GET /admin/health`, `POST /admin/jobs/{job}/stage`, `PUT /admin/jobs/{job}/staging/{path}`, `GET /admin/jobs/{job}/status`, `POST /admin/jobs/{job}/sync-drive`, `POST /admin/jobs/{job}/revoke`, `DELETE /admin/jobs/{job}` | `FORNAX_RELAY_ADMIN_TOKEN`; the relay refuses to bind a non-loopback admin host without one |

Put only the worker listener behind your HTTPS reverse proxy. Bind the admin listener to loopback or a Tailscale address (`FORNAX_RELAY_ADMIN_HOST=127.0.0.1,<tailscale-ip>`).

Downloads and uploads stream in 64 KiB blocks and are never buffered in memory. Downloads support `Range` resume and send `X-Content-SHA256`. Uploads enforce `Content-Length`, `FORNAX_RELAY_MAX_FILE_BYTES`, free disk space, and the `X-Content-SHA256` header. Path components that are empty, `.`, `..`, absolute, or symlinks are rejected.

| Variable | Side | Purpose |
| --- | --- | --- |
| `FORNAX_RELAY_DATA_DIR` | relay | State and files (default `$FORNAX_DATA_DIR/relay`); holds `relay.sqlite`, `jobs/`, `shared/` |
| `FORNAX_RELAY_WORKER_HOST`, `FORNAX_RELAY_WORKER_PORT` | relay | Worker listener (default `127.0.0.1:8768`) |
| `FORNAX_RELAY_ADMIN_HOST`, `FORNAX_RELAY_ADMIN_PORT` | relay | Admin listener, comma-separated hosts allowed (default `127.0.0.1:8769`) |
| `FORNAX_RELAY_ADMIN_TOKEN` | relay, agent host | Admin bearer token; the agent host falls back to Keychain service `fornax-relay-admin` |
| `FORNAX_RELAY_RCLONE_REMOTE` | relay | Prefix for Drive paths, for example `mydrive:` |
| `FORNAX_RELAY_RCLONE_BIN`, `FORNAX_RELAY_RCLONE_CONFIG` | relay | `rclone` binary and optional config file |
| `FORNAX_RELAY_MAX_FILE_BYTES` | relay | Largest accepted upload (default 25 GiB) |
| `FORNAX_RELAY_MIN_FREE_GB` | relay | Free disk reserve; uploads fail with `507` below it (default 20) |
| `FORNAX_RELAY_RETENTION_SEC` | relay | Grace period after token expiry before the sweeper deletes a job (default 86400) |
| `FORNAX_RELAY_ADMIN_URL` | agent host | Admin URL; plain `http://` is allowed only for loopback and `100.64.0.0/10` |
| `FORNAX_RELAY_PUBLIC_URL` | agent host | Worker URL the VM can reach, normally `https://...` |

Install the relay unit from [deploy/fornax-relay.service](deploy/fornax-relay.service), then use the `fornax_relay` MCP tool or the CLI:

```bash
fornax relay stage --job-id run1 --drive-source Colab-Jobs/proj/run1/staging --session train-qwen
fornax relay upload --job-id run1 --local train.py --remote code/train.py
fornax launch -s train-qwen --name run1 --command "python3 /content/fornax_transfer.py pull /content/data && python train.py"
fornax relay sync-drive --job-id run1 --drive-dest Colab-Jobs/proj/run1/results --cleanup
```

With `--session`, `stage` writes `/content/fornax_transfer.py` and a private `/dev/shm/.fornax_relay.json` into the VM and never prints the token. Without a session the token stays withheld unless you pass `--print-token` in a local terminal. In the VM, `python3 /content/fornax_transfer.py pull <dir>` writes staging files to `<dir>` and shared files to `<dir>/shared`; `push <dir>` uploads to the job results area. Shared Drive sources are cached once under `shared/` and granted read-only per job by prefix. A shared source is copied as a directory tree.

### Artifact delivery

Pass `artifacts` to `fornax_launch_job` and the daemon takes the job's output files from the VM to Drive without you polling.

```json
{"artifacts": {"relay_job_id": "run1", "output_dir": "/content/out", "required": ["model.safetensors", "logs/*.txt"], "drive_dest": "Colab-Jobs/proj/run1/results", "sync_on_finish": true}}
```

`relay_job_id` is required. Stage that relay job on the session first (`fornax_relay stage ... session`), because the daemon cannot guess the id of a job that does not exist yet. Launch is refused when `FORNAX_RELAY_ADMIN_URL` is not set, when the relay does not know the job or has revoked it, when its token expires in less than one hour, when the VM holds the config of another relay job, or when another delivery still uses the same `relay_job_id` (unsettled, or still holding its relay copy), so a missing or foreign token never surfaces after hours of training and two deliveries never delete each other's files. `required` globs are relative to `output_dir` (`*` stays inside one directory, `**` crosses directories).

The daemon stores one delivery per job in SQLite and moves it through these states. Every transition is idempotent and a daemon restart resumes from the last state reached.

| State | Meaning |
| --- | --- |
| `pending` | Job still running |
| `training_completed` | Job exited; the VM uploads `output_dir` with `fornax_transfer.py push` (SHA-256 checked by the relay) |
| `uploaded_to_relay` | Upload finished |
| `manifest_verified` | Every `required` glob matched at least one uploaded file |
| `synced_to_drive` | Relay copied the results to Drive |
| `drive_hash_verified` | Drive copy matched by hash |
| `cleanup_completed` | Relay copy deleted |
| `failed` | `failed.step`, `failed.error`, `failed.retries`; only the failed step is retried, at most 3 times with 30 s, 120 s and 480 s backoff |

An `auto_stop` VM is held until the upload to the relay is safe (`uploaded_to_relay`, or a final failure, or at most 2 hours after the job ended), then stops on the next poll. Manifest check, Drive sync and cleanup run without the VM, so they never delay the stop. A size-only Drive verification ends at `synced_to_drive` with a warning and never deletes the relay copy. A missing required file, a lost session, a missing `output_dir`, a rejected relay token (HTTP 401/403/404 and the like) or a relay config of another job on the VM fail at once without retries and release the VM. Network errors, timeouts and 5xx answers retry up to three times. `sync_on_finish: false` ends at `manifest_verified`.

`fornax_job_status` (and `fornax status --job ID`) shows `delivery`. The `fornax_overview` `attention` list names jobs whose delivery failed or whose relay copy expires within 24 hours (`purge_at` from the relay: token expiry plus `FORNAX_RELAY_RETENTION_SEC`). Once the purge time has passed, or the relay no longer knows the job (you deleted it by hand), the delivery reports `relay_copy_gone` and leaves the attention list. Set `ttl_sec` on `stage` long enough for the whole training run, because the VM needs a live token to upload.

`fornax launch` defaults `auto_stop` to on and takes `--no-auto-stop` to opt out (with a warning), and `--artifacts-json '{...}'` with the same object as above. Delivery needs the daemon (`fornax serve`) to run.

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
