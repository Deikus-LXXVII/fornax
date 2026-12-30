## Unreleased

### Waits held by your own VM

- A queued GPU wait that Colab refuses with HTTP 412 ("too many sessions") on every tier is now held while the account's own VMs run. It sends no requests, its deadline does not run (at most 24 hours in total), and it continues when one of those VMs stops. `fornax_overview` shows `held_by`. Before, such a wait polled until its deadline ran out.
- A synchronous wait refused this way returns at once with `held_by` and a hint to use `async_wait=true`.
- `fornax_capacity` no longer counts HTTP 412 refusals as missing capacity. They are in the new `own_vm_refusals` field. Rows written by older versions are classified when the statistics are read.
- `fornax_wait_gpu` and `fornax wait` ask for `L4` before `G4`, `A100` and `H100` when the caller lists it.

### Restart during a queued launch

- When Fornax restarts between the GPU allocation and the attached launch, it now starts the attached job itself. The VM starts each job id once, so the command never runs twice. The automatic stop of that VM waits 7 minutes from the restart. A job that already runs is always picked up; a job that never started is started only within one hour of the allocation. If the VM is gone, or another job started on that session after the allocation, Fornax starts nothing and reports `launch_error`.

### T3 wake-up and queued launches

- Replaced webhooks with T3 MCP wake-up notifications (`t3_thread_send(mode:"auto")`) delivered from the new `agent_notifications` SQLite outbox by a single daemon sender thread. Events are rendered through the `EventKind` registry (12 events, including `job_session_lost` and `delivery_failed`) with `[fornax] <event>: <summary>`, `Next: <action>`, and compact JSON. Retries run at 30 s, 2 min, and 10 min before giving up and keeping `last_error`; missing or expired login keeps rows pending.
- Added `fornax t3-login [--origin URL]` (OAuth 2.0 PKCE `S256` loopback flow saving one JSON item in macOS Keychain under service `fornax-t3-mcp`), `fornax t3-status`, and `fornax t3-ping <thread>`.
- `fornax-mcp` reads `T3CODE_THREAD_ID` once and forwards it over `/mcp/call` to the daemon. `gpu_wait_queue` and `jobs` store nullable `notify_thread`. Jobs with a `notify_thread` and a valid T3 login receive the 7-minute post-job grace window; otherwise grace stays 2 minutes.
- `fornax_overview` now reports `t3_login` (`missing`, `expired`, or days left) and emits an attention item starting 3 days before expiry (and when missing or expired) asking to run `fornax t3-login`.
- `fornax_wait_gpu` accepts optional `launch` (`fornax_launch_job` arguments without `session` and `preflight`) when `async_wait=true`. Validation runs before issuing `confirm_token`, and `launch` is bound into `request_hash`. On allocation (new or reused session), the daemon installs the relay helper and token for an already-staged `artifacts.relay_job_id` without pulling Drive again (preserving `shared_prefixes`), launches the job with the wait's `preflight` and `notify_thread`, and includes `job_id` or `launch_error` in `gpu_allocated`. Failed queued launches leave the 7-minute safety net armed on new sessions.
- Removed `WebhookNotifier`, `NullNotifier`, `Notifier`, `resolve_webhook_url`, `WEBHOOK_KEYCHAIN_SERVICE`, `FORNAX_WEBHOOK_URL`, and `webhook_notified_*` job columns/methods (`mark_job_webhook` renamed to `mark_job_notified` writing `notified_event` and `notified_at`).

### 1Password

- Tokens can be 1Password references (`op://vault/item/field`), set in the environment or in `~/.config/fornax/secrets.env`. See "1Password" in the README. `FORNAX_T3_LOGIN` does the same for the T3 login item, which `fornax t3-login` then writes to 1Password.

### Fixes

- `colab new` now gets 300 seconds instead of 120. A slow L4 or G4 allocation could outlive the old limit: Fornax killed the CLI before it saved the session name, which left an unnamed (`?`) assignment that billed CU and blocked other waits until Colab's idle reaper removed it.
- Fornax now chooses the notebook hash (`nbh`) that `colab new` sends with its assignment request. It runs the CLI through the Python interpreter of the `colab` launcher and pins that one UUID. After a timeout it asks Colab which assignment belongs to that hash, the same lookup `colab_cli` uses to reconcile an uncertain request. It asks four times over 45 seconds, each lookup limited to 20 seconds, and a network error on one lookup does not end the others. An assignment that already carries the requested session name is adopted as allocated, so a fallback tier never overwrites the name. One with another local name is kept. Otherwise Fornax releases it. Assignments made by anyone else, such as a browser notebook or another Fornax request, never match the hash and are never touched. When the launcher is not a Python script that runs `colab_cli`, `colab new` runs as before and nothing is released.
- A timed-out `colab new` always writes one `capacity_events` row. Its note starts with `create_timed_out` and says what happened to the request's assignment (`orphan_released`, `no_assignment_for_request`, `assignment_named` or `orphan_release_failed`). The same line goes to stderr (`~/Library/Logs/fornax-daemon.log` under launchd).
- `colab sessions` parsing reads the `Hardware:` column, so an endpoint that contains another tier's name or an accelerator Fornax does not know yet is classified correctly.
- The daemon no longer runs telemetry probes (`colab exec -s ?`) on unnamed assignments. The `sessions` table stores each one under `?:<endpoint>`, so a new one gets its own `first_seen` instead of inheriting an old orphan's row, and two at once no longer collapse into one.
- The queue clock now advances through a batch of due waits. A wait that allocates after slow attempts, its own or an earlier wait's in the same batch, arms its 420-second unclaimed auto-stop from the real time, and deadlines use the real time too. `poll_interval_sec` now counts from the end of an attempt, so a slow timed-out attempt is not retried at once. With the longer `colab new` limit, a fresh VM could otherwise be stopped right after it was allocated.

## 1.2.0

### Artifact delivery

- `fornax_launch_job` accepts `artifacts` (`output_dir`, `required` globs, `drive_dest`, `relay_job_id`, `sync_on_finish`). The daemon uploads the outputs from the VM to the relay, checks the required files, lets the VM stop, then syncs to Drive and cleans the relay only after hash verification. State is stored in the new `deliveries` table, transitions are idempotent, and a restart resumes from the last state. Failed steps retry up to three times with backoff.
- An `auto_stop` VM is held until its outputs are on the relay (`uploaded_to_relay`), the upload failed for good, or 2 hours passed after the job ended; manifest check, Drive sync and cleanup never delay the stop.
- `relay_job_id` is required in `artifacts`. Launch checks that the relay job exists, is not revoked and has a token valid for at least one hour, and refuses a relay job that another unsettled delivery or retained relay copy still uses.
- The delivery loop only picks deliveries whose job has finished and whose retry time has come, so a running job no longer makes the daemon spin and hit Colab. A delivery whose job row is gone is failed once. Retry backoff starts when the step fails, after the time the step took.
- Permanent upload failures (missing `output_dir`, rejected relay token, relay config of another job) no longer retry or hold the VM. Settled deliveries stop showing `relay_expiring` after the relay copy was purged or deleted by hand (`relay_copy_gone`).
- `fornax launch` defaults `auto_stop` to on (`--no-auto-stop` opts out and warns in the direct path too), accepts `--artifacts-json`, and `fornax status --job` shows `delivery`.
- `fornax_job_status` and `fornax_overview` show delivery state. The compact overview adds an `attention` list for failed deliveries and relay copies expiring within 24 hours. The relay status response adds `purge_at` and `retention_sec`.

### Experiment planning

- New read-only `fornax_plan_job` tool (eleven tools in total). For each candidate accelerator it gives an expected duration and CU from similar past experiment cards (same script digest first, then same project), the stored per-tier `rates_cu_per_hour` and capacity history. When a tier has no stored rate and `steps` scaling does not apply, it uses the median `estimated_cu` of similar runs. The top-level `recommendation` names one accelerator and whether to use `high_mem`. Fewer than 2 similar runs means low confidence, and it warns when the requested `steps` cannot be applied. It never allocates a VM or calls Colab.
- `fornax_launch_job` accepts `experiment` (experiment metadata) and `preflight`. Each finished job is archived as an experiment card (schema 2) with its telemetry. The card's CU estimate uses the per-tier rate and falls back to the account balance change over the run only when usage snapshots bracket the run, no other Fornax job overlapped it, the balance never rose during the run and every snapshot in the run reports at most one active assignment.
- `fornax_overview(verbose=true)` shows `usage_rate_cu_per_hour` from the latest usage snapshot.

### Fixes

- A queued GPU wait whose deadline already passed now times out before any attempt, including the first.
- Reusing an active session now requires its accelerator to be in the requested tiers, otherwise `session_accelerator_mismatch`. An async wait that reuses a session no longer arms the 7-minute safety-net stop.
- `fornax_launch_job` defaults `auto_stop` to `true`; `auto_stop=false` still works and adds a warning.
- Experiment journal write errors are logged and counted as `journal_write_failures` in the overview.

## 1.1.0

### Relay

- New `fornax-relay` binary alias, `fornax relay` CLI, and `fornax_relay` MCP tool (ten tools in total). The relay separates the worker listener for Colab VMs from the admin listener, streams files in 64 KiB blocks, supports `Range` resume, enforces `X-Content-SHA256` on uploads, verifies hashes before cleanup on Drive sync, and stores only SHA-256 hashes of job tokens.
- `fornax_transfer.py`, a standard-library Python helper, pulls staging and shared files and pushes results with retries and SHA-256 verification without installing `rclone` inside Colab VMs.
- `frx_` relay tokens are scrubbed from stored and returned text.

### Preflight & Fixes

- GPU and CPU preflight checklists require reviewing job scripts with Claude before requesting a VM.
- `fornax launch`, `fornax wait`, `fornax stop`, and `fornax status --extend-auto-stop` now wake an idle `fornax-daemon`, so new sessions are probed immediately instead of after the 300 s idle sleep. With the daemon running, `fornax launch` goes through `daemon.sock`.
- The daemon logs failed VM probes and `completed`, `failed`, and `session_lost` transitions to its stderr log.
- `fornax_launch_job` warns, without blocking, when a command runs `apt-get ... rclone` or `rclone copy|sync|move|ls|lsd` inside the VM.

## 1.0.0

Fornax is now a single pure-Rust binary. The Python package is gone; the SQLite database, HTTP routes, and MCP tool names are compatible with 0.2.1.

### Packaging

- One multi-call binary: `fornax` (CLI), `fornax-mcp` (stdio MCP server), and `fornax-daemon` (poller plus HTTP/SSE/Prometheus server) are the same executable dispatched on `argv[0]`.
- `install.sh` builds with `cargo build --release` and symlinks `fornax-mcp` and `fornax-daemon` to `fornax`. CI builds and tests on Linux and macOS; tagged releases publish prebuilt `macos-aarch64` and `linux-x86_64` binaries with SHA-256 files, and `fornax update --yes` verifies the digest before replacing the binary.
- Release profile: `lto`, `strip`, `codegen-units = 1`.

### Storage

- Existing `usage_snapshots`, `capacity_events`, `sessions`, and `jobs` tables are kept. Idempotent migrations add `sessions.auto_stop_after_ts`, `sessions.auto_stop_reason`, and the new `jobs` columns for grace windows, watchdogs, webhooks, diagnosis, loss history, and efficiency state.
- New tables: `gpu_wait_queue` and `pending_confirmations`.
- Data directory is `0700`, the database `0600`.

### Auto-stop is always finite

- `auto_stop` VMs stop `auto_stop_grace_sec = 120` seconds after a job finishes. A delivered `job_failed` or `job_completed` webhook extends that to 420 seconds.
- `fornax_job_status` accepts `extend_auto_stop_sec` (60 to 1800). The deadline is always `now + N`, so extensions never stack, and an extension above 300 seconds sends one `auto_stop_warning` five minutes before the stop.
- There is no tool to cancel or pause an auto-stop.
- Launching a job on a session clears its pending stop first and restores it if the launch fails.

### Daemon

- The poll interval adapts: 5 s with a running job, 15 s with a pending stop or queued wait, 60 s with an idle VM, 300 s with nothing active. `colab usage` runs at most every 120 s.
- Local webhook (`FORNAX_WEBHOOK_URL` or Keychain service `fornax-webhook`) for `job_failed`, `job_completed`, `idle_job_detected`, `training_diverged`, `low_gpu_utilization`, `low_vram_underuse`, `auto_stop_warning`, `gpu_allocated`, `gpu_wait_timed_out`, and `gpu_wait_failed`. The URL is never stored, logged, or sent to a VM.
- Idle watchdog (on by default; `disable_idle_watchdog` opts out): five minutes of low GPU/CPU load with unchanged `(step, last_line)` raises `idle_job_detected` and schedules the stop for `auto_stop` jobs.
- Divergence watchdog: NaN or Inf loss, a 3x spike held for five readings, or a 15-step plateau raises one `training_diverged` webhook. It never stops the job.
- GPU efficiency advisor: sustained low GPU utilization or VRAM use attaches an `efficiency_hint` (`underutilized_vram_and_compute`, `cpu_dataloader_bottleneck`, or `sync_or_loop_overhead`) with concrete recommendations. It is advisory and never stops a job.
- Crash diagnosis (`cuda_oom`, `host_ram_oom`, `nan_gradient`, `missing_module`, `drive_mount_lost`, `disk_full`, `timeout`, `syntax_error`), best UTC window per tier in `fornax_capacity`, and one scrubbed JSON line per finished job in `experiments/YYYY-MM.jsonl` (`0600`).
- Dead-man's switch inside the VM: every probe touches `/tmp/.fornax_hb`. Once a job has exited, no other tracked job is alive, and the heartbeat is older than `FORNAX_DEADMAN_SEC` (default 2700), the VM releases itself. It never touches a running job.
- Asynchronous GPU queue: `fornax_wait_gpu` with `async_wait=true` accepts `max_wait_sec` up to 43200, returns immediately, and the daemon allocates later. A fresh allocation carries a 7-minute auto-stop safety net until a job is launched.
- Unix socket `daemon.sock` (`0600`) beside the database. The daemon log rotates at 5 MB.

### MCP

- `fornax-mcp` is a thin client: every tool call goes to the running daemon over `daemon.sock`, and runs in-process only when the daemon is offline. Restarting the daemon upgrades all open sessions.
- `tools/list` is static and starts no `colab` process. `fornax_overview` is compact (under 1.5 KB); `verbose=true` returns the full dump.
- `fornax_wait_gpu` is two-step. The first call validates and returns a single-use `confirm_token` (10 minute TTL, bound to session, tiers, `high_mem`, `async_wait`), hardware specs, and a checklist. The second call needs the token plus a structured `preflight` object. Underusing an 80 to 96 GB GPU returns warnings and requires `acknowledge_underuse`. Mismatched or expired tokens fail with `invalid_confirm_token`. The `fornax wait` CLI is unchanged.
- Progress parsing ignores loader bars such as `Loading weights: 100%` so they are never read as job progress.

### Changed

- `FORNAX_POLL_SEC` and `fornax serve --interval` are removed; polling is adaptive.
- `fornax_wait_gpu` tier names are no longer an enum in the tool schema, so newer Colab accelerators pass through; the capability guard still validates them.
- Job `proc_pattern` is validated as a linear-time regular expression (no lookaround or backreferences).

## 0.2.1

- Fix premature VM auto-stop caused by literal substring matching on `proc_pattern` and single-poll misses.

## 0.2.0

- Add pre-flight capability registry and strict validator, probing `colab new --help` for the installed CLI's accelerators and flags.
- Classify HTTP 400 as `invalid_request`. Add `fornax_capabilities`, `fornax capabilities`, and `GET /api/capabilities`.

## 0.1.0

- Initial public MIT release of Fornax.
