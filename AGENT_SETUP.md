# Fornax Agent Setup Playbook

Deterministic onboarding steps for AI coding agents.

## 1. Install and verify

```bash
./install.sh
fornax doctor
```

Confirm `"colab_ready": true` and a live `"balance_cu"`. If false, ask the user to authenticate `colab` in their browser (`colab usage`). Start `fornax-daemon` (a LaunchAgent or systemd unit) so polling, auto-stop, watchdogs, artifact delivery, and T3 wake-up notifications run. Run `fornax t3-login` once so the daemon can wake agent threads via T3 MCP (approve with `full-access` for `full-access` threads), then check `fornax t3-status`.

## 2. Register the MCP server

```bash
fornax setup-mcp --client generic   # or: --client claude | --client codex
```

Verify the stdio handshake:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | fornax-mcp
```

Expected: 10 tools (`fornax_capabilities`, `fornax_overview`, `fornax_usage`, `fornax_sessions`, `fornax_wait_gpu`, `fornax_launch_job`, `fornax_job_status`, `fornax_stop_session`, `fornax_capacity`, `fornax_relay`).

## 3. Recommended agent workflow

1. Call `fornax_capabilities` when unsure about accelerators. `high_mem=true` is valid only for `CPU`, `T4`, `A100`.
2. Call `fornax_usage` and `fornax_capacity` before picking tiers; `fornax_capacity` reports the best UTC window per tier.
3. Call `fornax_wait_gpu` with an ordered fallback list. It is two steps:
   - Step 1 (no `confirm_token`): returns `confirm_token`, hardware specs, and a checklist. Nothing is allocated.
   - Step 2: repeat the same `session`, `tiers`, `high_mem`, `async_wait` (and `launch` if provided) with `confirm_token` and a `preflight` object. For GPU/TPU: `micro_batch_size`, `grad_accum_steps`, `expected_vram_gb`, `gradient_checkpointing`, `precision`, `why_not_smaller_tier`. For CPU: `expected_cpu_workers`, `workload_summary`. On an 80 to 96 GB GPU, plans that leave more than 65% of VRAM unused return `preflight_warnings`; fix the plan, or add `acknowledge_underuse: true` if you really intend it.
   - Prefer `async_wait: true` for scarce GPUs. Pass optional `launch` (`fornax_launch_job` fields without `session` and `preflight`) so the daemon launches the job automatically on allocation (installing helper and token for an already-staged `artifacts.relay_job_id` without pulling Drive again). Fornax wakes the calling T3 thread on every event with `t3_thread_send(mode:"auto")`. Keep working or end your turn; never sleep on a timer. Without a launched job, a new VM stops itself 7 minutes after allocation.
4. Call `fornax_launch_job` with `auto_stop: true` so finished or failed runs release the GPU. Keep the idle watchdog on.
5. Watch `fornax_overview` (compact) and `fornax_job_status`. Act on `efficiency_hint` early (pack the micro-batch, disable `gradient_checkpointing`, add DataLoader workers) and on `diagnosis` after a crash.
6. After a finish or failure the VM stops 2 to 7 minutes later. Use `extend_auto_stop_sec` (60 to 1800, always relative to now) on `fornax_job_status` if you need more time. There is no cancel.
7. Call `fornax_stop_session` to stop a VM immediately.
8. Never run `apt-get` or `rclone` inside a Colab VM; `fornax_launch_job` returns a `warnings` entry when a command does. Move data with `fornax_relay` instead:
   - `stage` with `job_id`, `drive_sources`, optional `shared_drive_sources`, and `session`. The relay pulls the Drive data, and the tool places `/content/fornax_transfer.py` and a private token file in the VM. The token never appears in the tool result.
   - `upload` small code and config files from the local machine with `local_files`.
   - In the job command run `python3 /content/fornax_transfer.py pull /content/data` before training and `python3 /content/fornax_transfer.py push /content/out` after it.
   - `sync_drive` with `drive_dest` copies results to Drive and verifies them. Add `cleanup: true` to delete the job after a verified sync.
   - Set `FORNAX_RELAY_ADMIN_URL`, `FORNAX_RELAY_PUBLIC_URL`, and `FORNAX_RELAY_ADMIN_TOKEN` (a 1Password reference such as `op://vault/item/credential` works, see "1Password" in the README) where the daemon runs. Run `fornax relay health` to check the connection.
