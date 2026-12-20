# Event wake-up and queued launches

## Goal

An agent that queues a GPU keeps working and does no polling. Fornax starts the agent's job itself when the GPU arrives. Fornax tells the agent's T3 thread about every event that needs the agent, inside the running turn when the thread is busy: GPU allocated, wait timed out or failed, job completed, job crashed, auto-stop warning, idle job, low GPU or VRAM use, training diverged, delivery failed.

## Facts this plan rests on (measured 2026-12-20)

- `fornax-mcp` runs with `T3CODE_THREAD_ID` (the calling thread id) in its environment. The daemon under launchd does not have it.
- T3's MCP tool `t3_thread_send` has `mode`: `auto` starts an idle thread, steers a running turn, or queues; `steer` is read between tool calls. A steer to a running Claude thread returned `"delivery":"steered"` and reached the agent inside its turn.
- `fornax-mcp` processes started by Antigravity threads have `T3_ACP_MCP_ENDPOINT` (local, `127.0.0.1:3773`) and `T3_ACP_MCP_AUTHORIZATION` in their environment. Claude threads do not pass them. The authorization value is a secret: use it only inside the process that received it, never store, log, print, or forward it.
- The CLI `t3 thread send <thread> -` (`~/.t3/bin/t3`) has no mode flag. To a running thread it returns `"delivery":"queued"` and a new run id. It starts an idle thread.
- Both harnesses tell a working agent, inside its turn, that a background command finished: Claude Code with a task notification, Antigravity with a `SYSTEM_MESSAGE` "Task id ... finished with result".
- Antigravity threads that sleep in their own `schedule` tool stay inside one run.
- Every event already goes through `Notifier::notify` (src/webhook.rs). Only `WebhookNotifier` exists and no URL is configured, so no event reaches anyone today.
- Colab refusals are HTTP 412. `colab_cli` raises `TooManyAssignmentsError(str(e))` and drops `ColabRequestError.response_body`.

## Delivery channels

Every event is written to the `events` table first. Three channels then compete to claim it. The first claim wins; a claim is an atomic `update events set claimed_at=?, claimed_by=? where id=? and claimed_at is null`.

1. `fornax await` (any provider, in-turn). The agent runs it as a background command. It claims the event, prints the message, and exits. The harness reports the exit inside the turn.
2. Steer from `fornax-mcp` (Antigravity threads, in-turn). When its environment has `T3_ACP_MCP_ENDPOINT` and `T3_ACP_MCP_AUTHORIZATION`, `fornax-mcp` runs a watcher thread. Every 2 s it looks for unclaimed events whose `notify_thread` equals its own `T3CODE_THREAD_ID` and that are at least 3 s old (so a running `fornax await` wins). It claims one, calls `t3_thread_send` with `mode:"auto"` on the local endpoint, and on failure releases the claim.
3. Daemon fallback (idle threads, no in-turn channel). A daemon thread sends events still unclaimed after 20 s with `t3 thread send <thread> -`. That starts an idle thread or queues behind a running turn.

The webhook URL, when configured, also receives every event. It does not claim.

## Data shapes

1. `NotifyThread`: validated T3 thread id (`^[A-Za-z0-9:%._-]{1,200}$`), parsed once at the boundary from `T3CODE_THREAD_ID`. Nullable `notify_thread` column on `gpu_wait_queue` and `jobs`.
2. `events` table: `id`, `ts`, `kind`, `wait_id`, `job_id`, `session`, `notify_thread`, `payload`, `claimed_at`, `claimed_by` (`await` | `steer` | `cli`).
3. `Notification { thread: Option<NotifyThread>, wait_id, job_id, session, kind, payload }`. The engine builds it and calls one `EventSink` that writes the row and posts the webhook. `notify` returns true when the event has a thread or the webhook delivered; this keeps the existing "delivered" grace logic meaningful.
4. `EventKind` registry: one table row per event name with a summary template and the agent's next action (for example `gpu_allocated` with a job: `fornax_job_status(job_id=...)`, then `fornax await --job-id ...`). One renderer makes the message for every channel: a `[fornax] <event>: <summary>` line, a `Next: <action>` line, then the compact JSON payload.
5. `QueuedLaunch`: the `fornax_launch_job` arguments without `session` and `preflight` (`name`, `command`, `progress_path`, `log_path`, `proc_pattern`, `auto_stop`, `disable_idle_watchdog`, `artifacts`, `experiment`). One parser serves `fornax_launch_job` and the new `launch` field of `fornax_wait_gpu`. Nullable `launch_json` on `gpu_wait_queue`.
6. `Refusal { status: u16, body: String }` parsed from a `fornax-refusal <json>` stderr line of the pinned create script. `CreateOutcome` gains `refusal: Option<Refusal>`.

## Behaviour

1. `fornax_wait_gpu` accepts `launch` only with `async_wait=true`. It validates `launch` on the first call, before the confirm token, and includes it in the request hash.
2. Enqueue stores `notify_thread` and `launch_json`. The response has `next`: the exact `fornax await --wait-id <id>` command to run in the background while the agent keeps working. It names the channels that apply to this thread (`notify`). With no thread id, it says events reach only `fornax await` and a configured webhook.
3. On allocation (new or reused session) with `launch_json`:
   1. If `artifacts.relay_job_id` is set, install the relay helper and token on the session for that already-staged relay job, without pulling Drive again.
   2. Launch the job with the wait's preflight. The job inherits the wait's `notify_thread`.
   3. The `gpu_allocated` payload carries `job_id`, or `launch_error` when staging or launch failed. On failure the 7-minute safety net stays.
4. `fornax_launch_job` stores the caller's `notify_thread`. Job events go to the job's thread; wait events go to the wait's thread.
5. `fornax await (--wait-id ID | --job-id ID) [--timeout-sec N]` polls `events` every 2 s for the first unclaimed event of that wait or job, claims it, prints the message, and exits 0. Timeout exits 3.
6. The pinned create script wraps `Client._post_assignment`. On a `ColabRequestError` with status 412 it prints `fornax-refusal {"status":412,"body":...}` (body cut to 2000 chars) to stderr and re-raises. The waiter appends `refusal=<body>` (scrubbed, at most 1000 chars) to the capacity event note.
7. Tool descriptions, README.md and AGENT_SETUP.md describe `fornax await` in the background, the steer and idle-thread delivery, and the `launch` field. They tell agents never to use short timers for Fornax events.

## Out of scope

- Changing the 7-minute safety net, the queue order, or the capacity statistics.
- Any claim or logic about a Colab session limit.
- Upgrading `colab_cli`.

## Deciding check

`cargo test --locked` and `cargo clippy --locked --all-targets -- -D warnings` pass. New tests cover every behaviour item and each channel's claim race, with a stub `t3` CLI script and a local stub HTTP MCP server for the steer channel.
