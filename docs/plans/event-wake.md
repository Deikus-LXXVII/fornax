# Event wake-up and queued launches

## Goal

An agent that queues a GPU ends its turn and does no polling. Fornax starts the agent's job itself when the GPU arrives. Fornax wakes the agent's T3 thread with a message on every event that needs the agent: GPU allocated, wait timed out or failed, job completed, job crashed, auto-stop warning, idle job, low GPU or VRAM use, training diverged, delivery failed.

## Facts this plan rests on

- `fornax-mcp` runs with `T3CODE_THREAD_ID` (the calling thread id) in its environment. The daemon under launchd does not have it.
- `t3 thread send <thread> -` (CLI at `~/.t3/bin/t3`) reads a message from stdin and queues it as the thread's next turn. A busy thread gets it when its current run ends. Nothing is interrupted.
- Antigravity threads that sleep in their own `schedule` tool stay inside one run, so a sent message waits until that run ends. Agents must end the turn after queuing.
- Every event already goes through `Notifier::notify` (src/webhook.rs). Only the `WebhookNotifier` exists, and no URL is configured, so no event reaches anyone today.
- Colab refusals are HTTP 412. `colab_cli` raises `TooManyAssignmentsError(str(e))` and drops `ColabRequestError.response_body`.

## Data shapes

1. `NotifyThread`: a validated T3 thread id (`^[A-Za-z0-9:%._-]{1,200}$`). Parse it once at the boundary from `T3CODE_THREAD_ID`. Store it as nullable `notify_thread` on `gpu_wait_queue` and `jobs`.
2. `Notification { thread: Option<NotifyThread>, payload: Value }`. `trait Notifier { fn notify(&self, note: &Notification) -> bool }`.
3. Notifier implementations:
   - `WebhookNotifier`: unchanged behaviour, ignores `thread`.
   - `T3ThreadNotifier`: runs `<t3> thread send <thread> -`, message on stdin, 30 s timeout, success = exit code 0. CLI path: `FORNAX_T3_CLI`, else `$HOME/.t3/bin/t3`. No thread or no executable returns false.
   - `FanoutNotifier(Vec<Arc<dyn Notifier>>)`: calls every notifier, returns true when any delivered.
4. `EventKind` registry: one table row per event name with a one-line summary template and the next action for the agent (for example `gpu_allocated` with a job: `fornax_job_status(job_id=...)`). The T3 message is: one `[fornax] <event>: <summary>` line, one `Next: <action>` line, then the compact JSON payload.
5. `QueuedLaunch`: the `fornax_launch_job` arguments without `session` and `preflight` (`name`, `command`, `progress_path`, `log_path`, `proc_pattern`, `auto_stop`, `disable_idle_watchdog`, `artifacts`, `experiment`). One parser serves both `fornax_launch_job` and the new `launch` field of `fornax_wait_gpu`. Store it as nullable `launch_json` on `gpu_wait_queue`.
6. `Refusal { status: u16, body: String }` parsed from a `fornax-refusal <json>` stderr line of the pinned create script. `CreateOutcome` gains `refusal: Option<Refusal>`.

## Behaviour

1. `fornax_wait_gpu` accepts `launch` only with `async_wait=true`. It validates `launch` on the first call, before the confirm token, and includes it in the request hash.
2. Enqueue stores `notify_thread` and `launch_json`. The response states where events go (`notify.t3_thread`) and tells the agent to end its turn. With no thread id, the response warns that events reach only a configured webhook.
3. On allocation (new or reused session) with `launch_json`:
   1. If `artifacts.relay_job_id` is set, install the relay helper and token on the session for that already-staged relay job, without pulling Drive again.
   2. Launch the job with the wait's preflight. The job inherits the wait's `notify_thread`.
   3. The `gpu_allocated` payload carries `job_id`, or `launch_error` when staging or launch failed. On failure the 7-minute safety net stays.
4. `fornax_launch_job` stores the caller's `notify_thread`. Every job event goes to the job's thread. Every wait event goes to the wait's thread.
5. The pinned create script wraps `Client._post_assignment`. On a `ColabRequestError` with status 412 it prints `fornax-refusal {"status":412,"body":...}` (body cut to 2000 chars) to stderr and re-raises. The waiter appends `refusal=<body>` (scrubbed, at most 1000 chars) to the capacity event note.
6. Tool descriptions, README.md and AGENT_SETUP.md describe the T3 wake-up, the `launch` field, and "end your turn after queuing".

## Out of scope

- Changing the 7-minute safety net, the queue order, or the capacity statistics.
- Any claim or logic about a Colab session limit.
- Upgrading `colab_cli`.

## Deciding check

`cargo test --locked` and `cargo clippy --locked --all-targets -- -D warnings` pass. New tests cover every behaviour item above, including a stub `t3` script that records its argv and stdin.
