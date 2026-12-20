# Agent wake-up through T3 and queued launches

## Goal

An agent that queues a GPU keeps working and never polls. Fornax launches the queued job itself when the GPU arrives. Fornax tells the agent's T3 thread about every event that needs the agent with `t3_thread_send(mode:"auto")`: a running turn is steered (read between tool calls), an idle thread starts a turn. One channel serves every provider. Webhooks are removed.

## Facts this plan rests on (checked 2026-12-20)

- `fornax-mcp` runs with `T3CODE_THREAD_ID` (the calling thread id) in its environment. The daemon under launchd does not.
- `t3 thread send` hard-codes `mode:"queue"` in the installed T3 (0.1.17-nightly.20261216) and on T3 `main` (apps/server/src/cli/thread.ts). Upstream PR pingdotgg/t3code#54663 adds `--mode` but is not merged. `t3 acp-mcp-call` needs the ACP agent environment, which the daemon lacks.
- The local T3 MCP endpoint `http://127.0.0.1:3773/mcp` is an OAuth protected resource. Discovery: `/.well-known/oauth-authorization-server` gives `registration_endpoint` (`/oauth/mcp/register`), `authorization_endpoint` (`/oauth/mcp/authorize`), `token_endpoint` (`/oauth/mcp/token`), `revocation_endpoint`. Grant: `authorization_code` with PKCE `S256`, public client (`token_endpoint_auth_methods_supported: none`), no refresh grant. Scopes `orchestration:read orchestration:operate`. Issued tokens live 30 days (`expires_in`).
- The approval page lets the owner pick the access level. `t3_thread_send` to a `full-access` thread needs a token approved with `full-access`; a lower level fails with `runtime_mode_escalation_denied`.
- An outside MCP client speaks JSON-RPC over HTTP POST: `initialize` (response header `mcp-session-id`), `notifications/initialized`, then `tools/call` with headers `Authorization: Bearer`, `mcp-session-id`, `mcp-protocol-version: 2025-06-18`, `Accept: application/json, text/event-stream`. The endpoint answered with `application/json`. Accept an SSE body too.
- A steer to an Antigravity thread that sleeps in its own `schedule` tool is read only when that tool returns. Agents must not sleep on timers while waiting for Fornax.
- Every event today goes through `Notifier::notify` (src/webhook.rs) to an unconfigured webhook.
- Colab 412 refusal bodies are already captured (commit 7407028).

## Data shapes

1. `NotifyThread`: validated T3 thread id (`^[A-Za-z0-9:%._-]{1,200}$`), parsed once from `T3CODE_THREAD_ID` in `fornax-mcp`. Nullable `notify_thread` on `gpu_wait_queue` and `jobs`.
2. `T3Login { origin, client_id, access_token, expires_at }`: one JSON item in macOS Keychain, service `fornax-t3-mcp`. Never in SQLite, logs, tool output, or test fixtures. Read it through a small `T3LoginStore` trait so tests use an in-memory store.
3. `agent_notifications` outbox table: `id`, `created_at`, `thread`, `kind`, `wait_id`, `job_id`, `message`, `attempts`, `next_attempt_at`, `delivered_at`, `delivery` (`started` | `steered` | `queued`), `last_error`. The engine inserts a row; it never calls the network inline.
4. `EventKind` registry: one table row per event name (every name the engine emits today: `gpu_allocated`, `gpu_wait_timed_out`, `gpu_wait_failed`, `job_completed`, `job_failed`, `auto_stop_warning`, `idle_job_detected`, the efficiency event, `training_diverged`, delivery failures, and any other found in src/engine.rs and src/delivery.rs). Each row has a summary template and the agent's next action. One renderer builds the message: a `[fornax] <event>: <summary>` line, a `Next: <action>` line, then the compact JSON payload.
5. `ThreadWaker` trait with one method `wake(thread, message) -> Result<Delivery, WakeError>`. `T3McpWaker` implements it over HTTP. `WakeError` separates `LoginMissing`, `LoginExpired`, `Unauthorized`, `ToolFailed(code, message)` and `Unreachable`. When T3 ships `--mode` (PR #54663) a CLI waker can replace `T3McpWaker` without touching the engine.
6. `QueuedLaunch`: the `fornax_launch_job` arguments without `session` and `preflight`. One parser serves `fornax_launch_job` and the new `launch` field of `fornax_wait_gpu`. Nullable `launch_json` on `gpu_wait_queue`.

## Behaviour

1. `fornax t3-login`: discover the endpoints, register a public client with a loopback redirect `http://127.0.0.1:<free port>/callback`, open the authorize URL with `open`, receive the code on the loopback listener (state checked, 5-minute limit), exchange it with the PKCE verifier and `resource` = the MCP URL, save `T3Login` to Keychain. Print only the expiry date and the granted scope. `fornax t3-status` prints login state and days left. `fornax t3-ping <thread>` sends one test message through the waker and prints the delivery.
2. The daemon runs one sender thread. It delivers due outbox rows oldest first through `ThreadWaker`, with `mode:"auto"`. Retries: 30 s, 2 min, 10 min, then gives up and keeps `last_error`. Login missing or expired: rows stay pending; `fornax_overview` shows `t3_login: missing | expired | expires_in_days`, and from 3 days before expiry an attention item asks the owner to run `fornax t3-login`.
3. Every place that called `Notifier::notify` inserts an outbox row instead, addressed to the job's or wait's `notify_thread`. No thread means no row.
4. The rule that extends the post-job grace to 7 minutes "if a webhook delivered" now applies when the job has a `notify_thread` and a valid T3 login.
5. `fornax_wait_gpu` accepts `launch` only with `async_wait=true`, validates it on the first call before the confirm token, and includes it in the request hash. Enqueue stores `notify_thread` and `launch_json`. The response says the thread will get a message on each event and that the agent should keep working or end its turn, never sleep on a timer.
6. On allocation (new or reused session) with `launch_json`: install the relay helper and token for an already-staged `artifacts.relay_job_id` on the session without pulling Drive again; launch the job with the wait's preflight; the job inherits `notify_thread`. The `gpu_allocated` message carries `job_id` or `launch_error`. On failure the 7-minute safety net stays.
7. `fornax_launch_job` stores the caller's `notify_thread`.
8. Remove webhooks completely: `WebhookNotifier`, `NullNotifier`, the `Notifier` trait if nothing else uses it, `resolve_webhook_url`, `WEBHOOK_KEYCHAIN_SERVICE`, `FORNAX_WEBHOOK_URL`, webhook columns and functions (rename `mark_job_webhook` to what it now means), and every webhook mention in tool descriptions, README.md, AGENT_SETUP.md and tests. Replace removed tests with equally strict tests of the outbox and waker.
9. Tool descriptions, README.md, AGENT_SETUP.md and a CHANGELOG `## Unreleased` entry describe the T3 wake-up, `fornax t3-login`, and the `launch` field.

## Out of scope

- Changing the 7-minute safety net, queue order, or capacity statistics.
- Any claim or logic about a Colab session limit.
- Upgrading `colab_cli`. Changing T3.

## Deciding check

`cargo test --locked` and `cargo clippy --locked --all-targets -- -D warnings` pass. Tests use a local stub HTTP server for the T3 OAuth and MCP endpoints (registration, token exchange, initialize, tools/call, 401, `runtime_mode_escalation_denied`, SSE body) and an in-memory `T3LoginStore`. No test touches Keychain or the real T3.
