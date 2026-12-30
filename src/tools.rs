use crate::capabilities::validate_tool_arguments;
use crate::errors::CapabilityValidationError;
use crate::engine::{append_warning, Engine, LaunchArgs, AUTO_STOP_DISABLED_WARNING};
use crate::errors::{ToolError, ToolResult};
use crate::overview::{compact_overview, full_overview};
use crate::plan::{plan_job, PlanRequest};
use crate::relay_client::{run_action, RELAY_ACTIONS};
use crate::preflight::{
    checklist, request_hash_with_launch, spec_entries, underuse_warnings, validate_preflight, QueuedLaunch,
};
use crate::store::{ConfirmationFailure, CONFIRMATION_TTL_SEC};
use crate::util::now_ts;
use crate::waiter::{ensure_runtime_request_valid, wait_for_runtime, WaitRequest};
use crate::wake::NotifyThread;
use serde_json::{json, Map, Value};
use std::sync::LazyLock;
use std::time::Duration;

pub const MAX_WAIT_SEC: i64 = 43_200;
pub static TOOLS: LazyLock<Vec<Value>> = LazyLock::new(build_tools);

fn empty_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

fn launch_properties(include_session_and_preflight: bool) -> Map<String, Value> {
    let mut properties = Map::new();
    if include_session_and_preflight {
        properties.insert("session".to_string(), json!({"type": "string", "minLength": 1}));
    }
    properties.insert("name".to_string(), json!({"type": "string", "minLength": 1}));
    properties.insert("command".to_string(), json!({"type": "string", "minLength": 1}));
    properties.insert("progress_path".to_string(), json!({"type": "string", "default": ""}));
    properties.insert("log_path".to_string(), json!({"type": "string", "default": ""}));
    properties.insert(
        "proc_pattern".to_string(),
        json!({"type": "string", "default": "", "description": "Optional linear-time regex for the job process; empty tracks the launched PID/PGID."}),
    );
    properties.insert(
        "auto_stop".to_string(),
        json!({"type": "boolean", "default": true, "description": "Stop the VM after the job ends. Defaults to true; false keeps billing until you stop the session and returns a warning."}),
    );
    properties.insert(
        "disable_idle_watchdog".to_string(),
        json!({"type": "boolean", "default": false, "description": "Strongly discouraged: turns off the 5-minute idle watchdog."}),
    );
    properties.insert(
        "artifacts".to_string(),
        json!({
            "type": "object",
            "description": "Output delivery: {output_dir (absolute VM path, required), required (globs relative to output_dir that must each match a file), drive_dest (Drive path, required unless sync_on_finish=false), relay_job_id (required: a relay job already staged with fornax_relay; queued waits install its helper and token on allocation without pulling Drive again), sync_on_finish (default true)}.",
        }),
    );
    if include_session_and_preflight {
        properties.insert(
            "preflight".to_string(),
            json!({
                "type": "object",
                "description": "Optional. The same preflight object passed to fornax_wait_gpu (micro_batch_size, grad_accum_steps, expected_vram_gb, gradient_checkpointing, precision, why_not_smaller_tier). Kept with the job and written into its experiment card.",
            }),
        );
    }
    properties.insert(
        "experiment".to_string(),
        json!({
            "type": "object",
            "description": "Optional experiment metadata for the card: experiment_id, parent_experiment_id, project_id, thread_id, precision, micro_batch_size, dataset_digest, script_path or script_digest (default: SHA-256 of command), high_mem.",
        }),
    );
    properties
}

fn build_tools() -> Vec<Value> {
    let launch_job_props = Value::Object(launch_properties(true));
    let queued_launch_props = Value::Object(launch_properties(false));
    vec![
        json!({
            "name": "fornax_capabilities",
            "description": "Supported Colab accelerators, VRAM, CLI flags, and which tiers accept high_mem. Call before requesting unfamiliar hardware.",
            "inputSchema": empty_schema(),
        }),
        json!({
            "name": "fornax_overview",
            "description": "Compact snapshot: t3_login state (missing, expired, rejected, or days left), compute-unit balance, VMs, running jobs with alerts and efficiency hints, queued GPU waits, and an attention list for failed deliveries, relay copies expiring within 24 hours, or T3 login expiring within 3 days. verbose=true returns the full dump.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "default": false, "description": "Poll Colab before returning"},
                    "verbose": {"type": "boolean", "default": false, "description": "Full overview instead of the compact one"},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_usage",
            "description": "Live Colab compute-unit balance, active assignments, and hourly rates.",
            "inputSchema": empty_schema(),
        }),
        json!({
            "name": "fornax_sessions",
            "description": "Active Colab sessions with GPU utilization, VRAM, temperature, CPU/RAM, and any pending auto-stop deadline.",
            "inputSchema": {
                "type": "object",
                "properties": {"refresh": {"type": "boolean", "default": true}},
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_wait_gpu",
            "description": "Allocate a Colab runtime with ordered tier fallback. Two steps: the first call validates and returns a confirm_token plus a checklist; the second call repeats the same parameters with confirm_token and a structured preflight object. high_mem is valid only for CPU, T4, A100. async_wait=true queues the wait in the daemon (up to 12h) and returns immediately; optional launch makes the daemon launch the job on allocation (installing the helper and token for an already-staged artifacts.relay_job_id without pulling Drive again). Fornax wakes the calling T3 thread on every event with t3_thread_send(mode:\"auto\"). Keep working or end your turn; never sleep on a timer. Without a launched job, a new VM auto-stops 7 minutes later.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": {"type": "string", "minLength": 1, "description": "Unique alphanumeric session name"},
                    "tiers": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                        "description": "Ordered preference from H100, G4, A100, L4, T4, v6e1, v5e1, CPU, e.g. ['L4','G4','A100']. L4, when listed, is always asked before G4, A100 and H100; leave it out if the job cannot run on 22 GB",
                    },
                    "high_mem": {"type": "boolean", "default": false},
                    "async_wait": {"type": "boolean", "default": false},
                    "max_wait_sec": {"type": "integer", "default": 900, "minimum": 10, "maximum": 43200},
                    "poll_interval_sec": {"type": "integer", "default": 45, "minimum": 10, "maximum": 300},
                    "confirm_token": {"type": "string", "default": "", "description": "Single-use token from the first call"},
                    "preflight": {
                        "type": "object",
                        "description": "Required with confirm_token. GPU/TPU: micro_batch_size>=1, grad_accum_steps>=1, expected_vram_gb>0, gradient_checkpointing, precision (bf16|fp16|fp32|fp8|int4|int8), why_not_smaller_tier. CPU: expected_cpu_workers>=1, workload_summary. Add acknowledge_underuse=true to proceed after an underuse warning on an 80-96 GB GPU.",
                    },
                    "launch": {
                        "type": "object",
                        "description": "Optional with async_wait=true only: fornax_launch_job arguments without session and preflight. The daemon launches this job when the GPU arrives (new or reused session) using the wait's preflight and calling T3 thread.",
                        "properties": queued_launch_props,
                        "required": ["name", "command"],
                        "additionalProperties": false,
                    },
                },
                "required": ["session", "tiers"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_launch_job",
            "description": "Launch a detached command on an active session with progress monitoring, idle and divergence watchdogs, and auto_stop (default true). Fornax records the calling T3 thread and wakes it on job and delivery events with t3_thread_send(mode:\"auto\"). Optional artifacts makes fornax deliver the job's output files: after the job exits the daemon uploads output_dir to the relay, checks every required glob matched a file, lets the VM stop, then syncs to Drive and cleans the relay only after hash verification. The relay job must already be staged on the session. Delivery state appears in fornax_job_status and fornax_overview.",
            "inputSchema": {
                "type": "object",
                "properties": launch_job_props,
                "required": ["session", "name", "command"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_job_status",
            "description": "Job status, progress, loss, alerts, diagnosis, efficiency_hint, log tail, and artifact delivery state. extend_auto_stop_sec (60-1800) moves a pending auto-stop deadline to now+N; there is no way to cancel it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "default": ""},
                    "refresh": {"type": "boolean", "default": true},
                    "extend_auto_stop_sec": {"type": "integer", "minimum": 60, "maximum": 1800},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_stop_session",
            "description": "Stop an active Colab session to stop compute-unit billing.",
            "inputSchema": {
                "type": "object",
                "properties": {"session": {"type": "string", "minLength": 1}},
                "required": ["session"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_relay",
            "description": "Move data between Google Drive, the VPS relay, and a Colab VM over pure-Python HTTPS so no rclone or apt-get runs inside the VM. Actions: health; stage (relay pulls drive_sources/shared_drive_sources from Drive, mints a job-scoped token; with session it installs /content/fornax_transfer.py and a private /dev/shm/.fornax_relay.json in the VM and never returns the token); upload (local_files to relay staging); status; sync_drive (relay copies results to drive_dest and verifies; cleanup=true then deletes the job); cleanup; revoke; helper. In the VM run `python3 /content/fornax_transfer.py pull /content/data` and `push /content/out`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": RELAY_ACTIONS},
                    "job_id": {"type": "string", "description": "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"},
                    "drive_sources": {"type": "array", "items": {"type": "string"}, "description": "Drive paths relative to the relay rclone remote, copied into the job staging area"},
                    "shared_drive_sources": {"type": "array", "items": {"type": "string"}, "description": "Drive directories copied into the shared cache and granted read-only to this job"},
                    "local_files": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Small code/config files to place in relay staging: [{local_path, remote_path}]",
                    },
                    "drive_dest": {"type": "string", "description": "Drive destination path for sync_drive"},
                    "cleanup": {"type": "boolean", "default": false, "description": "sync_drive only: delete the job after a verified sync"},
                    "ttl_sec": {"type": "integer", "minimum": 300, "maximum": 86400, "description": "Token lifetime for stage (default 43200)"},
                    "session": {"type": "string", "description": "Active Colab session that should receive the helper and token (stage) or helper only (helper)"},
                },
                "required": ["action"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_plan_job",
            "description": "Read-only plan before a run: recommends accelerator, high_mem and expected duration/CU from similar past experiment cards (same script digest first, then same project), stored CU rates and capacity history. Fewer than 2 similar runs means low confidence. Never allocates a VM or calls Colab.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script_path": {"type": "string", "description": "Local script file; its SHA-256 identifies similar runs"},
                    "script_digest": {"type": "string", "description": "SHA-256 hex of the script, as stored on experiment cards"},
                    "accelerator_candidates": {"type": "array", "items": {"type": "string"}, "description": "Tiers to compare (default T4, L4, G4, A100, H100)"},
                    "expected_vram_gb": {"type": "number", "description": "Peak VRAM per GPU in GB; defaults to the largest peak seen in similar runs"},
                    "steps": {"type": "integer", "minimum": 1, "description": "Planned steps; scales durations observed per step"},
                    "project_id": {"type": "string", "description": "Fallback similarity key when few runs share the script digest"},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "fornax_capacity",
            "description": "GPU/TPU availability, busyness, average waits, and best UTC window per tier.",
            "inputSchema": {
                "type": "object",
                "properties": {"hours": {"type": "integer", "default": 168, "minimum": 1, "maximum": 2160}},
                "additionalProperties": false,
            },
        }),
    ]
}

pub fn tools_list() -> Value {
    Value::Array(TOOLS.clone())
}

fn find_tool(name: &str) -> Option<&'static Value> {
    TOOLS.iter().find(|tool| tool["name"] == name)
}

fn unknown_tool(name: &str) -> CapabilityValidationError {
    let mut names: Vec<String> = TOOLS
        .iter()
        .filter_map(|tool| tool["name"].as_str().map(str::to_string))
        .collect();
    names.sort();
    CapabilityValidationError::new(
        "unknown_tool",
        format!("unknown tool: '{name}'"),
        "name",
        json!(name),
        json!(names),
        format!("Call one of the supported tools: {}.", names.join(", ")),
    )
}

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or("")
}

fn arg_bool(args: &Map<String, Value>, key: &str, default: bool) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn arg_i64(args: &Map<String, Value>, key: &str) -> Option<i64> {
    args.get(key).and_then(Value::as_i64)
}

fn invalid_confirm_token(token: &str, failure: &ConfirmationFailure) -> CapabilityValidationError {
    let (message, hint) = match failure {
        ConfirmationFailure::Unknown => (
            "confirm_token is unknown or was already used",
            "Call fornax_wait_gpu again without confirm_token to get a fresh token.",
        ),
        ConfirmationFailure::Expired => (
            "confirm_token expired",
            "Tokens live 10 minutes. Call fornax_wait_gpu again without confirm_token to get a fresh one.",
        ),
        ConfirmationFailure::Mismatch => (
            "confirm_token does not match this request",
            "Repeat the exact same session, tiers, high_mem, async_wait, max_wait_sec, poll_interval_sec, and launch that produced the token, or request a new token.",
        ),
    };
    CapabilityValidationError::new(
        "invalid_confirm_token",
        message,
        "confirm_token",
        json!(token),
        json!("single-use token from the first fornax_wait_gpu call with identical session, tiers, high_mem, async_wait, max_wait_sec, poll_interval_sec, launch (valid 10 minutes)"),
        hint,
    )
}

fn wait_gpu(
    engine: &Engine,
    args: &Map<String, Value>,
    notify_thread: Option<&NotifyThread>,
    now: f64,
) -> ToolResult<Value> {
    let tiers: Vec<String> = args
        .get("tiers")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let high_mem = arg_bool(args, "high_mem", false);
    let async_wait = arg_bool(args, "async_wait", false);
    let max_wait = arg_i64(args, "max_wait_sec").unwrap_or(900);
    let poll_interval = arg_i64(args, "poll_interval_sec").unwrap_or(45);
    let launch = match args.get("launch").filter(|value| !value.is_null()) {
        Some(raw) => {
            if !async_wait {
                return Err(CapabilityValidationError::new(
                    "invalid_parameter_value",
                    "launch requires async_wait=true",
                    "launch",
                    raw.clone(),
                    json!("launch object only when async_wait=true"),
                    "Set async_wait=true to queue a launch, or allocate first and call fornax_launch_job.",
                )
                .into());
            }
            Some(QueuedLaunch::parse_value(raw)?)
        }
        None => None,
    };
    let (session, ordered) =
        ensure_runtime_request_valid(engine.colab.as_ref(), arg_str(args, "session"), &tiers, high_mem)?;
    let hash = request_hash_with_launch(
        &session,
        &ordered,
        high_mem,
        async_wait,
        max_wait,
        poll_interval,
        launch.as_ref(),
    );
    let confirm_token = arg_str(args, "confirm_token").trim().to_string();

    if confirm_token.is_empty() {
        let token = engine.store.issue_confirmation(&hash, now)?;
        let rates = engine
            .store
            .latest_usage()?
            .map(|usage| usage["rates_cu_per_hour"].clone())
            .unwrap_or_else(|| json!({}));
        let mut requested = json!({
            "session": session,
            "tiers": ordered,
            "high_mem": high_mem,
            "async_wait": async_wait,
            "max_wait_sec": max_wait,
            "poll_interval_sec": poll_interval,
            "specs": spec_entries(&ordered, &rates),
        });
        if let Some(launch) = &launch {
            requested["launch"] = launch.to_json();
        }
        return Ok(json!({
            "confirmation_required": true,
            "confirm_token": token,
            "expires_in_sec": CONFIRMATION_TTL_SEC as i64,
            "requested": requested,
            "checklist": checklist(&ordered),
        }));
    }

    if let Err(failure) = engine.store.check_confirmation(&confirm_token, &hash, now)? {
        return Err(invalid_confirm_token(&confirm_token, &failure).into());
    }
    let preflight = validate_preflight(args.get("preflight"), &ordered)?;
    let warnings = underuse_warnings(&preflight, &ordered);
    if !warnings.is_empty() && !preflight.acknowledge_underuse {
        return Ok(json!({
            "allocated": false,
            "confirmation_required": true,
            "confirm_token": confirm_token,
            "acknowledge_underuse_required": true,
            "preflight_warnings": warnings,
            "preflight": preflight.to_json(),
        }));
    }
    if !engine.store.consume_confirmation(&confirm_token, &hash, now)? {
        return Err(invalid_confirm_token(&confirm_token, &ConfirmationFailure::Unknown).into());
    }

    let preflight_json = preflight.to_json();
    let mut result = if async_wait {
        engine.enqueue_wait_with_launch(
            &session,
            &ordered,
            high_mem,
            max_wait,
            poll_interval,
            notify_thread.map(NotifyThread::as_str),
            launch.as_ref(),
            Some(&preflight_json),
            now,
        )?
    } else {
        run_sync_wait(engine, &session, &ordered, high_mem, max_wait, poll_interval)?
    };
    result["preflight"] = preflight_json;
    if !warnings.is_empty() {
        result["preflight_warnings"] = json!(warnings);
        result["preflight_acknowledged"] = json!(true);
    }
    Ok(result)
}

pub fn run_sync_wait(
    engine: &Engine,
    session: &str,
    tiers: &[String],
    high_mem: bool,
    max_wait_sec: i64,
    poll_interval_sec: i64,
) -> ToolResult<Value> {
    wait_for_runtime(
        engine.colab.as_ref(),
        engine.store.as_ref(),
        &WaitRequest {
            session,
            tiers,
            high_mem,
            max_wait_sec: max_wait_sec as f64,
            poll_interval_sec: poll_interval_sec as f64,
        },
        &mut |delay: Duration| std::thread::sleep(delay),
    )
}

pub fn call_tool(engine: &Engine, name: &str, arguments: &Value) -> ToolResult<Value> {
    call_tool_for_thread(engine, name, arguments, None)
}

pub fn call_tool_for_thread(
    engine: &Engine,
    name: &str,
    arguments: &Value,
    notify_thread: Option<&NotifyThread>,
) -> ToolResult<Value> {
    let schema = find_tool(name).ok_or_else(|| ToolError::from(unknown_tool(name)))?;
    let args = validate_tool_arguments(schema, arguments)?;
    let now = now_ts();
    match name {
        "fornax_capabilities" => Ok(engine.colab.capabilities().to_json()),
        "fornax_overview" => {
            if arg_bool(&args, "refresh", false) {
                engine.poll_now()?;
            }
            if arg_bool(&args, "verbose", false) {
                Ok(full_overview(engine, now)?)
            } else {
                Ok(compact_overview(engine, now)?)
            }
        }
        "fornax_usage" => {
            let usage = engine.colab.usage();
            if usage.ok {
                engine.store.record_usage(&usage, now)?;
            }
            Ok(usage.to_compact_json())
        }
        "fornax_sessions" => {
            if arg_bool(&args, "refresh", true) {
                engine.poll_now()?;
            }
            let sessions = engine.store.list_sessions(true)?;
            Ok(json!({"sessions": sessions.iter().map(|session| session.to_json(now)).collect::<Vec<_>>()}))
        }
        "fornax_wait_gpu" => wait_gpu(engine, &args, notify_thread, now),
        "fornax_launch_job" => {
            let queued = QueuedLaunch::parse_map(&args, true)?;
            let auto_stop = queued.auto_stop;
            let mut launched = engine.launch_job(LaunchArgs {
                session: arg_str(&args, "session").to_string(),
                name: queued.name,
                command: queued.command,
                progress_path: queued.progress_path,
                log_path: queued.log_path,
                proc_pattern: queued.proc_pattern,
                auto_stop,
                disable_idle_watchdog: queued.disable_idle_watchdog,
                preflight: args.get("preflight").cloned(),
                artifacts: queued.artifacts,
                experiment: queued.experiment,
                notify_thread: notify_thread.map(|thread| thread.as_str().to_string()),
            })?;
            if !auto_stop {
                append_warning(&mut launched, AUTO_STOP_DISABLED_WARNING);
            }
            Ok(launched)
        }
        "fornax_job_status" => {
            if arg_bool(&args, "refresh", true) {
                engine.poll_now()?;
            }
            let job_id = arg_str(&args, "job_id").trim().to_string();
            if let Some(seconds) = arg_i64(&args, "extend_auto_stop_sec") {
                if job_id.is_empty() {
                    return Err(CapabilityValidationError::new(
                        "invalid_parameter_value",
                        "extend_auto_stop_sec requires job_id",
                        "job_id",
                        json!(job_id),
                        json!("an existing job_id"),
                        "Pass the job_id whose pending auto-stop deadline should move.",
                    )
                    .into());
                }
                engine.extend_auto_stop(&job_id, seconds, now)?;
            }
            if job_id.is_empty() {
                let jobs = engine.store.list_jobs("")?;
                let summaries = jobs
                    .iter()
                    .take(30)
                    .map(|job| {
                        let mut summary = job.summary_json(now);
                        if let Some(delivery) = engine.store.get_delivery(&job.job_id)? {
                            summary["delivery"] = json!(delivery.state_name());
                        }
                        Ok(summary)
                    })
                    .collect::<ToolResult<Vec<_>>>()?;
                return Ok(json!({"jobs": summaries}));
            }
            match engine.store.get_job(&job_id)? {
                Some(job) => Ok(engine.job_payload_with_delivery(&job, now)?),
                None => Ok(Value::Null),
            }
        }
        "fornax_stop_session" => Ok(engine.stop_session(arg_str(&args, "session"), now)?.to_json()),
        "fornax_relay" => run_action(&engine.cfg, engine.colab.as_ref(), &args),
        "fornax_plan_job" => {
            let request = PlanRequest::from_arguments(&args)?;
            plan_job(&engine.store, &request, now)
        }
        "fornax_capacity" => {
            let hours = arg_i64(&args, "hours").unwrap_or(168);
            Ok(engine.store.capacity_summary(hours, now)?)
        }
        other => Err(unknown_tool(other).into()),
    }
}
