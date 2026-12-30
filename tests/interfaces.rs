mod common;

use common::*;
use fornax::capabilities::{validate_runtime_request, validate_session_name};
use fornax::colab::CreateOutcome;
use fornax::config::Config;
use fornax::errors::ToolError;
use fornax::mcp::{handle_request, DirectBackend};
use fornax::overview::{compact_overview, COMPACT_OVERVIEW_BUDGET};
use fornax::tools::{call_tool, call_tool_for_thread};
use fornax::waiter::{wait_for_runtime, WaitRequest};
use fornax::wake::NotifyThread;
use serde_json::{json, Value};
use std::time::Duration;

fn wait_args(extra: Value) -> Value {
    let mut base = json!({"session": "train-a", "tiers": ["A100", "T4"]});
    for (key, value) in extra.as_object().unwrap() {
        base[key] = value.clone();
    }
    base
}

fn good_preflight() -> Value {
    json!({
        "micro_batch_size": 16,
        "grad_accum_steps": 2,
        "expected_vram_gb": 60.0,
        "gradient_checkpointing": false,
        "precision": "bf16",
        "why_not_smaller_tier": "needs 60 GB of activations",
    })
}

fn expect_validation(result: Result<Value, ToolError>, code: &str) {
    match result {
        Err(ToolError::Validation(error)) => assert_eq!(error.code, code, "{error:?}"),
        other => panic!("expected validation error {code}, got {other:?}"),
    }
}

fn text_of(response: &Value) -> Value {
    serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[test]
fn first_wait_call_returns_token_and_never_touches_colab() {
    let h = harness(vec![]);
    let first = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"high_mem": false, "tiers": ["A100", "L4"]}))).unwrap();
    assert_eq!(first["confirmation_required"], json!(true));
    let token = first["confirm_token"].as_str().unwrap();
    assert!(token.starts_with("cf-"));
    assert_eq!(first["requested"]["session"], "train-a");
    assert_eq!(first["requested"]["tiers"], json!(["L4", "A100"]));
    assert_eq!(first["requested"]["high_mem"], json!(false));
    assert_eq!(first["requested"]["async_wait"], json!(false));
    let specs = first["requested"]["specs"].as_array().unwrap();
    assert_eq!(specs[0]["vram_gb"], json!(22.5));
    assert_eq!(specs[0]["bandwidth_gb_s"], json!(300.0));
    assert_eq!(specs[1]["tier"], "A100");
    assert_eq!(specs[1]["vram_gb"], json!(80.0));
    assert_eq!(specs[1]["bandwidth_gb_s"], json!(2039.0));
    assert!(first["checklist"].to_string().contains("gradient_checkpointing"));
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
    assert!(h.engine.store.list_waits(false).unwrap().is_empty());

    let cpu = call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "cpu-a", "tiers": ["CPU"]})).unwrap();
    assert!(cpu["checklist"].to_string().contains("CPU cores"));
    assert!(!cpu["checklist"].to_string().contains("gradient_checkpointing"));
}

#[test]
fn first_call_validation_fails_fast_without_issuing_a_token() {
    let h = harness(vec![live("live-a100", "A100")]);
    let g4_high_mem = call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "train-g4", "tiers": ["G4"], "high_mem": true}));
    expect_validation(g4_high_mem, "unsupported_flag_for_accelerator");
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "x", "tiers": ["RTX5090"]})), "unknown_accelerator");
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "x", "tiers": ["G4"], "gpu_count": 2})), "unknown_parameter");
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "--evil", "tiers": ["G4"]})), "invalid_parameter_value");
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "x", "tiers": ["G4"], "max_wait_sec": 43201})), "invalid_parameter_value");
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
    let tokens: i64 = h.engine.store.activity().unwrap().queued_waits;
    assert_eq!(tokens, 0);
}

#[test]
fn second_call_consumes_token_and_allocates_then_token_is_dead() {
    let h = harness(vec![]);
    let first = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({}))).unwrap();
    let token = first["confirm_token"].as_str().unwrap().to_string();
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);

    let second = call_tool(
        &h.engine,
        "fornax_wait_gpu",
        &wait_args(json!({"confirm_token": token, "preflight": good_preflight()})),
    )
    .unwrap();
    assert_eq!(second["allocated"], json!(true));
    assert_eq!(second["accelerator"], "A100");
    assert_eq!(second["preflight"]["micro_batch_size"], json!(16));
    assert_eq!(h.colab.with(|state| state.create_calls.clone()), vec![("train-a".to_string(), "A100".to_string(), false)]);

    h.colab.with(|state| state.sessions.clear());
    let reuse = call_tool(
        &h.engine,
        "fornax_wait_gpu",
        &wait_args(json!({"confirm_token": token, "preflight": good_preflight()})),
    );
    expect_validation(reuse, "invalid_confirm_token");
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 1);
}

#[test]
fn mismatched_unknown_and_expired_tokens_fail_cleanly() {
    let h = harness(vec![]);
    let token = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({}))).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    let mismatches = [
        json!({"session": "other", "tiers": ["A100", "T4"]}),
        json!({"session": "train-a", "tiers": ["L4", "A100"]}),
        json!({"session": "train-a", "tiers": ["A100"]}),
        json!({"session": "train-a", "tiers": ["A100", "T4"], "high_mem": true}),
        json!({"session": "train-a", "tiers": ["A100", "T4"], "async_wait": true}),
    ];
    for mut params in mismatches {
        params["confirm_token"] = json!(token);
        params["preflight"] = good_preflight();
        let error = call_tool(&h.engine, "fornax_wait_gpu", &params);
        match error {
            Err(ToolError::Validation(found)) if found.code == "invalid_confirm_token" || found.code == "unsupported_flag_for_accelerator" => {}
            other => panic!("expected rejection, got {other:?} for {params}"),
        }
    }
    expect_validation(
        call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": "cf-deadbeef", "preflight": good_preflight()}))),
        "invalid_confirm_token",
    );
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);

    h.engine.store.expire_confirmation_for_test(&token, 1.0).unwrap();
    let expired = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": token, "preflight": good_preflight()})));
    match expired {
        Err(ToolError::Validation(error)) => {
            assert_eq!(error.code, "invalid_confirm_token");
            assert!(error.message.contains("expired"));
        }
        other => panic!("expected expiry, got {other:?}"),
    }
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
}

#[test]
fn preflight_is_required_structured_and_keeps_the_token_alive() {
    let h = harness(vec![]);
    let token = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({}))).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": token}))), "preflight_required");
    let mut missing = good_preflight();
    missing.as_object_mut().unwrap().remove("why_not_smaller_tier");
    expect_validation(
        call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": token, "preflight": missing}))),
        "invalid_parameter_value",
    );
    let mut bad_precision = good_preflight();
    bad_precision["precision"] = json!("fp64");
    expect_validation(
        call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": token, "preflight": bad_precision}))),
        "invalid_parameter_value",
    );
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
    let ok = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({"confirm_token": token, "preflight": good_preflight()}))).unwrap();
    assert_eq!(ok["allocated"], json!(true));
}

#[test]
fn underused_big_gpu_warns_and_needs_acknowledgement_without_being_blocked() {
    let h = harness(vec![]);
    let token = call_tool(&h.engine, "fornax_wait_gpu", &wait_args(json!({}))).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    let mut wasteful = good_preflight();
    wasteful["expected_vram_gb"] = json!(18.0);
    wasteful["micro_batch_size"] = json!(2);
    wasteful["gradient_checkpointing"] = json!(true);

    let warned = call_tool(
        &h.engine,
        "fornax_wait_gpu",
        &wait_args(json!({"confirm_token": token, "preflight": wasteful})),
    )
    .unwrap();
    assert_eq!(warned["allocated"], json!(false));
    assert_eq!(warned["acknowledge_underuse_required"], json!(true));
    assert_eq!(warned["confirm_token"], json!(token));
    let warnings = warned["preflight_warnings"].to_string();
    assert!(warnings.contains(">65%"));
    assert!(warnings.contains("L4"));
    assert!(warnings.contains("gradient_checkpointing"));
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);

    wasteful["acknowledge_underuse"] = json!(true);
    let proceeded = call_tool(
        &h.engine,
        "fornax_wait_gpu",
        &wait_args(json!({"confirm_token": token, "preflight": wasteful})),
    )
    .unwrap();
    assert_eq!(proceeded["allocated"], json!(true));
    assert_eq!(proceeded["preflight_acknowledged"], json!(true));
    assert!(proceeded["preflight_warnings"].as_array().unwrap().len() >= 3);

    let l4_token = call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "small", "tiers": ["L4"]})).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    let small = call_tool(
        &h.engine,
        "fornax_wait_gpu",
        &json!({"session": "small", "tiers": ["L4"], "confirm_token": l4_token, "preflight": {
            "micro_batch_size": 1, "expected_vram_gb": 8.0, "gradient_checkpointing": true, "precision": "bf16", "why_not_smaller_tier": "L4 is the smallest useful"
        }}),
    )
    .unwrap();
    assert_eq!(small["allocated"], json!(true), "warnings only apply to 80-96 GB tiers");
}

#[test]
fn cpu_flow_uses_cpu_preflight_contract() {
    let h = harness(vec![]);
    let request = json!({"session": "cpu-a", "tiers": ["CPU"]});
    let token = call_tool(&h.engine, "fornax_wait_gpu", &request).unwrap()["confirm_token"].as_str().unwrap().to_string();
    let mut with_token = request.clone();
    with_token["confirm_token"] = json!(token);
    with_token["preflight"] = good_preflight();
    expect_validation(call_tool(&h.engine, "fornax_wait_gpu", &with_token), "unknown_parameter");
    with_token["preflight"] = json!({"expected_cpu_workers": 8, "workload_summary": "tokenize 40 shards"});
    let allocated = call_tool(&h.engine, "fornax_wait_gpu", &with_token).unwrap();
    assert_eq!(allocated["allocated"], json!(true));
}

#[test]
fn async_wait_queues_after_confirmation_and_daemon_allocates_with_seven_minute_net() {
    let h = harness(vec![]);
    let thread = NotifyThread::parse(TEST_THREAD_ID).unwrap();
    let request = wait_args(json!({"async_wait": true, "max_wait_sec": 43200, "poll_interval_sec": 20}));
    let token = call_tool_for_thread(&h.engine, "fornax_wait_gpu", &request, Some(&thread)).unwrap()["confirm_token"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(h.engine.store.list_waits(false).unwrap().is_empty());
    let mut confirmed = request.clone();
    confirmed["confirm_token"] = json!(token);
    confirmed["preflight"] = good_preflight();
    let queued = call_tool_for_thread(&h.engine, "fornax_wait_gpu", &confirmed, Some(&thread)).unwrap();
    assert_eq!(queued["queued"], json!(true));
    assert_eq!(queued["session"], "train-a");
    assert_eq!(queued["tiers"], json!(["A100", "T4"]));
    assert!(queued["message"].as_str().unwrap().contains("never sleep on a timer"));
    assert!(queued["warning"].as_str().unwrap().contains("fornax-daemon"));
    let wait_id = queued["wait_id"].as_str().unwrap().to_string();
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);

    let base = 1_800_000_000.0;
    h.colab.with(|state| {
        state.create_seq.push_back(busy("HTTP 503 Service Unavailable"));
        state.create_seq.push_back(busy("HTTP 503 Service Unavailable"));
    });
    let wait_row = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(wait_row.notify_thread.as_deref(), Some(TEST_THREAD_ID));
    let start = wait_row.created_at;
    assert_eq!(wait_row.deadline_at, start + 43_200.0);
    h.engine.process_queue_at(start + 1.0).unwrap();
    let still_queued = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(still_queued.status, "queued");
    assert_eq!(still_queued.attempts, 1);
    assert_eq!(h.engine.process_queue_at(start + 5.0).unwrap(), 0, "respects poll_interval_sec");
    h.engine.deliver_due_notifications(start + 5.0).unwrap();
    assert_eq!(h.waker.names().len(), 0);

    let allocate_at = start + 30.0;
    h.engine.process_queue_at(allocate_at).unwrap();
    h.engine.deliver_due_notifications(allocate_at).unwrap();
    let done = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(done.status, "allocated");
    assert_eq!(done.allocated_tier.as_deref(), Some("A100"));
    let session = h.engine.store.get_session("train-a").unwrap().unwrap();
    assert_eq!(session.auto_stop_after_ts, Some(allocate_at + 420.0));
    let event = h.waker.find("gpu_allocated").expect("gpu_allocated notification");
    assert_eq!(event["wait_id"], json!(wait_id));
    assert_eq!(event["session"], "train-a");
    assert_eq!(event["accelerator"], "A100");
    assert_eq!(event["auto_stop_in_sec"], json!(420.0));
    let _ = base;

    assert!(h.engine.poll_at(allocate_at + 419.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
    assert_eq!(h.engine.poll_at(allocate_at + 421.0).unwrap()["auto_stopped"], json!(["train-a"]));
}

#[test]
fn launching_a_job_cancels_the_unclaimed_session_safety_net() {
    let h = harness(vec![]);
    let wait = h.engine.enqueue_wait("train-a", &["A100".to_string()], false, 600, 10, 1000.0).unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let created = h.engine.store.get_wait(&wait_id).unwrap().unwrap().created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    assert!(h.engine.store.get_session("train-a").unwrap().unwrap().auto_stop_after_ts.is_some());
    let (job_id, job_created) = launch(&h, "train-a", "claim", false);
    assert!(h.engine.store.get_session("train-a").unwrap().unwrap().auto_stop_after_ts.is_none());
    set_single_job_probe(&h, "train-a", gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, json!({})), &job_id, job_probe(true, &running_log(&job_id, &["step 1/10"])));
    assert!(h.engine.poll_at(job_created + 5000.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
}

#[test]
fn async_queue_reports_timeout_and_failure_notifications() {
    let h = harness(vec![]);
    let wait = h
        .engine
        .enqueue_wait_with_launch("slow", &["A100".to_string()], false, 30, 10, Some(TEST_THREAD_ID), None, None, 0.0)
        .unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let created = h.engine.store.get_wait(&wait_id).unwrap().unwrap().created_at;
    h.colab.with(|state| {
        for _ in 0..3 {
            state.create_seq.push_back(busy("HTTP 503"));
        }
    });
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.engine.process_queue_at(created + 15.0).unwrap();
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "queued");
    h.engine.process_queue_at(created + 31.0).unwrap();
    h.engine.deliver_due_notifications(created + 31.0).unwrap();
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "timed_out");
    let timed_out = h.waker.find("gpu_wait_timed_out").unwrap();
    assert_eq!(timed_out["wait_id"], json!(wait_id));
    assert_eq!(timed_out["status"], "timed_out");

    let failing = h
        .engine
        .enqueue_wait_with_launch("denied", &["T4".to_string()], false, 600, 10, Some(TEST_THREAD_ID), None, None, 0.0)
        .unwrap();
    let failing_id = failing["wait_id"].as_str().unwrap().to_string();
    let failing_created = h.engine.store.get_wait(&failing_id).unwrap().unwrap().created_at;
    h.colab.with(|state| {
        state.create_seq.clear();
        state.create_seq.push_back(CreateOutcome {
            ok: false,
            returncode: 1,
            auth_required: true,
            output: "HTTP 401 unauthorized".to_string(),
            ..CreateOutcome::success("", "")
        });
    });
    h.engine.process_queue_at(failing_created + 1.0).unwrap();
    h.engine.deliver_due_notifications(failing_created + 1.0).unwrap();
    let row = h.engine.store.get_wait(&failing_id).unwrap().unwrap();
    assert_eq!(row.status, "failed");
    assert!(row.error.unwrap().contains("auth_required"));
    assert_eq!(h.waker.count("gpu_wait_failed"), 1);

    let again = h.engine.enqueue_wait("slow2", &["T4".to_string()], false, 600, 10, 0.0).unwrap();
    let duplicate = h.engine.enqueue_wait("slow2", &["T4".to_string()], false, 600, 10, 0.0).unwrap();
    assert_eq!(duplicate["already_queued"], json!(true));
    assert_eq!(again["wait_id"], duplicate["wait_id"]);
}

#[test]
fn sync_waiter_falls_back_and_fails_fast_on_non_capacity_errors() {
    let h = harness(vec![]);
    h.colab.with(|state| {
        state.create_seq.push_back(busy("HTTP 503 Service Unavailable"));
        state.create_seq.push_back(CreateOutcome::success("s1", "A100"));
    });
    let tiers = vec!["G4".to_string(), "A100".to_string()];
    let mut sleeps = 0;
    let result = wait_for_runtime(
        h.colab.as_ref(),
        h.engine.store.as_ref(),
        &WaitRequest { session: "s1", tiers: &tiers, high_mem: false, max_wait_sec: 60.0, poll_interval_sec: 5.0 },
        &mut |_: Duration| sleeps += 1,
    )
    .unwrap();
    assert_eq!(result["allocated"], json!(true));
    assert_eq!(result["accelerator"], "A100");
    assert_eq!(sleeps, 0);

    let failing = harness(vec![]);
    failing.colab.with(|state| {
        state.create_seq.push_back(CreateOutcome {
            ok: false,
            returncode: 127,
            output: "colab binary not found".to_string(),
            ..CreateOutcome::success("", "")
        });
    });
    let t4 = vec!["T4".to_string()];
    let result = wait_for_runtime(
        failing.colab.as_ref(),
        failing.engine.store.as_ref(),
        &WaitRequest { session: "s2", tiers: &t4, high_mem: false, max_wait_sec: 300.0, poll_interval_sec: 5.0 },
        &mut |_: Duration| {},
    )
    .unwrap();
    assert_eq!(result["allocated"], json!(false));
    assert_eq!(result["attempts"].as_array().unwrap().len(), 1);
    let capacity = failing.engine.store.capacity_summary(24, fornax::util::now_ts()).unwrap();
    assert!(capacity["tiers"].as_array().unwrap().is_empty());

    let invalid = harness(vec![]);
    invalid.colab.with(|state| {
        state.create_seq.push_back(CreateOutcome {
            ok: false,
            returncode: 1,
            invalid_request: true,
            output: "HTTP 400 Bad Request".to_string(),
            ..CreateOutcome::success("", "")
        });
    });
    let h100 = vec!["H100".to_string()];
    let result = wait_for_runtime(
        invalid.colab.as_ref(),
        invalid.engine.store.as_ref(),
        &WaitRequest { session: "s400", tiers: &h100, high_mem: false, max_wait_sec: 60.0, poll_interval_sec: 5.0 },
        &mut |_: Duration| {},
    )
    .unwrap();
    assert_eq!(result["invalid_request"], json!(true));
    assert!(result["hint"].as_str().unwrap().contains("fornax_capabilities"));
}

#[test]
fn sync_waiter_times_out_when_capacity_never_frees() {
    let h = harness(vec![]);
    h.colab.with(|state| {
        for _ in 0..50 {
            state.create_seq.push_back(busy("HTTP 503"));
        }
    });
    let tiers = vec!["A100".to_string()];
    let result = wait_for_runtime(
        h.colab.as_ref(),
        h.engine.store.as_ref(),
        &WaitRequest { session: "slow", tiers: &tiers, high_mem: false, max_wait_sec: 0.0, poll_interval_sec: 10.0 },
        &mut |_: Duration| {},
    )
    .unwrap();
    assert_eq!(result["timed_out"], json!(true));
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 1);
    let capacity = h.engine.store.capacity_summary(24, fornax::util::now_ts()).unwrap();
    assert_eq!(capacity["tiers"][0]["busyness"], "high");
}

#[test]
fn capability_guard_covers_params_sessions_and_stop() {
    let h = harness(vec![live("live-a100", "A100")]);
    expect_validation(call_tool(&h.engine, "fornax_capacity", &json!({"hours": true})), "invalid_parameter_type");
    expect_validation(call_tool(&h.engine, "fornax_launch_job", &json!({"session": "ghost-vm", "name": "j1", "command": "echo hi"})), "session_not_found");
    expect_validation(call_tool(&h.engine, "fornax_stop_session", &json!({"session": "--evil"})), "invalid_parameter_value");
    let stopped = call_tool(&h.engine, "fornax_stop_session", &json!({"session": "my session"})).unwrap();
    assert_eq!(stopped["ok"], json!(true));
    assert_eq!(h.colab.with(|state| state.stopped.clone()), vec!["my session".to_string()]);
    assert!(call_tool(&h.engine, "fornax_job_status", &json!({"job_id": null, "refresh": false})).is_ok());
    assert!(call_tool(&h.engine, "fornax_capacity", &json!({"hours": 24.0})).is_ok());
    expect_validation(call_tool(&h.engine, "fornax_capacity", &json!({"hours": 0})), "invalid_parameter_value");
    let caps = call_tool(&h.engine, "fornax_capabilities", &json!({})).unwrap();
    assert!(caps["single_shape_tiers"].as_array().unwrap().contains(&json!("G4")));
    assert_eq!(caps["high_mem_supported_tiers"], json!(["A100", "CPU", "T4"]));
    assert_eq!(validate_runtime_request(&["a100".to_string(), "T4".to_string(), "cpu".to_string()], true, None).unwrap(), ["A100", "T4", "CPU"]);
    assert!(validate_session_name("ok-name_1.2").is_ok());
}

#[test]
fn compact_overview_stays_under_budget_even_when_busy() {
    let sessions: Vec<_> = (0..12).map(|index| live(&format!("long-session-name-{index}"), "A100")).collect();
    let h = harness(sessions);
    for index in 0..10 {
        let (job_id, created) = launch(&h, &format!("long-session-name-{}", index % 12), &format!("job-with-a-rather-long-name-{index}"), true);
        let log = running_log(&job_id, &[&format!("step {index}/100 loss=1.2345678")]);
        set_single_job_probe(&h, &format!("long-session-name-{}", index % 12), gpu_probe(25.0, 17_000.0, 81_920.0, 30.0, json!({})), &job_id, job_probe(true, &log));
        h.engine.poll_at(created + 5.0).unwrap();
    }
    h.engine.enqueue_wait("queued-a", &["A100".to_string(), "L4".to_string()], false, 600, 10, 0.0).unwrap();
    let compact = compact_overview(&h.engine, fornax::util::now_ts()).unwrap();
    let rendered = compact.to_string();
    assert!(rendered.len() <= COMPACT_OVERVIEW_BUDGET, "{} bytes: {rendered}", rendered.len());
    assert!(rendered.len() < 1500);
    assert!(compact["more"].is_object());

    let via_tool = call_tool(&h.engine, "fornax_overview", &json!({})).unwrap();
    assert!(via_tool.to_string().len() < 1500);
    let verbose = call_tool(&h.engine, "fornax_overview", &json!({"verbose": true})).unwrap();
    assert!(verbose.to_string().len() > 1500);
    assert!(verbose["sessions"].is_array());

    let empty = harness(vec![]);
    assert!(call_tool(&empty.engine, "fornax_overview", &json!({})).unwrap().to_string().len() < 200);
}

#[test]
fn tools_list_is_static_and_spawns_nothing() {
    let dir = TempDir::new("static-list");
    let cfg = Config::for_data_dir(dir.path.join("data"), "/nonexistent/colab-bin");
    let backend = DirectBackend::new(cfg.clone());
    let init = handle_request(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}), &backend).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "fornax");
    assert_eq!(init["result"]["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));
    let listed = handle_request(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}), &backend).unwrap();
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 11);
    assert!(tools.iter().any(|tool| tool["name"] == "fornax_relay"));
    assert!(!cfg.data_dir.exists(), "tools/list must not open the database or spawn colab");
    assert_eq!(handle_request(&json!([]), &backend).unwrap()["error"]["code"], -32600);
    assert!(handle_request(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}), &backend).is_none());
    assert_eq!(handle_request(&json!({"jsonrpc": "2.0", "id": 3, "method": "nope"}), &backend).unwrap()["error"]["code"], -32601);
    assert_eq!(handle_request(&json!({"jsonrpc": "2.0", "id": 4, "method": "ping"}), &backend).unwrap()["result"], json!({}));
}

#[test]
fn mcp_tool_errors_are_structured() {
    let h = harness(vec![]);
    let backend = DirectBackend::with_engine(h.engine.clone());
    let response = handle_request(
        &json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "fornax_wait_gpu", "arguments": {"session": "x", "tiers": ["G4"], "high_mem": true}}}),
        &backend,
    )
    .unwrap();
    assert_eq!(response["result"]["isError"], json!(true));
    assert_eq!(text_of(&response)["code"], "unsupported_flag_for_accelerator");
    let none_args = handle_request(&json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "fornax_capabilities"}}), &backend).unwrap();
    assert!(none_args["result"].get("isError").is_none());
}
