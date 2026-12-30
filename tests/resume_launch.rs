mod common;

use common::*;
use fornax::colab::CommandResult;
use fornax::engine::Engine;
use fornax::preflight::QueuedLaunch;
use serde_json::{json, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

const ALLOCATED_AT: f64 = 105.0;

#[derive(Clone, Copy, PartialEq)]
enum Crash {
    BeforeTheJobStarted,
    AfterTheJobStarted,
}

fn queue_with_launch(h: &Harness, thread: Option<&str>) -> String {
    let launch = QueuedLaunch::parse_value(&json!({"name": "train", "command": "python train.py"})).unwrap();
    let queued = h
        .engine
        .enqueue_wait_with_launch("gpu-vm", &["L4".to_string()], false, 600, 10, thread, Some(&launch), None, 100.0)
        .unwrap();
    queued["wait_id"].as_str().unwrap().to_string()
}

fn crash_during_launch(h: &Harness, crash: Crash) {
    h.colab.with(|state| state.exec_hook = Some(Arc::new(|_, _| panic!("daemon killed"))));
    assert!(catch_unwind(AssertUnwindSafe(|| h.engine.process_queue_at(ALLOCATED_AT))).is_err());
    let already_started = crash == Crash::AfterTheJobStarted;
    h.colab.with(|state| {
        state.exec_hook = already_started.then(|| -> ExecHook {
            Arc::new(|_, _| {
                Some(CommandResult {
                    returncode: 0,
                    stdout: "__FORNAX_LAUNCH__{\"pid\": 777, \"log_path\": \"/content/train.log\"}".to_string(),
                    stderr: String::new(),
                })
            })
        });
    });
}

fn restarted(h: &Harness) -> Engine {
    Engine::new(h.engine.cfg.clone(), h.colab.clone(), h.engine.store.clone(), h.t3_login.clone(), h.waker.clone())
}

fn launches(h: &Harness) -> usize {
    h.colab.with(|state| state.launch_scripts.len())
}

fn delivered_payload(h: &Harness, engine: &Engine, now: f64) -> Value {
    engine.deliver_due_notifications(now).unwrap();
    let calls = h.waker.calls();
    assert_eq!(calls.len(), 1, "the agent hears about the allocation once");
    calls[0].payload()
}

#[test]
fn a_restart_between_allocation_and_launch_still_starts_the_attached_job() {
    let h = harness(vec![]);
    let wait_id = queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "allocated");
    assert!(h.engine.store.list_jobs("").unwrap().is_empty());

    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    let jobs = engine.store.list_jobs("").unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!((jobs[0].name.as_str(), jobs[0].session_name.as_str()), ("train", "gpu-vm"));
    assert!(engine.store.get_session("gpu-vm").unwrap().unwrap().auto_stop_after_ts.is_none());
    let payload = delivered_payload(&h, &engine, ALLOCATED_AT + 30.0);
    assert_eq!(payload["job_id"], json!(jobs[0].job_id));
    assert!(payload.get("launch_error").is_none() && payload.get("auto_stop_in_sec").is_none());

    engine.process_queue_at(ALLOCATED_AT + 60.0).unwrap();
    assert_eq!(launches(&h), 1, "a finished launch is not repeated");
}

#[test]
fn a_restarted_launch_asks_the_vm_for_the_same_job_id() {
    let h = harness(vec![]);
    let wait_id = queue_with_launch(&h, None);
    crash_during_launch(&h, Crash::AfterTheJobStarted);
    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    let jobs = engine.store.list_jobs("").unwrap();
    assert_eq!(jobs[0].job_id, wait_id.replacen("wait-", "job-", 1));
    assert_eq!(jobs[0].launcher_pid, Some(777));
    assert!(h.colab.with(|state| state.launch_scripts[0].contains(&jobs[0].job_id)));
}

#[test]
fn a_launch_that_stopped_halfway_on_the_vm_is_reported_and_not_recorded() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    h.colab.with(|state| {
        state.exec_hook = Some(Arc::new(|_, _| {
            Some(CommandResult { returncode: 0, stdout: "__FORNAX_LAUNCH_UNFINISHED__\n".to_string(), stderr: String::new() })
        }))
    });
    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    assert!(engine.store.list_jobs("").unwrap().is_empty());
    assert!(engine.store.get_session("gpu-vm").unwrap().unwrap().auto_stop_after_ts.is_some());
    let payload = delivered_payload(&h, &engine, ALLOCATED_AT + 30.0);
    assert!(payload["launch_error"].as_str().unwrap().contains("check the VM before you start the job again"), "{payload}");
}

#[test]
fn a_job_from_before_the_allocation_does_not_block_the_resumed_launch() {
    let h = harness(vec![live("gpu-vm", "L4")]);
    launch(&h, "gpu-vm", "older", false);
    h.engine.store.execute_raw("update jobs set created_at=50.0;").unwrap();
    queue_with_launch(&h, None);
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    assert_eq!(engine.store.list_jobs("").unwrap().len(), 2);
}

#[test]
fn a_restart_after_the_job_was_recorded_only_corrects_the_message() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    h.engine
        .store
        .execute_raw(
            "create trigger fail_message before update of message on agent_notifications when new.message like '%\"job_id\"%'
             begin select raise(abort, 'killed'); end;",
        )
        .unwrap();
    assert!(h.engine.process_queue_at(ALLOCATED_AT).is_err());
    h.engine.store.execute_raw("drop trigger fail_message;").unwrap();
    assert_eq!(launches(&h), 1);

    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    assert_eq!(launches(&h), 1);
    assert_eq!(engine.store.list_jobs("").unwrap().len(), 1);
    assert!(delivered_payload(&h, &engine, ALLOCATED_AT + 30.0)["job_id"].is_string());
}

fn vm_reports_the_job_as(h: &Harness, answer: &'static str) {
    h.colab.with(|state| {
        state.exec_hook = Some(Arc::new(move |_, code| {
            code.contains("__FORNAX_JOB_STARTED__").then(|| CommandResult {
                returncode: 0,
                stdout: answer.to_string(),
                stderr: String::new(),
            })
        }))
    });
}

#[test]
fn a_running_job_is_picked_up_after_a_long_outage() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    vm_reports_the_job_as(&h, "__FORNAX_JOB_STARTED__\n");
    let engine = restarted(&h);
    let back_at = ALLOCATED_AT + 25.0 * 3600.0;
    engine.protect_interrupted_launches(back_at).unwrap();
    engine.poll_at(back_at).unwrap();
    engine.deliver_due_notifications(back_at).unwrap();
    assert!(h.colab.with(|state| state.stopped.is_empty()));
    engine.process_queue_at(back_at + 1.0).unwrap();
    assert_eq!(engine.store.list_jobs("").unwrap().len(), 1);
    assert!(delivered_payload(&h, &engine, back_at + 1.0)["job_id"].is_string());
    assert_eq!(engine.store.list_notifications().unwrap().len(), 1);
}

#[test]
fn a_job_that_never_started_is_not_started_hours_later() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    vm_reports_the_job_as(&h, "not started\n");
    let engine = restarted(&h);
    let back_at = ALLOCATED_AT + 3600.0;
    engine.process_queue_at(back_at).unwrap();
    assert!(engine.store.list_jobs("").unwrap().is_empty());
    assert!(h.colab.with(|state| state.launch_scripts.iter().all(|script| !script.contains("__FORNAX_LAUNCH__"))));
    let payload = delivered_payload(&h, &engine, back_at);
    assert!(payload["launch_error"].as_str().unwrap().contains("too old"), "{payload}");
}

#[test]
fn the_overdue_stop_of_an_older_job_waits_for_the_resumed_launch() {
    let h = harness(vec![live("gpu-vm", "L4")]);
    launch(&h, "gpu-vm", "older", true);
    h.engine
        .store
        .execute_raw("update jobs set created_at=50.0, status='completed', stop_pending=1, stop_after_ts=500.0;")
        .unwrap();
    queue_with_launch(&h, None);
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    let engine = restarted(&h);
    engine.protect_interrupted_launches(600.0).unwrap();
    engine.poll_at(600.0).unwrap();
    assert!(h.colab.with(|state| state.stopped.is_empty()));
    engine.process_queue_at(601.0).unwrap();
    assert_eq!(engine.store.list_jobs("").unwrap().len(), 2);
}

#[test]
fn a_vm_that_is_gone_after_the_outage_is_reported() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    h.colab.with(|state| state.sessions.clear());
    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    assert_eq!(launches(&h), 0);
    let payload = delivered_payload(&h, &engine, ALLOCATED_AT + 30.0);
    assert!(payload["launch_error"].as_str().unwrap().contains("does not exist"), "{payload}");
}

#[test]
fn a_job_the_agent_started_meanwhile_is_not_doubled() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    let engine = restarted(&h);
    launch(&h, "gpu-vm", "manual", true);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    assert_eq!(launches(&h), 1);
    assert_eq!(engine.store.list_jobs("").unwrap().len(), 1);
    assert!(delivered_payload(&h, &engine, ALLOCATED_AT + 30.0)["launch_error"].is_string());
}

#[test]
fn a_failed_restarted_launch_warns_that_the_job_may_run_and_is_not_retried() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    h.colab.with(|state| state.exec_ok = false);
    let engine = restarted(&h);
    engine.process_queue_at(ALLOCATED_AT + 30.0).unwrap();
    engine.process_queue_at(ALLOCATED_AT + 60.0).unwrap();
    assert_eq!(launches(&h), 1);
    let payload = delivered_payload(&h, &engine, ALLOCATED_AT + 60.0);
    assert!(payload["launch_error"].as_str().unwrap().contains("check the VM before you start the job again"), "{payload}");
    assert_eq!(payload["auto_stop_in_sec"], json!(390.0));
}

#[test]
fn the_message_waits_for_the_restarted_launch() {
    let h = harness(vec![]);
    queue_with_launch(&h, Some(TEST_THREAD_ID));
    crash_during_launch(&h, Crash::BeforeTheJobStarted);
    let engine = restarted(&h);
    let back_at = ALLOCATED_AT + 200.0;
    engine.protect_interrupted_launches(back_at).unwrap();
    engine.deliver_due_notifications(back_at).unwrap();
    assert!(h.waker.calls().is_empty());
    engine.process_queue_at(back_at).unwrap();
    assert!(delivered_payload(&h, &engine, back_at)["job_id"].is_string());
}
