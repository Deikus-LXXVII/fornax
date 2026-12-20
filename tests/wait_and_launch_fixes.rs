mod common;

use common::*;
use fornax::errors::ToolError;
use fornax::tools::{call_tool, run_sync_wait};
use serde_json::json;

#[test]
fn expired_queued_wait_times_out_before_any_attempt() {
    let h = harness(vec![]);
    let wait = h
        .engine
        .enqueue_wait_with_launch("slow", &["A100".to_string(), "L4".to_string()], false, 30, 10, Some(TEST_THREAD_ID), None, None, 0.0)
        .unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let row = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(row.attempts, 0);

    h.engine.process_queue_at(row.deadline_at + 1.0).unwrap();
    h.engine.deliver_due_notifications(row.deadline_at + 1.0).unwrap();

    let settled = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(settled.status, "timed_out");
    assert_eq!(settled.attempts, 0, "no attempt is recorded for a wait that was already late");
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0, "Colab is never asked for a GPU after the deadline");
    assert_eq!(h.waker.count("gpu_wait_timed_out"), 1);
}

#[test]
fn queued_wait_inside_its_deadline_still_gets_a_first_attempt() {
    let h = harness(vec![]);
    let wait = h.engine.enqueue_wait("fresh", &["A100".to_string()], false, 600, 10, 0.0).unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let row = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    h.engine.process_queue_at(row.created_at + 1.0).unwrap();
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 1);
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "allocated");
}

#[test]
fn sync_wait_rejects_reuse_of_a_session_with_another_accelerator() {
    let h = harness(vec![live("train-1", "A100")]);
    let mismatch = run_sync_wait(&h.engine, "train-1", &["G4".to_string(), "L4".to_string()], false, 10, 10);
    match mismatch {
        Err(ToolError::Validation(error)) => {
            assert_eq!(error.code, "session_accelerator_mismatch");
            assert!(error.message.contains("A100"), "{}", error.message);
            assert!(error.message.contains("G4"), "{}", error.message);
        }
        other => panic!("expected session_accelerator_mismatch, got {other:?}"),
    }
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);

    let reused = run_sync_wait(&h.engine, "train-1", &["L4".to_string(), "a100".to_string()], false, 10, 10).unwrap();
    assert_eq!(reused["allocated"], json!(true));
    assert_eq!(reused["reused"], json!(true));
    assert_eq!(reused["accelerator"], "A100");
}

#[test]
fn async_wait_rejects_a_mismatched_session_and_never_arms_auto_stop_on_a_reused_one() {
    let h = harness(vec![live("train-1", "A100")]);
    h.engine.poll_at(1_000.0).unwrap();

    let mismatched = h
        .engine
        .enqueue_wait_with_launch("train-1", &["G4".to_string()], false, 600, 10, Some(TEST_THREAD_ID), None, None, 1000.0)
        .unwrap();
    let mismatched_id = mismatched["wait_id"].as_str().unwrap().to_string();
    let created = h.engine.store.get_wait(&mismatched_id).unwrap().unwrap().created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.engine.deliver_due_notifications(created + 1.0).unwrap();
    let failed = h.engine.store.get_wait(&mismatched_id).unwrap().unwrap();
    assert_eq!(failed.status, "failed");
    assert!(failed.error.as_deref().unwrap().contains("A100"), "{:?}", failed.error);
    assert!(failed.error.as_deref().unwrap().contains("G4"), "{:?}", failed.error);
    assert_eq!(h.waker.count("gpu_wait_failed"), 1);

    let reusing = h
        .engine
        .enqueue_wait_with_launch("train-1", &["A100".to_string()], false, 600, 10, Some(TEST_THREAD_ID), None, None, 2000.0)
        .unwrap();
    let reusing_id = reusing["wait_id"].as_str().unwrap().to_string();
    let reuse_created = h.engine.store.get_wait(&reusing_id).unwrap().unwrap().created_at;
    h.engine.process_queue_at(reuse_created + 1.0).unwrap();
    h.engine.deliver_due_notifications(reuse_created + 1.0).unwrap();
    assert_eq!(h.engine.store.get_wait(&reusing_id).unwrap().unwrap().status, "allocated");
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 0);
    let session = h.engine.store.get_session("train-1").unwrap().unwrap();
    assert_eq!(session.auto_stop_after_ts, None, "a session this wait did not allocate gets no safety-net stop");
    let event = h.waker.find("gpu_allocated").unwrap();
    assert_eq!(event["reused"], json!(true));
    assert!(event.get("auto_stop_in_sec").is_none());
    assert_eq!(h.engine.poll_at(reuse_created + 10_000.0).unwrap()["auto_stopped"], json!([]));
}

#[test]
fn launch_job_tool_defaults_auto_stop_on_and_warns_when_it_is_switched_off() {
    let h = harness(vec![live("train-1", "A100")]);
    let defaulted = call_tool(
        &h.engine,
        "fornax_launch_job",
        &json!({"session": "train-1", "name": "defaulted", "command": "python a.py"}),
    )
    .unwrap();
    assert_eq!(defaulted["job"]["auto_stop"], json!(true));
    assert!(defaulted.get("warnings").is_none());

    let explicit_on = call_tool(
        &h.engine,
        "fornax_launch_job",
        &json!({"session": "train-1", "name": "on", "command": "python a.py", "auto_stop": true}),
    )
    .unwrap();
    assert_eq!(explicit_on["job"]["auto_stop"], json!(true));

    let disabled = call_tool(
        &h.engine,
        "fornax_launch_job",
        &json!({"session": "train-1", "name": "off", "command": "apt-get install -y rclone", "auto_stop": false}),
    )
    .unwrap();
    assert_eq!(disabled["job"]["auto_stop"], json!(false));
    let warnings = disabled["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 2, "the rclone warning and the auto_stop warning are both kept");
    assert!(warnings.iter().any(|warning| warning.as_str().unwrap().contains("auto_stop=false")));
    assert!(warnings.iter().any(|warning| warning.as_str().unwrap().contains("rclone")));
}

#[test]
fn experiment_journal_write_errors_are_counted_and_shown_in_the_overview() {
    let h = harness(vec![live("train-1", "A100")]);
    std::fs::create_dir_all(&h.engine.cfg.data_dir).unwrap();
    std::fs::write(h.engine.cfg.experiments_dir(), b"a file where the journal directory should be").unwrap();
    assert_eq!(h.engine.journal_write_failures(), 0);

    let (job_id, created) = launch(&h, "train-1", "journal", false);
    set_single_job_probe(
        &h,
        "train-1",
        gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, json!({})),
        &job_id,
        job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")]),
    );
    h.engine.poll_at(created + 30.0).unwrap();

    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().status, "completed");
    assert_eq!(h.engine.journal_write_failures(), 1);
    let compact = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert_eq!(compact["journal_write_failures"], json!(1));
    let verbose = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false, "verbose": true})).unwrap();
    assert_eq!(verbose["journal_write_failures"], json!(1));
}

#[test]
fn healthy_journal_reports_no_failures() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "journal", false);
    set_single_job_probe(
        &h,
        "train-1",
        gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, json!({})),
        &job_id,
        job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")]),
    );
    h.engine.poll_at(created + 30.0).unwrap();
    assert_eq!(h.engine.journal_write_failures(), 0);
    let verbose = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false, "verbose": true})).unwrap();
    assert_eq!(verbose["journal_write_failures"], json!(0));
    let compact = call_tool(&h.engine, "fornax_overview", &json!({"refresh": false})).unwrap();
    assert!(compact.get("journal_write_failures").is_none());
}

fn block_outbox_inserts(h: &Harness) -> rusqlite::Connection {
    let conn = rusqlite::Connection::open(h.engine.cfg.db_path()).unwrap();
    conn.execute_batch(
        "create trigger block_outbox before insert on agent_notifications begin select raise(abort, 'outbox unavailable'); end;",
    )
    .unwrap();
    conn
}

#[test]
fn timed_out_wait_stays_queued_until_its_notification_is_written() {
    let h = harness(vec![]);
    let wait = h
        .engine
        .enqueue_wait_with_launch("late", &["A100".to_string()], false, 30, 10, Some(TEST_THREAD_ID), None, None, 0.0)
        .unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let deadline = h.engine.store.get_wait(&wait_id).unwrap().unwrap().deadline_at;
    let outbox = block_outbox_inserts(&h);

    assert!(h.engine.process_queue_at(deadline + 1.0).is_err());
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "queued");
    assert!(h.engine.store.list_notifications().unwrap().is_empty());

    outbox.execute_batch("drop trigger block_outbox").unwrap();
    h.engine.process_queue_at(deadline + 2.0).unwrap();
    h.engine.deliver_due_notifications(deadline + 2.0).unwrap();
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "timed_out");
    assert_eq!(h.waker.count("gpu_wait_timed_out"), 1);
}

#[test]
fn failed_wait_stays_queued_until_its_notification_is_written() {
    let h = harness(vec![live("train-1", "A100")]);
    h.engine.poll_at(1_000.0).unwrap();
    let wait = h
        .engine
        .enqueue_wait_with_launch("train-1", &["G4".to_string()], false, 600, 10, Some(TEST_THREAD_ID), None, None, 1000.0)
        .unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let created = h.engine.store.get_wait(&wait_id).unwrap().unwrap().created_at;
    let outbox = block_outbox_inserts(&h);

    assert!(h.engine.process_queue_at(created + 1.0).is_err());
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "queued");
    assert!(h.engine.store.list_notifications().unwrap().is_empty());

    outbox.execute_batch("drop trigger block_outbox").unwrap();
    h.engine.process_queue_at(created + 30.0).unwrap();
    h.engine.deliver_due_notifications(created + 30.0).unwrap();
    assert_eq!(h.engine.store.get_wait(&wait_id).unwrap().unwrap().status, "failed");
    assert_eq!(h.waker.count("gpu_wait_failed"), 1);
}
