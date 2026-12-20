mod common;

use common::*;
use fornax::engine::{poll_interval_for, LaunchArgs};
use fornax::store::Activity;
use fornax::tools::{call_tool, TOOLS};
use serde_json::{json, Value};

fn failing_probe(job_id: &str, exit_code: i32) -> Value {
    job_probe(false, &running_log(job_id, &[&format!("__FORNAX_FAILED__:{job_id}:{exit_code}")]))
}

fn finished_probe(job_id: &str) -> Value {
    job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")])
}

fn busy_gpu(jobs: Value) -> Value {
    gpu_probe(90.0, 60_000.0, 81_920.0, 40.0, jobs)
}

#[test]
fn crash_with_notify_thread_and_valid_login_extends_grace_to_seven_minutes() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "crash", true);
    let crash_at = created + 10.0;
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, failing_probe(&job_id, 137));

    let first = h.engine.poll_at(crash_at).unwrap();
    assert_eq!(first["auto_stopped"], json!([]));
    assert_eq!(first["notifications_queued"], json!(1));
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(job.status, "failed");
    assert!(job.stop_pending);
    assert!(!job.warn_before_stop);
    assert_eq!(job.stop_after_ts, Some(crash_at + 420.0));
    assert_eq!(h.engine.deliver_due_notifications(crash_at).unwrap().delivered, 1);
    let delivered_job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(delivered_job.notified_event.as_deref(), Some("job_failed"));
    assert_eq!(delivered_job.notified_at, Some(crash_at));
    let row_id = h.engine.store.list_notifications().unwrap()[0].id;
    let call = h.waker.calls()[0].clone();
    assert_eq!(call.thread, TEST_THREAD_ID);
    assert!(call.message.starts_with(&format!("[fornax] #{row_id} job_failed: ")), "{}", call.message);
    assert!(call.message.contains("\nNext: "));
    let event = h.waker.find("job_failed").expect("job_failed notification");
    assert_eq!(event["job_id"], json!(job_id));
    assert_eq!(event["session"], "train-1");
    assert_eq!(event["status"], "failed");
    assert_eq!(event["accelerator"], "A100");
    assert_eq!(event["auto_stop_in_sec"], json!(420.0));
    assert_eq!(event["diagnosis"]["kind"], "host_ram_oom");

    assert!(h.engine.poll_at(crash_at + 419.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
    let late = h.engine.poll_at(crash_at + 421.0).unwrap();
    assert_eq!(late["auto_stopped"], json!(["train-1"]));
    assert_eq!(h.colab.with(|state| state.stopped.clone()), vec!["train-1".to_string()]);
}

#[test]
fn missing_login_keeps_two_minute_grace_and_leaves_notification_pending() {
    let h = harness(vec![live("train-1", "A100")]);
    h.t3_login.set(None);
    h.waker.set_default(Err(fornax::wake::WakeError::LoginMissing));
    let (job_id, created) = launch(&h, "train-1", "done", true);
    let finish_at = created + 30.0;
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));

    h.engine.poll_at(finish_at).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(job.status, "completed");
    assert_eq!(job.stop_after_ts, Some(finish_at + 120.0));
    let batch = h.engine.deliver_due_notifications(finish_at).unwrap();
    assert!(batch.waiting_for_login);
    let rows = h.engine.store.list_notifications().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].kind, "job_completed");
    assert_eq!(rows[0].attempts, 0);
    assert!(rows[0].delivered_at.is_none());
    assert!(rows[0].next_attempt_at.is_some());
    assert!(h.engine.poll_at(finish_at + 119.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
    assert_eq!(h.engine.poll_at(finish_at + 121.0).unwrap()["auto_stopped"], json!(["train-1"]));

    h.t3_login.set(Some(valid_test_login(finish_at + 200.0, 30.0)));
    h.waker.set_default(Ok(fornax::wake::Delivery::Started));
    assert_eq!(h.engine.deliver_due_notifications(finish_at + 200.0).unwrap().delivered, 1);
    let delivered = &h.engine.store.list_notifications().unwrap()[0];
    assert_eq!(delivered.delivery.as_deref(), Some("started"));
    assert_eq!(delivered.attempts, 1);
}

#[test]
fn completed_job_with_notify_thread_and_valid_login_gets_seven_minutes() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "done", true);
    let finish_at = created + 30.0;
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(finish_at).unwrap();
    h.engine.deliver_due_notifications(finish_at).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(job.stop_after_ts, Some(finish_at + 420.0));
    assert!(!job.warn_before_stop);
    assert_eq!(h.waker.find("job_completed").unwrap()["auto_stop_in_sec"], json!(420.0));
}

#[test]
fn jobs_without_auto_stop_never_stop_the_vm_but_still_notify() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "keep", false);
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(created + 30.0).unwrap();
    h.engine.deliver_due_notifications(created + 30.0).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(!job.stop_pending);
    assert_eq!(h.waker.count("job_completed"), 1);
    assert!(h.engine.poll_at(created + 5000.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
    assert!(h.waker.find("job_completed").unwrap().get("auto_stop_in_sec").is_none());
}

#[test]
fn extend_auto_stop_is_capped_at_thirty_minutes_and_warns_five_minutes_before() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "extend", true);
    let finish_at = created + 30.0;
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(finish_at).unwrap();

    let extended = h.engine.extend_auto_stop(&job_id, 99_999, finish_at + 10.0).unwrap();
    assert_eq!(extended.stop_after_ts, Some(finish_at + 10.0 + 1800.0));
    assert!(extended.warn_before_stop);
    assert_eq!(extended.auto_stop_warned_at, None);
    let again = h.engine.extend_auto_stop(&job_id, 1800, finish_at + 20.0).unwrap();
    assert_eq!(again.stop_after_ts, Some(finish_at + 20.0 + 1800.0), "extensions never stack past now+1800");
    let floor = h.engine.extend_auto_stop(&job_id, 5, finish_at + 20.0).unwrap();
    assert_eq!(floor.stop_after_ts, Some(finish_at + 20.0 + 60.0));
    assert!(!floor.warn_before_stop);
    h.engine.extend_auto_stop(&job_id, 1800, finish_at + 20.0).unwrap();

    h.engine.poll_at(finish_at + 100.0).unwrap();
    h.engine.deliver_due_notifications(finish_at + 100.0).unwrap();
    assert_eq!(h.waker.count("auto_stop_warning"), 0);
    let deadline = finish_at + 20.0 + 1800.0;
    h.engine.poll_at(deadline - 299.0).unwrap();
    h.engine.deliver_due_notifications(deadline - 299.0).unwrap();
    assert_eq!(h.waker.count("auto_stop_warning"), 1);
    let warning = h.waker.find("auto_stop_warning").unwrap();
    assert_eq!(warning["auto_stop_in_sec"], json!(299.0));
    h.engine.poll_at(deadline - 200.0).unwrap();
    h.engine.deliver_due_notifications(deadline - 200.0).unwrap();
    assert_eq!(h.waker.count("auto_stop_warning"), 1, "warning is sent once");
    assert!(h.engine.store.get_job(&job_id).unwrap().unwrap().auto_stop_warned_at.is_some());
    assert_eq!(h.engine.poll_at(deadline + 1.0).unwrap()["auto_stopped"], json!(["train-1"]));
}

#[test]
fn extend_tool_validates_range_and_requires_a_pending_stop() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, _) = launch(&h, "train-1", "extend", true);
    let too_long = call_tool(&h.engine, "fornax_job_status", &json!({"job_id": job_id, "refresh": false, "extend_auto_stop_sec": 1801}));
    assert!(too_long.is_err());
    let too_short = call_tool(&h.engine, "fornax_job_status", &json!({"job_id": job_id, "refresh": false, "extend_auto_stop_sec": 59}));
    assert!(too_short.is_err());
    let not_pending = call_tool(&h.engine, "fornax_job_status", &json!({"job_id": job_id, "refresh": false, "extend_auto_stop_sec": 600}));
    match not_pending {
        Err(fornax::errors::ToolError::Validation(error)) => assert_eq!(error.code, "no_pending_auto_stop"),
        other => panic!("expected no_pending_auto_stop, got {other:?}"),
    }
    let missing_job = call_tool(&h.engine, "fornax_job_status", &json!({"refresh": false, "extend_auto_stop_sec": 600}));
    assert!(missing_job.is_err());
}

#[test]
fn there_is_no_way_to_cancel_an_auto_stop() {
    let rendered = serde_json::to_string(&*TOOLS).unwrap();
    assert!(!rendered.contains("cancel_auto_stop"));
    assert_eq!(TOOLS.len(), 11);
    for tool in TOOLS.iter() {
        assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false), "{}", tool["name"]);
    }
    let h = harness(vec![]);
    assert!(call_tool(&h.engine, "cancel_auto_stop", &json!({})).is_err());
}

#[test]
fn idle_watchdog_flags_after_five_minutes_then_stops_after_grace() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "idle", true);
    let log = running_log(&job_id, &["step 5/100 loss=1.0"]);
    set_single_job_probe(&h, "train-1", gpu_probe(1.0, 4_000.0, 81_920.0, 5.0, json!({})), &job_id, job_probe(true, &log));

    h.engine.poll_at(created + 170.0).unwrap();
    h.engine.poll_at(created + 200.0).unwrap();
    h.engine.poll_at(created + 260.0).unwrap();
    h.engine.poll_at(created + 500.0).unwrap();
    h.engine.deliver_due_notifications(created + 500.0).unwrap();
    assert_eq!(h.waker.count("idle_job_detected"), 0);
    let flagged_at = created + 561.0;
    h.engine.poll_at(flagged_at).unwrap();
    h.engine.deliver_due_notifications(flagged_at).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(job.alerts.contains(&"idle_job_detected".to_string()));
    assert!(job.stop_pending);
    assert_eq!(job.stop_after_ts, Some(flagged_at + 420.0));
    assert!(!job.warn_before_stop);
    assert_eq!(h.waker.count("idle_job_detected"), 1);
    assert_eq!(job.status, "running");

    h.engine.poll_at(flagged_at + 100.0).unwrap();
    h.engine.deliver_due_notifications(flagged_at + 100.0).unwrap();
    assert_eq!(h.waker.count("idle_job_detected"), 1, "advisory notification fires once per idle episode");
    assert_eq!(h.engine.poll_at(flagged_at + 421.0).unwrap()["auto_stopped"], json!(["train-1"]));
}

#[test]
fn idle_watchdog_recovers_when_load_returns_before_the_deadline() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "recover", true);
    let log = running_log(&job_id, &["step 5/100 loss=1.0"]);
    set_single_job_probe(&h, "train-1", gpu_probe(1.0, 4_000.0, 81_920.0, 5.0, json!({})), &job_id, job_probe(true, &log));
    h.engine.poll_at(created + 200.0).unwrap();
    h.engine.poll_at(created + 260.0).unwrap();
    h.engine.poll_at(created + 561.0).unwrap();
    assert!(h.engine.store.get_job(&job_id).unwrap().unwrap().stop_pending);

    set_single_job_probe(&h, "train-1", gpu_probe(85.0, 60_000.0, 81_920.0, 50.0, json!({})), &job_id, job_probe(true, &log));
    let recovered_at = created + 600.0;
    h.engine.poll_at(recovered_at).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(!job.stop_pending);
    assert_eq!(job.idle_since_ts, None);
    assert_eq!(job.stop_after_ts, None);
    assert!(!job.alerts.contains(&"idle_job_detected".to_string()));
    assert!(h.engine.poll_at(created + 561.0 + 500.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
}

#[test]
fn progress_resuming_also_clears_idle_state() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "progress", true);
    let idle_probe = gpu_probe(1.0, 4_000.0, 81_920.0, 5.0, json!({}));
    let first_log = running_log(&job_id, &["step 5/100 loss=1.0"]);
    set_single_job_probe(&h, "train-1", idle_probe.clone(), &job_id, job_probe(true, &first_log));
    h.engine.poll_at(created + 200.0).unwrap();
    h.engine.poll_at(created + 260.0).unwrap();
    assert!(h.engine.store.get_job(&job_id).unwrap().unwrap().idle_since_ts.is_some());
    let next_log = running_log(&job_id, &["step 6/100 loss=0.9"]);
    set_single_job_probe(&h, "train-1", idle_probe, &job_id, job_probe(true, &next_log));
    h.engine.poll_at(created + 300.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().idle_since_ts, None);
}

#[test]
fn idle_watchdog_opt_out_and_non_auto_stop_jobs() {
    let h = harness(vec![live("train-1", "A100")]);
    let opted_out = h
        .engine
        .launch_job(LaunchArgs {
            session: "train-1".to_string(),
            name: "optout".to_string(),
            command: "python x.py".to_string(),
            auto_stop: true,
            disable_idle_watchdog: true,
            ..Default::default()
        })
        .unwrap();
    let job_id = opted_out["job"]["job_id"].as_str().unwrap().to_string();
    let created = opted_out["job"]["created_at"].as_f64().unwrap();
    assert_eq!(opted_out["job"]["disable_idle_watchdog"], json!(true));
    let log = running_log(&job_id, &["step 5/100 loss=1.0"]);
    set_single_job_probe(&h, "train-1", gpu_probe(1.0, 4_000.0, 81_920.0, 5.0, json!({})), &job_id, job_probe(true, &log));
    for offset in [200.0, 260.0, 600.0, 1200.0] {
        h.engine.poll_at(created + offset).unwrap();
    }
    h.engine.deliver_due_notifications(created + 1200.0).unwrap();
    assert_eq!(h.waker.count("idle_job_detected"), 0);
    assert!(!h.engine.store.get_job(&job_id).unwrap().unwrap().stop_pending);

    let h2 = harness(vec![live("train-1", "A100")]);
    let (job2, created2) = launch(&h2, "train-1", "manual", false);
    let log2 = running_log(&job2, &["step 5/100 loss=1.0"]);
    set_single_job_probe(&h2, "train-1", gpu_probe(1.0, 4_000.0, 81_920.0, 5.0, json!({})), &job2, job_probe(true, &log2));
    for offset in [200.0, 260.0, 600.0] {
        h2.engine.poll_at(created2 + offset).unwrap();
    }
    h2.engine.deliver_due_notifications(created2 + 600.0).unwrap();
    assert_eq!(h2.waker.count("idle_job_detected"), 1);
    assert!(!h2.engine.store.get_job(&job2).unwrap().unwrap().stop_pending, "advisory only without auto_stop");
}

fn feed_losses(h: &Harness, job_id: &str, created: f64, losses: &[f64]) {
    for (index, loss) in losses.iter().enumerate() {
        let step = index + 1;
        let log = running_log(job_id, &[&format!("step {step}/1000 loss={loss}")]);
        set_single_job_probe(h, "train-1", busy_gpu(json!({})), job_id, job_probe(true, &log));
        h.engine.poll_at(created + 10.0 + index as f64 * 5.0).unwrap();
    }
}

#[test]
fn divergence_watchdog_one_time_outbox_event_on_spike_nan_and_plateau() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "spike", true);
    feed_losses(&h, &job_id, created, &[1.0, 0.9, 0.8, 0.7, 2.5, 2.6, 2.7, 2.8, 2.9]);
    h.engine.deliver_due_notifications(created + 90.0).unwrap();
    assert_eq!(h.waker.count("training_diverged"), 1);
    feed_losses(&h, &job_id, created + 100.0, &[3.0, 3.1]);
    h.engine.deliver_due_notifications(created + 200.0).unwrap();
    assert_eq!(h.waker.count("training_diverged"), 1, "one-time");
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(job.alerts.contains(&"training_diverged".to_string()));
    assert_eq!(job.status, "running");
    assert!(!job.stop_pending);
    assert!(h.colab.with(|state| state.stopped.is_empty()));

    let h2 = harness(vec![live("train-1", "A100")]);
    let (nan_job, nan_created) = launch(&h2, "train-1", "nan", true);
    let log = running_log(&nan_job, &["step 3/100 loss: nan"]);
    set_single_job_probe(&h2, "train-1", busy_gpu(json!({})), &nan_job, job_probe(true, &log));
    h2.engine.poll_at(nan_created + 10.0).unwrap();
    h2.engine.deliver_due_notifications(nan_created + 10.0).unwrap();
    assert_eq!(h2.waker.count("training_diverged"), 1);
    assert_eq!(h2.waker.find("training_diverged").unwrap()["reason"], "non_finite_loss");

    let h3 = harness(vec![live("train-1", "A100")]);
    let (flat_job, flat_created) = launch(&h3, "train-1", "flat", true);
    let mut losses = vec![2.0, 1.5, 1.2, 1.0];
    losses.extend(std::iter::repeat_n(1.0, 15));
    feed_losses(&h3, &flat_job, flat_created, &losses);
    h3.engine.deliver_due_notifications(flat_created + 200.0).unwrap();
    assert_eq!(h3.waker.count("training_diverged"), 1);
    assert_eq!(h3.waker.find("training_diverged").unwrap()["reason"], "loss_plateau");
}

#[test]
fn efficiency_advisor_is_advisory_and_notifies_once_per_alert() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "slow", true);
    let mut now = created + 181.0;
    for step in 0..90 {
        let log = running_log(&job_id, &[&format!("step {step}/10000 loss=1.5")]);
        set_single_job_probe(
            &h,
            "train-1",
            gpu_probe(25.0, 17_000.0, 81_920.0, 30.0, json!({})),
            &job_id,
            job_probe(true, &log),
        );
        h.engine.poll_at(now).unwrap();
        now += 5.0;
    }
    h.engine.deliver_due_notifications(now).unwrap();
    assert_eq!(h.waker.count("low_gpu_utilization"), 1);
    assert_eq!(h.waker.count("low_vram_underuse"), 1);
    let notification = h.waker.find("low_gpu_utilization").unwrap();
    assert_eq!(notification["efficiency_hint"]["kind"], "underutilized_vram_and_compute");
    assert!(notification["efficiency_hint"]["recommendations"].as_array().unwrap().len() >= 2);

    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(job.alerts.contains(&"low_gpu_utilization".to_string()));
    assert!(job.alerts.contains(&"low_vram_underuse".to_string()));
    assert!(job.efficiency.hint.is_some());
    assert!(!job.stop_pending, "advisory only");
    assert_eq!(job.status, "running");
    assert!(h.colab.with(|state| state.stopped.is_empty()));
    let status = call_tool(&h.engine, "fornax_job_status", &json!({"job_id": job_id, "refresh": false})).unwrap();
    assert_eq!(status["efficiency_hint"]["kind"], "underutilized_vram_and_compute");

    let compact = call_tool(&h.engine, "fornax_overview", &json!({})).unwrap();
    let job_entry = &compact["jobs"][0];
    assert!(job_entry["al"].as_array().unwrap().contains(&json!("low_gpu_utilization")));
    assert_eq!(job_entry["eff"]["kind"], "underutilized_vram_and_compute");

    set_single_job_probe(&h, "train-1", gpu_probe(25.0, 17_000.0, 81_920.0, 30.0, json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(now + 10.0).unwrap();
    let archive = std::fs::read_to_string(fornax::experiments::experiment_file(&h.engine.cfg.experiments_dir(), now + 10.0)).unwrap();
    let line: Value = serde_json::from_str(archive.lines().last().unwrap()).unwrap();
    assert_eq!(line["event"], "job_completed");
    assert_eq!(line["efficiency_hint"]["kind"], "underutilized_vram_and_compute");
}

#[test]
fn efficiency_advisor_ignores_well_utilized_and_non_gpu_sessions() {
    let h = harness(vec![live("train-1", "A100"), live("cpu-1", "CPU")]);
    let (job_id, created) = launch(&h, "train-1", "fast", true);
    let mut now = created + 181.0;
    for step in 0..90 {
        let log = running_log(&job_id, &[&format!("step {step}/10000 loss=1.5")]);
        set_single_job_probe(&h, "train-1", gpu_probe(92.0, 70_000.0, 81_920.0, 30.0, json!({})), &job_id, job_probe(true, &log));
        h.engine.poll_at(now).unwrap();
        now += 5.0;
    }
    h.engine.deliver_due_notifications(now).unwrap();
    assert_eq!(h.waker.count("low_gpu_utilization"), 0);
    assert_eq!(h.waker.count("low_vram_underuse"), 0);
    assert!(h.engine.store.get_job(&job_id).unwrap().unwrap().efficiency.hint.is_none());
}

#[test]
fn multi_job_probe_transient_list_failure_and_crash_auto_stop() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_a, created_a) = launch(&h, "train-1", "job-a", true);
    let (job_b, _) = launch(&h, "train-1", "job-b", true);
    let base = created_a.max(h.engine.store.get_job(&job_b).unwrap().unwrap().created_at);

    h.colab.with(|state| state.sessions_ok = false);
    h.engine.poll_at(base + 1.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_a).unwrap().unwrap().status, "running");

    h.colab.with(|state| state.sessions_ok = true);
    h.colab.set_probe(
        "train-1",
        gpu_probe(
            92.0,
            32_000.0,
            40_960.0,
            40.0,
            json!({
                job_a.clone(): finished_probe(&job_a),
                job_b.clone(): job_probe(true, &running_log(&job_b, &["step 10/100 loss=2.1"])),
            }),
        ),
    );
    h.engine.poll_at(base + 10.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_a).unwrap().unwrap().status, "completed");
    assert_eq!(h.engine.store.get_job(&job_b).unwrap().unwrap().status, "running");
    assert!(h.colab.with(|state| state.stopped.is_empty()));
    assert!(h.engine.poll_at(base + 2000.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty(), "a running job blocks the stop");

    h.colab.with(|state| state.stop_ok = false);
    h.colab.set_probe(
        "train-1",
        gpu_probe(92.0, 32_000.0, 40_960.0, 40.0, json!({job_b.clone(): failing_probe(&job_b, 137)})),
    );
    h.engine.poll_at(base + 2010.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_b).unwrap().unwrap().status, "failed");
    h.engine.poll_at(base + 2600.0).unwrap();
    assert!(h.colab.with(|state| state.stopped.is_empty()), "stop failure keeps the pending stop");

    h.colab.with(|state| state.stop_ok = true);
    let retry = h.engine.poll_at(base + 2700.0).unwrap();
    assert_eq!(retry["auto_stopped"], json!(["train-1"]));
    let refreshed = h.engine.store.get_job(&job_b).unwrap().unwrap();
    assert!(!refreshed.stop_pending);
}

#[test]
fn launching_clears_pending_stop_and_failure_restores_it() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "first", true);
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));
    let finish_at = created + 20.0;
    h.engine.poll_at(finish_at).unwrap();
    let pending = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(pending.stop_pending);
    let deadline = pending.stop_after_ts.unwrap();

    h.colab.with(|state| state.exec_ok = false);
    let failed = h.engine.launch_job(LaunchArgs {
        session: "train-1".to_string(),
        name: "second".to_string(),
        command: "python second.py".to_string(),
        auto_stop: true,
        ..Default::default()
    });
    assert!(failed.is_err());
    let restored = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(restored.stop_pending);
    assert_eq!(restored.stop_after_ts, Some(deadline));

    h.colab.with(|state| state.exec_ok = true);
    let (second, _) = launch(&h, "train-1", "second", true);
    let cleared = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert!(!cleared.stop_pending);
    assert!(h.engine.poll_at(deadline + 10.0).unwrap()["auto_stopped"].as_array().unwrap().is_empty());
    assert!(h.engine.store.get_job(&second).unwrap().is_some());
}

#[test]
fn launch_rejects_unknown_session_and_bad_input_before_touching_the_vm() {
    let h = harness(vec![live("live-a100", "A100")]);
    match h.engine.launch_job(LaunchArgs {
        session: "ghost-vm".to_string(),
        name: "j1".to_string(),
        command: "echo hi".to_string(),
        ..Default::default()
    }) {
        Err(fornax::errors::ToolError::Validation(error)) => {
            assert_eq!(error.code, "session_not_found");
            assert_eq!(error.allowed, json!(["live-a100"]));
        }
        other => panic!("expected session_not_found, got {other:?}"),
    }
    for pattern in ["[unclosed", "train\\.py|", "(a+)+$"] {
        let result = h.engine.launch_job(LaunchArgs {
            session: "live-a100".to_string(),
            name: "j".to_string(),
            command: "echo hi".to_string(),
            proc_pattern: pattern.to_string(),
            ..Default::default()
        });
        match result {
            Err(fornax::errors::ToolError::Validation(error)) => assert_eq!(error.invalid_field, "proc_pattern"),
            other => panic!("expected proc_pattern error, got {other:?}"),
        }
    }
    assert_eq!(h.colab.with(|state| state.launch_scripts.len()), 0);
}

#[test]
fn missing_probe_requires_two_misses_after_grace_window() {
    let h = harness(vec![live("g4-vm", "G4")]);
    let (job_id, created) = launch(&h, "g4-vm", "s2-v2-run", true);
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().launcher_pid, Some(4321));
    let dead = job_probe(false, &[]);
    set_single_job_probe(&h, "g4-vm", gpu_probe(50.0, 1.0, 100.0, 50.0, json!({})), &job_id, dead.clone());
    h.engine.poll_at(created + 5.0).unwrap();
    h.engine.poll_at(created + 10.0).unwrap();
    let within_grace = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(within_grace.status, "running");
    assert_eq!(within_grace.missed_probes, 2);
    assert!(!within_grace.stop_pending);

    set_single_job_probe(&h, "g4-vm", gpu_probe(50.0, 1.0, 100.0, 50.0, json!({})), &job_id, job_probe(true, &[]));
    h.engine.poll_at(created + 20.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().missed_probes, 0);

    set_single_job_probe(&h, "g4-vm", gpu_probe(50.0, 1.0, 100.0, 50.0, json!({})), &job_id, dead);
    h.engine.poll_at(created + 120.0).unwrap();
    assert_eq!(h.engine.store.get_job(&job_id).unwrap().unwrap().status, "running");
    h.engine.poll_at(created + 130.0).unwrap();
    let failed = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(failed.status, "failed");
    assert!(failed.stop_pending);
    assert!(failed.alerts.contains(&"process_exited_without_marker".to_string()));
    h.engine.deliver_due_notifications(created + 130.0).unwrap();
    assert_eq!(h.waker.count("job_failed"), 1);
}

#[test]
fn session_loss_marks_jobs_session_lost_and_clears_pending_state() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "lost", true);
    h.colab.with(|state| state.sessions.clear());
    h.engine.poll_at(created + 10.0).unwrap();
    let job = h.engine.store.get_job(&job_id).unwrap().unwrap();
    assert_eq!(job.status, "session_lost");
    assert!(!job.stop_pending);
}

#[test]
fn poll_interval_adapts_to_activity() {
    let idle = Activity::default();
    assert_eq!(poll_interval_for(&idle), 300);
    assert_eq!(poll_interval_for(&Activity { active_vms: 1, ..idle }), 60);
    assert_eq!(poll_interval_for(&Activity { active_vms: 1, pending_stops: 1, ..idle }), 15);
    assert_eq!(poll_interval_for(&Activity { queued_waits: 1, ..idle }), 15);
    assert_eq!(poll_interval_for(&Activity { running_jobs: 1, active_vms: 1, pending_stops: 2, queued_waits: 3 }), 5);

    let h = harness(vec![live("train-1", "A100")]);
    assert_eq!(h.engine.desired_poll_interval().unwrap(), 300);
    h.engine.poll_at(1000.0).unwrap();
    assert_eq!(h.engine.desired_poll_interval().unwrap(), 60);
    let (job_id, created) = launch(&h, "train-1", "j", true);
    assert_eq!(h.engine.desired_poll_interval().unwrap(), 5);
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(created + 10.0).unwrap();
    assert_eq!(h.engine.desired_poll_interval().unwrap(), 15);
}

#[test]
fn usage_is_polled_at_most_every_two_minutes() {
    let h = harness(vec![live("train-1", "A100")]);
    let (_, created) = launch(&h, "train-1", "j", true);
    for offset in [0.0, 5.0, 10.0, 60.0, 119.0] {
        h.engine.poll_at(created + offset).unwrap();
    }
    assert_eq!(h.colab.with(|state| state.usage_calls), 1);
    h.engine.poll_at(created + 125.0).unwrap();
    assert_eq!(h.colab.with(|state| state.usage_calls), 2);
}

#[test]
fn idle_vm_probes_are_throttled_to_once_a_minute() {
    let h = harness(vec![live("train-1", "A100")]);
    h.engine.poll_at(1000.0).unwrap();
    let after_first = h.colab.with(|state| state.exec_calls);
    h.engine.poll_at(1015.0).unwrap();
    assert_eq!(h.colab.with(|state| state.exec_calls), after_first);
    h.engine.poll_at(1061.0).unwrap();
    assert_eq!(h.colab.with(|state| state.exec_calls), after_first + 1);
}

#[test]
fn experiment_archive_is_private_and_scrubbed() {
    use std::os::unix::fs::PermissionsExt;
    let h = harness(vec![live("train-1", "A100")]);
    let launched = h
        .engine
        .launch_job(LaunchArgs {
            session: "train-1".to_string(),
            name: "secret".to_string(),
            command: "HF_TOKEN=hf_1234567890abcdefghij123456 python train.py".to_string(),
            auto_stop: true,
            ..Default::default()
        })
        .unwrap();
    let job_id = launched["job"]["job_id"].as_str().unwrap().to_string();
    let created = launched["job"]["created_at"].as_f64().unwrap();
    let log = vec![format!("__FORNAX_START__:{job_id}"), "CUDA out of memory".to_string(), format!("__FORNAX_FAILED__:{job_id}:1")];
    set_single_job_probe(&h, "train-1", busy_gpu(json!({})), &job_id, job_probe(false, &log));
    h.engine.poll_at(created + 10.0).unwrap();

    let dir = h.engine.cfg.experiments_dir();
    let file = fornax::experiments::experiment_file(&dir, created + 10.0);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(!text.contains("hf_1234567890"));
    let record: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(record["event"], "job_failed");
    assert_eq!(record["diagnosis"]["kind"], "cuda_oom");
    assert_eq!(record["job_id"], json!(job_id));
    assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
}
