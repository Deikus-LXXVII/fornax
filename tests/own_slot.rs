mod common;

use common::*;
use fornax::colab::CreateOutcome;
use fornax::store::{Store, WaitRow};
use fornax::tools::{call_tool, run_sync_wait};
use fornax::waiter::{wait_for_runtime, WaitRequest};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;

const DAY_SEC: f64 = 86_400.0;

fn queue_wait(h: &Harness, tiers: &[&str], max_wait_sec: i64, first_answers: Vec<CreateOutcome>) -> WaitRow {
    let tiers: Vec<String> = tiers.iter().map(|tier| tier.to_string()).collect();
    h.colab.with(|state| state.create_seq.extend(first_answers));
    let queued = h.engine.enqueue_wait("waiting", &tiers, false, max_wait_sec, 10, 1000.0).unwrap();
    current(h, queued["wait_id"].as_str().unwrap())
}

fn current(h: &Harness, wait_id: &str) -> WaitRow {
    h.engine.store.get_wait(wait_id).unwrap().unwrap()
}

fn create_calls(h: &Harness) -> usize {
    h.colab.with(|state| state.create_calls.len())
}

fn tier_stats(summary: &Value, tier: &str) -> Value {
    summary["tiers"].as_array().unwrap().iter().find(|entry| entry["accelerator"] == tier).cloned().unwrap_or(Value::Null)
}

#[test]
fn a_wait_blocked_by_our_own_vm_keeps_its_time_and_continues_when_that_vm_stops() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4", "A100"], 100, vec![too_many_sessions(), too_many_sessions()]);
    let created = wait.created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    assert_eq!(create_calls(&h), 2);
    assert_eq!(current(&h, &wait.wait_id).to_json()["held_by"], json!([{"session": "other-job", "accelerator": "T4"}]));

    h.engine.process_queue_at(created + 50.0).unwrap();
    h.engine.process_queue_at(created + 500.0).unwrap();
    assert_eq!(create_calls(&h), 2, "no useless requests while our own VM holds the slot");
    assert_eq!(current(&h, &wait.wait_id).status, "queued", "the deadline does not run while the wait is held");

    h.engine.stop_session("other-job", created + 501.0).unwrap();
    h.engine.process_queue_at(created + 502.0).unwrap();
    let done = current(&h, &wait.wait_id);
    assert_eq!(done.status, "allocated", "the stop makes the wait due at once");
    assert_eq!(done.allocated_tier.as_deref(), Some("L4"));
}

#[test]
fn a_released_wait_gets_exactly_the_time_it_had_left() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions(), busy("HTTP 503"), busy("HTTP 503")]);
    let created = wait.created_at;
    h.engine.process_queue_at(created + 10.0).unwrap();
    h.engine.stop_session("other-job", created + 510.0).unwrap();
    h.engine.process_queue_at(created + 510.0).unwrap();
    let released = current(&h, &wait.wait_id);
    assert_eq!(released.to_json()["held_by"], Value::Null);
    assert_eq!(released.deadline_at, created + 600.0);
    h.engine.process_queue_at(created + 595.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "queued");
    h.engine.process_queue_at(created + 611.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "timed_out");
}

#[test]
fn a_vm_that_disappears_without_a_fornax_stop_also_releases_the_wait() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    h.colab.with(|state| state.sessions.clear());
    h.engine.process_queue_at(wait.created_at + 300.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "allocated");
}

#[test]
fn a_held_wait_asks_colab_again_every_fifteen_minutes() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions(), too_many_sessions()]);
    let created = wait.created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.engine.process_queue_at(created + 899.0).unwrap();
    assert_eq!(create_calls(&h), 1);
    h.engine.process_queue_at(created + 910.0).unwrap();
    assert_eq!(create_calls(&h), 2);
    assert_eq!(current(&h, &wait.wait_id).status, "queued");
    h.engine.process_queue_at(created + 1820.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "allocated", "Colab allows a second VM again");
}

#[test]
fn a_wait_is_not_held_when_colab_reports_a_real_shortage_or_no_vm_is_ours() {
    let shortage = harness(vec![live("other-job", "T4")]);
    let mixed = queue_wait(&shortage, &["L4", "v6e1"], 100, vec![too_many_sessions(), busy("HTTP 503")]);
    shortage.engine.process_queue_at(mixed.created_at + 1.0).unwrap();
    assert_eq!(current(&shortage, &mixed.wait_id).to_json()["held_by"], Value::Null);

    let empty = harness(vec![]);
    let alone = queue_wait(&empty, &["L4"], 100, vec![too_many_sessions()]);
    empty.engine.process_queue_at(alone.created_at + 1.0).unwrap();
    assert_eq!(current(&empty, &alone.wait_id).to_json()["held_by"], Value::Null);
    empty.engine.process_queue_at(alone.created_at + 101.0).unwrap();
    assert_eq!(current(&empty, &alone.wait_id).status, "timed_out");
}

#[test]
fn a_failed_session_listing_keeps_the_wait_held() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    h.colab.with(|state| state.sessions_ok = false);
    h.engine.process_queue_at(wait.created_at + 300.0).unwrap();
    assert_eq!(create_calls(&h), 1);
    assert_eq!(current(&h, &wait.wait_id).status, "queued");
}

#[test]
fn a_wait_cannot_be_held_for_more_than_one_day() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    h.colab.with(|state| state.sessions_ok = false);
    h.engine.process_queue_at(wait.created_at + DAY_SEC + 99.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "queued");
    h.engine.process_queue_at(wait.created_at + DAY_SEC + 110.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "timed_out");
    assert_eq!(create_calls(&h), 1);
}

#[test]
fn overview_names_the_vm_that_holds_the_slot() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    let overview = call_tool(&h.engine, "fornax_overview", &json!({})).unwrap();
    assert_eq!(overview["q"][0]["held_by"], json!(["other-job"]));
}

#[test]
fn a_synchronous_wait_returns_at_once_and_names_the_vm() {
    let h = harness(vec![live("other-job", "T4")]);
    h.colab.with(|state| state.create_seq.push_back(too_many_sessions()));
    let result = run_sync_wait(&h.engine, "waiting", &["L4".to_string()], false, 900, 10).unwrap();
    assert_eq!(result["allocated"], json!(false));
    assert_eq!(result["held_by"], json!([{"session": "other-job", "accelerator": "T4"}]));
    assert!(result["hint"].as_str().unwrap().contains("async_wait=true"));
    assert_eq!(create_calls(&h), 1);
}

#[test]
fn capacity_statistics_leave_out_refusals_caused_by_our_own_vm() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions(), busy("HTTP 503")]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    h.engine.stop_session("other-job", wait.created_at + 20.0).unwrap();
    h.engine.process_queue_at(wait.created_at + 21.0).unwrap();
    h.engine.process_queue_at(wait.created_at + 40.0).unwrap();
    let summary = h.engine.store.capacity_summary(168, fornax::util::now_ts()).unwrap();
    let l4 = tier_stats(&summary, "L4");
    assert_eq!((l4["attempts"].clone(), l4["successes"].clone(), l4["busy_hits"].clone()), (json!(2), json!(1), json!(1)));
    assert_eq!(summary["own_vm_refusals"], json!(1));
}

#[test]
fn rows_written_before_the_upgrade_are_classified_too() {
    let directory = TempDir::new("old-capacity-rows");
    let path = directory.path.join("state.sqlite");
    let old = rusqlite::Connection::open(&path).unwrap();
    old.execute_batch(
        "create table capacity_events(id integer primary key autoincrement, ts real not null, hour_utc int not null,
            accelerator text not null, success int not null, capacity_limited int not null, wait_sec real not null default 0,
            session_name text, note text);
         insert into capacity_events(ts, hour_utc, accelerator, success, capacity_limited, note) values
            (1000, 0, 'L4', 0, 1, 'fornax-refusal {\"status\": 412, \"body\": \"x\"}'),
            (1001, 0, 'L4', 0, 1, '[colab] Allocation refused (precondition failed). This can mean'),
            (1002, 0, 'L4', 0, 1, 'HTTP 503 Service Unavailable'),
            (1003, 0, 'L4', 1, 0, 'allocated');",
    )
    .unwrap();
    drop(old);
    let store = Store::open(&path).unwrap();
    let summary = store.capacity_summary(1, 2000.0).unwrap();
    assert_eq!(tier_stats(&summary, "L4")["attempts"], json!(2));
    assert_eq!(summary["own_vm_refusals"], json!(2));

    let older_binary = rusqlite::Connection::open(&path).unwrap();
    older_binary
        .execute(
            "insert into capacity_events(ts, hour_utc, accelerator, success, capacity_limited, note)
             values(1004, 0, 'L4', 0, 1, 'fornax-refusal {\"status\": 412}')",
            [],
        )
        .unwrap();
    let summary = store.capacity_summary(1, 2000.0).unwrap();
    assert_eq!(tier_stats(&summary, "L4")["attempts"], json!(2));
    assert_eq!(summary["own_vm_refusals"], json!(3));
}

#[test]
fn l4_is_asked_before_the_scarce_gpus_when_the_caller_accepts_it() {
    let h = harness(vec![]);
    let requested = |tiers: Value| {
        call_tool(&h.engine, "fornax_wait_gpu", &json!({"session": "waiting", "tiers": tiers})).unwrap()["requested"]["tiers"].clone()
    };
    assert_eq!(requested(json!(["G4", "A100", "H100", "L4"])), json!(["L4", "G4", "A100", "H100"]));
    assert_eq!(requested(json!(["T4", "A100", "L4"])), json!(["T4", "L4", "A100"]));
    assert_eq!(requested(json!(["L4", "T4"])), json!(["L4", "T4"]));
    assert_eq!(requested(json!(["T4", "L4"])), json!(["T4", "L4"]));
    assert_eq!(requested(json!(["G4", "A100"])), json!(["G4", "A100"]));
}

#[test]
fn a_quota_refusal_fails_the_wait_even_when_its_status_is_412() {
    for sessions in [vec![], vec![live("cpu-box", "CPU")]] {
        let h = harness(sessions);
        let quota = CreateOutcome { quota_exceeded: true, capacity_limited: false, ..too_many_sessions() };
        let wait = queue_wait(&h, &["L4"], 100, vec![quota]);
        h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
        let failed = current(&h, &wait.wait_id);
        assert_eq!(failed.status, "failed");
        assert!(failed.error.unwrap().starts_with("quota_exceeded"));
    }
}

#[test]
fn a_412_without_any_vm_of_ours_counts_as_missing_capacity() {
    let h = harness(vec![]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    let summary = h.engine.store.capacity_summary(168, fornax::util::now_ts()).unwrap();
    assert_eq!(summary["own_vm_refusals"], json!(0));
    assert_eq!(tier_stats(&summary, "L4")["busy_hits"], json!(1));
}

#[test]
fn a_synchronous_wait_reuses_its_own_session_that_appears_between_rounds() {
    let h = harness(vec![]);
    h.colab.with(|state| state.create_seq.extend([busy("HTTP 503"), too_many_sessions()]));
    let request = WaitRequest { session: "waiting", tiers: &["L4".to_string()], high_mem: false, max_wait_sec: 900.0, poll_interval_sec: 10.0 };
    let colab = Arc::clone(&h.colab);
    let mut appear = |_: Duration| colab.with(|state| state.sessions = vec![live("waiting", "L4")]);
    let result = wait_for_runtime(h.colab.as_ref(), h.engine.store.as_ref(), &request, &mut appear).unwrap();
    assert_eq!((result["allocated"].clone(), result["reused"].clone()), (json!(true), json!(true)));
    assert_eq!(create_calls(&h), 1);
}

#[test]
fn slow_refusals_do_not_use_up_the_deadline() {
    let h = harness(vec![live("other-job", "T4")]);
    h.colab.with(|state| state.create_hook = Some(Arc::new(|| std::thread::sleep(Duration::from_millis(1100)))));
    let wait = queue_wait(&h, &["L4", "A100"], 2, vec![too_many_sessions(), too_many_sessions(), too_many_sessions(), too_many_sessions()]);
    let created = wait.created_at;
    h.engine.process_queue_at(created + 1.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "queued");
    h.engine.process_queue_at(created + 1000.0).unwrap();
    let rechecked = current(&h, &wait.wait_id);
    assert_eq!(create_calls(&h), 4);
    assert_eq!(rechecked.status, "queued");
    assert_eq!(rechecked.deadline_with_hold(created + 1100.0), created + 1101.0);
}

#[test]
fn a_vm_that_stops_during_the_refused_request_makes_the_wait_due_at_once() {
    for (vm_is_known, stop_clock) in [(true, 1.5), (true, 0.5), (false, 1.5)] {
        let h = harness(vec![live("other-job", "T4")]);
        let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
        let created = wait.created_at;
        if vm_is_known {
            h.engine.poll_at(created).unwrap();
        }
        let engine = Arc::clone(&h.engine);
        h.colab.with(|state| {
            state.create_hook = Some(Arc::new(move || {
                engine.stop_session("other-job", created + stop_clock).unwrap();
            }))
        });
        h.engine.process_queue_at(created + 1.0).unwrap();
        h.colab.with(|state| state.create_hook = None);
        h.engine.process_queue_at(created + 2.0).unwrap();
        assert_eq!(current(&h, &wait.wait_id).status, "allocated", "known={vm_is_known} stop_clock={stop_clock}");
    }
}

#[test]
fn a_stop_during_the_request_is_seen_after_one_failed_session_list() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    let created = wait.created_at;
    let engine = Arc::clone(&h.engine);
    let colab = Arc::clone(&h.colab);
    h.colab.with(|state| {
        state.create_hook = Some(Arc::new(move || {
            engine.stop_session("other-job", created + 1.5).unwrap();
            colab.with(|state| state.sessions_ok = false);
        }))
    });
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.colab.with(|state| {
        state.create_hook = None;
        state.sessions_ok = true;
    });
    h.engine.process_queue_at(created + 2.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "allocated");
}

#[test]
fn a_lasting_session_list_failure_does_not_repeat_the_request() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    let created = wait.created_at;
    let colab = Arc::clone(&h.colab);
    h.colab.with(|state| {
        state.create_hook = Some(Arc::new(move || colab.with(|state| state.sessions_ok = false)))
    });
    for second in 1..9 {
        h.engine.process_queue_at(created + f64::from(second)).unwrap();
    }
    assert_eq!(create_calls(&h), 1);
    assert_eq!(h.colab.with(|state| state.list_calls), 3);
    assert!(current(&h, &wait.wait_id).hold.is_some());
}

#[test]
fn a_refusal_known_only_from_its_message_is_counted_as_ours() {
    let h = harness(vec![live("other-job", "T4")]);
    let message = "[colab] Allocation refused (precondition failed).";
    let refusal = CreateOutcome { capacity_limited: false, ..busy(message) };
    let wait = queue_wait(&h, &["L4"], 100, vec![refusal]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    assert!(current(&h, &wait.wait_id).hold.is_some());
    let summary = h.engine.store.capacity_summary(168, fornax::util::now_ts()).unwrap();
    assert_eq!(summary["own_vm_refusals"], json!(1));
}

#[test]
fn a_vm_listed_as_stopped_makes_the_wait_due_at_once() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    let created = wait.created_at;
    h.engine.poll_at(created).unwrap();
    h.engine.process_queue_at(created + 1.0).unwrap();
    h.colab.with(|state| state.sessions[0].status = "stopped".to_string());
    h.engine.poll_at(created + 2.0).unwrap();
    h.engine.process_queue_at(created + 3.0).unwrap();
    assert_eq!(current(&h, &wait.wait_id).status, "allocated");
}

#[test]
fn a_wait_that_timed_out_no_longer_names_a_holder() {
    let h = harness(vec![live("other-job", "T4")]);
    let wait = queue_wait(&h, &["L4"], 100, vec![too_many_sessions()]);
    h.engine.process_queue_at(wait.created_at + 1.0).unwrap();
    h.engine.process_queue_at(wait.created_at + DAY_SEC + 110.0).unwrap();
    let settled = current(&h, &wait.wait_id);
    assert_eq!(settled.status, "timed_out");
    assert_eq!(settled.to_json()["held_by"], Value::Null);
}
