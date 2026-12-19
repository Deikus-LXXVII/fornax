mod common;

use common::*;
use fornax::colab::{parse_sessions_output, LiveSession};
use fornax::tools::run_sync_wait;

fn capacity_notes(h: &Harness) -> Vec<(String, i64, String)> {
    let conn = rusqlite::Connection::open(h.dir.path.join("data").join("state.sqlite")).unwrap();
    let mut statement = conn.prepare("select accelerator, success, note from capacity_events order by id").unwrap();
    statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn notes(h: &Harness) -> Vec<String> {
    capacity_notes(h).into_iter().map(|(_, _, note)| note).collect()
}

fn timeout_leaving(h: &Harness, own: Option<LiveSession>, others: Vec<LiveSession>) {
    h.colab.with(|state| {
        state.create_seq.push_back(create_timeout());
        state.own_on_create = own;
        state.appear_on_create.extend(others);
    });
}

fn queue_one_attempt(h: &Harness, session: &str, tiers: &[&str]) {
    let tiers: Vec<String> = tiers.iter().map(|tier| tier.to_string()).collect();
    let wait = h.engine.enqueue_wait(session, &tiers, false, 600, 10, 0.0).unwrap();
    let row = h.engine.store.get_wait(wait["wait_id"].as_str().unwrap()).unwrap().unwrap();
    h.engine.process_queue_at(row.created_at + 1.0).unwrap();
}

#[test]
fn colab_sessions_output_keeps_each_orphan_with_its_endpoint() {
    let sessions = parse_sessions_output(
        "[?] gpu-l4-s-one | Hardware: L4 | Shape: Standard | Variant: GPU\n\
         [?] gpu-t4-s-two | Hardware: T4 | Shape: Standard | Variant: GPU\n\
         [train] gpu-a100-s-three | Hardware: A100 | Shape: Standard | Variant: GPU",
    );
    let summary: Vec<(String, String, String, bool)> = sessions
        .iter()
        .map(|session| (session.key(), session.endpoint.clone(), session.accelerator.clone(), session.is_orphan()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("?:gpu-l4-s-one".to_string(), "gpu-l4-s-one".to_string(), "L4".to_string(), true),
            ("?:gpu-t4-s-two".to_string(), "gpu-t4-s-two".to_string(), "T4".to_string(), true),
            ("train".to_string(), "gpu-a100-s-three".to_string(), "A100".to_string(), false),
        ]
    );
}

#[test]
fn the_hardware_column_decides_the_accelerator_even_when_the_endpoint_names_another_tier() {
    let sessions = parse_sessions_output(
        "[?] m-s-g4-xyz | Hardware: L4 | Shape: Standard | Variant: GPU\n\
         [?] gpu-b200-s-1 | Hardware: B200 | Shape: Standard | Variant: GPU\n\
         [?] cpu-s-1 | Hardware: NONE | Shape: Standard | Variant: DEFAULT\n\
         [?] tpu-s-1 | Hardware: V6E1 | Shape: Standard | Variant: TPU",
    );
    let accelerators: Vec<&str> = sessions.iter().map(|session| session.accelerator.as_str()).collect();
    assert_eq!(accelerators, vec!["L4", "B200", "CPU", "v6e1"]);
}

#[test]
fn a_timed_out_create_releases_the_assignment_its_own_request_made() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(orphan("gpu-l4-ours", "L4")), vec![]);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert_eq!(h.colab.with(|state| state.released.clone()), vec!["gpu-l4-ours".to_string()]);
    assert!(h.colab.with(|state| state.sessions.is_empty()), "the orphan no longer bills");
    assert_eq!(
        capacity_notes(&h),
        vec![("L4".to_string(), 0, "create_timed_out; orphan_released:gpu-l4-ours".to_string())]
    );
}

#[test]
fn unnamed_assignments_made_by_anyone_else_are_never_released() {
    let h = harness(vec![orphan("gpu-l4-before", "L4")]);
    timeout_leaving(&h, None, vec![orphan("gpu-l4-browser", "L4"), orphan("gpu-l4-other-wait", "L4")]);

    let result = run_sync_wait(&h.engine, "miuv6l4", &["L4".to_string()], false, 0, 10).unwrap();

    assert_eq!(result["allocated"], false);
    assert!(h.colab.with(|state| state.released.is_empty()));
    assert_eq!(h.colab.with(|state| state.sessions.len()), 3);
    assert_eq!(notes(&h), vec!["create_timed_out; no_assignment_for_request".to_string()]);
}

#[test]
fn only_the_own_assignment_goes_when_others_appeared_at_the_same_time() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(orphan("gpu-l4-ours", "L4")), vec![orphan("gpu-l4-browser", "L4")]);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert_eq!(h.colab.with(|state| state.released.clone()), vec!["gpu-l4-ours".to_string()]);
    let left: Vec<String> = h.colab.with(|state| state.sessions.iter().map(|session| session.endpoint.clone()).collect());
    assert_eq!(left, vec!["gpu-l4-browser".to_string()]);
}

#[test]
fn a_failed_release_is_recorded_so_the_orphan_is_not_silent() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(orphan("gpu-l4-stuck", "L4")), vec![]);
    h.colab.with(|state| state.release_fails = true);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert_eq!(notes(&h), vec!["create_timed_out; orphan_release_failed: unassign failed".to_string()]);
}

#[test]
fn a_request_without_a_notebook_hash_releases_nothing() {
    let h = harness(vec![]);
    timeout_leaving(&h, None, vec![orphan("gpu-l4-unknown", "L4")]);
    h.colab.with(|state| state.hashless_creates = true);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert!(h.colab.with(|state| state.released.is_empty()));
    assert_eq!(
        notes(&h),
        vec!["create_timed_out; orphan_release_failed: the request carried no notebook hash".to_string()]
    );
}

#[test]
fn a_session_named_after_a_timeout_is_adopted_without_releasing_anything() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(LiveSession { endpoint: "gpu-l4-ours".to_string(), ..live("miuv6l4", "L4") }), vec![]);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert!(h.colab.with(|state| state.released.is_empty()));
    assert_eq!(notes(&h), vec!["allocated_after_timeout".to_string()]);
}

#[test]
fn an_own_assignment_that_got_its_local_name_is_kept() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(LiveSession { endpoint: "gpu-l4-ours".to_string(), ..live("renamed", "L4") }), vec![]);

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert!(h.colab.with(|state| state.released.is_empty()));
    assert_eq!(notes(&h), vec!["create_timed_out; assignment_named:gpu-l4-ours as renamed".to_string()]);
}

#[test]
fn polling_never_probes_orphans_and_stores_each_one_under_its_endpoint() {
    let h = harness(vec![orphan("gpu-l4-a", "L4"), orphan("gpu-t4-b", "T4")]);
    h.engine.poll_at(1_800_000_000.0).unwrap();
    assert_eq!(h.colab.with(|state| state.exec_calls), 0, "no exec -s ? probe");
    let mut stored: Vec<(String, f64)> =
        h.engine.store.list_sessions(true).unwrap().into_iter().map(|row| (row.name, row.first_seen.unwrap())).collect();
    stored.sort_by(|left, right| left.0.cmp(&right.0));
    assert_eq!(
        stored,
        vec![("?:gpu-l4-a".to_string(), 1_800_000_000.0), ("?:gpu-t4-b".to_string(), 1_800_000_000.0)]
    );

    h.colab.with(|state| state.sessions = vec![orphan("gpu-l4-c", "L4")]);
    h.engine.poll_at(1_800_000_600.0).unwrap();
    let active: Vec<(String, f64)> =
        h.engine.store.list_sessions(true).unwrap().into_iter().map(|row| (row.name, row.first_seen.unwrap())).collect();
    assert_eq!(active, vec![("?:gpu-l4-c".to_string(), 1_800_000_600.0)], "a new orphan gets its own first_seen");
}

#[test]
fn polling_probes_named_sessions_but_not_orphans_next_to_them() {
    let h = harness(vec![live("train", "L4"), orphan("gpu-t4-b", "T4")]);
    h.colab.set_probe("train", gpu_probe(50.0, 1000.0, 24000.0, 10.0, serde_json::json!({})));
    h.engine.poll_at(1_800_000_000.0).unwrap();
    assert_eq!(h.colab.with(|state| state.exec_calls), 1);
}

#[test]
fn an_own_assignment_saved_under_the_requested_name_is_adopted_even_when_listing_fails() {
    let h = harness(vec![]);
    timeout_leaving(&h, Some(LiveSession { endpoint: "gpu-l4-ours".to_string(), ..live("miuv6l4", "L4") }), vec![]);
    let wait = h.engine.enqueue_wait("miuv6l4", &["L4".to_string(), "T4".to_string()], false, 600, 10, 0.0).unwrap();
    let wait_id = wait["wait_id"].as_str().unwrap().to_string();
    let row = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    h.colab.with(|state| state.sessions_ok = false);

    h.engine.process_queue_at(row.created_at + 1.0).unwrap();

    assert!(h.colab.with(|state| state.released.is_empty()));
    assert_eq!(h.colab.with(|state| state.create_calls.len()), 1, "no fallback create that would overwrite the name");
    let settled = h.engine.store.get_wait(&wait_id).unwrap().unwrap();
    assert_eq!(settled.status, "allocated");
    assert_eq!(notes(&h), vec!["allocated_after_timeout".to_string()]);
}
