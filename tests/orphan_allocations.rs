mod common;

use common::*;
use fornax::colab::parse_sessions_output;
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
fn a_timed_out_create_releases_the_orphan_it_left_and_records_the_timeout() {
    let h = harness(vec![]);
    h.colab.with(|state| {
        state.create_seq.push_back(create_timeout());
        state.appear_on_create.push_back(orphan("gpu-l4-new", "L4"));
    });

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert_eq!(h.colab.with(|state| state.unassigned.clone()), vec!["gpu-l4-new".to_string()]);
    assert!(h.colab.with(|state| state.sessions.is_empty()), "the orphan no longer bills");
    let notes = capacity_notes(&h);
    assert_eq!(
        notes,
        vec![
            ("L4".to_string(), 0, "orphan_released:gpu-l4-new".to_string()),
            ("L4".to_string(), 0, "create_timed_out".to_string()),
        ]
    );
}

#[test]
fn orphans_that_existed_before_the_request_or_run_another_accelerator_are_left_alone() {
    let h = harness(vec![orphan("gpu-l4-browser", "L4")]);
    h.colab.with(|state| {
        state.create_seq.push_back(create_timeout());
        state.appear_on_create.push_back(orphan("gpu-t4-other", "T4"));
    });

    let result = run_sync_wait(&h.engine, "miuv6l4", &["L4".to_string()], false, 0, 10).unwrap();

    assert_eq!(result["allocated"], false);
    assert!(h.colab.with(|state| state.unassigned.is_empty()));
    assert_eq!(h.colab.with(|state| state.sessions.len()), 2);
    assert_eq!(capacity_notes(&h), vec![("L4".to_string(), 0, "create_timed_out".to_string())]);
}

#[test]
fn a_failed_release_is_recorded_so_the_orphan_is_not_silent() {
    let h = harness(vec![]);
    h.colab.with(|state| {
        state.create_seq.push_back(create_timeout());
        state.appear_on_create.push_back(orphan("gpu-l4-stuck", "L4"));
        state.unassign_fails = true;
    });

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    let notes: Vec<String> = capacity_notes(&h).into_iter().map(|(_, _, note)| note).collect();
    assert_eq!(notes, vec!["orphan_release_failed:gpu-l4-stuck".to_string(), "create_timed_out".to_string()]);
}

#[test]
fn a_session_named_after_a_timeout_is_adopted_without_releasing_anything() {
    let h = harness(vec![]);
    h.colab.with(|state| {
        state.create_seq.push_back(create_timeout());
        state.appear_on_create.push_back(live("miuv6l4", "L4"));
    });

    queue_one_attempt(&h, "miuv6l4", &["L4"]);

    assert!(h.colab.with(|state| state.unassigned.is_empty()));
    let notes: Vec<String> = capacity_notes(&h).into_iter().map(|(_, _, note)| note).collect();
    assert_eq!(notes, vec!["allocated_after_timeout".to_string()]);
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
