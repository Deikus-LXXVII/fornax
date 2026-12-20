mod common;

use common::*;
use fornax::colab::{CreateOutcome, Refusal};
use fornax::waiter::{attempt_tier, AttemptContext};
use std::time::Instant;

fn capacity_notes(h: &Harness) -> Vec<String> {
    let conn = rusqlite::Connection::open(h.dir.path.join("data").join("state.sqlite")).unwrap();
    let mut statement = conn.prepare("select note from capacity_events order by id").unwrap();
    statement
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

#[test]
fn refusal_note_is_scrubbed_and_truncated_to_1000_chars() {
    let h = harness(vec![]);
    let long_body = format!("token=secret_value_12345\n{}", "r".repeat(1400));
    h.colab.with(|state| {
        state.create_seq.push_back(CreateOutcome {
            ok: false,
            returncode: 1,
            capacity_limited: false,
            output: "Precondition Failed".to_string(),
            refusal: Some(Refusal { status: 412, body: long_body }),
            ..CreateOutcome::success("", "")
        });
    });
    let context = AttemptContext {
        colab: h.colab.as_ref(),
        store: h.engine.store.as_ref(),
        session: "s-refused",
        high_mem: false,
        base_elapsed_sec: 0.0,
        started: Instant::now(),
    };
    let mut attempts = Vec::new();
    let result = attempt_tier(&context, "G4", 1, &mut attempts).unwrap();
    assert!(result.is_some());
    let notes = capacity_notes(&h);
    assert_eq!(notes.len(), 1);
    let note = &notes[0];
    assert!(!note.contains("secret_value_12345"), "{note}");
    assert!(note.contains("[REDACTED]"), "{note}");
    let (_, refusal_part) = note.split_once("; refusal=").expect("refusal suffix present");
    assert!(!refusal_part.contains('\n'), "{refusal_part}");
    assert_eq!(refusal_part.chars().count(), 1000);
}
