mod common;

use common::*;
use fornax::colab::UsageInfo;
use fornax::engine::LaunchArgs;
use fornax::errors::ToolError;
use fornax::experiment_card::{effective_hours, estimate_cu, sha256_hex, CuBasis};
use fornax::store::{NewJob, Store};
use fornax::tools::call_tool;
use serde_json::{json, Value};

fn a100_preflight() -> Value {
    json!({
        "micro_batch_size": 16,
        "grad_accum_steps": 2,
        "expected_vram_gb": 60.0,
        "gradient_checkpointing": false,
        "precision": "bf16",
        "why_not_smaller_tier": "needs 60 GB of activations",
    })
}

fn finished_probe(job_id: &str) -> Value {
    job_probe(false, &[format!("__FORNAX_START__:{job_id}"), format!("__FORNAX_DONE__:{job_id}")])
}

fn journal_records(h: &Harness, at: f64) -> Vec<Value> {
    let file = fornax::experiments::experiment_file(&h.engine.cfg.experiments_dir(), at);
    std::fs::read_to_string(file)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn launch_with(h: &Harness, session: &str, name: &str, preflight: Option<Value>, experiment: Option<Value>) -> (String, f64) {
    let launched = h
        .engine
        .launch_job(LaunchArgs {
            session: session.to_string(),
            name: name.to_string(),
            command: format!("python {name}.py"),
            preflight,
            experiment,
            ..Default::default()
        })
        .expect("launch succeeds");
    (
        launched["job"]["job_id"].as_str().unwrap().to_string(),
        launched["job"]["created_at"].as_f64().unwrap(),
    )
}

fn run_to_completion(h: &Harness, session: &str, job_id: &str, created: f64, duration: f64, peak_mb: f64, util: f64) {
    let running = job_probe(true, &running_log(job_id, &["step 1"]));
    set_single_job_probe(h, session, gpu_probe(util, peak_mb, 81_920.0, 30.0, json!({})), job_id, running.clone());
    h.engine.poll_at(created + 10.0).unwrap();
    set_single_job_probe(h, session, gpu_probe(util, peak_mb / 2.0, 81_920.0, 30.0, json!({})), job_id, running);
    h.engine.poll_at(created + 20.0).unwrap();
    set_single_job_probe(h, session, gpu_probe(util, peak_mb, 81_920.0, 30.0, json!({})), job_id, finished_probe(job_id));
    h.engine.poll_at(created + duration).unwrap();
}

#[test]
fn usage_rate_round_trips_through_the_store() {
    let store = Store::open_in_memory().unwrap();
    let usage = UsageInfo { ok: true, balance_cu: Some(100.0), usage_rate_cu_per_hour: Some(9.59), ..UsageInfo::default() };
    store.record_usage(&usage, 1_800_000_000.0).unwrap();
    let latest = store.latest_usage().unwrap().unwrap();
    assert_eq!(latest["usage_rate_cu_per_hour"], json!(9.59));
    assert_eq!(latest["balance_cu"], json!(100.0));

    let without_rate = UsageInfo { ok: true, balance_cu: Some(90.0), ..UsageInfo::default() };
    store.record_usage(&without_rate, 1_800_000_100.0).unwrap();
    assert!(store.latest_usage().unwrap().unwrap()["usage_rate_cu_per_hour"].is_null());
}

#[test]
fn usage_rate_migration_keeps_old_rows_and_is_idempotent() {
    let dir = TempDir::new("usage-migration");
    let db = dir.path.join("legacy.sqlite");
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "create table usage_snapshots(id integer primary key autoincrement, ts real not null, balance_cu real, active_assignments int, rates_json text);
             insert into usage_snapshots(ts, balance_cu, active_assignments, rates_json) values(1.0, 50.0, 1, '{}');",
        )
        .unwrap();
    }
    let first = Store::open(&db).unwrap();
    let legacy = first.latest_usage().unwrap().unwrap();
    assert_eq!(legacy["balance_cu"], json!(50.0));
    assert!(legacy["usage_rate_cu_per_hour"].is_null());
    first
        .record_usage(&UsageInfo { ok: true, balance_cu: Some(49.0), usage_rate_cu_per_hour: Some(2.5), ..UsageInfo::default() }, 2.0)
        .unwrap();
    drop(first);
    let reopened = Store::open(&db).unwrap();
    assert_eq!(reopened.latest_usage().unwrap().unwrap()["usage_rate_cu_per_hour"], json!(2.5));
}

#[test]
fn polling_persists_the_usage_rate() {
    let h = harness(vec![live("train-1", "A100")]);
    h.engine.poll_at(1_800_000_000.0).unwrap();
    assert_eq!(h.engine.store.latest_usage().unwrap().unwrap()["usage_rate_cu_per_hour"], json!(9.59));
}

#[test]
fn launch_with_preflight_writes_a_v2_card_with_observed_peak_vram() {
    let h = harness(vec![live("train-1", "A100")]);
    let experiment = json!({
        "experiment_id": "exp-lora-7",
        "parent_experiment_id": "exp-lora-6",
        "project_id": "proj-a",
        "thread_id": "thread-9",
        "dataset_digest": "sha256:dataset-1",
        "script_digest": "ab".repeat(32),
    });
    let (job_id, created) = launch_with(&h, "train-1", "lora", Some(a100_preflight()), Some(experiment));
    run_to_completion(&h, "train-1", &job_id, created, 3600.0, 30_720.0, 80.0);

    let records = journal_records(&h, created + 3600.0);
    let record = records.iter().find(|record| record["event"] == "job_completed").expect("completed record");
    assert_eq!(record["schema"], json!(2));
    assert_eq!(record["job_id"], json!(job_id));
    assert_eq!(record["status"], "completed");
    assert_eq!(record["experiment_id"], "exp-lora-7");
    assert_eq!(record["parent_experiment_id"], "exp-lora-6");
    assert_eq!(record["project_id"], "proj-a");
    assert_eq!(record["thread_id"], "thread-9");
    assert_eq!(record["dataset_digest"], "sha256:dataset-1");
    assert_eq!(record["script_digest"], json!("ab".repeat(32)));
    assert_eq!(record["accelerator"], "A100");
    assert_eq!(record["high_mem"], json!(false));
    assert_eq!(record["precision"], "bf16");
    assert_eq!(record["micro_batch_size"], json!(16));
    assert_eq!(record["expected_vram_gb"], json!(60.0));
    assert_eq!(record["observed_peak_vram_gb"], json!(30.0));
    assert_eq!(record["observed_gpu_util_avg"], json!(80.0));
    assert_eq!(record["duration_sec"], json!(3600.0));
    assert_eq!(record["estimated_cu"], json!(6.73));
    assert_eq!(record["cu_estimate_basis"], "rate_x_time");
    assert_eq!(record["outcome"], "succeeded");

    let stored = h.engine.store.list_experiment_cards(10).unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0]["experiment_id"], "exp-lora-7");
    assert_eq!(stored[0]["observed_peak_vram_gb"], json!(30.0));
}

#[test]
fn launch_without_metadata_still_leaves_a_comparable_card() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "plain", false);
    run_to_completion(&h, "train-1", &job_id, created, 600.0, 20_480.0, 70.0);
    let card = h.engine.store.list_experiment_cards(10).unwrap().remove(0);
    assert_eq!(card["experiment_id"], json!(job_id));
    assert_eq!(card["script_digest"], json!(sha256_hex(b"python plain.py")));
    assert_eq!(card["outcome"], "succeeded");
    assert_eq!(card["observed_peak_vram_gb"], json!(20.0));
}

#[test]
fn failed_session_lost_and_stopped_jobs_get_distinct_outcomes() {
    let h = harness(vec![live("fail-vm", "A100"), live("lost-vm", "A100"), live("stop-vm", "A100")]);
    let (failed_id, created) = launch(&h, "fail-vm", "failing", false);
    let (lost_id, _) = launch(&h, "lost-vm", "lost", false);
    let (stopped_id, _) = launch(&h, "stop-vm", "stopped", false);

    let failing_log = running_log(&failed_id, &["CUDA out of memory", &format!("__FORNAX_FAILED__:{failed_id}:1")]);
    set_single_job_probe(&h, "fail-vm", gpu_probe(50.0, 1000.0, 81_920.0, 10.0, json!({})), &failed_id, job_probe(false, &failing_log));
    h.engine.poll_at(created + 5.0).unwrap();

    h.engine.stop_session("stop-vm", created + 6.0).unwrap();
    h.colab.with(|state| state.sessions.retain(|session| session.name != "lost-vm"));
    h.engine.poll_at(created + 30.0).unwrap();

    let by_job = |job_id: &str| {
        h.engine
            .store
            .list_experiment_cards(10)
            .unwrap()
            .into_iter()
            .find(|card| card["experiment_id"] == json!(job_id))
            .expect("card for job")
    };
    assert_eq!(by_job(&failed_id)["outcome"], "failed");
    assert_eq!(by_job(&failed_id)["diagnosis"]["kind"], "cuda_oom");
    assert_eq!(by_job(&lost_id)["outcome"], "session_lost");
    assert_eq!(by_job(&stopped_id)["outcome"], "stopped");
}

#[test]
fn jobs_sharing_a_vm_get_a_shared_estimate() {
    let h = harness(vec![live("shared-vm", "A100")]);
    let (first_id, created) = launch(&h, "shared-vm", "first", false);
    let (second_id, _) = launch(&h, "shared-vm", "second", false);
    let probes = json!({
        first_id.clone(): finished_probe(&first_id),
        second_id.clone(): finished_probe(&second_id),
    });
    h.colab.set_probe("shared-vm", gpu_probe(50.0, 1000.0, 81_920.0, 10.0, probes));
    h.engine.poll_at(created + 3600.0).unwrap();
    let cards = h.engine.store.list_experiment_cards(10).unwrap();
    assert_eq!(cards.len(), 2);
    for card in cards {
        assert_eq!(card["cu_estimate_basis"], "shared_vm_estimate");
        assert!((card["estimated_cu"].as_f64().unwrap() - 3.37).abs() < 0.02, "{card}");
    }
}

#[test]
fn cu_estimate_pure_rules() {
    assert_eq!(effective_hours(0.0, 3600.0, &[]), 1.0);
    assert_eq!(effective_hours(0.0, 3600.0, &[(0.0, 1800.0)]), 0.75);
    let solo = estimate_cu(Some(10.0), 0.0, 3600.0, &[], None).unwrap();
    assert_eq!((solo.cu, solo.basis), (10.0, CuBasis::RateTimesTime));
    let shared = estimate_cu(Some(10.0), 0.0, 3600.0, &[(0.0, 3600.0)], None).unwrap();
    assert_eq!((shared.cu, shared.basis), (5.0, CuBasis::SharedVmEstimate));
    let delta = estimate_cu(None, 0.0, 3600.0, &[], Some(4.2)).unwrap();
    assert_eq!((delta.cu, delta.basis), (4.2, CuBasis::BalanceDelta));
    assert!(estimate_cu(None, 0.0, 3600.0, &[(0.0, 10.0)], Some(4.2)).is_none());
    assert!(estimate_cu(None, 0.0, 3600.0, &[], None).is_none());
}

#[test]
fn launch_rejects_bad_preflight_and_experiment_before_touching_the_vm() {
    let h = harness(vec![live("train-1", "A100")]);
    let exec_before = h.colab.with(|state| state.exec_calls);
    let bad_preflight = h.engine.launch_job(LaunchArgs {
        session: "train-1".into(),
        name: "x".into(),
        command: "python x.py".into(),
        preflight: Some(json!({"micro_batch_size": 0})),
        ..Default::default()
    });
    assert!(matches!(bad_preflight, Err(ToolError::Validation(_))));
    let unknown_field = h.engine.launch_job(LaunchArgs {
        session: "train-1".into(),
        name: "x".into(),
        command: "python x.py".into(),
        experiment: Some(json!({"surprise": 1})),
        ..Default::default()
    });
    match unknown_field {
        Err(ToolError::Validation(error)) => assert_eq!(error.code, "unknown_parameter"),
        other => panic!("expected unknown_parameter, got {other:?}"),
    }
    assert_eq!(h.colab.with(|state| state.exec_calls), exec_before);
    assert!(h.engine.store.list_jobs("").unwrap().is_empty());
}

fn seed_card(store: &Store, id: &str, card: Value, finished_at: f64) {
    let job = store
        .create_job(
            NewJob { job_id: Some(format!("seed-{id}")), name: id.into(), session_name: "seed".into(), command: "python seed.py".into(), ..Default::default() },
            finished_at - 100.0,
        )
        .unwrap();
    store.set_job_card(&job.job_id, &card).unwrap();
}

fn seeded_card(id: &str, digest: &str, accelerator: &str, duration: f64, outcome: &str) -> Value {
    json!({
        "experiment_id": id,
        "project_id": "proj-a",
        "script_digest": digest,
        "accelerator": accelerator,
        "high_mem": false,
        "observed_peak_vram_gb": 18.0,
        "duration_sec": duration,
        "estimated_cu": null,
        "outcome": outcome,
    })
}

fn plan_harness() -> Harness {
    let h = harness(vec![]);
    h.engine.store.record_usage(&fornax::colab::Colab::usage(h.colab.as_ref()), 1_800_000_000.0).unwrap();
    h
}

fn plan(h: &Harness, args: Value) -> Value {
    call_tool(&h.engine, "fornax_plan_job", &args).expect("plan succeeds")
}

fn colab_activity(h: &Harness) -> (usize, usize, usize, usize, usize, usize) {
    h.colab.with(|state| {
        (state.create_calls.len(), state.usage_calls, state.list_calls, state.exec_calls, state.capabilities_calls, state.stopped.len())
    })
}

#[test]
fn plan_with_no_similar_runs_is_low_confidence_and_ranks_by_rate() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    let before = colab_activity(&h);
    let result = plan(&h, json!({"script_digest": digest, "expected_vram_gb": 20.0, "accelerator_candidates": ["T4", "L4", "A100", "G4"]}));
    assert_eq!(colab_activity(&h), before, "plan_job must not touch Colab");
    assert_eq!(result["recommendation"]["accelerator"], "L4");
    assert!(result["recommendation"]["reason"].as_str().unwrap().contains("hourly rate only"));
    assert_eq!(result["similar_experiments"], json!([]));
    for candidate in result["candidates"].as_array().unwrap() {
        assert_eq!(candidate["confidence"], "low");
        assert_eq!(candidate["observations"], json!(0));
        assert!(candidate["expected_duration_sec"].is_null());
        assert!(candidate["expected_cu"].is_null());
    }
    let t4 = &result["candidates"][0];
    assert_eq!(t4["accelerator"], "T4");
    assert_eq!(t4["fits_vram"], json!(false));
    assert!(result["warnings"].as_array().unwrap().iter().any(|warning| warning.as_str().unwrap().contains("No similar past runs")));
}

#[test]
fn plan_with_one_similar_run_stays_low_confidence() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    seed_card(&h.engine.store, "run-1", seeded_card("run-1", &digest, "L4", 7200.0, "succeeded"), 1_800_100_000.0);
    let result = plan(&h, json!({"script_digest": digest, "expected_vram_gb": 20.0, "accelerator_candidates": ["L4", "A100"]}));
    assert_eq!(result["similar_experiments"], json!(["run-1"]));
    let l4 = &result["candidates"][0];
    assert_eq!(l4["accelerator"], "L4");
    assert_eq!(l4["observations"], json!(1));
    assert_eq!(l4["confidence"], "low");
    assert_eq!(l4["expected_duration_sec"], json!(7200.0));
    assert_eq!(l4["expected_cu"], json!(3.4));
    assert_eq!(result["recommendation"]["accelerator"], "L4");
    assert!(result["warnings"].as_array().unwrap().iter().any(|warning| warning.as_str().unwrap().contains("low confidence")));
}

#[test]
fn plan_with_three_similar_runs_picks_the_cheapest_fitting_tier() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    let store = &h.engine.store;
    seed_card(store, "l4-a", seeded_card("l4-a", &digest, "L4", 10_000.0, "succeeded"), 1_800_100_000.0);
    seed_card(store, "l4-b", seeded_card("l4-b", &digest, "L4", 12_000.0, "succeeded"), 1_800_100_100.0);
    seed_card(store, "l4-c", seeded_card("l4-c", &digest, "L4", 11_000.0, "succeeded"), 1_800_100_200.0);
    seed_card(store, "a100-a", seeded_card("a100-a", &digest, "A100", 3_600.0, "succeeded"), 1_800_100_300.0);
    seed_card(store, "a100-b", seeded_card("a100-b", &digest, "A100", 3_600.0, "succeeded"), 1_800_100_400.0);
    seed_card(store, "a100-c", seeded_card("a100-c", &digest, "A100", 3_600.0, "succeeded"), 1_800_100_500.0);
    seed_card(store, "other", seeded_card("other", &"ee".repeat(32), "L4", 1.0, "succeeded"), 1_800_100_600.0);

    let before = colab_activity(&h);
    let result = plan(&h, json!({"script_digest": digest, "accelerator_candidates": ["L4", "A100", "G4"]}));
    assert_eq!(colab_activity(&h), before, "plan_job must not touch Colab");

    let l4 = &result["candidates"][0];
    assert_eq!(l4["observations"], json!(3));
    assert_eq!(l4["confidence"], "medium");
    assert_eq!(l4["expected_duration_sec"], json!(11_000.0));
    assert_eq!(l4["expected_cu"], json!(5.19));
    assert_eq!(l4["expected_duration_range_sec"], json!([10_000.0, 12_000.0]));
    let a100 = &result["candidates"][1];
    assert_eq!(a100["expected_cu"], json!(6.73));
    assert_eq!(result["recommendation"]["accelerator"], "L4");
    assert_eq!(result["recommendation"]["high_mem"], json!(false));
    assert_eq!(result["similar_experiments"].as_array().unwrap().len(), 6);
    assert!(!result["similar_experiments"].as_array().unwrap().contains(&json!("other")));
}

#[test]
fn plan_excludes_tiers_that_cannot_hold_the_observed_vram() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    let store = &h.engine.store;
    for (index, duration) in [3_600.0, 3_700.0].into_iter().enumerate() {
        let mut card = seeded_card(&format!("a100-{index}"), &digest, "A100", duration, "succeeded");
        card["observed_peak_vram_gb"] = json!(40.0);
        seed_card(store, &format!("a100-{index}"), card, 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "accelerator_candidates": ["T4", "L4", "A100"]}));
    assert_eq!(result["candidates"][0]["fits_vram"], json!(false));
    assert_eq!(result["candidates"][1]["fits_vram"], json!(false));
    assert_eq!(result["recommendation"]["accelerator"], "A100");
    assert_eq!(result["candidates"][2]["confidence"], "medium");
}

#[test]
fn plan_falls_back_to_project_runs_and_caps_confidence() {
    let h = plan_harness();
    let store = &h.engine.store;
    for index in 0..6 {
        let id = format!("proj-run-{index}");
        seed_card(store, &id, seeded_card(&id, &"11".repeat(32), "L4", 4_000.0, "succeeded"), 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": "22".repeat(32), "project_id": "proj-a", "accelerator_candidates": ["L4"]}));
    assert_eq!(result["similarity"]["basis"], "project");
    assert_eq!(result["candidates"][0]["observations"], json!(6));
    assert_eq!(result["candidates"][0]["confidence"], "medium");
}

#[test]
fn plan_warns_about_failed_tiers_and_scales_by_steps() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    let store = &h.engine.store;
    for index in 0..2 {
        let id = format!("steps-{index}");
        let mut card = seeded_card(&id, &digest, "L4", 1_000.0, "succeeded");
        card["steps"] = json!(100);
        seed_card(store, &id, card, 1_800_100_000.0 + index as f64);
    }
    let mut lost = seeded_card("lost-1", &digest, "L4", 50.0, "session_lost");
    lost["steps"] = json!(1);
    seed_card(store, "lost-1", lost, 1_800_100_100.0);
    let result = plan(&h, json!({"script_digest": digest, "steps": 300, "accelerator_candidates": ["L4"]}));
    assert_eq!(result["candidates"][0]["observations"], json!(2));
    assert_eq!(result["candidates"][0]["expected_duration_sec"], json!(3000.0));
    assert!(result["warnings"].as_array().unwrap().iter().any(|warning| warning.as_str().unwrap().contains("session_lost")));
}

#[test]
fn plan_validates_its_arguments() {
    let h = plan_harness();
    for arguments in [
        json!({}),
        json!({"script_digest": "not-hex"}),
        json!({"script_digest": "cd".repeat(32), "accelerator_candidates": ["B200"]}),
        json!({"script_digest": "cd".repeat(32), "expected_vram_gb": -1}),
        json!({"script_path": "/nonexistent/fornax/script.py"}),
    ] {
        assert!(matches!(call_tool(&h.engine, "fornax_plan_job", &arguments), Err(ToolError::Validation(_))), "{arguments}");
    }
}

#[test]
fn plan_matches_runs_by_script_file_digest_end_to_end() {
    let h = harness(vec![live("train-1", "A100")]);
    let dir = TempDir::new("plan-script");
    let script = dir.path.join("train.py");
    std::fs::write(&script, "print('train')\n").unwrap();
    let experiment = json!({"experiment_id": "exp-e2e", "script_path": script.to_string_lossy()});
    let (job_id, created) = launch_with(&h, "train-1", "e2e", Some(a100_preflight()), Some(experiment));
    run_to_completion(&h, "train-1", &job_id, created, 1800.0, 40_960.0, 75.0);

    let result = plan(&h, json!({"script_path": script.to_string_lossy(), "accelerator_candidates": ["A100"]}));
    assert_eq!(result["similar_experiments"], json!(["exp-e2e"]));
    assert_eq!(result["candidates"][0]["observations"], json!(1));
    assert_eq!(result["candidates"][0]["confidence"], "low");
    assert_eq!(result["candidates"][0]["expected_duration_sec"], json!(1800.0));
    assert_eq!(result["similarity"]["required_vram_gb"], json!(40.0));
}

#[test]
fn plan_never_reaches_the_allocation_path() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    seed_card(&h.engine.store, "run-1", seeded_card("run-1", &digest, "L4", 7200.0, "succeeded"), 1_800_100_000.0);
    let before = colab_activity(&h);
    for candidates in [json!(["T4"]), json!(["A100", "H100"]), json!(["CPU"])] {
        plan(&h, json!({"script_digest": digest, "accelerator_candidates": candidates}));
    }
    assert_eq!(colab_activity(&h), before);
    assert!(h.colab.with(|state| state.create_calls.is_empty() && state.stopped.is_empty()));
}

fn snapshot(store: &Store, ts: f64, balance: f64, assignments: i64) {
    let usage = UsageInfo { ok: true, balance_cu: Some(balance), active_assignments: Some(assignments), ..UsageInfo::default() };
    store.record_usage(&usage, ts).unwrap();
}

fn finish_t4_job_with_balances(h: &Harness, session: &str, balances: &[f64]) -> (String, f64) {
    h.colab.with(|state| state.usage_balances = balances.iter().copied().collect());
    let (job_id, created) = launch(h, session, "t4job", false);
    snapshot(&h.engine.store, created - 10.0, 100.0, 1);
    let running = job_probe(true, &running_log(&job_id, &["step 1"]));
    set_single_job_probe(h, session, gpu_probe(50.0, 1000.0, 15_360.0, 10.0, json!({})), &job_id, running.clone());
    h.engine.poll_at(created + 10.0).unwrap();
    set_single_job_probe(h, session, gpu_probe(50.0, 1000.0, 15_360.0, 10.0, json!({})), &job_id, running);
    h.engine.poll_at(created + 3500.0).unwrap();
    set_single_job_probe(h, session, gpu_probe(50.0, 1000.0, 15_360.0, 10.0, json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(created + 3560.0).unwrap();
    (job_id, created)
}

fn card_for(h: &Harness, job_id: &str) -> Value {
    h.engine
        .store
        .list_experiment_cards(20)
        .unwrap()
        .into_iter()
        .find(|card| card["job_id"] == json!(job_id))
        .expect("card for job")
}

#[test]
fn finishing_a_job_takes_a_usage_snapshot_so_balance_delta_can_be_computed() {
    let h = harness(vec![live("t4-vm", "T4")]);
    let (job_id, _) = finish_t4_job_with_balances(&h, "t4-vm", &[99.5, 98.8, 98.0]);
    let card = card_for(&h, &job_id);
    assert_eq!(card["cu_estimate_basis"], "balance_delta");
    assert_eq!(card["estimated_cu"], json!(2.0));
}

#[test]
fn a_balance_increase_during_the_job_is_not_recorded_as_zero_cu() {
    let h = harness(vec![live("t4-vm", "T4")]);
    let (job_id, _) = finish_t4_job_with_balances(&h, "t4-vm", &[99.5, 100.0, 150.0]);
    let card = card_for(&h, &job_id);
    assert!(card["estimated_cu"].is_null(), "{card}");
    assert!(card.get("cu_estimate_basis").is_none(), "{card}");
}

#[test]
fn balance_delta_is_skipped_when_another_vm_was_active_in_the_window() {
    let h = harness(vec![live("t4-a", "T4"), live("t4-b", "T4")]);
    let (other_id, _) = launch(&h, "t4-b", "other", false);
    let (job_id, _) = finish_t4_job_with_balances(&h, "t4-a", &[99.5, 98.8, 98.0]);
    assert_ne!(other_id, job_id);
    let card = card_for(&h, &job_id);
    assert!(card["estimated_cu"].is_null(), "{card}");
}

#[test]
fn balance_delta_between_rejects_top_ups_other_jobs_and_crowded_snapshots() {
    let store = Store::open_in_memory().unwrap();
    let new_job = |id: &str, session: &str| NewJob {
        job_id: Some(id.into()),
        name: id.into(),
        session_name: session.into(),
        command: "python x.py".into(),
        ..Default::default()
    };
    store.create_job(new_job("mine", "vm-a"), 1000.0).unwrap();
    snapshot(&store, 990.0, 100.0, 1);
    snapshot(&store, 5010.0, 96.0, 1);
    assert_eq!(store.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), Some(4.0));

    snapshot(&store, 5020.0, 200.0, 1);
    let topped_up = Store::open_in_memory().unwrap();
    topped_up.create_job(new_job("mine", "vm-a"), 1000.0).unwrap();
    snapshot(&topped_up, 990.0, 100.0, 1);
    snapshot(&topped_up, 5010.0, 140.0, 1);
    assert_eq!(topped_up.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), None);

    store.create_job(new_job("neighbour", "vm-b"), 2000.0).unwrap();
    assert_eq!(store.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), None);

    let crowded = Store::open_in_memory().unwrap();
    crowded.create_job(new_job("mine", "vm-a"), 1000.0).unwrap();
    snapshot(&crowded, 990.0, 100.0, 1);
    snapshot(&crowded, 3000.0, 98.0, 2);
    snapshot(&crowded, 5010.0, 96.0, 1);
    assert_eq!(crowded.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), None);
}

#[test]
fn balance_delta_between_rejects_mid_run_top_ups_and_unknown_assignment_counts() {
    let new_job = NewJob {
        job_id: Some("mine".into()),
        name: "mine".into(),
        session_name: "vm-a".into(),
        command: "python x.py".into(),
        ..Default::default()
    };
    let topped_mid_run = Store::open_in_memory().unwrap();
    topped_mid_run.create_job(new_job.clone(), 1000.0).unwrap();
    snapshot(&topped_mid_run, 990.0, 100.0, 1);
    snapshot(&topped_mid_run, 2000.0, 98.0, 1);
    snapshot(&topped_mid_run, 2120.0, 101.0, 1);
    snapshot(&topped_mid_run, 5010.0, 96.0, 1);
    assert_eq!(topped_mid_run.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), None);

    let unknown_assignments = Store::open_in_memory().unwrap();
    unknown_assignments.create_job(new_job, 1000.0).unwrap();
    snapshot(&unknown_assignments, 990.0, 100.0, 1);
    let usage = UsageInfo { ok: true, balance_cu: Some(98.0), active_assignments: None, ..UsageInfo::default() };
    unknown_assignments.record_usage(&usage, 3000.0).unwrap();
    snapshot(&unknown_assignments, 5010.0, 96.0, 1);
    assert_eq!(unknown_assignments.balance_delta_between("mine", 1000.0, 5000.0, 240.0).unwrap(), None);
}

#[test]
fn requested_steps_that_cannot_be_applied_produce_a_warning() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    for index in 0..3 {
        let id = format!("stepless-{index}");
        seed_card(&h.engine.store, &id, seeded_card(&id, &digest, "L4", 1_000.0, "succeeded"), 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "steps": 5000, "accelerator_candidates": ["L4"]}));
    let warnings = result["warnings"].as_array().unwrap();
    assert!(warnings.iter().any(|warning| warning.as_str().unwrap().contains("steps were not applied")), "{warnings:?}");
}

#[test]
fn the_poll_that_finishes_a_job_still_records_its_gpu_sample() {
    let h = harness(vec![live("train-1", "A100")]);
    let (job_id, created) = launch(&h, "train-1", "lastsample", false);
    set_single_job_probe(&h, "train-1", gpu_probe(77.0, 40_960.0, 81_920.0, 30.0, json!({})), &job_id, finished_probe(&job_id));
    h.engine.poll_at(created + 600.0).unwrap();
    let card = card_for(&h, &job_id);
    assert_eq!(card["observed_peak_vram_gb"], json!(40.0));
    assert_eq!(card["observed_gpu_util_avg"], json!(77.0));
}

#[test]
fn retried_jobs_sharing_an_experiment_id_keep_separate_cards() {
    let h = harness(vec![live("train-1", "A100")]);
    let experiment = json!({"experiment_id": "exp-retry", "script_digest": "ab".repeat(32)});
    let (first, created) = launch_with(&h, "train-1", "retry-a", None, Some(experiment.clone()));
    run_to_completion(&h, "train-1", &first, created, 600.0, 20_480.0, 70.0);
    let (second, created_again) = launch_with(&h, "train-1", "retry-b", None, Some(experiment));
    run_to_completion(&h, "train-1", &second, created_again, 600.0, 20_480.0, 70.0);
    let cards = h.engine.store.list_experiment_cards(10).unwrap();
    assert_eq!(cards.len(), 2);
    assert!(cards.iter().all(|card| card["experiment_id"] == "exp-retry"));
    assert_eq!(card_for(&h, &first)["job_id"], json!(first));
    assert_eq!(card_for(&h, &second)["job_id"], json!(second));
}

#[test]
fn tpu_candidates_use_stored_rates_whatever_their_case() {
    let h = harness(vec![]);
    let mut usage = UsageInfo { ok: true, balance_cu: Some(10.0), ..UsageInfo::default() };
    usage.rates_cu_per_hour.insert(fornax::colab::rate_key("v5e1"), json!(1.2));
    h.engine.store.record_usage(&usage, 1_800_000_000.0).unwrap();
    let digest = "cd".repeat(32);
    for index in 0..2 {
        let id = format!("tpu-{index}");
        seed_card(&h.engine.store, &id, seeded_card(&id, &digest, "v5e1", 3600.0, "succeeded"), 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "accelerator_candidates": ["v5e1", "V5E1"]}));
    let tpu = &result["candidates"][0];
    assert_eq!(result["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(tpu["hourly_rate_cu"], json!(1.2));
    assert_eq!(tpu["expected_cu"], json!(1.2));
    let specs = fornax::preflight::spec_entries(&["v5e1".to_string()], &json!({"V5E1": 1.2}));
    assert_eq!(specs[0]["est_cu_per_hour"], json!(1.2));
}

#[test]
fn duration_range_is_scaled_by_steps_like_the_point_estimate() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    for (index, duration) in [1_000.0, 1_000.0, 2_000.0].into_iter().enumerate() {
        let id = format!("scaled-{index}");
        let mut card = seeded_card(&id, &digest, "L4", duration, "succeeded");
        card["steps"] = json!(100);
        seed_card(&h.engine.store, &id, card, 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "steps": 300, "accelerator_candidates": ["L4"]}));
    let l4 = &result["candidates"][0];
    assert_eq!(l4["expected_duration_sec"], json!(3000.0));
    assert_eq!(l4["expected_duration_range_sec"], json!([3000.0, 6000.0]));
}

fn with_job_id(mut card: Value, job_id: &str) -> Value {
    card["job_id"] = json!(job_id);
    card
}

#[test]
fn similar_runs_are_deduplicated_by_job_id_not_experiment_id() {
    let h = plan_harness();
    let store = &h.engine.store;
    let digest = "cd".repeat(32);
    seed_card(store, "first", with_job_id(seeded_card("exp-retry", &digest, "L4", 1_000.0, "succeeded"), "job-1"), 1_800_100_000.0);
    seed_card(store, "second", with_job_id(seeded_card("exp-retry", &"ee".repeat(32), "L4", 1_200.0, "succeeded"), "job-2"), 1_800_100_100.0);
    let result = plan(&h, json!({"script_digest": digest, "project_id": "proj-a", "accelerator_candidates": ["L4"]}));
    assert_eq!(result["similarity"]["matched_runs"], json!(2));
    assert_eq!(result["similarity"]["basis"], "script_digest+project");
}

#[test]
fn project_fallback_counts_only_succeeded_digest_runs() {
    let h = plan_harness();
    let store = &h.engine.store;
    let digest = "cd".repeat(32);
    for index in 0..3 {
        let id = format!("failed-{index}");
        seed_card(store, &id, with_job_id(seeded_card(&id, &digest, "L4", 100.0, "failed"), &id), 1_800_100_000.0 + index as f64);
    }
    for index in 0..2 {
        let id = format!("proj-{index}");
        seed_card(store, &id, with_job_id(seeded_card(&id, &"ee".repeat(32), "L4", 2_000.0, "succeeded"), &id), 1_800_100_100.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "project_id": "proj-a", "accelerator_candidates": ["L4"]}));
    assert_eq!(result["similarity"]["basis"], "script_digest+project");
    assert_eq!(result["similarity"]["matched_runs"], json!(5));
    assert_eq!(result["candidates"][0]["duration_samples"], json!(2));
    assert_eq!(result["candidates"][0]["confidence"], "medium");
}

#[test]
fn basis_names_digest_only_when_the_project_adds_nothing() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    seed_card(&h.engine.store, "solo", with_job_id(seeded_card("solo", &digest, "L4", 1_000.0, "succeeded"), "solo"), 1_800_100_000.0);
    let result = plan(&h, json!({"script_digest": digest, "project_id": "proj-a", "accelerator_candidates": ["L4"]}));
    assert_eq!(result["similarity"]["basis"], "script_digest");
}

#[test]
fn confidence_counts_only_the_samples_that_feed_the_estimate() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    for index in 0..5 {
        let id = format!("mixed-{index}");
        let duration = if index == 0 { 1_000.0 } else { 0.0 };
        let mut card = seeded_card(&id, &digest, "L4", duration, "succeeded");
        card["steps"] = json!(100);
        seed_card(&h.engine.store, &id, card, 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "steps": 100, "accelerator_candidates": ["L4"]}));
    let l4 = &result["candidates"][0];
    assert_eq!(l4["duration_samples"], json!(1));
    assert_eq!(l4["cu_samples"], json!(1));
    assert_eq!(l4["observations"], json!(1));
    assert_eq!(l4["confidence"], "low");
}

#[test]
fn cu_samples_count_only_cards_with_an_observed_estimate() {
    let h = plan_harness();
    let digest = "cd".repeat(32);
    for index in 0..3 {
        let id = format!("t4-{index}");
        let mut card = seeded_card(&id, &digest, "T4", 3_600.0, "succeeded");
        card["estimated_cu"] = if index == 0 { json!(0.8) } else { Value::Null };
        seed_card(&h.engine.store, &id, card, 1_800_100_000.0 + index as f64);
    }
    let result = plan(&h, json!({"script_digest": digest, "accelerator_candidates": ["T4"]}));
    let t4 = &result["candidates"][0];
    assert_eq!(t4["duration_samples"], json!(3));
    assert_eq!(t4["cu_samples"], json!(1));
    assert_eq!(t4["expected_cu"], json!(0.8));
    assert_eq!(t4["confidence"], "low");
}
