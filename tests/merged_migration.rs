mod common;

use common::TempDir;
use fornax::colab::UsageInfo;
use fornax::store::Store;
use serde_json::json;
use std::collections::BTreeSet;
use std::path::Path;

const EXPERIMENT_JOB_COLUMNS: [&str; 3] = ["experiment_json", "telemetry_json", "card_json"];
const DELIVERY_COLUMNS: [&str; 5] = ["job_id", "spec_json", "reached", "relay_copy_gone", "updated_at"];

#[derive(Clone, Copy)]
enum Lineage {
    Base,
    DeliveryBranch,
    PlanBranch,
}

fn strip_to_lineage(db: &Path, lineage: Lineage) {
    let conn = rusqlite::Connection::open(db).unwrap();
    let keeps_delivery = matches!(lineage, Lineage::DeliveryBranch);
    let keeps_plan = matches!(lineage, Lineage::PlanBranch);
    if !keeps_delivery {
        conn.execute_batch("drop table if exists deliveries;").unwrap();
    }
    if !keeps_plan {
        for column in EXPERIMENT_JOB_COLUMNS {
            conn.execute_batch(&format!("alter table jobs drop column {column};")).unwrap();
        }
        conn.execute_batch("alter table usage_snapshots drop column usage_rate_cu_per_hour;").unwrap();
    }
}

fn seed_legacy_rows(db: &Path) {
    let conn = rusqlite::Connection::open(db).unwrap();
    conn.execute_batch(
        "insert into jobs(job_id, name, session_name, command, auto_stop, status, created_at, updated_at, alerts_json, log_tail_json)
            values('job-old', 'legacy', 's1', 'python a.py', 1, 'running', 10.0, 10.0, '[]', '[]');
         insert into usage_snapshots(ts, balance_cu, active_assignments, rates_json) values(1.0, 50.0, 1, '{}');",
    )
    .unwrap();
}

fn column_set(store: &Store, table: &str) -> BTreeSet<String> {
    store.table_columns(table).unwrap().into_iter().collect()
}

fn assert_fully_migrated(store: &Store) {
    let jobs = column_set(store, "jobs");
    for column in EXPERIMENT_JOB_COLUMNS {
        assert!(jobs.contains(column), "missing jobs.{column}");
    }
    assert!(jobs.contains("preflight_json"));
    assert!(column_set(store, "usage_snapshots").contains("usage_rate_cu_per_hour"));
    let deliveries = column_set(store, "deliveries");
    for column in DELIVERY_COLUMNS {
        assert!(deliveries.contains(column), "missing deliveries.{column}");
    }
    assert!(store.list_deliveries().unwrap().is_empty());
}

fn open_snapshot(db: &Path) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
    let store = Store::open(db).unwrap();
    assert_fully_migrated(&store);
    (column_set(&store, "jobs"), column_set(&store, "usage_snapshots"), column_set(&store, "deliveries"))
}

fn build_database(lineage: Option<Lineage>, tag: &str) -> (TempDir, std::path::PathBuf) {
    let dir = TempDir::new(tag);
    let db = dir.path.join("state.sqlite");
    if let Some(lineage) = lineage {
        drop(Store::open(&db).unwrap());
        strip_to_lineage(&db, lineage);
        seed_legacy_rows(&db);
    }
    (dir, db)
}

fn migrates_and_reopens_identically(lineage: Option<Lineage>, tag: &str) {
    let (_dir, db) = build_database(lineage, tag);
    let first = open_snapshot(&db);
    let second = open_snapshot(&db);
    assert_eq!(first, second);
    let store = Store::open(&db).unwrap();
    if lineage.is_some() {
        assert_eq!(store.get_job("job-old").unwrap().unwrap().name, "legacy");
        assert_eq!(store.list_jobs("").unwrap().len(), 1);
        let legacy_usage = store.latest_usage().unwrap().unwrap();
        assert_eq!(legacy_usage["balance_cu"], json!(50.0));
        assert!(legacy_usage["usage_rate_cu_per_hour"].is_null());
    }
    store
        .record_usage(&UsageInfo { ok: true, balance_cu: Some(40.0), usage_rate_cu_per_hour: Some(3.0), ..UsageInfo::default() }, 2.0)
        .unwrap();
    assert_eq!(store.latest_usage().unwrap().unwrap()["usage_rate_cu_per_hour"], json!(3.0));
}

#[test]
fn fresh_database_has_both_branch_schemas_and_reopens_identically() {
    migrates_and_reopens_identically(None, "migrate-fresh");
}

#[test]
fn database_at_the_shared_base_schema_gains_both_branch_schemas() {
    migrates_and_reopens_identically(Some(Lineage::Base), "migrate-base");
}

#[test]
fn database_at_the_delivery_branch_schema_gains_the_experiment_schema() {
    migrates_and_reopens_identically(Some(Lineage::DeliveryBranch), "migrate-delivery");
}

#[test]
fn database_at_the_plan_branch_schema_gains_the_delivery_schema() {
    migrates_and_reopens_identically(Some(Lineage::PlanBranch), "migrate-plan");
}

#[test]
fn stripped_lineages_really_lack_the_other_branch_schema() {
    let (_dir, base) = build_database(Some(Lineage::Base), "strip-base");
    let conn = rusqlite::Connection::open(&base).unwrap();
    let job_columns: Vec<String> = conn
        .prepare("pragma table_info(jobs)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(!job_columns.contains(&"card_json".to_string()));
    let delivery_tables: i64 = conn
        .query_row("select count(*) from sqlite_master where name='deliveries'", [], |row| row.get(0))
        .unwrap();
    assert_eq!(delivery_tables, 0);
}
