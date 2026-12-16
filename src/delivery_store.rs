use crate::delivery::{
    ArtifactSpec, Delivery, Failure, Stage, MAX_RETRIES, RETRY_BACKOFF_SEC, UPLOAD_HOLD_MAX_SEC,
};
use crate::store::{DbResult, Store};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde_json::{json, Value};

pub const DELIVERY_SCHEMA: &str = "
create table if not exists deliveries(
    job_id text primary key,
    spec_json text not null,
    reached text not null default 'pending',
    failed_step text,
    error text,
    failures int not null default 0,
    next_attempt_at real,
    job_outcome text,
    verification text,
    warnings_json text not null default '[]',
    results_count int not null default 0,
    results_bytes int not null default 0,
    relay_purge_at real,
    relay_copy_gone int not null default 0,
    created_at real not null,
    updated_at real not null
);
";

pub const DELIVERY_MIGRATIONS: [(&str, &str); 1] = [("relay_copy_gone", "int not null default 0")];

const DELIVERY_LIST_LIMIT: i64 = 200;
const ORPHAN_DELIVERY_ERROR: &str = "the job record for this delivery no longer exists";

fn corrupt(column: &str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        0,
        rusqlite::types::Type::Text,
        format!("unreadable deliveries.{column}").into(),
    )
}

fn delivery_from_row(row: &Row<'_>) -> DbResult<Delivery> {
    let spec_raw: String = row.get("spec_json")?;
    let spec = ArtifactSpec::from_stored(&spec_raw).ok_or_else(|| corrupt("spec_json"))?;
    let reached_raw: String = row.get("reached")?;
    let reached = Stage::parse(&reached_raw).ok_or_else(|| corrupt("reached"))?;
    let failed_step: Option<String> = row.get("failed_step")?;
    let failure = match failed_step.as_deref().and_then(Stage::parse) {
        Some(step) => Some(Failure {
            step,
            error: row.get::<_, Option<String>>("error")?.unwrap_or_default(),
            failures: row.get("failures")?,
            next_attempt_at: row.get("next_attempt_at")?,
        }),
        None => None,
    };
    let warnings: Vec<String> = row
        .get::<_, Option<String>>("warnings_json")?
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| value.as_array().cloned())
        .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    Ok(Delivery {
        job_id: row.get("job_id")?,
        spec,
        reached,
        failure,
        job_outcome: row.get("job_outcome")?,
        verification: row.get("verification")?,
        warnings,
        results_count: row.get("results_count")?,
        results_bytes: row.get("results_bytes")?,
        relay_purge_at: row.get("relay_purge_at")?,
        relay_copy_gone: row.get::<_, i64>("relay_copy_gone")? != 0,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

pub fn upload_holds_session(conn: &Connection, session: &str, now: f64) -> DbResult<bool> {
    let holding: i64 = conn.query_row(
        "select count(*) from deliveries d join jobs j on j.job_id = d.job_id
         where j.session_name = ?1 and j.status in ('completed', 'failed')
           and d.reached in ('pending', 'training_completed')
           and (d.failed_step is null or d.next_attempt_at is not null)
           and ?2 - coalesce(j.finished_at, j.created_at) < ?3",
        params![session, now, UPLOAD_HOLD_MAX_SEC],
        |row| row.get(0),
    )?;
    Ok(holding > 0)
}

pub fn insert_delivery(conn: &Connection, job_id: &str, spec: &ArtifactSpec, now: f64) -> DbResult<()> {
    conn.execute(
        "insert or ignore into deliveries(job_id, spec_json, created_at, updated_at) values(?1, ?2, ?3, ?3)",
        params![job_id, spec.to_json().to_string(), now],
    )?;
    Ok(())
}

impl Store {
    pub fn create_delivery(&self, job_id: &str, spec: &ArtifactSpec, now: f64) -> DbResult<()> {
        insert_delivery(&self.conn(), job_id, spec, now)
    }

    pub fn get_delivery(&self, job_id: &str) -> DbResult<Option<Delivery>> {
        self.conn()
            .query_row("select * from deliveries where job_id=?", [job_id], delivery_from_row)
            .optional()
    }

    pub fn list_deliveries(&self) -> DbResult<Vec<Delivery>> {
        let conn = self.conn();
        let mut statement = conn.prepare("select * from deliveries order by updated_at desc limit ?")?;
        let rows = statement
            .query_map([DELIVERY_LIST_LIMIT], delivery_from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn due_deliveries(&self, now: f64) -> DbResult<Vec<Delivery>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select d.* from deliveries d join jobs j on j.job_id = d.job_id
             where d.reached != 'cleanup_completed' and j.status != 'running' order by d.created_at",
        )?;
        let rows = statement
            .query_map([], delivery_from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows.into_iter().filter(|delivery| delivery.is_due(now)).collect())
    }

    pub fn fail_orphan_deliveries(&self, now: f64) -> DbResult<usize> {
        let orphans = {
            let conn = self.conn();
            let mut statement = conn.prepare(
                "select d.* from deliveries d left join jobs j on j.job_id = d.job_id
                 where j.job_id is null and d.reached != 'cleanup_completed'",
            )?;
            let rows = statement
                .query_map([], delivery_from_row)?
                .collect::<DbResult<Vec<_>>>()?;
            rows
        };
        let mut failed = 0;
        for orphan in orphans.iter().filter(|delivery| !delivery.is_settled()) {
            let step = orphan.reached.next().unwrap_or(orphan.reached);
            if self.record_delivery_failure(&orphan.job_id, step, ORPHAN_DELIVERY_ERROR, true, now)?.is_some() {
                failed += 1;
            }
        }
        Ok(failed)
    }

    pub fn mark_purged_relay_copies(&self, now: f64) -> DbResult<usize> {
        self.conn().execute(
            "update deliveries set relay_copy_gone=1
             where relay_copy_gone=0 and relay_purge_at is not null and relay_purge_at <= ?1
               and reached in ('uploaded_to_relay', 'manifest_verified', 'synced_to_drive', 'drive_hash_verified')",
            [now],
        )
    }

    pub fn mark_relay_copy_gone(&self, job_id: &str) -> DbResult<()> {
        self.conn()
            .execute("update deliveries set relay_copy_gone=1 where job_id=?", [job_id])?;
        Ok(())
    }

    pub fn settled_relay_copy_holders(&self, now: f64) -> DbResult<Vec<Delivery>> {
        let conn = self.conn();
        let mut statement = conn.prepare("select * from deliveries where reached != 'cleanup_completed' and relay_copy_gone=0")?;
        let rows = statement
            .query_map([], delivery_from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows
            .into_iter()
            .filter(|delivery| delivery.is_settled() && delivery.holds_relay_copy(now))
            .collect())
    }

    pub fn delivery_using_relay_job(&self, relay_job_id: &str, now: f64) -> DbResult<Option<String>> {
        let conn = self.conn();
        let mut statement = conn.prepare("select * from deliveries where reached != 'cleanup_completed'")?;
        let rows = statement
            .query_map([], delivery_from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows
            .into_iter()
            .find(|delivery| {
                delivery.spec.relay_job_id == relay_job_id && (!delivery.is_settled() || delivery.holds_relay_copy(now))
            })
            .map(|delivery| delivery.job_id))
    }

    pub fn has_unsettled_deliveries(&self) -> DbResult<bool> {
        let conn = self.conn();
        let mut statement = conn.prepare("select * from deliveries where reached != 'cleanup_completed'")?;
        let rows = statement
            .query_map([], delivery_from_row)?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows.iter().any(|delivery| !delivery.is_settled()))
    }

    pub fn advance_delivery(&self, job_id: &str, from: Stage, to: Stage, now: f64) -> DbResult<bool> {
        let changed = self.conn().execute(
            "update deliveries set reached=?1, failed_step=null, error=null, failures=0, next_attempt_at=null, updated_at=?2,
                relay_copy_gone=case when ?1='uploaded_to_relay' then 0 else relay_copy_gone end
             where job_id=?3 and reached=?4",
            params![to.as_str(), now, job_id, from.as_str()],
        )?;
        Ok(changed == 1)
    }

    pub fn record_delivery_failure(
        &self,
        job_id: &str,
        step: Stage,
        error: &str,
        permanent: bool,
        now: f64,
    ) -> DbResult<Option<Failure>> {
        let conn = self.conn();
        let current = conn
            .query_row("select * from deliveries where job_id=?", [job_id], delivery_from_row)
            .optional()?;
        let Some(current) = current else {
            return Ok(None);
        };
        if current.reached >= step || current.is_settled() {
            return Ok(None);
        }
        let previous = current.failure.as_ref().filter(|failure| failure.step == step).map_or(0, |failure| failure.failures);
        let failures = previous + 1;
        let exhausted = permanent || failures > MAX_RETRIES;
        let backoff_index = usize::try_from(failures - 1).unwrap_or(0).min(RETRY_BACKOFF_SEC.len() - 1);
        let next_attempt_at = (!exhausted).then(|| now + RETRY_BACKOFF_SEC[backoff_index]);
        conn.execute(
            "update deliveries set failed_step=?1, error=?2, failures=?3, next_attempt_at=?4, updated_at=?5 where job_id=?6",
            params![step.as_str(), error, failures, next_attempt_at, now, job_id],
        )?;
        Ok(Some(Failure { step, error: error.to_string(), failures, next_attempt_at }))
    }

    pub fn set_delivery_outcome(&self, job_id: &str, outcome: &str) -> DbResult<()> {
        self.conn()
            .execute("update deliveries set job_outcome=?1 where job_id=?2", params![outcome, job_id])?;
        Ok(())
    }

    pub fn set_delivery_relay_facts(
        &self,
        job_id: &str,
        results_count: i64,
        results_bytes: i64,
        purge_at: Option<f64>,
    ) -> DbResult<()> {
        self.conn().execute(
            "update deliveries set results_count=?1, results_bytes=?2, relay_purge_at=coalesce(?3, relay_purge_at) where job_id=?4",
            params![results_count, results_bytes, purge_at, job_id],
        )?;
        Ok(())
    }

    pub fn set_delivery_verification(&self, job_id: &str, verification: &str, warnings: &[String]) -> DbResult<()> {
        self.conn().execute(
            "update deliveries set verification=?1, warnings_json=?2 where job_id=?3",
            params![verification, json!(warnings).to_string(), job_id],
        )?;
        Ok(())
    }
}
