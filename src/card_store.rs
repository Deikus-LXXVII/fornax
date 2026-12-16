use crate::experiment_card::JobTelemetry;
use crate::store::{DbResult, Store};
use rusqlite::{params, OptionalExtension};
use serde_json::Value;

#[derive(Debug, Clone, Default)]
pub struct JobExperimentState {
    pub experiment: Option<Value>,
    pub preflight: Option<Value>,
    pub telemetry: JobTelemetry,
}

fn parse_json(raw: Option<String>) -> Option<Value> {
    raw.and_then(|text| serde_json::from_str::<Value>(&text).ok()).filter(|value| !value.is_null())
}

impl Store {
    pub fn job_experiment_state(&self, job_id: &str) -> DbResult<JobExperimentState> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "select experiment_json, preflight_json, telemetry_json from jobs where job_id=?",
                [job_id],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                },
            )
            .optional()?;
        Ok(match row {
            Some((experiment, preflight, telemetry)) => JobExperimentState {
                experiment: parse_json(experiment),
                preflight: parse_json(preflight),
                telemetry: telemetry.map(|text| JobTelemetry::from_json_text(&text)).unwrap_or_default(),
            },
            None => JobExperimentState::default(),
        })
    }

    pub fn set_job_experiment(&self, job_id: &str, experiment: &Value) -> DbResult<()> {
        self.conn().execute(
            "update jobs set experiment_json=? where job_id=?",
            params![experiment.to_string(), job_id],
        )?;
        Ok(())
    }

    pub fn record_job_sample(&self, job_id: &str, ts: f64, util_pct: Option<f64>, vram_used_mb: Option<f64>) -> DbResult<()> {
        let conn = self.conn();
        let stored: Option<Option<String>> = conn
            .query_row("select telemetry_json from jobs where job_id=?", [job_id], |row| row.get(0))
            .optional()?;
        let Some(stored) = stored else {
            return Ok(());
        };
        let mut telemetry = stored.map(|text| JobTelemetry::from_json_text(&text)).unwrap_or_default();
        if telemetry.record(ts, util_pct, vram_used_mb) {
            conn.execute(
                "update jobs set telemetry_json=? where job_id=?",
                params![telemetry.to_json_text(), job_id],
            )?;
        }
        Ok(())
    }

    pub fn mark_running_jobs_stopped(&self, session: &str) -> DbResult<()> {
        self.conn().execute(
            "update jobs set experiment_json=json_set(coalesce(experiment_json, '{}'), '$.stopped_by_fornax', json('true'))
             where session_name=? and status='running'",
            [session],
        )?;
        Ok(())
    }

    pub fn set_job_card(&self, job_id: &str, card: &Value) -> DbResult<()> {
        self.conn().execute(
            "update jobs set card_json=? where job_id=?",
            params![card.to_string(), job_id],
        )?;
        Ok(())
    }

    pub fn list_experiment_cards(&self, limit: i64) -> DbResult<Vec<Value>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select card_json from jobs where card_json is not null order by coalesce(finished_at, updated_at) desc limit ?",
        )?;
        let rows = statement
            .query_map([limit], |row| row.get::<_, String>(0))?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows.into_iter().filter_map(|text| serde_json::from_str::<Value>(&text).ok()).collect())
    }

    pub fn overlapping_job_windows(
        &self,
        session: &str,
        excluding_job_id: &str,
        start: f64,
        end: f64,
        now: f64,
    ) -> DbResult<Vec<(f64, f64)>> {
        let conn = self.conn();
        let mut statement = conn.prepare(
            "select created_at, finished_at from jobs where session_name=? and job_id!=? and created_at < ?",
        )?;
        let rows = statement
            .query_map(params![session, excluding_job_id, end], |row| {
                Ok((row.get::<_, f64>(0)?, row.get::<_, Option<f64>>(1)?))
            })?
            .collect::<DbResult<Vec<_>>>()?;
        Ok(rows
            .into_iter()
            .map(|(created, finished)| (created, finished.unwrap_or(now.max(end))))
            .filter(|(_, finished)| *finished > start)
            .collect())
    }

    pub fn balance_delta_between(&self, job_id: &str, start: f64, end: f64, tolerance_sec: f64) -> DbResult<Option<f64>> {
        let conn = self.conn();
        let before: Option<(f64, f64)> = conn
            .query_row(
                "select ts, balance_cu from usage_snapshots where ts <= ? and ts >= ? and balance_cu is not null order by ts desc limit 1",
                params![start, start - tolerance_sec],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let after: Option<(f64, f64)> = conn
            .query_row(
                "select ts, balance_cu from usage_snapshots where ts >= ? and ts <= ? and balance_cu is not null order by ts asc limit 1",
                params![end, end + tolerance_sec],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (Some((before_ts, before_balance)), Some((after_ts, after_balance))) = (before, after) else {
            return Ok(None);
        };
        let mut window_statement = conn.prepare(
            "select balance_cu from usage_snapshots where ts >= ? and ts <= ? and balance_cu is not null order by ts asc",
        )?;
        let window_balances = window_statement
            .query_map(params![before_ts, after_ts], |row| row.get::<_, f64>(0))?
            .collect::<DbResult<Vec<_>>>()?;
        if window_balances.windows(2).any(|pair| pair[1] > pair[0]) || after_balance > before_balance {
            return Ok(None);
        }
        let other_jobs: i64 = conn.query_row(
            "select count(*) from jobs where job_id != ? and created_at < ? and coalesce(finished_at, 1e18) > ?",
            params![job_id, after_ts, before_ts],
            |row| row.get(0),
        )?;
        let crowded_snapshots: i64 = conn.query_row(
            "select count(*) from usage_snapshots where ts >= ? and ts <= ? and (active_assignments is null or active_assignments > 1)",
            params![before_ts, after_ts],
            |row| row.get(0),
        )?;
        if other_jobs > 0 || crowded_snapshots > 0 {
            return Ok(None);
        }
        Ok(Some(before_balance - after_balance))
    }
}
