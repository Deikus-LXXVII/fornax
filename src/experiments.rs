use crate::scrub::scrub_secrets;
use crate::util::{append_private_line, ensure_private_dir, year_month};
use serde_json::Value;
use std::path::{Path, PathBuf};

pub fn experiment_file(dir: &Path, now: f64) -> PathBuf {
    dir.join(format!("{}.jsonl", year_month(now)))
}

pub fn append_experiment(dir: &Path, record: &Value, now: f64) -> std::io::Result<PathBuf> {
    ensure_private_dir(dir)?;
    let path = experiment_file(dir, now);
    let line = scrub_secrets(&record.to_string());
    append_private_line(&path, &line)?;
    Ok(path)
}
