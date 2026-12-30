use crate::delivery::Delivery;
use crate::engine::Engine;
use crate::store::Store;
use crate::wake::T3LoginState;
use serde_json::{json, Value};

fn escape_label(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', " ")
}

fn emit_family(lines: &mut Vec<String>, name: &str, help: &str, samples: Vec<String>) {
    if samples.is_empty() {
        return;
    }
    lines.push(format!("# HELP {name} {help}"));
    lines.push(format!("# TYPE {name} gauge"));
    lines.extend(samples);
}

pub fn render_prometheus_metrics(store: &Store, now: f64) -> Result<String, rusqlite::Error> {
    let mut lines: Vec<String> = Vec::new();
    if let Some(usage) = store.latest_usage()? {
        if let Some(balance) = usage["balance_cu"].as_f64() {
            emit_family(&mut lines, "fornax_cu_balance", "Remaining Google Colab compute units.", vec![format!("fornax_cu_balance {balance}")]);
        }
        if let Some(assignments) = usage["active_assignments"].as_i64() {
            emit_family(
                &mut lines,
                "fornax_active_assignments",
                "Active Colab runtime assignments.",
                vec![format!("fornax_active_assignments {assignments}")],
            );
        }
        let rate_samples: Vec<String> = usage["rates_cu_per_hour"]
            .as_object()
            .map(|rates| {
                rates
                    .iter()
                    .filter_map(|(tier, rate)| {
                        rate.as_f64()
                            .map(|rate| format!("fornax_tier_rate_cu_per_hour{{accelerator=\"{}\"}} {rate}", escape_label(tier)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        emit_family(&mut lines, "fornax_tier_rate_cu_per_hour", "Hourly compute unit burn rate per accelerator.", rate_samples);
    }

    let sessions = store.list_sessions(true)?;
    emit_family(
        &mut lines,
        "fornax_active_sessions",
        "Number of currently active Colab sessions.",
        vec![format!("fornax_active_sessions {}", sessions.len())],
    );

    let mut families: [(&str, &str, Vec<String>); 7] = [
        ("fornax_session_gpu_util_pct", "GPU utilization percentage per session.", Vec::new()),
        ("fornax_session_vram_used_mb", "GPU VRAM used in MiB per session.", Vec::new()),
        ("fornax_session_vram_total_mb", "GPU VRAM total in MiB per session.", Vec::new()),
        ("fornax_session_temp_c", "GPU temperature in Celsius per session.", Vec::new()),
        ("fornax_session_power_w", "GPU power draw in Watts per session.", Vec::new()),
        ("fornax_session_cpu_pct", "CPU load percentage per session.", Vec::new()),
        ("fornax_session_ram_used_mb", "System RAM used in MiB per session.", Vec::new()),
    ];
    for session in &sessions {
        let accelerator = if session.accelerator.is_empty() { "CPU" } else { session.accelerator.as_str() };
        let labels = format!("session=\"{}\",accelerator=\"{}\"", escape_label(&session.name), escape_label(accelerator));
        let values = [
            session.gpu_util_pct,
            session.vram_used_mb,
            session.vram_total_mb,
            session.temp_c,
            session.power_w,
            session.cpu_pct,
            session.ram_used_mb,
        ];
        for (family, value) in families.iter_mut().zip(values) {
            if let Some(value) = value {
                family.2.push(format!("{}{{{labels}}} {value}", family.0));
            }
        }
    }
    for (name, help, samples) in families {
        emit_family(&mut lines, name, help, samples);
    }

    let jobs: Vec<_> = store.list_jobs("")?.into_iter().take(30).collect();
    let mut progress: Vec<String> = Vec::new();
    let mut loss: Vec<String> = Vec::new();
    let mut step: Vec<String> = Vec::new();
    for job in &jobs {
        let labels = format!("job_id=\"{}\",session=\"{}\"", escape_label(&job.job_id), escape_label(&job.session_name));
        if let Some(value) = job.progress_pct {
            progress.push(format!("fornax_job_progress_pct{{{labels}}} {value}"));
        }
        if let Some(value) = job.loss {
            loss.push(format!("fornax_job_loss{{{labels}}} {value}"));
        }
        if let Some(value) = job.step {
            step.push(format!("fornax_job_step{{{labels}}} {value}"));
        }
    }
    emit_family(&mut lines, "fornax_job_progress_pct", "Training or job completion percentage.", progress);
    emit_family(&mut lines, "fornax_job_loss", "Latest observed training loss.", loss);
    emit_family(&mut lines, "fornax_job_step", "Latest observed training step.", step);

    let activity = store.activity()?;
    emit_family(
        &mut lines,
        "fornax_running_jobs",
        "Number of jobs currently running.",
        vec![format!("fornax_running_jobs {}", activity.running_jobs)],
    );
    emit_family(
        &mut lines,
        "fornax_queued_gpu_waits",
        "Number of queued asynchronous GPU waits.",
        vec![format!("fornax_queued_gpu_waits {}", activity.queued_waits)],
    );

    let capacity = store.capacity_summary(168, now)?;
    let mut ratio: Vec<String> = Vec::new();
    let mut wait: Vec<String> = Vec::new();
    for tier in capacity["tiers"].as_array().cloned().unwrap_or_default() {
        let label = format!("accelerator=\"{}\"", escape_label(tier["accelerator"].as_str().unwrap_or("")));
        if let Some(value) = tier["success_ratio"].as_f64() {
            ratio.push(format!("fornax_capacity_success_ratio{{{label}}} {value}"));
        }
        if let Some(value) = tier["avg_wait_sec"].as_f64() {
            wait.push(format!("fornax_capacity_avg_wait_seconds{{{label}}} {value}"));
        }
    }
    emit_family(&mut lines, "fornax_capacity_success_ratio", "Allocation success ratio per accelerator tier (7d).", ratio);
    emit_family(&mut lines, "fornax_capacity_avg_wait_seconds", "Average wait seconds to allocate tier (7d).", wait);

    Ok(lines.join("\n") + "\n")
}

pub fn full_overview(engine: &Engine, now: f64) -> Result<Value, rusqlite::Error> {
    let sessions = engine.store.list_sessions(true)?;
    let jobs = engine.store.list_jobs("")?;
    let running = jobs.iter().filter(|job| job.status == "running").count();
    let waits = engine.store.list_waits(true)?;
    let deliveries = engine.store.list_deliveries()?;
    let t3_state = engine.t3_login_state(now);
    let mut job_payloads: Vec<Value> = Vec::new();
    for job in jobs.iter().take(30) {
        let mut payload = job.to_json(now);
        if let Some(delivery) = deliveries.iter().find(|delivery| delivery.job_id == job.job_id) {
            payload["delivery"] = delivery.to_json(now);
        }
        job_payloads.push(payload);
    }
    Ok(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "ts": now,
        "t3_login": t3_state.overview_value(),
        "usage": engine.store.latest_usage()?,
        "active_sessions_count": sessions.len(),
        "active_jobs_count": running,
        "attention": attention_entries(&deliveries, &t3_state, now),
        "journal_write_failures": engine.journal_write_failures(),
        "sessions": sessions.iter().map(|session| session.to_json(now)).collect::<Vec<_>>(),
        "jobs": job_payloads,
        "queue": waits.iter().map(|wait| wait.to_json()).collect::<Vec<_>>(),
        "capacity": engine.store.capacity_summary(168, now)?,
        "poller": engine.last_poll_status(),
    }))
}

pub fn attention_entries(deliveries: &[Delivery], t3_state: &T3LoginState, now: f64) -> Vec<Value> {
    let mut entries: Vec<Value> = deliveries.iter().filter_map(|delivery| delivery.attention_entry(now)).collect();
    if let Some(entry) = t3_state.attention_entry() {
        entries.push(entry);
    }
    entries
}

pub const COMPACT_OVERVIEW_BUDGET: usize = 1400;
const MAX_COMPACT_ATTENTION: usize = 3;
const MAX_COMPACT_JOBS: usize = 6;
const MAX_COMPACT_VMS: usize = 5;
const MAX_COMPACT_WAITS: usize = 3;

fn round_to(value: f64, decimals: i32) -> f64 {
    let factor = 10f64.powi(decimals);
    (value * factor).round() / factor
}

fn is_empty_container(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

fn drop_nulls(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, inner)| (key, drop_nulls(inner)))
                .filter(|(_, inner)| !inner.is_null() && !is_empty_container(inner))
                .collect(),
        ),
        other => other,
    }
}

pub fn compact_overview(engine: &Engine, now: f64) -> Result<Value, rusqlite::Error> {
    let sessions = engine.store.list_sessions(true)?;
    let jobs = engine.store.list_jobs("")?;
    let waits = engine.store.list_waits(true)?;
    let usage = engine.store.latest_usage()?;
    let deliveries = engine.store.list_deliveries()?;
    let t3_state = engine.t3_login_state(now);
    let mut attention_list = attention_entries(&deliveries, &t3_state, now);
    let mut hidden_attention = attention_list.len().saturating_sub(MAX_COMPACT_ATTENTION);
    attention_list.truncate(MAX_COMPACT_ATTENTION);

    let mut vm_entries: Vec<Value> = sessions
        .iter()
        .map(|session| {
            let vram_pct = match (session.vram_used_mb, session.vram_total_mb) {
                (Some(used), Some(total)) if total > 0.0 => Some(round_to(100.0 * used / total, 0)),
                _ => None,
            };
            drop_nulls(json!({
                "n": session.name,
                "a": session.accelerator,
                "gpu": session.gpu_util_pct.map(|value| round_to(value, 0)),
                "vram": vram_pct,
                "stop": session.auto_stop_after_ts.map(|deadline| (deadline - now).max(0.0).round()),
            }))
        })
        .collect();
    let mut relevant: Vec<&crate::store::Job> = jobs
        .iter()
        .filter(|job| job.status == "running" || job.stop_pending)
        .collect();
    let others = jobs.iter().filter(|job| !(job.status == "running" || job.stop_pending));
    relevant.extend(others.take(2));
    let mut job_entries: Vec<Value> = relevant
        .iter()
        .map(|job| {
            drop_nulls(json!({
                "id": job.job_id,
                "st": job.status,
                "pct": job.progress_pct.map(|value| round_to(value, 1)),
                "loss": job.loss.map(|value| round_to(value, 4)),
                "al": job.alerts,
                "stop": job.auto_stop_in_sec(now),
                "eff": job.efficiency.hint.as_ref().map(crate::efficiency::compact_hint),
                "dx": job.diagnosis.as_ref().and_then(|found| found.get("kind").cloned()),
                "dl": deliveries
                    .iter()
                    .find(|delivery| delivery.job_id == job.job_id && !delivery.is_settled())
                    .map(|delivery| delivery.state_name()),
            }))
        })
        .collect();
    let mut wait_entries: Vec<Value> = waits
        .iter()
        .map(|wait| {
            drop_nulls(json!({
                "id": wait.wait_id,
                "s": wait.session_name,
                "t": wait.tiers,
                "held_by": wait.hold.as_ref().map(|hold| hold.holders.iter().map(|holder| &holder.session).collect::<Vec<_>>()),
            }))
        })
        .collect();

    let hidden = |total: usize, cap: usize| total.saturating_sub(cap);
    let journal_failures = engine.journal_write_failures();
    let mut hidden_jobs = hidden(job_entries.len(), MAX_COMPACT_JOBS) + jobs.len().saturating_sub(relevant.len());
    let mut hidden_vms = hidden(vm_entries.len(), MAX_COMPACT_VMS);
    let mut hidden_waits = hidden(wait_entries.len(), MAX_COMPACT_WAITS);
    job_entries.truncate(MAX_COMPACT_JOBS);
    vm_entries.truncate(MAX_COMPACT_VMS);
    wait_entries.truncate(MAX_COMPACT_WAITS);

    loop {
        let candidate = drop_nulls(json!({
            "v": env!("CARGO_PKG_VERSION"),
            "t3_login": t3_state.overview_value(),
            "cu": usage.as_ref().and_then(|found| found["balance_cu"].as_f64()).map(|value| round_to(value, 1)),
            "vms": vm_entries,
            "jobs": job_entries,
            "q": wait_entries,
            "attention": attention_list,
            "journal_write_failures": (journal_failures > 0).then_some(journal_failures),
            "more": {
                "jobs": (hidden_jobs > 0).then_some(hidden_jobs),
                "vms": (hidden_vms > 0).then_some(hidden_vms),
                "q": (hidden_waits > 0).then_some(hidden_waits),
                "attention": (hidden_attention > 0).then_some(hidden_attention),
            },
        }));
        if candidate.to_string().len() <= COMPACT_OVERVIEW_BUDGET {
            return Ok(candidate);
        }
        if job_entries.iter().any(|entry| entry.get("eff").is_some()) {
            for entry in job_entries.iter_mut() {
                if let Some(map) = entry.as_object_mut() {
                    map.remove("eff");
                }
            }
        } else if !job_entries.is_empty() {
            job_entries.pop();
            hidden_jobs += 1;
        } else if !vm_entries.is_empty() {
            vm_entries.pop();
            hidden_vms += 1;
        } else if !wait_entries.is_empty() {
            wait_entries.pop();
            hidden_waits += 1;
        } else if !attention_list.is_empty() {
            attention_list.pop();
            hidden_attention += 1;
        } else {
            return Ok(candidate);
        }
    }
}
