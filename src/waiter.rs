use crate::capabilities::{validate_runtime_request, validate_session_name};
use crate::colab::{Colab, LiveSession, SessionList, CREATE_TIMEOUT_SEC};
use crate::errors::{CapabilityValidationError, ToolError, ToolResult};
use crate::store::{CapacityEvent, Store};
use crate::util::{now_ts, random_unit, truncate_chars};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::{Duration, Instant};

pub struct AttemptContext<'a> {
    pub colab: &'a dyn Colab,
    pub store: &'a Store,
    pub session: &'a str,
    pub high_mem: bool,
    pub base_elapsed_sec: f64,
    pub started: Instant,
}

impl AttemptContext<'_> {
    fn elapsed(&self) -> f64 {
        self.base_elapsed_sec + self.started.elapsed().as_secs_f64()
    }
}

const CREATE_LEASE_TTL_SEC: f64 = CREATE_TIMEOUT_SEC as f64 + 120.0;

struct CreateLease<'a> {
    store: &'a Store,
    id: i64,
}

impl Drop for CreateLease<'_> {
    fn drop(&mut self) {
        let _ = self.store.end_create_lease(self.id);
    }
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

pub fn attempt_tier(
    context: &AttemptContext<'_>,
    tier: &str,
    attempt_num: u32,
    attempts: &mut Vec<Value>,
) -> ToolResult<Option<Value>> {
    let tier_started = Instant::now();
    let before = context.colab.list_sessions();
    let endpoints_before = before.ok.then(|| before.active_endpoints());
    let lease = CreateLease {
        store: context.store,
        id: context.store.begin_create_lease(tier, context.session, now_ts(), CREATE_LEASE_TTL_SEC)?,
    };
    let outcome = context.colab.create_session(context.session, tier, context.high_mem)?;
    let elapsed = context.elapsed();

    let mut timeout_note = String::from("create_timed_out");
    if outcome.timed_out {
        let check = context.colab.list_sessions();
        if check.ok {
            if let Some(live) = check.find_active(context.session) {
                context.store.record_capacity_event(
                    &CapacityEvent {
                        accelerator: tier,
                        success: true,
                        capacity_limited: false,
                        wait_sec: elapsed,
                        session_name: context.session,
                        note: "allocated_after_timeout",
                    },
                    now_ts(),
                )?;
                return Ok(Some(json!({
                    "allocated": true,
                    "session": context.session,
                    "accelerator": if live.accelerator.is_empty() { tier } else { live.accelerator.as_str() },
                    "wait_sec": round1(elapsed),
                    "attempts": attempts,
                })));
            }
            let orphan_note = settle_orphan_after_timeout(context, tier, lease.id, endpoints_before.as_ref(), &check)?;
            timeout_note = format!("create_timed_out; {orphan_note}");
        } else {
            timeout_note = String::from("create_timed_out; orphan_check_skipped: session list after the request failed");
        }
        eprintln!("fornax create timed out session={} tier={tier}; {timeout_note}", context.session);
    }
    drop(lease);

    if outcome.ok || outcome.capacity_limited || outcome.timed_out {
        let note = if outcome.ok {
            "allocated".to_string()
        } else if outcome.timed_out {
            timeout_note
        } else {
            truncate_chars(&outcome.output, 200)
        };
        context.store.record_capacity_event(
            &CapacityEvent {
                accelerator: tier,
                success: outcome.ok,
                capacity_limited: outcome.capacity_limited,
                wait_sec: if outcome.ok { elapsed } else { tier_started.elapsed().as_secs_f64() },
                session_name: context.session,
                note: &note,
            },
            now_ts(),
        )?;
    }
    attempts.push(json!({
        "attempt": attempt_num,
        "tier": tier,
        "ok": outcome.ok,
        "capacity_limited": outcome.capacity_limited,
        "invalid_request": outcome.invalid_request,
        "elapsed_sec": round1(elapsed),
    }));

    let failure = |extra: Value| -> Value {
        let mut base = json!({
            "allocated": false,
            "wait_sec": round1(elapsed),
            "attempts": attempts,
        });
        if let (Some(target), Some(source)) = (base.as_object_mut(), extra.as_object()) {
            for (key, value) in source {
                target.insert(key.clone(), value.clone());
            }
        }
        base
    };

    if outcome.ok {
        return Ok(Some(json!({
            "allocated": true,
            "session": context.session,
            "accelerator": outcome.accelerator,
            "wait_sec": round1(elapsed),
            "attempts": attempts,
        })));
    }
    if outcome.auth_required {
        return Ok(Some(failure(json!({"auth_required": true, "error": outcome.output}))));
    }
    if outcome.quota_exceeded {
        return Ok(Some(failure(json!({"quota_exceeded": true, "error": outcome.output}))));
    }
    if outcome.invalid_request {
        return Ok(Some(failure(json!({
            "invalid_request": true,
            "error": outcome.output,
            "hint": format!(
                "Colab rejected the request for {tier} with HTTP 400. Inspect fornax_capabilities and verify parameters or account tier eligibility before assuming temporary GPU unavailability."
            ),
        }))));
    }
    if !outcome.capacity_limited && !outcome.timed_out {
        return Ok(Some(failure(json!({"error": outcome.output}))));
    }
    Ok(None)
}

fn settle_orphan_after_timeout(
    context: &AttemptContext<'_>,
    tier: &str,
    lease_id: i64,
    endpoints_before: Option<&HashSet<String>>,
    listed: &SessionList,
) -> ToolResult<String> {
    let Some(before) = endpoints_before else {
        return Ok(String::from("orphan_check_skipped: session list before the request failed"));
    };
    let candidates: Vec<&LiveSession> = listed
        .sessions
        .iter()
        .filter(|session| {
            session.is_active()
                && session.is_orphan()
                && !session.endpoint.is_empty()
                && !before.contains(&session.endpoint)
                && same_accelerator(&session.accelerator, tier)
        })
        .collect();
    let [orphan] = candidates.as_slice() else {
        return Ok(if candidates.is_empty() {
            String::from("no_new_orphan")
        } else {
            format!("orphan_ambiguous: {} new unnamed {tier} assignments, none released", candidates.len())
        });
    };
    if context.store.other_create_in_flight(lease_id, tier, now_ts())? {
        return Ok(format!("orphan_kept:{} another {tier} request is in flight", orphan.endpoint));
    }
    let released = context.colab.unassign_endpoint(&orphan.endpoint)?;
    Ok(if released.ok {
        format!("orphan_released:{}", orphan.endpoint)
    } else {
        format!(
            "orphan_release_failed:{} {}",
            orphan.endpoint,
            truncate_chars(&released.output.replace('\n', " | "), 160)
        )
    })
}

fn same_accelerator(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
}

pub fn existing_session_result(
    colab: &dyn Colab,
    session: &str,
    tiers: &[String],
) -> Result<Option<Value>, CapabilityValidationError> {
    let existing = colab.list_sessions();
    if !existing.ok {
        return Ok(None);
    }
    let Some(live) = existing.find_active(session) else {
        return Ok(None);
    };
    let accelerator = if live.accelerator.is_empty() { "CPU" } else { live.accelerator.as_str() };
    if !tiers.iter().any(|tier| same_accelerator(tier, accelerator)) {
        return Err(CapabilityValidationError::new(
            "session_accelerator_mismatch",
            format!(
                "active session '{session}' already runs on {accelerator}, which is not in the requested tiers [{}]",
                tiers.join(", ")
            ),
            "tiers",
            json!(tiers),
            json!([accelerator]),
            format!(
                "Reuse '{session}' by requesting tier {accelerator}, stop it with fornax_stop_session, or pick another session name."
            ),
        ));
    }
    Ok(Some(json!({
        "allocated": true,
        "reused": true,
        "session": session,
        "accelerator": accelerator,
        "wait_sec": 0.0,
        "attempts": [],
    })))
}

pub struct WaitRequest<'a> {
    pub session: &'a str,
    pub tiers: &'a [String],
    pub high_mem: bool,
    pub max_wait_sec: f64,
    pub poll_interval_sec: f64,
}

pub fn wait_for_runtime(
    colab: &dyn Colab,
    store: &Store,
    request: &WaitRequest<'_>,
    sleep: &mut dyn FnMut(Duration),
) -> ToolResult<Value> {
    let clean_session = validate_session_name(request.session)?;
    let caps = colab.capabilities();
    let ordered_tiers = validate_runtime_request(request.tiers, request.high_mem, Some(&caps))?;
    let started = Instant::now();
    let mut attempts: Vec<Value> = Vec::new();
    let mut attempt_num: u32 = 0;

    if let Some(reused) = existing_session_result(colab, &clean_session, &ordered_tiers)? {
        return Ok(reused);
    }

    let timed_out = |attempts: &Vec<Value>| {
        json!({
            "allocated": false,
            "timed_out": true,
            "wait_sec": round1(started.elapsed().as_secs_f64()),
            "attempts": attempts,
        })
    };

    loop {
        attempt_num += 1;
        for tier in &ordered_tiers {
            if attempt_num > 1 && started.elapsed().as_secs_f64() >= request.max_wait_sec {
                return Ok(timed_out(&attempts));
            }
            let context = AttemptContext {
                colab,
                store,
                session: &clean_session,
                high_mem: request.high_mem,
                base_elapsed_sec: 0.0,
                started,
            };
            if let Some(result) = attempt_tier(&context, tier, attempt_num, &mut attempts)? {
                return Ok(result);
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed >= request.max_wait_sec {
            return Ok(timed_out(&attempts));
        }
        let jitter = 0.85 + 0.30 * random_unit();
        let delay = (request.poll_interval_sec * jitter)
            .max(1.0)
            .min((request.max_wait_sec - elapsed).max(0.1));
        sleep(Duration::from_secs_f64(delay));
    }
}

pub fn queue_failure_message(result: &Value) -> String {
    let text = result
        .get("error")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| result.get("hint").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "allocation failed".to_string());
    let kind = ["auth_required", "quota_exceeded", "invalid_request"]
        .iter()
        .find(|flag| result.get(**flag).and_then(Value::as_bool) == Some(true))
        .map_or("error", |flag| *flag);
    truncate_chars(&format!("{kind}: {text}"), 400)
}

pub fn ensure_runtime_request_valid(
    colab: &dyn Colab,
    session: &str,
    tiers: &[String],
    high_mem: bool,
) -> Result<(String, Vec<String>), ToolError> {
    let clean_session = validate_session_name(session)?;
    let caps = colab.capabilities();
    let ordered = validate_runtime_request(tiers, high_mem, Some(&caps))?;
    Ok((clean_session, ordered))
}
