use crate::capabilities::{validate_runtime_request, validate_session_name};
use crate::colab::{Colab, ReleaseOutcome, SessionList};
use crate::errors::{CapabilityValidationError, ToolError, ToolResult};
use crate::scrub::scrub_colab_output;
use crate::store::{CapacityEvent, SlotHold, SlotHolder, Store};
use crate::util::{now_ts, random_unit, truncate_chars};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub const HELD_WAIT_RECHECK_SEC: f64 = 900.0;
const SCARCE_GPUS: [&str; 3] = ["G4", "A100", "H100"];

pub struct AttemptContext<'a> {
    pub colab: &'a dyn Colab,
    pub store: &'a Store,
    pub session: &'a str,
    pub sessions_before: &'a SessionList,
    pub high_mem: bool,
    pub base_elapsed_sec: f64,
    pub started: Instant,
}

impl AttemptContext<'_> {
    fn elapsed(&self) -> f64 {
        self.base_elapsed_sec + self.started.elapsed().as_secs_f64()
    }
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

#[derive(Debug, Clone, PartialEq)]
pub enum TierAttempt {
    Settled(Value),
    NoCapacity,
    RefusedForOwnVm,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RoundOutcome {
    Settled(Value),
    HeldBy(Vec<SlotHolder>),
    TryLater,
}

pub fn attempt_round(
    context: &AttemptContext<'_>,
    tiers: &[String],
    attempt_num: u32,
    attempts: &mut Vec<Value>,
    out_of_time: &dyn Fn() -> bool,
) -> ToolResult<RoundOutcome> {
    let mut only_session_refusals = true;
    for (index, tier) in tiers.iter().enumerate() {
        let every_answer_was_a_session_refusal = index > 0 && only_session_refusals;
        if !every_answer_was_a_session_refusal && out_of_time() {
            return Ok(RoundOutcome::Settled(json!({"allocated": false, "timed_out": true})));
        }
        match attempt_tier(context, tier, attempt_num, attempts)? {
            TierAttempt::Settled(result) => return Ok(RoundOutcome::Settled(result)),
            TierAttempt::NoCapacity => only_session_refusals = false,
            TierAttempt::RefusedForOwnVm => {}
        }
    }
    if only_session_refusals {
        return Ok(RoundOutcome::HeldBy(slot_holders(context.sessions_before)));
    }
    Ok(RoundOutcome::TryLater)
}

fn slot_holders(sessions: &SessionList) -> Vec<SlotHolder> {
    sessions
        .sessions
        .iter()
        .filter(|session| sessions.ok && session.is_active())
        .map(|session| SlotHolder { session: session.key(), accelerator: session.accelerator.clone() })
        .collect()
}

pub fn still_holds_slot(hold: &SlotHold, sessions: &SessionList, now: f64) -> bool {
    if !sessions.ok {
        return true;
    }
    let active = slot_holders(sessions);
    now - hold.since < HELD_WAIT_RECHECK_SEC
        && hold.holders.iter().all(|holder| active.iter().any(|current| current.session == holder.session))
}

pub fn attempt_tier(
    context: &AttemptContext<'_>,
    tier: &str,
    attempt_num: u32,
    attempts: &mut Vec<Value>,
) -> ToolResult<TierAttempt> {
    let tier_started = Instant::now();
    let outcome = context.colab.create_session(context.session, tier, context.high_mem)?;
    let elapsed = context.elapsed();
    let refused_for_own_vm = outcome.too_many_sessions() && !slot_holders(context.sessions_before).is_empty();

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
                        own_vm_refusal: false,
                        wait_sec: elapsed,
                        session_name: context.session,
                        note: "allocated_after_timeout",
                    },
                    now_ts(),
                )?;
                return Ok(TierAttempt::Settled(json!({
                    "allocated": true,
                    "session": context.session,
                    "accelerator": if live.accelerator.is_empty() { tier } else { live.accelerator.as_str() },
                    "wait_sec": round1(elapsed),
                    "attempts": attempts,
                })));
            }
        }
        let released = context.colab.release_own_assignment(&outcome);
        if let ReleaseOutcome::Named { session, .. } = &released {
            if session == context.session {
                context.store.record_capacity_event(
                    &CapacityEvent {
                        accelerator: tier,
                        success: true,
                        capacity_limited: false,
                        own_vm_refusal: false,
                        wait_sec: context.elapsed(),
                        session_name: context.session,
                        note: "allocated_after_timeout",
                    },
                    now_ts(),
                )?;
                return Ok(TierAttempt::Settled(json!({
                    "allocated": true,
                    "session": context.session,
                    "accelerator": tier,
                    "wait_sec": round1(context.elapsed()),
                    "attempts": attempts,
                })));
            }
        }
        timeout_note = format!("create_timed_out; {}", released.note());
        eprintln!("fornax create timed out session={} tier={tier}; {timeout_note}", context.session);
    }

    if outcome.ok || outcome.capacity_limited || outcome.timed_out || outcome.refusal.is_some() || refused_for_own_vm {
        let mut note = if outcome.ok {
            "allocated".to_string()
        } else if outcome.timed_out {
            timeout_note
        } else {
            truncate_chars(&outcome.output, 200)
        };
        if let Some(refusal) = &outcome.refusal {
            let body = truncate_chars(&scrub_colab_output(&refusal.body).replace('\n', " "), 1000);
            note = format!("{note}; refusal={body}");
        }
        context.store.record_capacity_event(
            &CapacityEvent {
                accelerator: tier,
                success: outcome.ok,
                capacity_limited: outcome.capacity_limited && !refused_for_own_vm,
                own_vm_refusal: refused_for_own_vm,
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
        "own_vm_refusal": refused_for_own_vm,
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
        return Ok(TierAttempt::Settled(json!({
            "allocated": true,
            "session": context.session,
            "accelerator": outcome.accelerator,
            "wait_sec": round1(elapsed),
            "attempts": attempts,
        })));
    }
    if refused_for_own_vm {
        return Ok(TierAttempt::RefusedForOwnVm);
    }
    if outcome.auth_required {
        return Ok(TierAttempt::Settled(failure(json!({"auth_required": true, "error": outcome.output}))));
    }
    if outcome.quota_exceeded {
        return Ok(TierAttempt::Settled(failure(json!({"quota_exceeded": true, "error": outcome.output}))));
    }
    if outcome.invalid_request {
        return Ok(TierAttempt::Settled(failure(json!({
            "invalid_request": true,
            "error": outcome.output,
            "hint": format!(
                "Colab rejected the request for {tier} with HTTP 400. Inspect fornax_capabilities and verify parameters or account tier eligibility before assuming temporary GPU unavailability."
            ),
        }))));
    }
    if !outcome.capacity_limited && !outcome.timed_out {
        return Ok(TierAttempt::Settled(failure(json!({"error": outcome.output}))));
    }
    Ok(TierAttempt::NoCapacity)
}

fn same_accelerator(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
}

pub fn existing_session_result(
    existing: &SessionList,
    session: &str,
    tiers: &[String],
) -> Result<Option<Value>, CapabilityValidationError> {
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
        let sessions = colab.list_sessions();
        if let Some(reused) = existing_session_result(&sessions, &clean_session, &ordered_tiers)? {
            return Ok(reused);
        }
        let context = AttemptContext {
            colab,
            store,
            session: &clean_session,
            sessions_before: &sessions,
            high_mem: request.high_mem,
            base_elapsed_sec: 0.0,
            started,
        };
        let out_of_time = || attempt_num > 1 && started.elapsed().as_secs_f64() >= request.max_wait_sec;
        match attempt_round(&context, &ordered_tiers, attempt_num, &mut attempts, &out_of_time)? {
            RoundOutcome::Settled(result) if result["timed_out"] == json!(true) => return Ok(timed_out(&attempts)),
            RoundOutcome::Settled(result) => return Ok(result),
            RoundOutcome::HeldBy(holders) => {
                return Ok(json!({
                    "allocated": false,
                    "held_by": SlotHolder::list_to_json(&holders),
                    "hint": "Colab refuses another VM while these VMs of this account run. Repeat with async_wait=true (CLI: --async): Fornax then waits without using up max_wait_sec and asks for the GPU as soon as one of them stops.",
                    "wait_sec": round1(started.elapsed().as_secs_f64()),
                    "attempts": attempts,
                }));
            }
            RoundOutcome::TryLater => {}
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
    Ok((clean_session, ask_l4_before_scarce_gpus(ordered)))
}

fn ask_l4_before_scarce_gpus(mut tiers: Vec<String>) -> Vec<String> {
    let l4 = tiers.iter().position(|tier| tier == "L4");
    let first_scarce = tiers.iter().position(|tier| SCARCE_GPUS.contains(&tier.as_str()));
    if let (Some(from), Some(to)) = (l4, first_scarce) {
        if to < from {
            tiers[to..=from].rotate_right(1);
        }
    }
    tiers
}
