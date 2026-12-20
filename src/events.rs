use crate::scrub::scrub_secrets;
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventKind {
    GpuAllocated,
    GpuWaitTimedOut,
    GpuWaitFailed,
    JobCompleted,
    JobFailed,
    JobSessionLost,
    AutoStopWarning,
    IdleJobDetected,
    LowGpuUtilization,
    LowVramUnderuse,
    TrainingDiverged,
    DeliveryFailed,
}

#[derive(Debug, Clone, Copy)]
pub struct EventSpec {
    pub kind: EventKind,
    pub name: &'static str,
    pub summary_template: &'static str,
    pub next_action: &'static str,
}

pub const EVENT_REGISTRY: [EventSpec; 12] = [
    EventSpec {
        kind: EventKind::GpuAllocated,
        name: "gpu_allocated",
        summary_template: "wait {wait_id} allocated {accelerator} on {session}",
        next_action: "Check job_id or launch_error in the payload; if no job is running, launch one before auto_stop_in_sec or stop the session.",
    },
    EventSpec {
        kind: EventKind::GpuWaitTimedOut,
        name: "gpu_wait_timed_out",
        summary_template: "wait {wait_id} for {session} timed out",
        next_action: "Check fornax_capacity and requeue fornax_wait_gpu with broader tiers or a longer max_wait_sec if still needed.",
    },
    EventSpec {
        kind: EventKind::GpuWaitFailed,
        name: "gpu_wait_failed",
        summary_template: "wait {wait_id} for {session} failed",
        next_action: "Inspect the error in the payload, fix the request or Colab authentication, and retry fornax_wait_gpu.",
    },
    EventSpec {
        kind: EventKind::JobCompleted,
        name: "job_completed",
        summary_template: "job {job_id} completed on {session}",
        next_action: "Inspect results with fornax_job_status; the VM stops automatically if auto_stop_in_sec is set, otherwise stop it when done.",
    },
    EventSpec {
        kind: EventKind::JobFailed,
        name: "job_failed",
        summary_template: "job {job_id} failed on {session}",
        next_action: "Inspect diagnosis and log tail with fornax_job_status; fix the root cause before relaunching or stop the session.",
    },
    EventSpec {
        kind: EventKind::JobSessionLost,
        name: "job_session_lost",
        summary_template: "job {job_id} lost session {session}",
        next_action: "Check fornax_sessions and fornax_job_status; recover synced outputs and relaunch on a new session if needed.",
    },
    EventSpec {
        kind: EventKind::AutoStopWarning,
        name: "auto_stop_warning",
        summary_template: "session {session} stops in {auto_stop_in_sec}s for job {job_id}",
        next_action: "Call fornax_job_status with extend_auto_stop_sec if you need more time, or let the VM stop.",
    },
    EventSpec {
        kind: EventKind::IdleJobDetected,
        name: "idle_job_detected",
        summary_template: "job {job_id} on {session} appears idle",
        next_action: "Inspect fornax_job_status and logs; fix the stall or stop the session to avoid wasting compute units.",
    },
    EventSpec {
        kind: EventKind::LowGpuUtilization,
        name: "low_gpu_utilization",
        summary_template: "job {job_id} on {session} has low GPU utilization",
        next_action: "Read efficiency_hint in fornax_job_status to pack micro-batch size, tune DataLoader workers, or pick a smaller tier.",
    },
    EventSpec {
        kind: EventKind::LowVramUnderuse,
        name: "low_vram_underuse",
        summary_template: "job {job_id} on {session} underuses VRAM",
        next_action: "Read efficiency_hint in fornax_job_status to raise micro-batch size or move to a smaller GPU tier.",
    },
    EventSpec {
        kind: EventKind::TrainingDiverged,
        name: "training_diverged",
        summary_template: "job {job_id} on {session} diverged ({reason})",
        next_action: "Inspect loss and logs with fornax_job_status; stop or adjust the run if divergence is real.",
    },
    EventSpec {
        kind: EventKind::DeliveryFailed,
        name: "delivery_failed",
        summary_template: "artifact delivery for job {job_id} failed at {step}",
        next_action: "Inspect delivery details with fornax_job_status and recover outputs before relay retention or VM stop expires.",
    },
];

impl EventKind {
    pub fn spec(self) -> &'static EventSpec {
        EVENT_REGISTRY
            .iter()
            .find(|entry| entry.kind == self)
            .expect("every EventKind variant exists in EVENT_REGISTRY")
    }

    pub fn name(self) -> &'static str {
        self.spec().name
    }

    pub fn from_name(name: &str) -> Option<EventKind> {
        EVENT_REGISTRY.iter().find(|entry| entry.name == name).map(|entry| entry.kind)
    }

    pub fn all() -> &'static [EventSpec] {
        &EVENT_REGISTRY
    }
}

fn format_placeholder_value(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) if !text.is_empty() => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::Bool(flag)) => flag.to_string(),
        _ => "unknown".to_string(),
    }
}

fn render_template(template: &str, payload: &Value) -> String {
    let mut rendered = String::with_capacity(template.len() + 32);
    let mut remainder = template;
    while let Some(open) = remainder.find('{') {
        rendered.push_str(&remainder[..open]);
        let after_open = &remainder[open + 1..];
        let Some(close) = after_open.find('}') else {
            rendered.push('{');
            rendered.push_str(after_open);
            return rendered;
        };
        let key = &after_open[..close];
        rendered.push_str(&format_placeholder_value(payload.get(key)));
        remainder = &after_open[close + 1..];
    }
    rendered.push_str(remainder);
    rendered
}

pub fn render_event(id: i64, kind: EventKind, payload: &Value) -> String {
    let spec = kind.spec();
    let mut object = match payload {
        Value::Object(map) => map.clone(),
        _ => Map::new(),
    };
    object.insert("event".to_string(), Value::String(spec.name.to_string()));
    let compact = Value::Object(object);
    let summary = scrub_secrets(&render_template(spec.summary_template, &compact));
    let json_line = scrub_secrets(&compact.to_string());
    format!("[fornax] #{id} {}: {summary}\nNext: {}\n{json_line}", spec.name, spec.next_action)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashSet;

    #[test]
    fn registry_contains_unique_named_events_with_actions() {
        let mut names = HashSet::new();
        for entry in EventKind::all() {
            assert!(names.insert(entry.name), "duplicate event {}", entry.name);
            assert!(!entry.summary_template.is_empty());
            assert!(!entry.next_action.is_empty());
            assert_eq!(EventKind::from_name(entry.name), Some(entry.kind));
        }
        assert_eq!(EventKind::all().len(), 12);
    }

    #[test]
    fn renderer_outputs_header_next_and_compact_json_and_scrubs_secrets() {
        let message = render_event(
            42,
            EventKind::JobFailed,
            &json!({
                "job_id": "job-1",
                "session": "s1",
                "last_line": "HF_TOKEN=hf_1234567890abcdefghij123456",
            }),
        );
        let lines: Vec<&str> = message.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "[fornax] #42 job_failed: job job-1 failed on s1");
        assert!(lines[1].starts_with("Next: "));
        let parsed: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(parsed["event"], "job_failed");
        assert_eq!(parsed["job_id"], "job-1");
        assert!(!message.contains("hf_1234567890"));
    }

    #[test]
    fn renderer_handles_missing_placeholders_gracefully() {
        let message = render_event(7, EventKind::TrainingDiverged, &json!({"job_id": "job-9", "session": "g4"}));
        assert!(message.starts_with("[fornax] #7 training_diverged: job job-9 on g4 diverged (unknown)\nNext: "));
    }
}
