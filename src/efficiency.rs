use serde_json::{json, Value};

pub const WARMUP_SEC: f64 = 180.0;
pub const WINDOW_SEC: f64 = 300.0;
pub const ACTIVE_MIN_GPU_PCT: f64 = 5.0;
pub const LOW_GPU_PCT: f64 = 45.0;
pub const VRAM_LOW_PCT: f64 = 50.0;
pub const FREE_VRAM_MIN_GB: f64 = 12.0;
pub const FREE_VRAM_DISABLE_CHECKPOINTING_GB: f64 = 25.0;
pub const CPU_BOUND_PCT: f64 = 80.0;
pub const MAX_SAMPLES: usize = 240;
pub const GPU_TIERS: [&str; 5] = ["T4", "L4", "G4", "A100", "H100"];

pub const KIND_VRAM_AND_COMPUTE: &str = "underutilized_vram_and_compute";
pub const KIND_CPU_DATALOADER: &str = "cpu_dataloader_bottleneck";
pub const KIND_SYNC_OR_LOOP: &str = "sync_or_loop_overhead";
pub const ALERT_LOW_GPU: &str = "low_gpu_utilization";
pub const ALERT_LOW_VRAM: &str = "low_vram_underuse";
pub const SENSOR_WARMUP_SEC: f64 = 300.0;
pub const SENSOR_GPU_LOW_PCT: f64 = 35.0;
pub const SENSOR_VRAM_LOW_PCT: f64 = 30.0;
pub const STREAK_POLLS: u32 = 5;
pub const NOTIFIED_LOW_GPU: i64 = 1;
pub const NOTIFIED_LOW_VRAM: i64 = 2;

#[derive(Debug, Clone, PartialEq)]
pub struct EfficiencySample {
    pub ts: f64,
    pub gpu_util_pct: f64,
    pub vram_used_mb: f64,
    pub vram_total_mb: f64,
    pub cpu_pct: Option<f64>,
    pub power_w: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct EfficiencyState {
    pub samples: Vec<EfficiencySample>,
    pub hint: Option<Value>,
    pub low_gpu_streak: u32,
    pub low_vram_streak: u32,
}

impl EfficiencyState {
    pub fn from_json_text(text: &str) -> EfficiencyState {
        let Ok(value) = serde_json::from_str::<Value>(text) else {
            return EfficiencyState::default();
        };
        let samples = value
            .get("samples")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        Some(EfficiencySample {
                            ts: item.get("t")?.as_f64()?,
                            gpu_util_pct: item.get("g")?.as_f64()?,
                            vram_used_mb: item.get("v")?.as_f64()?,
                            vram_total_mb: item.get("vt")?.as_f64()?,
                            cpu_pct: item.get("c").and_then(Value::as_f64),
                            power_w: item.get("p").and_then(Value::as_f64),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let streak = |key: &str| value.get(key).and_then(Value::as_u64).unwrap_or(0) as u32;
        EfficiencyState {
            samples,
            hint: value.get("hint").filter(|hint| !hint.is_null()).cloned(),
            low_gpu_streak: streak("low_gpu_streak"),
            low_vram_streak: streak("low_vram_streak"),
        }
    }

    pub fn to_json_text(&self) -> String {
        let samples: Vec<Value> = self
            .samples
            .iter()
            .map(|sample| {
                json!({
                    "t": round1(sample.ts),
                    "g": sample.gpu_util_pct,
                    "v": sample.vram_used_mb,
                    "vt": sample.vram_total_mb,
                    "c": sample.cpu_pct,
                    "p": sample.power_w,
                })
            })
            .collect();
        json!({
            "samples": samples,
            "hint": self.hint,
            "low_gpu_streak": self.low_gpu_streak,
            "low_vram_streak": self.low_vram_streak,
        })
        .to_string()
    }

    pub fn record(&mut self, sample: EfficiencySample) {
        if self.samples.last().is_some_and(|last| sample.ts <= last.ts) {
            return;
        }
        if sample.gpu_util_pct < ACTIVE_MIN_GPU_PCT {
            self.low_gpu_streak = 0;
            self.low_vram_streak = 0;
        } else {
            let vram_pct = 100.0 * sample.vram_used_mb / sample.vram_total_mb;
            self.low_gpu_streak = if sample.gpu_util_pct < SENSOR_GPU_LOW_PCT { self.low_gpu_streak + 1 } else { 0 };
            self.low_vram_streak = if vram_pct < SENSOR_VRAM_LOW_PCT { self.low_vram_streak + 1 } else { 0 };
        }
        self.samples.push(sample);
        if self.samples.len() > MAX_SAMPLES {
            let excess = self.samples.len() - MAX_SAMPLES;
            self.samples.drain(..excess);
        }
    }
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

pub fn is_gpu_tier(accelerator: &str) -> bool {
    GPU_TIERS.contains(&accelerator)
}

pub fn sample_from_probe(
    now: f64,
    gpu_util_pct: Option<f64>,
    vram_used_mb: Option<f64>,
    vram_total_mb: Option<f64>,
    cpu_pct: Option<f64>,
    power_w: Option<f64>,
) -> Option<EfficiencySample> {
    let vram_total = vram_total_mb.filter(|total| *total > 0.0)?;
    Some(EfficiencySample {
        ts: now,
        gpu_util_pct: gpu_util_pct?,
        vram_used_mb: vram_used_mb?,
        vram_total_mb: vram_total,
        cpu_pct,
        power_w,
    })
}

fn recommendations(kind: &str, free_vram_gb: f64) -> Vec<String> {
    match kind {
        KIND_VRAM_AND_COMPUTE => {
            let mut items = vec![
                "Increase the micro-batch size, or pack multiple groups/sequences per forward pass, so each step fills the GPU; reduce gradient_accumulation_steps to match.".to_string(),
            ];
            if free_vram_gb > FREE_VRAM_DISABLE_CHECKPOINTING_GB {
                items.push(format!(
                    "Disable gradient_checkpointing: {free_vram_gb:.0} GB VRAM is free, so recomputing activations only wastes compute."
                ));
            }
            items.push("Enable bf16 with a fused optimizer (fused AdamW) and torch.compile for the model.".to_string());
            items
        }
        KIND_CPU_DATALOADER => vec![
            "Raise DataLoader(num_workers=..., pin_memory=True, persistent_workers=True) up to the VM core count.".to_string(),
            "Pre-tokenize the dataset or stage it to local /content or /dev/shm instead of reading from Drive or the network on every step.".to_string(),
        ],
        _ => vec![
            "Remove per-step .item()/float()/print logging that forces CPU-GPU syncs; log every N steps from accumulated tensors.".to_string(),
            "Fuse small ops or use torch.compile to cut Python loop overhead.".to_string(),
            "Widen eval and checkpoint intervals so they stop interrupting training.".to_string(),
        ],
    }
}

struct WindowStats {
    avg_gpu: f64,
    avg_vram_pct: f64,
    free_vram_gb: f64,
    avg_cpu: f64,
}

fn window_stats(window: &[&EfficiencySample]) -> WindowStats {
    let count = window.len() as f64;
    let avg_gpu = window.iter().map(|sample| sample.gpu_util_pct).sum::<f64>() / count;
    let avg_vram_pct = window
        .iter()
        .map(|sample| 100.0 * sample.vram_used_mb / sample.vram_total_mb)
        .sum::<f64>()
        / count;
    let free_vram_gb = window
        .iter()
        .map(|sample| (sample.vram_total_mb - sample.vram_used_mb) / 1024.0)
        .sum::<f64>()
        / count;
    let cpu_values: Vec<f64> = window.iter().filter_map(|sample| sample.cpu_pct).collect();
    let avg_cpu = if cpu_values.is_empty() {
        0.0
    } else {
        cpu_values.iter().sum::<f64>() / cpu_values.len() as f64
    };
    WindowStats { avg_gpu, avg_vram_pct, free_vram_gb, avg_cpu }
}

fn classify_strict(stats: &WindowStats) -> Option<&'static str> {
    if stats.avg_cpu >= CPU_BOUND_PCT {
        Some(KIND_CPU_DATALOADER)
    } else if stats.avg_vram_pct < VRAM_LOW_PCT && stats.free_vram_gb >= FREE_VRAM_MIN_GB {
        Some(KIND_VRAM_AND_COMPUTE)
    } else if stats.avg_vram_pct >= VRAM_LOW_PCT {
        Some(KIND_SYNC_OR_LOOP)
    } else {
        None
    }
}

fn build_hint(kind: &str, stats: &WindowStats, window_sec: f64, alerts: &[&str], trigger: &str) -> Value {
    json!({
        "kind": kind,
        "avg_gpu_util_pct": round1(stats.avg_gpu),
        "avg_vram_pct": round1(stats.avg_vram_pct),
        "free_vram_gb": round1(stats.free_vram_gb),
        "avg_cpu_pct": round1(stats.avg_cpu),
        "idle_compute_pct": round1(100.0 - stats.avg_gpu),
        "window_sec": window_sec,
        "alerts": alerts,
        "trigger": trigger,
        "recommendations": recommendations(kind, stats.free_vram_gb),
    })
}

pub fn evaluate_efficiency(samples: &[EfficiencySample]) -> Option<Value> {
    let newest = samples.last()?;
    let first = samples.first()?;
    if newest.ts - first.ts < WINDOW_SEC {
        return None;
    }
    let window: Vec<&EfficiencySample> = samples
        .iter()
        .filter(|sample| sample.ts >= newest.ts - WINDOW_SEC)
        .collect();
    if window.len() < 2 {
        return None;
    }
    let stats = window_stats(&window);
    if !(ACTIVE_MIN_GPU_PCT..LOW_GPU_PCT).contains(&stats.avg_gpu) {
        return None;
    }
    let kind = classify_strict(&stats)?;
    Some(build_hint(kind, &stats, WINDOW_SEC, &[ALERT_LOW_GPU], "avg_window"))
}

pub struct Detection {
    pub alerts: Vec<&'static str>,
    pub hint: Value,
}

pub fn detect_inefficiency(state: &EfficiencyState, job_age_sec: f64) -> Option<Detection> {
    let averaged = evaluate_efficiency(&state.samples);
    let sensor_ready = job_age_sec >= SENSOR_WARMUP_SEC;
    let gpu_streak = sensor_ready && state.low_gpu_streak >= STREAK_POLLS;
    let vram_streak = sensor_ready && state.low_vram_streak >= STREAK_POLLS;
    let mut alerts: Vec<&'static str> = Vec::new();
    if averaged.is_some() || gpu_streak {
        alerts.push(ALERT_LOW_GPU);
    }
    if vram_streak {
        alerts.push(ALERT_LOW_VRAM);
    }
    if alerts.is_empty() {
        return None;
    }
    let hint = match averaged {
        Some(mut hint) => {
            hint["alerts"] = json!(alerts);
            hint
        }
        None => {
            let streak = state.low_gpu_streak.max(state.low_vram_streak).max(STREAK_POLLS) as usize;
            let start = state.samples.len().saturating_sub(streak);
            let window: Vec<&EfficiencySample> = state.samples[start..].iter().collect();
            if window.is_empty() {
                return None;
            }
            let stats = window_stats(&window);
            let kind = classify_strict(&stats).unwrap_or(KIND_SYNC_OR_LOOP);
            let span = window.last().map_or(0.0, |last| last.ts) - window.first().map_or(0.0, |first| first.ts);
            build_hint(kind, &stats, span, &alerts, "consecutive_polls")
        }
    };
    Some(Detection { alerts, hint })
}

pub fn compact_hint(hint: &Value) -> Value {
    json!({
        "kind": hint.get("kind"),
        "gpu": hint.get("avg_gpu_util_pct"),
        "vram": hint.get("avg_vram_pct"),
        "free_gb": hint.get("free_vram_gb"),
        "cpu": hint.get("avg_cpu_pct"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steady_samples(gpu: f64, vram_used_mb: f64, vram_total_mb: f64, cpu: f64) -> Vec<EfficiencySample> {
        (0..=70)
            .map(|index| EfficiencySample {
                ts: 1000.0 + f64::from(index) * 5.0,
                gpu_util_pct: gpu,
                vram_used_mb,
                vram_total_mb,
                cpu_pct: Some(cpu),
                power_w: Some(120.0),
            })
            .collect()
    }

    #[test]
    fn classifies_underutilized_vram_and_compute() {
        let hint = evaluate_efficiency(&steady_samples(25.0, 17_000.0, 81_920.0, 30.0)).expect("hint");
        assert_eq!(hint["kind"], KIND_VRAM_AND_COMPUTE);
        assert!(hint["free_vram_gb"].as_f64().unwrap() > 60.0);
        let recommendations = hint["recommendations"].to_string();
        assert!(recommendations.contains("gradient_checkpointing"));
        assert!(recommendations.contains("bf16"));
        assert_eq!(hint["idle_compute_pct"], json!(75.0));
    }

    #[test]
    fn classifies_cpu_dataloader_bottleneck() {
        let hint = evaluate_efficiency(&steady_samples(30.0, 20_000.0, 81_920.0, 92.0)).expect("hint");
        assert_eq!(hint["kind"], KIND_CPU_DATALOADER);
        assert!(hint["recommendations"].to_string().contains("num_workers"));
    }

    #[test]
    fn classifies_sync_or_loop_overhead() {
        let hint = evaluate_efficiency(&steady_samples(30.0, 30_000.0, 40_960.0, 40.0)).expect("hint");
        assert_eq!(hint["kind"], KIND_SYNC_OR_LOOP);
        assert!(hint["recommendations"].to_string().contains(".item()"));
    }

    #[test]
    fn requires_activity_window_and_low_utilization() {
        assert!(evaluate_efficiency(&steady_samples(60.0, 17_000.0, 81_920.0, 30.0)).is_none());
        assert!(evaluate_efficiency(&steady_samples(2.0, 17_000.0, 81_920.0, 30.0)).is_none());
        let short: Vec<EfficiencySample> = steady_samples(25.0, 17_000.0, 81_920.0, 30.0).into_iter().take(30).collect();
        assert!(evaluate_efficiency(&short).is_none());
        assert!(evaluate_efficiency(&[]).is_none());
    }

    #[test]
    fn small_vram_with_low_cpu_matches_no_class() {
        assert!(evaluate_efficiency(&steady_samples(30.0, 6_000.0, 16_384.0, 30.0)).is_none());
    }

    fn feed(state: &mut EfficiencyState, polls: u32, gpu: f64, vram_used_mb: f64) {
        let base = state.samples.last().map_or(1000.0, |last| last.ts + 5.0);
        for index in 0..polls {
            state.record(EfficiencySample {
                ts: base + f64::from(index) * 5.0,
                gpu_util_pct: gpu,
                vram_used_mb,
                vram_total_mb: 81_920.0,
                cpu_pct: Some(20.0),
                power_w: None,
            });
        }
    }

    #[test]
    fn sensor_streaks_flag_low_gpu_and_low_vram_after_warmup_only() {
        let mut state = EfficiencyState::default();
        feed(&mut state, 5, 30.0, 10_000.0);
        assert_eq!(state.low_gpu_streak, 5);
        assert_eq!(state.low_vram_streak, 5);
        assert!(detect_inefficiency(&state, 299.0).is_none());
        let detection = detect_inefficiency(&state, 300.0).expect("detection after warmup");
        assert_eq!(detection.alerts, vec![ALERT_LOW_GPU, ALERT_LOW_VRAM]);
        assert_eq!(detection.hint["trigger"], "consecutive_polls");
    }

    #[test]
    fn vram_only_streak_flags_low_vram_underuse() {
        let mut state = EfficiencyState::default();
        feed(&mut state, 6, 80.0, 10_000.0);
        let detection = detect_inefficiency(&state, 600.0).expect("detection");
        assert_eq!(detection.alerts, vec![ALERT_LOW_VRAM]);
    }

    #[test]
    fn streak_requires_consecutive_active_polls() {
        let mut state = EfficiencyState::default();
        feed(&mut state, 4, 30.0, 10_000.0);
        feed(&mut state, 1, 90.0, 70_000.0);
        feed(&mut state, 4, 30.0, 10_000.0);
        assert_eq!(state.low_gpu_streak, 4);
        assert!(detect_inefficiency(&state, 900.0).is_none());
        feed(&mut state, 1, 2.0, 10_000.0);
        assert_eq!(state.low_gpu_streak, 0);
    }

    #[test]
    fn state_roundtrip_and_cap() {
        let mut state = EfficiencyState::default();
        for index in 0..300 {
            state.record(EfficiencySample {
                ts: f64::from(index),
                gpu_util_pct: 10.0,
                vram_used_mb: 1.0,
                vram_total_mb: 2.0,
                cpu_pct: None,
                power_w: None,
            });
        }
        assert_eq!(state.samples.len(), MAX_SAMPLES);
        state.hint = Some(json!({"kind": "x"}));
        let restored = EfficiencyState::from_json_text(&state.to_json_text());
        assert_eq!(restored.samples.len(), MAX_SAMPLES);
        assert_eq!(restored.hint, state.hint);
        assert!(EfficiencyState::from_json_text("not json").samples.is_empty());
    }
}
