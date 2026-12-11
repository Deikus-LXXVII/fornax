use crate::store::LossPoint;

pub const IDLE_STARTUP_GRACE_SEC: f64 = 180.0;
pub const IDLE_WINDOW_SEC: f64 = 300.0;
pub const IDLE_GPU_UTIL_PCT: f64 = 5.0;
pub const IDLE_CPU_PCT_GPU_VM: f64 = 15.0;
pub const IDLE_CPU_PCT_CPU_VM: f64 = 10.0;
pub const HISTORY_CAP: usize = 60;
pub const SPIKE_FACTOR: f64 = 3.0;
pub const SPIKE_READINGS: usize = 5;
pub const PLATEAU_STEPS: usize = 15;
pub const PLATEAU_MIN_IMPROVEMENT: f64 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmKind {
    Gpu,
    Cpu,
    Unmonitored,
}

pub fn is_low_load(kind: VmKind, gpu_util_pct: Option<f64>, cpu_pct: Option<f64>) -> bool {
    match kind {
        VmKind::Gpu => {
            gpu_util_pct.is_some_and(|gpu| gpu < IDLE_GPU_UTIL_PCT)
                && cpu_pct.is_some_and(|cpu| cpu < IDLE_CPU_PCT_GPU_VM)
        }
        VmKind::Cpu => cpu_pct.is_some_and(|cpu| cpu < IDLE_CPU_PCT_CPU_VM),
        VmKind::Unmonitored => false,
    }
}

pub fn push_loss_point(history: &mut Vec<LossPoint>, step: Option<i64>, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    if history.last().is_some_and(|last| last.step == step && last.value == value) {
        return false;
    }
    history.push(LossPoint { step, value });
    if history.len() > HISTORY_CAP {
        let excess = history.len() - HISTORY_CAP;
        history.drain(..excess);
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Divergence {
    NonFinite,
    LossSpike,
    Plateau,
}

impl Divergence {
    pub fn as_str(self) -> &'static str {
        match self {
            Divergence::NonFinite => "non_finite_loss",
            Divergence::LossSpike => "loss_spike",
            Divergence::Plateau => "loss_plateau",
        }
    }
}

pub fn detect_divergence(history: &[LossPoint], non_finite_seen: bool) -> Option<Divergence> {
    if non_finite_seen {
        return Some(Divergence::NonFinite);
    }
    if history.len() > SPIKE_READINGS {
        let (earlier, recent) = history.split_at(history.len() - SPIKE_READINGS);
        let baseline = earlier.iter().map(|point| point.value).fold(f64::INFINITY, f64::min);
        if baseline.is_finite()
            && baseline > 0.0
            && recent.iter().all(|point| point.value >= SPIKE_FACTOR * baseline)
        {
            return Some(Divergence::LossSpike);
        }
    }
    if history.len() >= PLATEAU_STEPS {
        let (earlier, window) = history.split_at(history.len() - PLATEAU_STEPS);
        let distinct_steps = window.iter().all(|point| point.step.is_some())
            && window.windows(2).all(|pair| pair[0].step != pair[1].step);
        if distinct_steps {
            let window_best = window.iter().map(|point| point.value).fold(f64::INFINITY, f64::min);
            let reference = if earlier.is_empty() {
                window[0].value
            } else {
                earlier.iter().map(|point| point.value).fold(f64::INFINITY, f64::min)
            };
            if reference - window_best <= PLATEAU_MIN_IMPROVEMENT {
                return Some(Divergence::Plateau);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(values: &[f64]) -> Vec<LossPoint> {
        values
            .iter()
            .enumerate()
            .map(|(index, value)| LossPoint { step: Some(index as i64 + 1), value: *value })
            .collect()
    }

    #[test]
    fn spike_needs_five_consecutive_readings_above_three_times_min() {
        let mut values = vec![1.0, 0.9, 0.8, 0.7];
        values.extend([2.5, 2.6, 2.7, 2.8]);
        assert_eq!(detect_divergence(&history(&values), false), None);
        values.push(2.9);
        assert_eq!(detect_divergence(&history(&values), false), Some(Divergence::LossSpike));
        let mut recovering = vec![1.0, 0.9, 0.8, 0.7, 2.5, 2.6, 2.7, 2.8];
        recovering.push(0.7);
        assert_eq!(detect_divergence(&history(&recovering), false), None);
    }

    #[test]
    fn plateau_over_fifteen_distinct_steps() {
        let mut values = vec![2.0, 1.5, 1.2, 1.0];
        values.extend(std::iter::repeat_n(1.0, 15));
        assert_eq!(detect_divergence(&history(&values), false), Some(Divergence::Plateau));
        let mut improving = vec![2.0, 1.5, 1.2, 1.0];
        improving.extend((0..15).map(|index| 1.0 - 0.01 * f64::from(index)));
        assert_eq!(detect_divergence(&history(&improving), false), None);
        assert_eq!(detect_divergence(&history(&[1.0; 14]), false), None);
    }

    #[test]
    fn non_finite_flag_diverges_immediately() {
        assert_eq!(detect_divergence(&[], true), Some(Divergence::NonFinite));
    }

    #[test]
    fn history_ignores_duplicates_and_non_finite_values() {
        let mut points = Vec::new();
        assert!(push_loss_point(&mut points, Some(1), 1.0));
        assert!(!push_loss_point(&mut points, Some(1), 1.0));
        assert!(!push_loss_point(&mut points, Some(2), f64::NAN));
        assert!(push_loss_point(&mut points, Some(2), 1.0));
        assert_eq!(points.len(), 2);
        for step in 3..200 {
            push_loss_point(&mut points, Some(step), 1.0 + step as f64);
        }
        assert_eq!(points.len(), HISTORY_CAP);
    }

    #[test]
    fn low_load_rules_by_vm_kind() {
        assert!(is_low_load(VmKind::Gpu, Some(2.0), Some(10.0)));
        assert!(!is_low_load(VmKind::Gpu, Some(6.0), Some(10.0)));
        assert!(!is_low_load(VmKind::Gpu, Some(2.0), Some(20.0)));
        assert!(is_low_load(VmKind::Cpu, None, Some(9.0)));
        assert!(!is_low_load(VmKind::Cpu, None, Some(12.0)));
        assert!(!is_low_load(VmKind::Unmonitored, Some(0.0), Some(0.0)));
        assert!(!is_low_load(VmKind::Gpu, None, Some(1.0)));
    }
}
