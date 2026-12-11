use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::LazyLock;

pub const HEARTBEAT_PATH: &str = "/tmp/.fornax_hb";
pub const JOB_PIDS_DIR: &str = "/tmp/.fornax_jobs";

const NUMBER: &str = r"([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)";

fn ci(pattern: &str) -> Regex {
    Regex::new(&format!("(?i){pattern}")).expect("static regex compiles")
}

static STEP_FRAC_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"(?:step|iter|iteration|batch)\s*[:=#]?\s*(\d+)\s*/\s*(\d+)"));
static EPOCH_FRAC_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"epoch\s*[:=#]?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)"));
static PCT_RE: LazyLock<Regex> = LazyLock::new(|| ci(r"(\d{1,3}(?:\.\d+)?)\s*%"));
static LOSS_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(&format!(r#"(?:train_)?loss['"]?\s*[:=]\s*{NUMBER}"#)));
static EVAL_LOSS_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(&format!(r#"(?:eval|val)_loss['"]?\s*[:=]\s*{NUMBER}"#)));
static LR_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(&format!(r#"(?:learning_rate|lr)['"]?\s*[:=]\s*{NUMBER}"#)));
static OOM_RE: LazyLock<Regex> =
    LazyLock::new(|| ci(r"(cuda out of memory|outofmemoryerror|torch\.cuda\.outofmemoryerror)"));
static NAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r#"(loss['"]?\s*[:=]\s*nan\b|\bgrad_norm['"]?\s*[:=]\s*nan\b|nan detected)"#)
});
static FAILED_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"__FORNAX_FAILED__(?::([A-Za-z0-9_-]+))?:(\d+)").expect("failed marker"));
static LOADER_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    ci(r"^\s*(?:(?:\[[^\]]+\]|\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}[^\s]*|(?:info|warn|warning|debug|error))[\s:\|-]+)*(?:(?:loading\s+(?:weights|checkpoint|shards|model)|downloading|fetching|generating|resolving|uploading|saving\s+checkpoint|tokenizing)\b|map:)")
});
static NONFINITE_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-?(?:NaN|Infinity)").expect("nonfinite regex"));

const DONE_MARKERS: [&str; 4] = ["\"all_done\"", "ALL_DONE", "TRAINING_COMPLETE", "__FORNAX_DONE__"];

#[derive(Debug, Clone, Default)]
pub struct JobProbeSpec {
    pub job_id: String,
    pub launcher_pid: Option<i64>,
    pub progress_path: String,
    pub log_path: String,
    pub proc_pattern: String,
}

const PROBE_TEMPLATE: &str = r#"import json, os, re, shutil, subprocess, time
from pathlib import Path
cfg = json.loads(__CONFIG__)
out = {
    'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'gpus': [], 'cpu_pct': None, 'ram_used_mb': None, 'ram_total_mb': None,
    'disk_free_gb': None, 'top_procs': [], 'jobs': {}
}
try:
    Path('__HEARTBEAT__').touch()
except Exception:
    pass
try:
    q = 'nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits'
    raw = subprocess.check_output(q, shell=True, text=True, stderr=subprocess.DEVNULL, timeout=10)
    for ln in raw.splitlines():
        parts = [p.strip() for p in ln.split(',')]
        if len(parts) >= 6:
            def f(v):
                try:
                    return float(v)
                except Exception:
                    return None
            out['gpus'].append({'name': parts[0], 'util_pct': f(parts[1]), 'vram_used_mb': f(parts[2]), 'vram_total_mb': f(parts[3]), 'temp_c': f(parts[4]), 'power_w': f(parts[5])})
except Exception:
    pass
try:
    mem = {}
    for ln in Path('/proc/meminfo').read_text().splitlines():
        k, v = ln.split(':', 1)
        mem[k] = int(v.strip().split()[0])
    tot = mem.get('MemTotal', 0)
    avail = mem.get('MemAvailable', mem.get('MemFree', 0))
    if tot:
        out['ram_total_mb'] = round(tot / 1024.0, 1)
        out['ram_used_mb'] = round((tot - avail) / 1024.0, 1)
except Exception:
    pass
try:
    out['cpu_pct'] = round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1), 1)
    out['disk_free_gb'] = round(shutil.disk_usage('/content').free / (1024**3), 2)
except Exception:
    pass
ps_entries = []
ps_ok = False
my_pid = os.getpid()
try:
    try:
        ps_out = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,stat=,pcpu=,pmem=,etime=,args=', '--sort=-pcpu'], text=True, stderr=subprocess.DEVNULL, errors='replace', timeout=10)
    except subprocess.CalledProcessError:
        ps_out = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,stat=,pcpu=,pmem=,etime=,args='], text=True, stderr=subprocess.DEVNULL, errors='replace', timeout=10)
    for ln in ps_out.splitlines():
        stripped = ln.strip()
        if not stripped or '__FORNAX_PROBE__' in stripped or '--fornax-deadman' in stripped:
            continue
        parts = stripped.split(None, 6)
        if len(parts) < 7:
            continue
        try:
            pid, pgid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if pid == my_pid:
            continue
        stat, pcpu, pmem, etime, args = parts[2], parts[3], parts[4], parts[5], parts[6]
        if 'pid=,pgid=,stat=' in args:
            continue
        ps_entries.append((pid, pgid, stat, args))
        if len(out['top_procs']) < 8 and any(tok in args for tok in ('python', 'torch', 'vllm', 'rclone', 'llama', 'accelerate')):
            out['top_procs'].append(f'{pid} {pcpu} {pmem} {etime} {args}'[:180])
    ps_ok = bool(ps_entries)
except Exception:
    pass
def match_pattern(pat, entries):
    try:
        rx = re.compile(pat, re.I)
    except re.error:
        rx = None
    pat_l = pat.lower()
    for pid, pgid, stat, args in entries:
        if stat.startswith('Z'):
            continue
        if any(k in args for k in ('ipykernel', 'colab_kernel', 'jupyter-notebook', 'jupyter-server', '--fornax-deadman', '/tmp/.fornax_hb')):
            continue
        sample = args[:512]
        if pat_l in sample.lower():
            return True
        if rx is not None:
            m = rx.search(sample)
            if m is not None and m.start() != m.end():
                return True
    return False
def read_tail(path_str):
    if not path_str or not Path(path_str).is_file():
        return []
    try:
        with open(path_str, 'rb') as h:
            h.seek(0, 2)
            sz = h.tell()
            h.seek(max(0, sz - 16384))
            tail = h.read().decode('utf-8', errors='replace').splitlines()
        return [ln[:400] for ln in tail[-40:] if ln.strip()]
    except Exception:
        return []
for j in cfg['jobs']:
    jid = j['job_id']
    pat = j['proc_pattern']
    lpid = j.get('launcher_pid')
    if not ps_ok:
        wrapper_alive, pattern_alive, alive = None, None, None
    else:
        wrapper_alive = any((pid == lpid or pgid == lpid) and not stat.startswith('Z') for pid, pgid, stat, _ in ps_entries) if lpid else None
        pattern_alive = match_pattern(pat, ps_entries) if pat else None
        if wrapper_alive is True or pattern_alive is True:
            alive = True
        elif wrapper_alive is False or pattern_alive is False:
            alive = False
        else:
            alive = None
    out['jobs'][jid] = {'proc_alive': alive, 'wrapper_alive': wrapper_alive, 'pattern_alive': pattern_alive, 'progress_tail': read_tail(j['progress_path']), 'log_tail': read_tail(j['log_path'])}
print('__FORNAX_PROBE__' + json.dumps(out, ensure_ascii=False))
"#;

pub fn python_string_literal(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string())
}

pub fn build_vm_probe_script(jobs: &[JobProbeSpec]) -> String {
    let job_specs: Vec<Value> = jobs
        .iter()
        .map(|job| {
            json!({
                "job_id": job.job_id,
                "launcher_pid": job.launcher_pid,
                "progress_path": job.progress_path,
                "log_path": job.log_path,
                "proc_pattern": job.proc_pattern,
            })
        })
        .collect();
    let config = json!({"jobs": job_specs}).to_string();
    PROBE_TEMPLATE
        .replace("__CONFIG__", &python_string_literal(&config))
        .replace("__HEARTBEAT__", HEARTBEAT_PATH)
}

#[derive(Debug, Clone, Default)]
pub struct GpuStat {
    pub name: Option<String>,
    pub util_pct: Option<f64>,
    pub vram_used_mb: Option<f64>,
    pub vram_total_mb: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct JobProbe {
    pub proc_alive: Option<bool>,
    pub wrapper_alive: Option<bool>,
    pub pattern_alive: Option<bool>,
    pub progress_tail: Vec<String>,
    pub log_tail: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct VmProbe {
    pub gpus: Vec<GpuStat>,
    pub cpu_pct: Option<f64>,
    pub ram_used_mb: Option<f64>,
    pub ram_total_mb: Option<f64>,
    pub disk_free_gb: Option<f64>,
    pub top_procs: Vec<String>,
    pub jobs: HashMap<String, JobProbe>,
}

fn opt_f64(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

fn opt_bool(value: &Value, key: &str) -> Option<bool> {
    value.get(key).and_then(Value::as_bool)
}

fn string_list(value: &Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

impl VmProbe {
    pub fn from_value(value: &Value) -> VmProbe {
        let gpus = value
            .get("gpus")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|gpu| GpuStat {
                        name: gpu.get("name").and_then(Value::as_str).map(str::to_string),
                        util_pct: opt_f64(gpu, "util_pct"),
                        vram_used_mb: opt_f64(gpu, "vram_used_mb"),
                        vram_total_mb: opt_f64(gpu, "vram_total_mb"),
                        temp_c: opt_f64(gpu, "temp_c"),
                        power_w: opt_f64(gpu, "power_w"),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let jobs = value
            .get("jobs")
            .and_then(Value::as_object)
            .map(|entries| {
                entries
                    .iter()
                    .map(|(job_id, probe)| {
                        (
                            job_id.clone(),
                            JobProbe {
                                proc_alive: opt_bool(probe, "proc_alive"),
                                wrapper_alive: opt_bool(probe, "wrapper_alive"),
                                pattern_alive: opt_bool(probe, "pattern_alive"),
                                progress_tail: string_list(probe, "progress_tail"),
                                log_tail: string_list(probe, "log_tail"),
                            },
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        VmProbe {
            gpus,
            cpu_pct: opt_f64(value, "cpu_pct"),
            ram_used_mb: opt_f64(value, "ram_used_mb"),
            ram_total_mb: opt_f64(value, "ram_total_mb"),
            disk_free_gb: opt_f64(value, "disk_free_gb"),
            top_procs: string_list(value, "top_procs"),
            jobs,
        }
    }
}

pub fn parse_vm_probe_output(stdout: &str) -> Option<VmProbe> {
    for line in stdout.lines().rev() {
        if let Some((_, raw)) = line.split_once("__FORNAX_PROBE__") {
            return match serde_json::from_str::<Value>(raw.trim()) {
                Ok(value) if value.is_object() => Some(VmProbe::from_value(&value)),
                _ => None,
            };
        }
    }
    None
}

fn slice_after_start_marker(lines: &[String], job_id: &str) -> Vec<String> {
    if job_id.is_empty() || lines.is_empty() {
        return lines.to_vec();
    }
    let start_tag = format!("__FORNAX_START__:{job_id}");
    for index in (0..lines.len()).rev() {
        if lines[index].contains(&start_tag) {
            return lines[index + 1..].to_vec();
        }
    }
    lines.to_vec()
}

fn to_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().filter(|float| float.is_finite()).map(|float| float as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        Value::Bool(flag) => Some(i64::from(*flag)),
        _ => None,
    }
}

fn to_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn parse_json_line(line: &str) -> Option<serde_json::Map<String, Value>> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) {
        return Some(map);
    }
    if !(line.contains("NaN") || line.contains("Infinity")) {
        return None;
    }
    let patched = NONFINITE_TOKEN_RE.replace_all(line, |captures: &regex::Captures| {
        let token = &captures[0];
        if token.contains("NaN") {
            "\"nan\"".to_string()
        } else if token.starts_with('-') {
            "\"-inf\"".to_string()
        } else {
            "\"inf\"".to_string()
        }
    });
    match serde_json::from_str::<Value>(&patched) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn present<'a>(map: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key).filter(|value| !value.is_null())
}

fn first_unprefixed_number(pattern: &Regex, line: &str) -> Option<f64> {
    let mut start = 0;
    while start <= line.len() {
        let captures = pattern.captures_at(line, start)?;
        let whole = captures.get(0)?;
        let previous = line[..whole.start()].chars().next_back();
        let blocked = previous.is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_');
        if !blocked {
            return captures[1].parse::<f64>().ok();
        }
        let step = line[whole.start()..].chars().next().map_or(1, char::len_utf8);
        start = whole.start() + step;
    }
    None
}

#[derive(Debug, Clone, Default)]
pub struct Progress {
    pub step: Option<i64>,
    pub total_steps: Option<i64>,
    pub progress_pct: Option<f64>,
    pub epoch: Option<f64>,
    pub total_epochs: Option<f64>,
    pub loss: Option<f64>,
    pub eval_loss: Option<f64>,
    pub lr: Option<f64>,
    pub eta_sec: Option<f64>,
    pub done: bool,
    pub failed: bool,
    pub exit_code: Option<i64>,
    pub alerts: Vec<String>,
    pub last_line: String,
    pub loss_nonfinite: bool,
}

pub fn parse_training_progress(
    progress_lines: &[String],
    log_lines: &[String],
    done_marker: &str,
    job_id: &str,
) -> Progress {
    let scoped_logs = slice_after_start_marker(log_lines, job_id);
    let mut progress = Progress::default();
    let mut status_hint: Option<String> = None;

    for line in progress_lines.iter().rev() {
        let stripped = line.trim();
        if !stripped.starts_with('{') {
            continue;
        }
        let Some(object) = parse_json_line(stripped) else {
            continue;
        };
        if progress.step.is_none() {
            progress.step = present(&object, "step").and_then(to_int);
        }
        if progress.total_steps.is_none() {
            progress.total_steps = present(&object, "total_steps").and_then(to_int);
        }
        if progress.progress_pct.is_none() {
            progress.progress_pct = present(&object, "progress_pct").and_then(to_float);
        }
        if progress.epoch.is_none() {
            progress.epoch = present(&object, "epoch").and_then(to_float);
        }
        if progress.total_epochs.is_none() {
            progress.total_epochs = present(&object, "total_epochs").and_then(to_float);
        }
        if progress.loss.is_none() && !progress.loss_nonfinite {
            let raw = present(&object, "loss").or_else(|| present(&object, "train_loss"));
            if let Some(value) = raw.and_then(to_float) {
                if value.is_finite() {
                    progress.loss = Some(value);
                } else {
                    progress.loss_nonfinite = true;
                }
            }
        }
        if progress.eval_loss.is_none() {
            progress.eval_loss = present(&object, "eval_loss").and_then(to_float).filter(|value| value.is_finite());
        }
        if progress.lr.is_none() {
            progress.lr = present(&object, "lr")
                .or_else(|| present(&object, "learning_rate"))
                .and_then(to_float);
        }
        if progress.eta_sec.is_none() {
            progress.eta_sec = present(&object, "eta_sec").and_then(to_float);
        }
        if status_hint.is_none() {
            if let Some(status) = object.get("status").and_then(Value::as_str).filter(|text| !text.is_empty()) {
                status_hint = Some(status.to_string());
            }
        }
        if progress.step.is_some() && (progress.loss.is_some() || progress.loss_nonfinite) {
            break;
        }
    }

    let combined: Vec<String> = progress_lines.iter().cloned().chain(scoped_logs).collect();
    let scan_lines = scannable_lines(&combined);
    for line in scan_lines.iter().rev() {
        if progress.step.is_none() || progress.total_steps.is_none() {
            if let Some(captures) = STEP_FRAC_RE.captures(line) {
                progress.step = captures[1].parse().ok();
                progress.total_steps = captures[2].parse().ok();
            }
        }
        if progress.epoch.is_none() {
            if let Some(captures) = EPOCH_FRAC_RE.captures(line) {
                progress.epoch = captures[1].parse().ok();
                progress.total_epochs = captures[2].parse().ok();
            }
        }
        if progress.eval_loss.is_none() {
            progress.eval_loss = first_unprefixed_number(&EVAL_LOSS_RE, line);
        }
        if progress.loss.is_none() {
            progress.loss = first_unprefixed_number(&LOSS_RE, line);
        }
        if progress.lr.is_none() {
            progress.lr = first_unprefixed_number(&LR_RE, line);
        }
        if progress.progress_pct.is_none() && progress.step.is_none() {
            if let Some(captures) = PCT_RE.captures(line) {
                if let Ok(value) = captures[1].parse::<f64>() {
                    if (0.0..=100.0).contains(&value) {
                        progress.progress_pct = Some(value);
                    }
                }
            }
        }
    }

    if progress.progress_pct.is_none() {
        if let (Some(step), Some(total)) = (progress.step, progress.total_steps) {
            if total > 0 {
                progress.progress_pct = Some(round2((100.0 * step as f64 / total as f64).min(100.0)));
            }
        }
    }
    if progress.progress_pct.is_none() {
        if let (Some(epoch), Some(total)) = (progress.epoch, progress.total_epochs) {
            if total > 0.0 {
                progress.progress_pct = Some(round2((100.0 * epoch / total).min(100.0)));
            }
        }
    }

    let tail_start = combined.len().saturating_sub(25);
    let tail_text = combined[tail_start..].join("\n");
    let default_markers: Vec<&str> = DONE_MARKERS.to_vec();
    let custom_marker = [done_marker];
    let markers: &[&str] = if done_marker.is_empty() { &default_markers } else { &custom_marker };
    let hinted_done = status_hint
        .as_deref()
        .is_some_and(|hint| ["done", "completed", "finished"].contains(&hint));
    let done = hinted_done || markers.iter().any(|marker| !marker.is_empty() && tail_text.contains(marker));

    if let Some(captures) = FAILED_MARKER_RE.captures(&tail_text) {
        let found_job_id = captures.get(1).map(|found| found.as_str());
        if job_id.is_empty() || found_job_id.is_none_or(|found| found == job_id) {
            progress.failed = true;
            progress.exit_code = captures[2].parse().ok();
        }
    }

    if OOM_RE.is_match(&tail_text) {
        progress.alerts.push("cuda_oom".to_string());
    }
    if NAN_RE.is_match(&tail_text) {
        progress.alerts.push("nan_loss".to_string());
    }
    if progress.failed {
        progress
            .alerts
            .push(format!("exit_code_{}", progress.exit_code.unwrap_or_default()));
    }
    progress.done = done && !progress.failed;
    progress.last_line = combined
        .last()
        .map(|line| line.chars().take(240).collect())
        .unwrap_or_default();
    progress
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn scannable_lines(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .flat_map(|line| line.split('\r'))
        .filter(|segment| !segment.trim().is_empty() && !LOADER_LINE_RE.is_match(segment))
        .map(str::to_string)
        .collect()
}

pub fn tail_text(lines: &[String], count: usize) -> String {
    let start = lines.len().saturating_sub(count);
    lines[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn eval_loss_is_not_confused_with_loss() {
        let progress = parse_training_progress(&[], &lines(&["{'eval_loss': 0.52}"]), "", "");
        assert_eq!(progress.loss, None);
        assert_eq!(progress.eval_loss, Some(0.52));
    }

    #[test]
    fn stale_done_marker_from_old_job_is_ignored() {
        let log = lines(&["__FORNAX_DONE__:job-old", "__FORNAX_START__:job-new", "step 5/100 loss=1.5"]);
        let progress = parse_training_progress(&[], &log, "__FORNAX_DONE__:job-new", "job-new");
        assert!(!progress.done);
        assert_eq!(progress.step, Some(5));
        assert_eq!(progress.loss, Some(1.5));
    }

    #[test]
    fn failed_marker_and_alerts() {
        let log = lines(&["__FORNAX_START__:j1", "CUDA out of memory", "loss: nan", "__FORNAX_FAILED__:j1:137"]);
        let progress = parse_training_progress(&[], &log, "", "j1");
        assert!(progress.failed);
        assert_eq!(progress.exit_code, Some(137));
        assert_eq!(progress.alerts, vec!["cuda_oom", "nan_loss", "exit_code_137"]);
        let other = parse_training_progress(&[], &lines(&["__FORNAX_FAILED__:other:1"]), "", "j1");
        assert!(!other.failed);
    }

    #[test]
    fn jsonl_progress_and_nonfinite_loss() {
        let progress = parse_training_progress(
            &lines(&[r#"{"step": 10, "total_steps": 100, "loss": 2.5, "lr": 0.001}"#]),
            &[],
            "",
            "",
        );
        assert_eq!(progress.step, Some(10));
        assert_eq!(progress.progress_pct, Some(10.0));
        assert_eq!(progress.loss, Some(2.5));
        let nan = parse_training_progress(&lines(&[r#"{"step": 11, "loss": NaN}"#]), &[], "", "");
        assert!(nan.loss_nonfinite);
        assert_eq!(nan.loss, None);
    }

    #[test]
    fn loader_progress_bars_never_count_as_job_progress() {
        let log = lines(&[
            "Loading weights: 100%|███████████| 291/291 [00:09<00:00, 31.2it/s]",
            "Loading checkpoint shards: 100%|██████████| 2/2",
            "Downloading model.safetensors: 100%|██████| 4.9G/4.9G",
        ]);
        let progress = parse_training_progress(&[], &log, "", "");
        assert_eq!(progress.progress_pct, None);

        let mixed = lines(&[
            "step 5/100 loss=2.0",
            "Fetching 5 files: 100%|█████| 5/5",
            "Map: 100%|██████| 1000/1000",
            "Generating train split: 100%|█| 10/10",
            "Resolving data files: 100%|█| 3/3",
            "Uploading: 100%|██| 1/1",
            "Saving checkpoint: 100%|██| 1/1",
            "Tokenizing: 100%|██| 9/9",
        ]);
        let progress = parse_training_progress(&[], &mixed, "", "");
        assert_eq!(progress.step, Some(5));
        assert_eq!(progress.progress_pct, Some(5.0));

        let carriage = lines(&["Loading weights:  40%|████\rLoading weights: 100%|██████████|"]);
        assert_eq!(parse_training_progress(&[], &carriage, "", "").progress_pct, None);

        let prefixed = lines(&["INFO Loading weights: 100%|██████████| 291/291"]);
        assert_eq!(parse_training_progress(&[], &prefixed, "", "").progress_pct, None);

        let step_with_word = lines(&["step 12/100 loss=0.4 fetching"]);
        let parsed_step = parse_training_progress(&[], &step_with_word, "", "");
        assert_eq!(parsed_step.step, Some(12));
        assert_eq!(parsed_step.loss, Some(0.4));

        let genuine = lines(&["Epoch 1: 37%|███▋      | 37/100"]);
        assert_eq!(parse_training_progress(&[], &genuine, "", "").progress_pct, Some(37.0));
    }

    #[test]
    fn probe_output_roundtrip() {
        let stdout = format!(
            "noise\n__FORNAX_PROBE__{}",
            json!({"gpus": [{"name": "A100", "util_pct": 91.0}], "cpu_pct": 12.5, "jobs": {"j": {"proc_alive": true, "log_tail": ["x"]}}})
        );
        let probe = parse_vm_probe_output(&stdout).expect("probe parses");
        assert_eq!(probe.gpus[0].util_pct, Some(91.0));
        assert_eq!(probe.jobs["j"].proc_alive, Some(true));
        assert!(parse_vm_probe_output("__FORNAX_PROBE__{bad").is_none());
    }

    #[test]
    fn probe_script_touches_heartbeat() {
        let script = build_vm_probe_script(&[]);
        assert!(script.contains(HEARTBEAT_PATH));
        assert!(script.contains("__FORNAX_PROBE__"));
    }
}
