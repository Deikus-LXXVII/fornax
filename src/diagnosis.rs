use regex::Regex;
use serde_json::{json, Value};
use std::sync::LazyLock;

struct Rule {
    kind: &'static str,
    pattern: Regex,
    summary: &'static str,
    suggested_action: &'static str,
    alert: Option<&'static str>,
}

fn rule(
    kind: &'static str,
    pattern: &str,
    summary: &'static str,
    suggested_action: &'static str,
    alert: Option<&'static str>,
) -> Rule {
    Rule {
        kind,
        pattern: Regex::new(&format!("(?im){pattern}")).expect("diagnosis regex compiles"),
        summary,
        suggested_action,
        alert,
    }
}

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    vec![
        rule(
            "syntax_error",
            r"\b(?:SyntaxError|IndentationError|TabError)\b",
            "The job script has a Python syntax or indentation error.",
            "Fix the syntax error shown in the log tail and relaunch; run python -m py_compile locally first.",
            None,
        ),
        rule(
            "missing_module",
            r"ModuleNotFoundError|No module named",
            "A Python package the job imports is not installed in the Colab VM.",
            "pip install the missing package (or add it to the job setup command) and relaunch.",
            None,
        ),
        rule(
            "cuda_oom",
            r"cuda out of memory|outofmemoryerror|torch\.cuda\.outofmemoryerror",
            "The GPU ran out of VRAM.",
            "Lower micro_batch_size or sequence length, enable gradient_checkpointing, or relaunch on a larger-VRAM tier.",
            Some("cuda_oom"),
        ),
        rule(
            "disk_full",
            r"no space left on device|\[errno 28\]|disk quota exceeded",
            "The VM disk is full.",
            "Delete unused checkpoints or datasets under /content, or write outputs to Google Drive, then relaunch.",
            None,
        ),
        rule(
            "drive_mount_lost",
            r"transport endpoint is not connected|/content/drive[^\n]*(?:no such file|input/output error|\[errno 107\])|drive not mounted",
            "The Google Drive mount disappeared during the run.",
            "Remount Drive (drive.mount with force_remount=True) or copy the inputs to /content before the job starts.",
            None,
        ),
        rule(
            "host_ram_oom",
            r"memoryerror|cannot allocate memory|out of memory: kill|oom-kill|std::bad_alloc|^killed$",
            "The VM ran out of system RAM and the process was killed.",
            "Reduce dataloader workers and in-memory dataset size, stream the data, or use a high_mem shape.",
            Some("exit_code_137"),
        ),
        rule(
            "nan_gradient",
            r"loss['\x22]?\s*[:=]\s*nan\b|grad_norm['\x22]?\s*[:=]\s*nan\b|nan detected",
            "Loss or gradients became NaN.",
            "Lower the learning rate, enable gradient clipping, check for bad samples, and prefer bf16 over fp16.",
            Some("nan_loss"),
        ),
        rule(
            "timeout",
            r"timeouterror|timed out|deadline exceeded|read timeout",
            "A network or remote call timed out.",
            "Retry with a longer timeout or stage the dependency locally before training.",
            None,
        ),
    ]
});

pub fn diagnose(tail_lines: &[String], alerts: &[String]) -> Option<Value> {
    let tail = tail_lines.join("\n");
    RULES
        .iter()
        .find(|candidate| {
            candidate.pattern.is_match(&tail)
                || candidate
                    .alert
                    .is_some_and(|alert| alerts.iter().any(|present| present == alert))
        })
        .map(|matched| {
            json!({
                "kind": matched.kind,
                "summary": matched.summary,
                "suggested_action": matched.suggested_action,
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(lines: &[&str], alerts: &[&str]) -> Option<String> {
        let tail: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
        let alerts: Vec<String> = alerts.iter().map(|alert| alert.to_string()).collect();
        diagnose(&tail, &alerts).map(|value| value["kind"].as_str().unwrap().to_string())
    }

    #[test]
    fn classifies_each_failure_kind() {
        assert_eq!(kind(&["torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate"], &[]).as_deref(), Some("cuda_oom"));
        assert_eq!(kind(&["Killed"], &[]).as_deref(), Some("host_ram_oom"));
        assert_eq!(kind(&["MemoryError"], &[]).as_deref(), Some("host_ram_oom"));
        assert_eq!(kind(&["step 4 loss: nan"], &[]).as_deref(), Some("nan_gradient"));
        assert_eq!(kind(&["x"], &["nan_loss"]).as_deref(), Some("nan_gradient"));
        assert_eq!(kind(&["ModuleNotFoundError: No module named 'peft'"], &[]).as_deref(), Some("missing_module"));
        assert_eq!(kind(&["OSError: Transport endpoint is not connected"], &[]).as_deref(), Some("drive_mount_lost"));
        assert_eq!(kind(&["FileNotFoundError: /content/drive/MyDrive/x: No such file or directory"], &[]).as_deref(), Some("drive_mount_lost"));
        assert_eq!(kind(&["OSError: [Errno 28] No space left on device"], &[]).as_deref(), Some("disk_full"));
        assert_eq!(kind(&["requests.exceptions.ReadTimeout: Read timed out"], &[]).as_deref(), Some("timeout"));
        assert_eq!(kind(&["  File \"train.py\", line 3", "SyntaxError: invalid syntax"], &[]).as_deref(), Some("syntax_error"));
        assert_eq!(kind(&["all fine"], &[]), None);
    }

    #[test]
    fn diagnosis_carries_summary_and_action() {
        let value = diagnose(&["CUDA out of memory".to_string()], &[]).unwrap();
        assert!(value["summary"].as_str().unwrap().contains("VRAM"));
        assert!(!value["suggested_action"].as_str().unwrap().is_empty());
    }

    #[test]
    fn specific_errors_win_over_generic_ones() {
        assert_eq!(
            kind(&["ModuleNotFoundError: No module named 'x'", "Read timed out"], &[]).as_deref(),
            Some("missing_module")
        );
    }
}
