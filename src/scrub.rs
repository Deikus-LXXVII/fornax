use regex::Regex;
use std::sync::LazyLock;

struct ScrubRule {
    pattern: Regex,
    replacement: &'static str,
}

static SCRUB_RULES: LazyLock<Vec<ScrubRule>> = LazyLock::new(|| {
    let rules: [(&str, &'static str); 8] = [
        (
            r#"(?i)(X-Colab-Runtime-Proxy-Token[ \t]*:[ \t]*)([^\s"',;]+)"#,
            "${1}[REDACTED]",
        ),
        (
            r#"(?i)(\b(?:access_token|refresh_token|proxy_token|id_token|token)["']?[ \t]*[:=][ \t]*["']?)([A-Za-z0-9._~+/=-]{8,})"#,
            "${1}[REDACTED]",
        ),
        (r"(?i)(\bBearer[ \t]+)([A-Za-z0-9._~+/=-]{12,})", "${1}[REDACTED]"),
        (r"\bya29\.[0-9A-Za-z_-]{16,}\b", "[REDACTED:GOOGLE_OAUTH]"),
        (r"\bhf_[A-Za-z0-9]{20,}\b", "[REDACTED:HF_TOKEN]"),
        (
            r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b",
            "[REDACTED:API_KEY]",
        ),
        (
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b",
            "[REDACTED:GITHUB_TOKEN]",
        ),
        (r"\bfrx_[A-Za-z0-9_-]{16,}\b", "[REDACTED:FORNAX_RELAY_TOKEN]"),
    ];
    rules
        .iter()
        .map(|(pattern, replacement)| ScrubRule {
            pattern: Regex::new(pattern).expect("scrub pattern compiles"),
            replacement,
        })
        .collect()
});

const NOISE_PREFIXES: [&str; 3] = ["[colab] A new version", "[colab] Run 'colab", "[colab] To silence"];

pub fn scrub_secrets(text: &str) -> String {
    let mut cleaned = text.to_string();
    for rule in SCRUB_RULES.iter() {
        cleaned = rule.pattern.replace_all(&cleaned, rule.replacement).into_owned();
    }
    cleaned
}

pub fn scrub_colab_output(text: &str) -> String {
    let cleaned = scrub_secrets(text);
    cleaned
        .lines()
        .filter(|line| !NOISE_PREFIXES.iter().any(|prefix| line.starts_with(prefix)))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubs_tokens_and_banners() {
        let dirty = "[colab] A new version is out\n\
            X-Colab-Runtime-Proxy-Token: proxy_secret_val_999\n\
            token=\"quoted_secret_12345\" {\"access_token\": \"ya29.abcdefghijklmnopqrstuv\"}\n\
            HF_TOKEN=hf_1234567890abcdefghij123456 Bearer supersecretvalue12345";
        let clean = scrub_colab_output(dirty);
        for leak in [
            "proxy_secret_val_999",
            "quoted_secret_12345",
            "ya29.abcdefghijklmnopqrstuv",
            "hf_1234567890",
            "supersecretvalue12345",
            "A new version",
        ] {
            assert!(!clean.contains(leak), "{leak} leaked in {clean}");
        }
        assert!(clean.contains("[REDACTED"));
    }

    #[test]
    fn scrubs_relay_job_tokens_everywhere() {
        let token = format!("frx_{}", "0123456789abcdef".repeat(3));
        let dirty = format!("job token {token} and header Authorization: Bearer {token}, json {{\"job\": \"{token}\"}}");
        let clean = scrub_colab_output(&dirty);
        assert!(!clean.contains(&token), "{clean}");
        assert!(!clean.contains("0123456789abcdef"));
        assert!(clean.contains("[REDACTED"));
        assert_eq!(scrub_secrets("frx_short"), "frx_short");
    }

    #[test]
    fn scrubs_provider_keys() {
        let clean = scrub_secrets("sk-ant-abcdefghijklmnopqrstuvwx ghp_abcdefghijklmnopqrstuvwxyz1234");
        assert!(!clean.contains("abcdefghijkl"));
    }
}
