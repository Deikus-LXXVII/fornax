use crate::config::WEBHOOK_KEYCHAIN_SERVICE;
use crate::util::run_process;
use serde_json::Value;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

pub trait Notifier: Send + Sync {
    fn notify(&self, payload: &Value) -> bool;
}

pub fn keychain_secret(service: &str) -> Option<String> {
    let output = run_process(
        "security",
        &["find-generic-password".to_string(), "-s".to_string(), service.to_string(), "-w".to_string()],
        None,
        Duration::from_secs(5),
    );
    if output.code != Some(0) {
        return None;
    }
    let secret = output.stdout.trim().to_string();
    (!secret.is_empty()).then_some(secret)
}

pub fn resolve_webhook_url() -> Option<String> {
    let from_env = std::env::var("FORNAX_WEBHOOK_URL")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    from_env.or_else(|| keychain_secret(WEBHOOK_KEYCHAIN_SERVICE))
}

pub fn is_deliverable_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

const URL_CACHE_TTL: Duration = Duration::from_secs(120);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const RETRY_PAUSE: Duration = Duration::from_millis(400);

#[derive(Default)]
pub struct WebhookNotifier {
    cached_url: Mutex<Option<(Instant, Option<String>)>>,
}

impl WebhookNotifier {
    pub fn new() -> Self {
        WebhookNotifier::default()
    }

    fn url(&self) -> Option<String> {
        let mut cache = self.cached_url.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((fetched_at, url)) = cache.as_ref() {
            if fetched_at.elapsed() < URL_CACHE_TTL {
                return url.clone();
            }
        }
        let resolved = resolve_webhook_url().filter(|url| is_deliverable_url(url));
        *cache = Some((Instant::now(), resolved.clone()));
        resolved
    }

    fn post_once(url: &str, body: &str) -> bool {
        let agent = ureq::AgentBuilder::new()
            .timeout(REQUEST_TIMEOUT)
            .redirects(0)
            .build();
        agent
            .post(url)
            .set("Content-Type", "application/json")
            .send_string(body)
            .map(|response| (200..300).contains(&response.status()))
            .unwrap_or(false)
    }
}

impl Notifier for WebhookNotifier {
    fn notify(&self, payload: &Value) -> bool {
        let Some(url) = self.url() else {
            return false;
        };
        let body = payload.to_string();
        if Self::post_once(&url, &body) {
            return true;
        }
        thread::sleep(RETRY_PAUSE);
        Self::post_once(&url, &body)
    }
}

pub struct NullNotifier;

impl Notifier for NullNotifier {
    fn notify(&self, _payload: &Value) -> bool {
        false
    }
}
