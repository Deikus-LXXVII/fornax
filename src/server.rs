use crate::engine::Engine;
use crate::http::{constant_time_eq, read_request, write_response, Request};
use crate::mcp::{outcome_to_wire, DirectBackend};
use crate::overview::{full_overview, render_prometheus_metrics};
use crate::tools::{call_tool_for_thread, tools_list};
use crate::util::now_ts;
use crate::wake::NotifyThread;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::sync::Arc;

pub const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Tcp,
    Unix,
}

pub struct Response {
    pub code: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

fn json_response(code: u16, payload: &Value) -> Response {
    Response {
        code,
        content_type: "application/json; charset=utf-8",
        body: payload.to_string().into_bytes(),
    }
}

fn error_response(code: u16, message: &str) -> Response {
    json_response(code, &json!({"error": message}))
}

pub struct ServerContext {
    pub engine: Arc<Engine>,
    pub started_at: f64,
    pub auth_token: String,
    pub allowed_hosts: HashSet<String>,
    pub mcp: DirectBackend,
}

impl ServerContext {
    pub fn new(engine: Arc<Engine>, auth_token: &str, extra_hosts: &[String]) -> ServerContext {
        let mut allowed: HashSet<String> = LOOPBACK_HOSTS.iter().map(|host| host.to_string()).collect();
        allowed.extend(extra_hosts.iter().map(|host| host.to_lowercase()));
        ServerContext {
            mcp: DirectBackend::with_engine(engine.clone()),
            engine,
            started_at: now_ts(),
            auth_token: auth_token.to_string(),
            allowed_hosts: allowed,
        }
    }

    fn check_host(&self, request: &Request) -> Option<Response> {
        let header = request.header("host").unwrap_or("").trim().to_lowercase();
        if header.is_empty() {
            return None;
        }
        let host_only = if let Some(stripped) = header.strip_prefix('[') {
            stripped.split(']').next().unwrap_or("").to_string()
        } else {
            header.rsplit_once(':').map_or(header.clone(), |(host, _)| host.to_string())
        };
        if self.allowed_hosts.contains("0.0.0.0") || self.allowed_hosts.contains("::") || self.allowed_hosts.contains(&host_only)
        {
            return None;
        }
        if request.header("origin").is_some() || self.auth_token.is_empty() {
            return Some(error_response(403, "forbidden host"));
        }
        None
    }

    fn check_auth(&self, request: &Request) -> Option<Response> {
        if let Some(rejected) = self.check_host(request) {
            return Some(rejected);
        }
        if self.auth_token.is_empty() {
            return None;
        }
        let provided = request.header("authorization").unwrap_or("").as_bytes();
        let expected = format!("Bearer {}", self.auth_token);
        if constant_time_eq(provided, expected.as_bytes()) {
            None
        } else {
            Some(error_response(401, "unauthorized"))
        }
    }

    fn health(&self, origin: Origin) -> Response {
        let mut payload = json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_sec": ((now_ts() - self.started_at) * 10.0).round() / 10.0,
        });
        if origin == Origin::Unix || self.auth_token.is_empty() {
            payload["poller"] = self.engine.last_poll_status();
        }
        json_response(200, &payload)
    }

    pub fn route(&self, request: &Request, origin: Origin) -> Response {
        match self.route_inner(request, origin) {
            Ok(response) => response,
            Err(message) => error_response(500, &message),
        }
    }

    fn route_inner(&self, request: &Request, origin: Origin) -> Result<Response, String> {
        let path = request.path.as_str();
        if request.method == "GET" && path == "/health" {
            return Ok(self.health(origin));
        }
        if origin == Origin::Tcp {
            if let Some(rejected) = self.check_auth(request) {
                return Ok(rejected);
            }
        }
        let now = now_ts();
        let store = &self.engine.store;
        match (request.method.as_str(), path) {
            ("GET", "/metrics") => Ok(Response {
                code: 200,
                content_type: "text/plain; version=0.0.4; charset=utf-8",
                body: render_prometheus_metrics(store, now).map_err(|error| error.to_string())?.into_bytes(),
            }),
            ("GET", "/api/overview") => Ok(json_response(200, &full_overview(&self.engine, now).map_err(|e| e.to_string())?)),
            ("GET", "/api/capabilities") => Ok(json_response(200, &self.engine.colab.capabilities().to_json())),
            ("GET", "/api/sessions") => {
                let active_only = matches!(
                    request.query.get("active_only").map(|value| value.to_lowercase()).as_deref(),
                    Some("1" | "true" | "yes")
                );
                let sessions = store.list_sessions(active_only).map_err(|e| e.to_string())?;
                let items: Vec<Value> = sessions.iter().map(|session| session.to_json(now)).collect();
                Ok(json_response(200, &json!({"count": items.len(), "sessions": items})))
            }
            ("GET", "/api/jobs") => {
                let status = request.query.get("status").map(|value| value.trim().to_string()).unwrap_or_default();
                let jobs = store.list_jobs(&status).map_err(|e| e.to_string())?;
                let items: Vec<Value> = jobs.iter().map(|job| job.to_json(now)).collect();
                Ok(json_response(200, &json!({"count": items.len(), "jobs": items})))
            }
            ("GET", "/api/queue") => {
                let waits = store.list_waits(false).map_err(|e| e.to_string())?;
                let items: Vec<Value> = waits.iter().map(|wait| wait.to_json()).collect();
                Ok(json_response(200, &json!({"count": items.len(), "waits": items})))
            }
            ("GET", "/api/capacity") => {
                let hours = match request.query.get("hours") {
                    None => 168,
                    Some(raw) => match raw.trim().parse::<i64>() {
                        Ok(value) => value.clamp(1, 24 * 90),
                        Err(_) => return Ok(error_response(400, "hours must be an integer")),
                    },
                };
                Ok(json_response(200, &store.capacity_summary(hours, now).map_err(|e| e.to_string())?))
            }
            ("GET", "/api/events") => {
                let payload = full_overview(&self.engine, now).map_err(|e| e.to_string())?;
                Ok(Response {
                    code: 200,
                    content_type: "text/event-stream",
                    body: format!("event: overview\ndata: {payload}\n\n").into_bytes(),
                })
            }
            ("GET", _) if path.starts_with("/api/jobs/") && path.ends_with("/logs") => {
                let job_id = path
                    .trim_start_matches("/api/jobs/")
                    .trim_end_matches("/logs")
                    .trim()
                    .to_string();
                match store.get_job(&job_id).map_err(|e| e.to_string())? {
                    None => Ok(error_response(404, "job not found")),
                    Some(job) => Ok(json_response(
                        200,
                        &json!({
                            "job_id": job.job_id,
                            "status": job.status,
                            "progress_pct": job.progress_pct,
                            "alerts": job.alerts,
                            "efficiency_hint": job.efficiency.hint,
                            "log_tail": job.log_tail,
                        }),
                    )),
                }
            }
            ("POST", "/api/poll") => {
                if request.header("origin").is_some() {
                    return Ok(error_response(403, "cross-origin POST blocked"));
                }
                let outcome = match self.engine.poll_if_idle(now) {
                    Some(Ok(result)) => result,
                    Some(Err(error)) => json!({"error": error.to_string()}),
                    None => json!({"status": "poll_in_progress", "last": self.engine.last_poll_status()}),
                };
                Ok(json_response(200, &json!({"status": "ok", "poll": outcome})))
            }
            ("GET", "/mcp/tools") if origin == Origin::Unix => Ok(json_response(200, &tools_list())),
            ("POST", "/api/wake") if origin == Origin::Unix => {
                self.engine.waker.wake();
                self.engine.queue_waker.wake();
                self.engine.delivery_waker.wake();
                self.engine.notification_waker.wake();
                Ok(json_response(200, &json!({"status": "ok"})))
            }
            ("POST", "/mcp/call") if origin == Origin::Unix => {
                let body: Value = match serde_json::from_slice(&request.body) {
                    Ok(value) => value,
                    Err(_) => return Ok(error_response(400, "invalid JSON body")),
                };
                let name = body.get("name").and_then(Value::as_str).unwrap_or("");
                let arguments = body.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let notify_thread = body
                    .get("notify_thread")
                    .and_then(Value::as_str)
                    .and_then(|raw| NotifyThread::parse(raw).ok());
                let outcome = call_tool_for_thread(&self.engine, name, &arguments, notify_thread.as_ref());
                Ok(json_response(200, &outcome_to_wire(outcome)))
            }
            _ => Ok(error_response(404, "not found")),
        }
    }
}

pub fn serve_connection<S: Read + Write>(stream: &mut S, context: &ServerContext, origin: Origin) {
    let response = match read_request(stream) {
        Ok(request) => context.route(&request, origin),
        Err(message) => error_response(400, &message),
    };
    let _ = write_response(stream, response.code, response.content_type, &response.body);
}
