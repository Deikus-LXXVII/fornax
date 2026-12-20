use crate::config::Config;
use crate::engine::Engine;
use crate::errors::{CapabilityValidationError, ToolError, ToolResult};
use crate::ipc::{self, IpcError};
use crate::runtime::build_engine;
use crate::tools::{call_tool_for_thread, tools_list};
use crate::wake::NotifyThread;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";

pub trait ToolBackend {
    fn list_tools(&self) -> Value;
    fn call(&self, name: &str, arguments: &Value) -> ToolResult<Value>;
}

pub fn outcome_to_wire(outcome: ToolResult<Value>) -> Value {
    match outcome {
        Ok(result) => json!({"ok": true, "result": result}),
        Err(ToolError::Validation(error)) => json!({"ok": false, "validation": error.to_json()}),
        Err(ToolError::Runtime(message)) => json!({"ok": false, "error": message}),
    }
}

pub fn wire_to_outcome(wire: &Value) -> ToolResult<Value> {
    if wire["ok"] == json!(true) {
        return Ok(wire["result"].clone());
    }
    if let Some(error) = wire.get("validation").and_then(CapabilityValidationError::from_json) {
        return Err(ToolError::Validation(error));
    }
    Err(ToolError::Runtime(
        wire.get("error").and_then(Value::as_str).unwrap_or("unknown daemon error").to_string(),
    ))
}

pub struct DirectBackend {
    cfg: Config,
    engine: Mutex<Option<Arc<Engine>>>,
    notify_thread: Option<NotifyThread>,
}

impl DirectBackend {
    pub fn new(cfg: Config) -> Self {
        DirectBackend { cfg, engine: Mutex::new(None), notify_thread: None }
    }

    pub fn with_notify_thread(cfg: Config, notify_thread: Option<NotifyThread>) -> Self {
        DirectBackend { cfg, engine: Mutex::new(None), notify_thread }
    }

    pub fn with_engine(engine: Arc<Engine>) -> Self {
        DirectBackend {
            cfg: engine.cfg.clone(),
            engine: Mutex::new(Some(engine)),
            notify_thread: None,
        }
    }

    pub fn with_engine_and_thread(engine: Arc<Engine>, notify_thread: Option<NotifyThread>) -> Self {
        DirectBackend {
            cfg: engine.cfg.clone(),
            engine: Mutex::new(Some(engine)),
            notify_thread,
        }
    }

    fn engine(&self) -> Result<Arc<Engine>, String> {
        let mut slot = self.engine.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = slot.as_ref() {
            return Ok(existing.clone());
        }
        let built = build_engine(self.cfg.clone())?;
        *slot = Some(built.clone());
        Ok(built)
    }
}

impl ToolBackend for DirectBackend {
    fn list_tools(&self) -> Value {
        tools_list()
    }

    fn call(&self, name: &str, arguments: &Value) -> ToolResult<Value> {
        let engine = self.engine().map_err(ToolError::Runtime)?;
        call_tool_for_thread(&engine, name, arguments, self.notify_thread.as_ref())
    }
}

pub struct SocketBackend {
    socket: PathBuf,
    direct: DirectBackend,
    notify_thread: Option<NotifyThread>,
}

impl SocketBackend {
    pub fn new(cfg: Config) -> Self {
        SocketBackend::with_notify_thread(cfg, None)
    }

    pub fn with_notify_thread(cfg: Config, notify_thread: Option<NotifyThread>) -> Self {
        SocketBackend {
            socket: cfg.socket_path(),
            direct: DirectBackend::with_notify_thread(cfg, notify_thread.clone()),
            notify_thread,
        }
    }
}

impl ToolBackend for SocketBackend {
    fn list_tools(&self) -> Value {
        match ipc::request(&self.socket, "GET", "/mcp/tools", None, Some(std::time::Duration::from_secs(5))) {
            Ok((200, body)) => serde_json::from_str::<Value>(&body)
                .ok()
                .filter(Value::is_array)
                .unwrap_or_else(tools_list),
            _ => tools_list(),
        }
    }

    fn call(&self, name: &str, arguments: &Value) -> ToolResult<Value> {
        let mut envelope = json!({"name": name, "arguments": arguments});
        if let Some(thread) = &self.notify_thread {
            envelope["notify_thread"] = json!(thread.as_str());
        }
        let body = envelope.to_string();
        match ipc::request(&self.socket, "POST", "/mcp/call", Some(&body), None) {
            Ok((200, response)) => {
                let wire: Value = serde_json::from_str(&response)
                    .map_err(|error| ToolError::Runtime(format!("invalid daemon response: {error}")))?;
                wire_to_outcome(&wire)
            }
            Ok((status, response)) => Err(ToolError::Runtime(format!("daemon returned HTTP {status}: {response}"))),
            Err(IpcError::NotRunning) => self.direct.call(name, arguments),
            Err(IpcError::Io(message)) => Err(ToolError::Runtime(format!("daemon connection failed: {message}"))),
        }
    }
}

fn text_content(value: &Value, is_error: bool) -> Value {
    let mut result = json!({"content": [{"type": "text", "text": value.to_string()}]});
    if is_error {
        result["isError"] = json!(true);
    }
    result
}

pub fn handle_request(message: &Value, backend: &dyn ToolBackend) -> Option<Value> {
    let Some(object) = message.as_object() else {
        return Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32600, "message": "Invalid Request"}}));
    };
    let method = object.get("method").and_then(Value::as_str).unwrap_or("");
    let id = object.get("id").cloned().unwrap_or(Value::Null);
    match method {
        "notifications/initialized" => None,
        "ping" => Some(json!({"jsonrpc": "2.0", "id": id, "result": {}})),
        "initialize" => {
            let requested = object
                .get("params")
                .and_then(|params| params.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": requested,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fornax", "version": env!("CARGO_PKG_VERSION")},
                },
            }))
        }
        "tools/list" => Some(json!({"jsonrpc": "2.0", "id": id, "result": {"tools": backend.list_tools()}})),
        "tools/call" => {
            let params = object.get("params").cloned().unwrap_or_else(|| json!({}));
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let arguments = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(other) => other.clone(),
            };
            let result = match backend.call(name, &arguments) {
                Ok(data) => text_content(&data, false),
                Err(ToolError::Validation(error)) => text_content(&error.to_json(), true),
                Err(ToolError::Runtime(message)) => json!({
                    "content": [{"type": "text", "text": format!("Error: {message}")}],
                    "isError": true,
                }),
            };
            Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
        }
        _ if id.is_null() => None,
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": format!("Method not found: {method}")},
        })),
    }
}

pub fn serve<R: BufRead, W: Write>(reader: R, mut writer: W, backend: &dyn ToolBackend) -> std::io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(message) => handle_request(&message, backend),
            Err(_) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "Parse error"}})),
        };
        if let Some(response) = response {
            writeln!(writer, "{response}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

pub fn run_stdio(cfg: Config) -> i32 {
    let notify_thread = NotifyThread::from_env();
    let backend = SocketBackend::with_notify_thread(cfg, notify_thread);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    match serve(stdin.lock(), stdout.lock(), &backend) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}
