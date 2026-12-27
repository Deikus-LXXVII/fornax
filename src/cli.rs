use crate::errors::CapabilityValidationError;
use crate::colab::{Colab, ColabClient};
use crate::config::Config;
use crate::daemon::run_daemon;
use crate::engine::{append_warning, Engine, LaunchArgs, AUTO_STOP_DISABLED_WARNING};
use crate::errors::ToolError;
use crate::ipc;
use crate::mcp::{run_stdio, wire_to_outcome};
use crate::overview::{compact_overview, full_overview, render_prometheus_metrics};
use crate::relay_client::run_action;
use crate::relay_helper::{HELPER_FILE_NAME, TRANSFER_HELPER_PY};
use crate::relay_server::run_from_env as run_relay_server;
use crate::runtime::build_engine;
use crate::tools::run_sync_wait;
use crate::updater;
use crate::util::{iso_utc, now_ts, which};
use crate::waiter::ensure_runtime_request_valid;
use crate::wake::{
    open_url_in_browser, run_t3_login_with, StoredT3LoginStore, NotifyThread, T3LoginState,
    T3LoginStore, T3McpWaker, ThreadWaker, DEFAULT_T3_ORIGIN, T3_LOGIN_TIMEOUT,
};
use serde_json::{json, Value};
use std::sync::Arc;

pub const USAGE: &str = concat!(
    "fornax ",
    env!("CARGO_PKG_VERSION"),
    "

Usage: fornax <command> [options]

Commands:
  capabilities                    supported accelerators and flag rules
  overview [--verbose] [--refresh] compact cluster snapshot
  usage                           live compute-unit balance and rates
  sessions [--cached] [--all]     Colab sessions with hardware telemetry
  wait -s NAME [--gpu G4] [--fallback A100,L4] [--high-mem] [--max-wait SEC] [--interval SEC] [--async]
  launch -s NAME --name JOB --command CMD [--progress-path P] [--log-path P] [--proc-pattern RX] [--no-auto-stop] [--disable-idle-watchdog] [--artifacts-json JSON]
  status [--refresh] [--prometheus] [--job ID] [--extend-auto-stop SEC]
  capacity [--hours N]            tier availability and best UTC window
  stop -s NAME                    stop a session
  serve [--host H] [--port P]     run the daemon (same as fornax-daemon)
  mcp                             run the stdio MCP server (same as fornax-mcp)
  update [--check] [--yes]        check or apply a GitHub Release update
  doctor                          check colab CLI readiness
  setup-mcp [--client generic|claude|codex] [--json]
  t3-login [--origin URL]         authorize T3 MCP wake-up and save token in Keychain
  t3-status                       show T3 login state and days left
  t3-ping <thread>                send one test wake-up message to a T3 thread
  relay serve                     run the VPS transfer relay (same as fornax-relay)
  relay health|status|cleanup|revoke [--job-id ID]
  relay stage --job-id ID [--drive-source P]... [--shared-source P]... [--ttl SEC] [--session NAME] [--print-token]
  relay upload --job-id ID --local PATH [--remote REL]...
  relay sync-drive --job-id ID --drive-dest PATH [--cleanup]
  relay helper [--session NAME] [--out FILE]
  --version
"
);

struct Args {
    items: Vec<String>,
}

impl Args {
    fn has(&self, flag: &str) -> bool {
        self.items.iter().any(|item| item == flag)
    }

    fn value(&self, names: &[&str]) -> Option<String> {
        self.items
            .iter()
            .position(|item| names.contains(&item.as_str()))
            .and_then(|index| self.items.get(index + 1))
            .cloned()
    }

    fn values(&self, names: &[&str]) -> Vec<String> {
        self.items
            .iter()
            .enumerate()
            .filter(|(_, item)| names.contains(&item.as_str()))
            .filter_map(|(index, _)| self.items.get(index + 1).cloned())
            .collect()
    }

    fn number(&self, names: &[&str], default: i64) -> Result<i64, String> {
        match self.value(names) {
            None => Ok(default),
            Some(raw) => raw.parse::<i64>().map_err(|_| format!("{} must be an integer", names[0])),
        }
    }

    fn required(&self, names: &[&str]) -> Result<String, String> {
        self.value(names).ok_or_else(|| format!("missing required option {}", names[0]))
    }
}

fn print_json(value: &Value) {
    println!("{}", serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string()));
}

fn fail_validation(error: &CapabilityValidationError) -> i32 {
    eprintln!("{}", serde_json::to_string_pretty(&error.to_json()).unwrap_or_default());
    2
}

fn fail_tool(error: ToolError) -> i32 {
    match error {
        ToolError::Validation(validation) => fail_validation(&validation),
        ToolError::Runtime(message) => {
            eprintln!("error: {message}");
            1
        }
    }
}

fn engine(cfg: &Config) -> Result<Arc<Engine>, i32> {
    build_engine(cfg.clone()).map_err(|message| {
        eprintln!("error: {message}");
        1
    })
}

pub fn run(argv: Vec<String>) -> i32 {
    let command = argv.first().map(String::as_str).unwrap_or("");
    let args = Args { items: argv.iter().skip(1).cloned().collect() };
    if matches!(command, "--version" | "-V" | "version") {
        println!("fornax {}", env!("CARGO_PKG_VERSION"));
        return 0;
    }
    if matches!(command, "" | "--help" | "-h" | "help") {
        print!("{USAGE}");
        return i32::from(command.is_empty());
    }
    let cfg = Config::from_env();
    match execute(command, &args, &cfg) {
        Ok(code) => code,
        Err(code) => code,
    }
}

fn execute(command: &str, args: &Args, cfg: &Config) -> Result<i32, i32> {
    match command {
        "capabilities" => {
            print_json(&ColabClient::new(cfg.colab_bin.clone()).capabilities().to_json());
            Ok(0)
        }
        "overview" => {
            let engine = engine(cfg)?;
            if args.has("--refresh") {
                engine.poll_now().map_err(fail_tool)?;
            }
            let now = now_ts();
            let value = if args.has("--verbose") { full_overview(&engine, now) } else { compact_overview(&engine, now) };
            print_json(&value.map_err(|error| fail_tool(error.into()))?);
            Ok(0)
        }
        "usage" => {
            let engine = engine(cfg)?;
            let usage = engine.colab.usage();
            if usage.ok {
                engine.store.record_usage(&usage, now_ts()).map_err(|error| fail_tool(error.into()))?;
            }
            print_json(&usage.to_json());
            Ok(0)
        }
        "sessions" => {
            let engine = engine(cfg)?;
            if !args.has("--cached") {
                engine.poll_now().map_err(fail_tool)?;
            }
            let now = now_ts();
            let sessions = engine
                .store
                .list_sessions(!args.has("--all"))
                .map_err(|error| fail_tool(error.into()))?;
            print_json(&json!({"sessions": sessions.iter().map(|session| session.to_json(now)).collect::<Vec<_>>()}));
            Ok(0)
        }
        "wait" => wait_command(args, cfg),
        "launch" => launch_command(args, cfg),
        "status" => status_command(args, cfg),
        "capacity" => {
            let engine = engine(cfg)?;
            let hours = args.number(&["--hours"], 168).map_err(|m| usage_error(&m))?;
            let summary = engine
                .store
                .capacity_summary(hours, now_ts())
                .map_err(|error| fail_tool(error.into()))?;
            print_json(&summary);
            Ok(0)
        }
        "stop" => {
            let engine = engine(cfg)?;
            let session = args.required(&["-s", "--session"]).map_err(|m| usage_error(&m))?;
            let outcome = engine.stop_session(&session, now_ts()).map_err(fail_tool)?;
            ipc::wake_daemon(&cfg.socket_path());
            print_json(&outcome.to_json());
            Ok(if outcome.ok { 0 } else { 1 })
        }
        "serve" => {
            let mut serve_cfg = cfg.clone();
            if let Some(host) = args.value(&["--host"]) {
                serve_cfg.bind_host = host;
            }
            if let Some(port) = args.value(&["--port"]) {
                serve_cfg.bind_port = port.parse().map_err(|_| usage_error("--port must be an integer"))?;
            }
            run_daemon(serve_cfg).map_err(|message| {
                eprintln!("{message}");
                1
            })?;
            Ok(0)
        }
        "mcp" => Ok(run_stdio(cfg.clone())),
        "update" => {
            let result = if args.has("--yes") && !args.has("--check") {
                updater::apply_update(updater::REPO, env!("CARGO_PKG_VERSION"))
            } else {
                updater::check_for_update(updater::REPO, env!("CARGO_PKG_VERSION"))
            };
            match result {
                Ok(value) => {
                    print_json(&value);
                    Ok(0)
                }
                Err(message) => {
                    eprintln!("error: {message}");
                    Err(1)
                }
            }
        }
        "doctor" => {
            let colab = ColabClient::new(cfg.colab_bin.clone());
            let found = which(&cfg.colab_bin).is_some();
            let usage = found.then(|| colab.usage());
            print_json(&json!({
                "version": env!("CARGO_PKG_VERSION"),
                "data_dir": cfg.data_dir.display().to_string(),
                "colab_bin": cfg.colab_bin,
                "colab_ready": usage.as_ref().is_some_and(|usage| usage.ok),
                "balance_cu": usage.as_ref().and_then(|usage| usage.balance_cu),
                "capabilities": found.then(|| colab.capabilities().to_json()),
                "daemon_running": ipc::daemon_running(&cfg.socket_path()),
                "error": usage.as_ref().and_then(|usage| usage.error.clone()).or_else(|| (!found).then(|| "colab CLI not found".to_string())),
            }));
            Ok(0)
        }
        "relay" => relay_command(args, cfg),
        "t3-login" => t3_login_command(args),
        "t3-status" => t3_status_command(),
        "t3-ping" => t3_ping_command(args),
        "setup-mcp" => {
            let command_path = which("fornax-mcp")
                .map(|path| json!({"command": path.display().to_string(), "args": []}))
                .unwrap_or_else(|| json!({"command": "fornax", "args": ["mcp"]}));
            if args.value(&["--client"]).as_deref() == Some("codex") && !args.has("--json") {
                println!(
                    "[mcp_servers.fornax]\ncommand = \"{}\"\nargs = {}\n",
                    command_path["command"].as_str().unwrap_or("fornax"),
                    command_path["args"]
                );
            } else {
                print_json(&json!({"mcpServers": {"fornax": command_path}}));
            }
            Ok(0)
        }
        other => {
            eprintln!("unknown command: {other}\n\n{USAGE}");
            Err(2)
        }
    }
}

fn usage_error(message: &str) -> i32 {
    eprintln!("error: {message}");
    2
}

fn wait_command(args: &Args, cfg: &Config) -> Result<i32, i32> {
    let engine = engine(cfg)?;
    let session = args.required(&["-s", "--session"]).map_err(|m| usage_error(&m))?;
    let high_mem = args.has("--high-mem");
    let gpu = args.value(&["--gpu"]).unwrap_or_else(|| "G4".to_string());
    let fallback = args
        .value(&["--fallback"])
        .unwrap_or_else(|| if high_mem { "A100,T4" } else { "A100,L4,T4" }.to_string());
    let mut tiers = vec![gpu];
    tiers.extend(fallback.split(',').map(str::trim).filter(|tier| !tier.is_empty()).map(str::to_string));
    let max_wait = args.number(&["--max-wait"], 1800).map_err(|m| usage_error(&m))?;
    let interval = args.number(&["--interval"], 45).map_err(|m| usage_error(&m))?;
    let (clean_session, ordered) = ensure_runtime_request_valid(engine.colab.as_ref(), &session, &tiers, high_mem)
        .map_err(fail_tool)?;
    if args.has("--async") {
        let queued = engine
            .enqueue_wait(&clean_session, &ordered, high_mem, max_wait.clamp(10, 43_200), interval.clamp(10, 300), now_ts())
            .map_err(fail_tool)?;
        let woke = ipc::wake_daemon(&cfg.socket_path());
        let mut response = queued;
        if woke {
            response.as_object_mut().map(|map| map.remove("warning"));
        }
        print_json(&response);
        return Ok(0);
    }
    let result = run_sync_wait(&engine, &clean_session, &ordered, high_mem, max_wait, interval).map_err(fail_tool)?;
    let allocated = result["allocated"] == json!(true);
    if allocated {
        ipc::wake_daemon(&cfg.socket_path());
    }
    print_json(&result);
    Ok(if allocated { 0 } else { 1 })
}

fn status_command(args: &Args, cfg: &Config) -> Result<i32, i32> {
    let engine = engine(cfg)?;
    if args.has("--refresh") {
        engine.poll_now().map_err(fail_tool)?;
    }
    let now = now_ts();
    if let Some(job_id) = args.value(&["--job"]) {
        if let Some(extension) = args.value(&["--extend-auto-stop"]) {
            let seconds: i64 = extension.parse().map_err(|_| usage_error("--extend-auto-stop must be an integer"))?;
            engine.extend_auto_stop(&job_id, seconds, now).map_err(fail_tool)?;
            ipc::wake_daemon(&cfg.socket_path());
        }
        let job = engine.store.get_job(&job_id).map_err(|error| fail_tool(error.into()))?;
        let payload = match job {
            Some(job) => engine.job_payload_with_delivery(&job, now).map_err(fail_tool)?,
            None => Value::Null,
        };
        print_json(&payload);
        return Ok(0);
    }
    if args.has("--prometheus") {
        print!("{}", render_prometheus_metrics(&engine.store, now).map_err(|error| fail_tool(error.into()))?);
    } else {
        print_json(&full_overview(&engine, now).map_err(|error| fail_tool(error.into()))?);
    }
    Ok(0)
}

fn launch_command(args: &Args, cfg: &Config) -> Result<i32, i32> {
    let artifacts = match args.value(&["--artifacts-json"]) {
        Some(raw) => {
            let parsed = serde_json::from_str::<Value>(&raw)
                .map_err(|error| usage_error(&format!("--artifacts-json is not valid JSON: {error}")))?;
            if parsed.is_null() {
                return Err(usage_error("--artifacts-json must be a JSON object; omit the flag to launch without delivery"));
            }
            Some(parsed)
        }
        None => None,
    };
    let launch = LaunchArgs {
        session: args.required(&["-s", "--session"]).map_err(|m| usage_error(&m))?,
        name: args.required(&["--name"]).map_err(|m| usage_error(&m))?,
        command: args.required(&["--command"]).map_err(|m| usage_error(&m))?,
        progress_path: args.value(&["--progress-path"]).unwrap_or_default(),
        log_path: args.value(&["--log-path"]).unwrap_or_default(),
        proc_pattern: args.value(&["--proc-pattern"]).unwrap_or_default(),
        auto_stop: !args.has("--no-auto-stop"),
        disable_idle_watchdog: args.has("--disable-idle-watchdog"),
        preflight: None,
        artifacts,
        experiment: None,
        notify_thread: None,
    };
    let socket = cfg.socket_path();
    if ipc::daemon_running(&socket) {
        let mut arguments = json!({
            "session": launch.session,
            "name": launch.name,
            "command": launch.command,
            "progress_path": launch.progress_path,
            "log_path": launch.log_path,
            "proc_pattern": launch.proc_pattern,
            "auto_stop": launch.auto_stop,
            "disable_idle_watchdog": launch.disable_idle_watchdog,
        });
        if let Some(artifacts) = &launch.artifacts {
            arguments["artifacts"] = artifacts.clone();
        }
        let body = json!({"name": "fornax_launch_job", "arguments": arguments}).to_string();
        match ipc::request(&socket, "POST", "/mcp/call", Some(&body), None) {
            Ok((200, response)) => {
                let wire: Value = serde_json::from_str(&response).map_err(|error| {
                    eprintln!("error: invalid daemon response: {error}");
                    1
                })?;
                print_json(&wire_to_outcome(&wire).map_err(fail_tool)?);
                return Ok(0);
            }
            Ok((status, response)) => {
                eprintln!("error: daemon returned HTTP {status}: {response}");
                return Err(1);
            }
            Err(ipc::IpcError::Io(message)) => {
                eprintln!("error: daemon connection failed: {message}");
                return Err(1);
            }
            Err(ipc::IpcError::NotRunning) => {}
        }
    }
    let engine = engine(cfg)?;
    let auto_stop = launch.auto_stop;
    let mut launched = engine.launch_job(launch).map_err(fail_tool)?;
    if !auto_stop {
        append_warning(&mut launched, AUTO_STOP_DISABLED_WARNING);
    }
    ipc::wake_daemon(&socket);
    print_json(&launched);
    Ok(0)
}

fn relay_command(args: &Args, cfg: &Config) -> Result<i32, i32> {
    let Some(subcommand) = args.items.first() else {
        eprintln!("error: relay needs a subcommand\n\n{USAGE}");
        return Err(2);
    };
    let rest = Args { items: args.items.iter().skip(1).cloned().collect() };
    let action = match subcommand.as_str() {
        "serve" => return Ok(run_relay_server()),
        "health" => "health",
        "stage" => "stage",
        "upload" => "upload",
        "status" => "status",
        "sync-drive" => "sync_drive",
        "cleanup" => "cleanup",
        "revoke" => "revoke",
        "helper" => "helper",
        other => {
            eprintln!("unknown relay subcommand: {other}\n\n{USAGE}");
            return Err(2);
        }
    };
    if action == "helper" {
        if let Some(output) = rest.value(&["--out"]) {
            write_helper_file(&output)?;
            print_json(&json!({"written": output, "filename": HELPER_FILE_NAME, "bytes": TRANSFER_HELPER_PY.len()}));
            return Ok(0);
        }
    }
    let mut arguments = serde_json::Map::new();
    arguments.insert("action".to_string(), json!(action));
    if let Some(job_id) = rest.value(&["--job-id"]) {
        arguments.insert("job_id".to_string(), json!(job_id));
    }
    if let Some(session) = rest.value(&["-s", "--session"]) {
        arguments.insert("session".to_string(), json!(session));
    }
    let drive_sources = rest.values(&["--drive-source"]);
    if !drive_sources.is_empty() {
        arguments.insert("drive_sources".to_string(), json!(drive_sources));
    }
    let shared_sources = rest.values(&["--shared-source"]);
    if !shared_sources.is_empty() {
        arguments.insert("shared_drive_sources".to_string(), json!(shared_sources));
    }
    if rest.value(&["--ttl"]).is_some() {
        arguments.insert("ttl_sec".to_string(), json!(rest.number(&["--ttl"], 0).map_err(|m| usage_error(&m))?));
    }
    if let Some(destination) = rest.value(&["--drive-dest"]) {
        arguments.insert("drive_dest".to_string(), json!(destination));
    }
    if rest.has("--cleanup") {
        arguments.insert("cleanup".to_string(), json!(true));
    }
    if rest.has("--print-token") {
        arguments.insert("reveal_token".to_string(), json!(true));
    }
    let local_paths = rest.values(&["--local"]);
    if !local_paths.is_empty() {
        let remote_paths = rest.values(&["--remote"]);
        let files: Vec<Value> = local_paths
            .iter()
            .enumerate()
            .map(|(index, local)| {
                let remote = remote_paths.get(index).cloned().unwrap_or_else(|| {
                    std::path::Path::new(local)
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default()
                });
                json!({"local_path": local, "remote_path": remote})
            })
            .collect();
        arguments.insert("local_files".to_string(), json!(files));
    }
    let colab = ColabClient::new(cfg.colab_bin.clone());
    let result = run_action(cfg, &colab, &arguments).map_err(fail_tool)?;
    print_json(&result);
    Ok(0)
}

fn usable_login_store() -> Result<StoredT3LoginStore, i32> {
    let store = StoredT3LoginStore::new();
    if let Err(message) = store.check_usable() {
        eprintln!("error: {message}");
        return Err(1);
    }
    Ok(store)
}

fn t3_login_command(args: &Args) -> Result<i32, i32> {
    let origin = args.value(&["--origin"]).unwrap_or_else(|| DEFAULT_T3_ORIGIN.to_string());
    let store = usable_login_store()?;
    match run_t3_login_with(&origin, &store, T3_LOGIN_TIMEOUT, now_ts(), &open_url_in_browser) {
        Ok(outcome) => {
            print_json(&json!({
                "expires_at": iso_utc(outcome.expires_at),
                "scope": outcome.scope,
            }));
            Ok(0)
        }
        Err(message) => {
            eprintln!("error: {message}");
            Err(1)
        }
    }
}

fn t3_status_command() -> Result<i32, i32> {
    let store = usable_login_store()?;
    let login = store.load();
    let state = T3LoginState::from_login(login.as_ref(), now_ts());
    print_json(&state.status_json());
    Ok(0)
}

fn t3_ping_command(args: &Args) -> Result<i32, i32> {
    let Some(raw_thread) = args.items.first() else {
        return Err(usage_error("t3-ping requires <thread>"));
    };
    let thread = NotifyThread::parse(raw_thread).map_err(|message| usage_error(&message))?;
    let store = Arc::new(usable_login_store()?);
    let waker = T3McpWaker::new(store);
    match waker.wake(&thread, "[fornax] ping: test wake-up from fornax t3-ping") {
        Ok(delivery) => {
            print_json(&json!({"thread": thread.as_str(), "delivery": delivery.as_str()}));
            Ok(0)
        }
        Err(error) => {
            eprintln!("error: {}", error.summary());
            Err(1)
        }
    }
}

fn write_helper_file(output: &str) -> Result<(), i32> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(output, TRANSFER_HELPER_PY)
        .and_then(|()| std::fs::set_permissions(output, std::fs::Permissions::from_mode(0o755)))
        .map_err(|error| {
            eprintln!("error: cannot write {output}: {error}");
            1
        })
}
