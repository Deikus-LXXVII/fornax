use crate::errors::CapabilityValidationError;
use crate::colab::{Colab, ColabClient};
use crate::config::Config;
use crate::daemon::run_daemon;
use crate::engine::{Engine, LaunchArgs};
use crate::errors::ToolError;
use crate::ipc;
use crate::mcp::run_stdio;
use crate::overview::{compact_overview, full_overview, render_prometheus_metrics};
use crate::runtime::build_engine;
use crate::tools::run_sync_wait;
use crate::updater;
use crate::util::{now_ts, which};
use crate::waiter::ensure_runtime_request_valid;
use serde_json::{json, Value};
use std::sync::Arc;

pub const USAGE: &str = "fornax 1.0.0

Usage: fornax <command> [options]

Commands:
  capabilities                    supported accelerators and flag rules
  overview [--verbose] [--refresh] compact cluster snapshot
  usage                           live compute-unit balance and rates
  sessions [--cached] [--all]     Colab sessions with hardware telemetry
  wait -s NAME [--gpu G4] [--fallback A100,L4] [--high-mem] [--max-wait SEC] [--interval SEC] [--async]
  launch -s NAME --name JOB --command CMD [--progress-path P] [--log-path P] [--proc-pattern RX] [--auto-stop] [--disable-idle-watchdog]
  status [--refresh] [--prometheus] [--job ID] [--extend-auto-stop SEC]
  capacity [--hours N]            tier availability and best UTC window
  stop -s NAME                    stop a session
  serve [--host H] [--port P]     run the daemon (same as fornax-daemon)
  mcp                             run the stdio MCP server (same as fornax-mcp)
  update [--check] [--yes]        check or apply a GitHub Release update
  doctor                          check colab CLI readiness
  setup-mcp [--client generic|claude|codex] [--json]
  --version
";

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
        "launch" => {
            let engine = engine(cfg)?;
            let launch = LaunchArgs {
                session: args.required(&["-s", "--session"]).map_err(|m| usage_error(&m))?,
                name: args.required(&["--name"]).map_err(|m| usage_error(&m))?,
                command: args.required(&["--command"]).map_err(|m| usage_error(&m))?,
                progress_path: args.value(&["--progress-path"]).unwrap_or_default(),
                log_path: args.value(&["--log-path"]).unwrap_or_default(),
                proc_pattern: args.value(&["--proc-pattern"]).unwrap_or_default(),
                auto_stop: args.has("--auto-stop"),
                disable_idle_watchdog: args.has("--disable-idle-watchdog"),
                preflight: None,
            };
            let launched = engine.launch_job(launch).map_err(fail_tool)?;
            print_json(&launched);
            Ok(0)
        }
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
    print_json(&result);
    Ok(if result["allocated"] == json!(true) { 0 } else { 1 })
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
        }
        let job = engine.store.get_job(&job_id).map_err(|error| fail_tool(error.into()))?;
        print_json(&job.map_or(Value::Null, |job| job.to_json(now)));
        return Ok(0);
    }
    if args.has("--prometheus") {
        print!("{}", render_prometheus_metrics(&engine.store, now).map_err(|error| fail_tool(error.into()))?);
    } else {
        print_json(&full_overview(&engine, now).map_err(|error| fail_tool(error.into()))?);
    }
    Ok(0)
}
