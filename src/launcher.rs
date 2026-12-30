use crate::telemetry::{python_string_literal, HEARTBEAT_PATH, JOB_PIDS_DIR};

pub const DEFAULT_DEADMAN_SEC: u64 = 2700;
pub const MIN_DEADMAN_SEC: u64 = 300;
pub const DEADMAN_POLL_SEC: f64 = 60.0;

pub fn deadman_seconds_from_env() -> u64 {
    std::env::var("FORNAX_DEADMAN_SEC")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .map_or(DEFAULT_DEADMAN_SEC, |seconds| seconds.max(MIN_DEADMAN_SEC))
}

pub fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

pub struct DeadmanConfig<'a> {
    pub log_path: &'a str,
    pub done_marker: &'a str,
    pub fail_prefix: &'a str,
    pub job_id: &'a str,
    pub limit_sec: u64,
    pub poll_sec: f64,
    pub heartbeat_path: &'a str,
    pub pids_dir: &'a str,
    pub release_argv: Vec<String>,
}

pub fn default_release_argv() -> Vec<String> {
    vec![
        "python3".to_string(),
        "-c".to_string(),
        "from google.colab import runtime; runtime.unassign()".to_string(),
    ]
}

impl<'a> DeadmanConfig<'a> {
    pub fn production(
        log_path: &'a str,
        done_marker: &'a str,
        fail_prefix: &'a str,
        job_id: &'a str,
        limit_sec: u64,
    ) -> Self {
        DeadmanConfig {
            log_path,
            done_marker,
            fail_prefix,
            job_id,
            limit_sec,
            poll_sec: DEADMAN_POLL_SEC,
            heartbeat_path: HEARTBEAT_PATH,
            pids_dir: JOB_PIDS_DIR,
            release_argv: default_release_argv(),
        }
    }
}

const DEADMAN_TEMPLATE: &str = r#"import os, subprocess, time
LOG = __LOG__
DONE = __DONE__
FAIL = __FAIL__
HB = __HB__
PIDS_DIR = __PIDS_DIR__
OWN_PID_FILE = os.path.join(PIDS_DIR, __JOB_ID__)
LIMIT = __LIMIT__
POLL = __POLL__
RELEASE = __RELEASE__

def log_has_terminal_marker():
    try:
        with open(LOG, 'rb') as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            tail = handle.read().decode('utf-8', errors='replace')
    except OSError:
        return False
    return DONE in tail or FAIL in tail

def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open('/proc/%d/stat' % pid) as handle:
            return handle.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return True

def read_pid(path):
    try:
        with open(path) as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None

def any_tracked_job_alive():
    try:
        names = os.listdir(PIDS_DIR)
    except OSError:
        return False
    for name in names:
        pid = read_pid(os.path.join(PIDS_DIR, name))
        if pid is not None and pid_alive(pid):
            return True
    return False

def heartbeat_age():
    try:
        return time.time() - os.path.getmtime(HB)
    except OSError:
        return LIMIT + 1

while True:
    time.sleep(POLL)
    own_pid = read_pid(OWN_PID_FILE)
    job_exited = log_has_terminal_marker() or (own_pid is not None and not pid_alive(own_pid))
    if not job_exited:
        continue
    if heartbeat_age() <= LIMIT:
        continue
    if any_tracked_job_alive():
        continue
    try:
        subprocess.run(RELEASE, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    except Exception:
        pass
    break
"#;

pub fn build_deadman_script(config: &DeadmanConfig<'_>) -> String {
    let release = serde_json::to_string(&config.release_argv).unwrap_or_else(|_| "[]".to_string());
    DEADMAN_TEMPLATE
        .replace("__LOG__", &python_string_literal(config.log_path))
        .replace("__DONE__", &python_string_literal(config.done_marker))
        .replace("__FAIL__", &python_string_literal(config.fail_prefix))
        .replace("__HB__", &python_string_literal(config.heartbeat_path))
        .replace("__PIDS_DIR__", &python_string_literal(config.pids_dir))
        .replace("__JOB_ID__", &python_string_literal(config.job_id))
        .replace("__LIMIT__", &config.limit_sec.to_string())
        .replace("__POLL__", &config.poll_sec.to_string())
        .replace("__RELEASE__", &release)
}

pub struct LaunchPlan<'a> {
    pub job_id: &'a str,
    pub command: &'a str,
    pub log_path: &'a str,
    pub done_tag: &'a str,
    pub deadman_sec: u64,
}

pub fn start_tag(job_id: &str) -> String {
    format!("__FORNAX_START__:{job_id}")
}

pub fn fail_prefix(job_id: &str) -> String {
    format!("__FORNAX_FAILED__:{job_id}:")
}

pub fn build_job_shell_script(plan: &LaunchPlan<'_>) -> String {
    let quoted_log = shell_quote(plan.log_path);
    let quoted_start = shell_quote(&start_tag(plan.job_id));
    let quoted_done = shell_quote(plan.done_tag);
    let quoted_fail = shell_quote(&fail_prefix(plan.job_id));
    format!(
        "printf '%s\\n' {quoted_start} >> {quoted_log}\n\
         {{\n{command}\n}} >> {quoted_log} 2>&1\n\
         rc=$?\n\
         if [ \"$rc\" -eq 0 ]; then\n\
         \x20 printf '%s\\n' {quoted_done} >> {quoted_log}\n\
         else\n\
         \x20 printf '%s%s\\n' {quoted_fail} \"$rc\" >> {quoted_log}\n\
         fi\n",
        command = plan.command,
    )
}

pub const UNFINISHED_LAUNCH_MARKER: &str = "__FORNAX_LAUNCH_UNFINISHED__";

const LAUNCHER_TEMPLATE: &str = r#"import json, os, subprocess
script = __SCRIPT__
pid_file = os.path.join(__PIDS_DIR__, __JOB_ID__)
os.makedirs(__PIDS_DIR__, exist_ok=True)
try:
    os.close(os.open(pid_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
    first_launch = True
except FileExistsError:
    first_launch = False
if first_launch:
    proc = subprocess.Popen(['bash', '-lc', script], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    with open(pid_file, 'w') as handle:
        handle.write(str(proc.pid))
    with open(__HB__, 'a'):
        os.utime(__HB__, None)
    subprocess.Popen(['python3', '-c', __DEADMAN__, '--fornax-deadman'], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
with open(pid_file) as handle:
    recorded_pid = handle.read().strip()
if recorded_pid:
    print('__FORNAX_LAUNCH__' + json.dumps({'pid': int(recorded_pid), 'log_path': __LOG__}))
else:
    print('__UNFINISHED__')
"#;

pub const STARTED_JOB_MARKER: &str = "__FORNAX_JOB_STARTED__";

pub fn build_started_job_check(job_id: &str) -> String {
    let pid_file = python_string_literal(&format!("{JOB_PIDS_DIR}/{job_id}"));
    format!("import os\nprint('{STARTED_JOB_MARKER}' if os.path.exists({pid_file}) else 'not started')\n")
}

pub fn build_launcher_script(plan: &LaunchPlan<'_>) -> String {
    let fail = fail_prefix(plan.job_id);
    let deadman = build_deadman_script(&DeadmanConfig::production(
        plan.log_path,
        plan.done_tag,
        &fail,
        plan.job_id,
        plan.deadman_sec,
    ));
    LAUNCHER_TEMPLATE
        .replace("__UNFINISHED__", UNFINISHED_LAUNCH_MARKER)
        .replace("__SCRIPT__", &python_string_literal(&build_job_shell_script(plan)))
        .replace("__PIDS_DIR__", &python_string_literal(JOB_PIDS_DIR))
        .replace("__JOB_ID__", &python_string_literal(plan.job_id))
        .replace("__HB__", &python_string_literal(HEARTBEAT_PATH))
        .replace("__DEADMAN__", &python_string_literal(&deadman))
        .replace("__LOG__", &python_string_literal(plan.log_path))
}

pub fn parse_launcher_pid(stdout: &str) -> Option<i64> {
    for line in stdout.lines().rev() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        let raw = stripped
            .split_once("__FORNAX_LAUNCH__")
            .map_or(stripped, |(_, rest)| rest.trim());
        if !raw.starts_with('{') {
            continue;
        }
        let Ok(payload) = serde_json::from_str::<serde_json::Value>(raw) else {
            continue;
        };
        if let Some(pid) = payload.get("pid").and_then(serde_json::Value::as_i64).filter(|pid| *pid > 0) {
            return Some(pid);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::{Duration, Instant};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fornax-deadman-{tag}-{}", crate::util::random_hex(4)));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn run_deadman(dir: &std::path::Path, limit_sec: u64, wait: Duration) -> bool {
        let log = dir.join("job.log");
        let heartbeat = dir.join("hb");
        let pids = dir.join("pids");
        let release_marker = dir.join("released");
        let config = DeadmanConfig {
            log_path: log.to_str().unwrap(),
            done_marker: "__FORNAX_DONE__:j1",
            fail_prefix: "__FORNAX_FAILED__:j1:",
            job_id: "j1",
            limit_sec,
            poll_sec: 0.05,
            heartbeat_path: heartbeat.to_str().unwrap(),
            pids_dir: pids.to_str().unwrap(),
            release_argv: vec!["touch".to_string(), release_marker.to_str().unwrap().to_string()],
        };
        let script = build_deadman_script(&config);
        let mut child = Command::new("python3").args(["-c", &script]).spawn().expect("python3 available");
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline {
            if release_marker.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let released = release_marker.exists();
        let _ = child.kill();
        let _ = child.wait();
        released
    }

    #[test]
    fn production_script_contains_unassign_and_default_limit() {
        assert_eq!(DEFAULT_DEADMAN_SEC, 2700);
        let plan = LaunchPlan {
            job_id: "job-abc",
            command: "python train.py",
            log_path: "/content/train.log",
            done_tag: "__FORNAX_DONE__:job-abc",
            deadman_sec: 2700,
        };
        let launcher = build_launcher_script(&plan);
        assert!(launcher.contains("runtime.unassign()"));
        assert!(launcher.contains("LIMIT = 2700"));
        assert!(launcher.contains(HEARTBEAT_PATH));
        assert!(!launcher.contains("fornax-t3-mcp"));
        let compiled = Command::new("python3")
            .args(["-c", "import ast,sys; ast.parse(sys.stdin.read())"])
            .stdin(std::process::Stdio::piped())
            .spawn();
        let mut child = compiled.expect("python3 available");
        use std::io::Write;
        child.stdin.take().unwrap().write_all(launcher.as_bytes()).unwrap();
        assert!(child.wait().unwrap().success(), "launcher must be valid python");
    }

    fn run_launcher(launcher: &str) -> String {
        let output = Command::new("python3").args(["-c", launcher]).output().expect("python3 available");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    }

    #[test]
    fn launching_the_same_job_id_twice_starts_the_command_once() {
        let dir = temp_dir("twice");
        let log = dir.join("job.log");
        let plan = LaunchPlan {
            job_id: "job-twice",
            command: "echo ran",
            log_path: log.to_str().unwrap(),
            done_tag: "__FORNAX_DONE__:job-twice",
            deadman_sec: 2700,
        };
        let launcher = build_launcher_script(&plan)
            .replace(JOB_PIDS_DIR, dir.join("pids").to_str().unwrap())
            .replace(HEARTBEAT_PATH, dir.join("hb").to_str().unwrap())
            .replace("Popen(['python3', '-c'", "Popen(['true', '-c'");
        let first = parse_launcher_pid(&run_launcher(&launcher));
        assert!(first.is_some());
        assert_eq!(parse_launcher_pid(&run_launcher(&launcher)), first);
        let deadline = Instant::now() + Duration::from_secs(10);
        let read_log = || std::fs::read_to_string(&log).unwrap_or_default();
        while !read_log().contains("__FORNAX_DONE__") && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(read_log().matches("__FORNAX_START__").count(), 1);

        std::fs::write(dir.join("pids").join("job-twice"), "").unwrap();
        let unfinished = run_launcher(&launcher);
        assert!(unfinished.contains(UNFINISHED_LAUNCH_MARKER));
        assert_eq!(parse_launcher_pid(&unfinished), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn deadman_never_releases_while_job_has_not_finished() {
        let dir = temp_dir("running");
        std::fs::write(dir.join("job.log"), "__FORNAX_START__:j1\nstep 1/100\n").unwrap();
        assert!(!run_deadman(&dir, 0, Duration::from_millis(800)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn deadman_keeps_vm_while_heartbeat_is_fresh() {
        let dir = temp_dir("fresh");
        std::fs::write(dir.join("job.log"), "__FORNAX_DONE__:j1\n").unwrap();
        std::fs::write(dir.join("hb"), "").unwrap();
        assert!(!run_deadman(&dir, 3600, Duration::from_millis(800)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn deadman_releases_after_job_exit_and_stale_heartbeat() {
        let dir = temp_dir("stale");
        std::fs::write(dir.join("job.log"), "__FORNAX_FAILED__:j1:1\n").unwrap();
        assert!(run_deadman(&dir, 0, Duration::from_secs(10)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn deadman_spares_other_live_jobs_on_the_same_vm() {
        let dir = temp_dir("other");
        std::fs::write(dir.join("job.log"), "__FORNAX_DONE__:j1\n").unwrap();
        std::fs::create_dir_all(dir.join("pids")).unwrap();
        let mut sleeper = Command::new("sleep").arg("30").spawn().unwrap();
        std::fs::write(dir.join("pids").join("other"), sleeper.id().to_string()).unwrap();
        assert!(!run_deadman(&dir, 0, Duration::from_millis(800)));
        let _ = sleeper.kill();
        let _ = sleeper.wait();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn launcher_pid_parsing() {
        assert_eq!(parse_launcher_pid("__FORNAX_LAUNCH__{\"pid\": 4321, \"log_path\": \"/x\"}"), Some(4321));
        assert_eq!(parse_launcher_pid("{\"pid\": 77}"), Some(77));
        assert_eq!(parse_launcher_pid("garbage"), None);
        assert_eq!(parse_launcher_pid("{\"pid\": -1}"), None);
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote("a'b"), "'a'\\''b'");
    }
}
