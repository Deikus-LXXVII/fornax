"""Remote Colab VM hardware probe and training progress parser."""

import json
import re

STEP_FRAC_RE = re.compile(r"(?:step|iter|iteration|batch)\s*[:=#]?\s*(\d+)\s*/\s*(\d+)", re.I)
EPOCH_FRAC_RE = re.compile(r"epoch\s*[:=#]?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", re.I)
PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
LOSS_RE = re.compile(r"(?<![a-z_])(?:train_)?loss['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.I)
EVAL_LOSS_RE = re.compile(r"(?<![a-z_])(?:eval|val)_loss['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.I)
LR_RE = re.compile(r"(?<![a-z_])(?:learning_rate|lr)['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.I)
OOM_RE = re.compile(r"(cuda out of memory|outofmemoryerror|torch\.cuda\.outofmemoryerror)", re.I)
NAN_RE = re.compile(r"(loss['\"]?\s*[:=]\s*nan\b|\bgrad_norm['\"]?\s*[:=]\s*nan\b|nan detected)", re.I)
FAILED_MARKER_RE = re.compile(r"__FORNAX_FAILED__(?::([A-Za-z0-9_-]+))?:(\d+)")
DONE_MARKERS = ('"all_done"', "ALL_DONE", "TRAINING_COMPLETE", "__FORNAX_DONE__")


def build_vm_probe_script(jobs: list[dict] | None = None) -> str:
    """Return a bounded Python snippet executed inside a Colab VM to gather GPU/CPU stats and per-job probes."""
    job_specs = [
        {
            "job_id": str(j.get("job_id") or ""),
            "launcher_pid": j.get("launcher_pid"),
            "progress_path": str(j.get("progress_path") or ""),
            "log_path": str(j.get("log_path") or ""),
            "proc_pattern": str(j.get("proc_pattern") or ""),
        }
        for j in (jobs or [])
    ]
    cfg = json.dumps({"jobs": job_specs})
    return (
        "import json, os, re, shutil, subprocess, time\n"
        "from pathlib import Path\n"
        f"cfg = json.loads({cfg!r})\n"
        "out = {\n"
        "  'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),\n"
        "  'gpus': [], 'cpu_pct': None, 'ram_used_mb': None, 'ram_total_mb': None,\n"
        "  'disk_free_gb': None, 'top_procs': [], 'jobs': {}\n"
        "}\n"
        "try:\n"
        "  q = 'nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits'\n"
        "  raw = subprocess.check_output(q, shell=True, text=True, stderr=subprocess.DEVNULL, timeout=10)\n"
        "  for ln in raw.splitlines():\n"
        "    parts = [p.strip() for p in ln.split(',')]\n"
        "    if len(parts) >= 6:\n"
        "      def f(v):\n"
        "        try: return float(v)\n"
        "        except Exception: return None\n"
        "      out['gpus'].append({'name': parts[0], 'util_pct': f(parts[1]), 'vram_used_mb': f(parts[2]), 'vram_total_mb': f(parts[3]), 'temp_c': f(parts[4]), 'power_w': f(parts[5])})\n"
        "except Exception:\n"
        "  pass\n"
        "try:\n"
        "  mem = {}\n"
        "  for ln in Path('/proc/meminfo').read_text().splitlines():\n"
        "    k, v = ln.split(':', 1)\n"
        "    mem[k] = int(v.strip().split()[0])\n"
        "  tot = mem.get('MemTotal', 0)\n"
        "  avail = mem.get('MemAvailable', mem.get('MemFree', 0))\n"
        "  if tot:\n"
        "    out['ram_total_mb'] = round(tot / 1024.0, 1)\n"
        "    out['ram_used_mb'] = round((tot - avail) / 1024.0, 1)\n"
        "except Exception:\n"
        "  pass\n"
        "try:\n"
        "  out['cpu_pct'] = round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1), 1)\n"
        "  out['disk_free_gb'] = round(shutil.disk_usage('/content').free / (1024**3), 2)\n"
        "except Exception:\n"
        "  pass\n"
        "ps_entries = []\n"
        "ps_ok = False\n"
        "my_pid = os.getpid()\n"
        "try:\n"
        "  try:\n"
        "    ps_out = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,stat=,pcpu=,pmem=,etime=,args=', '--sort=-pcpu'], text=True, stderr=subprocess.DEVNULL, errors='replace', timeout=10)\n"
        "  except subprocess.CalledProcessError:\n"
        "    ps_out = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,stat=,pcpu=,pmem=,etime=,args='], text=True, stderr=subprocess.DEVNULL, errors='replace', timeout=10)\n"
        "  for ln in ps_out.splitlines():\n"
        "    stripped = ln.strip()\n"
        "    if not stripped or '__FORNAX_PROBE__' in stripped:\n"
        "      continue\n"
        "    parts = stripped.split(None, 6)\n"
        "    if len(parts) < 7:\n"
        "      continue\n"
        "    try:\n"
        "      pid, pgid = int(parts[0]), int(parts[1])\n"
        "    except ValueError:\n"
        "      continue\n"
        "    if pid == my_pid:\n"
        "      continue\n"
        "    stat, pcpu, pmem, etime, args = parts[2], parts[3], parts[4], parts[5], parts[6]\n"
        "    if 'pid=,pgid=,stat=' in args:\n"
        "      continue\n"
        "    ps_entries.append((pid, pgid, stat, args))\n"
        "    if len(out['top_procs']) < 8 and any(tok in args for tok in ('python', 'torch', 'vllm', 'rclone', 'llama', 'accelerate')):\n"
        "      out['top_procs'].append(f'{pid} {pcpu} {pmem} {etime} {args}'[:180])\n"
        "  ps_ok = bool(ps_entries)\n"
        "except Exception:\n"
        "  pass\n"
        "def match_pattern(pat, entries):\n"
        "  try:\n"
        "    rx = re.compile(pat, re.I)\n"
        "  except re.error:\n"
        "    rx = None\n"
        "  pat_l = pat.lower()\n"
        "  for pid, pgid, stat, args in entries:\n"
        "    if stat.startswith('Z'):\n"
        "      continue\n"
        "    if any(k in args for k in ('ipykernel', 'colab_kernel', 'jupyter-notebook', 'jupyter-server')):\n"
        "      continue\n"
        "    sample = args[:512]\n"
        "    if pat_l in sample.lower():\n"
        "      return True\n"
        "    if rx is not None:\n"
        "      m = rx.search(sample)\n"
        "      if m is not None and m.start() != m.end():\n"
        "        return True\n"
        "  return False\n"
        "def read_tail(path_str):\n"
        "  if not path_str or not Path(path_str).is_file():\n"
        "    return []\n"
        "  try:\n"
        "    with open(path_str, 'rb') as h:\n"
        "      h.seek(0, 2)\n"
        "      sz = h.tell()\n"
        "      h.seek(max(0, sz - 16384))\n"
        "      tail = h.read().decode('utf-8', errors='replace').splitlines()\n"
        "    return [ln[:400] for ln in tail[-40:] if ln.strip()]\n"
        "  except Exception:\n"
        "    return []\n"
        "for j in cfg['jobs']:\n"
        "  jid = j['job_id']\n"
        "  pat = j['proc_pattern']\n"
        "  lpid = j.get('launcher_pid')\n"
        "  if not ps_ok:\n"
        "    wrapper_alive, pattern_alive, alive = None, None, None\n"
        "  else:\n"
        "    wrapper_alive = any((pid == lpid or pgid == lpid) and not stat.startswith('Z') for pid, pgid, stat, _ in ps_entries) if lpid else None\n"
        "    pattern_alive = match_pattern(pat, ps_entries) if pat else None\n"
        "    if wrapper_alive is True or pattern_alive is True:\n"
        "      alive = True\n"
        "    elif wrapper_alive is False or pattern_alive is False:\n"
        "      alive = False\n"
        "    else:\n"
        "      alive = None\n"
        "  out['jobs'][jid] = {'proc_alive': alive, 'wrapper_alive': wrapper_alive, 'pattern_alive': pattern_alive, 'progress_tail': read_tail(j['progress_path']), 'log_tail': read_tail(j['log_path'])}\n"
        "print('__FORNAX_PROBE__' + json.dumps(out, ensure_ascii=False))\n"
    )


def parse_vm_probe_output(stdout: str) -> dict | None:
    for line in reversed((stdout or "").splitlines()):
        if "__FORNAX_PROBE__" in line:
            raw = line.split("__FORNAX_PROBE__", 1)[1].strip()
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                return None
    return None


def _slice_after_start_marker(lines: list[str], job_id: str) -> list[str]:
    if not job_id or not lines:
        return lines
    start_tag = f"__FORNAX_START__:{job_id}"
    for idx in range(len(lines) - 1, -1, -1):
        if start_tag in lines[idx]:
            return lines[idx + 1 :]
    return lines


def parse_training_progress(
    progress_lines: list[str],
    log_lines: list[str],
    done_marker: str = "",
    job_id: str = "",
) -> dict:
    """Extract step, total_steps, progress_pct, epoch, loss, eval_loss, lr, eta_sec, completion, and alerts."""
    scoped_logs = _slice_after_start_marker(list(log_lines), job_id)
    step = None
    total_steps = None
    progress_pct = None
    epoch = None
    total_epochs = None
    loss = None
    eval_loss = None
    lr = None
    eta_sec = None
    status_hint = None

    for line in reversed(progress_lines):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if step is None and obj.get("step") is not None:
            step = _to_int(obj.get("step"))
        if total_steps is None and obj.get("total_steps") is not None:
            total_steps = _to_int(obj.get("total_steps"))
        if progress_pct is None and obj.get("progress_pct") is not None:
            progress_pct = _to_float(obj.get("progress_pct"))
        if epoch is None and obj.get("epoch") is not None:
            epoch = _to_float(obj.get("epoch"))
        if total_epochs is None and obj.get("total_epochs") is not None:
            total_epochs = _to_float(obj.get("total_epochs"))
        if loss is None and (obj.get("loss") is not None or obj.get("train_loss") is not None):
            loss = _to_float(obj.get("loss") if obj.get("loss") is not None else obj.get("train_loss"))
        if eval_loss is None and obj.get("eval_loss") is not None:
            eval_loss = _to_float(obj.get("eval_loss"))
        if lr is None and (obj.get("lr") is not None or obj.get("learning_rate") is not None):
            lr = _to_float(obj.get("lr") if obj.get("lr") is not None else obj.get("learning_rate"))
        if eta_sec is None and obj.get("eta_sec") is not None:
            eta_sec = _to_float(obj.get("eta_sec"))
        if status_hint is None and obj.get("status"):
            status_hint = str(obj["status"])
        if step is not None and loss is not None:
            break

    combined_lines = list(progress_lines) + scoped_logs
    for line in reversed(combined_lines):
        if step is None or total_steps is None:
            m = STEP_FRAC_RE.search(line)
            if m:
                step, total_steps = int(m.group(1)), int(m.group(2))
        if epoch is None:
            m = EPOCH_FRAC_RE.search(line)
            if m:
                epoch, total_epochs = float(m.group(1)), float(m.group(2))
        if eval_loss is None:
            m = EVAL_LOSS_RE.search(line)
            if m:
                eval_loss = float(m.group(1))
        if loss is None:
            m = LOSS_RE.search(line)
            if m:
                loss = float(m.group(1))
        if lr is None:
            m = LR_RE.search(line)
            if m:
                lr = float(m.group(1))
        if progress_pct is None and step is None:
            m = PCT_RE.search(line)
            if m:
                val = float(m.group(1))
                if 0.0 <= val <= 100.0:
                    progress_pct = val

    if progress_pct is None and step is not None and total_steps and total_steps > 0:
        progress_pct = round(min(100.0, 100.0 * step / total_steps), 2)
    elif progress_pct is None and epoch is not None and total_epochs and total_epochs > 0:
        progress_pct = round(min(100.0, 100.0 * epoch / total_epochs), 2)

    tail_text = "\n".join(combined_lines[-25:])
    markers = (done_marker,) if done_marker else DONE_MARKERS
    done = bool(status_hint in ("done", "completed", "finished") or any(m and m in tail_text for m in markers))

    failed = False
    exit_code = None
    fail_match = FAILED_MARKER_RE.search(tail_text)
    if fail_match:
        found_jid, rc_str = fail_match.group(1), fail_match.group(2)
        if not job_id or not found_jid or found_jid == job_id:
            failed = True
            exit_code = int(rc_str)

    alerts: list[str] = []
    if OOM_RE.search(tail_text):
        alerts.append("cuda_oom")
    if NAN_RE.search(tail_text):
        alerts.append("nan_loss")
    if failed:
        alerts.append(f"exit_code_{exit_code}")

    return {
        "step": step,
        "total_steps": total_steps,
        "progress_pct": progress_pct,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "loss": loss,
        "eval_loss": eval_loss,
        "lr": lr,
        "eta_sec": eta_sec,
        "done": done and not failed,
        "failed": failed,
        "exit_code": exit_code,
        "alerts": alerts,
        "last_line": combined_lines[-1][:240] if combined_lines else "",
    }


def _to_int(val) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _to_float(val) -> float | None:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
