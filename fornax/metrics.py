"""Prometheus text exposition exporter (strictly grouped by metric family for Grafana/promtool)."""

from fornax.jobs import FornaxStore


def _esc(val: str) -> str:
    return (val or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _emit_family(lines: list[str], name: str, help_text: str, samples: list[str]) -> None:
    if not samples:
        return
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} gauge")
    lines.extend(samples)


def render_prometheus_metrics(store: FornaxStore) -> str:
    lines: list[str] = []
    usage = store.latest_usage()
    if usage:
        if usage.get("balance_cu") is not None:
            _emit_family(lines, "fornax_cu_balance", "Remaining Google Colab compute units.", [f"fornax_cu_balance {usage['balance_cu']}"])
        if usage.get("active_assignments") is not None:
            _emit_family(lines, "fornax_active_assignments", "Active Colab runtime assignments.", [f"fornax_active_assignments {usage['active_assignments']}"])
        rate_samples = [
            f'fornax_tier_rate_cu_per_hour{{accelerator="{_esc(tier)}"}} {rate}'
            for tier, rate in (usage.get("rates_cu_per_hour") or {}).items()
        ]
        _emit_family(lines, "fornax_tier_rate_cu_per_hour", "Hourly compute unit burn rate per accelerator.", rate_samples)

    sessions = store.list_sessions(active_only=True)
    _emit_family(lines, "fornax_active_sessions", "Number of currently active Colab sessions.", [f"fornax_active_sessions {len(sessions)}"])

    gpu_util, vram_used, vram_total, temp_c, power_w, cpu_pct, ram_used = [], [], [], [], [], [], []
    for s in sessions:
        labels = f'session="{_esc(s["name"])}",accelerator="{_esc(s.get("accelerator") or "CPU")}"'
        if s.get("gpu_util_pct") is not None:
            gpu_util.append(f"fornax_session_gpu_util_pct{{{labels}}} {s['gpu_util_pct']}")
        if s.get("vram_used_mb") is not None:
            vram_used.append(f"fornax_session_vram_used_mb{{{labels}}} {s['vram_used_mb']}")
        if s.get("vram_total_mb") is not None:
            vram_total.append(f"fornax_session_vram_total_mb{{{labels}}} {s['vram_total_mb']}")
        if s.get("temp_c") is not None:
            temp_c.append(f"fornax_session_temp_c{{{labels}}} {s['temp_c']}")
        if s.get("power_w") is not None:
            power_w.append(f"fornax_session_power_w{{{labels}}} {s['power_w']}")
        if s.get("cpu_pct") is not None:
            cpu_pct.append(f"fornax_session_cpu_pct{{{labels}}} {s['cpu_pct']}")
        if s.get("ram_used_mb") is not None:
            ram_used.append(f"fornax_session_ram_used_mb{{{labels}}} {s['ram_used_mb']}")

    _emit_family(lines, "fornax_session_gpu_util_pct", "GPU utilization percentage per session.", gpu_util)
    _emit_family(lines, "fornax_session_vram_used_mb", "GPU VRAM used in MiB per session.", vram_used)
    _emit_family(lines, "fornax_session_vram_total_mb", "GPU VRAM total in MiB per session.", vram_total)
    _emit_family(lines, "fornax_session_temp_c", "GPU temperature in Celsius per session.", temp_c)
    _emit_family(lines, "fornax_session_power_w", "GPU power draw in Watts per session.", power_w)
    _emit_family(lines, "fornax_session_cpu_pct", "CPU load percentage per session.", cpu_pct)
    _emit_family(lines, "fornax_session_ram_used_mb", "System RAM used in MiB per session.", ram_used)

    jobs = store.list_jobs()[:30]
    prog_s, loss_s, step_s = [], [], []
    for j in jobs:
        labels = f'job_id="{_esc(j["job_id"])}",session="{_esc(j["session_name"])}"'
        if j.get("progress_pct") is not None:
            prog_s.append(f"fornax_job_progress_pct{{{labels}}} {j['progress_pct']}")
        if j.get("loss") is not None:
            loss_s.append(f"fornax_job_loss{{{labels}}} {j['loss']}")
        if j.get("step") is not None:
            step_s.append(f"fornax_job_step{{{labels}}} {j['step']}")
    _emit_family(lines, "fornax_job_progress_pct", "Training or job completion percentage.", prog_s)
    _emit_family(lines, "fornax_job_loss", "Latest observed training loss.", loss_s)
    _emit_family(lines, "fornax_job_step", "Latest observed training step.", step_s)

    cap = store.capacity_summary(hours=168)
    ratio_s, wait_s = [], []
    for tier in cap["tiers"]:
        lbl = f'accelerator="{_esc(tier["accelerator"])}"'
        ratio_s.append(f"fornax_capacity_success_ratio{{{lbl}}} {tier['success_ratio']}")
        if tier.get("avg_wait_sec") is not None:
            wait_s.append(f"fornax_capacity_avg_wait_seconds{{{lbl}}} {tier['avg_wait_sec']}")
    _emit_family(lines, "fornax_capacity_success_ratio", "Allocation success ratio per accelerator tier (7d).", ratio_s)
    _emit_family(lines, "fornax_capacity_avg_wait_seconds", "Average wait seconds to allocate tier (7d).", wait_s)

    return "\n".join(lines) + "\n"
