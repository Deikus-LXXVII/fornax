# Changelog

## 0.2.1

- Fix premature VM auto-stop caused by literal substring matching on `proc_pattern` and single-poll misses:
  - Track the launched wrapper process PID/PGID (`launcher_pid`) automatically as the authoritative liveness signal (works during setup phases like `rclone`/`pip` and when `proc_pattern` is omitted).
  - Match `proc_pattern` as a regular expression (`re.search(..., re.I)`, validated pre-flight) instead of literal substring (`pat in ln`), and stop defaulting empty `proc_pattern` to the job slug.
  - Require 2 consecutive missed probes after a 90 s startup grace window before declaring an unmarked process dead; treat `ps` failures as unknown (`None`) instead of dead (`False`).
  - Keep immediate `auto_stop` on explicit `__FORNAX_DONE__` and `__FORNAX_FAILED__` markers.

## 0.2.0

- Add pre-flight capability registry and strict validator (`fornax/capabilities.py`): blocks nonexistent accelerators, invalid flag combinations (such as `--high-mem` on single-shape tiers `G4`, `H100`, `L4`, `v5e1`, `v6e1`), unknown MCP parameters (`additionalProperties: false`), invalid session names, and calls against nonexistent active sessions.
- Dynamically probe installed `colab new --help` to match the local CLI's actual supported accelerators and flags.
- Classify HTTP 400 responses separately as `invalid_request` so bad parameters are never misdiagnosed as temporary GPU congestion or account unavailability.
- Add `fornax_capabilities` MCP tool (9 tools total), `fornax capabilities` CLI subcommand, and `GET /api/capabilities` daemon endpoint.

## 0.1.0

- Initial public MIT release of **Fornax**.
- Token-scrubbing wrapper around `colab` CLI (`usage`, `sessions`, `new`, `stop`, `exec`).
- Ordered GPU/TPU availability waiter (`fornax wait`) and SQLite capacity/busyness analyzer (`fornax capacity`).
- Remote VM telemetry probe (`nvidia-smi`, CPU, RAM, disk, ML processes) and training progress parser (`progress.jsonl`, HF/PyTorch/tqdm logs, CUDA OOM & NaN detection).
- Detached job launcher with optional auto-stop on completion/failure.
- Background HTTP/SSE/Prometheus daemon (`fornax-daemon`), Grafana dashboard template, 8-tool MCP server (`fornax-mcp`), and GitHub Releases updater.
