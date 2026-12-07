# Changelog

## 0.1.0

- Initial public MIT release of **Fornax**.
- Token-scrubbing wrapper around `colab` CLI (`usage`, `sessions`, `new`, `stop`, `exec`).
- Ordered GPU/TPU availability waiter (`fornax wait`) and SQLite capacity/busyness analyzer (`fornax capacity`).
- Remote VM telemetry probe (`nvidia-smi`, CPU, RAM, disk, ML processes) and training progress parser (`progress.jsonl`, HF/PyTorch/tqdm logs, CUDA OOM & NaN detection).
- Detached job launcher with optional auto-stop on completion/failure.
- Background HTTP/SSE/Prometheus daemon (`fornax-daemon`), Grafana dashboard template, 8-tool MCP server (`fornax-mcp`), and GitHub Releases updater.
