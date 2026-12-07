import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from fornax.colab_client import (
    CommandResult,
    parse_sessions_output,
    parse_usage_output,
    scrub_colab_output,
)
from fornax.daemon import PollLoop, make_handler
from fornax.jobs import FornaxStore, launch_detached_job, poll_cluster_once
from fornax.mcp_server import handle_request
from fornax.metrics import render_prometheus_metrics
from fornax.telemetry import parse_training_progress, parse_vm_probe_output
from fornax.updater import parse_version
from fornax.waiter import wait_for_runtime


class FakeColabClient:
    def __init__(self, create_seq=None, sessions=None, probe_payload=None, sessions_ok=True, stop_ok=True):
        self.create_seq = list(create_seq or [])
        self.sessions = list(sessions or [])
        self.probe_payload = probe_payload or {}
        self.sessions_ok = sessions_ok
        self.stop_ok = stop_ok
        self.stopped: list[str] = []

    def usage(self, timeout: int = 30) -> dict:
        return {
            "ok": True,
            "balance_cu": 1234.5,
            "active_assignments": len(self.sessions),
            "usage_rate_cu_per_hour": 9.59,
            "rates_cu_per_hour": {"G4": 10.05, "A100": 6.73, "L4": 1.7},
            "raw": "",
        }

    def list_sessions(self, timeout: int = 30) -> dict:
        if not self.sessions_ok:
            return {"ok": False, "error": "network error", "count": 0, "sessions": []}
        return {"ok": True, "count": len(self.sessions), "sessions": list(self.sessions)}

    def create_session(self, name: str, accelerator: str = "T4", high_mem: bool = False, timeout: int = 120) -> dict:
        if self.create_seq:
            return self.create_seq.pop(0)
        return {
            "ok": True,
            "returncode": 0,
            "session": name,
            "accelerator": accelerator,
            "capacity_limited": False,
            "quota_exceeded": False,
            "auth_required": False,
            "timed_out": False,
            "output": "ok",
        }

    def stop_session(self, name: str, timeout: int = 60) -> dict:
        if not self.stop_ok:
            return {"ok": False, "session": name, "output": "transient stop error"}
        self.stopped.append(name)
        self.sessions = [s for s in self.sessions if s["name"] != name]
        return {"ok": True, "session": name, "output": "stopped"}

    def exec_python(self, session: str, code: str, timeout: int = 45) -> CommandResult:
        if "__FORNAX_PROBE__" in code:
            return CommandResult(0, "__FORNAX_PROBE__" + json.dumps(self.probe_payload), "")
        return CommandResult(0, json.dumps({"pid": 4321, "log_path": "/content/train.log"}), "")


class FornaxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = FornaxStore(Path(self.tmp.name) / "state.sqlite")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_token_scrubbing_and_cli_parsers(self):
        dirty = (
            "[colab] A new version is out\n"
            'X-Colab-Runtime-Proxy-Token: proxy_secret_val_999\n'
            'token="quoted_secret_12345" {"access_token": "ya29.abcdefghijklmnopqrstuv"}\n'
            "HF_TOKEN=hf_1234567890abcdefghij123456 Bearer supersecretvalue12345"
        )
        clean = scrub_colab_output(dirty)
        for leak in ("proxy_secret_val_999", "quoted_secret_12345", "ya29.abcdefghijklmnopqrstuv", "hf_1234567890", "supersecretvalue12345", "A new version"):
            self.assertNotIn(leak, clean)

        usage = parse_usage_output("Remaining balance: 1,896.26 compute units\nUsage rate: 9.59/hr\nActive assignments: 1\nG4  10.05 u/h")
        self.assertEqual(usage["balance_cu"], 1896.26)
        self.assertEqual(usage["usage_rate_cu_per_hour"], 9.59)
        self.assertEqual(usage["active_assignments"], 1)
        self.assertEqual(usage["rates_cu_per_hour"]["G4"], 10.05)

        sessions = parse_sessions_output("[WARN] ignore me\n[train-1] GPU A100 running\n| old-1 | T4 | stopped |")
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]["name"], "train-1")
        self.assertEqual(sessions[1]["status"], "stopped")

    def test_gpu_waiter_fallback_and_fail_fast(self):
        client = FakeColabClient(
            create_seq=[
                {"ok": False, "returncode": 1, "session": "s1", "accelerator": "G4", "capacity_limited": True, "quota_exceeded": False, "auth_required": False, "timed_out": False, "output": "HTTP 503 Service Unavailable"},
                {"ok": True, "returncode": 0, "session": "s1", "accelerator": "A100", "capacity_limited": False, "quota_exceeded": False, "auth_required": False, "timed_out": False, "output": "ready"},
            ]
        )
        res = wait_for_runtime(client, self.store, "s1", ["G4", "A100"], max_wait_sec=60, poll_interval_sec=5, sleep_fn=lambda _: None)
        self.assertTrue(res["allocated"])
        self.assertEqual(res["accelerator"], "A100")

        bad_client = FakeColabClient(
            create_seq=[
                {"ok": False, "returncode": 127, "session": "s2", "accelerator": "T4", "capacity_limited": False, "quota_exceeded": False, "auth_required": False, "timed_out": False, "output": "colab binary not found"},
            ]
        )
        fail = wait_for_runtime(bad_client, self.store, "s2", ["T4"], max_wait_sec=300, poll_interval_sec=5, sleep_fn=lambda _: None)
        self.assertFalse(fail["allocated"])
        self.assertEqual(len(fail["attempts"]), 1)
        cap = self.store.capacity_summary(hours=24)
        self.assertNotIn("T4", {t["accelerator"] for t in cap["tiers"]})

    def test_multi_job_probe_transient_list_failure_and_crash_auto_stop(self):
        prog_eval = parse_training_progress([], ["{'eval_loss': 0.52}"])
        self.assertIsNone(prog_eval["loss"])
        self.assertEqual(prog_eval["eval_loss"], 0.52)

        stale_log = ["__FORNAX_DONE__:job-old", "__FORNAX_START__:job-new", "step 5/100 loss=1.5"]
        prog_scoped = parse_training_progress([], stale_log, done_marker="__FORNAX_DONE__:job-new", job_id="job-new")
        self.assertFalse(prog_scoped["done"])
        self.assertEqual(prog_scoped["step"], 5)

        client = FakeColabClient(
            sessions=[{"name": "train-1", "accelerator": "A100", "status": "running", "details": "GPU A100"}],
        )
        j_a = launch_detached_job(client, self.store, "train-1", "job-a", "HF_TOKEN=hf_1234567890abcdefghij123456 python a.py", auto_stop=True)["job"]
        j_b = launch_detached_job(client, self.store, "train-1", "job-b", "python b.py", auto_stop=True)["job"]
        self.assertNotIn("hf_1234567890", j_a["command"])

        client.sessions_ok = False
        poll_cluster_once(client, self.store)
        self.assertEqual(self.store.get_job(j_a["job_id"])["status"], "running")

        client.sessions_ok = True
        client.probe_payload = {
            "ts": "2026-01-01T00:00:00Z",
            "gpus": [{"name": "NVIDIA A100", "util_pct": 92.0, "vram_used_mb": 32000.0, "vram_total_mb": 40960.0, "temp_c": 65.0, "power_w": 220.0}],
            "jobs": {
                j_a["job_id"]: {"proc_alive": False, "progress_tail": [], "log_tail": [f"__FORNAX_START__:{j_a['job_id']}", f"__FORNAX_DONE__:{j_a['job_id']}"]},
                j_b["job_id"]: {"proc_alive": True, "progress_tail": [], "log_tail": [f"__FORNAX_START__:{j_b['job_id']}", "step 10/100 loss=2.1"]},
            },
        }
        poll_cluster_once(client, self.store)
        self.assertEqual(self.store.get_job(j_a["job_id"])["status"], "completed")
        self.assertEqual(self.store.get_job(j_b["job_id"])["status"], "running")
        self.assertEqual(client.stopped, [])

        client.stop_ok = False
        client.probe_payload["jobs"][j_b["job_id"]] = {
            "proc_alive": False,
            "progress_tail": [],
            "log_tail": [f"__FORNAX_START__:{j_b['job_id']}", f"__FORNAX_FAILED__:{j_b['job_id']}:137"],
        }
        poll_cluster_once(client, self.store)
        self.assertEqual(self.store.get_job(j_b["job_id"])["status"], "failed")
        self.assertEqual(client.stopped, [])

        client.stop_ok = True
        res_retry = poll_cluster_once(client, self.store)
        self.assertEqual(res_retry["auto_stopped"], ["train-1"])

        prom = render_prometheus_metrics(self.store)
        self.assertIn("fornax_cu_balance 1234.5", prom)
        self.assertIn("# TYPE fornax_job_step gauge", prom)

        poller = PollLoop(client, self.store, interval_sec=60)
        handler = make_handler(self.store, poller, 0.0, auth_token="dash-tok")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                health_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                self.assertNotIn("poller", health_data)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/overview", timeout=5)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()
            req = urllib.request.Request(f"{base}/api/overview", headers={"Authorization": "Bearer dash-tok"})
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_mcp_protocol_and_updater(self):
        self.assertEqual(parse_version("v0.2.1"), (0, 2, 1))
        self.assertIsNone(parse_version("v0.2.1-bad"))
        self.assertEqual(handle_request([])["error"]["code"], -32600)
        init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["serverInfo"]["name"], "fornax")
        listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(len(listed["result"]["tools"]), 8)


if __name__ == "__main__":
    unittest.main()
