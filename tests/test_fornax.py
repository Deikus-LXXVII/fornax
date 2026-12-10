import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from fornax.capabilities import (
    CapabilityValidationError,
    default_cli_capabilities,
    parse_colab_new_help,
    validate_runtime_request,
)
from fornax.colab_client import (
    ColabClient,
    CommandResult,
    parse_sessions_output,
    parse_usage_output,
    scrub_colab_output,
)
from fornax.daemon import PollLoop, make_handler
from fornax.jobs import FornaxStore, launch_detached_job, poll_cluster_once
from fornax.mcp_server import handle_request
from fornax.metrics import render_prometheus_metrics
from fornax.telemetry import build_vm_probe_script, parse_training_progress, parse_vm_probe_output
from fornax.updater import parse_version
from fornax.waiter import wait_for_runtime


class FakeColabClient:
    def __init__(self, create_seq=None, sessions=None, probe_payload=None, sessions_ok=True, stop_ok=True, cli_caps=None):
        self.create_seq = list(create_seq or [])
        self.sessions = list(sessions or [])
        self.probe_payload = probe_payload or {}
        self.sessions_ok = sessions_ok
        self.stop_ok = stop_ok
        self.stopped: list[str] = []
        self.create_calls: list[tuple[str, str, bool]] = []
        self._cli_caps = cli_caps or default_cli_capabilities("fake-colab")

    def capabilities(self):
        return self._cli_caps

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
        self.create_calls.append((name, accelerator, high_mem))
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
            req_caps = urllib.request.Request(f"{base}/api/capabilities", headers={"Authorization": "Bearer dash-tok"})
            with urllib.request.urlopen(req_caps, timeout=5) as r:
                caps_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                self.assertIn("G4", caps_data["single_shape_tiers"])
                self.assertIn("A100", caps_data["high_mem_supported_tiers"])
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
        tools = listed["result"]["tools"]
        self.assertEqual(len(tools), 9)
        for tool in tools:
            self.assertFalse(tool["inputSchema"].get("additionalProperties", True), tool["name"])

    def test_capability_guard_blocks_invalid_flags_resources_and_params(self):
        client = FakeColabClient(
            sessions=[{"name": "live-a100", "accelerator": "A100", "status": "running", "details": "GPU A100"}]
        )

        resp_g4_hm = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "fornax_wait_gpu",
                    "arguments": {"session": "train-g4", "tiers": ["G4"], "high_mem": True},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_g4_hm["result"]["isError"])
        err_g4 = json.loads(resp_g4_hm["result"]["content"][0]["text"])
        self.assertEqual(err_g4["code"], "unsupported_flag_for_accelerator")
        self.assertEqual(err_g4["invalid_field"], "high_mem")
        self.assertEqual(client.create_calls, [])

        with self.assertRaises(CapabilityValidationError) as ctx_mixed:
            validate_runtime_request(["G4", "A100"], high_mem=True)
        self.assertEqual(ctx_mixed.exception.code, "unsupported_flag_for_accelerator")

        self.assertEqual(validate_runtime_request(["a100", "T4", "cpu"], high_mem=True), ["A100", "T4", "CPU"])

        resp_unknown_gpu = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "fornax_wait_gpu",
                    "arguments": {"session": "train-x", "tiers": ["RTX5090"]},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_unknown_gpu["result"]["isError"])
        self.assertEqual(json.loads(resp_unknown_gpu["result"]["content"][0]["text"])["code"], "unknown_accelerator")
        self.assertEqual(client.create_calls, [])

        resp_extra_param = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "fornax_wait_gpu",
                    "arguments": {"session": "train-g4", "tiers": ["G4"], "gpu_count": 2},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_extra_param["result"]["isError"])
        err_extra = json.loads(resp_extra_param["result"]["content"][0]["text"])
        self.assertEqual(err_extra["code"], "unknown_parameter")
        self.assertEqual(err_extra["invalid_field"], "gpu_count")

        resp_bad_type = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "fornax_capacity",
                    "arguments": {"hours": True},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_bad_type["result"]["isError"])
        self.assertEqual(json.loads(resp_bad_type["result"]["content"][0]["text"])["code"], "invalid_parameter_type")

        resp_bad_session = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "fornax_wait_gpu",
                    "arguments": {"session": "--evil", "tiers": ["G4"]},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_bad_session["result"]["isError"])
        self.assertEqual(json.loads(resp_bad_session["result"]["content"][0]["text"])["code"], "invalid_parameter_value")

        resp_no_sess = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "fornax_launch_job",
                    "arguments": {"session": "ghost-vm", "name": "j1", "command": "echo hi"},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_no_sess["result"]["isError"])
        err_no_sess = json.loads(resp_no_sess["result"]["content"][0]["text"])
        self.assertEqual(err_no_sess["code"], "session_not_found")
        self.assertEqual(err_no_sess["allowed"], ["live-a100"])

        resp_stop_flag = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": {
                    "name": "fornax_stop_session",
                    "arguments": {"session": "--evil"},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertTrue(resp_stop_flag["result"]["isError"])
        self.assertEqual(json.loads(resp_stop_flag["result"]["content"][0]["text"])["code"], "invalid_parameter_value")

        client.sessions = []
        resp_stop_direct = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 17,
                "method": "tools/call",
                "params": {
                    "name": "fornax_stop_session",
                    "arguments": {"session": "my session"},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertFalse(resp_stop_direct["result"].get("isError", False))
        self.assertEqual(client.stopped, ["my session"])

        odd_client = FakeColabClient(
            sessions=[
                {"name": "my session", "accelerator": "G4", "status": "running", "details": "GPU G4"},
                {"name": "_tmp", "accelerator": "L4", "status": "running", "details": "GPU L4"},
            ]
        )
        poll_odd = poll_cluster_once(odd_client, self.store)
        self.assertEqual(poll_odd["active_sessions"], 2)

        box_sessions = parse_sessions_output("│ train-box │ G4 │ running │")
        self.assertEqual(len(box_sessions), 1)
        self.assertEqual(box_sessions[0]["name"], "train-box")
        self.assertEqual(box_sessions[0]["accelerator"], "G4")

        resp_float_null = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 171,
                "method": "tools/call",
                "params": {
                    "name": "fornax_job_status",
                    "arguments": {"job_id": None, "refresh": False},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertFalse(resp_float_null["result"].get("isError", False))

        resp_float_int = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 172,
                "method": "tools/call",
                "params": {
                    "name": "fornax_capacity",
                    "arguments": {"hours": 24.0},
                },
            },
            client=client,
            store=self.store,
        )
        self.assertFalse(resp_float_int["result"].get("isError", False))

        old_cli_help = """
        Usage: colab new [OPTIONS]
        │ --session -s <str> Session name │
        │ --gpu <str> GPU accelerator variant. Supported: T4, L4, A100. If omitted (along with --tpu), CPU. │
        │ --tpu <str> TPU accelerator variant. Supported: V5E1. │
        │ --high-mem <bool> High RAM │
        """
        old_caps = parse_colab_new_help(old_cli_help, colab_bin="/fake/colab")
        self.assertTrue(old_caps.probed)
        self.assertNotIn("G4", old_caps.supported_accelerators)
        self.assertIn("v5e1", old_caps.supported_accelerators)
        with self.assertRaises(CapabilityValidationError) as ctx_old:
            validate_runtime_request(["G4"], cli_caps=old_caps)
        self.assertEqual(ctx_old.exception.code, "unknown_accelerator")

        future_cli_help = """
        Usage: colab new [OPTIONS]
        │ --gpu <str> Supported: T4, G4, B200. │
        │ --high-mem <bool> High RAM │
        """
        future_caps = parse_colab_new_help(future_cli_help, colab_bin="/fake/colab")
        self.assertEqual(validate_runtime_request(["b200"], cli_caps=future_caps), ["B200"])
        future_client = FakeColabClient(cli_caps=future_caps)
        future_tools = handle_request({"jsonrpc": "2.0", "id": 173, "method": "tools/list"}, client=future_client)["result"]["tools"]
        wait_tool = next(t for t in future_tools if t["name"] == "fornax_wait_gpu")
        self.assertIn("B200", wait_tool["inputSchema"]["properties"]["tiers"]["items"]["enum"])

        bad_400_client = FakeColabClient(
            create_seq=[
                {
                    "ok": False,
                    "returncode": 1,
                    "session": "s400",
                    "accelerator": "H100",
                    "capacity_limited": False,
                    "invalid_request": True,
                    "quota_exceeded": False,
                    "auth_required": False,
                    "timed_out": False,
                    "output": "HTTP 400 Bad Request",
                }
            ]
        )
        res_400 = wait_for_runtime(bad_400_client, self.store, "s400", ["H100"], max_wait_sec=60, poll_interval_sec=5, sleep_fn=lambda _: None)
        self.assertFalse(res_400["allocated"])
        self.assertTrue(res_400["invalid_request"])
        self.assertIn("fornax_capabilities", res_400["hint"])
        self.assertNotIn("H100", {t["accelerator"] for t in self.store.capacity_summary(hours=24)["tiers"]})

        caps_resp = handle_request(
            {"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "fornax_capabilities", "arguments": {}}},
            client=client,
            store=self.store,
        )
        self.assertFalse(caps_resp["result"].get("isError", False))
        caps_json = json.loads(caps_resp["result"]["content"][0]["text"])
        self.assertIn("G4", caps_json["single_shape_tiers"])
        self.assertEqual(caps_json["high_mem_supported_tiers"], ["A100", "CPU", "T4"])

        real_client = ColabClient(colab_bin="/nonexistent/colab-bin-for-test")
        with self.assertRaises(CapabilityValidationError) as ctx_direct:
            real_client.create_session("s-g4", accelerator="G4", high_mem=True)
        self.assertEqual(ctx_direct.exception.code, "unsupported_flag_for_accelerator")

    def test_job_liveness_regex_pid_tracking_and_grace_window(self):
        client = FakeColabClient(
            sessions=[{"name": "g4-vm", "accelerator": "G4", "status": "running", "details": "GPU G4"}]
        )
        with self.assertRaises(CapabilityValidationError) as ctx_rx:
            launch_detached_job(client, self.store, "g4-vm", "bad-rx", "echo hi", proc_pattern="[unclosed")
        self.assertEqual(ctx_rx.exception.invalid_field, "proc_pattern")

        with self.assertRaises(CapabilityValidationError) as ctx_empty_match:
            launch_detached_job(client, self.store, "g4-vm", "trailing-pipe", "echo hi", proc_pattern="train\\.py|")
        self.assertEqual(ctx_empty_match.exception.invalid_field, "proc_pattern")

        with self.assertRaises(CapabilityValidationError) as ctx_nested:
            launch_detached_job(client, self.store, "g4-vm", "nested-q", "echo hi", proc_pattern="(a+)+$")
        self.assertEqual(ctx_nested.exception.invalid_field, "proc_pattern")

        job_no_pat = launch_detached_job(client, self.store, "g4-vm", "s2-v2-run", "bash /content/arachne_s2.sh", auto_stop=True)["job"]
        self.assertEqual(job_no_pat["proc_pattern"], "")
        self.assertEqual(job_no_pat["launcher_pid"], 4321)

        sleeper = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)", "arachne_s2.sh", "run (1).sh"],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            probe_script = build_vm_probe_script(
                [
                    {"job_id": "j-regex", "launcher_pid": None, "proc_pattern": "train_s2|arachne_s2", "progress_path": "", "log_path": ""},
                    {"job_id": "j-legacy-lit", "launcher_pid": None, "proc_pattern": "run (1).sh", "progress_path": "", "log_path": ""},
                    {"job_id": "j-trailing-pipe", "launcher_pid": 99999999, "proc_pattern": "definitely_absent_xyz_999|", "progress_path": "", "log_path": ""},
                    {"job_id": "j-pid", "launcher_pid": sleeper.pid, "proc_pattern": "not_started_yet", "progress_path": "", "log_path": ""},
                    {"job_id": "j-dead", "launcher_pid": 99999999, "proc_pattern": "definitely_absent_xyz_999", "progress_path": "", "log_path": ""},
                ]
            )
            proc = subprocess.run([sys.executable, "-c", probe_script], capture_output=True, text=True, check=True, timeout=15)
            parsed = parse_vm_probe_output(proc.stdout)
            self.assertIsNotNone(parsed)
            self.assertTrue(parsed["jobs"]["j-regex"]["pattern_alive"])
            self.assertTrue(parsed["jobs"]["j-regex"]["proc_alive"])
            self.assertTrue(parsed["jobs"]["j-legacy-lit"]["pattern_alive"])
            self.assertFalse(parsed["jobs"]["j-trailing-pipe"]["pattern_alive"])
            self.assertFalse(parsed["jobs"]["j-trailing-pipe"]["proc_alive"])
            self.assertTrue(parsed["jobs"]["j-pid"]["wrapper_alive"])
            self.assertFalse(parsed["jobs"]["j-pid"]["pattern_alive"])
            self.assertTrue(parsed["jobs"]["j-pid"]["proc_alive"])
            self.assertFalse(parsed["jobs"]["j-dead"]["wrapper_alive"])
            self.assertFalse(parsed["jobs"]["j-dead"]["proc_alive"])
        finally:
            sleeper.terminate()
            sleeper.wait(timeout=5)

        self.store.update_job_from_probe(
            job_no_pat["job_id"],
            {"proc_alive": False, "wrapper_alive": False, "pattern_alive": None, "progress_tail": [], "log_tail": []},
            session_alive=True,
        )
        after_miss_1 = self.store.get_job(job_no_pat["job_id"])
        self.assertEqual(after_miss_1["status"], "running")
        self.assertEqual(after_miss_1["missed_probes"], 1)
        self.assertFalse(after_miss_1["stop_pending"])

        self.store.update_job_from_probe(
            job_no_pat["job_id"],
            {"proc_alive": False, "wrapper_alive": False, "pattern_alive": None, "progress_tail": [], "log_tail": []},
            session_alive=True,
        )
        within_grace = self.store.get_job(job_no_pat["job_id"])
        self.assertEqual(within_grace["status"], "running")
        self.assertEqual(within_grace["missed_probes"], 2)
        self.assertFalse(within_grace["stop_pending"])

        self.store.update_job_from_probe(
            job_no_pat["job_id"],
            {"proc_alive": True, "wrapper_alive": True, "pattern_alive": None, "progress_tail": [], "log_tail": []},
            session_alive=True,
        )
        recovered = self.store.get_job(job_no_pat["job_id"])
        self.assertEqual(recovered["status"], "running")
        self.assertEqual(recovered["missed_probes"], 0)

        with self.store._lock:
            self.store._con.execute(
                "update jobs set created_at=? where job_id=?",
                (time.time() - 120.0, job_no_pat["job_id"]),
            )
            self.store._con.commit()

        self.store.update_job_from_probe(
            job_no_pat["job_id"],
            {"proc_alive": False, "wrapper_alive": False, "pattern_alive": None, "progress_tail": [], "log_tail": []},
            session_alive=True,
        )
        self.assertEqual(self.store.get_job(job_no_pat["job_id"])["status"], "running")
        self.store.update_job_from_probe(
            job_no_pat["job_id"],
            {"proc_alive": False, "wrapper_alive": False, "pattern_alive": None, "progress_tail": [], "log_tail": []},
            session_alive=True,
        )
        after_grace_2 = self.store.get_job(job_no_pat["job_id"])
        self.assertEqual(after_grace_2["status"], "failed")
        self.assertTrue(after_grace_2["stop_pending"])
        self.assertIn("process_exited_without_marker", after_grace_2["alerts"])


if __name__ == "__main__":
    unittest.main()
