"""GPU/TPU availability waiter with ordered fallback, fail-fast on non-capacity errors, and capacity tracking."""

import random
import time

from fornax.capabilities import validate_runtime_request, validate_session_name
from fornax.colab_client import ColabClient
from fornax.jobs import FornaxStore


def wait_for_runtime(
    client: ColabClient,
    store: FornaxStore,
    session_name: str,
    tiers: list[str],
    high_mem: bool = False,
    max_wait_sec: int = 1800,
    poll_interval_sec: int = 45,
    sleep_fn=time.sleep,
) -> dict:
    """Poll Colab until one of the requested accelerator tiers allocates, failing fast on invalid or non-capacity errors."""
    clean_session = validate_session_name(session_name)
    cli_caps = client.capabilities() if hasattr(client, "capabilities") else None
    ordered_tiers = validate_runtime_request(tiers, high_mem=high_mem, cli_caps=cli_caps)
    started = time.monotonic()
    attempts: list[dict] = []
    attempt_num = 0

    existing = client.list_sessions()
    if existing.get("ok"):
        for sess in existing.get("sessions") or []:
            if sess.get("name") == clean_session and sess.get("status") != "stopped":
                return {
                    "allocated": True,
                    "reused": True,
                    "session": clean_session,
                    "accelerator": sess.get("accelerator") or "CPU",
                    "wait_sec": 0.0,
                    "attempts": attempts,
                }

    while True:
        attempt_num += 1
        for tier in ordered_tiers:
            if attempt_num > 1 and (time.monotonic() - started) >= max_wait_sec:
                return {
                    "allocated": False,
                    "timed_out": True,
                    "wait_sec": round(time.monotonic() - started, 1),
                    "attempts": attempts,
                }
            t0 = time.monotonic()
            res = client.create_session(clean_session, accelerator=tier, high_mem=high_mem)
            elapsed = time.monotonic() - started

            if res.get("timed_out"):
                check = client.list_sessions()
                if check.get("ok"):
                    for sess in check.get("sessions") or []:
                        if sess.get("name") == clean_session and sess.get("status") != "stopped":
                            store.record_capacity_event(tier, True, False, wait_sec=elapsed, session_name=clean_session, note="allocated_after_timeout")
                            return {
                                "allocated": True,
                                "session": clean_session,
                                "accelerator": sess.get("accelerator") or tier,
                                "wait_sec": round(elapsed, 1),
                                "attempts": attempts,
                            }

            if res["ok"] or res.get("capacity_limited"):
                store.record_capacity_event(
                    accelerator=tier,
                    success=res["ok"],
                    capacity_limited=bool(res.get("capacity_limited")),
                    wait_sec=elapsed if res["ok"] else (time.monotonic() - t0),
                    session_name=clean_session,
                    note=res["output"][:200] if not res["ok"] else "allocated",
                )
            attempts.append(
                {
                    "attempt": attempt_num,
                    "tier": tier,
                    "ok": res["ok"],
                    "capacity_limited": bool(res.get("capacity_limited")),
                    "invalid_request": bool(res.get("invalid_request")),
                    "elapsed_sec": round(elapsed, 1),
                }
            )
            if res["ok"]:
                return {
                    "allocated": True,
                    "session": clean_session,
                    "accelerator": res["accelerator"],
                    "wait_sec": round(elapsed, 1),
                    "attempts": attempts,
                }
            if res.get("auth_required"):
                return {
                    "allocated": False,
                    "auth_required": True,
                    "error": res["output"],
                    "wait_sec": round(elapsed, 1),
                    "attempts": attempts,
                }
            if res.get("quota_exceeded"):
                return {
                    "allocated": False,
                    "quota_exceeded": True,
                    "error": res["output"],
                    "wait_sec": round(elapsed, 1),
                    "attempts": attempts,
                }
            if res.get("invalid_request"):
                return {
                    "allocated": False,
                    "invalid_request": True,
                    "error": res["output"],
                    "hint": (
                        f"Colab rejected the request for {tier} with HTTP 400. "
                        "Inspect fornax_capabilities and verify parameters or account tier eligibility "
                        "before assuming temporary GPU unavailability."
                    ),
                    "wait_sec": round(elapsed, 1),
                    "attempts": attempts,
                }
            if not res.get("capacity_limited") and not res.get("timed_out"):
                return {
                    "allocated": False,
                    "error": res["output"],
                    "wait_sec": round(elapsed, 1),
                    "attempts": attempts,
                }

        elapsed = time.monotonic() - started
        if elapsed >= max_wait_sec:
            return {
                "allocated": False,
                "timed_out": True,
                "wait_sec": round(elapsed, 1),
                "attempts": attempts,
            }
        jitter = random.uniform(0.85, 1.15)
        delay = min(max(1.0, poll_interval_sec * jitter), max(0.1, max_wait_sec - elapsed))
        sleep_fn(delay)
