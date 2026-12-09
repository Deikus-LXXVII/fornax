"""Safe, token-scrubbing wrapper around the official Google Colab CLI."""

import re
import subprocess
from dataclasses import dataclass

from fornax.capabilities import (
    CliCapabilities,
    probe_cli_capabilities,
    validate_existing_session_arg,
    validate_runtime_request,
    validate_session_name,
)
from fornax.config import resolve_colab_bin

SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(X-Colab-Runtime-Proxy-Token[ \t]*:[ \t]*)([^\s\"',;]+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\b(?:access_token|refresh_token|proxy_token|id_token|token)[\"']?[ \t]*[:=][ \t]*[\"']?)([A-Za-z0-9._~+/=-]{8,})"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\bBearer[ \t]+)([A-Za-z0-9._~+/=-]{12,})"), r"\1[REDACTED]"),
    (re.compile(r"\bya29\.[0-9A-Za-z_-]{16,}\b"), "[REDACTED:GOOGLE_OAUTH]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED:HF_TOKEN]"),
    (re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED:API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED:GITHUB_TOKEN]"),
)

NOISE_PREFIXES = (
    "[colab] A new version",
    "[colab] Run 'colab",
    "[colab] To silence",
)

CAPACITY_ERROR_RE = re.compile(
    r"(cannot connect to gpu backend|no backend with|capacity|service unavailable|"
    r"\bhttp[ \t]*(?:429|503)\b|\b(?:status|code|error)[ \t:=]+(?:429|503)\b|"
    r"resource exhausted|currently unavailable|too many sessions|assignment failed)",
    re.I,
)

QUOTA_ERROR_RE = re.compile(r"(usage limit|quota exceeded|insufficient compute units|billing)", re.I)

AUTH_ERROR_RE = re.compile(
    r"(\bhttp[ \t]*(?:401|403)\b|\b(?:status|code|error)[ \t:=]+(?:401|403)\b|"
    r"\bunauthorized\b|invalid_grant|re-?authenticate|login required)",
    re.I,
)

INVALID_REQUEST_ERROR_RE = re.compile(
    r"(\b(?:http|httperror)[ \t]*400\b|\b(?:status|code|error)[ \t:=]+400\b|"
    r"\bbad request\b|unsupported value|no such option)",
    re.I,
)

LOG_LEVEL_BRACKETS = frozenset({"INFO", "WARN", "WARNING", "ERROR", "DEBUG", "TRACE", "COLAB"})


def scrub_colab_output(text: str) -> str:
    """Strip Colab proxy tokens, OAuth/API tokens, and CLI update banners."""
    cleaned = text or ""
    for pat, repl in SCRUB_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    lines = [ln for ln in cleaned.splitlines() if not ln.startswith(NOISE_PREFIXES)]
    return "\n".join(lines).strip()


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def combined(self) -> str:
        return "\n".join(part for part in (self.stdout, self.stderr) if part).strip()


def parse_usage_output(text: str) -> dict:
    """Parse `colab usage` output into structured balance, rates, and active assignments."""
    balance = None
    active_assignments = None
    current_rate = None
    rates: dict[str, float] = {}

    for line in text.splitlines():
        if balance is None:
            m = re.search(r"(?:balance|remaining)[^0-9\n]*([0-9][0-9,]*\.?[0-9]*)", line, re.I)
            if not m:
                m = re.search(r"([0-9][0-9,]*\.?[0-9]*)[ \t]+compute units?\b", line, re.I)
            if m:
                try:
                    balance = float(m.group(1).replace(",", ""))
                except ValueError:
                    pass
        if active_assignments is None:
            m = re.search(r"active[ \t]+assignments?[^0-9\n]*(\d+)", line, re.I)
            if not m:
                m = re.search(r"\b(\d+)[ \t]+active[ \t]+assignments?\b", line, re.I)
            if m:
                active_assignments = int(m.group(1))
        if current_rate is None:
            m = re.search(r"usage[ \t]+rate[^0-9\n]*([0-9]+(?:\.[0-9]+)?)[ \t]*/[ \t]*h(?:r|our)?", line, re.I)
            if m:
                try:
                    current_rate = float(m.group(1))
                except ValueError:
                    pass
        rate_match = re.search(
            r"\b(H100|G4|A100|L4|T4|v5e1|v6e1|CPU)\b[^\n]*?([0-9]+\.[0-9]+)[ \t]*(?:u/h|cu/h|units?/h|/hr)",
            line,
            re.I,
        )
        if rate_match:
            tier = rate_match.group(1).upper()
            try:
                rates[tier] = float(rate_match.group(2))
            except ValueError:
                pass

    return {
        "balance_cu": balance,
        "active_assignments": active_assignments,
        "usage_rate_cu_per_hour": current_rate,
        "rates_cu_per_hour": rates,
        "raw": text[:2000],
    }


def _detect_status(rest: str) -> str:
    if re.search(r"\b(stopped|terminated|dead|expired)\b", rest, re.I):
        return "stopped"
    if re.search(r"\b(starting|provisioning|pending)\b", rest, re.I):
        return "starting"
    return "running"


def parse_sessions_output(text: str) -> list[dict]:
    """Parse `colab sessions` output into a list of active session dicts."""
    sessions: list[dict] = []
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        bracket = re.match(r"^\[([^\]]+)\]\s*(.*)$", stripped)
        if bracket:
            name = bracket.group(1).strip()
            rest = bracket.group(2).strip()
            if not name or name.upper() in LOG_LEVEL_BRACKETS or name in seen:
                continue
            seen.add(name)
            sessions.append(
                {
                    "name": name,
                    "accelerator": _detect_accelerator(rest),
                    "status": _detect_status(rest),
                    "details": rest[:240],
                }
            )
            continue
        if ("|" in stripped or "│" in stripped) and not stripped.startswith(("─", "┌", "└", "├", "╭", "╰", "+")):
            sep = "│" if "│" in stripped and "|" not in stripped else "|"
            cols = [c.strip() for c in stripped.strip(sep).split(sep)]
            if len(cols) >= 2 and cols[0].lower() not in ("name", "session", "id"):
                name = cols[0]
                if name and name not in seen:
                    seen.add(name)
                    rest = " ".join(cols[1:])
                    sessions.append(
                        {
                            "name": name,
                            "accelerator": _detect_accelerator(rest),
                            "status": _detect_status(rest),
                            "details": rest[:240],
                        }
                    )
    return sessions


def _detect_accelerator(text: str) -> str:
    for tier in ("H100", "G4", "A100", "L4", "T4", "v6e1", "v5e1"):
        if re.search(rf"\b{re.escape(tier)}\b", text, re.I):
            return tier.upper() if tier[0] != "v" else tier.lower()
    if "rtx pro 6000" in text.lower():
        return "G4"
    return "CPU"


class ColabClient:
    def __init__(self, colab_bin: str | None = None, config_path: str = ""):
        self.colab_bin = colab_bin or resolve_colab_bin()
        self.config_path = config_path

    def _run(self, args: list[str], timeout: int = 60, stdin_text: str | None = None) -> CommandResult:
        cmd = [self.colab_bin]
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        cmd.extend(args)
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=scrub_colab_output(proc.stdout),
                stderr=scrub_colab_output(proc.stderr),
            )
        except subprocess.TimeoutExpired as exc:
            out = scrub_colab_output(exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            err = scrub_colab_output(exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
            return CommandResult(returncode=124, stdout=out, stderr=(err + "\ncommand timed out").strip())
        except FileNotFoundError:
            return CommandResult(returncode=127, stdout="", stderr=f"colab binary not found: {self.colab_bin}")

    def usage(self, timeout: int = 30) -> dict:
        res = self._run(["usage"], timeout=timeout)
        parsed = parse_usage_output(res.combined)
        return {"ok": res.ok, "error": None if res.ok else res.combined[:400], **parsed}

    def list_sessions(self, timeout: int = 30) -> dict:
        res = self._run(["sessions"], timeout=timeout)
        sessions = parse_sessions_output(res.stdout) if res.ok else []
        return {
            "ok": res.ok,
            "error": None if res.ok else res.combined[:400],
            "count": len(sessions),
            "sessions": sessions,
        }

    def capabilities(self) -> CliCapabilities:
        return probe_cli_capabilities(self.colab_bin)

    def create_session(
        self,
        name: str,
        accelerator: str = "T4",
        high_mem: bool = False,
        timeout: int = 120,
    ) -> dict:
        clean_name = validate_session_name(name)
        caps = self.capabilities()
        canon = validate_runtime_request([accelerator], high_mem=high_mem, cli_caps=caps)[0]
        spec = caps.specs[canon]
        args = ["new", "-s", clean_name]
        if spec.cli_flag:
            args.extend([spec.cli_flag, canon])
        if high_mem and spec.supports_high_mem:
            args.append("--high-mem")
        res = self._run(args, timeout=timeout)
        combined = res.combined
        is_quota = (not res.ok) and bool(QUOTA_ERROR_RE.search(combined))
        is_auth = (not res.ok) and bool(AUTH_ERROR_RE.search(combined))
        is_capacity = (not res.ok) and (not is_quota) and (not is_auth) and bool(CAPACITY_ERROR_RE.search(combined))
        is_invalid = (
            (not res.ok)
            and (not is_quota)
            and (not is_auth)
            and (not is_capacity)
            and bool(INVALID_REQUEST_ERROR_RE.search(combined))
        )
        return {
            "ok": res.ok,
            "returncode": res.returncode,
            "session": clean_name,
            "accelerator": canon,
            "high_mem": high_mem,
            "capacity_limited": is_capacity,
            "invalid_request": is_invalid,
            "quota_exceeded": is_quota,
            "auth_required": is_auth,
            "timed_out": res.returncode == 124,
            "output": combined[:600],
        }

    def stop_session(self, name: str, timeout: int = 60) -> dict:
        clean_name = validate_existing_session_arg(name)
        res = self._run(["stop", "-s", clean_name], timeout=timeout)
        return {"ok": res.ok, "session": clean_name, "output": res.combined[:400]}

    def exec_python(self, session: str, code: str, timeout: int = 45) -> CommandResult:
        clean_session = validate_existing_session_arg(session)
        return self._run(["exec", "-s", clean_session, "--timeout", str(timeout)], timeout=timeout + 15, stdin_text=code)
