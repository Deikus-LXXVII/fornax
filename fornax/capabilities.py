"""Authoritative Google Colab accelerator capability registry and strict request validator."""

from dataclasses import dataclass
import os
import re
import shutil
import subprocess
import threading

SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
BOX_BORDER_RE = re.compile(r"[│╭╮╰╯─]+")
OPTION_FLAG_RE = re.compile(r"--[a-z][a-z0-9-]*")


@dataclass(frozen=True)
class AcceleratorSpec:
    name: str
    kind: str
    cli_flag: str
    supports_high_mem: bool
    shapes: tuple[str, ...]
    vram_gb: int | None
    notes: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "cli_flag": self.cli_flag or None,
            "supports_high_mem": self.supports_high_mem,
            "shapes": list(self.shapes),
            "vram_gb": self.vram_gb,
            "notes": self.notes,
        }


ACCELERATOR_SPECS: dict[str, AcceleratorSpec] = {
    "H100": AcceleratorSpec(
        name="H100",
        kind="gpu",
        cli_flag="--gpu",
        supports_high_mem=False,
        shapes=("single",),
        vram_gb=80,
        notes="NVIDIA H100; single fixed machine shape, does not accept --high-mem.",
    ),
    "G4": AcceleratorSpec(
        name="G4",
        kind="gpu",
        cli_flag="--gpu",
        supports_high_mem=False,
        shapes=("single",),
        vram_gb=96,
        notes="NVIDIA RTX PRO 6000 (96 GB VRAM); single fixed machine shape, does not accept --high-mem.",
    ),
    "A100": AcceleratorSpec(
        name="A100",
        kind="gpu",
        cli_flag="--gpu",
        supports_high_mem=True,
        shapes=("standard", "high_mem"),
        vram_gb=40,
        notes="NVIDIA A100; supports standard and --high-mem shapes.",
    ),
    "L4": AcceleratorSpec(
        name="L4",
        kind="gpu",
        cli_flag="--gpu",
        supports_high_mem=False,
        shapes=("single",),
        vram_gb=24,
        notes="NVIDIA L4; single fixed machine shape, does not accept --high-mem.",
    ),
    "T4": AcceleratorSpec(
        name="T4",
        kind="gpu",
        cli_flag="--gpu",
        supports_high_mem=True,
        shapes=("standard", "high_mem"),
        vram_gb=16,
        notes="NVIDIA T4; supports standard and --high-mem shapes.",
    ),
    "v6e1": AcceleratorSpec(
        name="v6e1",
        kind="tpu",
        cli_flag="--tpu",
        supports_high_mem=False,
        shapes=("single",),
        vram_gb=None,
        notes="Cloud TPU v6e-1; single fixed machine shape, does not accept --high-mem.",
    ),
    "v5e1": AcceleratorSpec(
        name="v5e1",
        kind="tpu",
        cli_flag="--tpu",
        supports_high_mem=False,
        shapes=("single",),
        vram_gb=None,
        notes="Cloud TPU v5e-1; single fixed machine shape, does not accept --high-mem.",
    ),
    "CPU": AcceleratorSpec(
        name="CPU",
        kind="cpu",
        cli_flag="",
        supports_high_mem=True,
        shapes=("standard", "high_mem"),
        vram_gb=None,
        notes="CPU runtime (omit --gpu/--tpu); supports standard and --high-mem shapes.",
    ),
}

ACCELERATOR_CANONICAL_MAP: dict[str, str] = {key.lower(): key for key in ACCELERATOR_SPECS}
CANONICAL_ACCELERATOR_LIST: tuple[str, ...] = tuple(ACCELERATOR_SPECS.keys())


@dataclass(frozen=True)
class CliCapabilities:
    colab_bin: str
    probed: bool
    supported_accelerators: frozenset[str]
    has_high_mem: bool
    flags: frozenset[str]
    specs: dict[str, AcceleratorSpec]

    def spec_for(self, raw: str) -> AcceleratorSpec | None:
        if not isinstance(raw, str):
            return None
        needle = raw.strip().lower()
        for name, spec in self.specs.items():
            if name.lower() == needle and name in self.supported_accelerators:
                return spec
        return None

    def ordered_supported_names(self) -> list[str]:
        known = [name for name in CANONICAL_ACCELERATOR_LIST if name in self.supported_accelerators]
        extras = sorted(name for name in self.supported_accelerators if name not in ACCELERATOR_SPECS)
        return known + extras

    def to_dict(self) -> dict:
        ordered = self.ordered_supported_names()
        specs = [self.specs[name].to_dict() for name in ordered if name in self.specs]
        high_mem_tiers = sorted(
            name
            for name in ordered
            if name in self.specs and self.specs[name].supports_high_mem and self.has_high_mem
        )
        single_shape_tiers = sorted(
            name
            for name in ordered
            if name in self.specs and not self.specs[name].supports_high_mem
        )
        return {
            "colab_bin": self.colab_bin,
            "cli_probed": self.probed,
            "has_high_mem_flag": self.has_high_mem,
            "cli_flags": sorted(self.flags),
            "accelerators": specs,
            "supported_tiers": ordered,
            "high_mem_supported_tiers": high_mem_tiers,
            "single_shape_tiers": single_shape_tiers,
        }


class CapabilityValidationError(ValueError):
    def __init__(
        self,
        *,
        code: str,
        message: str,
        invalid_field: str,
        requested: object,
        allowed: object,
        hint: str,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.invalid_field = invalid_field
        self.requested = requested
        self.allowed = allowed
        self.hint = hint

    def to_dict(self) -> dict:
        return {
            "ok": False,
            "validation_error": True,
            "code": self.code,
            "message": self.message,
            "invalid_field": self.invalid_field,
            "requested": self.requested,
            "allowed": self.allowed,
            "hint": self.hint,
        }


_PROBE_CACHE: dict[tuple[str, int], CliCapabilities] = {}
_PROBE_LOCK = threading.Lock()


def default_cli_capabilities(colab_bin: str = "colab") -> CliCapabilities:
    return CliCapabilities(
        colab_bin=colab_bin,
        probed=False,
        supported_accelerators=frozenset(ACCELERATOR_SPECS.keys()),
        has_high_mem=True,
        flags=frozenset({"--session", "--gpu", "--tpu", "--high-mem"}),
        specs=dict(ACCELERATOR_SPECS),
    )


def canonical_accelerator(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    return ACCELERATOR_CANONICAL_MAP.get(raw.strip().lower())


def _extract_option_block(cleaned_help: str, option_flag: str) -> str:
    pattern = re.compile(
        rf"(?:^|\n)[ \t]*{re.escape(option_flag)}\b(.*?)(?=\n[ \t]*--[a-z][a-z0-9-]*\b|\Z)",
        re.S,
    )
    match = pattern.search(cleaned_help)
    return match.group(1) if match else ""


def parse_colab_new_help(help_text: str, colab_bin: str = "colab") -> CliCapabilities:
    cleaned = ANSI_ESCAPE_RE.sub("", help_text or "")
    cleaned = BOX_BORDER_RE.sub(" ", cleaned)
    flags = frozenset(OPTION_FLAG_RE.findall(cleaned))
    if not flags:
        return default_cli_capabilities(colab_bin)

    has_high_mem = "--high-mem" in flags
    specs = dict(ACCELERATOR_SPECS)
    supported: set[str] = {"CPU"}

    for option_flag, kind in (("--gpu", "gpu"), ("--tpu", "tpu")):
        block = _extract_option_block(cleaned, option_flag)
        match = (
            re.search(r"Supported:\s*([A-Za-z0-9_, \t\n-]+?)(?:\.|\n\s*\n|\Z)", block, re.S)
            if block
            else None
        )
        if not match:
            if option_flag in flags:
                for name, spec in ACCELERATOR_SPECS.items():
                    if spec.kind == kind:
                        supported.add(name)
            continue

        parsed_family = False
        for tok in re.findall(r"[A-Za-z0-9_]+", match.group(1)):
            canon = canonical_accelerator(tok)
            if canon and ACCELERATOR_SPECS[canon].kind == kind:
                supported.add(canon)
                parsed_family = True
            else:
                norm_name = tok.upper() if kind == "gpu" else tok.lower()
                specs[norm_name] = AcceleratorSpec(
                    name=norm_name,
                    kind=kind,
                    cli_flag=option_flag,
                    supports_high_mem=False,
                    shapes=("single",),
                    vram_gb=None,
                    notes=f"Discovered from installed colab CLI ({option_flag} {norm_name}).",
                )
                supported.add(norm_name)
                parsed_family = True

        if not parsed_family and option_flag in flags:
            for name, spec in ACCELERATOR_SPECS.items():
                if spec.kind == kind:
                    supported.add(name)

    return CliCapabilities(
        colab_bin=colab_bin,
        probed=True,
        supported_accelerators=frozenset(supported),
        has_high_mem=has_high_mem,
        flags=flags,
        specs=specs,
    )


def probe_cli_capabilities(colab_bin: str) -> CliCapabilities:
    resolved = shutil.which(colab_bin) or colab_bin
    try:
        mtime_ns = os.stat(resolved).st_mtime_ns
    except OSError:
        mtime_ns = 0
    cache_key = (resolved, mtime_ns)
    if mtime_ns:
        with _PROBE_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    try:
        proc = subprocess.run(
            [resolved, "new", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        caps = parse_colab_new_help(combined, colab_bin=resolved) if proc.returncode == 0 else default_cli_capabilities(resolved)
    except (OSError, subprocess.SubprocessError):
        caps = default_cli_capabilities(resolved)

    if caps.probed and mtime_ns:
        with _PROBE_LOCK:
            _PROBE_CACHE[cache_key] = caps
    return caps


def validate_session_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message="session must be a non-empty string",
            invalid_field="session",
            requested=name,
            allowed="1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            hint="Pass a short alphanumeric session name such as 'train-g4' (no leading '-' or spaces).",
        )
    cleaned = name.strip()
    if not SESSION_NAME_RE.fullmatch(cleaned):
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"invalid session name {cleaned!r}",
            invalid_field="session",
            requested=cleaned,
            allowed="1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            hint="Use letters, digits, '.', '_' or '-' and start with an alphanumeric character.",
        )
    return cleaned


def validate_existing_session_arg(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message="session must be a non-empty string",
            invalid_field="session",
            requested=name,
            allowed="non-empty session name not starting with '-'",
            hint="Pass the name of an active Colab session.",
        )
    cleaned = name.strip()
    if cleaned.startswith("-") or "\n" in cleaned or "\r" in cleaned or "\x00" in cleaned:
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"invalid session name {cleaned!r}",
            invalid_field="session",
            requested=cleaned,
            allowed="non-empty session name not starting with '-'",
            hint="Session names cannot start with '-' or contain control characters.",
        )
    return cleaned


def validate_proc_pattern(pattern: object) -> str:
    if pattern is None or pattern == "":
        return ""
    if not isinstance(pattern, str):
        raise CapabilityValidationError(
            code="invalid_parameter_type",
            message=f"proc_pattern must be a string, got {type(pattern).__name__}",
            invalid_field="proc_pattern",
            requested=pattern,
            allowed="string (valid Python regex or empty string)",
            hint="Pass proc_pattern as a valid regex string (e.g. 'train\\.py|run\\.sh') or omit it to track the job PID/PGID automatically.",
        )
    cleaned = pattern.strip()
    if not cleaned:
        return ""
    if len(cleaned) > 256:
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"proc_pattern is too long ({len(cleaned)} chars, max 256)",
            invalid_field="proc_pattern",
            requested=cleaned[:80],
            allowed="regex string <= 256 characters",
            hint="Shorten proc_pattern or omit it to track the launched job's PID/PGID automatically.",
        )
    if re.search(r"\([^)]*[+*?]\)[+*?{]", cleaned):
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"proc_pattern {cleaned!r} contains nested quantifiers that can cause slow regex backtracking",
            invalid_field="proc_pattern",
            requested=cleaned,
            allowed="linear-time regex without nested quantifiers",
            hint="Simplify proc_pattern (e.g. 'train_s2|arachne_s2') or omit it to rely on automatic PID/PGID tracking.",
        )
    try:
        rx = re.compile(cleaned)
    except re.error as exc:
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"invalid regex in proc_pattern {cleaned!r}: {exc}",
            invalid_field="proc_pattern",
            requested=cleaned,
            allowed="valid Python regular expression",
            hint="Fix the regular expression syntax in proc_pattern or omit it to rely on automatic PID/PGID tracking.",
        ) from exc
    if rx.search("") is not None:
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message=f"proc_pattern {cleaned!r} matches the empty string and would falsely report dead jobs as alive",
            invalid_field="proc_pattern",
            requested=cleaned,
            allowed="non-empty-matching regex (no trailing '|', '.*', or optional-only pattern)",
            hint="Remove trailing '|' or optional-only quantifiers in proc_pattern, or omit it to track PID/PGID automatically.",
        )
    return cleaned


def validate_runtime_request(
    tiers: list[str],
    *,
    high_mem: bool = False,
    cli_caps: CliCapabilities | None = None,
) -> list[str]:
    if not isinstance(high_mem, bool):
        raise CapabilityValidationError(
            code="invalid_parameter_type",
            message="high_mem must be a boolean",
            invalid_field="high_mem",
            requested=high_mem,
            allowed="boolean (true or false)",
            hint="Pass high_mem as true or false.",
        )
    if not isinstance(tiers, list) or not tiers:
        raise CapabilityValidationError(
            code="invalid_parameter_value",
            message="tiers must be a non-empty list of supported accelerators",
            invalid_field="tiers",
            requested=tiers,
            allowed=list(CANONICAL_ACCELERATOR_LIST),
            hint="Pass an ordered list such as ['G4', 'A100', 'L4'].",
        )

    caps = cli_caps or default_cli_capabilities()
    allowed_tiers = caps.ordered_supported_names()
    normalized: list[str] = []
    seen: set[str] = set()

    for raw in tiers:
        if not isinstance(raw, str) or not raw.strip():
            raise CapabilityValidationError(
                code="invalid_parameter_value",
                message=f"tier entry must be a non-empty string, got {raw!r}",
                invalid_field="tiers",
                requested=tiers,
                allowed=allowed_tiers,
                hint=f"Use only supported accelerators: {', '.join(allowed_tiers)}.",
            )
        spec = caps.spec_for(raw)
        if spec is None:
            raise CapabilityValidationError(
                code="unknown_accelerator",
                message=f"unsupported accelerator {raw!r}",
                invalid_field="tiers",
                requested=raw,
                allowed=allowed_tiers,
                hint=f"Choose only from supported Colab accelerators: {', '.join(allowed_tiers)}.",
            )
        if spec.name not in seen:
            seen.add(spec.name)
            normalized.append(spec.name)

    if high_mem:
        if not caps.has_high_mem:
            raise CapabilityValidationError(
                code="unsupported_flag_for_accelerator",
                message="installed colab CLI does not support --high-mem",
                invalid_field="high_mem",
                requested={"tiers": normalized, "high_mem": True},
                allowed={"has_high_mem_flag": False},
                hint="Retry with high_mem=false.",
            )
        incompatible = [t for t in normalized if not caps.specs[t].supports_high_mem]
        if incompatible:
            high_mem_tiers = sorted(
                t for t in allowed_tiers if t in caps.specs and caps.specs[t].supports_high_mem
            )
            single_shape_tiers = sorted(
                t for t in allowed_tiers if t in caps.specs and not caps.specs[t].supports_high_mem
            )
            joined = ", ".join(incompatible)
            raise CapabilityValidationError(
                code="unsupported_flag_for_accelerator",
                message=(
                    f"high_mem=true is not valid for {joined}: "
                    f"these accelerators use a single fixed machine shape and do not accept --high-mem"
                ),
                invalid_field="high_mem",
                requested={"tiers": normalized, "high_mem": True},
                allowed={
                    "high_mem_supported_tiers": high_mem_tiers,
                    "single_shape_tiers": single_shape_tiers,
                },
                hint=(
                    f"Do not assume {joined} is unavailable on the account; passing --high-mem on single-shape GPUs can trigger HTTP 400. "
                    f"Retry with high_mem=false for {joined}, or use high_mem=true only with {', '.join(high_mem_tiers)}."
                ),
            )

    return normalized


def _check_and_coerce_json_type(field: str, value: object, expected: str) -> object:
    if expected == "string":
        ok = isinstance(value, str)
    elif expected == "boolean":
        ok = isinstance(value, bool)
    elif expected == "integer":
        if isinstance(value, bool):
            ok = False
        elif isinstance(value, int):
            ok = True
        elif isinstance(value, float) and value.is_integer():
            return int(value)
        else:
            ok = False
    elif expected == "array":
        ok = isinstance(value, list)
    elif expected == "object":
        ok = isinstance(value, dict)
    else:
        ok = True
    if not ok:
        raise CapabilityValidationError(
            code="invalid_parameter_type",
            message=f"parameter {field!r} must be {expected}, got {type(value).__name__}",
            invalid_field=field,
            requested=value,
            allowed=expected,
            hint=f"Pass {field!r} as a JSON {expected}.",
        )
    return value


def validate_tool_arguments(tool_schema: dict, arguments: object) -> dict:
    if not isinstance(arguments, dict):
        raise CapabilityValidationError(
            code="invalid_parameter_type",
            message="tool arguments must be a JSON object",
            invalid_field="arguments",
            requested=arguments,
            allowed="object",
            hint="Pass arguments as a JSON object matching the tool schema.",
        )
    schema = tool_schema.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])

    unknown = sorted(k for k in arguments if k not in props)
    if unknown:
        raise CapabilityValidationError(
            code="unknown_parameter",
            message=f"unknown parameter(s) for {tool_schema.get('name', 'tool')}: {', '.join(unknown)}",
            invalid_field=unknown[0],
            requested=unknown,
            allowed=sorted(props.keys()),
            hint=f"Remove unsupported parameter(s) ({', '.join(unknown)}). Allowed parameters: {', '.join(sorted(props.keys())) or '(none)'}.",
        )

    for req_key in schema.get("required") or []:
        if req_key not in arguments or arguments[req_key] is None:
            raise CapabilityValidationError(
                code="invalid_parameter_value",
                message=f"missing required parameter {req_key!r}",
                invalid_field=req_key,
                requested=None,
                allowed=f"required ({props.get(req_key, {}).get('type', 'any')})",
                hint=f"Provide required parameter {req_key!r}.",
            )

    cleaned: dict = {}
    for key, raw_val in arguments.items():
        if raw_val is None and key not in required:
            continue
        spec = props[key]
        expected_type = spec.get("type")
        val = _check_and_coerce_json_type(key, raw_val, expected_type) if expected_type else raw_val
        if expected_type == "integer":
            if "minimum" in spec and val < spec["minimum"]:
                raise CapabilityValidationError(
                    code="invalid_parameter_value",
                    message=f"parameter {key!r} must be >= {spec['minimum']}, got {val}",
                    invalid_field=key,
                    requested=val,
                    allowed={"minimum": spec["minimum"], "maximum": spec.get("maximum")},
                    hint=f"Set {key!r} to at least {spec['minimum']}.",
                )
            if "maximum" in spec and val > spec["maximum"]:
                raise CapabilityValidationError(
                    code="invalid_parameter_value",
                    message=f"parameter {key!r} must be <= {spec['maximum']}, got {val}",
                    invalid_field=key,
                    requested=val,
                    allowed={"minimum": spec.get("minimum"), "maximum": spec["maximum"]},
                    hint=f"Set {key!r} to at most {spec['maximum']}.",
                )
        if expected_type == "string":
            if spec.get("minLength") and len(val.strip()) < spec["minLength"]:
                raise CapabilityValidationError(
                    code="invalid_parameter_value",
                    message=f"parameter {key!r} must be non-empty",
                    invalid_field=key,
                    requested=val,
                    allowed=f"non-empty string (minLength={spec['minLength']})",
                    hint=f"Provide a non-empty string for {key!r}.",
                )
            if "enum" in spec and val not in spec["enum"]:
                raise CapabilityValidationError(
                    code="invalid_parameter_value",
                    message=f"unsupported value {val!r} for {key!r}",
                    invalid_field=key,
                    requested=val,
                    allowed=spec["enum"],
                    hint=f"Choose one of: {', '.join(map(str, spec['enum']))}.",
                )
        if expected_type == "array":
            if spec.get("minItems") and len(val) < spec["minItems"]:
                raise CapabilityValidationError(
                    code="invalid_parameter_value",
                    message=f"parameter {key!r} must contain at least {spec['minItems']} item(s)",
                    invalid_field=key,
                    requested=val,
                    allowed=f"array with minItems={spec['minItems']}",
                    hint=f"Pass at least {spec['minItems']} item(s) in {key!r}.",
                )
            item_spec = spec.get("items") or {}
            item_type = item_spec.get("type")
            coerced_items = []
            for idx, elem in enumerate(val):
                coerced_items.append(
                    _check_and_coerce_json_type(f"{key}[{idx}]", elem, item_type) if item_type else elem
                )
            val = coerced_items
        cleaned[key] = val

    return cleaned
