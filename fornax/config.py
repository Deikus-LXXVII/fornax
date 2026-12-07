"""Configuration and defaults for Fornax."""

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home()
DEFAULT_DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share")) / "fornax"
DATA_DIR = Path(os.environ.get("FORNAX_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()
DEFAULT_API_URL = os.environ.get("FORNAX_API_URL", "http://127.0.0.1:8765").strip()
DEFAULT_HOST = os.environ.get("FORNAX_HOST", "127.0.0.1").strip()
DEFAULT_PORT = int(os.environ.get("FORNAX_PORT", "8765"))
DEFAULT_POLL_SEC = int(os.environ.get("FORNAX_POLL_SEC", "60"))
KEYCHAIN_SERVICE = os.environ.get("FORNAX_KEYCHAIN_SERVICE", "fornax-token")

GPU_FALLBACK_ORDER: tuple[str, ...] = ("H100", "G4", "A100", "L4", "T4", "CPU")
VALID_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})
VALID_TPUS: frozenset[str] = frozenset({"v5e1", "v6e1"})


def resolve_colab_bin() -> str:
    env_bin = os.environ.get("FORNAX_COLAB_BIN", "").strip()
    if env_bin:
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    for candidate in (
        str(HOME / ".local/bin/colab"),
        "/opt/homebrew/bin/colab",
        "/usr/local/bin/colab",
    ):
        if os.path.isfile(candidate):
            return candidate
    return "colab"


@dataclass(frozen=True)
class FornaxConfig:
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    colab_bin: str = field(default_factory=resolve_colab_bin)
    bind_host: str = field(default_factory=lambda: DEFAULT_HOST)
    bind_port: int = field(default_factory=lambda: DEFAULT_PORT)
    poll_interval_sec: int = field(default_factory=lambda: DEFAULT_POLL_SEC)
    heartbeat_interval_sec: int = field(
        default_factory=lambda: int(os.environ.get("FORNAX_HEARTBEAT_SEC", "600"))
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.sqlite"
