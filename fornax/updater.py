"""Safe GitHub Releases self-updater for Fornax."""

import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from fornax import __repo__, __version__

SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse_version(tag: str) -> tuple[int, int, int] | None:
    match = SEMVER_RE.match((tag or "").strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def check_for_update(repo: str = __repo__, current_version: str = __version__, timeout: int = 10) -> dict:
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"fornax/{current_version}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tag = str(data.get("tag_name") or "").strip()
        cur = parse_version(current_version)
        new = parse_version(tag)
        return {
            "repo": repo,
            "current_version": current_version,
            "latest_tag": tag,
            "update_available": bool(cur and new and new > cur),
            "html_url": data.get("html_url") or "",
        }
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"repo": repo, "current_version": current_version, "latest_tag": None, "update_available": False, "status": "no_releases_published"}
        raise RuntimeError(f"GitHub API HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"GitHub API error: {exc}") from exc


def _run_pkg_install(args: list[str], timeout: int = 180) -> None:
    has_pip = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, timeout=15).returncode == 0
    if has_pip:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *args]
    else:
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise RuntimeError("neither pip nor uv is available")
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--upgrade", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"package install failed: {proc.stderr.strip()[:300]}")


def apply_update(repo: str = __repo__) -> dict:
    info = check_for_update(repo=repo)
    if not info["update_available"] or not info["latest_tag"]:
        return {**info, "action": "up_to_date"}
    tag = info["latest_tag"]
    checkout = Path(__file__).resolve().parent.parent
    if (checkout / ".git").exists():
        status = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain"], capture_output=True, text=True, timeout=15)
        if status.stdout.strip():
            raise RuntimeError("refusing to auto-update dirty git checkout; commit or stash local edits first")
        prev_ref = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=15).stdout.strip()
        fetch = subprocess.run(["git", "-C", str(checkout), "fetch", "--tags", "origin", tag], capture_output=True, text=True, timeout=60)
        if fetch.returncode != 0:
            raise RuntimeError(f"git fetch tag {tag} failed: {fetch.stderr.strip()[:300]}")
        ff = subprocess.run(["git", "-C", str(checkout), "merge", "--ff-only", tag], capture_output=True, text=True, timeout=30)
        if ff.returncode != 0:
            raise RuntimeError(f"git fast-forward to {tag} failed: {ff.stderr.strip()[:300]}")
        try:
            _run_pkg_install(["-e", str(checkout)], timeout=180)
        except Exception:
            subprocess.run(["git", "-C", str(checkout), "reset", "--hard", prev_ref], capture_output=True, timeout=30)
            raise
        return {**info, "action": "updated_git", "tag": tag}
    _run_pkg_install([f"git+https://github.com/{repo}.git@{tag}"], timeout=180)
    return {**info, "action": "updated_pip", "tag": tag}
