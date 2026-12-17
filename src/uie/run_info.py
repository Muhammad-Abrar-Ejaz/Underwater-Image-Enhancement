"""Run metadata writer (`run_info.json`) for experiment reproducibility.

References:
    RULES.md §7 (Reproducibility rules); ARCHITECTURE.md §10 (Logging and error handling).

Viva notes:
    Every results directory stores `run_info.json` alongside `config_snapshot.yaml` and
    `config_hash.txt`. Recording the exact timestamp, platform, Python and library
    versions, git commit hash, and CLI command line ensures that any evaluation run
    can be audited and reproduced months later.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from uie.config import PipelineConfig, config_hash, save_config_snapshot

TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "opencv-python",
    "matplotlib",
    "pandas",
    "PyYAML",
    "tqdm",
    "pytest",
    "scikit-image",
)


def _get_git_commit() -> str | None:
    """Return the current git commit SHA if inside a git repository with commits, else None."""
    try:
        source_root = Path(__file__).resolve().parents[2]
        git_args = (
            ["git", "-C", str(source_root), "rev-parse", "HEAD"]
            if (source_root / ".git").exists()
            else ["git", "rev-parse", "HEAD"]
        )
        proc = subprocess.run(
            git_args,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _get_package_versions() -> dict[str, str | None]:
    """Query installed versions of tracked scientific packages."""
    versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_run_info(
    out_dir: str | Path,
    cfg: PipelineConfig,
    argv: list[str] | None = None,
) -> Path:
    """Write `run_info.json`, `config_snapshot.yaml`, and `config_hash.txt` into `out_dir`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    save_config_snapshot(cfg, target_dir)

    cmd_args = list(argv) if argv is not None else list(sys.argv)
    info: dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config_hash": config_hash(cfg),
        "command_line": cmd_args,
        "git_commit": _get_git_commit(),
        "python_version": sys.version,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": _get_package_versions(),
    }

    info_path = target_dir / "run_info.json"
    with info_path.open("w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, sort_keys=True)
    return info_path
