"""Local PEP 517 build backend for editable and standard installs when setuptools is absent.

Implements the PEP 517 / PEP 660 hooks (`get_requires_for_build_wheel`,
`get_requires_for_build_editable`, `build_wheel`, `build_editable`) using only the
Python standard library (`zipfile`, `pathlib`, `hashlib`, `base64`). This allows
`python -m pip install -e . --no-build-isolation --no-deps` to succeed cleanly in
offline environments without internet access or pre-installed `setuptools`.
"""

from __future__ import annotations

import base64
import hashlib
import zipfile
from pathlib import Path
from typing import Any

PKG_NAME = "uie"
PKG_VERSION = "0.1.0"
DIST_INFO = f"{PKG_NAME}-{PKG_VERSION}.dist-info"


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    """Return zero extra build requirements for wheel builds."""
    _ = config_settings
    return []


def get_requires_for_build_editable(config_settings: dict[str, Any] | None = None) -> list[str]:
    """Return zero extra build requirements for editable installs."""
    _ = config_settings
    return []


def _record_line(arcname: str, data: bytes) -> str:
    """Format a PEP 376 RECORD entry (`path,sha256=<urlsafe-b64>,<size>`)."""
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"{arcname},sha256={b64},{len(data)}"


def _write_dist_info(zf: zipfile.ZipFile, records: list[str]) -> None:
    """Write standard `METADATA`, `WHEEL`, `entry_points.txt`, and `RECORD` into `zf`."""
    files = {
        f"{DIST_INFO}/METADATA": (
            f"Metadata-Version: 2.1\n"
            f"Name: {PKG_NAME}\n"
            f"Version: {PKG_VERSION}\n"
            f"Summary: Classical DIP pipeline for Underwater Image Enhancement\n"
            f"Requires-Python: >=3.10\n"
        ).encode("utf-8"),
        f"{DIST_INFO}/WHEEL": (
            "Wheel-Version: 1.0\n"
            "Generator: _local_backend\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8"),
        f"{DIST_INFO}/entry_points.txt": ("[console_scripts]\nuie = uie.cli:main\n").encode(
            "utf-8"
        ),
    }
    for arcname, content in files.items():
        zf.writestr(arcname, content)
        records.append(_record_line(arcname, content))

    record_arc = f"{DIST_INFO}/RECORD"
    records.append(f"{record_arc},,")
    zf.writestr(record_arc, ("\n".join(records) + "\n").encode("utf-8"))


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Build a PEP 660 editable wheel containing `uie.pth` pointing to `src/` and repo root."""
    _ = (config_settings, metadata_directory)
    repo_root = Path(__file__).resolve().parent
    src_dir = (repo_root / "src").resolve()
    wheel_name = f"{PKG_NAME}-{PKG_VERSION}-0.editable-py3-none-any.whl"
    wheel_path = Path(wheel_directory) / wheel_name

    pth_bytes = f"{src_dir.as_posix()}\n{repo_root.as_posix()}\n".encode("utf-8")
    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("uie.pth", pth_bytes)
        records.append(_record_line("uie.pth", pth_bytes))
        _write_dist_info(zf, records)
    return wheel_name


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Build a standard pure-Python wheel bundling `src/uie`."""
    _ = (config_settings, metadata_directory)
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    wheel_name = f"{PKG_NAME}-{PKG_VERSION}-py3-none-any.whl"
    wheel_path = Path(wheel_directory) / wheel_name

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted((src_dir / "uie").rglob("*.py")):
            rel = py_file.relative_to(src_dir).as_posix()
            data = py_file.read_bytes()
            zf.writestr(rel, data)
            records.append(_record_line(rel, data))
        _write_dist_info(zf, records)
    return wheel_name
