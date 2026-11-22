"""Dataset verification utility for UIEB (`raw-890`, `reference-890`, `challenging-60`).

References:
    ARCHITECTURE.md §3 (Repository layout); TASKS.md T-004.

Viva notes:
    Before generating the fixed tuning and test splits, we verify that the local UIEB
    dataset has all 890 raw images, 890 matching reference images with identical
    filenames, and 60 challenging reference-free images.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXPECTED_PAIRED_COUNT = 890
EXPECTED_CHALLENGING_COUNT = 60


@dataclass
class DatasetReport:
    """Summary of local UIEB dataset verification."""

    root: Path
    raw_dir: Path
    ref_dir: Path
    challenging_dir: Path
    raw_ids: list[str]
    ref_ids: list[str]
    challenging_ids: list[str]
    missing_in_ref: list[str]
    missing_in_raw: list[str]
    is_valid: bool
    message: str


def _list_image_names(folder: Path) -> list[str]:
    """Return sorted image filenames in `folder`."""
    if not folder.exists() or not folder.is_dir():
        return []
    names = [
        p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(names)


def verify_uieb_dataset(
    data_root: str | Path = "data/raw/UIEB",
    strict_counts: bool = True,
) -> DatasetReport:
    """Verify UIEB folder layout, counts, and 1-to-1 raw/reference filename pairing."""
    root = Path(data_root)
    raw_dir = root / "raw-890"
    ref_dir = root / "reference-890"
    challenging_dir = root / "challenging-60"

    if not root.exists():
        return DatasetReport(
            root=root,
            raw_dir=raw_dir,
            ref_dir=ref_dir,
            challenging_dir=challenging_dir,
            raw_ids=[],
            ref_ids=[],
            challenging_ids=[],
            missing_in_ref=[],
            missing_in_raw=[],
            is_valid=False,
            message=f"UIEB root directory not found: {root}",
        )

    for subdir in (raw_dir, ref_dir, challenging_dir):
        if not subdir.exists():
            return DatasetReport(
                root=root,
                raw_dir=raw_dir,
                ref_dir=ref_dir,
                challenging_dir=challenging_dir,
                raw_ids=[],
                ref_ids=[],
                challenging_ids=[],
                missing_in_ref=[],
                missing_in_raw=[],
                is_valid=False,
                message=f"Missing required UIEB subdirectory: {subdir}",
            )

    raw_ids = _list_image_names(raw_dir)
    ref_ids = _list_image_names(ref_dir)
    challenging_ids = _list_image_names(challenging_dir)

    raw_set = set(raw_ids)
    ref_set = set(ref_ids)
    missing_in_ref = sorted(raw_set - ref_set)
    missing_in_raw = sorted(ref_set - raw_set)

    problems: list[str] = []
    if missing_in_ref:
        problems.append(f"{len(missing_in_ref)} raw images have no matching reference")
    if missing_in_raw:
        problems.append(f"{len(missing_in_raw)} reference images have no matching raw image")
    if strict_counts:
        if len(raw_ids) != EXPECTED_PAIRED_COUNT:
            problems.append(f"raw-890 count is {len(raw_ids)}, expected {EXPECTED_PAIRED_COUNT}")
        if len(ref_ids) != EXPECTED_PAIRED_COUNT:
            problems.append(
                f"reference-890 count is {len(ref_ids)}, expected {EXPECTED_PAIRED_COUNT}"
            )
        if len(challenging_ids) != EXPECTED_CHALLENGING_COUNT:
            problems.append(
                f"challenging-60 count is {len(challenging_ids)}, "
                f"expected {EXPECTED_CHALLENGING_COUNT}"
            )
    else:
        if len(raw_ids) == 0:
            problems.append("raw-890 contains 0 images")
        if len(challenging_ids) == 0:
            problems.append("challenging-60 contains 0 images")

    is_valid = len(problems) == 0
    msg = (
        f"UIEB dataset valid: {len(raw_ids)} paired images, "
        f"{len(challenging_ids)} challenging images."
        if is_valid
        else "UIEB dataset check failed: " + "; ".join(problems)
    )
    return DatasetReport(
        root=root,
        raw_dir=raw_dir,
        ref_dir=ref_dir,
        challenging_dir=challenging_dir,
        raw_ids=raw_ids,
        ref_ids=ref_ids,
        challenging_ids=challenging_ids,
        missing_in_ref=missing_in_ref,
        missing_in_raw=missing_in_raw,
        is_valid=is_valid,
        message=msg,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_dataset.py`."""
    parser = argparse.ArgumentParser(description="Verify local UIEB dataset layout and counts.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset directory (default: data/raw/UIEB).",
    )
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Allow non-standard counts (for small test mocks) while still checking pairing.",
    )
    args = parser.parse_args(argv)
    report = verify_uieb_dataset(args.data_root, strict_counts=not args.no_strict_counts)
    if report.is_valid:
        print(report.message)
        return 0
    print(f"ERROR: {report.message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
