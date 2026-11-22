"""Generate fixed, deterministic UIEB split files (`tune_100`, `test_790`, `challenging_60`).

References:
    PRD.md §8 (Data & Split protocol); ARCHITECTURE.md §3, §7; TASKS.md T-004.

Viva notes:
    To prevent test-set leakage during hyper-parameter tuning, the 890 paired UIEB images
    are partitioned once with a fixed random seed (`seed = 42`) into 100 tuning images
    (`tune_100.txt`) and 790 test images (`test_790.txt`). All parameter sweeps run
    exclusively on `tune_100`, and `test_790` remains untouched until final evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow importing from scripts/ or src/ when executed directly
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.check_dataset import verify_uieb_dataset  # noqa: E402
from uie.color import luminance  # noqa: E402
from uie.io_utils import load_image, resize_max_side  # noqa: E402

DEFAULT_TUNE_SIZE = 100
DEFAULT_SHOWCASE_SIZE = 12


def propose_showcase_ids(
    raw_dir: Path,
    test_ids: list[str],
    count: int = DEFAULT_SHOWCASE_SIZE,
) -> list[str]:
    """Select `count` candidate showcase images from `test_ids` spanning diverse underwater casts.

    Categories sampled (2 images each when `count == 12`):
    1. Strongest blue cast (`mean_B - mean_R` highest)
    2. Strongest green cast (`mean_G - mean_R` highest with `mean_G > mean_B`)
    3. Haziest / lowest contrast (lowest luminance standard deviation)
    4. Darkest scenes (lowest mean luminance)
    5. Turbid / medium-low contrast greenish-yellow scenes
    6. Shallow / clear scenes (highest luminance contrast & balanced colour)
    """
    if len(test_ids) <= count:
        return list(test_ids)

    stats: list[dict[str, float | str]] = []
    for img_id in test_ids:
        img = resize_max_side(load_image(raw_dir / img_id), max_side=256)
        mean_r = float(np.mean(img[:, :, 0]))
        mean_g = float(np.mean(img[:, :, 1]))
        mean_b = float(np.mean(img[:, :, 2]))
        lum = luminance(img)
        lum_mean = float(np.mean(lum))
        lum_std = float(np.std(lum))
        stats.append(
            {
                "id": img_id,
                "blue_cast": mean_b - mean_r,
                "green_cast": (mean_g - mean_r) - 0.5 * max(0.0, mean_b - mean_g),
                "hazy": -lum_std,
                "dark": -lum_mean,
                "turbid": mean_g - lum_std,
                "clear": lum_std + mean_r,
            }
        )

    selected: list[str] = []
    categories = ("blue_cast", "green_cast", "hazy", "dark", "turbid", "clear")
    per_cat = max(1, count // len(categories))

    for cat in categories:
        ranked = sorted(stats, key=lambda d: (-float(d[cat]), str(d["id"])))
        picked = 0
        for item in ranked:
            img_id = str(item["id"])
            if img_id not in selected:
                selected.append(img_id)
                picked += 1
                if picked >= per_cat or len(selected) >= count:
                    break
        if len(selected) >= count:
            break

    for img_id in test_ids:
        if len(selected) >= count:
            break
        if img_id not in selected:
            selected.append(img_id)

    return selected[:count]


def create_splits(
    data_root: str | Path = "data/raw/UIEB",
    splits_dir: str | Path = "data/splits",
    seed: int = 42,
    tune_size: int = DEFAULT_TUNE_SIZE,
    showcase_size: int = DEFAULT_SHOWCASE_SIZE,
    strict_counts: bool = True,
) -> dict[str, Path]:
    """Verify UIEB dataset and write deterministic split text files to `splits_dir`."""
    report = verify_uieb_dataset(data_root, strict_counts=strict_counts)
    if not report.is_valid:
        raise FileNotFoundError(report.message)

    all_paired = sorted(report.raw_ids)
    if len(all_paired) <= tune_size:
        raise ValueError(
            f"Cannot sample tune_size={tune_size} from {len(all_paired)} paired images."
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(len(all_paired))
    rng.shuffle(indices)

    tune_idx = sorted(indices[:tune_size].tolist())
    test_idx = sorted(indices[tune_size:].tolist())

    tune_ids = [all_paired[i] for i in tune_idx]
    test_ids = [all_paired[i] for i in test_idx]
    challenging_ids = sorted(report.challenging_ids)
    showcase_ids = propose_showcase_ids(report.raw_dir, test_ids, count=showcase_size)

    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "tune_100": out_dir / "tune_100.txt",
        "test_790": out_dir / "test_790.txt",
        "challenging_60": out_dir / "challenging_60.txt",
        "showcase": out_dir / "showcase.txt",
    }

    paths["tune_100"].write_text("\n".join(tune_ids) + "\n", encoding="utf-8")
    paths["test_790"].write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    paths["challenging_60"].write_text("\n".join(challenging_ids) + "\n", encoding="utf-8")
    paths["showcase"].write_text("\n".join(showcase_ids) + "\n", encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/make_splits.py`."""
    parser = argparse.ArgumentParser(description="Create fixed UIEB dataset split files.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB root directory (default: data/raw/UIEB).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory where split .txt files are written (default: data/splits).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for tune/test partition (default: 42).",
    )
    parser.add_argument(
        "--tune-size",
        type=int,
        default=DEFAULT_TUNE_SIZE,
        help="Number of tuning images (default: 100).",
    )
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Allow non-standard counts for unit tests.",
    )
    args = parser.parse_args(argv)

    try:
        paths = create_splits(
            data_root=args.data_root,
            splits_dir=args.splits_dir,
            seed=args.seed,
            tune_size=args.tune_size,
            strict_counts=not args.no_strict_counts,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for name, path in paths.items():
        print(f"Wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
