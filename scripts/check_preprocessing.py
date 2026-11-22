"""Visual verification script for Phase 1 preprocessing (T-104).

Runs `denoise` -> `red_channel_compensation` -> `gray_world` on 6 real UIEB images
(if `data/raw/UIEB/raw-890` exists) or on 6 contrasting synthetic underwater scenes
(if UIEB is unavailable), saves the before/after visual strip to `results/dev/prep_check.png`,
and prints channel mean and clipping statistics for `docs/MEMORY.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.make_synthetic import (  # noqa: E402
    BETA_BLUEGREEN,
    BETA_DARK,
    BETA_DEEP_BLUE,
    BETA_HAZY,
    BETA_SHALLOW_SPECKLE,
    BETA_TURBID_GREEN,
    BG_BLUEGREEN,
    BG_DARK,
    BG_DEEP_BLUE,
    BG_HAZY,
    BG_SHALLOW_SPECKLE,
    BG_TURBID_GREEN,
    make_clean_pattern,
    synthesize_underwater,
)
from uie.config import load_config  # noqa: E402
from uie.io_utils import load_image, resize_max_side  # noqa: E402
from uie.preprocessing import denoise, gray_world, red_channel_compensation  # noqa: E402


def _collect_inputs(uieb_raw_dir: Path, seed: int = 42) -> list[tuple[str, np.ndarray]]:
    """Return 6 (label, image) pairs from UIEB if available, otherwise 6 synthetic variations."""
    if uieb_raw_dir.exists() and uieb_raw_dir.is_dir():
        imgs = sorted(
            p for p in uieb_raw_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if len(imgs) >= 6:
            return [(p.name, resize_max_side(load_image(p), max_side=512)) for p in imgs[:6]]

    clean = make_clean_pattern(height=96, width=128, seed=seed)
    cases = [
        ("1. Blue-green cast", clean, BETA_BLUEGREEN, BG_BLUEGREEN, 0.008, 0.004, seed + 1),
        ("2. Deep blue cast", clean, BETA_DEEP_BLUE, BG_DEEP_BLUE, 0.008, 0.002, seed + 2),
        ("3. Turbid green", clean, BETA_TURBID_GREEN, BG_TURBID_GREEN, 0.010, 0.005, seed + 3),
        ("4. Dense hazy veil", clean, BETA_HAZY, BG_HAZY, 0.005, 0.002, seed + 4),
        (
            "5. Low-light dark",
            clean * np.float32(0.55),
            BETA_DARK,
            BG_DARK,
            0.012,
            0.004,
            seed + 5,
        ),
        (
            "6. Heavy marine snow",
            clean,
            BETA_SHALLOW_SPECKLE,
            BG_SHALLOW_SPECKLE,
            0.010,
            0.020,
            seed + 6,
        ),
    ]
    samples: list[tuple[str, np.ndarray]] = []
    for label, base, beta, bg, n_std, sp_prob, s in cases:
        degraded, _ = synthesize_underwater(
            base,
            beta=beta,
            bg_light=bg,
            noise_std=n_std,
            speckle_prob=sp_prob,
            seed=s,
        )
        samples.append((label, degraded))
    return samples


def run_prep_check(
    output_path: str | Path = "results/dev/prep_check.png",
    uieb_raw_dir: str | Path = "data/raw/UIEB/raw-890",
) -> Path:
    """Run Phase 1 preprocessing on 6 images, save visual strip, and print diagnostics."""
    cfg = load_config("configs/default.yaml")
    samples = _collect_inputs(Path(uieb_raw_dir), seed=cfg.seed)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11.0, 2.0 * n_rows), dpi=150)
    col_titles = [
        "Input (Degraded)",
        "1. Denoised (Median 3x3)",
        "2. Red-Compensated (α=1.0)",
        "3. Gray-World Balanced",
    ]

    print("Stage 1 Preprocessing Visual & Numerical Check (Synthetic Dev Check):")
    print("-" * 92)
    for row_idx, (label, img_in) in enumerate(samples):
        img_den = denoise(
            img_in,
            method=cfg.preprocess.denoise.method,
            ksize=cfg.preprocess.denoise.ksize,
        )
        img_red = red_channel_compensation(
            img_den,
            alpha=cfg.preprocess.red_compensation.alpha,
            only_if_deficient=cfg.preprocess.red_compensation.only_if_deficient,
            compensate_blue=cfg.preprocess.red_compensation.compensate_blue,
        )
        img_gw = gray_world(img_red)

        stages = [img_in, img_den, img_red, img_gw]
        for col_idx, st_img in enumerate(stages):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(st_img, 0.0, 1.0))
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold")
            m_r = float(np.mean(st_img[:, :, 0]))
            m_g = float(np.mean(st_img[:, :, 1]))
            m_b = float(np.mean(st_img[:, :, 2]))
            ax.set_xlabel(f"R:{m_r:.2f} G:{m_g:.2f} B:{m_b:.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

        clip_high = float(np.mean(img_gw >= 0.999) * 100.0)
        clip_low = float(np.mean(img_gw <= 0.001) * 100.0)
        has_nan = bool(np.any(np.isnan(img_gw)))
        in_means = tuple(round(float(np.mean(img_in[:, :, c])), 3) for c in range(3))
        rc_means = tuple(round(float(np.mean(img_red[:, :, c])), 3) for c in range(3))
        gw_means = tuple(round(float(np.mean(img_gw[:, :, c])), 3) for c in range(3))
        print(
            f"{label:<22} | In RGB={in_means} -> RedComp={rc_means} -> GW={gw_means} "
            f"| clip_hi={clip_high:.2f}% clip_lo={clip_low:.2f}% NaN={has_nan}"
        )

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("-" * 92)
    print(f"Saved preprocessing visual strip to: {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_preprocessing.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 1 preprocessing visual check and save results/dev/prep_check.png."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev/prep_check.png"),
        help="Output path for visual comparison strip (default: results/dev/prep_check.png).",
    )
    args = parser.parse_args(argv)
    run_prep_check(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
