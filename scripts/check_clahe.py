"""Visual and numerical verification script for Phase 3 custom CLAHE + gamma (T-303).

Runs Phase 1 preprocessing (`denoise` -> `red_channel_compensation` -> `gray_world`)
followed by Branch A (`clahe_lab` + `apply_gamma`) across all 6 synthetic underwater
scenarios (or 6 UIEB images if available), compares against OpenCV's reference
`cv2.createCLAHE` on LAB `L` and evaluates high clip limit (`clip_limit = 6.0`) noise
amplification, and saves a 6x5 comparison grid to `results/dev/clahe_check.png`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.check_preprocessing import _collect_inputs  # noqa: E402
from uie.color import lab_to_rgb, luminance, rgb_to_lab  # noqa: E402
from uie.config import load_config  # noqa: E402
from uie.enhancement import apply_gamma, clahe_gray, clahe_lab  # noqa: E402
from uie.preprocessing import denoise, gray_world, red_channel_compensation  # noqa: E402


def _opencv_clahe_lab_ref(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Reference OpenCV CLAHE on CIE-LAB L channel (used strictly for dev verification)."""
    lab = rgb_to_lab(img)
    l8 = np.clip(np.rint(lab[:, :, 0] * 2.55), 0.0, 255.0).astype(np.uint8)
    cv_clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l8_cv = cv_clahe.apply(l8)
    lab_out = lab.copy()
    lab_out[:, :, 0] = l8_cv.astype(np.float32) / np.float32(2.55)
    return lab_to_rgb(lab_out), l8_cv


def run_clahe_check(
    output_path: str | Path = "results/dev/clahe_check.png",
    uieb_raw_dir: str | Path = "data/raw/UIEB/raw-890",
) -> Path:
    """Run Phase 3 Branch A visual check on 6 scenes, save 6x5 strip, and print diagnostics."""
    cfg = load_config("configs/default.yaml")
    samples = _collect_inputs(Path(uieb_raw_dir), seed=cfg.seed)

    clip_lim = cfg.enhance.clahe.clip_limit
    t_grid = cfg.enhance.clahe.tile_grid
    gamma_val = cfg.enhance.clahe.gamma

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(13.8, 2.1 * n_rows), dpi=150)
    col_titles = [
        "1. Degraded Input",
        "2. Colour-Corrected (C)",
        f"3. Custom CLAHE (clip={clip_lim})",
        f"4. Branch A (+γ={gamma_val})",
        "5. OpenCV CLAHE (ref.)",
    ]

    print("Phase 3 Custom CLAHE + Gamma Visual & Numerical Check (Synthetic Dev Check):")
    print("-" * 118)
    for row_idx, (label, img_raw) in enumerate(samples):
        img_den = denoise(
            img_raw,
            method=cfg.preprocess.denoise.method,
            ksize=cfg.preprocess.denoise.ksize,
        )
        img_red = red_channel_compensation(
            img_den,
            alpha=cfg.preprocess.red_compensation.alpha,
            only_if_deficient=cfg.preprocess.red_compensation.only_if_deficient,
            compensate_blue=cfg.preprocess.red_compensation.compensate_blue,
        )
        img_c = gray_world(img_red)

        # Custom CLAHE-LAB and Branch A (+gamma)
        img_clahe = clahe_lab(img_c, clip_limit=clip_lim, tile_grid=t_grid)
        img_branch_a = apply_gamma(img_clahe, gamma=gamma_val)

        # Also compute L8 directly for exact grayscale correlation/MAD vs OpenCV CLAHE
        lab_c = rgb_to_lab(img_c)
        l8_in = np.clip(np.rint(lab_c[:, :, 0] * 2.55), 0.0, 255.0).astype(np.uint8)
        l8_ours = clahe_gray(l8_in, clip_limit=clip_lim, tile_grid=t_grid)
        img_cv_ref, l8_cv = _opencv_clahe_lab_ref(img_c, clip_limit=clip_lim, tile_grid=t_grid)

        corr = float(
            np.corrcoef(l8_ours.astype(np.float64).ravel(), l8_cv.astype(np.float64).ravel())[0, 1]
        )
        mad_l8 = float(np.mean(np.abs(l8_ours.astype(np.float64) - l8_cv.astype(np.float64))))

        # High clip_limit = 6.0 check to measure noise amplification in flat regions (T-303)
        img_clahe_clip6 = clahe_lab(img_c, clip_limit=6.0, tile_grid=t_grid)
        std_clip6 = float(np.std(luminance(img_clahe_clip6)))

        panels = [img_raw, img_c, img_clahe, img_branch_a, img_cv_ref]
        for col_idx, p_img in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(p_img, 0.0, 1.0))
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold")

            lum = luminance(p_img)
            m_l = float(np.mean(lum))
            s_l = float(np.std(lum))
            if col_idx == 4:
                ax.set_xlabel(f"r={corr:.4f} MAD={mad_l8:.2f}/255", fontsize=8)
            else:
                ax.set_xlabel(f"μ_L:{m_l:.2f} σ_L:{s_l:.3f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

        mean_c = float(np.mean(luminance(img_c)))
        std_c = float(np.std(luminance(img_c)))
        mean_cl = float(np.mean(luminance(img_clahe)))
        std_cl = float(np.std(luminance(img_clahe)))
        mean_ba = float(np.mean(luminance(img_branch_a)))
        std_ba = float(np.std(luminance(img_branch_a)))
        clip_hi = float(np.mean(img_branch_a >= 0.999) * 100.0)
        clip_lo = float(np.mean(img_branch_a <= 0.001) * 100.0)
        print(
            f"{label:<22} | μ_L: {mean_c:.3f}->{mean_cl:.3f}->{mean_ba:.3f} "
            f"| σ_L: {std_c:.3f}->{std_cl:.3f}->{std_ba:.3f} (clip6 σ_L={std_clip6:.3f}) "
            f"| vs CV: r={corr:.4f}, MAD={mad_l8:.2f} | clip={clip_lo:.1f}%/{clip_hi:.1f}%"
        )

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("-" * 118)
    print(f"Saved CLAHE visual strip to: {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_clahe.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 3 CLAHE visual check and save results/dev/clahe_check.png."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev/clahe_check.png"),
        help="Output path for CLAHE visual strip (default: results/dev/clahe_check.png).",
    )
    args = parser.parse_args(argv)
    run_clahe_check(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
