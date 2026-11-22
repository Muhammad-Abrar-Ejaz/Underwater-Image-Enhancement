"""Visual and numerical verification script for Phase 4 multi-scale fusion and sharpening (T-405).

Runs the complete two-branch classical pipeline across all 6 synthetic underwater scenarios
(or 6 real UIEB images if available):
  1. Degraded Input -> Colour-Corrected (C)
  2. Branch A (Custom CLAHE-LAB + gamma=0.9) and Branch B (Custom UDCP + guided filter)
  3. Four individual weight maps (Laplacian, Local Contrast, Saliency, Exposedness) and
     normalised per-pixel weight maps (W̄_A, W̄_B)
  4. Naive weighted blend (`fuse_naive`) vs. Multi-scale Laplacian pyramid fusion (`fuse_pyramid`)
  5. Unsharp-mask sharpening (`unsharp_mask`)

Saves the 6x9 comparison figure to `results/dev/fusion_check.png` and prints detailed
quantitative metrics (luminance mean/std, average gradient, weight allocation, seam smoothness,
and clipping) for `docs/MEMORY.md`.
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

from scripts.check_preprocessing import _collect_inputs  # noqa: E402
from uie.color import luminance  # noqa: E402
from uie.config import load_config  # noqa: E402
from uie.enhancement import apply_gamma, clahe_lab, udcp_dehaze  # noqa: E402
from uie.fusion import (  # noqa: E402
    compute_branch_weights,
    fuse_naive,
    fuse_pyramid,
    unsharp_mask,
)
from uie.preprocessing import denoise, gray_world, red_channel_compensation  # noqa: E402


def _avg_gradient(img: np.ndarray) -> float:
    """Compute mean spatial gradient magnitude on luminance."""
    lum = luminance(img).astype(np.float64)
    gy = np.diff(lum, axis=0, append=lum[-1:, :])
    gx = np.diff(lum, axis=1, append=lum[:, -1:])
    return float(np.mean(np.sqrt(0.5 * (gx * gx + gy * gy))))


def run_fusion_check(
    output_path: str | Path = "results/dev/fusion_check.png",
    uieb_raw_dir: str | Path = "data/raw/UIEB/raw-890",
) -> Path:
    """Run Phase 4 fusion & sharpening check on 6 scenes and save `results/dev/fusion_check.png`."""
    cfg = load_config("configs/default.yaml")
    samples = _collect_inputs(Path(uieb_raw_dir), seed=cfg.seed)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 9, figsize=(21.0, 2.2 * n_rows), dpi=150)
    col_titles = [
        "1. Degraded In",
        "2. Colour-Corr (C)",
        "3. Branch A (CLAHE+γ)",
        "4. Branch B (UDCP)",
        "5. Norm. Weight W̄_A",
        "6. Norm. Weight W̄_B",
        "7. Naive Blend",
        "8. Pyramid Fused",
        "9. Sharpened Out",
    ]

    print("Phase 4 Multi-Scale Fusion & Sharpening Visual/Numerical Check (Synthetic Dev Check):")
    print("-" * 130)
    for row_idx, (label, img_raw) in enumerate(samples):
        # Phase 1: Preprocessing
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

        # Phase 3: Branch A (CLAHE-LAB + gamma)
        img_clahe = clahe_lab(
            img_c,
            clip_limit=cfg.enhance.clahe.clip_limit,
            tile_grid=cfg.enhance.clahe.tile_grid,
        )
        branch_a = apply_gamma(img_clahe, gamma=cfg.enhance.clahe.gamma)

        # Phase 2: Branch B (UDCP + guided filter)
        branch_b, _ = udcp_dehaze(img_c, cfg)

        # Phase 4: Weights, Naive Fusion, Pyramid Fusion, Unsharp Mask
        norm_w, breakdowns = compute_branch_weights(
            [branch_a, branch_b],
            sigma=cfg.fusion.exposedness_sigma,
            delta=cfg.fusion.delta,
            coeffs=cfg.fusion.coeffs,
        )
        w_a, w_b = norm_w[0], norm_w[1]

        naive_out = fuse_naive([branch_a, branch_b], [w_a, w_b])
        fused_out = fuse_pyramid([branch_a, branch_b], [w_a, w_b], levels=cfg.fusion.levels)
        sharp_out = unsharp_mask(
            fused_out,
            sigma=cfg.sharpen.sigma,
            amount=cfg.sharpen.amount,
        )

        # Plot 9 columns
        rgb_cols = [
            (0, img_raw),
            (1, img_c),
            (2, branch_a),
            (3, branch_b),
            (6, naive_out),
            (7, fused_out),
            (8, sharp_out),
        ]
        for col_idx, arr in rgb_cols:
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(arr, 0.0, 1.0))
            lum = luminance(arr)
            m_l = float(np.mean(lum))
            s_l = float(np.std(lum))
            if col_idx in (7, 8):
                ag = _avg_gradient(arr)
                ax.set_xlabel(f"μ:{m_l:.2f} σ:{s_l:.3f} ∇:{ag:.3f}", fontsize=7.5)
            else:
                ax.set_xlabel(f"μ_L:{m_l:.2f} σ_L:{s_l:.3f}", fontsize=7.5)

        for col_idx, w_map in ((4, w_a), (5, w_b)):
            ax = axes[row_idx, col_idx]
            ax.imshow(w_map, cmap="viridis", vmin=0.0, vmax=1.0)
            w_min = float(np.min(w_map))
            w_max = float(np.max(w_map))
            ax.set_xlabel(
                f"mean:{float(np.mean(w_map)):.2f} [{w_min:.2f},{w_max:.2f}]",
                fontsize=7.5,
            )

        for col_idx in range(9):
            ax = axes[row_idx, col_idx]
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        mean_wa = float(np.mean(w_a))
        mean_wb = float(np.mean(w_b))
        exp_a = float(np.mean(breakdowns[0]["exposedness"]))
        exp_b = float(np.mean(breakdowns[1]["exposedness"]))
        mu_a = float(np.mean(luminance(branch_a)))
        mu_b = float(np.mean(luminance(branch_b)))
        mu_f = float(np.mean(luminance(fused_out)))
        sig_a = float(np.std(luminance(branch_a)))
        sig_b = float(np.std(luminance(branch_b)))
        sig_f = float(np.std(luminance(fused_out)))
        sig_s = float(np.std(luminance(sharp_out)))
        grad_f = _avg_gradient(fused_out)
        grad_s = _avg_gradient(sharp_out)
        clip_hi = float(np.mean(sharp_out >= 0.999) * 100.0)
        clip_lo = float(np.mean(sharp_out <= 0.001) * 100.0)

        print(
            f"{label:<22} | W̄=(A:{mean_wa:.3f}, B:{mean_wb:.3f}) [Exp A:{exp_a:.2f} B:{exp_b:.2f}] "
            f"| μ_L: A={mu_a:.3f} B={mu_b:.3f} -> Fused={mu_f:.3f} "
            f"| σ_L: A={sig_a:.3f} B={sig_b:.3f} -> Fused={sig_f:.3f} -> Sharp={sig_s:.3f} "
            f"| ∇: {grad_f:.4f}->{grad_s:.4f} | clip={clip_lo:.1f}%/{clip_hi:.1f}%"
        )

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("-" * 130)
    print(f"Saved Phase 4 fusion visual check to: {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_fusion.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 4 fusion visual check and save results/dev/fusion_check.png."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev/fusion_check.png"),
        help="Output path for fusion visual strip (default: results/dev/fusion_check.png).",
    )
    args = parser.parse_args(argv)
    run_fusion_check(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
