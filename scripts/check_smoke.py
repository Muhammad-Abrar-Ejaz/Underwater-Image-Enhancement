"""End-to-end smoke run and visual verification script for Phase 5 (`T-503`).

Runs `UnderwaterEnhancer.enhance(img, return_intermediates=True)` across all 6 synthetic
underwater scenes (or 12 UIEB showcase images if available), saves a 6x6 comparison grid
(`1. Original Input`, `2. Colour-Corrected`, `3. Branch A (CLAHE+γ)`, `4. Branch B (UDCP)`,
`5. Fused (Pyramid)`, `6. Final Sharpened`) to `results/dev/smoke_grid.png`, and prints
end-to-end diagnostics including pre- vs. post-sharpening clipping, colour consistency,
and real per-stage execution timings.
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
from uie import UnderwaterEnhancer, load_config  # noqa: E402
from uie.color import luminance  # noqa: E402


def run_smoke_check(
    output_path: str | Path = "results/dev/smoke_grid.png",
    uieb_raw_dir: str | Path = "data/raw/UIEB/raw-890",
) -> Path:
    """Run `UnderwaterEnhancer` on 6 scenes, save `results/dev/smoke_grid.png`, and log stats."""
    cfg = load_config("configs/default.yaml")
    enhancer = UnderwaterEnhancer(cfg)
    samples = _collect_inputs(Path(uieb_raw_dir), seed=cfg.seed)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 6, figsize=(15.5, 2.2 * n_rows), dpi=150)
    col_titles = [
        "1. Original Input",
        "2. Colour-Corrected (C)",
        "3. Branch A (CLAHE+γ)",
        "4. Branch B (UDCP)",
        "5. Fused (Pyramid)",
        "6. Final Sharpened",
    ]

    print("Phase 5 End-to-End Pipeline Smoke Run & Visual Review (Synthetic Dev Check):")
    print("-" * 126)
    stage_times_accum: dict[str, list[float]] = {}

    for row_idx, (label, img_raw) in enumerate(samples):
        res = enhancer.enhance(img_raw, return_intermediates=True)
        for t_key, t_val in res.timings_ms.items():
            stage_times_accum.setdefault(t_key, []).append(t_val)

        img_cc = res.intermediates["color_corrected"]
        img_ba = res.intermediates["branch_clahe"]
        img_bb = res.intermediates["branch_udcp"]
        img_fu = res.intermediates["fused"]
        img_sh = res.output

        panels = [img_raw, img_cc, img_ba, img_bb, img_fu, img_sh]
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
            clip_hi = float(np.mean(p_img >= 0.999) * 100.0)
            ax.set_xlabel(f"μ:{m_l:.2f} σ:{s_l:.3f} hi:{clip_hi:.1f}%", fontsize=7.8)
            ax.set_xticks([])
            ax.set_yticks([])

        clip_fu_hi = float(np.mean(img_fu >= 0.999) * 100.0)
        clip_sh_hi = float(np.mean(img_sh >= 0.999) * 100.0)
        clip_sh_lo = float(np.mean(img_sh <= 0.001) * 100.0)
        mu_in = float(np.mean(luminance(img_raw)))
        mu_fu = float(np.mean(luminance(img_fu)))
        mu_sh = float(np.mean(luminance(img_sh)))
        sig_in = float(np.std(luminance(img_raw)))
        sig_fu = float(np.std(luminance(img_fu)))
        sig_sh = float(np.std(luminance(img_sh)))
        rgb_sh = tuple(round(float(np.mean(img_sh[:, :, c])), 3) for c in range(3))

        print(
            f"{label:<22} | μ_L: {mu_in:.3f}->{mu_fu:.3f}->{mu_sh:.3f} "
            f"| σ_L: {sig_in:.3f}->{sig_fu:.3f}->{sig_sh:.3f} "
            f"| clip_hi: Fused={clip_fu_hi:.2f}% -> Sharp={clip_sh_hi:.2f}% (lo={clip_sh_lo:.2f}%) "
            f"| Out RGB={rgb_sh} | time={res.timings_ms['total']:.1f}ms"
        )

    print("-" * 126)
    mean_timings = {k: round(float(np.mean(v)), 2) for k, v in stage_times_accum.items()}
    print(f"Mean per-stage timings (ms) on 96x128 synthetic scenes: {mean_timings}")

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Phase 5 smoke grid to: {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_smoke.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 5 end-to-end smoke check and save results/dev/smoke_grid.png."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev/smoke_grid.png"),
        help="Output path for smoke grid (default: results/dev/smoke_grid.png).",
    )
    args = parser.parse_args(argv)
    run_smoke_check(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
