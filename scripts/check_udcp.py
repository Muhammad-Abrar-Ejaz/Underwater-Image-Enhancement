"""Visual and numerical verification script for Phase 2 UDCP dehazing (T-204).

Runs Phase 1 preprocessing (`denoise` -> `red_channel_compensation` -> `gray_world`)
followed by Branch B (`udcp_dehaze`) on 6 contrasting synthetic underwater scenes
(or 6 real UIEB images if available), saves a 6x5 comparison grid
(`Colour-Corrected Input C`, `Dark Channel (G,B)`, `Raw Transmission t_raw`,
`Refined Transmission t`, `UDCP Dehazed J`) to `results/dev/udcp_check.png`,
and prints contrast, transmission smoothness, and clipping diagnostics for `docs/MEMORY.md`.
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
from uie.enhancement import udcp_dehaze  # noqa: E402
from uie.preprocessing import denoise, gray_world, red_channel_compensation  # noqa: E402


def _mean_tv(arr_2d: np.ndarray) -> float:
    """Compute mean isotropic total-variation gradient of a 2-D map."""
    dy = np.abs(np.diff(arr_2d, axis=0))
    dx = np.abs(np.diff(arr_2d, axis=1))
    return float(0.5 * (np.mean(dy) + np.mean(dx)))


def run_udcp_check(
    output_path: str | Path = "results/dev/udcp_check.png",
    uieb_raw_dir: str | Path = "data/raw/UIEB/raw-890",
) -> Path:
    """Run Phase 2 UDCP dehazing on 6 scenes, save 6x5 visual strip, and print diagnostics."""
    cfg = load_config("configs/default.yaml")
    samples = _collect_inputs(Path(uieb_raw_dir), seed=cfg.seed)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(13.5, 2.1 * n_rows), dpi=150)
    col_titles = [
        "1. Input to UDCP (C)",
        "2. Dark Channel (G,B)",
        "3. Raw Trans. (t_raw)",
        "4. Refined Trans. (t)",
        "5. UDCP Dehazed (J)",
    ]

    print("Phase 2 UDCP Visual & Numerical Check (Synthetic Dev Check):")
    print("-" * 110)
    for row_idx, (label, img_raw) in enumerate(samples):
        # Per ARCHITECTURE.md §1, Branch B starts from the colour-corrected image C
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

        dehazed_j, info = udcp_dehaze(img_c, cfg)
        dark = info["dark"]
        t_raw = info["t_raw"]
        t_ref = info["t"]
        b_vec = info["B"]

        # Column 0: Colour-corrected input C
        ax0 = axes[row_idx, 0]
        ax0.imshow(np.clip(img_c, 0.0, 1.0))
        ax0.set_ylabel(label, fontsize=9, fontweight="bold")
        std_c = float(np.std(luminance(img_c)))
        mean_c = float(np.mean(luminance(img_c)))
        ax0.set_xlabel(f"μ_L:{mean_c:.2f} σ_L:{std_c:.3f}", fontsize=8)

        # Column 1: Dark channel (G,B)
        ax1 = axes[row_idx, 1]
        ax1.imshow(dark, cmap="gray", vmin=0.0, vmax=1.0)
        ax1.set_xlabel(
            f"mean:{float(np.mean(dark)):.2f} max:{float(np.max(dark)):.2f}",
            fontsize=8,
        )

        # Column 2: Raw transmission t_raw (viridis)
        ax2 = axes[row_idx, 2]
        ax2.imshow(t_raw, cmap="viridis", vmin=0.0, vmax=1.0)
        tv_raw = _mean_tv(t_raw)
        ax2.set_xlabel(
            f"range:[{float(np.min(t_raw)):.2f},{float(np.max(t_raw)):.2f}] TV:{tv_raw:.4f}",
            fontsize=8,
        )

        # Column 3: Refined transmission t (viridis)
        ax3 = axes[row_idx, 3]
        ax3.imshow(t_ref, cmap="viridis", vmin=0.0, vmax=1.0)
        tv_ref = _mean_tv(t_ref)
        ax3.set_xlabel(
            f"range:[{float(np.min(t_ref)):.2f},{float(np.max(t_ref)):.2f}] TV:{tv_ref:.4f}",
            fontsize=8,
        )

        # Column 4: Dehazed output J
        ax4 = axes[row_idx, 4]
        ax4.imshow(np.clip(dehazed_j, 0.0, 1.0))
        std_j = float(np.std(luminance(dehazed_j)))
        mean_j = float(np.mean(luminance(dehazed_j)))
        clip_lo = float(np.mean(dehazed_j <= 0.001) * 100.0)
        clip_hi = float(np.mean(dehazed_j >= 0.999) * 100.0)
        ax4.set_xlabel(
            f"μ_L:{mean_j:.2f} σ_L:{std_j:.3f} clip0:{clip_lo:.1f}%",
            fontsize=8,
        )

        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        b_tuple = tuple(round(float(v), 3) for v in b_vec)
        has_nan = bool(np.any(np.isnan(dehazed_j)))
        pct_gain = 100.0 * (std_j - std_c) / max(std_c, 1e-6)
        print(
            f"{label:<22} | B={b_tuple} | σ_L: {std_c:.3f} -> {std_j:.3f} "
            f"(+{pct_gain:.1f}%) | μ_L: {mean_c:.3f} -> {mean_j:.3f} "
            f"| t_mean={float(np.mean(t_ref)):.3f} | clip_lo={clip_lo:.2f}% clip_hi={clip_hi:.2f}% "
            f"| NaN={has_nan}"
        )

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("-" * 110)
    print(f"Saved UDCP visual strip to: {out_file}")
    return out_file


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_udcp.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 UDCP visual check and save results/dev/udcp_check.png."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev/udcp_check.png"),
        help="Output path for UDCP visual strip (default: results/dev/udcp_check.png).",
    )
    args = parser.parse_args(argv)
    run_udcp_check(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
