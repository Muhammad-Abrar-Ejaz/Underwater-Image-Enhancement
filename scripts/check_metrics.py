"""Metric sanity suite and resolution timing verification script for Phase 6 (`T-605`).

Evaluates all 6 deterministic synthetic underwater scenarios across 6 pipeline stages:
  1. Degraded Input (`raw`)
  2. Colour-Corrected Output (`color_corrected`)
  3. Branch A (`branch_clahe`: custom CLAHE-LAB + gamma=0.9)
  4. Branch B (`branch_udcp`: custom UDCP + guided filter)
  5. Multi-Scale Pyramid-Fused Output (`fused`)
  6. Final Sharpened Output (`sharpened` / `output`)

For full-reference metrics (`MSE`, `PSNR`, `SSIM` with `data_range=1.0`), uses the exact
synthetic clean source image (`clean_96x128` for scenarios 1-4 and 6; `clean_96x128 * 0.55`
or `clean_96x128` documented explicitly for scenario 5 `Low-light dark`) as reference.
Also computes all no-reference metrics (`UICM`, `UISM`, `UIConM`, `UIQM`, `UCIQE` plus
`sigma_c`, `con_l`, `mu_s`, `Entropy`, `Average Gradient`) and runs `benchmark_resolutions`
at `{256, 512, 768, 1024}` px.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
from uie import UnderwaterEnhancer, load_config  # noqa: E402
from uie.metrics import (  # noqa: E402
    average_gradient,
    benchmark_resolutions,
    entropy,
    get_machine_info,
    mse,
    psnr,
    ssim,
    uciqe_components,
    uiqm,
)


def run_metric_sanity_suite(
    out_dir: str | Path = "results/dev",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run T-605 metric sanity suite across all 6 synthetic scenarios and 6 stages."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config("configs/default.yaml")
    enhancer = UnderwaterEnhancer(cfg)

    clean_base = make_clean_pattern(height=96, width=128, seed=cfg.seed)
    cases = [
        (
            "1. Blue-green cast",
            clean_base,
            BETA_BLUEGREEN,
            BG_BLUEGREEN,
            0.008,
            0.004,
            cfg.seed + 1,
        ),
        ("2. Deep blue cast", clean_base, BETA_DEEP_BLUE, BG_DEEP_BLUE, 0.008, 0.002, cfg.seed + 2),
        (
            "3. Turbid green",
            clean_base,
            BETA_TURBID_GREEN,
            BG_TURBID_GREEN,
            0.010,
            0.005,
            cfg.seed + 3,
        ),
        ("4. Dense hazy veil", clean_base, BETA_HAZY, BG_HAZY, 0.005, 0.002, cfg.seed + 4),
        (
            "5. Low-light dark",
            clean_base * np.float32(0.55),
            BETA_DARK,
            BG_DARK,
            0.012,
            0.004,
            cfg.seed + 5,
        ),
        (
            "6. Heavy marine snow",
            clean_base,
            BETA_SHALLOW_SPECKLE,
            BG_SHALLOW_SPECKLE,
            0.010,
            0.020,
            cfg.seed + 6,
        ),
    ]

    rows: list[dict[str, object]] = []
    degraded_inputs: list[np.ndarray] = []

    for scenario_name, src_for_deg, beta, bg, n_std, sp_prob, s_seed in cases:
        degraded, _ = synthesize_underwater(
            src_for_deg,
            beta=beta,
            bg_light=bg,
            noise_std=n_std,
            speckle_prob=sp_prob,
            seed=s_seed,
        )
        degraded_inputs.append(degraded)
        res = enhancer.enhance(degraded, return_intermediates=True)

        stage_pairs = [
            ("1_degraded_input", degraded),
            ("2_color_corrected", res.intermediates["color_corrected"]),
            ("3_branch_A_clahe", res.intermediates["branch_clahe"]),
            ("4_branch_B_udcp", res.intermediates["branch_udcp"]),
            ("5_pyramid_fused", res.intermediates["fused"]),
            ("6_final_sharpened", res.output),
        ]

        # Note on full-reference ground truth:
        # We use `clean_base` (the well-exposed clean test pattern `clean_96x128`) as the
        # full-reference target across all 6 scenarios so that for Scenario 5 (`Low-light dark`,
        # which was dimmed by `0.55` before underwater attenuation), recovery toward a
        # well-exposed clean scene is measured consistently against `clean_base`.
        ref_img = clean_base

        for stage_name, st_img in stage_pairs:
            m_val = mse(ref_img, st_img, data_range=1.0)
            p_val = psnr(ref_img, st_img, data_range=1.0)
            s_val = ssim(ref_img, st_img, data_range=1.0)

            u_dict = uiqm(st_img)
            uc_dict = uciqe_components(st_img, con_l_mode="tail_mean_1pct", sat_mode="paper_cl")
            ent_val = entropy(st_img)
            ag_val = average_gradient(st_img)
            clip_hi = float(np.mean(st_img >= 0.999) * 100.0)
            clip_lo = float(np.mean(st_img <= 0.001) * 100.0)

            rows.append(
                {
                    "scenario": scenario_name,
                    "stage": stage_name,
                    "reference_used": "clean_96x128_seed42",
                    "mse_01": m_val,
                    "psnr_db": p_val,
                    "ssim": s_val,
                    "uicm": u_dict["uicm"],
                    "uism": u_dict["uism"],
                    "uiconm": u_dict["uiconm"],
                    "uiqm": u_dict["uiqm"],
                    "sigma_c": uc_dict["sigma_c"],
                    "con_l": uc_dict["con_l"],
                    "mu_s": uc_dict["mu_s"],
                    "uciqe": uc_dict["uciqe"],
                    "entropy": ent_val,
                    "avg_gradient": ag_val,
                    "clip_hi_pct": clip_hi,
                    "clip_lo_pct": clip_lo,
                }
            )

    df_metrics = pd.DataFrame(rows)
    csv_path = target_dir / "metric_sanity_6scenes.csv"
    df_metrics.to_csv(csv_path, index=False)

    print(
        "Phase 6 Metric Sanity Suite Across 6 Synthetic Scenarios x 6 Stages (NOT for reporting):"
    )
    print("Full-reference target: clean_96x128_seed42 (data_range=1.0)")
    print("=" * 124)
    for scenario_name, _, _, _, _, _, _ in cases:
        sub = df_metrics[df_metrics["scenario"] == scenario_name]
        print(f"\n--- {scenario_name} ---")
        for _, r in sub.iterrows():
            st_str = str(r["stage"])
            m_v = float(r["mse_01"])
            p_v = float(r["psnr_db"])
            s_v = float(r["ssim"])
            uq_v = float(r["uiqm"])
            ucm_v = float(r["uicm"])
            usm_v = float(r["uism"])
            ucn_v = float(r["uiconm"])
            ucq_v = float(r["uciqe"])
            sc_v = float(r["sigma_c"])
            cl_v = float(r["con_l"])
            ms_v = float(r["mu_s"])
            h_v = float(r["entropy"])
            ag_v = float(r["avg_gradient"])
            ch_v = float(r["clip_hi_pct"])
            print(
                f"  {st_str:<20} | MSE={m_v:.4f} PSNR={p_v:5.2f}dB SSIM={s_v:.3f} "
                f"| UIQM={uq_v:.3f} (UICM={ucm_v:5.2f} UISM={usm_v:.3f} UIConM={ucn_v:.3f}) "
                f"| UCIQE={ucq_v:.3f} (σc={sc_v:.3f} conL={cl_v:.3f} μs={ms_v:.3f}) "
                f"| H={h_v:.2f} ∇={ag_v:.4f} | clipHi={ch_v:.1f}%"
            )

    print("\n" + "=" * 124)
    print("Mean Metrics Across All 6 Synthetic Scenarios by Stage:")
    mean_by_stage = (
        df_metrics.groupby("stage", sort=False)[
            [
                "mse_01",
                "psnr_db",
                "ssim",
                "uicm",
                "uism",
                "uiconm",
                "uiqm",
                "uciqe",
                "entropy",
                "avg_gradient",
                "clip_hi_pct",
            ]
        ]
        .mean()
        .reset_index()
    )
    print(mean_by_stage.to_string(index=False))

    # Resolution timing benchmark at {256, 512, 768, 1024} on 2 synthetic images
    print("\n" + "=" * 124)
    print(f"Serial Resolution Timing Benchmark (CPU: {get_machine_info()}):")
    df_timing = benchmark_resolutions(
        degraded_inputs[:2],
        cfg=cfg,
        resolutions=(256, 512, 768, 1024),
        repeats=3,
        warmup=1,
    )
    timing_path = target_dir / "timing_dev_resolutions.csv"
    df_timing.to_csv(timing_path, index=False)

    piv = df_timing.pivot(index="stage", columns="max_side", values="median_ms")
    print(piv.round(2).to_string())
    return df_metrics, df_timing


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_metrics.py`."""
    parser = argparse.ArgumentParser(
        description="Run Phase 6 metric sanity suite and timing check."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/dev"),
        help="Output folder for dev metric sanity CSVs (default: results/dev).",
    )
    args = parser.parse_args(argv)
    run_metric_sanity_suite(out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
