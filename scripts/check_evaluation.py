"""Synthetic development verification script for Phase 7 evaluation infrastructure (`T-701..T-708`).

Creates a temporary synthetic dataset workspace containing all 6 deterministic synthetic
underwater scenarios paired with `clean_96x128_seed42`, runs `evaluate(methods="all")`
(all 8 canonical methods) and `run_ablation()` (`proposed` + all 8 `abl_*` variants),
and writes development verification tables to `results/dev/eval_baselines_synthetic/`
and `results/dev/eval_ablation_synthetic/`.
Note: Strictly a synthetic development verification check, NEVER reported as final UIEB results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.check_preprocessing import _collect_inputs  # noqa: E402
from scripts.make_synthetic import make_clean_pattern  # noqa: E402
from uie.config import load_config  # noqa: E402
from uie.evaluation.ablation import run_ablation  # noqa: E402
from uie.evaluation.runner import evaluate  # noqa: E402
from uie.io_utils import save_image  # noqa: E402


def run_synthetic_eval_verification(out_root: str | Path = "results/dev") -> None:
    """Run Phase 7 `evaluate` and `run_ablation` on the 6 synthetic scenes."""
    base_dir = Path(out_root)
    synth_uieb = base_dir / "_synth_uieb_workspace"
    raw_dir = synth_uieb / "raw-890"
    ref_dir = synth_uieb / "reference-890"
    chal_dir = synth_uieb / "challenging-60"
    splits_dir = base_dir / "_synth_splits"

    cfg = load_config("configs/default.yaml")
    clean_ref = make_clean_pattern(height=96, width=128, seed=cfg.seed)
    samples = _collect_inputs(Path("nonexistent_uieb"), seed=cfg.seed)

    img_ids: list[str] = []
    for idx, (label, degraded_img) in enumerate(samples, start=1):
        slug = label.lower().replace(".", "").replace(" ", "_").replace("-", "_").strip("_")
        fname = f"{idx:02d}_{slug}.png"
        img_ids.append(fname)
        save_image(raw_dir / fname, degraded_img)
        save_image(ref_dir / fname, clean_ref)
        save_image(chal_dir / fname, degraded_img)

    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("tune_100.txt", "test_790.txt", "challenging_60.txt", "showcase.txt"):
        (splits_dir / split_name).write_text("\n".join(img_ids) + "\n", encoding="utf-8")

    # 1. Baseline comparison across all 8 canonical methods
    baselines_out = base_dir / "eval_baselines_synthetic"
    evaluate(
        methods="all",
        split="tune",
        cfg=cfg,
        out_dir=baselines_out,
        save_outputs="none",
        resume=False,
        data_root=synth_uieb,
        splits_dir=splits_dir,
        show_progress=False,
    )
    print("Phase 7 Baselines Comparison on 6 Synthetic Scenes (Synthetic Dev Check Only):")
    print("=" * 115)
    print((baselines_out / "summary.md").read_text(encoding="utf-8"))

    # 2. Ablation study across proposed + 8 abl_* variants
    ablation_out = base_dir / "eval_ablation_synthetic"
    abl_df = run_ablation(
        split="tune",
        cfg=cfg,
        out_dir=ablation_out,
        data_root=synth_uieb,
        splits_dir=splits_dir,
        save_outputs="none",
        resume=False,
        show_progress=False,
    )
    print("\nPhase 7 Ablation Study on 6 Synthetic Scenes (Synthetic Dev Check Only):")
    print("=" * 115)
    cols = [
        "method",
        "psnr_mean",
        "psnr_delta_vs_proposed",
        "ssim_mean",
        "ssim_delta_vs_proposed",
        "uiqm_mean",
        "uiqm_delta_vs_proposed",
        "uciqe_mean",
        "uciqe_delta_vs_proposed",
        "time_ms_mean",
    ]
    print(abl_df[cols].round(4).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/check_evaluation.py`."""
    parser = argparse.ArgumentParser(description="Run Phase 7 evaluation dev verification.")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("results/dev"),
        help="Output root for dev evaluation checks (default: results/dev).",
    )
    args = parser.parse_args(argv)
    run_synthetic_eval_verification(out_root=args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
