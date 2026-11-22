"""Ablation study evaluation runner and delta calculator (`src/uie/evaluation/ablation.py`).

References:
    ARCHITECTURE.md §5.9 (`ablation.py`); DESIGN.md §2.4, §3.4 (`F09`); TASKS.md T-706.

Viva notes:
    An ablation study removes or replaces one component of the proposed pipeline at a time
    to prove that each stage earns its complexity. We evaluate the full `proposed` pipeline
    alongside all eight `abl_*` variants (`abl_no_denoise`, `abl_no_redcomp`, `abl_no_grayworld`,
    `abl_no_clahe_branch`, `abl_no_udcp_branch`, `abl_naive_blend`, `abl_avg_blend`,
    `abl_no_sharpen`) on the same split and compute the signed difference
    `delta_<metric> = mean(abl_variant) - mean(proposed)` for every metric. If removing a
    stage lowers PSNR/SSIM/UIQM, `delta` is negative, directly quantifying how much that
    stage contributes to the full pipeline.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from uie.baselines import ABLATION_OVERRIDES, METHOD_DISPLAY_NAMES
from uie.config import PipelineConfig
from uie.evaluation.runner import evaluate
from uie.evaluation.stats import METRIC_COLUMNS, summarize

ABLATION_METHODS: tuple[str, ...] = ("proposed", *ABLATION_OVERRIDES.keys())


def compute_ablation_deltas(summary_df: pd.DataFrame, ref_method: str = "proposed") -> pd.DataFrame:
    """Compute per-variant metric means, stds, and signed deltas (`variant - proposed`)."""
    if summary_df.empty or ref_method not in summary_df["method"].values:
        return pd.DataFrame()

    ref_row = summary_df[summary_df["method"] == ref_method].iloc[0]
    rows: list[dict[str, Any]] = []

    for _, row in summary_df.iterrows():
        m_key = str(row["method"])
        entry: dict[str, Any] = {
            "method": m_key,
            "display_name": str(row.get("display_name", METHOD_DISPLAY_NAMES.get(m_key, m_key))),
            "is_reference": m_key == ref_method,
            "n_images": int(row["n_images"]),
        }
        for col in METRIC_COLUMNS:
            m_val = row.get(f"{col}_mean", float("nan"))
            s_val = row.get(f"{col}_std", float("nan"))
            r_val = ref_row.get(f"{col}_mean", float("nan"))
            entry[f"{col}_mean"] = m_val
            entry[f"{col}_std"] = s_val
            if (
                pd.notna(m_val)
                and pd.notna(r_val)
                and math.isfinite(float(m_val))
                and math.isfinite(float(r_val))
            ):
                entry[f"{col}_delta_vs_proposed"] = float(m_val) - float(r_val)
            else:
                entry[f"{col}_delta_vs_proposed"] = float("nan")
        rows.append(entry)

    return pd.DataFrame(rows)


def run_ablation(
    split: str,
    cfg: PipelineConfig,
    out_dir: str | Path,
    data_root: str | Path = "data/raw/UIEB",
    splits_dir: str | Path = "data/splits",
    save_outputs: str = "none",
    resume: bool = True,
    argv: list[str] | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run `proposed` and all 8 `abl_*` variants on `split` and write `ablation.csv`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_df = evaluate(
        methods=list(ABLATION_METHODS),
        split=split,
        cfg=cfg,
        out_dir=target_dir,
        save_outputs=save_outputs,
        workers=1,
        resume=resume,
        data_root=data_root,
        splits_dir=splits_dir,
        argv=argv,
        show_progress=show_progress,
    )
    summary_df = summarize(raw_df)
    ablation_df = compute_ablation_deltas(summary_df, ref_method="proposed")
    if not ablation_df.empty:
        ablation_df.to_csv(target_dir / "ablation.csv", index=False)
    return ablation_df
