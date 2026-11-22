"""Statistical aggregation, win-rates, Wilcoxon tests, and Markdown summary tables (`stats.py`).

References:
    ARCHITECTURE.md §5.9 (`stats.py`); DESIGN.md §3.1, §3.3 (Table design);
    RULES.md §12 (Output and reporting rules); TASKS.md T-708.

Viva notes:
    In experimental computer vision, reporting only the mean of a metric across a dataset can
    be misleading if a few outlier images skew the average. Therefore, `summarize()` computes
    the mean, standard deviation (with infinite PSNR values explicitly capped at 100.0 dB per
    G-011), and median for every method and metric. In addition, `win_rate()` calculates the
    exact percentage of paired test images on which our proposed pipeline outperforms each
    baseline, and `wilcoxon_table()` runs the non-parametric paired Wilcoxon signed-rank test
    (`scipy.stats.wilcoxon`) to quantify whether the paired differences are statistically
    consistent across the dataset (reported descriptively alongside win-rates).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from uie.baselines import CANONICAL_BASELINES, METHOD_DISPLAY_NAMES
from uie.metrics.fullref import PSNR_INF_CAP, cap_psnr_for_mean

METRIC_COLUMNS: tuple[str, ...] = (
    "mse",
    "psnr",
    "ssim",
    "uicm",
    "uism",
    "uiconm",
    "uiqm",
    "uciqe",
    "entropy",
    "avg_gradient",
    "time_ms",
)

# Direction of improvement: True if higher is better, False if lower is better
HIGHER_IS_BETTER: dict[str, bool] = {
    "mse": False,
    "psnr": True,
    "ssim": True,
    "uicm": True,
    "uism": True,
    "uiconm": True,
    "uiqm": True,
    "uciqe": True,
    "entropy": True,
    "avg_gradient": True,
    "time_ms": False,
}

# Decimal formatting rules per DESIGN.md §3.3
METRIC_DECIMALS: dict[str, int] = {
    "mse": 4,
    "psnr": 2,
    "ssim": 3,
    "uicm": 2,
    "uism": 3,
    "uiconm": 3,
    "uiqm": 3,
    "uciqe": 3,
    "entropy": 2,
    "avg_gradient": 4,
    "time_ms": 0,
}

MIN_WILCOXON_SAMPLES = 5


def _method_sort_key(method: str) -> tuple[int, str]:
    """Sort methods in canonical DESIGN.md §3.1 order first, then ablations alphabetically."""
    if method in CANONICAL_BASELINES:
        return (0, f"{CANONICAL_BASELINES.index(method):02d}")
    if method.startswith("abl_"):
        return (1, method)
    return (2, method)


def _clean_metric_series(df: pd.DataFrame, metric: str) -> pd.Series:
    """Extract numeric series for `metric`, capping `+inf` PSNR at `PSNR_INF_CAP` (100 dB)."""
    if metric not in df.columns:
        return pd.Series(dtype=np.float64)
    s = pd.to_numeric(df[metric], errors="coerce")
    if metric == "psnr":
        s = s.apply(lambda v: cap_psnr_for_mean(float(v)) if pd.notna(v) else np.nan)
    else:
        s = s.replace([np.inf, -np.inf], np.nan)
    return s.dropna()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Compute `mean`, `std`, `median`, and `n_valid` per method and metric from `metrics_raw.csv`.

    Only rows with `status == "ok"` (or all rows if `status` column is absent) are aggregated.
    Infinite PSNR values are capped at `PSNR_INF_CAP = 100.0` dB when computing mean/std/median
    per MEMORY.md G-011.
    """
    if df.empty:
        return pd.DataFrame()

    work = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    if work.empty:
        return pd.DataFrame()

    methods = sorted(work["method"].unique(), key=_method_sort_key)
    rows: list[dict[str, Any]] = []

    for m_key in methods:
        sub = work[work["method"] == m_key]
        row: dict[str, Any] = {
            "method": m_key,
            "display_name": METHOD_DISPLAY_NAMES.get(m_key, m_key),
            "n_images": int(len(sub)),
        }
        for col in METRIC_COLUMNS:
            vals = _clean_metric_series(sub, col)
            if len(vals) == 0:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
                row[f"{col}_median"] = np.nan
            else:
                arr = vals.to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.mean(arr))
                row[f"{col}_std"] = float(np.std(arr, ddof=0))
                row[f"{col}_median"] = float(np.median(arr))
        rows.append(row)

    return pd.DataFrame(rows)


def win_rate(
    df: pd.DataFrame,
    a: str,
    b: str,
    metric: str,
) -> float:
    """Compute the percentage `[0, 100]` of paired images on which method `a` beats method `b`.

    Respects metric direction (`HIGHER_IS_BETTER[metric]`). Ties count as 0.5 win.
    Returns `float('nan')` if no paired valid observations exist for `(a, b, metric)`.
    """
    if metric not in HIGHER_IS_BETTER:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {tuple(HIGHER_IS_BETTER)}")
    if df.empty or metric not in df.columns:
        return float("nan")

    work = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    sub_a = work[work["method"] == a][["image_id", metric]].copy()
    sub_b = work[work["method"] == b][["image_id", metric]].copy()

    sub_a[metric] = pd.to_numeric(sub_a[metric], errors="coerce")
    sub_b[metric] = pd.to_numeric(sub_b[metric], errors="coerce")
    if metric == "psnr":
        sub_a[metric] = sub_a[metric].apply(
            lambda v: cap_psnr_for_mean(float(v)) if pd.notna(v) else np.nan
        )
        sub_b[metric] = sub_b[metric].apply(
            lambda v: cap_psnr_for_mean(float(v)) if pd.notna(v) else np.nan
        )

    merged = pd.merge(sub_a, sub_b, on="image_id", suffixes=("_a", "_b")).dropna()
    if merged.empty:
        return float("nan")

    va = merged[f"{metric}_a"].to_numpy(dtype=np.float64)
    vb = merged[f"{metric}_b"].to_numpy(dtype=np.float64)

    if HIGHER_IS_BETTER[metric]:
        wins = np.sum(va > vb) + 0.5 * np.sum(va == vb)
    else:
        wins = np.sum(va < vb) + 0.5 * np.sum(va == vb)

    return float(100.0 * wins / float(len(merged)))


def wilcoxon_table(
    df: pd.DataFrame,
    ref: str = "proposed",
    metrics: tuple[str, ...] = ("psnr", "ssim", "uiqm", "uciqe", "entropy", "avg_gradient"),
) -> pd.DataFrame:
    """Compute paired win-rates and descriptive Wilcoxon signed-rank p-values (`ref` vs others)."""
    if df.empty:
        return pd.DataFrame()

    work = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    methods = [m for m in sorted(work["method"].unique(), key=_method_sort_key) if m != ref]
    if ref not in work["method"].unique() or not methods:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    sub_ref = work[work["method"] == ref]

    for comp_method in methods:
        sub_comp = work[work["method"] == comp_method]
        for metric in metrics:
            if metric not in work.columns:
                continue

            w_rate = win_rate(work, ref, comp_method, metric)
            s_r = sub_ref[["image_id", metric]].copy()
            s_c = sub_comp[["image_id", metric]].copy()
            s_r[metric] = pd.to_numeric(s_r[metric], errors="coerce")
            s_c[metric] = pd.to_numeric(s_c[metric], errors="coerce")
            if metric == "psnr":
                s_r[metric] = s_r[metric].apply(
                    lambda v: cap_psnr_for_mean(float(v)) if pd.notna(v) else np.nan
                )
                s_c[metric] = s_c[metric].apply(
                    lambda v: cap_psnr_for_mean(float(v)) if pd.notna(v) else np.nan
                )

            merged = pd.merge(s_r, s_c, on="image_id", suffixes=("_ref", "_comp")).dropna()
            n_pairs = len(merged)
            p_val = float("nan")
            stat_val = float("nan")
            mean_diff = float("nan")

            if n_pairs > 0:
                vr = merged[f"{metric}_ref"].to_numpy(dtype=np.float64)
                vc = merged[f"{metric}_comp"].to_numpy(dtype=np.float64)
                diffs = vr - vc
                mean_diff = float(np.mean(diffs))

                non_zero_diffs = diffs[np.abs(diffs) > 1e-12]
                if n_pairs >= MIN_WILCOXON_SAMPLES and len(non_zero_diffs) >= MIN_WILCOXON_SAMPLES:
                    try:
                        res = wilcoxon(vr, vc, zero_method="wilcox", alternative="two-sided")
                        stat_val = float(res.statistic)
                        p_val = float(res.pvalue)
                    except ValueError:
                        pass

            rows.append(
                {
                    "reference_method": ref,
                    "compared_method": comp_method,
                    "metric": metric,
                    "n_pairs": int(n_pairs),
                    "win_rate_pct": w_rate,
                    "mean_diff": mean_diff,
                    "wilcoxon_stat": stat_val,
                    "wilcoxon_p_descriptive": p_val,
                }
            )

    return pd.DataFrame(rows)


def format_summary_markdown(
    summary_df: pd.DataFrame,
    split: str = "test",
    config_hash_str: str = "unknown",
    max_side: int = 1024,
) -> str:
    """Format `summary_df` into a publication-ready Markdown table per DESIGN.md §3.3.

    - Shows `mean ± std` with column-specific decimals (`PSNR 2, SSIM 3, UIQM 3, UCIQE 3, time 0`).
    - Bold best value per column, italic second-best value per column.
    - Bold `**Proposed (fusion)**` method name.
    - Missing values shown as `–`, never `0` or `NaN`.
    - Includes caption stating split, image count, resolution rule, config hash, and UIEB caveat.
    """
    if summary_df.empty:
        return "*(No evaluation results available)*\n"

    table_metrics = [
        ("psnr", "PSNR (dB) ↑"),
        ("ssim", "SSIM ↑"),
        ("mse", "MSE ↓"),
        ("uiqm", "UIQM ↑"),
        ("uciqe", "UCIQE ↑"),
        ("entropy", "Entropy ↑"),
        ("avg_gradient", "Avg. Grad. ↑"),
        ("time_ms", "Time (ms) ↓"),
    ]

    # Determine 1st and 2nd best method indices for each column
    best_idx: dict[str, int | None] = {}
    second_idx: dict[str, int | None] = {}

    for m_col, _ in table_metrics:
        mean_col = f"{m_col}_mean"
        if mean_col not in summary_df.columns:
            best_idx[m_col] = None
            second_idx[m_col] = None
            continue
        valid_pairs = [
            (idx, float(val))
            for idx, val in summary_df[mean_col].items()
            if pd.notna(val) and math.isfinite(float(val))
        ]
        if not valid_pairs:
            best_idx[m_col] = None
            second_idx[m_col] = None
            continue
        reverse = HIGHER_IS_BETTER.get(m_col, True)
        ranked = sorted(valid_pairs, key=lambda item: item[1], reverse=reverse)
        best_idx[m_col] = int(ranked[0][0])
        second_idx[m_col] = int(ranked[1][0]) if len(ranked) > 1 else None

    headers = ["Method"] + [label for _, label in table_metrics]
    lines: list[str] = [
        "| " + " | ".join(headers) + " |",
        "|---" + "|---:" * len(table_metrics) + "|",
    ]

    n_imgs = int(summary_df["n_images"].max()) if "n_images" in summary_df.columns else 0

    for row_idx, row in summary_df.iterrows():
        m_key = str(row["method"])
        disp = str(row.get("display_name", METHOD_DISPLAY_NAMES.get(m_key, m_key)))
        if m_key == "proposed" and not disp.startswith("**"):
            disp = f"**{disp}**"

        cells = [disp]
        for m_col, _ in table_metrics:
            mean_v = row.get(f"{m_col}_mean", np.nan)
            std_v = row.get(f"{m_col}_std", np.nan)
            if pd.isna(mean_v) or not math.isfinite(float(mean_v)):
                cells.append("–")
                continue

            dec = METRIC_DECIMALS.get(m_col, 3)
            std_f = 0.0 if pd.isna(std_v) or not math.isfinite(float(std_v)) else float(std_v)
            text = f"{float(mean_v):.{dec}f} ± {std_f:.{dec}f}"

            if int(row_idx) == best_idx.get(m_col):
                text = f"**{text}**"
            elif int(row_idx) == second_idx.get(m_col):
                text = f"*{text}*"
            cells.append(text)

        lines.append("| " + " | ".join(cells) + " |")

    caption = (
        f"\n> **Table caption:** Quantitative comparison on split `{split}` "
        f"(`N = {n_imgs}` images; config hash `{config_hash_str}`). All raw and reference "
        f"images are resized identically so the longest side ≤ `{max_side}` px "
        f"(`cv2.INTER_AREA`, no upscaling) prior to processing. Best value per column is "
        f"shown in **bold**, second-best in *italics*. **UIEB reference caveat:** UIEB "
        f"reference images are human-selected outputs of existing enhancement methods rather "
        f"than physically verified clean ground truth; full-reference metrics (`PSNR`, "
        f"`SSIM`, `MSE`, where infinite `PSNR` is capped at `{PSNR_INF_CAP:.0f}` dB) "
        f"therefore measure agreement with the selected UIEB references rather than physical "
        f"scene restoration. Paired Wilcoxon p-values in `stats.csv` are descriptive.\n"
    )
    return "\n".join(lines) + "\n" + caption
