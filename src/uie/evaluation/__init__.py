"""Evaluation runner, parameter sweeps, ablation, statistical analysis, and report generation."""

from uie.evaluation.ablation import ABLATION_METHODS, compute_ablation_deltas, run_ablation
from uie.evaluation.report import (
    EXPORT_DPI,
    METHOD_COLORS,
    generate_all_figures,
    verify_markdown_matches_csv,
)
from uie.evaluation.runner import RAW_CSV_COLUMNS, evaluate, resolve_methods_list
from uie.evaluation.stats import (
    HIGHER_IS_BETTER,
    METRIC_COLUMNS,
    METRIC_DECIMALS,
    format_summary_markdown,
    summarize,
    wilcoxon_table,
    win_rate,
)
from uie.evaluation.sweep import DEFAULT_SWEEPS, run_all_default_sweeps, run_sweep

__all__ = [
    "ABLATION_METHODS",
    "DEFAULT_SWEEPS",
    "EXPORT_DPI",
    "HIGHER_IS_BETTER",
    "METHOD_COLORS",
    "METRIC_COLUMNS",
    "METRIC_DECIMALS",
    "RAW_CSV_COLUMNS",
    "compute_ablation_deltas",
    "evaluate",
    "format_summary_markdown",
    "generate_all_figures",
    "resolve_methods_list",
    "run_ablation",
    "run_all_default_sweeps",
    "run_sweep",
    "summarize",
    "verify_markdown_matches_csv",
    "wilcoxon_table",
    "win_rate",
]
