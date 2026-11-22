"""Command-line interface for the Underwater Image Enhancement (`uie`) package.

References:
    ARCHITECTURE.md §5.10 (`cli.py`); DESIGN.md §2.2 (Command-line interface); TASKS.md T-006.

Viva notes:
    A single argparse CLI entry point (`python -m uie <command>`) unifies every stage
    of the project: dataset split verification (`splits`), single/batch enhancement
    (`enhance`), benchmark evaluation (`eval`), parameter tuning (`sweep`), ablation
    studies (`ablation`), runtime profiling (`timing`), and figure generation (`figures`).
    Every command prints the output directory and 10-character configuration hash so
    every run is self-documenting.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from uie.config import PipelineConfig, config_hash, load_config

logger = logging.getLogger("uie")


def _default_config_path() -> Path | None:
    """Return `configs/final.yaml` if it exists, else `configs/default.yaml` if present.

    Checks both the current working directory and the repository root relative to this module
    so running `python -m uie ...` from outside the repository directory works seamlessly.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    for base in (Path.cwd(), repo_root):
        final_path = base / "configs" / "final.yaml"
        if final_path.exists():
            return final_path
    for base in (Path.cwd(), repo_root):
        default_path = base / "configs" / "default.yaml"
        if default_path.exists():
            return default_path
    return None


def _parse_set_overrides(items: list[str] | None) -> dict[str, Any]:
    """Parse repeated `--set key=value` CLI arguments into an overrides dictionary."""
    overrides: dict[str, Any] = {}
    if not items:
        return overrides
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected KEY=VALUE format")
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            raise ValueError(f"Empty key in --set override {item!r}")
        overrides[key] = val
    return overrides


def _add_common_config_args(parser: argparse.ArgumentParser) -> None:
    """Add `--config`, `--set`, and `--verbose` arguments to a subcommand parser."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config file (defaults to configs/final.yaml or configs/default.yaml).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Dotted config override (e.g. --set enhance.clahe.clip_limit=3.0). May be repeated.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging and full tracebacks on error.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `uie` argparse parser and all subcommands per DESIGN.md §2.2."""
    parser = argparse.ArgumentParser(
        prog="uie",
        description="Underwater Image Enhancement — Classical DIP Pipeline CLI",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    # 1. splits
    p_splits = subparsers.add_parser(
        "splits",
        help="Create or verify the fixed UIEB split files.",
    )
    p_splits.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split creation (default: 42).",
    )
    p_splits.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset root (default: data/raw/UIEB).",
    )
    p_splits.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Output folder for split files (default: data/splits).",
    )
    _add_common_config_args(p_splits)

    # 2. enhance
    p_enhance = subparsers.add_parser(
        "enhance",
        help="Enhance a single image or a folder of images.",
    )
    p_enhance.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input image file or directory.",
    )
    p_enhance.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for enhanced image(s).",
    )
    p_enhance.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Save intermediate stage images (<id>__<stage>.png).",
    )
    _add_common_config_args(p_enhance)

    # 3. eval
    p_eval = subparsers.add_parser(
        "eval",
        help="Evaluate enhancement methods on a dataset split.",
    )
    p_eval.add_argument(
        "--split",
        choices=["tune", "test", "challenging"],
        required=True,
        help="Dataset split to evaluate.",
    )
    p_eval.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated method keys or 'all' (default: all).",
    )
    p_eval.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under results/ (default: YYYYMMDD_<split>_<hash>).",
    )
    p_eval.add_argument(
        "--save-outputs",
        choices=["all", "showcase", "none"],
        default="showcase",
        help="Which enhanced output images to save (default: showcase).",
    )
    p_eval.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for metric evaluation (default: 1).",
    )
    p_eval.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming an existing metrics_raw.csv.",
    )
    p_eval.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset root (default: data/raw/UIEB).",
    )
    p_eval.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Path to split files directory (default: data/splits).",
    )
    p_eval.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory for evaluation run folders (default: results).",
    )
    _add_common_config_args(p_eval)

    # 4. sweep
    p_sweep = subparsers.add_parser(
        "sweep",
        help="Run a one-at-a-time parameter sweep on the tune split.",
    )
    p_sweep.add_argument(
        "--param",
        type=str,
        default="all",
        help="Dotted config parameter key or 'all' (default: all).",
    )
    p_sweep.add_argument(
        "--values",
        nargs="+",
        default=None,
        help="Parameter values to sweep (uses DEFAULT_SWEEPS if --param all or omitted).",
    )
    p_sweep.add_argument(
        "--split",
        choices=["tune"],
        default="tune",
        help="Dataset split for sweeps (restricted to 'tune').",
    )
    p_sweep.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under results/.",
    )
    p_sweep.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset root (default: data/raw/UIEB).",
    )
    p_sweep.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Path to split files directory (default: data/splits).",
    )
    p_sweep.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory for sweep run folders (default: results).",
    )
    _add_common_config_args(p_sweep)

    # 5. ablation
    p_ablation = subparsers.add_parser(
        "ablation",
        help="Run ablation study variants on a split.",
    )
    p_ablation.add_argument(
        "--split",
        choices=["tune", "test"],
        default="test",
        help="Split to run ablation on (default: test).",
    )
    p_ablation.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under results/.",
    )
    p_ablation.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset root (default: data/raw/UIEB).",
    )
    p_ablation.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Path to split files directory (default: data/splits).",
    )
    p_ablation.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory for ablation run folders (default: results).",
    )
    _add_common_config_args(p_ablation)

    # 6. timing
    p_timing = subparsers.add_parser(
        "timing",
        help="Run serial runtime benchmarks per stage and resolution.",
    )
    p_timing.add_argument(
        "--images",
        type=int,
        default=20,
        help="Number of images to benchmark (default: 20).",
    )
    p_timing.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed repetitions per image (default: 3).",
    )
    p_timing.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under results/.",
    )
    p_timing.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/UIEB"),
        help="Path to UIEB dataset root (default: data/raw/UIEB).",
    )
    p_timing.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Path to split files directory (default: data/splits).",
    )
    p_timing.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory for timing run folders (default: results).",
    )
    _add_common_config_args(p_timing)

    # 7. figures
    p_figures = subparsers.add_parser(
        "figures",
        help="Build all report figures and Markdown tables from recorded CSVs.",
    )
    p_figures.add_argument(
        "--results",
        type=Path,
        action="append",
        required=True,
        help="Path(s) to results/<run_name> folder(s).",
    )
    _add_common_config_args(p_figures)

    return parser


def _load_cli_config(args: argparse.Namespace) -> PipelineConfig:
    """Load the active configuration with any `--config` path and `--set` overrides."""
    cfg_path = getattr(args, "config", None) or _default_config_path()
    overrides = _parse_set_overrides(getattr(args, "overrides", None))
    if hasattr(args, "seed") and args.command == "splits" and args.seed is not None:
        overrides["seed"] = args.seed
    return load_config(cfg_path, overrides=overrides)


def _handle_splits(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    """Execute the `uie splits` subcommand."""
    from scripts.make_splits import create_splits

    paths = create_splits(
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        seed=cfg.seed,
    )
    for name, path in paths.items():
        print(f"Split {name}: {path}")
    print(f"Output directory: {args.splits_dir} | config_hash: {config_hash(cfg)}")
    return 0


def _handle_enhance(
    args: argparse.Namespace,
    cfg: PipelineConfig,
    argv: list[str] | None,
) -> int:
    """Execute the `uie enhance` subcommand on a single image file or a directory of images."""
    from uie.io_utils import load_image, resize_max_side, save_image
    from uie.pipeline import UnderwaterEnhancer
    from uie.run_info import write_run_info

    in_path: Path = args.input
    out_dir: Path = args.output
    save_inter: bool = bool(args.save_intermediates)

    if not in_path.exists():
        print(f"ERROR: Input path not found: {in_path}", file=sys.stderr)
        return 1

    single_mode = in_path.is_file()
    if single_mode:
        candidates = [in_path]
    elif in_path.is_dir():
        candidates = sorted(p for p in in_path.iterdir() if p.is_file())
        if not candidates:
            print(f"ERROR: Input directory contains no files: {in_path}", file=sys.stderr)
            return 1
    else:
        print(f"ERROR: Unsupported input path: {in_path}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_info(out_dir, cfg, argv=argv)
    enhancer = UnderwaterEnhancer(cfg)

    succeeded = 0
    warnings_count = 0

    for item_path in candidates:
        try:
            raw_img = load_image(item_path)
            proc_img = resize_max_side(raw_img, max_side=cfg.io.max_side)
            result = enhancer.enhance(proc_img, return_intermediates=save_inter)

            stem = item_path.stem
            out_img_path = out_dir / f"{stem}.png"
            save_image(out_img_path, result.output)

            if save_inter:
                for stage_key, stage_arr in result.intermediates.items():
                    inter_path = out_dir / f"{stem}__{stage_key}.png"
                    save_image(inter_path, stage_arr)

            succeeded += 1
        except (FileNotFoundError, ValueError, OSError) as exc:
            warnings_count += 1
            msg = f"WARN  skipping unreadable/invalid file={item_path.name}  reason={exc}"
            logger.warning(msg)
            print(msg, file=sys.stderr)

    print(
        f"Enhanced {succeeded}/{len(candidates)} image(s) (warnings={warnings_count}). "
        f"Output directory: {out_dir} | config_hash: {config_hash(cfg)}"
    )

    if single_mode and succeeded == 0:
        return 1
    if not single_mode and succeeded == 0:
        return 1
    return 0


def _build_run_dir(
    results_root: Path,
    run_name: str | None,
    split_or_tag: str,
    cfg: PipelineConfig,
) -> Path:
    """Resolve `results/<run_name>` or generate `YYYYMMDD_<split_or_tag>_<hash>`."""
    import datetime

    if run_name:
        return results_root / run_name
    today = datetime.datetime.now().strftime("%Y%m%d")
    return results_root / f"{today}_{split_or_tag}_{config_hash(cfg)}"


def _handle_eval(
    args: argparse.Namespace,
    cfg: PipelineConfig,
    argv: list[str] | None,
) -> int:
    """Execute the `uie eval` subcommand."""
    from uie.evaluation.runner import evaluate

    out_dir = _build_run_dir(args.results_root, args.run_name, args.split, cfg)
    df = evaluate(
        methods=args.methods,
        split=args.split,
        cfg=cfg,
        out_dir=out_dir,
        save_outputs=args.save_outputs,
        workers=args.workers,
        resume=not args.no_resume,
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        argv=argv,
        show_progress=False,
    )
    summary_md = out_dir / "summary.md"
    if summary_md.exists():
        print(summary_md.read_text(encoding="utf-8"))
    print(
        f"Evaluated {len(df)} rows. Output directory: {out_dir} | config_hash: {config_hash(cfg)}"
    )
    return 0


def _handle_sweep(
    args: argparse.Namespace,
    cfg: PipelineConfig,
    argv: list[str] | None,
) -> int:
    """Execute the `uie sweep` subcommand on the `tune` split."""
    from uie.evaluation.sweep import DEFAULT_SWEEPS, run_all_default_sweeps, run_sweep
    from uie.run_info import write_run_info

    out_dir = _build_run_dir(args.results_root, args.run_name, f"{args.split}_sweep", cfg)
    write_run_info(out_dir, cfg, argv=argv)

    if args.param == "all":
        results = run_all_default_sweeps(
            cfg=cfg,
            out_dir=out_dir,
            split=args.split,
            data_root=args.data_root,
            splits_dir=args.splits_dir,
            show_progress=False,
        )
        print(f"Completed {len(results)} parameter sweeps.")
    else:
        values = args.values if args.values is not None else DEFAULT_SWEEPS.get(args.param)
        if not values:
            raise ValueError(f"No sweep values provided for {args.param!r}")
        df = run_sweep(
            param=args.param,
            values=values,
            cfg=cfg,
            out_dir=out_dir,
            split=args.split,
            data_root=args.data_root,
            splits_dir=args.splits_dir,
            show_progress=False,
        )
        print(df.to_string(index=False))

    print(f"Output directory: {out_dir} | config_hash: {config_hash(cfg)}")
    return 0


def _handle_ablation(
    args: argparse.Namespace,
    cfg: PipelineConfig,
    argv: list[str] | None,
) -> int:
    """Execute the `uie ablation` subcommand."""
    from uie.evaluation.ablation import run_ablation

    out_dir = _build_run_dir(args.results_root, args.run_name, f"{args.split}_ablation", cfg)
    abl_df = run_ablation(
        split=args.split,
        cfg=cfg,
        out_dir=out_dir,
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        argv=argv,
        show_progress=False,
    )
    if not abl_df.empty:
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
        avail_cols = [c for c in cols if c in abl_df.columns]
        print(abl_df[avail_cols].to_string(index=False))
    print(f"Output directory: {out_dir} | config_hash: {config_hash(cfg)}")
    return 0


def _handle_timing(
    args: argparse.Namespace,
    cfg: PipelineConfig,
    argv: list[str] | None,
) -> int:
    """Execute the `uie timing` subcommand serially across `{256, 512, 768, 1024}` px."""
    from uie.io_utils import list_split, load_image
    from uie.metrics.timing import benchmark_resolutions
    from uie.run_info import write_run_info

    raw_dir = Path(args.data_root) / "raw-890"
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"UIEB raw-890 directory not found: {raw_dir}. "
            f"Place UIEB in {args.data_root} before running `uie timing`."
        )

    tune_split = Path(args.splits_dir) / "tune_100.txt"
    if tune_split.exists():
        img_names = list_split(tune_split, root=raw_dir)[: args.images]
    else:
        img_names = sorted(
            p.name
            for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )[: args.images]

    if not img_names:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    loaded_imgs = [load_image(raw_dir / name) for name in img_names]
    out_dir = _build_run_dir(args.results_root, args.run_name, "timing", cfg)
    write_run_info(out_dir, cfg, argv=argv)

    df_timing = benchmark_resolutions(
        loaded_imgs,
        cfg=cfg,
        repeats=args.repeats,
        warmup=1,
    )
    csv_path = out_dir / "timing.csv"
    df_timing.to_csv(csv_path, index=False)
    piv = df_timing.pivot(index="stage", columns="max_side", values="median_ms")
    print(piv.round(2).to_string())
    print(f"Output directory: {out_dir} | config_hash: {config_hash(cfg)}")
    return 0


def _handle_figures(
    args: argparse.Namespace,
    cfg: PipelineConfig,
) -> int:
    """Execute the `uie figures` subcommand (`T-801`, `T-802`)."""
    from uie.evaluation.report import generate_all_figures

    results_dirs = [Path(p) for p in args.results]
    created = generate_all_figures(results_dirs=results_dirs)
    fig_dir = results_dirs[0] / "figures"
    print(f"Generated {len(created)} figure(s) and captions in {fig_dir}:")
    for key, path in sorted(created.items()):
        print(f"  {key}: {path}")
    print(f"Output directory: {fig_dir} | config_hash: {config_hash(cfg)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point returning exit codes: 0 (success), 1 (runtime error), 2 (bad args)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return code

    log_level = logging.DEBUG if getattr(args, "verbose", False) else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        cfg = _load_cli_config(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "splits":
            return _handle_splits(args, cfg)
        if args.command == "enhance":
            return _handle_enhance(args, cfg, argv=argv)
        if args.command == "eval":
            return _handle_eval(args, cfg, argv=argv)
        if args.command == "sweep":
            return _handle_sweep(args, cfg, argv=argv)
        if args.command == "ablation":
            return _handle_ablation(args, cfg, argv=argv)
        if args.command == "timing":
            return _handle_timing(args, cfg, argv=argv)
        if args.command == "figures":
            return _handle_figures(args, cfg)

        out_hint = getattr(args, "output", None) or getattr(args, "run_name", None) or "results"
        print(
            f"Command '{args.command}' is not implemented yet. "
            f"Output folder: {out_hint} | config_hash: {config_hash(cfg)}"
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "verbose", False):
            logger.exception("Unhandled error in command '%s'", args.command)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
