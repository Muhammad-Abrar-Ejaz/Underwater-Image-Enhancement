"""Batch evaluation runner (`evaluate`) for dataset splits and method comparisons (`runner.py`).

References:
    ARCHITECTURE.md §5.9 (`runner.py`); DESIGN.md §2.2, §2.3, §2.4;
    RULES.md §7 (Reproducibility rules); TASKS.md T-702.

Viva notes:
    `evaluate()` executes a list of enhancement methods across a dataset split (`tune`,
    `test`, or `challenging`), computing both full-reference metrics (`MSE`, `PSNR`, `SSIM`
    with `data_range=1.0`) and no-reference metrics (`UIQM`, `UCIQE`, `entropy`,
    `average_gradient`) plus wall-clock execution time (`time_ms`). It appends every
    `(image_id, method)` result row immediately to `metrics_raw.csv`, allowing interrupted
    runs to resume seamlessly without recomputing completed pairs, and catches per-image
    exceptions (`status="error"`) so a single corrupt file never aborts a 790-image run.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from uie.baselines import CANONICAL_BASELINES, build_methods
from uie.config import PipelineConfig, config_hash
from uie.evaluation.stats import (
    format_summary_markdown,
    summarize,
    wilcoxon_table,
)
from uie.io_utils import list_split, load_image, load_pair, resize_max_side, save_image
from uie.metrics.noref import average_gradient, entropy, uciqe, uiqm
from uie.run_info import write_run_info

logger = logging.getLogger("uie.evaluation.runner")

RAW_CSV_COLUMNS: tuple[str, ...] = (
    "run_name",
    "split",
    "image_id",
    "method",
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
    "status",
    "error",
)

SPLIT_FILE_MAP: dict[str, str] = {
    "tune": "tune_100.txt",
    "tune_100": "tune_100.txt",
    "test": "test_790.txt",
    "test_790": "test_790.txt",
    "challenging": "challenging_60.txt",
    "challenging_60": "challenging_60.txt",
}


def resolve_methods_list(
    methods: list[str] | str,
    cfg: PipelineConfig,
    include_ablations: bool = False,
) -> list[str]:
    """Expand `'all'` or comma-separated method keys against `build_methods(cfg)`."""
    registry = build_methods(cfg, include_ablations=True)
    if isinstance(methods, str):
        tokens = [t.strip() for t in methods.split(",") if t.strip()]
    else:
        tokens = []
        for item in methods:
            tokens.extend(t.strip() for t in str(item).split(",") if t.strip())

    if not tokens or tokens == ["all"]:
        if include_ablations:
            return list(registry.keys())
        return list(CANONICAL_BASELINES)

    resolved: list[str] = []
    for tok in tokens:
        if tok == "all":
            for k in CANONICAL_BASELINES:
                if k not in resolved:
                    resolved.append(k)
        elif tok not in registry:
            raise ValueError(f"Unknown method key {tok!r}; valid keys: {sorted(registry.keys())}")
        elif tok not in resolved:
            resolved.append(tok)
    return resolved


def _resolve_split_and_dirs(
    split: str,
    data_root: Path,
    splits_dir: Path,
) -> tuple[str, Path, Path, Path | None, set[str]]:
    """Resolve split file path, raw directory, reference directory (if paired), and showcase set."""
    split_filename = SPLIT_FILE_MAP.get(split, f"{split}.txt")
    split_path = splits_dir / split_filename
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. "
            f"Run `python -m uie splits` after placing UIEB in {data_root}."
        )

    is_challenging = split in ("challenging", "challenging_60")
    if is_challenging:
        raw_dir = data_root / "challenging-60"
        ref_dir: Path | None = None
    else:
        raw_dir = data_root / "raw-890"
        ref_dir = data_root / "reference-890"

    showcase_path = splits_dir / "showcase.txt"
    showcase_ids: set[str] = set()
    if showcase_path.exists():
        showcase_ids = set(list_split(showcase_path))

    return split, split_path, raw_dir, ref_dir, showcase_ids


def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a single dictionary row matching `RAW_CSV_COLUMNS` to `csv_path`."""
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(RAW_CSV_COLUMNS))
        if not file_exists:
            writer.writeheader()
        clean_row: dict[str, Any] = {}
        for col in RAW_CSV_COLUMNS:
            val = row.get(col, "")
            if isinstance(val, float) and math.isnan(val):
                clean_row[col] = ""
            else:
                clean_row[col] = val
        writer.writerow(clean_row)


def _input_fingerprint(
    split_path: Path, raw_dir: Path, ref_dir: Path | None, image_ids: list[str]
) -> str:
    """Fingerprint the split and input file metadata to prevent stale resumed evaluations."""
    digest = hashlib.sha256(split_path.read_bytes())
    for image_id in image_ids:
        for directory in (raw_dir, ref_dir):
            if directory is None:
                continue
            path = directory / image_id
            stat = path.stat() if path.exists() else None
            record = (
                (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
                if stat
                else (str(path.resolve()), None, None)
            )
            digest.update(repr(record).encode("utf-8"))
    return digest.hexdigest()


def hashlib_sha1(arr: np.ndarray) -> bytes:
    """Return a 20-byte SHA-1 digest of a contiguous numpy array."""
    return hashlib.sha1(np.ascontiguousarray(arr).view(np.uint8)).digest()


def _precompute_ref_ssim_stats(
    ref_img: np.ndarray,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Precompute `float64` reference channel means and variances for exact 11x11 Gaussian SSIM."""
    x_f = np.clip(ref_img.astype(np.float64, copy=False), 0.0, 1.0)
    truncate = 5.0 / 1.5
    ch_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for c in range(x_f.shape[2]):
        x_c = x_f[:, :, c]
        mu_x = gaussian_filter(x_c, sigma=1.5, truncate=truncate, mode="reflect")
        mu_x_sq = mu_x * mu_x
        sigma_x_sq = np.maximum(
            gaussian_filter(x_c * x_c, sigma=1.5, truncate=truncate, mode="reflect") - mu_x_sq,
            0.0,
        )
        ch_stats.append((x_c, mu_x, mu_x_sq, sigma_x_sq))
    return x_f, ch_stats


def _fast_exact_fullref(
    x_f: np.ndarray,
    ref_ch_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    enh_img: np.ndarray,
) -> tuple[float, float, float]:
    """Compute exact `(mse, psnr, ssim)` with `data_range=1.0` using precomputed `ref_img` stats."""
    y_f = np.clip(enh_img.astype(np.float64, copy=False), 0.0, 1.0)
    diff = x_f - y_f
    val_mse = float(np.mean(diff * diff, dtype=np.float64))
    val_psnr = float("inf") if val_mse == 0.0 else float(10.0 * math.log10(1.0 / val_mse))

    truncate = 5.0 / 1.5
    c1 = 1e-4  # (0.01 * 1.0)^2
    c2 = 9e-4  # (0.03 * 1.0)^2
    radius = 5
    h, w = y_f.shape[:2]
    crop = h > 2 * radius and w > 2 * radius

    ch_scores: list[float] = []
    for c, (x_c, mu_x, mu_x_sq, sigma_x_sq) in enumerate(ref_ch_stats):
        y_c = y_f[:, :, c]
        mu_y = gaussian_filter(y_c, sigma=1.5, truncate=truncate, mode="reflect")
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_y_sq = np.maximum(
            gaussian_filter(y_c * y_c, sigma=1.5, truncate=truncate, mode="reflect") - mu_y_sq,
            0.0,
        )
        sigma_xy = gaussian_filter(x_c * y_c, sigma=1.5, truncate=truncate, mode="reflect") - mu_xy
        ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
            (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        )
        if crop:
            ch_scores.append(
                float(np.mean(ssim_map[radius : h - radius, radius : w - radius], dtype=np.float64))
            )
        else:
            ch_scores.append(float(np.mean(ssim_map, dtype=np.float64)))

    return val_mse, val_psnr, float(np.mean(ch_scores, dtype=np.float64))


def _evaluate_image_methods_worker(
    task: tuple[
        str,
        str,
        str,
        Path,
        Path | None,
        Path,
        PipelineConfig,
        list[str],
        bool,
    ],
) -> tuple[str, list[dict[str, Any]], int]:
    """Evaluate `pending_methods` on one `img_id` using `_PerImageStageCache`."""
    from uie.evaluation.sweep import _PerImageStageCache

    cv2.setNumThreads(1)
    (
        img_id,
        run_name,
        split,
        raw_dir,
        ref_dir,
        target_dir,
        cfg,
        pending_methods,
        should_save_img,
    ) = task

    rows: list[dict[str, Any]] = []
    warnings_count = 0
    raw_img: np.ndarray | None = None
    ref_img: np.ndarray | None = None
    load_err: str | None = None

    try:
        if ref_dir is not None:
            raw_img, ref_img = load_pair(
                raw_dir / img_id,
                ref_dir / img_id,
                max_side=cfg.io.max_side,
            )
        else:
            raw_img = resize_max_side(
                load_image(raw_dir / img_id),
                max_side=cfg.io.max_side,
            )
    except Exception as exc:  # noqa: BLE001
        load_err = str(exc)

    if load_err is not None or raw_img is None:
        for m_key in pending_methods:
            warnings_count += 1
            err_row: dict[str, Any] = {col: "" for col in RAW_CSV_COLUMNS}
            err_row.update(
                {
                    "run_name": run_name,
                    "split": split,
                    "image_id": img_id,
                    "method": m_key,
                    "status": "error",
                    "error": load_err or "load_error",
                }
            )
            rows.append(err_row)
        return img_id, rows, warnings_count

    ref_precomp = _precompute_ref_ssim_stats(ref_img) if ref_img is not None else None
    stage_cache = _PerImageStageCache(raw_img)
    metrics_by_array_digest: dict[bytes, dict[str, Any]] = {}

    for m_key in pending_methods:
        try:
            enh_img, elapsed_ms = stage_cache.run_method(m_key, cfg)
            arr_digest = (
                bytes(enh_img.data[:64])
                + bytes(enh_img.data[enh_img.nbytes // 2 : enh_img.nbytes // 2 + 64])
                + hashlib_sha1(enh_img)
            )
            if arr_digest in metrics_by_array_digest:
                cached_m = metrics_by_array_digest[arr_digest]
            else:
                if ref_precomp is not None:
                    val_mse: float | str
                    val_psnr: float | str
                    val_ssim: float | str
                    val_mse, val_psnr, val_ssim = _fast_exact_fullref(
                        ref_precomp[0], ref_precomp[1], enh_img
                    )
                else:
                    val_mse = ""
                    val_psnr = ""
                    val_ssim = ""

                u_scores = uiqm(enh_img)
                val_uciqe = uciqe(enh_img)
                val_ent = entropy(enh_img)
                val_ag = average_gradient(enh_img)
                cached_m = {
                    "mse": val_mse,
                    "psnr": val_psnr,
                    "ssim": val_ssim,
                    "uicm": u_scores["uicm"],
                    "uism": u_scores["uism"],
                    "uiconm": u_scores["uiconm"],
                    "uiqm": u_scores["uiqm"],
                    "uciqe": val_uciqe,
                    "entropy": val_ent,
                    "avg_gradient": val_ag,
                }
                metrics_by_array_digest[arr_digest] = cached_m

            for m_val in (
                cached_m["uiqm"],
                cached_m["uciqe"],
                cached_m["entropy"],
                cached_m["avg_gradient"],
            ):
                if isinstance(m_val, float) and math.isnan(m_val):
                    warnings_count += 1

            if should_save_img:
                out_img_path = target_dir / "images" / m_key / f"{Path(img_id).stem}.png"
                save_image(out_img_path, enh_img)

            row = {
                "run_name": run_name,
                "split": split,
                "image_id": img_id,
                "method": m_key,
                **cached_m,
                "time_ms": elapsed_ms,
                "status": "ok",
                "error": "",
            }
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            warnings_count += 1
            err_row = {col: "" for col in RAW_CSV_COLUMNS}
            err_row.update(
                {
                    "run_name": run_name,
                    "split": split,
                    "image_id": img_id,
                    "method": m_key,
                    "status": "error",
                    "error": str(exc),
                }
            )
            rows.append(err_row)

    return img_id, rows, warnings_count


def evaluate(
    methods: list[str] | str,
    split: str,
    cfg: PipelineConfig,
    out_dir: str | Path,
    save_outputs: str = "showcase",
    workers: int = 1,
    resume: bool = True,
    data_root: str | Path = "data/raw/UIEB",
    splits_dir: str | Path = "data/splits",
    argv: list[str] | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Evaluate `methods` on `split`, write `metrics_raw.csv` + summaries, and return DataFrame."""
    cfg.validate()
    if save_outputs not in ("all", "showcase", "none"):
        raise ValueError(f"save_outputs must be 'all', 'showcase', or 'none', got {save_outputs!r}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    run_name = target_dir.name

    method_keys = resolve_methods_list(methods, cfg)

    _, split_path, raw_dir, ref_dir, showcase_ids = _resolve_split_and_dirs(
        split=split,
        data_root=Path(data_root),
        splits_dir=Path(splits_dir),
    )
    image_ids = list_split(split_path, root=raw_dir)
    if not showcase_ids and image_ids:
        showcase_ids = set(image_ids[:12])

    raw_csv_path = target_dir / "metrics_raw.csv"
    hash_path = target_dir / "config_hash.txt"
    active_hash = config_hash(cfg)
    fingerprint_path = target_dir / "input_fingerprint.txt"
    active_fingerprint = _input_fingerprint(split_path, raw_dir, ref_dir, image_ids)

    completed_pairs: set[tuple[str, str]] = set()
    if resume and raw_csv_path.exists() and raw_csv_path.stat().st_size > 0:
        if hash_path.exists():
            recorded_hash = hash_path.read_text(encoding="utf-8").strip()
            if recorded_hash and recorded_hash != active_hash:
                raise ValueError(
                    f"Cannot resume evaluation in {target_dir}: existing config_hash "
                    f"{recorded_hash!r} does not match active config_hash {active_hash!r}. "
                    f"Use a new --run-name or pass --no-resume."
                )
        existing_df = pd.read_csv(raw_csv_path)
        if "split" in existing_df.columns and not existing_df.empty:
            recorded_splits = set(existing_df["split"].astype(str).unique())
            if recorded_splits != {split}:
                raise ValueError(
                    f"Cannot resume evaluation in {target_dir}: existing split "
                    f"{recorded_splits!r} does not match requested split {split!r}."
                )
        if (
            not fingerprint_path.exists()
            or fingerprint_path.read_text(encoding="utf-8").strip() != active_fingerprint
        ):
            raise ValueError(
                f"Cannot resume evaluation in {target_dir}: input fingerprint changed or missing. "
                "Use a new --run-name or pass --no-resume."
            )
        required_columns = {"image_id", "method", "status", "split"}
        if not required_columns.issubset(existing_df.columns):
            raise ValueError(f"Cannot resume evaluation in {target_dir}: missing CSV columns")
        if existing_df.duplicated(["image_id", "method"]).any():
            raise ValueError(
                f"Cannot resume evaluation in {target_dir}: duplicate image/method rows"
            )
        if not set(existing_df["image_id"].astype(str)).issubset(set(image_ids)):
            raise ValueError(f"Cannot resume evaluation in {target_dir}: unknown image IDs")
        if not set(existing_df["status"].astype(str)).issubset({"ok", "error"}):
            raise ValueError(f"Cannot resume evaluation in {target_dir}: unknown row status")
        successful = existing_df[existing_df["status"] == "ok"]
        completed_pairs = set(
            zip(successful["image_id"].astype(str), successful["method"].astype(str))
        )
        if len(successful) != len(existing_df):
            successful.to_csv(raw_csv_path, index=False)
    elif not resume and raw_csv_path.exists():
        raw_csv_path.unlink()

    fingerprint_path.write_text(active_fingerprint + "\n", encoding="utf-8")
    write_run_info(target_dir, cfg, argv=argv)

    tasks_to_run: list[
        tuple[
            str,
            str,
            str,
            Path,
            Path | None,
            Path,
            PipelineConfig,
            list[str],
            bool,
        ]
    ] = []
    for img_id in image_ids:
        pending_methods = [m_k for m_k in method_keys if (img_id, m_k) not in completed_pairs]
        if not pending_methods:
            continue
        should_save = save_outputs == "all" or (
            save_outputs == "showcase" and img_id in showcase_ids
        )
        tasks_to_run.append(
            (
                img_id,
                run_name,
                split,
                raw_dir,
                ref_dir,
                target_dir,
                cfg,
                pending_methods,
                should_save,
            )
        )

    warnings_count = 0
    # Use multi-process parallelism automatically on large real-dataset runs (> 15 images)
    effective_workers = (
        workers
        if workers > 1
        else (min(6, max(1, (os.cpu_count() or 2) // 2)) if len(tasks_to_run) > 15 else 1)
    )
    pbar = tqdm(
        total=len(tasks_to_run),
        desc=f"eval | {split}",
        disable=not show_progress,
        leave=False,
    )

    if len(tasks_to_run) <= 15 or effective_workers <= 1:
        for task in tasks_to_run:
            _, img_rows, w_cnt = _evaluate_image_methods_worker(task)
            warnings_count += w_cnt
            for r_dict in img_rows:
                if r_dict["status"] == "error":
                    print(
                        f"WARN  error  image={r_dict['image_id']}  "
                        f"method={r_dict['method']}  error={r_dict['error']}"
                    )
                _append_csv_row(raw_csv_path, r_dict)
            pbar.update(1)
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            fut_map = {
                pool.submit(_evaluate_image_methods_worker, task): task[0] for task in tasks_to_run
            }
            for fut in as_completed(fut_map):
                _, img_rows, w_cnt = fut.result()
                warnings_count += w_cnt
                for r_dict in img_rows:
                    if r_dict["status"] == "error":
                        print(
                            f"WARN  error  image={r_dict['image_id']}  "
                            f"method={r_dict['method']}  error={r_dict['error']}"
                        )
                    _append_csv_row(raw_csv_path, r_dict)
                pbar.update(1)

    pbar.close()

    full_df = pd.read_csv(raw_csv_path) if raw_csv_path.exists() else pd.DataFrame()
    if not full_df.empty:
        # Sort deterministically by (image_id order in split file, method order)
        img_order = {img_id: idx for idx, img_id in enumerate(image_ids)}
        m_order = {m_k: idx for idx, m_k in enumerate(method_keys)}
        if {"image_id", "method"}.issubset(full_df.columns) and len(full_df) > 1:
            full_df["_i_ord"] = full_df["image_id"].map(lambda x: img_order.get(str(x), 999999))
            full_df["_m_ord"] = full_df["method"].map(lambda x: m_order.get(str(x), 999999))
            full_df = full_df.sort_values(["_i_ord", "_m_ord"]).drop(columns=["_i_ord", "_m_ord"])
            full_df.to_csv(raw_csv_path, index=False)

        summary_df = summarize(full_df)
        summary_df.to_csv(target_dir / "summary.csv", index=False)

        md_table = format_summary_markdown(
            summary_df,
            split=split,
            config_hash_str=config_hash(cfg),
            max_side=cfg.io.max_side,
        )
        (target_dir / "summary.md").write_text(md_table, encoding="utf-8")

        stats_df = wilcoxon_table(full_df, ref="proposed")
        if not stats_df.empty:
            stats_df.to_csv(target_dir / "stats.csv", index=False)

    if warnings_count > 0:
        logger.warning("Evaluation completed with %d warning(s).", warnings_count)

    return full_df
