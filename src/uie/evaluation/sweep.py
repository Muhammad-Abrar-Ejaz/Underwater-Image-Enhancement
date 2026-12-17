"""One-at-a-time hyper-parameter sweeps on `tune_100` (`src/uie/evaluation/sweep.py`).

References:
    ARCHITECTURE.md §5.9 (`sweep.py`); RULES.md §4 (No test-set tuning); TASKS.md T-703.

Viva notes:
    To prevent test-set over-fitting (`RULES.md` §4 & `D-008`), parameter sweeps are
    strictly restricted to the `tune_100` split (`split="tune"`). Attempting to run a
    sweep on `test` or `test_790` raises a hard `ValueError`. Each parameter in `DEFAULT_SWEEPS`
    is varied one-at-a-time while keeping all other parameters at their baseline default
    values, writing `sweeps/<param>.csv` with mean metrics, mean execution time, and an
    `is_default` marker so quality-versus-runtime trade-offs can be plotted directly (`F10`).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from tqdm import tqdm

from uie.baselines import (
    ABLATION_OVERRIDES,
    global_he_lab,
    opencv_clahe_lab_reference,
)
from uie.color import luminance
from uie.config import PipelineConfig, apply_overrides, config_hash
from uie.enhancement.clahe import apply_gamma, clahe_lab
from uie.enhancement.udcp import (
    BG_MIN_CLAMP,
    MIN_GUIDED_RADIUS,
    _percentile_stretch,
    dark_channel_gb,
    estimate_background_light,
    recover_scene,
    refine_transmission,
    udcp_dehaze,
)
from uie.evaluation.stats import (
    METRIC_COLUMNS,
    format_summary_markdown,
    summarize,
    wilcoxon_table,
)
from uie.fusion.fusion import fuse_average, fuse_naive, fuse_pyramid
from uie.fusion.sharpen import unsharp_mask
from uie.fusion.weights import (
    combine_weights,
    normalize_weights,
    weight_exposedness,
    weight_laplacian_contrast,
    weight_local_contrast,
    weight_saliency,
)
from uie.io_utils import list_split, load_image, load_pair, resize_max_side
from uie.metrics.fullref import mse, psnr, ssim
from uie.metrics.noref import average_gradient, entropy, uciqe, uiqm
from uie.preprocessing.color_correction import gray_world, red_channel_compensation
from uie.preprocessing.denoise import denoise
from uie.run_info import write_run_info

# Default one-at-a-time parameter sweeps from ARCHITECTURE.md §5.9
DEFAULT_SWEEPS: dict[str, tuple[Any, ...]] = {
    "enhance.clahe.clip_limit": (1.0, 2.0, 3.0, 4.0, 6.0),
    "enhance.clahe.tile_grid": ((4, 4), (8, 8), (16, 16)),
    "enhance.clahe.gamma": (0.7, 0.85, 0.9, 1.0, 1.2),
    "enhance.udcp.patch": (7, 11, 15, 21),
    "enhance.udcp.omega": (0.7, 0.8, 0.9, 0.95),
    "enhance.udcp.guided_radius_frac": (0.02, 0.04, 0.06),
    "preprocess.red_compensation.alpha": (0.5, 1.0, 1.5),
    "fusion.levels": (3, 4, 5, 6),
}


def _get_dotted_attr(cfg: PipelineConfig, dotted_key: str) -> Any:
    """Retrieve the current value of `dotted_key` from `cfg`."""
    cursor: Any = cfg
    for part in dotted_key.split("."):
        cursor = getattr(cursor, part)
    return cursor


def _format_param_value(val: Any) -> str:
    """Format a parameter value (including 2-tuples like `(8, 8)`) as a clean CSV string."""
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return f"{val[0]}x{val[1]}"
    return str(val)


def _compute_single_branch_combined_weight(
    img: np.ndarray,
    sigma: float,
    coeffs: Any,
) -> np.ndarray:
    """Compute the unnormalized combined 4-map weight for a single branch image."""
    lum = luminance(img)
    m_lap = weight_laplacian_contrast(lum)
    m_lc = weight_local_contrast(lum)
    m_sal = weight_saliency(img)
    m_exp = weight_exposedness(lum, sigma=sigma)
    return combine_weights([m_lap, m_lc, m_sal, m_exp], coeffs=coeffs)


class _PerImageStageCache:
    """Deterministic per-image stage memoization for baselines, ablations, and parameter sweeps.

    Produces outputs bit-for-bit identical (`np.array_equal`) to `UnderwaterEnhancer(cfg).enhance`
    and `build_methods(cfg)` while avoiding redundant recomputation of upstream stages (e.g.,
    denoising, red compensation, gray-world, CLAHE, UDCP, or weight maps) when evaluating multiple
    configurations or ablation variants on the same input image. Each unique stage configuration
    is timed serially with `time.perf_counter()` and summed to yield the true serial execution
    time (`time_ms`).
    """

    def __init__(self, raw_img: np.ndarray) -> None:
        self.src = np.ascontiguousarray(np.clip(raw_img, 0.0, 1.0), dtype=np.float32)
        self.den_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.red_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.cc_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.clahe_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.ba_cache: dict[tuple[Any, ...], tuple[np.ndarray | None, float]] = {}
        self.udcp_patch_cache: dict[
            tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, float]
        ] = {}
        self.udcp_traw_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.bb_cache: dict[tuple[Any, ...], tuple[np.ndarray | None, float]] = {}
        self.wa_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.wb_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.fused_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self.out_cache: dict[str, tuple[np.ndarray, float]] = {}
        self.baseline_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}

    def enhance_for_config(self, cfg: PipelineConfig) -> tuple[np.ndarray, float]:
        """Return `(enhanced_output, serial_time_ms)` for `cfg` on `self.src`."""
        c_hash = config_hash(cfg)
        if c_hash in self.out_cache:
            return self.out_cache[c_hash]

        # 1. Denoise
        k_den = (
            cfg.preprocess.denoise.enabled,
            cfg.preprocess.denoise.method,
            cfg.preprocess.denoise.ksize,
        )
        if k_den not in self.den_cache:
            t0 = time.perf_counter()
            if cfg.preprocess.denoise.enabled:
                img_den = denoise(
                    self.src,
                    method=cfg.preprocess.denoise.method,
                    ksize=cfg.preprocess.denoise.ksize,
                )
            else:
                img_den = self.src.copy()
            self.den_cache[k_den] = (img_den, (time.perf_counter() - t0) * 1000.0)
        img_den, dt_den = self.den_cache[k_den]

        # 2. Red-channel compensation
        k_red_cfg = (
            k_den,
            cfg.preprocess.red_compensation.enabled,
            cfg.preprocess.red_compensation.alpha,
            cfg.preprocess.red_compensation.only_if_deficient,
            cfg.preprocess.red_compensation.compensate_blue,
        )
        if k_red_cfg not in self.red_cache:
            t0 = time.perf_counter()
            if cfg.preprocess.red_compensation.enabled:
                img_red = red_channel_compensation(
                    img_den,
                    alpha=cfg.preprocess.red_compensation.alpha,
                    only_if_deficient=cfg.preprocess.red_compensation.only_if_deficient,
                    compensate_blue=cfg.preprocess.red_compensation.compensate_blue,
                )
            else:
                img_red = img_den.copy()
            self.red_cache[k_red_cfg] = (img_red, (time.perf_counter() - t0) * 1000.0)
        img_red, dt_red = self.red_cache[k_red_cfg]
        # Collapse downstream key when red_compensation was a no-op (mean(R) >= mean(G))
        k_red: tuple[Any, ...] = (k_den, "noop") if np.array_equal(img_red, img_den) else k_red_cfg

        # 3. Gray-world white balance
        k_cc = (k_red, cfg.preprocess.gray_world.enabled)
        if k_cc not in self.cc_cache:
            t0 = time.perf_counter()
            if cfg.preprocess.gray_world.enabled:
                img_cc = gray_world(img_red)
            else:
                img_cc = img_red.copy()
            self.cc_cache[k_cc] = (img_cc, dt_red + (time.perf_counter() - t0) * 1000.0)
        img_cc, dt_cc = self.cc_cache[k_cc]

        # 4a. Branch A: CLAHE on LAB L + gamma
        branch_a: np.ndarray | None = None
        dt_ba = 0.0
        k_ba: tuple[Any, ...] = (k_cc, False)
        if cfg.enhance.clahe.enabled:
            k_clahe = (
                k_cc,
                cfg.enhance.clahe.clip_limit,
                tuple(cfg.enhance.clahe.tile_grid),
            )
            if k_clahe not in self.clahe_cache:
                t0 = time.perf_counter()
                clahe_out = clahe_lab(
                    img_cc,
                    clip_limit=cfg.enhance.clahe.clip_limit,
                    tile_grid=cfg.enhance.clahe.tile_grid,
                )
                self.clahe_cache[k_clahe] = (clahe_out, (time.perf_counter() - t0) * 1000.0)
            clahe_out, dt_clahe = self.clahe_cache[k_clahe]

            k_ba = (k_clahe, cfg.enhance.clahe.gamma)
            if k_ba not in self.ba_cache:
                t0 = time.perf_counter()
                ba_img = apply_gamma(clahe_out, gamma=cfg.enhance.clahe.gamma)
                self.ba_cache[k_ba] = (ba_img, dt_clahe + (time.perf_counter() - t0) * 1000.0)
            branch_a, dt_ba = self.ba_cache[k_ba]

        # 4b. Branch B: UDCP dehazing + guided filter
        branch_b: np.ndarray | None = None
        dt_bb = 0.0
        k_bb: tuple[Any, ...] = (k_cc, False)
        if cfg.enhance.udcp.enabled:
            u_cfg = cfg.enhance.udcp
            k_udcp_patch = (
                k_cc,
                u_cfg.patch,
                u_cfg.bg_top_percent,
                u_cfg.bg_method,
            )
            if k_udcp_patch not in self.udcp_patch_cache:
                t0 = time.perf_counter()
                dark = dark_channel_gb(img_cc, patch=u_cfg.patch)
                b_light = estimate_background_light(
                    img_cc,
                    dark,
                    top_percent=u_cfg.bg_top_percent,
                    method=u_cfg.bg_method,
                )
                src_clip = np.clip(img_cc, 0.0, 1.0)
                b_safe = np.maximum(b_light.astype(np.float32), np.float32(BG_MIN_CLAMP))
                min_norm_gb = np.minimum(
                    src_clip[:, :, 1] / b_safe[1], src_clip[:, :, 2] / b_safe[2]
                )
                dark_norm = minimum_filter(min_norm_gb, size=u_cfg.patch, mode="nearest")
                self.udcp_patch_cache[k_udcp_patch] = (
                    dark,
                    b_light,
                    dark_norm,
                    (time.perf_counter() - t0) * 1000.0,
                )
            _, b_light, dark_norm, dt_udcp_patch = self.udcp_patch_cache[k_udcp_patch]

            k_udcp_traw = (k_udcp_patch, u_cfg.omega)
            if k_udcp_traw not in self.udcp_traw_cache:
                t0 = time.perf_counter()
                t_raw = np.ascontiguousarray(
                    np.clip(np.float32(1.0) - np.float32(u_cfg.omega) * dark_norm, 0.0, 1.0),
                    dtype=np.float32,
                )
                self.udcp_traw_cache[k_udcp_traw] = (
                    t_raw,
                    dt_udcp_patch + (time.perf_counter() - t0) * 1000.0,
                )
            t_raw, dt_udcp_traw = self.udcp_traw_cache[k_udcp_traw]

            k_bb = (
                k_udcp_traw,
                u_cfg.guided_radius_frac,
                u_cfg.guided_eps,
                u_cfg.t0,
                u_cfg.post_stretch,
            )
            if k_bb not in self.bb_cache:
                t0 = time.perf_counter()
                h, w = img_cc.shape[:2]
                guided_radius = max(
                    MIN_GUIDED_RADIUS, int(round(u_cfg.guided_radius_frac * max(h, w)))
                )
                t_refined = refine_transmission(
                    img_cc,
                    t_raw,
                    radius=guided_radius,
                    eps=u_cfg.guided_eps,
                )
                bb_img = recover_scene(img_cc, t_refined, b_light, t0=u_cfg.t0)
                if u_cfg.post_stretch:
                    bb_img = _percentile_stretch(bb_img)
                self.bb_cache[k_bb] = (
                    bb_img,
                    dt_udcp_traw + (time.perf_counter() - t0) * 1000.0,
                )
            branch_b, dt_bb = self.bb_cache[k_bb]

        # 5 & 6. Weight maps & Fusion
        coeffs_key = (
            cfg.fusion.coeffs.laplacian,
            cfg.fusion.coeffs.local_contrast,
            cfg.fusion.coeffs.saliency,
            cfg.fusion.coeffs.exposedness,
        )
        if branch_a is not None and branch_b is not None:
            k_wa = (k_ba, cfg.fusion.exposedness_sigma, coeffs_key)
            if k_wa not in self.wa_cache:
                t0 = time.perf_counter()
                w_a_comb = _compute_single_branch_combined_weight(
                    branch_a,
                    sigma=cfg.fusion.exposedness_sigma,
                    coeffs=cfg.fusion.coeffs,
                )
                self.wa_cache[k_wa] = (w_a_comb, (time.perf_counter() - t0) * 1000.0)
            w_a_comb, dt_wa = self.wa_cache[k_wa]

            k_wb = (k_bb, cfg.fusion.exposedness_sigma, coeffs_key)
            if k_wb not in self.wb_cache:
                t0 = time.perf_counter()
                w_b_comb = _compute_single_branch_combined_weight(
                    branch_b,
                    sigma=cfg.fusion.exposedness_sigma,
                    coeffs=cfg.fusion.coeffs,
                )
                self.wb_cache[k_wb] = (w_b_comb, (time.perf_counter() - t0) * 1000.0)
            w_b_comb, dt_wb = self.wb_cache[k_wb]

            k_fused = (
                k_wa,
                k_wb,
                cfg.fusion.enabled,
                cfg.fusion.mode,
                cfg.fusion.levels,
                cfg.fusion.delta,
            )
            if k_fused not in self.fused_cache:
                t0 = time.perf_counter()
                w_a, w_b = normalize_weights([w_a_comb, w_b_comb], delta=cfg.fusion.delta)
                if not cfg.fusion.enabled or cfg.fusion.mode == "average":
                    fused_img = fuse_average([branch_a, branch_b])
                elif cfg.fusion.mode == "naive_weighted":
                    fused_img = fuse_naive([branch_a, branch_b], [w_a, w_b])
                else:
                    fused_img = fuse_pyramid(
                        [branch_a, branch_b], [w_a, w_b], levels=cfg.fusion.levels
                    )
                self.fused_cache[k_fused] = (
                    fused_img,
                    dt_wa + dt_wb + (time.perf_counter() - t0) * 1000.0,
                )
            fused, dt_fusion = self.fused_cache[k_fused]
        elif branch_a is not None:
            fused = branch_a.copy()
            dt_fusion = 0.0
        elif branch_b is not None:
            fused = branch_b.copy()
            dt_fusion = 0.0
        else:
            fused = img_cc.copy()
            dt_fusion = 0.0

        # 7. Sharpening
        t0 = time.perf_counter()
        neither_branch = (branch_a is None) and (branch_b is None)
        if cfg.sharpen.enabled and not neither_branch:
            sharpened = unsharp_mask(
                fused,
                sigma=cfg.sharpen.sigma,
                amount=cfg.sharpen.amount,
            )
        else:
            sharpened = fused.copy()
        dt_sharpen = (time.perf_counter() - t0) * 1000.0

        output = np.ascontiguousarray(np.clip(sharpened, 0.0, 1.0), dtype=np.float32)
        total_ms = dt_den + dt_cc + dt_ba + dt_bb + dt_fusion + dt_sharpen
        self.out_cache[c_hash] = (output, total_ms)
        return output, total_ms

    def run_method(self, m_key: str, base_cfg: PipelineConfig) -> tuple[np.ndarray, float]:
        """Run any canonical baseline or `abl_*` variant using cached per-image stages."""
        if m_key == "proposed":
            return self.enhance_for_config(base_cfg)
        if m_key in ABLATION_OVERRIDES:
            abl_cfg = apply_overrides(base_cfg, ABLATION_OVERRIDES[m_key])
            return self.enhance_for_config(abl_cfg)

        b_key = (m_key, config_hash(base_cfg))
        if b_key in self.baseline_cache:
            return self.baseline_cache[b_key]

        clip_lim = base_cfg.enhance.clahe.clip_limit
        t_grid = base_cfg.enhance.clahe.tile_grid

        if m_key == "raw":
            t0 = time.perf_counter()
            out = self.src.copy()
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "he_global":
            t0 = time.perf_counter()
            out = global_he_lab(self.src)
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "gray_world":
            t0 = time.perf_counter()
            out = gray_world(self.src)
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "clahe_only":
            t0 = time.perf_counter()
            out = clahe_lab(self.src, clip_limit=clip_lim, tile_grid=t_grid)
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "opencv_clahe":
            t0 = time.perf_counter()
            out = opencv_clahe_lab_reference(self.src, clip_limit=clip_lim, tile_grid=t_grid)
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "udcp_only":
            t0 = time.perf_counter()
            out = udcp_dehaze(self.src, base_cfg.enhance.udcp)[0]
            dt = (time.perf_counter() - t0) * 1000.0
        elif m_key == "gw_clahe":
            gw_img, dt_gw = self.run_method("gray_world", base_cfg)
            t0 = time.perf_counter()
            out = clahe_lab(gw_img, clip_limit=clip_lim, tile_grid=t_grid)
            dt = dt_gw + (time.perf_counter() - t0) * 1000.0
        else:
            raise ValueError(f"Unknown method key: {m_key!r}")

        self.baseline_cache[b_key] = (out, dt)
        return out, dt


def _compute_metrics_for_output(
    enh_img: np.ndarray,
    ref_img: np.ndarray | None,
) -> dict[str, Any]:
    """Compute all full-reference and no-reference metrics for `enh_img`."""
    if ref_img is not None:
        val_mse: float | str = mse(ref_img, enh_img, data_range=1.0)
        val_psnr: float | str = psnr(ref_img, enh_img, data_range=1.0)
        val_ssim: float | str = ssim(ref_img, enh_img, data_range=1.0)
    else:
        val_mse = ""
        val_psnr = ""
        val_ssim = ""

    u_scores = uiqm(enh_img)
    val_uciqe = uciqe(enh_img)
    val_ent = entropy(enh_img)
    val_ag = average_gradient(enh_img)
    return {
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


def _evaluate_image_all_hashes_worker(
    task: tuple[str, Path, Path | None, int, dict[str, PipelineConfig], list[str]],
) -> tuple[str, str | None, dict[str, tuple[float, dict[str, Any]]]]:
    """Worker evaluating one `img_id` across `needed_hashes` using `_PerImageStageCache`."""
    cv2.setNumThreads(1)
    img_id, raw_dir, ref_dir, max_side, unique_configs, needed_hashes = task

    try:
        if ref_dir is not None:
            raw_img, ref_img = load_pair(
                raw_dir / img_id,
                ref_dir / img_id,
                max_side=max_side,
            )
        else:
            raw_img = resize_max_side(
                load_image(raw_dir / img_id),
                max_side=max_side,
            )
            ref_img = None
    except Exception as exc:  # noqa: BLE001
        return img_id, str(exc), {}

    stage_cache = _PerImageStageCache(raw_img)
    results_by_hash: dict[str, tuple[float, dict[str, Any]]] = {}
    for c_hash in needed_hashes:
        enh_img, elapsed_ms = stage_cache.enhance_for_config(unique_configs[c_hash])
        m_dict = _compute_metrics_for_output(enh_img, ref_img)
        results_by_hash[c_hash] = (elapsed_ms, m_dict)

    return img_id, None, results_by_hash


def _find_reusable_hash_csv(
    sweeps_dir: Path,
    target_hash: str,
    split: str,
    expected_count: int,
    input_fingerprint: str,
) -> Path | None:
    """Locate an already-completed `metrics_raw.csv` in `sweeps_dir` with matching `config_hash`."""
    if not sweeps_dir.exists():
        return None
    for work_dir in sorted(sweeps_dir.glob("_work_*")):
        h_file = work_dir / "config_hash.txt"
        csv_file = work_dir / "metrics_raw.csv"
        fingerprint_file = work_dir / "input_fingerprint.txt"
        if not (h_file.exists() and csv_file.exists() and csv_file.stat().st_size > 0):
            continue
        if (
            not fingerprint_file.exists()
            or fingerprint_file.read_text(encoding="utf-8").strip() != input_fingerprint
        ):
            continue
        if h_file.read_text(encoding="utf-8").strip() != target_hash:
            continue
        try:
            df = pd.read_csv(csv_file)
            if (
                len(df) >= expected_count
                and "split" in df.columns
                and set(df["split"].astype(str).unique()) == {split}
                and "status" in df.columns
                and set(df["status"].astype(str)) == {"ok"}
                and not df.duplicated(["image_id", "method"]).any()
            ):
                return csv_file
        except Exception:  # noqa: BLE001
            continue
    return None


def _summarize_sweep_dir(
    param: str,
    values: Sequence[Any],
    cfg: PipelineConfig,
    sweeps_dir: Path,
    split: str,
) -> pd.DataFrame:
    """Build and write `sweeps/<param>.csv` from its completed `_work_<param>_<val>` folders."""
    default_val = _get_dotted_attr(cfg, param)
    rows: list[dict[str, Any]] = []

    for raw_val in values:
        val_cfg = apply_overrides(cfg, {param: raw_val})
        coerced_val = _get_dotted_attr(val_cfg, param)
        val_label = _format_param_value(coerced_val)
        is_def = coerced_val == default_val
        sub_run_dir = sweeps_dir / f"_work_{param.replace('.', '_')}_{val_label}"
        raw_csv = sub_run_dir / "metrics_raw.csv"
        if not raw_csv.exists():
            continue

        raw_df = pd.read_csv(raw_csv)
        sum_df = summarize(raw_df)
        if sum_df.empty:
            continue

        sum_df.to_csv(sub_run_dir / "summary.csv", index=False)
        md_table = format_summary_markdown(
            sum_df,
            split=split,
            config_hash_str=config_hash(val_cfg),
            max_side=val_cfg.io.max_side,
        )
        (sub_run_dir / "summary.md").write_text(md_table, encoding="utf-8")
        stats_df = wilcoxon_table(raw_df, ref="proposed")
        if not stats_df.empty:
            stats_df.to_csv(sub_run_dir / "stats.csv", index=False)

        prop_row = sum_df.iloc[0]
        entry: dict[str, Any] = {
            "param": param,
            "value": val_label,
            "is_default": bool(is_def),
            "config_hash": config_hash(val_cfg),
            "split": split,
            "n_images": int(prop_row["n_images"]),
        }
        for col in METRIC_COLUMNS:
            entry[f"{col}_mean"] = prop_row.get(f"{col}_mean", float("nan"))
            entry[f"{col}_std"] = prop_row.get(f"{col}_std", float("nan"))
            entry[f"{col}_median"] = prop_row.get(f"{col}_median", float("nan"))
        rows.append(entry)

    sweep_df = pd.DataFrame(rows)
    csv_path = sweeps_dir / f"{param}.csv"
    sweep_df.to_csv(csv_path, index=False)
    return sweep_df


def run_sweep(
    param: str,
    values: Sequence[Any],
    cfg: PipelineConfig,
    out_dir: str | Path,
    split: str = "tune",
    data_root: str | Path = "data/raw/UIEB",
    splits_dir: str | Path = "data/splits",
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run a one-at-a-time sweep for `param` across `values` on `tune` split only.

    Raises `ValueError` unless `split` is `'tune'` or `'tune_100'` (`RULES.md` §4).
    Writes `<out_dir>/sweeps/<param>.csv` and returns the summary DataFrame.
    """
    from uie.evaluation.runner import _input_fingerprint, _resolve_split_and_dirs, evaluate

    if split not in ("tune", "tune_100"):
        raise ValueError(f"Parameter sweeps must run on 'tune' ('tune_100') only, got {split!r}.")
    if not values:
        raise ValueError(f"Sweep values for {param!r} cannot be empty")

    cfg.validate()
    target_dir = Path(out_dir)
    sweeps_dir = target_dir / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)

    _, split_path, raw_dir, ref_dir, _ = _resolve_split_and_dirs(
        split=split,
        data_root=Path(data_root),
        splits_dir=Path(splits_dir),
    )
    n_expected = len(list_split(split_path, root=raw_dir))
    image_ids = list_split(split_path, root=raw_dir)
    input_fingerprint = _input_fingerprint(split_path, raw_dir, ref_dir, image_ids)

    for raw_val in values:
        val_cfg = apply_overrides(cfg, {param: raw_val})
        coerced_val = _get_dotted_attr(val_cfg, param)
        val_label = _format_param_value(coerced_val)
        val_hash = config_hash(val_cfg)

        sub_run_dir = sweeps_dir / f"_work_{param.replace('.', '_')}_{val_label}"
        raw_csv_target = sub_run_dir / "metrics_raw.csv"

        if not raw_csv_target.exists():
            cached_csv = _find_reusable_hash_csv(
                sweeps_dir,
                target_hash=val_hash,
                split=split,
                expected_count=n_expected,
                input_fingerprint=input_fingerprint,
            )
            if cached_csv is not None:
                sub_run_dir.mkdir(parents=True, exist_ok=True)
                write_run_info(sub_run_dir, val_cfg)
                df_cached = pd.read_csv(cached_csv)
                df_cached["run_name"] = sub_run_dir.name
                df_cached.to_csv(raw_csv_target, index=False)
                (sub_run_dir / "input_fingerprint.txt").write_text(
                    input_fingerprint + "\n", encoding="utf-8"
                )

        evaluate(
            methods=["proposed"],
            split=split,
            cfg=val_cfg,
            out_dir=sub_run_dir,
            save_outputs="none",
            workers=1,
            resume=True,
            data_root=data_root,
            splits_dir=splits_dir,
            show_progress=show_progress,
        )

    return _summarize_sweep_dir(param, values, cfg, sweeps_dir, split=split)


def run_all_default_sweeps(
    cfg: PipelineConfig,
    out_dir: str | Path,
    split: str = "tune",
    data_root: str | Path = "data/raw/UIEB",
    splits_dir: str | Path = "data/splits",
    show_progress: bool = True,
    workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Execute all 8 standard one-at-a-time sweeps from `ARCHITECTURE.md` §5.9 on `tune_100`."""
    from uie.evaluation.runner import (
        RAW_CSV_COLUMNS,
        _append_csv_row,
        _input_fingerprint,
        _resolve_split_and_dirs,
    )

    if split not in ("tune", "tune_100"):
        raise ValueError(f"Parameter sweeps must run on 'tune' ('tune_100') only, got {split!r}.")
    cfg.validate()
    target_dir = Path(out_dir)
    sweeps_dir = target_dir / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)

    _, split_path, raw_dir, ref_dir, _ = _resolve_split_and_dirs(
        split=split,
        data_root=Path(data_root),
        splits_dir=Path(splits_dir),
    )
    image_ids = list_split(split_path, root=raw_dir)
    input_fingerprint = _input_fingerprint(split_path, raw_dir, ref_dir, image_ids)

    work_specs: list[tuple[str, str, PipelineConfig, str, Path]] = []
    unique_configs: dict[str, PipelineConfig] = {}
    completed_by_dir: dict[Path, set[str]] = {}

    for param, values in DEFAULT_SWEEPS.items():
        for raw_val in values:
            val_cfg = apply_overrides(cfg, {param: raw_val})
            coerced_val = _get_dotted_attr(val_cfg, param)
            val_label = _format_param_value(coerced_val)
            c_hash = config_hash(val_cfg)
            sub_dir = sweeps_dir / f"_work_{param.replace('.', '_')}_{val_label}"
            sub_dir.mkdir(parents=True, exist_ok=True)

            raw_csv = sub_dir / "metrics_raw.csv"
            hash_file = sub_dir / "config_hash.txt"
            fingerprint_file = sub_dir / "input_fingerprint.txt"
            done_imgs: set[str] = set()
            if raw_csv.exists() and raw_csv.stat().st_size > 0:
                if (
                    not fingerprint_file.exists()
                    or fingerprint_file.read_text(encoding="utf-8").strip() != input_fingerprint
                ):
                    raise ValueError(
                        f"Cannot resume sweep in {sub_dir}: input fingerprint is missing or changed"
                    )
                if hash_file.exists():
                    rec_hash = hash_file.read_text(encoding="utf-8").strip()
                    if rec_hash and rec_hash != c_hash:
                        raise ValueError(
                            f"Cannot resume sweep in {sub_dir}: config_hash mismatch "
                            f"({rec_hash!r} vs {c_hash!r})"
                        )
                existing_df = pd.read_csv(raw_csv)
                if not {"image_id", "status", "split", "method"}.issubset(existing_df.columns):
                    raise ValueError(f"Cannot resume sweep in {sub_dir}: missing CSV columns")
                if existing_df.duplicated(["image_id", "method"]).any():
                    raise ValueError(
                        f"Cannot resume sweep in {sub_dir}: duplicate image/method rows"
                    )
                if not set(existing_df["image_id"].astype(str)).issubset(set(image_ids)):
                    raise ValueError(f"Cannot resume sweep in {sub_dir}: unknown image IDs")
                if set(existing_df["split"].astype(str)) != {split}:
                    raise ValueError(f"Cannot resume sweep in {sub_dir}: split mismatch")
                successful = existing_df[existing_df["status"] == "ok"]
                done_imgs = set(successful["image_id"].astype(str))
                if len(successful) != len(existing_df):
                    successful.to_csv(raw_csv, index=False)

            fingerprint_file.write_text(input_fingerprint + "\n", encoding="utf-8")
            write_run_info(sub_dir, val_cfg)
            work_specs.append((param, val_label, val_cfg, c_hash, sub_dir))
            unique_configs[c_hash] = val_cfg
            completed_by_dir[sub_dir] = done_imgs

    tasks_to_run: list[
        tuple[str, Path, Path | None, int, dict[str, PipelineConfig], list[str]]
    ] = []
    pending_specs_by_img: dict[str, list[tuple[str, str, PipelineConfig, str, Path]]] = {}

    for img_id in image_ids:
        pending_specs = [spec for spec in work_specs if img_id not in completed_by_dir[spec[4]]]
        if not pending_specs:
            continue
        pending_specs_by_img[img_id] = pending_specs
        needed_hashes = sorted({spec[3] for spec in pending_specs})
        tasks_to_run.append(
            (img_id, raw_dir, ref_dir, cfg.io.max_side, unique_configs, needed_hashes)
        )

    def _record_image_result(
        img_id: str,
        load_err: str | None,
        results_by_hash: dict[str, tuple[float, dict[str, Any]]],
    ) -> None:
        for _, _, _, c_hash, sub_dir in pending_specs_by_img[img_id]:
            if load_err is not None or c_hash not in results_by_hash:
                err_row: dict[str, Any] = {col: "" for col in RAW_CSV_COLUMNS}
                err_row.update(
                    {
                        "run_name": sub_dir.name,
                        "split": split,
                        "image_id": img_id,
                        "method": "proposed",
                        "status": "error",
                        "error": load_err or "load_error",
                    }
                )
                _append_csv_row(sub_dir / "metrics_raw.csv", err_row)
            else:
                elapsed_ms, m_dict = results_by_hash[c_hash]
                row = {
                    "run_name": sub_dir.name,
                    "split": split,
                    "image_id": img_id,
                    "method": "proposed",
                    **m_dict,
                    "time_ms": elapsed_ms,
                    "status": "ok",
                    "error": "",
                }
                _append_csv_row(sub_dir / "metrics_raw.csv", row)
            completed_by_dir[sub_dir].add(img_id)

    n_workers = workers if workers is not None else min(6, max(1, (os.cpu_count() or 2) // 2))
    pbar = tqdm(
        total=len(tasks_to_run),
        desc=f"sweep-all | {split}",
        disable=not show_progress,
        leave=False,
    )

    if len(tasks_to_run) <= 8 or n_workers <= 1:
        for task in tasks_to_run:
            img_id, load_err, results_by_hash = _evaluate_image_all_hashes_worker(task)
            _record_image_result(img_id, load_err, results_by_hash)
            pbar.update(1)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_map = {
                pool.submit(_evaluate_image_all_hashes_worker, task): task[0]
                for task in tasks_to_run
            }
            for fut in as_completed(fut_map):
                img_id, load_err, results_by_hash = fut.result()
                _record_image_result(img_id, load_err, results_by_hash)
                pbar.update(1)

    pbar.close()

    img_order = {img_id: idx for idx, img_id in enumerate(image_ids)}
    for _, _, _, _, sub_dir in work_specs:
        raw_csv = sub_dir / "metrics_raw.csv"
        if raw_csv.exists() and raw_csv.stat().st_size > 0:
            df = pd.read_csv(raw_csv)
            if "image_id" in df.columns and len(df) > 1:
                df["_ord"] = df["image_id"].map(lambda x: img_order.get(str(x), 999999))
                df = df.sort_values("_ord").drop(columns=["_ord"])
                df.to_csv(raw_csv, index=False)

    results: dict[str, pd.DataFrame] = {}
    for param, values in DEFAULT_SWEEPS.items():
        results[param] = _summarize_sweep_dir(param, values, cfg, sweeps_dir, split=split)
    return results
