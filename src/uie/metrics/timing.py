"""Serial runtime benchmarking, `Timer` context manager, and resolution scaling (`timing.py`).

References:
    ARCHITECTURE.md §5.8 (`metrics/timing.py`), §9 (Performance guidance);
    RULES.md §12a (Performance rules); TASKS.md T-604.

Viva notes:
    Python and NumPy/SciPy incur a one-time cold-start overhead on the very first call
    (FFTW/BLAS thread-pool initialisation and page faults). To measure true steady-state
    algorithmic cost, `benchmark()` runs `warmup` untimed iterations first (recording the
    cold-start time separately for transparency) and then executes `repeats` serial timed
    iterations using `time.perf_counter()`, reporting median, mean, standard deviation,
    and min/max/IQR statistics alongside the CPU model and image resolution.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd

from uie.color import validate_rgb_float
from uie.config import PipelineConfig
from uie.pipeline import UnderwaterEnhancer

DEFAULT_BENCHMARK_RESOLUTIONS = (256, 512, 768, 1024)
STAGE_ORDER = (
    "denoise",
    "red_compensation",
    "gray_world",
    "branch_clahe",
    "branch_udcp",
    "fusion",
    "sharpen",
    "total",
)


class Timer:
    """High-resolution wall-clock context manager measuring elapsed time in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


@dataclass
class BenchmarkStats:
    """Detailed statistical summary of a serial timing benchmark."""

    cold_start_ms: float
    median_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p25_ms: float
    p75_ms: float
    repeats: int
    warmup: int
    samples_ms: list[float]


def get_machine_info() -> dict[str, str]:
    """Return CPU, OS, and Python environment descriptors for timing reports."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
    }


def benchmark_detailed(
    fn: Callable[[np.ndarray], Any],
    img: np.ndarray,
    repeats: int = 3,
    warmup: int = 1,
) -> BenchmarkStats:
    """Run `fn(img)` serially with `warmup` warm-up calls and `repeats` timed calls."""
    if not callable(fn):
        raise ValueError("fn must be callable")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be a positive integer >= 1, got {repeats!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer >= 0, got {warmup!r}")

    cold_ms = 0.0
    for w_idx in range(warmup):
        with Timer() as t_warm:
            _ = fn(img)
        if w_idx == 0:
            cold_ms = t_warm.elapsed_ms

    samples: list[float] = []
    for _ in range(repeats):
        with Timer() as t_run:
            _ = fn(img)
        if warmup == 0 and len(samples) == 0:
            cold_ms = t_run.elapsed_ms
        samples.append(t_run.elapsed_ms)

    arr = np.array(samples, dtype=np.float64)
    return BenchmarkStats(
        cold_start_ms=float(cold_ms),
        median_ms=float(np.median(arr)),
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        p25_ms=float(np.percentile(arr, 25)),
        p75_ms=float(np.percentile(arr, 75)),
        repeats=repeats,
        warmup=warmup,
        samples_ms=samples,
    )


def benchmark(
    fn: Callable[[np.ndarray], Any],
    img: np.ndarray,
    repeats: int = 3,
    warmup: int = 1,
) -> float:
    """Return the median runtime in milliseconds of `fn(img)` after `warmup` calls."""
    stats = benchmark_detailed(fn, img, repeats=repeats, warmup=warmup)
    return stats.median_ms


def _resize_to_longest_side(img: np.ndarray, target_side: int) -> np.ndarray:
    """Scale `img` preserving aspect ratio so `max(H, W) == target_side` for scaling tests."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest == target_side:
        return img.copy()
    scale = float(target_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)


def benchmark_resolutions(
    images: list[np.ndarray],
    cfg: PipelineConfig | None = None,
    resolutions: tuple[int, ...] = DEFAULT_BENCHMARK_RESOLUTIONS,
    repeats: int = 3,
    warmup: int = 1,
) -> pd.DataFrame:
    """Measure serial per-stage and total execution times across `resolutions` (`256..1024`).

    Returns a tidy DataFrame with columns:
    `max_side, height, width, stage, median_ms, mean_ms, std_ms, p25_ms, p75_ms, cold_start_ms,
    n_images, repeats, warmup, processor`.
    """
    if not isinstance(images, list) or len(images) == 0:
        raise ValueError("images must be a non-empty list of float32 RGB arrays")
    for idx, im in enumerate(images):
        validate_rgb_float(im, name=f"images[{idx}]")
    if any(isinstance(r, bool) or not isinstance(r, int) or r < 8 for r in resolutions):
        raise ValueError(f"resolutions must be integers >= 8, got {resolutions!r}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")

    enhancer = UnderwaterEnhancer(cfg or PipelineConfig())
    cpu_name = get_machine_info()["processor"]
    rows: list[dict[str, Any]] = []

    for res_side in resolutions:
        stage_samples: dict[str, list[float]] = {st: [] for st in STAGE_ORDER}
        stage_cold: dict[str, float] = {st: 0.0 for st in STAGE_ORDER}
        sample_h, sample_w = 0, 0

        for img_idx, base_img in enumerate(images):
            scaled_img = _resize_to_longest_side(base_img, target_side=res_side)
            sample_h, sample_w = scaled_img.shape[:2]

            # Warm-up passes on the first image at this resolution
            if img_idx == 0 and warmup > 0:
                for w_i in range(warmup):
                    w_res = enhancer.enhance(scaled_img, return_intermediates=False)
                    if w_i == 0:
                        for st in STAGE_ORDER:
                            stage_cold[st] = float(w_res.timings_ms.get(st, 0.0))

            # Serial timed repetitions
            for rep_i in range(repeats):
                run_res = enhancer.enhance(scaled_img, return_intermediates=False)
                for st in STAGE_ORDER:
                    val = float(run_res.timings_ms.get(st, 0.0))
                    if img_idx == 0 and warmup == 0 and rep_i == 0:
                        stage_cold[st] = val
                    stage_samples[st].append(val)

        for st in STAGE_ORDER:
            arr = np.array(stage_samples[st], dtype=np.float64)
            rows.append(
                {
                    "max_side": int(res_side),
                    "height": int(sample_h),
                    "width": int(sample_w),
                    "stage": st,
                    "median_ms": float(np.median(arr)),
                    "mean_ms": float(np.mean(arr)),
                    "std_ms": float(np.std(arr)),
                    "p25_ms": float(np.percentile(arr, 25)),
                    "p75_ms": float(np.percentile(arr, 75)),
                    "cold_start_ms": float(stage_cold[st]),
                    "n_images": len(images),
                    "repeats": int(repeats),
                    "warmup": int(warmup),
                    "processor": cpu_name,
                }
            )

    return pd.DataFrame(rows)
