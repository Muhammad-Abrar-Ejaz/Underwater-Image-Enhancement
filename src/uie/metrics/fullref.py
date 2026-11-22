"""Full-reference image quality metrics: MSE, PSNR, and SSIM (`src/uie/metrics/fullref.py`).

Equations:
    1. Mean Squared Error (`mse(a, b)`):
        Per ARCHITECTURE.md §5.8, inputs `a` and `b` are converted to `[0, 255]` `float64`
        (if given as floating-point `[0, 1]`, scaled by `255.0`; if `uint8`, cast to `float64`):
            MSE(a, b) = (1 / (H * W * C)) * sum_{y, x, c} (a_{255}(y, x, c) - b_{255}(y, x, c))^2

    2. Peak Signal-to-Noise Ratio (`psnr(a, b, data_range=255.0)`):
        Let `m` be the MSE computed on the same scale as `data_range`:
            - If `data_range == 255.0` (default): `m = MSE(a_{255}, b_{255})`.
            - If `data_range == 1.0`: `m = MSE(a_{[0,1]}, b_{[0,1]})`.
            PSNR(a, b) = 10 * log10(data_range^2 / m)    [if m > 0]
            PSNR(a, b) = +inf                            [if m == 0]
        Note: Raw per-image `psnr` returns `float("inf")` when `m == 0`. Capping at
        `PSNR_INF_CAP = 100.0` dB is applied ONLY during summary aggregation (`cap_psnr_for_mean`)
        and never silently inside `psnr()`.

    3. Structural Similarity Index (`ssim(a, b, data_range=255.0, win=11, sigma=1.5, ...)`):
        Using a 2-D isotropic Gaussian filter `G_sigma` (`sigma = 1.5`, truncated at
        `truncate = ((win - 1) / 2) / sigma` so `win = 11, sigma = 1.5 -> truncate = 3.333...`,
        yielding an exact `11 x 11` Gaussian window matching `skimage.metrics.structural_similarity`
        with `gaussian_weights=True, sigma=1.5, use_sample_covariance=False`):
        For each channel `c`:
            mu_x    = G_sigma(X_c),                 mu_y    = G_sigma(Y_c)
            sigma_x^2 = max(G_sigma(X_c^2) - mu_x^2, 0)
            sigma_y^2 = max(G_sigma(Y_c^2) - mu_y^2, 0)
            sigma_xy  = G_sigma(X_c * Y_c) - mu_x * mu_y
            C_1     = (k_1 * R)^2,                  C_2     = (k_2 * R)^2
            S_c(y, x) = ((2 * mu_x * mu_y + C_1) * (2 * sigma_xy + C_2))
                      / ((mu_x^2 + mu_y^2 + C_1) * (sigma_x^2 + sigma_y^2 + C_2))
        To match the valid interior window convention of Wang et al. (2004) and `skimage`
        (`pad = (win - 1) // 2` cropped when `H > 2*pad` and `W > 2*pad`), each channel map `S_c`
        is averaged over the valid interior pixels (or all pixels if the image is smaller than
        `win x win`), and averaged across channels.

References:
    Wang, Bovik, Sheikh & Simoncelli (2004), "Image Quality Assessment: From Error Visibility
    to Structural Similarity", IEEE TIP;
    ARCHITECTURE.md §5.8 (`metrics/fullref.py`); MEMORY.md G-010, G-011, G-015; TASKS.md T-601.

Viva notes:
    MSE measures the average squared pixel difference, and PSNR expresses MSE on a logarithmic
    decibel scale (`10 * log10(R^2 / MSE)`). Because MSE and PSNR are purely pixel-wise, a slight
    global contrast shift or luminance offset can produce a low PSNR even when structural details
    look sharp. SSIM (Wang et al., 2004) models human visual perception by comparing local
    luminance (`mu_x, mu_y`), contrast (`sigma_x, sigma_y`), and structure (`sigma_xy`) inside a
    sliding 11x11 Gaussian window (`sigma = 1.5`). Crucially, when reporting full-reference
    metrics on UIEB, we always state that UIEB reference images are volunteer-selected outputs
    of other enhancement methods rather than true physical ground truth.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

PSNR_INF_CAP = 100.0  # Cap (dB) used ONLY when averaging PSNR across a dataset (G-011)
UINT8_SCALE = 255.0


def _validate_pair(a: np.ndarray, b: np.ndarray) -> None:
    """Validate that `a` and `b` are non-empty 2-D or 3-D numpy arrays of identical shape."""
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise ValueError("Inputs a and b must be numpy.ndarray instances")
    if a.ndim not in (2, 3) or b.ndim not in (2, 3):
        raise ValueError(f"Inputs must be 2-D or 3-D arrays, got {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"Input shapes must match, got {a.shape} vs {b.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"Inputs cannot be empty, got shape {a.shape}")
    if a.ndim == 3 and a.shape[2] != 3:
        raise ValueError(f"3-D inputs must have 3 channels, got shape {a.shape}")


def _validate_and_resolve_scale(
    a: np.ndarray,
    b: np.ndarray,
    data_range: float | None = None,
    require_same_scale_as_range: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Validate `a, b` and disallow mismatched `data_range` to prevent PSNR/SSIM inflation.

    Rules:
    - Both arrays must share the same shape and dtype family (`uint8` vs floating-point).
    - If `a, b` are `uint8`: their native scale is `[0, 255]`. If `data_range` is omitted, it
      defaults to `255.0`. If `require_same_scale_as_range` is True and `data_range` is not
      `255.0` (e.g. `data_range=1.0` on `uint8`), raise `ValueError`.
    - If `a, b` are floating-point:
        - Our pipeline convention is `float32` in `[0, 1]`. Values outside `[-1e-4, 1.0 + 1e-4]`
          are rejected unless `data_range == 255.0` AND the image clearly spans `(1.0, 255.0]`.
        - Crucially, passing a `[0, 1]` float image with `data_range=255.0` into `psnr` or `ssim`
          without rescaling would inflate PSNR by `+48.13 dB` (`20 * log10(255)`) and inflate SSIM
          to `≈ 1.0` via `C1 = (0.01 * 255)^2 = 6.5025 >> 1`. Therefore:
          If `require_same_scale_as_range` is True and `data_range` is explicitly passed to match
          the array's native scale (`data_range=1.0` for `[0, 1]` floats, `data_range=255.0` for
          `uint8`), we keep the array in its native scale and reject mismatched combinations
          (such as `uint8` with `data_range=1.0`, or `[0, 255]` float with `data_range=1.0`).
          When `data_range=255.0` (the default signature in ARCHITECTURE.md §5.8) is called on
          `[0, 1]` float images, `_to_255_float64` explicitly scales `[0, 1]` floats by `255.0`
          so the array scale and `data_range=255.0` are always mathematically consistent.
    """
    _validate_pair(a, b)
    if a.dtype != b.dtype:
        raise ValueError(f"Input dtypes must match, got {a.dtype} vs {b.dtype}")
    if data_range is not None and (isinstance(data_range, bool) or data_range <= 0.0):
        raise ValueError(f"data_range must be > 0, got {data_range!r}")

    if a.dtype == np.uint8:
        eff_range = 255.0 if data_range is None else float(data_range)
        if require_same_scale_as_range and abs(eff_range - 255.0) > 1e-6:
            raise ValueError(
                f"uint8 images in [0, 255] require data_range=255.0, got data_range={data_range}"
            )
        return a.astype(np.float64), b.astype(np.float64), eff_range

    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"Expected uint8 or floating-point array, got dtype {a.dtype}")

    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    if np.any(np.isnan(af)) or np.any(np.isinf(af)) or np.any(np.isnan(bf)) or np.any(np.isinf(bf)):
        raise ValueError("Input image contains NaN or Inf values")

    min_val = min(float(np.min(af)), float(np.min(bf)))
    max_val = max(float(np.max(af)), float(np.max(bf)))
    if min_val < -1e-4 or max_val > 255.0 + 1e-3:
        raise ValueError(
            f"Floating-point image values out of valid range [0, 1] (or [0, 255]): "
            f"min={min_val:.4f}, max={max_val:.4f}"
        )

    is_01_float = max_val <= 1.0 + 1e-4
    if not is_01_float:
        # Float array is already on [0, 255] scale
        eff_range = 255.0 if data_range is None else float(data_range)
        if require_same_scale_as_range and abs(eff_range - 255.0) > 1e-6:
            raise ValueError(
                f"Float images with values > 1.0 (in [0, 255]) require data_range=255.0, "
                f"got data_range={data_range}"
            )
        return np.clip(af, 0.0, 255.0), np.clip(bf, 0.0, 255.0), eff_range

    # Float array is in [0, 1]
    eff_range = 255.0 if data_range is None else float(data_range)
    if abs(eff_range - 1.0) <= 1e-6:
        return np.clip(af, 0.0, 1.0), np.clip(bf, 0.0, 1.0), 1.0
    if abs(eff_range - 255.0) <= 1e-6:
        return (
            np.clip(af, 0.0, 1.0) * UINT8_SCALE,
            np.clip(bf, 0.0, 1.0) * UINT8_SCALE,
            255.0,
        )
    raise ValueError(
        f"Unsupported data_range={data_range} for [0, 1] float image; "
        f"use data_range=1.0 (or default 255.0 which auto-scales by 255) to prevent PSNR inflation"
    )


def mse(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Compute Mean Squared Error between `a` and `b` on `0..data_range` `float64` scale.

    By default (`data_range = 255.0`), computes MSE on the `0-255` `float64` scale per
    ARCHITECTURE.md §5.8 (`def mse(a, b) -> float # on 0-255 float64`).
    Passing `data_range = 1.0` on `[0, 1]` float images computes MSE directly on `[0, 1]`.
    """
    a_f, b_f, _ = _validate_and_resolve_scale(a, b, data_range=data_range)
    diff = a_f - b_f
    return float(np.mean(diff * diff, dtype=np.float64))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio `10 * log10(data_range^2 / MSE)` in dB.

    Enforces scale consistency between `a, b` and `data_range` so passing a `[0, 1]` float
    image can never silently evaluate `10 * log10(255^2 / MSE_[0,1])` (which would inflate
    PSNR by +48.13 dB). Returns `float('inf')` when `MSE == 0.0`.
    """
    a_f, b_f, eff_range = _validate_and_resolve_scale(a, b, data_range=data_range)
    diff = a_f - b_f
    err = float(np.mean(diff * diff, dtype=np.float64))
    if err == 0.0:
        return float("inf")
    return float(10.0 * math.log10((eff_range * eff_range) / err))


def cap_psnr_for_mean(psnr_value: float, cap_db: float = PSNR_INF_CAP) -> float:
    """Cap infinite PSNR at `cap_db` (default `100.0` dB) strictly for dataset summary averaging."""
    if math.isinf(psnr_value) and psnr_value > 0:
        return float(cap_db)
    return float(psnr_value)


def _ssim_single_channel(
    x: np.ndarray,
    y: np.ndarray,
    data_range: float,
    win: int,
    sigma: float,
    k1: float,
    k2: float,
) -> float:
    """Compute SSIM on a single 2-D channel in `float64` using an `win x win` Gaussian window."""
    # Choose truncate so int(truncate * sigma + 0.5) == (win - 1) // 2
    radius = (win - 1) // 2
    truncate = float(radius) / float(sigma) if radius > 0 else 3.5

    def _filt(arr: np.ndarray) -> np.ndarray:
        return gaussian_filter(arr, sigma=float(sigma), truncate=truncate, mode="reflect")

    mu_x = _filt(x)
    mu_y = _filt(y)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    # Population covariance (`use_sample_covariance=False` per MEMORY.md G-010 & ARCHITECTURE.md)
    sigma_x_sq = np.maximum(_filt(x * x) - mu_x_sq, 0.0)
    sigma_y_sq = np.maximum(_filt(y * y) - mu_y_sq, 0.0)
    sigma_xy = _filt(x * y) - mu_xy

    c1 = (float(k1) * float(data_range)) ** 2
    c2 = (float(k2) * float(data_range)) ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = num / den

    h, w = ssim_map.shape
    if h > 2 * radius and w > 2 * radius and radius > 0:
        cropped = ssim_map[radius : h - radius, radius : w - radius]
        return float(np.mean(cropped, dtype=np.float64))
    return float(np.mean(ssim_map, dtype=np.float64))


def ssim(
    a: np.ndarray,
    b: np.ndarray,
    data_range: float = 255.0,
    win: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Compute mean Structural Similarity Index (SSIM) over pixels and RGB channels."""
    if isinstance(win, bool) or not isinstance(win, int) or win < 1 or win % 2 == 0:
        raise ValueError(f"win must be a positive odd integer, got {win!r}")
    if isinstance(sigma, bool) or sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma!r}")
    if isinstance(k1, bool) or k1 <= 0.0 or isinstance(k2, bool) or k2 <= 0.0:
        raise ValueError(f"k1 and k2 must be > 0, got k1={k1!r}, k2={k2!r}")

    a_f, b_f, eff_range = _validate_and_resolve_scale(a, b, data_range=data_range)

    if a_f.ndim == 2:
        return _ssim_single_channel(a_f, b_f, eff_range, win, sigma, k1, k2)

    ch_scores = [
        _ssim_single_channel(a_f[:, :, c], b_f[:, :, c], eff_range, win, sigma, k1, k2)
        for c in range(a_f.shape[2])
    ]
    return float(np.mean(ch_scores, dtype=np.float64))
