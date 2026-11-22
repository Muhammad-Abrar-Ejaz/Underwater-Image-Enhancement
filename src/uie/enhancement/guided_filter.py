"""O(N) cumulative-sum box filter and edge-preserving guided filter.

Equations:
    1. Box filter (`box_filter(x, radius=r)`):
        box_sum(x)(y, x) = sum_{u = max(0, y-r)}^{min(H-1, y+r)}
                           sum_{v = max(0, x-r)}^{min(W-1, x+r)} x(u, v)
        N(y, x)          = box_sum(1)(y, x)
        box(x)(y, x)     = box_sum(x)(y, x) / N(y, x)
       Computed in O(N) time independent of `radius` using 1-D cumulative sums along
       rows and columns (He et al., 2010, Algorithm 1).

    2. Guided filter (`guided_filter(guide=I, src=p, radius=r, eps=eps)`):
        mean_I  = box(I),           mean_p  = box(p)
        corr_I  = box(I * I),       corr_Ip = box(I * p)
        var_I   = max(corr_I - mean_I^2, 0)
        cov_Ip  = corr_Ip - mean_I * mean_p
        a       = cov_Ip / (var_I + eps)
        b       = mean_p - a * mean_I
        q       = box(a) * I + box(b)

References:
    He, Sun & Tang (2010 / 2013), "Guided Image Filtering", ECCV 2010 / IEEE TPAMI 2013;
    ARCHITECTURE.md §5.4 (`enhancement/guided_filter.py`); TASKS.md T-201.

Viva notes:
    Raw dark-channel transmission `t_raw` is computed using a patch-wise minimum filter,
    which assigns constant blocky boxes around object silhouettes and creates halo
    artefacts when we divide by `t`. Soft matting (used in the original 2009 DCP paper)
    solves a huge sparse linear system and takes many seconds per megapixel. The guided
    filter replaces soft matting with a local linear model `q = a*I + b` over windows of
    radius `r`: where the grayscale guide `I` has a strong edge (`var_I >> eps`),
    `a ≈ cov_Ip / var_I` so `q` follows the exact object boundary of `I`; where `I` is
    flat (`var_I << eps`), `a ≈ 0` and `q ≈ box(b)` smooths away the blocky patch steps.
    Because every window mean is computed with 1-D cumulative sums, the entire filter
    runs in O(H*W) time regardless of window radius.
"""

from __future__ import annotations

import numpy as np


def _box_sum_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Compute 1-D truncated window sum of radius `r` along `axis` in O(N) via `cumsum`.

    Uses closed-form clamped cumulative sum index arrays (`right = min(i + r, L - 1)`,
    `left = i - r - 1`) so any positive `radius` works seamlessly even when `2*r >= L`.
    """
    length = arr.shape[axis]
    if radius <= 0 or length == 0:
        return arr.astype(np.float64, copy=True)

    c = np.cumsum(arr, axis=axis, dtype=np.float64)
    idx = np.arange(length)
    right_idx = np.minimum(idx + radius, length - 1)
    left_idx = idx - radius - 1
    valid_left = left_idx >= 0
    clamped_left = np.maximum(left_idx, 0)

    if axis == 0:
        right_vals = c[right_idx, :]
        left_vals = np.where(valid_left[:, None], c[clamped_left, :], 0.0)
        return right_vals - left_vals
    if axis == 1:
        right_vals = c[:, right_idx]
        left_vals = np.where(valid_left[None, :], c[:, clamped_left], 0.0)
        return right_vals - left_vals
    raise ValueError(f"Unsupported axis {axis}; expected 0 or 1")


def _box_sum_2d(x: np.ndarray, radius: int) -> np.ndarray:
    """Compute 2-D truncated `(2r+1)x(2r+1)` window sum using separable 1-D cumulative sums."""
    sum_rows = _box_sum_1d(x, radius=radius, axis=0)
    return _box_sum_1d(sum_rows, radius=radius, axis=1)


def box_filter(x: np.ndarray, radius: int) -> np.ndarray:
    """Compute the local window mean of a 2-D array over a `(2r+1)x(2r+1)` box in O(N) time.

    Normalizes each pixel by its true truncated window pixel count `N = box_sum(ones)` so
    image borders have exact unweighted window averages without boundary bias.

    Parameters
    ----------
    x : np.ndarray
        2-D input array of shape `(H, W)`.
    radius : int
        Non-negative window radius `r` (window size is `(2r+1) x (2r+1)`).

    Returns
    -------
    np.ndarray
        2-D `float32` array of shape `(H, W)` containing local window means.
    """
    if not isinstance(x, np.ndarray) or x.ndim != 2:
        raise ValueError(
            f"box_filter expects a 2-D numpy.ndarray, got {getattr(x, 'shape', type(x))}"
        )
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError(f"radius must be a non-negative integer, got {radius!r}")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"box_filter input cannot be empty, got shape {x.shape}")

    if radius == 0:
        return np.ascontiguousarray(x, dtype=np.float32).copy()

    ones = np.ones(x.shape, dtype=np.float64)
    count = _box_sum_2d(ones, radius=radius)
    total = _box_sum_2d(x.astype(np.float64, copy=False), radius=radius)
    mean = total / count
    return np.ascontiguousarray(mean, dtype=np.float32)


def guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """Edge-preserving guided filter (He et al., 2010/2013) for 2-D grayscale guide and source.

    Parameters
    ----------
    guide : np.ndarray
        2-D grayscale guidance image `I` of shape `(H, W)` (`float32`).
    src : np.ndarray
        2-D source map `p` to be filtered (e.g. raw transmission map) of shape `(H, W)`.
    radius : int
        Positive integer box window radius `r`.
    eps : float
        Regularization parameter `eps > 0` controlling smoothness vs. edge adherence.

    Returns
    -------
    np.ndarray
        Filtered 2-D `float32` array `q` of shape `(H, W)`.
    """
    if not isinstance(guide, np.ndarray) or guide.ndim != 2:
        raise ValueError(f"guide must be a 2-D numpy.ndarray, got {getattr(guide, 'shape', None)}")
    if not isinstance(src, np.ndarray) or src.ndim != 2:
        raise ValueError(f"src must be a 2-D numpy.ndarray, got {getattr(src, 'shape', None)}")
    if guide.shape != src.shape:
        raise ValueError(f"guide shape {guide.shape} and src shape {src.shape} must match")
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
        raise ValueError(f"radius must be a positive integer >= 1, got {radius!r}")
    if isinstance(eps, bool) or eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")

    i_arr = guide.astype(np.float32, copy=False)
    p_arr = src.astype(np.float32, copy=False)

    mean_i = box_filter(i_arr, radius=radius)
    mean_p = box_filter(p_arr, radius=radius)
    corr_i = box_filter(i_arr * i_arr, radius=radius)
    corr_ip = box_filter(i_arr * p_arr, radius=radius)

    # Numerical floor at 0 prevents tiny negative float rounding when guide is constant
    var_i = np.maximum(corr_i - mean_i * mean_i, np.float32(0.0))
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i

    mean_a = box_filter(a, radius=radius)
    mean_b = box_filter(b, radius=radius)

    q = mean_a * i_arr + mean_b
    return np.ascontiguousarray(q, dtype=np.float32)
