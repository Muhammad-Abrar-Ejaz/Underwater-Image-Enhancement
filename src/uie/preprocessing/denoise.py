"""Denoising stage for suppressing marine snow and sensor impulse noise.

Equations:
    1. Median filter (`method = "median"`):
        I'_c(y, x) = median_{(u, v) in W_{k x k}(y, x)} I_c(u, v),   c in {R, G, B}
       applied independently per channel with reflect boundary padding.

    2. Bilateral filter (`method = "bilateral"`):
        I'(x) = (1 / W_p) * sum_{x_i in Omega} I(x_i)
                * exp(-||I(x_i) - I(x)||^2 / (2 * sigma_color^2))
                * exp(-||x_i - x||^2 / (2 * sigma_space^2))
       applied via `cv2.bilateralFilter` on `uint8` (`d=5, sigmaColor=25, sigmaSpace=5`).

    3. Identity (`method = "none"`):
        I'(x) = I(x)

References:
    Tukey (1977) exploratory data analysis (median filtering);
    Tomasi & Manduchi (1998) bilateral filtering for gray and color images;
    ARCHITECTURE.md §5.2 (`preprocessing/denoise.py`); TASKS.md T-101.

Viva notes:
    Underwater images contain bright impulse specks ("marine snow" caused by suspended
    organic particles reflecting light) as well as high-ISO sensor noise in dark water.
    If not removed first, subsequent red-channel compensation, CLAHE, and UDCP division
    by transmission `t` would strongly amplify these noisy specks. A 3x3 median filter
    eliminates isolated bright spikes completely while preserving sharp object edges
    better than a linear Gaussian blur, at a fraction of the computational cost of a
    bilateral filter.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

from uie.color import validate_rgb_float
from uie.io_utils import to_float, to_uint8

VALID_METHODS = ("median", "bilateral", "none")

# Named constants for bilateral filter (ARCHITECTURE.md §5.2)
BILATERAL_DIAMETER = 5
BILATERAL_SIGMA_COLOR = 25.0
BILATERAL_SIGMA_SPACE = 5.0


def denoise(
    img: np.ndarray,
    method: str = "median",
    ksize: int = 3,
) -> np.ndarray:
    """Suppress marine snow and sensor noise in a float32 RGB image in `[0, 1]`.

    Parameters
    ----------
    img : np.ndarray
        Input RGB image of shape `(H, W, 3)` and dtype `float32` in `[0, 1]`.
    method : str, default="median"
        Denoising method: `"median"`, `"bilateral"`, or `"none"`.
    ksize : int, default=3
        Spatial window size for median filtering (must be a positive odd integer).

    Returns
    -------
    np.ndarray
        Denoised float32 RGB image of shape `(H, W, 3)` clipped to `[0, 1]`.
    """
    validate_rgb_float(img)
    if method not in VALID_METHODS:
        raise ValueError(f"denoise method must be one of {VALID_METHODS}, got {method!r}")
    if isinstance(ksize, bool) or not isinstance(ksize, int) or ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"ksize must be a positive odd integer, got {ksize!r}")

    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)

    if method == "none" or (method == "median" and ksize == 1):
        return np.ascontiguousarray(src, dtype=np.float32)

    if method == "median":
        out = np.empty_like(src, dtype=np.float32)
        for c in range(3):
            out[:, :, c] = median_filter(src[:, :, c], size=ksize, mode="reflect")
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

    # method == "bilateral" (ARCHITECTURE.md §5.2: cv2.bilateralFilter on uint8)
    u8_rgb = to_uint8(src)
    filtered_u8 = cv2.bilateralFilter(
        u8_rgb,
        d=BILATERAL_DIAMETER,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )
    return to_float(filtered_u8)
