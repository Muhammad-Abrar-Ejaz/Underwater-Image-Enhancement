"""Unsharp-mask sharpening stage (`src/uie/fusion/sharpen.py`).

Equation:
    I_sharp(x) = clip(I(x) + amount * (I(x) - G_sigma(I)(x)), 0, 1)
    where `G_sigma` is a 2-D spatial Gaussian low-pass filter (`sigma=(s, s, 0)`).

References:
    Gonzalez & Woods (2018), Digital Image Processing (Unsharp Masking and Highboost Filtering);
    Ancuti et al. (2012 / 2018);
    ARCHITECTURE.md §5.5 (`fusion/sharpen.py`); TASKS.md T-404.

Viva notes:
    Multi-scale pyramid fusion and earlier median denoising can slightly soften ultra-fine
    high-frequency edges (such as coral textures or fish scales). Unsharp masking subtracts
    a Gaussian-blurred copy `G_sigma(I)` from the fused image `I` to isolate the high-frequency
    detail band `D = I - G_sigma(I)`, then adds a controlled fraction `amount * D` (`default
    amount = 0.5, sigma = 2.0`) back to `I`. Filtering strictly along the two spatial axes
    `sigma=(s, s, 0)` ensures no cross-channel colour bleeding occurs, and a moderate
    `amount = 0.5` sharpens edges without introducing bright overshoot ringing halos.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from uie.color import validate_rgb_float


def unsharp_mask(
    img: np.ndarray,
    sigma: float = 2.0,
    amount: float = 0.5,
) -> np.ndarray:
    """Apply spatial unsharp masking `clip(img + amount * (img - gaussian_filter(img, sigma)))`.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    sigma : float, default=2.0
        Spatial Gaussian standard deviation `> 0`.
    amount : float, default=0.5
        High-frequency boost weight `>= 0` (`amount == 0` returns a copy of `img`).

    Returns
    -------
    np.ndarray
        Sharpened float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    if isinstance(sigma, bool) or sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma!r}")
    if isinstance(amount, bool) or amount < 0.0:
        raise ValueError(f"amount must be >= 0, got {amount!r}")

    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)
    if amount == 0.0:
        return np.ascontiguousarray(src, dtype=np.float32)

    blurred = gaussian_filter(src, sigma=(float(sigma), float(sigma), 0.0), mode="reflect")
    detail = src - blurred.astype(np.float32, copy=False)
    sharpened = src + np.float32(amount) * detail
    return np.ascontiguousarray(np.clip(sharpened, 0.0, 1.0), dtype=np.float32)
