"""Thin colour-space conversion wrappers and luminance computation.

Equations:
    Standard BT.601 luminance:
        L(x) = 0.299 * R(x) + 0.587 * G(x) + 0.114 * B(x)

    CIE-LAB via OpenCV on float32 RGB in [0, 1]:
        L in [0, 100], a in [-127, 127], b in [-127, 127].

References:
    ITU-R BT.601-7; CIE 1976 (L*, a*, b*) colour space; ARCHITECTURE.md §4.6, §5.5.

Viva notes:
    OpenCV's `cv2.cvtColor` behaves differently depending on whether the input is
    `uint8` or `float32`. When given `float32` RGB in [0, 1], it returns true CIE-LAB
    values with `L` in [0, 100] and unshifted `a, b` opponent channels. Keeping all
    RGB<->LAB conversions in this single wrapper prevents dtype and scaling bugs
    across CLAHE, saliency weight computation, and UCIQE.
"""

from __future__ import annotations

import cv2
import numpy as np

LUM_R = 0.299  # ITU-R BT.601 red luminance weight
LUM_G = 0.587  # ITU-R BT.601 green luminance weight
LUM_B = 0.114  # ITU-R BT.601 blue luminance weight


def validate_rgb_float(img: np.ndarray, name: str = "img") -> None:
    """Validate that an array is a 3-channel float32 RGB image."""
    if not isinstance(img, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(img).__name__}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {img.shape}")
    if img.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32, got {img.dtype}")


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """Convert a float32 RGB image in [0, 1] to CIE-LAB (`L in [0, 100]`, `a, b in [-127, 127]`).

    Note: Zeroes out OpenCV's tiny float32 D65 white-point matrix residual (`~1e-3` LAB units)
    on exact achromatic pixels (`R == G == B`) so neutral grayscale images have exact `a* = b* = 0`.
    """
    validate_rgb_float(img)
    clipped = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)
    lab = cv2.cvtColor(clipped, cv2.COLOR_RGB2LAB)
    achromatic = (clipped[:, :, 0] == clipped[:, :, 1]) & (clipped[:, :, 1] == clipped[:, :, 2])
    if np.any(achromatic):
        lab[achromatic, 1] = 0.0
        lab[achromatic, 2] = 0.0
    return np.ascontiguousarray(lab, dtype=np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert a float32 CIE-LAB image back to float32 RGB clipped to `[0, 1]`.

    Parameters
    ----------
    lab : np.ndarray
        Input CIE-LAB image of shape `(H, W, 3)` and dtype `float32`.

    Returns
    -------
    np.ndarray
        Output RGB image of shape `(H, W, 3)` and dtype `float32` in `[0, 1]`.
    """
    validate_rgb_float(lab, name="lab")
    rgb = cv2.cvtColor(np.ascontiguousarray(lab, dtype=np.float32), cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(np.clip(rgb, 0.0, 1.0), dtype=np.float32)


def luminance(img: np.ndarray) -> np.ndarray:
    """Compute single-channel BT.601 luminance `L = 0.299*R + 0.587*G + 0.114*B` in `[0, 1]`.

    Parameters
    ----------
    img : np.ndarray
        Input RGB image of shape `(H, W, 3)` and dtype `float32` in `[0, 1]`.

    Returns
    -------
    np.ndarray
        Grayscale luminance map of shape `(H, W)` and dtype `float32` in `[0, 1]`.
    """
    validate_rgb_float(img)
    lum = LUM_R * img[:, :, 0] + LUM_G * img[:, :, 1] + LUM_B * img[:, :, 2]
    return np.ascontiguousarray(np.clip(lum, 0.0, 1.0), dtype=np.float32)
