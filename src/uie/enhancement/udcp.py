"""Underwater Dark Channel Prior (UDCP) dehazing and scene radiance recovery (Branch B).

Equations:
    1. Underwater Dark Channel (G and B channels only; Drews et al., 2013):
        m(x)       = min(I_G(x), I_B(x))
        I_dark(x)  = min_{y in Omega_patch(x)} m(y)

    2. Background (Veiling) Light Estimation `B`:
        Let Top(I_dark, p%) be the set of `max(1, round(H * W * p / 100))` pixels with
        the highest `I_dark` values (selected via `np.argpartition`).
        - If `method == "brightest"`: pick `x* = argmax_{x in Top} (I_R(x) + I_G(x) + I_B(x))`
          and set `B_raw = I(x*)`.
        - If `method == "mean"`: set `B_raw = mean_{x in Top} I(x)`.
        Clamp each channel for numerical stability:
            B_c = clip(B_raw,c, 0.05, 1.0),   c in {R, G, B}.

    3. Raw Transmission Estimation:
        t_raw(x) = clip(1 - omega * min_{y in Omega_patch(x)} min(I_G(y)/B_G, I_B(y)/B_B), 0, 1)

    4. Guided-Filter Transmission Refinement:
        radius   = max(4, round(guided_radius_frac * max(H, W)))
        t(x)     = clip(guided_filter(luminance(I), t_raw, radius, eps), 0, 1)

    5. Scene Radiance Recovery:
        J_c(x)   = clip((I_c(x) - B_c) / max(t(x), t0) + B_c, 0, 1),   c in {R, G, B}

References:
    He, Sun & Tang (2009 / 2011), "Single Image Haze Removal Using Dark Channel Prior",
    CVPR / IEEE TPAMI;
    Drews Jr., Nascimento, Moraes, Botelho & Campos (2013), "Transmission Estimation in
    Underwater Single Images", ICCV Workshops (UDCP);
    ARCHITECTURE.md §5.4 (`enhancement/udcp.py`); TASKS.md T-202, T-203.

Viva notes:
    In terrestrial fog (He et al.), all three RGB channels scatter similarly, so the dark
    channel takes the minimum across R, G, and B. Underwater, red light is absorbed by
    water within a few metres even in crystal-clear water (`I_R ≈ 0` everywhere), so standard
    3-channel DCP misinterprets missing red as 100% clear foreground (`t ≈ 1`) and fails to
    remove haze. UDCP (Drews et al.) computes the dark channel and transmission from only
    the green and blue channels `{G, B}`, which actually carry the backscatter veil.
    Parameter `omega < 1` (default 0.9) leaves a small amount of distant haze for depth
    perception, while `t0` (default 0.1) floors the denominator `max(t, t0)` so heavily
    veiled background water does not suffer extreme noise amplification or division by zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import minimum_filter

from uie.color import luminance, validate_rgb_float
from uie.config import PipelineConfig, UDCPConfig
from uie.enhancement.guided_filter import guided_filter

EPS = 1e-6  # Numerical safety floor (ARCHITECTURE.md §4.5)
BG_MIN_CLAMP = 0.05  # Minimum background light floor per channel (ARCHITECTURE.md §5.4)
BG_MAX_CLAMP = 1.0  # Maximum background light ceiling per channel
MIN_GUIDED_RADIUS = 4  # Minimum guided filter radius (ARCHITECTURE.md §5.4)
VALID_BG_METHODS = ("brightest", "mean")


def _validate_patch(patch: int) -> None:
    """Validate that `patch` is a positive odd integer."""
    if isinstance(patch, bool) or not isinstance(patch, int) or patch < 1 or patch % 2 == 0:
        raise ValueError(f"patch must be a positive odd integer, got {patch!r}")


def dark_channel_gb(img: np.ndarray, patch: int = 15) -> np.ndarray:
    """Compute the Underwater Dark Channel using only the Green and Blue channels.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    patch : int, default=15
        Odd spatial patch size for `scipy.ndimage.minimum_filter(..., mode="nearest")`.

    Returns
    -------
    np.ndarray
        2-D `float32` dark channel map of shape `(H, W)` in `[0, 1]`.
    """
    validate_rgb_float(img)
    _validate_patch(patch)

    src = np.clip(img, 0.0, 1.0)
    min_gb = np.minimum(src[:, :, 1], src[:, :, 2])
    dark = minimum_filter(min_gb, size=patch, mode="nearest")
    return np.ascontiguousarray(np.clip(dark, 0.0, 1.0), dtype=np.float32)


def estimate_background_light(
    img: np.ndarray,
    dark: np.ndarray,
    top_percent: float = 0.1,
    method: str = "brightest",
) -> np.ndarray:
    """Estimate the 3-channel background veiling light `B` from the brightest dark-channel pixels.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    dark : np.ndarray
        2-D `float32` dark channel map of shape `(H, W)`.
    top_percent : float, default=0.1
        Percentage `(0, 100]` of brightest pixels in `dark` to consider as background candidates
        (`0.1` means top `0.1%`, i.e. fraction `0.001` of pixels, at least 1 pixel).
    method : str, default="brightest"
        Candidate selection method: `"brightest"` (pixel with highest `R+G+B` sum) or
        `"mean"` (mean RGB across candidate pixels).

    Returns
    -------
    np.ndarray
        1-D `float32` array of shape `(3,)` representing `(B_R, B_G, B_B)` clamped to `[0.05, 1.0]`.
    """
    validate_rgb_float(img)
    if not isinstance(dark, np.ndarray) or dark.ndim != 2 or dark.shape != img.shape[:2]:
        raise ValueError(
            f"dark must be a 2-D array matching img spatial shape {img.shape[:2]}, "
            f"got {getattr(dark, 'shape', None)}"
        )
    if isinstance(top_percent, bool) or not (0.0 < top_percent <= 100.0):
        raise ValueError(f"top_percent must satisfy 0 < top_percent <= 100, got {top_percent!r}")
    if method not in VALID_BG_METHODS:
        raise ValueError(f"method must be one of {VALID_BG_METHODS}, got {method!r}")

    src = np.clip(img, 0.0, 1.0)
    n_pixels = dark.size
    n_candidates = max(1, min(n_pixels, int(round(n_pixels * (top_percent / 100.0)))))

    flat_dark = dark.ravel()
    flat_img = src.reshape(-1, 3)

    if n_candidates >= n_pixels:
        cand_indices = np.arange(n_pixels)
    else:
        part_idx = np.argpartition(flat_dark, n_pixels - n_candidates)
        cand_indices = part_idx[n_pixels - n_candidates :]

    candidates_rgb = flat_img[cand_indices]

    if method == "brightest":
        intensity_sum = np.sum(candidates_rgb, axis=1)
        # Deterministic tie-breaking: highest R+G+B sum, and lowest pixel index on ties
        order = np.lexsort((cand_indices, -intensity_sum))
        b_raw = candidates_rgb[order[0]]
    else:
        b_raw = np.mean(candidates_rgb, axis=0, dtype=np.float64).astype(np.float32)

    b_clamped = np.clip(b_raw, BG_MIN_CLAMP, BG_MAX_CLAMP)
    return np.ascontiguousarray(b_clamped, dtype=np.float32)


def estimate_transmission(
    img: np.ndarray,
    B: np.ndarray,
    patch: int = 15,
    omega: float = 0.9,
) -> np.ndarray:
    """Estimate the raw patch-wise transmission map `t_raw` from G and B normalized by `B`.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    B : np.ndarray
        Background light vector of shape `(3,)` in `[0.05, 1.0]`.
    patch : int, default=15
        Odd spatial window size for minimum filtering.
    omega : float, default=0.9
        Haze retention factor in `(0, 1]`.

    Returns
    -------
    np.ndarray
        2-D `float32` raw transmission map of shape `(H, W)` clipped to `[0, 1]`.
    """
    validate_rgb_float(img)
    _validate_patch(patch)
    if not isinstance(B, np.ndarray) or B.shape != (3,):
        raise ValueError(
            f"B must be a numpy.ndarray of shape (3,), got {getattr(B, 'shape', None)}"
        )
    if isinstance(omega, bool) or not (0.0 < omega <= 1.0):
        raise ValueError(f"omega must satisfy 0 < omega <= 1, got {omega!r}")

    src = np.clip(img, 0.0, 1.0)
    b_safe = np.maximum(B.astype(np.float32), np.float32(BG_MIN_CLAMP))

    norm_g = src[:, :, 1] / b_safe[1]
    norm_b = src[:, :, 2] / b_safe[2]
    min_norm_gb = np.minimum(norm_g, norm_b)

    dark_norm = minimum_filter(min_norm_gb, size=patch, mode="nearest")
    t_raw = np.float32(1.0) - np.float32(omega) * dark_norm
    return np.ascontiguousarray(np.clip(t_raw, 0.0, 1.0), dtype=np.float32)


def refine_transmission(
    img: np.ndarray,
    t: np.ndarray,
    radius: int,
    eps: float = 1e-3,
) -> np.ndarray:
    """Refine raw transmission `t` using the grayscale luminance of `img` as a guided-filter guide.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    t : np.ndarray
        2-D `float32` raw transmission map of shape `(H, W)`.
    radius : int
        Guided filter window radius `>= 1`.
    eps : float, default=1e-3
        Guided filter regularization epsilon `> 0`.

    Returns
    -------
    np.ndarray
        Refined 2-D `float32` transmission map of shape `(H, W)` clipped to `[0, 1]`.
    """
    validate_rgb_float(img)
    if not isinstance(t, np.ndarray) or t.ndim != 2 or t.shape != img.shape[:2]:
        raise ValueError(
            f"t must be a 2-D array matching img spatial shape {img.shape[:2]}, "
            f"got {getattr(t, 'shape', None)}"
        )

    guide_gray = luminance(img)
    t_refined = guided_filter(guide=guide_gray, src=t, radius=radius, eps=eps)
    return np.ascontiguousarray(np.clip(t_refined, 0.0, 1.0), dtype=np.float32)


def recover_scene(
    img: np.ndarray,
    t: np.ndarray,
    B: np.ndarray,
    t0: float = 0.1,
) -> np.ndarray:
    """Recover the dehazed scene radiance `J_c = (I_c - B_c) / max(t, t0) + B_c`.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    t : np.ndarray
        2-D `float32` transmission map of shape `(H, W)`.
    B : np.ndarray
        1-D `float32` background light vector of shape `(3,)`.
    t0 : float, default=0.1
        Lower bound on transmission (`0 < t0 < 1`) to prevent noise blow-up in distant haze.

    Returns
    -------
    np.ndarray
        Dehazed `float32` RGB scene radiance `J` in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    if not isinstance(t, np.ndarray) or t.ndim != 2 or t.shape != img.shape[:2]:
        raise ValueError(
            f"t must be a 2-D array matching img spatial shape {img.shape[:2]}, "
            f"got {getattr(t, 'shape', None)}"
        )
    if not isinstance(B, np.ndarray) or B.shape != (3,):
        raise ValueError(
            f"B must be a numpy.ndarray of shape (3,), got {getattr(B, 'shape', None)}"
        )
    if isinstance(t0, bool) or not (0.0 < t0 < 1.0):
        raise ValueError(f"t0 must satisfy 0 < t0 < 1, got {t0!r}")

    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)
    b_vec = B.astype(np.float32).reshape(1, 1, 3)
    t_safe = np.maximum(t.astype(np.float32), max(float(t0), EPS))[:, :, None]

    recovered = (src - b_vec) / t_safe + b_vec
    return np.ascontiguousarray(np.clip(recovered, 0.0, 1.0), dtype=np.float32)


def _percentile_stretch(
    img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0
) -> np.ndarray:
    """Optional per-channel 1-99 percentile contrast stretch (ARCHITECTURE.md §5.4 step 6)."""
    out = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        ch = img[:, :, c]
        lo = float(np.percentile(ch, low_pct))
        hi = float(np.percentile(ch, high_pct))
        if hi - lo > EPS:
            out[:, :, c] = (ch - lo) / (hi - lo)
        else:
            out[:, :, c] = ch
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def _extract_udcp_cfg(cfg: PipelineConfig | UDCPConfig | None) -> UDCPConfig:
    """Resolve a `PipelineConfig`, `UDCPConfig`, or `None` into a validated `UDCPConfig`."""
    if cfg is None:
        return UDCPConfig()
    if isinstance(cfg, PipelineConfig):
        cfg.validate()
        return cfg.enhance.udcp
    if isinstance(cfg, UDCPConfig):
        return cfg
    raise ValueError(f"Expected PipelineConfig or UDCPConfig, got {type(cfg).__name__}")


def udcp_dehaze(
    img: np.ndarray,
    cfg: PipelineConfig | UDCPConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the complete Branch B UDCP dehazing stage and return `(J, intermediates_dict)`.

    Parameters
    ----------
    img : np.ndarray
        Colour-corrected float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    cfg : PipelineConfig | UDCPConfig | None
        Configuration object containing UDCP parameters.

    Returns
    -------
    tuple[np.ndarray, dict[str, Any]]
        - `J` : Dehazed float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
        - `info` : Dictionary with keys `{"dark", "B", "t_raw", "t", "guided_radius"}`.
    """
    validate_rgb_float(img)
    u_cfg = _extract_udcp_cfg(cfg)

    h, w = img.shape[:2]
    guided_radius = max(MIN_GUIDED_RADIUS, int(round(u_cfg.guided_radius_frac * max(h, w))))

    dark = dark_channel_gb(img, patch=u_cfg.patch)
    b_light = estimate_background_light(
        img,
        dark,
        top_percent=u_cfg.bg_top_percent,
        method=u_cfg.bg_method,
    )
    t_raw = estimate_transmission(img, b_light, patch=u_cfg.patch, omega=u_cfg.omega)
    t_refined = refine_transmission(img, t_raw, radius=guided_radius, eps=u_cfg.guided_eps)
    recovered = recover_scene(img, t_refined, b_light, t0=u_cfg.t0)

    if u_cfg.post_stretch:
        recovered = _percentile_stretch(recovered)

    info: dict[str, Any] = {
        "dark": dark,
        "B": b_light,
        "t_raw": t_raw,
        "t": t_refined,
        "guided_radius": guided_radius,
    }
    return recovered, info
