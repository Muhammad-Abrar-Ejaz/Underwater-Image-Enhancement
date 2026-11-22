"""Red-channel compensation and gray-world white balance for underwater colour correction.

Equations:
    1. Red-channel compensation (Ancuti et al., 2018):
        I'_R(x) = I_R(x) + alpha * (mean(I_G) - mean(I_R)) * (1 - I_R(x)) * I_G(x)
       applied when `not only_if_deficient` or `mean(I_R) < mean(I_G)`.
       Optional blue-channel compensation for turbid green water (`compensate_blue=True`):
        I'_B(x) = I_B(x) + alpha * (mean(I_G) - mean(I_B)) * (1 - I_B(x)) * I_G(x)
       applied only when `mean(I_B) < mean(I_G)`.

    2. Gray-world white balance (Buchsbaum, 1980):
        m_c = mean_x(I_c(x)),   c in {R, G, B}
        g   = (m_R + m_G + m_B) / 3
        k_c = g / max(m_c, EPS)
        I'_c(x) = clip(k_c * I_c(x), 0, 1)

References:
    Ancuti, Ancuti, De Vleeschouwer & Bekaert (2018), "Color Balance and Fusion for
    Underwater Image Enhancement", IEEE TIP;
    Buchsbaum (1980), "A spatial processor model for object colour perception";
    ARCHITECTURE.md §5.2 (`preprocessing/color_correction.py`); TASKS.md T-102, T-103.

Viva notes:
    In water, red light (~620-750 nm) is absorbed within the first few metres while
    green and blue penetrate much deeper. If we apply standard gray-world directly to
    a red-depleted underwater image, its tiny mean `m_R` causes a huge global gain
    `k_R = g / m_R` that blows up red sensor noise in dark background water and turns
    shadows magenta. Running Ancuti's red-channel compensation FIRST restores red
    proportionally to the well-preserved green channel `I_G(x)` and headroom `(1 - I_R(x))`,
    so red is added only where real scene signal exists. Gray-world can then safely
    remove the remaining global blue/green cast without over-amplifying dark noise.
"""

from __future__ import annotations

import numpy as np

from uie.color import validate_rgb_float

EPS = 1e-6  # Numerical safety floor for division (ARCHITECTURE.md §4.5)


def red_channel_compensation(
    img: np.ndarray,
    alpha: float = 1.0,
    only_if_deficient: bool = True,
    compensate_blue: bool = False,
) -> np.ndarray:
    """Restore attenuated red (and optionally blue) channel using the green channel.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    alpha : float, default=1.0
        Compensation gain factor (`alpha >= 0`).
    only_if_deficient : bool, default=True
        If True, only compensate red when `mean(I_R) < mean(I_G)`.
    compensate_blue : bool, default=False
        If True and `mean(I_B) < mean(I_G)`, also compensate the blue channel
        (useful for coastal turbid green water).

    Returns
    -------
    np.ndarray
        Colour-compensated float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    if isinstance(alpha, bool) or alpha < 0.0:
        raise ValueError(f"alpha must be a non-negative float, got {alpha!r}")

    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)
    out = src.copy()

    ir = src[:, :, 0]
    ig = src[:, :, 1]
    ib = src[:, :, 2]

    mean_r = float(np.mean(ir))
    mean_g = float(np.mean(ig))
    mean_b = float(np.mean(ib))

    gain_alpha = np.float32(alpha)
    if (not only_if_deficient) or (mean_r < mean_g):
        delta_rg = np.float32(mean_g - mean_r)
        out[:, :, 0] = ir + gain_alpha * delta_rg * (np.float32(1.0) - ir) * ig

    if compensate_blue and (mean_b < mean_g):
        delta_bg = np.float32(mean_g - mean_b)
        out[:, :, 2] = ib + gain_alpha * delta_bg * (np.float32(1.0) - ib) * ig

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Balance RGB channels using the Gray-World assumption (`mean_R ≈ mean_G ≈ mean_B`).

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.

    Returns
    -------
    np.ndarray
        White-balanced float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)

    channel_means = np.mean(src, axis=(0, 1), dtype=np.float64)
    target_gray = float(np.mean(channel_means))

    scales = (target_gray / np.maximum(channel_means, EPS)).astype(np.float32)
    out = src * scales.reshape(1, 1, 3)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
