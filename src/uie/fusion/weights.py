"""Four feature extraction weight maps and per-pixel normalisation (`src/uie/fusion/weights.py`).

Equations:
    Let `L(x) = 0.299*R(x) + 0.587*G(x) + 0.114*B(x)` be the luminance of branch `I_k`.

    1. Laplacian Contrast Weight (`weight_laplacian_contrast`):
        W_lap(x) = | conv2d(L, [[0, 1, 0], [1, -4, 1], [0, 1, 0]]) |

    2. Local Contrast Weight (`weight_local_contrast`):
        W_lc(x)  = | L(x) - blur_binomial_5x5(L)(x) |
       where `blur_binomial_5x5` uses the separable 1-D kernel `[1, 4, 6, 4, 1] / 16`.

    3. Saliency Weight (`weight_saliency`; Achanta et al., 2009 frequency-tuned saliency):
        (L*, a*, b*) = rgb_to_lab(I_k)
        mu_Lab       = mean_x(L*(x), a*(x), b*(x))
        Lab_blur(x)  = blur_binomial_5x5(L*, a*, b*)(x)
        W_sal(x)     = || mu_Lab - Lab_blur(x) ||_2
                     = sqrt((mu_L - L_blur)^2 + (mu_a - a_blur)^2 + (mu_b - b_blur)^2)

    4. Exposedness Weight (`weight_exposedness`):
        W_exp(x) = exp( - (L(x) - 0.5)^2 / (2 * sigma^2) ),   default sigma = 0.25

    5. Scaling & Linear Combination (`combine_weights`):
        Each raw map `M_j` (`j in {lap, lc, sal, exp}`) is scaled to `[0, 1]` by dividing by
        `max(max_x(M_j(x)), EPS)` (except `W_exp`, which is already analytically in `(0, 1]`,
        and is also peak-normalized by `max(max_x(M_j), EPS)` per ARCHITECTURE.md §5.5:
        "Each map is scaled to [0,1] by dividing by its max (floor EPS) before combining"):
            W_k(x) = c_1 * W̃_lap(x) + c_2 * W̃_lc(x) + c_3 * W̃_sal(x) + c_4 * W̃_exp(x)

    6. Per-Pixel Normalisation Across `K` Branches (`normalize_weights`):
        W̄_k(x) = (W_k(x) + delta) / (sum_{m=1}^K W_m(x) + K * delta),   default delta = 0.1
        Guarantees `W̄_k(x) in [0, 1]` and `sum_{k=1}^K W̄_k(x) == 1` at every pixel `(y, x)`.

References:
    Ancuti, Ancuti, Haber & Bekaert (2012), "Enhancing Underwater Images and Videos by Fusion",
    CVPR;
    Ancuti et al. (2018), "Color Balance and Fusion for Underwater Image Enhancement", IEEE TIP;
    Achanta, Hemami, Estrada & Susstrunk (2009), "Frequency-tuned Salient Region Detection", CVPR;
    ARCHITECTURE.md §5.5 (`fusion/weights.py`); TASKS.md T-402.

Viva notes:
    Why four different weight maps? No single quality measure captures everything we want from
    Branch A (CLAHE+gamma) and Branch B (UDCP):
    - `W_lap` picks sharp high-frequency edges and fine textures.
    - `W_lc` picks local mid-scale contrast differences against the 5x5 neighbourhood.
    - `W_sal` highlights large salient foreground objects that stand out from the background water.
    - `W_exp` penalises under-exposed (`L -> 0`, where UDCP darkens shadows) and over-exposed
      (`L -> 1`, where CLAHE+gamma can wash out bright haze) pixels, favouring well-exposed
      mid-tones near `L = 0.5`.
    Adding the regularisation constant `delta = 0.1` before dividing by the sum prevents division
    by zero in flat dark water and smooths harsh winner-take-all switches between the two branches.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import convolve

from uie.color import luminance, rgb_to_lab, validate_rgb_float
from uie.config import FusionCoeffsConfig
from uie.fusion.pyramids import blur_binomial

EPS = 1e-6  # Numerical floor for denominators (ARCHITECTURE.md §4.5)
EXPOSEDNESS_CENTER = 0.5
LAPLACIAN_KERNEL_3X3 = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, -4.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


def _validate_2d_luminance(L: np.ndarray, name: str = "L") -> None:
    """Validate that `L` is a 2-D float32 array."""
    if not isinstance(L, np.ndarray) or L.ndim != 2:
        raise ValueError(f"{name} must be a 2-D numpy.ndarray, got {getattr(L, 'shape', type(L))}")
    if L.shape[0] == 0 or L.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty, got shape {L.shape}")


def scale_map_to_unit_max(w_map: np.ndarray) -> np.ndarray:
    """Scale a non-negative 2-D weight map to `[0, 1]` by dividing by `max(max(w_map), EPS)`."""
    _validate_2d_luminance(w_map, name="w_map")
    clean = np.maximum(w_map.astype(np.float32, copy=False), np.float32(0.0))
    peak = float(np.max(clean))
    if peak < EPS:
        return np.zeros_like(clean, dtype=np.float32)
    scaled = clean / np.float32(max(peak, EPS))
    return np.ascontiguousarray(np.clip(scaled, 0.0, 1.0), dtype=np.float32)


def weight_laplacian_contrast(L: np.ndarray) -> np.ndarray:
    """Compute Laplacian contrast weight `|conv(L, [[0,1,0],[1,-4,1],[0,1,0]])|`."""
    _validate_2d_luminance(L)
    lum = L.astype(np.float32, copy=False)
    resp = convolve(lum, LAPLACIAN_KERNEL_3X3, mode="reflect")
    return np.ascontiguousarray(np.abs(resp), dtype=np.float32)


def weight_local_contrast(L: np.ndarray) -> np.ndarray:
    """Compute local contrast weight `|L - binomial5x5_blur(L)|`."""
    _validate_2d_luminance(L)
    lum = L.astype(np.float32, copy=False)
    blurred = blur_binomial(lum)
    return np.ascontiguousarray(np.abs(lum - blurred), dtype=np.float32)


def weight_saliency(img: np.ndarray) -> np.ndarray:
    """Compute frequency-tuned saliency weight `||Lab_mean - Lab_blurred(x)||_2` (Achanta 2009)."""
    validate_rgb_float(img)
    lab = rgb_to_lab(img)
    lab_mean = np.mean(lab, axis=(0, 1), dtype=np.float64).astype(np.float32).reshape(1, 1, 3)
    lab_blurred = blur_binomial(lab)
    diff = lab_mean - lab_blurred
    sal = np.sqrt(np.sum(diff * diff, axis=2, dtype=np.float32))
    return np.ascontiguousarray(sal, dtype=np.float32)


def weight_exposedness(L: np.ndarray, sigma: float = 0.25) -> np.ndarray:
    """Compute exposedness weight `exp(-(L - 0.5)^2 / (2 * sigma^2))`."""
    _validate_2d_luminance(L)
    if isinstance(sigma, bool) or sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma!r}")

    lum = L.astype(np.float32, copy=False)
    diff = lum - np.float32(EXPOSEDNESS_CENTER)
    denom = np.float32(2.0 * float(sigma) * float(sigma))
    exp_map = np.exp(-(diff * diff) / denom)
    return np.ascontiguousarray(np.clip(exp_map, 0.0, 1.0), dtype=np.float32)


def _extract_coeff_tuple(
    coeffs: FusionCoeffsConfig | dict[str, float] | Sequence[float] | None,
) -> tuple[float, float, float, float]:
    """Convert `coeffs` into a validated 4-tuple `(c_lap, c_lc, c_sal, c_exp)`."""
    if coeffs is None:
        return (1.0, 1.0, 1.0, 1.0)
    if isinstance(coeffs, FusionCoeffsConfig):
        vals = (coeffs.laplacian, coeffs.local_contrast, coeffs.saliency, coeffs.exposedness)
    elif isinstance(coeffs, dict):
        vals = (
            float(coeffs.get("laplacian", 1.0)),
            float(coeffs.get("local_contrast", 1.0)),
            float(coeffs.get("saliency", 1.0)),
            float(coeffs.get("exposedness", 1.0)),
        )
    elif isinstance(coeffs, Sequence) and len(coeffs) == 4:
        vals = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3]))
    else:
        raise ValueError(
            f"coeffs must be FusionCoeffsConfig, dict, or 4-element sequence, got {coeffs!r}"
        )

    if any(v < 0.0 for v in vals):
        raise ValueError(f"All weight coefficients must be >= 0, got {vals}")
    return vals


def combine_weights(
    maps: list[np.ndarray],
    coeffs: FusionCoeffsConfig | dict[str, float] | Sequence[float] | None = None,
) -> np.ndarray:
    """Scale each map in `maps` to `[0, 1]` by its max (`floor EPS`) and combine linearly."""
    if not isinstance(maps, list) or len(maps) != 4:
        raise ValueError(f"combine_weights expects a list of 4 weight maps, got {len(maps)}")

    shape = maps[0].shape
    for idx, m in enumerate(maps):
        _validate_2d_luminance(m, name=f"maps[{idx}]")
        if m.shape != shape:
            raise ValueError(f"All weight maps must share the same shape, got {m.shape} vs {shape}")

    c_vec = _extract_coeff_tuple(coeffs)
    combined = np.zeros(shape, dtype=np.float32)
    for m, c_val in zip(maps, c_vec):
        if c_val > 0.0:
            scaled_m = scale_map_to_unit_max(m)
            combined = combined + np.float32(c_val) * scaled_m

    return np.ascontiguousarray(np.maximum(combined, 0.0), dtype=np.float32)


def normalize_weights(W: list[np.ndarray], delta: float = 0.1) -> list[np.ndarray]:
    """Normalise `K` weight maps per pixel: `W̄_k = (W_k + delta) / (sum_m W_m + K * delta)`."""
    if not isinstance(W, list) or len(W) == 0:
        raise ValueError("W must be a non-empty list of 2-D weight maps")
    if isinstance(delta, bool) or delta < 0.0:
        raise ValueError(f"delta must be >= 0, got {delta!r}")

    shape = W[0].shape
    clean_maps: list[np.ndarray] = []
    for idx, w_k in enumerate(W):
        _validate_2d_luminance(w_k, name=f"W[{idx}]")
        if w_k.shape != shape:
            raise ValueError(f"Weight map shape mismatch: {w_k.shape} vs {shape}")
        clean_maps.append(np.maximum(w_k.astype(np.float32, copy=False), np.float32(0.0)))

    k_count = len(clean_maps)
    d_val = np.float32(delta)
    total = np.zeros(shape, dtype=np.float32)
    for w_k in clean_maps:
        total = total + w_k
    denom = total + np.float32(k_count) * d_val

    out: list[np.ndarray] = []
    if float(np.min(denom)) >= EPS:
        for w_k in clean_maps:
            norm_k = (w_k + d_val) / denom
            out.append(np.ascontiguousarray(np.clip(norm_k, 0.0, 1.0), dtype=np.float32))
    else:
        # Fallback when delta == 0 and all raw weights at some pixel are 0: assign equal weight 1/K
        uniform = np.float32(1.0 / float(k_count))
        safe_denom = np.maximum(denom, np.float32(EPS))
        zero_mask = denom < EPS
        for w_k in clean_maps:
            norm_k = np.where(zero_mask, uniform, (w_k + d_val) / safe_denom)
            out.append(np.ascontiguousarray(np.clip(norm_k, 0.0, 1.0), dtype=np.float32))

    return out


def compute_branch_weights(
    inputs: list[np.ndarray],
    sigma: float = 0.25,
    delta: float = 0.1,
    coeffs: FusionCoeffsConfig | dict[str, float] | Sequence[float] | None = None,
) -> tuple[list[np.ndarray], list[dict[str, np.ndarray]]]:
    """Compute all 4 scaled weight maps, combined weights, and normalised weights for `inputs`.

    Returns
    -------
    tuple[list[np.ndarray], list[dict[str, np.ndarray]]]
        - `norm_weights`: List of `K` normalised 2-D weight maps `W̄_k` summing to 1 per pixel.
        - `raw_breakdown`: List of `K` dicts with keys `{"laplacian", "local_contrast",
          "saliency", "exposedness", "combined"}` (each individual map scaled to `[0, 1]`).
    """
    if not isinstance(inputs, list) or len(inputs) == 0:
        raise ValueError("inputs must be a non-empty list of float32 RGB images")

    combined_list: list[np.ndarray] = []
    breakdowns: list[dict[str, np.ndarray]] = []

    for img in inputs:
        validate_rgb_float(img)
        lum = luminance(img)
        m_lap = weight_laplacian_contrast(lum)
        m_lc = weight_local_contrast(lum)
        m_sal = weight_saliency(img)
        m_exp = weight_exposedness(lum, sigma=sigma)

        w_comb = combine_weights([m_lap, m_lc, m_sal, m_exp], coeffs=coeffs)
        combined_list.append(w_comb)
        breakdowns.append(
            {
                "laplacian": scale_map_to_unit_max(m_lap),
                "local_contrast": scale_map_to_unit_max(m_lc),
                "saliency": scale_map_to_unit_max(m_sal),
                "exposedness": scale_map_to_unit_max(m_exp),
                "combined": w_comb,
            }
        )

    norm_list = normalize_weights(combined_list, delta=delta)
    return norm_list, breakdowns
