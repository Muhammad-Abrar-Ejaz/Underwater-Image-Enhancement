"""Multi-scale pyramid fusion and naive/average baseline fusion (`src/uie/fusion/fusion.py`).

Equations:
    1. Multi-scale Pyramid Fusion (`fuse_pyramid(inputs, weights, levels)`):
        For each branch `k in {1, ..., K}`:
            LP_k = laplacian_pyramid(I_k, levels)
            GP_k = gaussian_pyramid(W̄_k, levels)
        At each pyramid scale `l in {0, ..., L_eff - 1}`:
            R_l(y, x, c) = sum_{k=1}^K GP_k[l](y, x) * LP_k[l](y, x, c)
        Reconstruct and clip:
            I_fused = clip(collapse([R_0, ..., R_{L_eff - 1}]), 0, 1)

    2. Naive Weighted Blend (`fuse_naive(inputs, weights)` — for ablation):
        I_naive(y, x, c) = clip(sum_{k=1}^K W̄_k(y, x) * I_k(y, x, c), 0, 1)

    3. Plain Average Blend (`fuse_average(inputs)` — for ablation):
        I_avg(y, x, c) = clip((1 / K) * sum_{k=1}^K I_k(y, x, c), 0, 1)

References:
    Ancuti, Ancuti, Haber & Bekaert (2012), "Enhancing Underwater Images and Videos by Fusion",
    CVPR;
    Ancuti et al. (2018), "Color Balance and Fusion for Underwater Image Enhancement", IEEE TIP;
    Burt & Adelson (1983), Laplacian pyramid blending;
    ARCHITECTURE.md §5.5 (`fusion/fusion.py`); TASKS.md T-403.

Viva notes:
    Why do we use a Laplacian pyramid for the images `I_k` and a Gaussian pyramid for the
    weights `W̄_k`? A weight map `W̄_k` is a spatial mask in `[0, 1]` whose values must remain
    non-negative and sum to 1 at every scale (`sum_k GP_k[l] == 1`), which is guaranteed by
    low-pass Gaussian filtering (`gaussian_pyramid`). Meanwhile, the images `I_k` are split
    into band-pass detail layers (`laplacian_pyramid`) so high-frequency edges blend across a
    narrow transition zone at level 0 while low-frequency lighting and colour casts blend
    across a wide transition zone at coarse levels. This eliminates the halo seams that appear
    in `fuse_naive`.
"""

from __future__ import annotations

import numpy as np

from uie.color import validate_rgb_float
from uie.fusion.pyramids import collapse, gaussian_pyramid, laplacian_pyramid


def _validate_inputs_and_weights(
    inputs: list[np.ndarray],
    weights: list[np.ndarray] | None = None,
) -> tuple[int, int]:
    """Validate list of float32 RGB inputs and optional matching list of 2-D weight maps."""
    if not isinstance(inputs, list) or len(inputs) == 0:
        raise ValueError("inputs must be a non-empty list of float32 RGB images")

    first = inputs[0]
    validate_rgb_float(first, name="inputs[0]")
    h, w = first.shape[:2]

    for idx, img in enumerate(inputs):
        validate_rgb_float(img, name=f"inputs[{idx}]")
        if img.shape != first.shape:
            raise ValueError(
                f"All input images must have the same shape, got {img.shape} vs {first.shape}"
            )

    if weights is not None:
        if not isinstance(weights, list) or len(weights) != len(inputs):
            raise ValueError(
                f"weights must be a list of length {len(inputs)}, "
                f"got {len(weights) if isinstance(weights, list) else type(weights)}"
            )
        for idx, w_map in enumerate(weights):
            if not isinstance(w_map, np.ndarray) or w_map.ndim != 2 or w_map.shape != (h, w):
                raise ValueError(
                    f"weights[{idx}] must have 2-D shape {(h, w)}, "
                    f"got {getattr(w_map, 'shape', type(w_map))}"
                )

    return h, w


def fuse_pyramid(
    inputs: list[np.ndarray],
    weights: list[np.ndarray],
    levels: int = 5,
) -> np.ndarray:
    """Multi-scale Laplacian-pyramid fusion of `inputs` weighted by Gaussian pyramids."""
    _validate_inputs_and_weights(inputs, weights)
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 1:
        raise ValueError(f"levels must be a positive integer >= 1, got {levels!r}")

    if len(inputs) == 1:
        return np.ascontiguousarray(np.clip(inputs[0], 0.0, 1.0), dtype=np.float32)

    lap_pyrs = [laplacian_pyramid(img, levels=levels) for img in inputs]
    gauss_pyrs = [
        gaussian_pyramid(w_map.astype(np.float32, copy=False), levels=levels) for w_map in weights
    ]

    n_levels = len(lap_pyrs[0])
    blended_pyr: list[np.ndarray] = []

    for lvl in range(n_levels):
        acc = np.zeros_like(lap_pyrs[0][lvl], dtype=np.float32)
        for k in range(len(inputs)):
            w_lvl = gauss_pyrs[k][lvl][:, :, None]
            acc = acc + w_lvl * lap_pyrs[k][lvl]
        blended_pyr.append(np.ascontiguousarray(acc, dtype=np.float32))

    reconstructed = collapse(blended_pyr)
    return np.ascontiguousarray(np.clip(reconstructed, 0.0, 1.0), dtype=np.float32)


def fuse_naive(inputs: list[np.ndarray], weights: list[np.ndarray]) -> np.ndarray:
    """Single-scale direct pixel-wise weighted blend `sum_k W̄_k * I_k` (ablation baseline)."""
    h, w = _validate_inputs_and_weights(inputs, weights)
    acc = np.zeros((h, w, 3), dtype=np.float32)
    for img, w_map in zip(inputs, weights):
        acc = acc + w_map.astype(np.float32, copy=False)[:, :, None] * img
    return np.ascontiguousarray(np.clip(acc, 0.0, 1.0), dtype=np.float32)


def fuse_average(inputs: list[np.ndarray]) -> np.ndarray:
    """Equal-weight arithmetic mean of `inputs` (ablation baseline)."""
    h, w = _validate_inputs_and_weights(inputs, weights=None)
    acc = np.zeros((h, w, 3), dtype=np.float32)
    for img in inputs:
        acc = acc + img
    acc = acc / np.float32(float(len(inputs)))
    return np.ascontiguousarray(np.clip(acc, 0.0, 1.0), dtype=np.float32)
