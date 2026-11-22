"""Custom Gaussian and Laplacian multi-scale pyramids (`src/uie/fusion/pyramids.py`).

Equations:
    1. 5-tap separable binomial Gaussian kernel (Burt & Adelson, 1983):
        w_1D = [1, 4, 6, 4, 1] / 16
        blur_binomial(I) = (I * w_1D^T) * w_1D   (with reflect boundary condition)

    2. Downsample (`downsample`):
        G_{l+1} = blur_binomial(G_l)[::2, ::2]

    3. Upsample / Expand (`expand(G_{l+1}, out_shape=(H_l, W_l))`):
        Insert G_{l+1} at even indices `[::2, ::2]` of a zero array `U` of shape `out_shape`,
        then convolve with `blur_binomial` and multiply by 4:
        expand(G_{l+1}, out_shape) = 4 * blur_binomial(U)
        (The factor of 4 compensates for 3 out of every 4 pixels in `U` being zero, so
        a constant signal `c` expands to `c`.)

    4. Effective level cap:
        levels_eff = max(1, min(levels, floor(log2(min(H, W))) - 3))

    5. Gaussian pyramid (`gaussian_pyramid(I, levels)`):
        G_0 = I;  G_l = downsample(G_{l-1}) for l = 1 .. levels_eff - 1.

    6. Laplacian pyramid (`laplacian_pyramid(I, levels)`):
        L_l = G_l - expand(G_{l+1}, shape(G_l))  for l = 0 .. levels_eff - 2
        L_{levels_eff - 1} = G_{levels_eff - 1}  (coarsest low-pass residual)

    7. Exact reconstruction (`collapse(lap_pyr)`):
        x = L_{levels_eff - 1}
        for l = levels_eff - 2 down to 0:
            x = expand(x, shape(L_l)) + L_l

References:
    Burt & Adelson (1983), "The Laplacian Pyramid as a Compact Image Code", IEEE Trans. Comm.;
    Ancuti et al. (2012 / 2018), multi-scale pyramid fusion for underwater enhancement;
    ARCHITECTURE.md §5.5 (`fusion/pyramids.py`); TASKS.md T-401.

Viva notes:
    If we blend two enhanced images directly at full resolution (`I_fused = W_A*I_A + W_B*I_B`),
    any sharp transition in the weight maps `W_A, W_B` creates visible seams and halo artefacts
    around object boundaries. A Laplacian pyramid decomposes each image into band-pass frequency
    layers (fine details at level 0, medium structures at middle levels, smooth illumination
    at the coarsest level), while a Gaussian pyramid smooths the weight maps at matching scales.
    Blending each frequency band at its own spatial scale mixes low frequencies over wide,
    gentle transitions and high frequencies over narrow transitions, completely avoiding seams.
    Passing `out_shape` explicitly into `expand()` guarantees exact reconstruction
    (`collapse(L) == I` to floating-point precision) even when image dimensions are odd.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import convolve1d

KERNEL_1D = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / np.float32(16.0)
EXPAND_SCALE = np.float32(4.0)
LEVEL_CAP_MARGIN = 3


def _validate_image_array(img: np.ndarray, name: str = "img") -> None:
    """Validate that `img` is a non-empty 2-D `(H, W)` or 3-D `(H, W, C)` numpy array."""
    if not isinstance(img, np.ndarray) or img.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be a 2-D or 3-D numpy.ndarray, got {getattr(img, 'shape', type(img))}"
        )
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError(f"{name} spatial dimensions must be >= 1, got {img.shape}")


def effective_levels(height: int, width: int, levels: int) -> int:
    """Compute capped pyramid depth `max(1, min(levels, floor(log2(min(H, W))) - 3))`."""
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 1:
        raise ValueError(f"levels must be a positive integer >= 1, got {levels!r}")
    min_side = min(height, width)
    if min_side < 2:
        return 1
    max_allowed = max(1, int(math.floor(math.log2(min_side))) - LEVEL_CAP_MARGIN)
    return max(1, min(levels, max_allowed))


def blur_binomial(img: np.ndarray) -> np.ndarray:
    """Smooth spatial axes `(0, 1)` of a 2-D or 3-D array with the 5-tap binomial filter."""
    _validate_image_array(img)
    src = img.astype(np.float32, copy=False)
    blurred_y = convolve1d(src, KERNEL_1D, axis=0, mode="reflect")
    blurred_xy = convolve1d(blurred_y, KERNEL_1D, axis=1, mode="reflect")
    return np.ascontiguousarray(blurred_xy, dtype=np.float32)


def downsample(img: np.ndarray) -> np.ndarray:
    """Blur `img` with the 5-tap binomial filter and decimate `[::2, ::2]`."""
    _validate_image_array(img)
    blurred = blur_binomial(img)
    decimated = blurred[::2, ::2]
    return np.ascontiguousarray(decimated, dtype=np.float32)


def expand(img: np.ndarray, out_shape: tuple[int, ...]) -> np.ndarray:
    """Upsample `img` to `out_shape` via zero-insertion at `[::2, ::2]`, binomial blur, and `* 4`.

    Note on boundary energy normalization:
    When `out_shape` has an odd dimension (or near reflect borders where even indices have
    slightly higher density than odd indices), zero-inserting at `[::2, ::2]` and convolving
    with `KERNEL_1D` causes the sum of filter weights hitting even indices to deviate slightly
    from `1/4` at the last row/column. Dividing by the exact impulse response of an all-ones
    array (`norm = blur_binomial(mask_ones)`) preserves exact `4 * blur_binomial(U)` in the
    interior while keeping constant signals completely flat (`expand(c) == c`) at odd-sized
    boundaries.
    """
    _validate_image_array(img)
    if len(out_shape) < 2:
        raise ValueError(f"out_shape must have at least 2 dimensions (H, W), got {out_shape}")

    target_h, target_w = int(out_shape[0]), int(out_shape[1])
    expected_h = (target_h + 1) // 2
    expected_w = (target_w + 1) // 2
    if img.shape[0] != expected_h or img.shape[1] != expected_w:
        raise ValueError(
            f"expand input shape {img.shape[:2]} incompatible with out_shape "
            f"{(target_h, target_w)} (expected {(expected_h, expected_w)})"
        )

    if img.ndim == 3:
        full_shape: tuple[int, ...] = (target_h, target_w, img.shape[2])
    else:
        full_shape = (target_h, target_w)

    upsampled = np.zeros(full_shape, dtype=np.float32)
    upsampled[::2, ::2] = img.astype(np.float32, copy=False)

    blurred = blur_binomial(upsampled) * EXPAND_SCALE

    # Exact border weight normalization for odd dimensions
    grid_mask = np.zeros((target_h, target_w), dtype=np.float32)
    grid_mask[::2, ::2] = 1.0
    weight_sum = blur_binomial(grid_mask) * EXPAND_SCALE
    if img.ndim == 3:
        blurred = blurred / np.maximum(weight_sum[:, :, None], np.float32(1e-6))
    else:
        blurred = blurred / np.maximum(weight_sum, np.float32(1e-6))

    return np.ascontiguousarray(blurred, dtype=np.float32)


def gaussian_pyramid(img: np.ndarray, levels: int = 5) -> list[np.ndarray]:
    """Build a multi-scale Gaussian pyramid `[G_0, G_1, ..., G_{L-1}]`."""
    _validate_image_array(img)
    n_levels = effective_levels(img.shape[0], img.shape[1], levels)

    pyr: list[np.ndarray] = [np.ascontiguousarray(img.astype(np.float32, copy=True))]
    for _ in range(1, n_levels):
        pyr.append(downsample(pyr[-1]))
    return pyr


def laplacian_pyramid(img: np.ndarray, levels: int = 5) -> list[np.ndarray]:
    """Build a multi-scale Laplacian pyramid `[L_0, ..., L_{L-1}]` where `L_{L-1} = G_{L-1}`."""
    g_pyr = gaussian_pyramid(img, levels=levels)
    n_levels = len(g_pyr)
    l_pyr: list[np.ndarray] = []

    for i in range(n_levels - 1):
        g_curr = g_pyr[i]
        g_next_expanded = expand(g_pyr[i + 1], g_curr.shape)
        diff = np.ascontiguousarray(g_curr - g_next_expanded, dtype=np.float32)
        l_pyr.append(diff)

    l_pyr.append(g_pyr[-1].copy())
    return l_pyr


def collapse(lap_pyr: list[np.ndarray]) -> np.ndarray:
    """Reconstruct an image from its Laplacian pyramid `[L_0, ..., L_{L-1}]`."""
    if not isinstance(lap_pyr, list) or len(lap_pyr) == 0:
        raise ValueError("lap_pyr must be a non-empty list of pyramid levels")

    current = np.ascontiguousarray(lap_pyr[-1].astype(np.float32, copy=True))
    for i in range(len(lap_pyr) - 2, -1, -1):
        fine_level = lap_pyr[i].astype(np.float32, copy=False)
        current = expand(current, fine_level.shape) + fine_level

    return np.ascontiguousarray(current, dtype=np.float32)
