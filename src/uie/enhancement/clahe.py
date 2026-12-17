"""Custom Contrast-Limited Adaptive Histogram Equalisation (CLAHE) and gamma correction (Branch A).

Equations:
    1. Per-tile contrast-limited histogram and CDF lookup table (`clahe_gray`):
        - Partition the reflect-padded `uint8` grayscale image `(H_p, W_p)` into
          `n_ty x n_tx` tiles of size `(h_t, w_t)`.
        - For each tile `(i, j)` with 256-bin histogram `h[k]` (`k = 0..255`):
            clip_abs  = max(1, int(clip_limit * h_t * w_t / 256))
            excess    = sum_{k=0}^{255} max(h[k] - clip_abs, 0)
            h_clip[k] = min(h[k], clip_abs) + (excess // 256) + 1_{k in spaced remainder bins}
            cdf[k]    = sum_{m=0}^{k} h_clip[m]
            lut[i, j, k] = clip(round(cdf[k] * 255 / (h_t * w_t)), 0, 255)

    2. Vectorized bilinear interpolation across the 4 nearest tile centres:
        - Tile-centre coordinates for pixel `(y, x)`:
            t_y = (y + 0.5) / h_t - 0.5,    t_x = (x + 0.5) / w_t - 0.5
            i_0 = floor(t_y), i_1 = i_0 + 1, w_y = clip(t_y - i_0, 0, 1)
            j_0 = floor(t_x), j_1 = j_0 + 1, w_x = clip(t_x - j_0, 0, 1)
            with `i_0, i_1` clamped to `[0, n_ty - 1]` and `j_0, j_1` to `[0, n_tx - 1]`.
        - Bilinear blend for pixel grey value `p = I(y, x)`:
            I'(y, x) = (1 - w_y)(1 - w_x) * lut[i_0, j_0, p]
                     + (1 - w_y) * w_x    * lut[i_0, j_1, p]
                     + w_y * (1 - w_x)    * lut[i_1, j_0, p]
                     + w_y * w_x          * lut[i_1, j_1, p]

    3. CIE-LAB lightness-only CLAHE (`clahe_lab`):
        (L, a, b) = rgb_to_lab(I),   L in [0, 100]
        L_8       = round(clip(L * 2.55, 0, 255))
        L'_8      = clahe_gray(L_8, clip_limit, tile_grid)
        L'        = L'_8 / 2.55
        I_clahe   = lab_to_rgb(L', a, b)

    4. Gamma correction (`apply_gamma`):
        I_gamma(x) = clip(I(x), 0, 1) ** gamma

References:
    Zuiderveld (1994), "Contrast Limited Adaptive Histogram Equalization", Graphics Gems IV;
    Pizer et al. (1987), "Adaptive histogram equalization and its variations", CVGIP;
    Ancuti et al. (2012 / 2018), underwater fusion enhancement;
    ARCHITECTURE.md §5.3 (`enhancement/clahe.py`); TASKS.md T-301, T-302.

Viva notes:
    Global histogram equalisation stretches the histogram of the entire image at once,
    which washes out local details when an underwater scene has both bright shallow
    regions and dark crevices. Ordinary AHE equalises small tiles independently, which
    massively amplifies sensor noise in flat water and creates visible square tile seams.
    CLAHE solves both problems: (1) capping each histogram bin at `clip_abs` bounds the
    maximum slope of the CDF (which is the local contrast gain) and redistributes the
    clipped pixels uniformly across all 256 bins so total pixel count is conserved; and
    (2) bilinearly interpolating the lookup tables of the 4 surrounding tile centres
    eliminates every tile seam. Applying CLAHE strictly to the `L` lightness channel in
    CIE-LAB enhances local contrast without shifting chromaticity `(a, b)`, and a subsequent
    power-law gamma (`gamma = 0.9 < 1`) gently lifts dark mid-tones.
"""

from __future__ import annotations

import numpy as np

from uie.color import lab_to_rgb, rgb_to_lab, validate_rgb_float

NUM_BINS = 256
LAB_L_TO_UINT8 = 2.55  # 255.0 / 100.0 (ARCHITECTURE.md §4.6, §5.3)


def _validate_clahe_params(clip_limit: float, tile_grid: tuple[int, int]) -> tuple[int, int]:
    """Validate `clip_limit` and `tile_grid` and return `(n_ty, n_tx)` as ints."""
    if isinstance(clip_limit, bool) or clip_limit <= 0.0:
        raise ValueError(f"clip_limit must be > 0, got {clip_limit!r}")
    if (
        not isinstance(tile_grid, (tuple, list))
        or len(tile_grid) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in tile_grid)
    ):
        raise ValueError(f"tile_grid must be a 2-tuple of positive integers, got {tile_grid!r}")
    return (int(tile_grid[0]), int(tile_grid[1]))


def _pad_to_tile_grid(
    img_u8: np.ndarray,
    n_ty: int,
    n_tx: int,
) -> tuple[np.ndarray, int, int]:
    """Step 1: Reflect-pad `img_u8` on bottom/right so shape is divisible by `(n_ty, n_tx)`."""
    h, w = img_u8.shape
    rem_y = h % n_ty
    rem_x = w % n_tx
    pad_y = (n_ty - rem_y) % n_ty
    pad_x = (n_tx - rem_x) % n_tx

    if pad_y == 0 and pad_x == 0:
        return img_u8.copy(), h, w

    padded = np.pad(img_u8, ((0, pad_y), (0, pad_x)), mode="reflect")
    return padded, h, w


def _build_tile_luts(
    padded_u8: np.ndarray,
    n_ty: int,
    n_tx: int,
    clip_limit: float,
) -> np.ndarray:
    """Step 2: Compute per-tile contrast-limited histograms, redistribute excess, and build LUTs.

    Follows ARCHITECTURE.md §5.3 step 2 (`clip_abs = max(1, int(clip_limit * ht * wt / 256))`)
    and OpenCV `CLAHE_Impl::apply` C++ truncation semantics (`static_cast<int>`), with
    strided remainder redistribution (`step = max(1, 256 // rem)`) across the 256 bins.
    """
    h_pad, w_pad = padded_u8.shape
    ht = h_pad // n_ty
    wt = w_pad // n_tx
    tile_pixels = ht * wt
    clip_abs = max(1, int(clip_limit * tile_pixels / NUM_BINS))

    luts = np.empty((n_ty, n_tx, NUM_BINS), dtype=np.float32)

    for i in range(n_ty):
        y0 = i * ht
        y1 = y0 + ht
        for j in range(n_tx):
            x0 = j * wt
            x1 = x0 + wt
            tile = padded_u8[y0:y1, x0:x1]

            hist = np.bincount(tile.ravel(), minlength=NUM_BINS).astype(np.int64)
            excess = int(np.sum(np.maximum(hist - clip_abs, 0)))
            hist = np.minimum(hist, clip_abs)

            # Uniform integer redistribution across all 256 bins
            hist += excess // NUM_BINS
            rem = excess % NUM_BINS
            if rem > 0:
                step = max(1, NUM_BINS // rem)
                indices = np.arange(0, rem * step, step)[:rem]
                hist[indices] += 1

            cdf = np.cumsum(hist, dtype=np.float64)
            lut_tile = np.rint(cdf * 255.0 / float(tile_pixels))
            luts[i, j, :] = np.clip(lut_tile, 0.0, 255.0).astype(np.float32)

    return luts


def _interpolate_tile_luts(
    padded_u8: np.ndarray,
    luts: np.ndarray,
    n_ty: int,
    n_tx: int,
) -> np.ndarray:
    """Step 3: Vectorized bilinear LUT interpolation between the 4 surrounding tile centres."""
    h_pad, w_pad = padded_u8.shape
    ht = h_pad // n_ty
    wt = w_pad // n_tx

    y_coords = np.arange(h_pad, dtype=np.float32)
    x_coords = np.arange(w_pad, dtype=np.float32)

    ty = (y_coords + np.float32(0.5)) / np.float32(ht) - np.float32(0.5)
    tx = (x_coords + np.float32(0.5)) / np.float32(wt) - np.float32(0.5)

    i0_raw = np.floor(ty).astype(np.int32)
    j0_raw = np.floor(tx).astype(np.int32)

    wy = np.clip(ty - i0_raw.astype(np.float32), 0.0, 1.0).reshape(h_pad, 1)
    wx = np.clip(tx - j0_raw.astype(np.float32), 0.0, 1.0).reshape(1, w_pad)

    i0 = np.clip(i0_raw, 0, n_ty - 1).reshape(h_pad, 1)
    i1 = np.clip(i0_raw + 1, 0, n_ty - 1).reshape(h_pad, 1)
    j0 = np.clip(j0_raw, 0, n_tx - 1).reshape(1, w_pad)
    j1 = np.clip(j0_raw + 1, 0, n_tx - 1).reshape(1, w_pad)

    p = padded_u8.astype(np.int32, copy=False)

    val_00 = luts[i0, j0, p]
    val_01 = luts[i0, j1, p]
    val_10 = luts[i1, j0, p]
    val_11 = luts[i1, j1, p]

    one = np.float32(1.0)
    out = (
        (one - wy) * (one - wx) * val_00
        + (one - wy) * wx * val_01
        + wy * (one - wx) * val_10
        + wy * wx * val_11
    )
    return out


def clahe_gray(
    img_u8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply custom 4-step CLAHE to a 2-D `uint8` grayscale image.

    Parameters
    ----------
    img_u8 : np.ndarray
        2-D grayscale image of shape `(H, W)` and dtype `uint8` in `[0, 255]`.
    clip_limit : float, default=2.0
        Contrast limit as a multiple of the average histogram bin count (`> 0`).
    tile_grid : tuple[int, int], default=(8, 8)
        Number of contextual tiles `(n_ty, n_tx)` along height and width.

    Returns
    -------
    np.ndarray
        Enhanced 2-D `uint8` grayscale image of shape `(H, W)`.
    """
    if not isinstance(img_u8, np.ndarray) or img_u8.ndim != 2:
        raise ValueError(
            f"clahe_gray expects a 2-D numpy.ndarray, got {getattr(img_u8, 'shape', type(img_u8))}"
        )
    if img_u8.dtype != np.uint8:
        raise ValueError(f"clahe_gray expects dtype uint8, got {img_u8.dtype}")
    if img_u8.shape[0] == 0 or img_u8.shape[1] == 0:
        raise ValueError(f"clahe_gray input cannot be empty, got shape {img_u8.shape}")

    n_ty, n_tx = _validate_clahe_params(clip_limit, tile_grid)

    # Step 1: Reflect-pad so H and W are divisible by tile_grid
    padded_u8, orig_h, orig_w = _pad_to_tile_grid(img_u8, n_ty=n_ty, n_tx=n_tx)

    # Step 2: Per-tile clipped histograms, excess redistribution, and CDF LUTs
    luts = _build_tile_luts(padded_u8, n_ty=n_ty, n_tx=n_tx, clip_limit=clip_limit)

    # Step 3: Vectorized bilinear LUT interpolation
    interp = _interpolate_tile_luts(padded_u8, luts, n_ty=n_ty, n_tx=n_tx)

    # Step 4: Crop padding, round, and return uint8
    cropped = interp[:orig_h, :orig_w]
    out_u8 = np.clip(np.rint(cropped), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out_u8, dtype=np.uint8)


def clahe_lab(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply custom CLAHE strictly to the `L` lightness channel of CIE-LAB.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    clip_limit : float, default=2.0
        Contrast limit as a multiple of average histogram bin count (`> 0`).
    tile_grid : tuple[int, int], default=(8, 8)
        Number of tiles `(n_ty, n_tx)` along height and width.

    Returns
    -------
    np.ndarray
        Contrast-enhanced float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    _validate_clahe_params(clip_limit, tile_grid)

    lab = rgb_to_lab(img)
    l_chan = lab[:, :, 0]
    l8 = np.clip(np.rint(l_chan * np.float32(LAB_L_TO_UINT8)), 0.0, 255.0).astype(np.uint8)

    l8_eq = clahe_gray(l8, clip_limit=clip_limit, tile_grid=tile_grid)
    lab_out = lab.copy()
    lab_out[:, :, 0] = l8_eq.astype(np.float32) / np.float32(LAB_L_TO_UINT8)

    return lab_to_rgb(lab_out)


def apply_gamma(img: np.ndarray, gamma: float = 0.9) -> np.ndarray:
    """Apply power-law gamma correction `out = clip(img, 0, 1) ** gamma`.

    Parameters
    ----------
    img : np.ndarray
        Input float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    gamma : float, default=0.9
        Positive gamma exponent (`gamma < 1` brightens mid-tones; `gamma > 1` darkens).

    Returns
    -------
    np.ndarray
        Gamma-corrected float32 RGB image in `[0, 1]` of shape `(H, W, 3)`.
    """
    validate_rgb_float(img)
    if isinstance(gamma, bool) or gamma <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma!r}")

    src = np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)
    if gamma == 1.0:
        return np.ascontiguousarray(src, dtype=np.float32)

    out = np.power(src, np.float32(gamma))
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
