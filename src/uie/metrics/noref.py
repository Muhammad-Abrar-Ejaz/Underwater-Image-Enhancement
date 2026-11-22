"""No-reference underwater image quality metrics: UIQM, UCIQE, entropy, and average gradient.

Locked Project Conventions (`D-012` and `D-013` in `MEMORY.md` & `DECISIONS_AND_ASSUMPTIONS.md`):
    1. UIQM (`D-012` — Panetta, Gao & Agaian, 2016; documented stabilized project convention):
        - Input scaling: Convert RGB input (`float32` `[0, 1]` or `uint8` `[0, 255]`) to
          `float64` on `[0, 255]`.
        - Composite weights (Panetta et al., 2016, Eq. 15):
            UIQM = 0.0282 * UICM + 0.2953 * UISM + 3.5753 * UIConM
        - UICM (Eq. 1-6, paper-faithful):
            RG = R - G,   YB = 0.5 * (R + G) - B
            Sort all N = H * W pixels of each plane, trim T = floor(0.10 * N) from each tail
            (alpha_L = alpha_R = 0.10, keeping N_kept = N - 2*T >= 1 central pixels), compute
            trimmed mean `mu` and trimmed population variance `sigma^2 = sum((x - mu)^2) / N_kept`:
            UICM = -0.0268 * sqrt(mu_RG^2 + mu_YB^2) + 0.1586 * sqrt(sigma_RG^2 + sigma_YB^2)
        - UISM (Eq. 7-10, documented stabilized variant for zero-minimum blocks):
            For each channel `c in {R, G, B}` on `[0, 255]`, apply 3x3 Sobel filters
            (`scipy.ndimage.sobel(..., mode="reflect")`) along x and y, compute gradient
            magnitude `S_c = sqrt(G_x^2 + G_y^2)`, and fixed-scale edge map
            `E_c = I_c * (S_c / 255.0)`. Partition `E_c` into non-overlapping `8 x 8` blocks
            (cropped to `(H // 8) * 8` by `(W // 8) * 8`, or 1 full block if `min(H, W) < 8`),
            and compute regularized block EME (`+1.0` on the 0-255 scale to prevent division by
            zero when a block contains a locally flat pixel):
            EME_c = (2 / (k_1 * k_2)) * sum_{b} ln((E_{max, c, b} + 1.0) / (E_{min, c, b} + 1.0))
            UISM  = 0.299 * EME_R + 0.587 * EME_G + 0.114 * EME_B
        - UIConM (Eq. 11-14, documented benchmark variant: exact PLIP block ratio + arithmetic
          mean of block contrast entropy):
            On grayscale intensity `I = 0.299*R + 0.587*G + 0.114*B in [0, 255]` partitioned
            into non-overlapping `8 x 8` blocks, compute PLIP subtraction and addition with
            PLIP range constant `M = 1026.0`:
            Delta_b = (I_{max, b} - I_{min, b}) / (1.0 - I_{min, b} / M)
            Sigma_b = I_{max, b} + I_{min, b} - (I_{max, b} * I_{min, b}) / M
            r_b     = Delta_b / Sigma_b   (0 if Sigma_b <= 0 or Delta_b <= 0)
            UIConM  = (1 / (k_1 * k_2)) * sum_{b} ( - r_b * ln(r_b) )
            with boundary values `0 * ln(0) := 0` and `1 * ln(1) := 0`.
            Note: `f(r) = -r * ln(r)` is an entropy curve on `[0, 1]` that increases on
            `(0, e^{-1})`, peaks at `r = e^{-1} ≈ 0.3679`, and decreases to `0` as `r -> 1`.

    2. UCIQE (`D-013` — Yang & Sowmya, 2015; documented project convention):
        - CIELAB scaling: Convert float32 RGB in `[0, 1]` to unshifted CIE 1976 `(L*, a*, b*)`
          (`L* in [0, 100]`, `a*, b* in [-127, 127]` where neutral gray has `a* = b* = 0`),
          and normalize by reference white lightness `100.0`:
            L_n = L* / 100.0,   a_n = a* / 100.0,   b_n = b* / 100.0
        - Chroma standard deviation (`sigma_c`):
            C_n(x)  = sqrt(a_n(x)^2 + b_n(x)^2)
            sigma_c = std(C_n)
        - Luminance contrast (`con_l`):
            - Default `con_l_mode = "tail_mean_1pct"` (locked in `D-013`):
              Sort `L_n` of length `N = H * W`, take `k = max(1, floor(0.01 * N))`, and compute:
              con_l = mean(top k brightest pixels of L_n) - mean(bottom k darkest pixels of L_n)
            - Comparison mode `con_l_mode = "percentile_99_1"`:
              con_l = percentile(L_n, 99) - percentile(L_n, 1)
        - Mean saturation (`mu_s`):
            - Default `sat_mode = "paper_cl"` (Yang & Sowmya `C* / L*` with documented dark-pixel
              numerical stability floor `L_floor = 0.01`, corresponding to `L* = 1.0`):
              S(x) = 0.0 if L_n(x) <= 1e-6 else C_n(x) / max(L_n(x), 0.01)
            - Comparison mode `sat_mode = "sin_cl"` (bounded sine angle):
              S(x) = C_n(x) / sqrt(C_n(x)^2 + L_n(x)^2 + 1e-12)
            mu_s = mean(S)
        - Composite UCIQE (Yang & Sowmya, 2015, Eq. 2):
            UCIQE = 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s

    3. Shannon Entropy (`entropy(img)`):
        H = - sum_{k=0}^{255} p_k * log2(p_k)   (in bits, [0, 8], on 256-bin uint8 luminance)

    4. Average Gradient (`average_gradient(img)`):
        AG = mean_{y < H-1, x < W-1} sqrt((g_x(y, x)^2 + g_y(y, x)^2) / 2)   on [0, 1] luminance.

References:
    Panetta, Gao & Agaian (2016), IEEE JOE 41(3):541-551;
    Yang & Sowmya (2015), IEEE TIP 24(12):6062-6071;
    ARCHITECTURE.md §5.8 (`metrics/noref.py`); MEMORY.md D-011..D-013, G-012; TASKS.md T-602, T-603.

Viva notes:
    No-reference metrics (UIQM and UCIQE) are essential for evaluating underwater images that
    have no reference (such as `challenging_60`) and because UIEB reference images are themselves
    volunteer-selected outputs rather than physical ground truth. However, because UIQM and UCIQE
    are linear combinations of colourful variance, edge contrast, and saturation, they can
    sometimes reward over-saturation, noise amplification, or harsh sharpening. Furthermore,
    published codebases differ in internal normalisation details, so we lock our exact
    mathematical conventions (`D-012`, `D-013`), apply the exact same function to all methods,
    and always pair numerical scores with visual inspection.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import sobel

from uie.color import LUM_B, LUM_G, LUM_R, luminance, rgb_to_lab
from uie.io_utils import to_float

EPS = 1e-6
UINT8_MAX = 255.0
BLOCK_SIZE = 8

# UIQM published constants (Panetta et al., 2016)
UIQM_C1 = 0.0282
UIQM_C2 = 0.2953
UIQM_C3 = 3.5753
UICM_K_MEAN = -0.0268
UICM_K_STD = 0.1586
UICM_ALPHA_TRIM = 0.10
UISM_EME_REG = 1.0
PLIP_GAMMA = 1026.0

# UCIQE published constants (Yang & Sowmya, 2015)
UCIQE_C1 = 0.4680
UCIQE_C2 = 0.2745
UCIQE_C3 = 0.2576
LAB_NORM_SCALE = 100.0
UCIQE_L_FLOOR = 0.01  # Documented dark-pixel floor (L* = 1.0 out of 100) for C/L stability
VALID_CON_L_MODES = ("tail_mean_1pct", "percentile_99_1")
VALID_SAT_MODES = ("paper_cl", "sin_cl")


def _to_rgb_float32_01(img: np.ndarray) -> np.ndarray:
    """Validate and convert an RGB `uint8` `[0, 255]` or float `[0, 1]` image to `float32`."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel RGB image of shape (H, W, 3), "
            f"got {getattr(img, 'shape', type(img))}"
        )
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Image cannot be empty, got shape {img.shape}")

    if img.dtype == np.uint8:
        return to_float(img)

    if not np.issubdtype(img.dtype, np.floating):
        raise ValueError(f"Expected uint8 or floating-point RGB image, got dtype {img.dtype}")

    if np.any(np.isnan(img)) or np.any(np.isinf(img)):
        raise ValueError("Input image contains NaN or Inf values")

    max_v = float(np.max(img))
    min_v = float(np.min(img))
    if min_v < -1e-4 or max_v > 255.0 + 1e-3:
        raise ValueError(f"Image values out of range: min={min_v:.4f}, max={max_v:.4f}")

    if max_v > 1.0 + 1e-4:
        arr = np.clip(img.astype(np.float32), 0.0, 255.0) / np.float32(UINT8_MAX)
        return np.ascontiguousarray(arr, dtype=np.float32)

    return np.ascontiguousarray(np.clip(img.astype(np.float32), 0.0, 1.0), dtype=np.float32)


def _extract_blocks_2d(arr: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Partition a 2-D array into `(n_blocks, block_h, block_w)` non-overlapping blocks."""
    h, w = arr.shape
    if h < block_size or w < block_size:
        return arr.reshape(1, h, w)

    k1 = h // block_size
    k2 = w // block_size
    cropped = arr[: k1 * block_size, : k2 * block_size]
    reshaped = cropped.reshape(k1, block_size, k2, block_size).swapaxes(1, 2)
    return reshaped.reshape(k1 * k2, block_size, block_size)


def _alpha_trimmed_stats(plane: np.ndarray, alpha: float = UICM_ALPHA_TRIM) -> tuple[float, float]:
    """Compute symmetric alpha-trimmed mean and population variance of `plane`."""
    flat = np.sort(plane.ravel().astype(np.float64))
    n_total = flat.size
    trim_count = int(np.floor(float(alpha) * float(n_total)))
    if 2 * trim_count >= n_total:
        kept = flat
    elif trim_count > 0:
        kept = flat[trim_count : n_total - trim_count]
    else:
        kept = flat

    mean_val = float(np.mean(kept, dtype=np.float64))
    diff = kept - mean_val
    var_val = float(np.mean(diff * diff, dtype=np.float64))
    return mean_val, var_val


def uicm(img: np.ndarray) -> float:
    """Compute Underwater Image Colorfulness Measure (UICM) on `[0, 255]` RGB scale (`D-012`)."""
    rgb_01 = _to_rgb_float32_01(img)
    rgb_255 = rgb_01.astype(np.float64) * UINT8_MAX

    r_ch = rgb_255[:, :, 0]
    g_ch = rgb_255[:, :, 1]
    b_ch = rgb_255[:, :, 2]

    rg = r_ch - g_ch
    yb = 0.5 * (r_ch + g_ch) - b_ch

    mu_rg, var_rg = _alpha_trimmed_stats(rg, alpha=UICM_ALPHA_TRIM)
    mu_yb, var_yb = _alpha_trimmed_stats(yb, alpha=UICM_ALPHA_TRIM)

    mean_term = float(np.sqrt(mu_rg * mu_rg + mu_yb * mu_yb))
    std_term = float(np.sqrt(var_rg + var_yb))
    return float(UICM_K_MEAN * mean_term + UICM_K_STD * std_term)


def uism(img: np.ndarray, block_size: int = BLOCK_SIZE) -> float:
    """Compute Underwater Image Sharpness Measure (UISM) using Sobel + regularized EME (`D-012`)."""
    rgb_01 = _to_rgb_float32_01(img)
    rgb_255 = rgb_01.astype(np.float64) * UINT8_MAX

    weights = (LUM_R, LUM_G, LUM_B)
    uism_total = 0.0

    for c_idx, w_c in enumerate(weights):
        ch = rgb_255[:, :, c_idx]
        gx = sobel(ch, axis=1, mode="reflect")
        gy = sobel(ch, axis=0, mode="reflect")
        grad_mag = np.sqrt(gx * gx + gy * gy)

        # Fixed 1/255 scaling (no image-dependent global peak normalization)
        edge_weighted = ch * (grad_mag / UINT8_MAX)
        blocks = _extract_blocks_2d(edge_weighted, block_size=block_size)

        b_max = np.max(blocks, axis=(1, 2))
        b_min = np.min(blocks, axis=(1, 2))

        ratios = (b_max + UISM_EME_REG) / (b_min + UISM_EME_REG)
        eme_c = float(2.0 * np.mean(np.log(ratios), dtype=np.float64))
        uism_total += w_c * eme_c

    return float(uism_total)


def plip_contrast_entropy_term(r: float | np.ndarray) -> np.ndarray:
    """Evaluate `-r * ln(r)` on `r in [0, 1]` with boundary conventions `0*ln(0)=0`, `1*ln(1)=0`."""
    r_arr = np.asarray(r, dtype=np.float64)
    out = np.zeros_like(r_arr, dtype=np.float64)
    valid = (r_arr > 0.0) & (r_arr < 1.0)
    out[valid] = -r_arr[valid] * np.log(r_arr[valid])
    return out


def uiconm(img: np.ndarray, block_size: int = BLOCK_SIZE) -> float:
    """Compute Underwater Image Contrast Measure (UIConM) via PLIP block contrast entropy."""
    rgb_01 = _to_rgb_float32_01(img)
    gray_255 = luminance(rgb_01).astype(np.float64) * UINT8_MAX

    blocks = _extract_blocks_2d(gray_255, block_size=block_size)
    i_max = np.max(blocks, axis=(1, 2))
    i_min = np.min(blocks, axis=(1, 2))

    # PLIP subtraction (Delta) and PLIP addition (Sigma) with M = PLIP_GAMMA = 1026.0
    delta_plip = (i_max - i_min) / (1.0 - i_min / PLIP_GAMMA)
    sigma_plip = i_max + i_min - (i_max * i_min) / PLIP_GAMMA

    ratios = np.zeros_like(delta_plip, dtype=np.float64)
    non_zero = (sigma_plip > EPS) & (delta_plip > 0.0)
    ratios[non_zero] = np.clip(delta_plip[non_zero] / sigma_plip[non_zero], 0.0, 1.0)

    entropy_terms = plip_contrast_entropy_term(ratios)
    return float(np.mean(entropy_terms, dtype=np.float64))


def uiqm(img: np.ndarray, block_size: int = BLOCK_SIZE) -> dict[str, float]:
    """Compute `{"uicm", "uism", "uiconm", "uiqm"}` per locked convention `D-012`."""
    val_uicm = uicm(img)
    val_uism = uism(img, block_size=block_size)
    val_uiconm = uiconm(img, block_size=block_size)
    val_uiqm = float(UIQM_C1 * val_uicm + UIQM_C2 * val_uism + UIQM_C3 * val_uiconm)
    return {
        "uicm": val_uicm,
        "uism": val_uism,
        "uiconm": val_uiconm,
        "uiqm": val_uiqm,
    }


def uciqe_components(
    img: np.ndarray,
    con_l_mode: str = "tail_mean_1pct",
    sat_mode: str = "paper_cl",
    l_floor: float = UCIQE_L_FLOOR,
) -> dict[str, float]:
    """Compute UCIQE and its CIELAB components `{"sigma_c", "con_l", "mu_s", "uciqe"}`."""
    if con_l_mode not in VALID_CON_L_MODES:
        raise ValueError(f"con_l_mode must be one of {VALID_CON_L_MODES}, got {con_l_mode!r}")
    if sat_mode not in VALID_SAT_MODES:
        raise ValueError(f"sat_mode must be one of {VALID_SAT_MODES}, got {sat_mode!r}")
    if isinstance(l_floor, bool) or l_floor <= 0.0:
        raise ValueError(f"l_floor must be > 0, got {l_floor!r}")

    rgb_01 = _to_rgb_float32_01(img)
    lab = rgb_to_lab(rgb_01).astype(np.float64)

    # Unshifted CIE 1976 (L*, a*, b*) normalized by reference white lightness 100.0
    l_n = np.clip(lab[:, :, 0] / LAB_NORM_SCALE, 0.0, 1.0)
    a_n = lab[:, :, 1] / LAB_NORM_SCALE
    b_n = lab[:, :, 2] / LAB_NORM_SCALE

    # 1. Chroma standard deviation (sigma_c)
    chroma = np.sqrt(a_n * a_n + b_n * b_n)
    sigma_c = float(np.std(chroma, dtype=np.float64))

    # 2. Luminance contrast (con_l)
    flat_l = np.sort(l_n.ravel())
    if con_l_mode == "tail_mean_1pct":
        k_tail = max(1, int(np.floor(0.01 * float(flat_l.size))))
        top_mean = float(np.mean(flat_l[-k_tail:], dtype=np.float64))
        bot_mean = float(np.mean(flat_l[:k_tail], dtype=np.float64))
        con_l = max(0.0, top_mean - bot_mean)
    else:
        p99 = float(np.percentile(flat_l, 99))
        p1 = float(np.percentile(flat_l, 1))
        con_l = max(0.0, p99 - p1)

    # 3. Mean saturation (mu_s)
    if sat_mode == "paper_cl":
        sat_map = np.zeros_like(l_n, dtype=np.float64)
        bright_mask = l_n > EPS
        denom = np.maximum(l_n[bright_mask], float(l_floor))
        sat_map[bright_mask] = chroma[bright_mask] / denom
    else:
        sat_map = chroma / np.sqrt(chroma * chroma + l_n * l_n + 1e-12)

    mu_s = float(np.mean(sat_map, dtype=np.float64))
    score = float(UCIQE_C1 * sigma_c + UCIQE_C2 * con_l + UCIQE_C3 * mu_s)
    return {
        "sigma_c": sigma_c,
        "con_l": con_l,
        "mu_s": mu_s,
        "uciqe": score,
    }


def uciqe(
    img: np.ndarray,
    con_l_mode: str = "tail_mean_1pct",
    sat_mode: str = "paper_cl",
    l_floor: float = UCIQE_L_FLOOR,
) -> float:
    """Compute composite UCIQE score per locked convention `D-013`."""
    return uciqe_components(
        img,
        con_l_mode=con_l_mode,
        sat_mode=sat_mode,
        l_floor=l_floor,
    )["uciqe"]


def entropy(img: np.ndarray) -> float:
    """Compute Shannon entropy (in bits, `[0, 8]`) of the 256-bin uint8 grayscale histogram."""
    rgb_01 = _to_rgb_float32_01(img)
    lum_01 = luminance(rgb_01)
    gray_u8 = np.clip(np.rint(lum_01 * np.float32(UINT8_MAX)), 0.0, 255.0).astype(np.uint8)

    counts = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / float(gray_u8.size)
    return float(-np.sum(probs * np.log2(probs), dtype=np.float64))


def average_gradient(img: np.ndarray) -> float:
    """Compute average spatial gradient `mean(sqrt((gx^2 + gy^2) / 2))` on `[0, 1]` grayscale."""
    rgb_01 = _to_rgb_float32_01(img)
    lum = luminance(rgb_01).astype(np.float64)
    h, w = lum.shape
    if h < 2 or w < 2:
        return 0.0

    gx = lum[:-1, 1:] - lum[:-1, :-1]
    gy = lum[1:, :-1] - lum[:-1, :-1]
    grad = np.sqrt(0.5 * (gx * gx + gy * gy))
    return float(np.mean(grad, dtype=np.float64))
