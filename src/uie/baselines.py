"""Baseline methods registry and ablation configuration builders (`src/uie/baselines.py`).

Equations & Method Definitions:
    1. `raw`:
        I_out(x) = I(x)   (identity baseline)
    2. `he_global` (Custom global histogram equalisation on CIE-LAB lightness `L`):
        (L, a, b) = rgb_to_lab(I),   L_8 = round(clip(L * 2.55, 0, 255))
        h[k]      = count(L_8 == k),   cdf[k] = sum_{m=0}^k h[m]
        cdf_min   = min_{k : cdf[k] > 0} cdf[k]
        L'_8(x)   = round((cdf[L_8(x)] - cdf_min) * 255 / max(H*W - cdf_min, 1))
        I_out     = lab_to_rgb(L'_8 / 2.55, a, b)
    3. `gray_world`:
        I_out = gray_world(I)
    4. `clahe_only`:
        I_out = clahe_lab(I, clip_limit, tile_grid)
    5. `opencv_clahe` (Labelled library reference baseline ONLY — permitted by RULES.md §2.1):
        Applies `cv2.createCLAHE(clipLimit, tileGridSize)` to `L_8` in CIE-LAB.
    6. `udcp_only`:
        I_out, _ = udcp_dehaze(I, cfg.enhance.udcp)
    7. `gw_clahe`:
        I_out = clahe_lab(gray_world(I), clip_limit, tile_grid)
    8. `proposed`:
        I_out = UnderwaterEnhancer(cfg).enhance(I).output
    9. `abl_*` (8 ablation variants from ARCHITECTURE.md §5.9):
        - `abl_no_denoise`:        `preprocess.denoise.enabled = False`
        - `abl_no_redcomp`:        `preprocess.red_compensation.enabled = False`
        - `abl_no_grayworld`:      `preprocess.gray_world.enabled = False`
        - `abl_no_clahe_branch`:   `enhance.clahe.enabled = False`
        - `abl_no_udcp_branch`:    `enhance.udcp.enabled = False`
        - `abl_naive_blend`:       `fusion.mode = "naive_weighted"`
        - `abl_avg_blend`:         `fusion.mode = "average"`
        - `abl_no_sharpen`:        `sharpen.enabled = False`

References:
    ARCHITECTURE.md §5.7 (`baselines.py`), §5.9 (`ablation.py`);
    DESIGN.md §3.1 (Canonical method order and names);
    RULES.md §2.1 (Allowed and forbidden libraries); TASKS.md T-701.

Viva notes:
    Comparing our proposed multi-scale fusion pipeline against seven simpler classical
    baselines and eight single-component ablation variants isolates the exact contribution
    of every stage. In particular:
    - Comparing `clahe_only` against `he_global` demonstrates why adaptive local tile equalisation
      with contrast clipping beats global histogram equalisation.
    - Comparing `clahe_only` against `opencv_clahe` (clearly labelled as an off-the-shelf library
      reference) validates our custom 4-step CLAHE implementation on real benchmark data.
    - Comparing `proposed` against `gw_clahe`, `udcp_only`, and the `abl_*` variants proves
      whether combining colour correction, CLAHE+gamma, and UDCP via multi-scale Laplacian
      pyramid fusion achieves a better quality-vs-runtime trade-off than any individual branch.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from uie.color import lab_to_rgb, rgb_to_lab, validate_rgb_float
from uie.config import PipelineConfig, apply_overrides
from uie.enhancement.clahe import clahe_lab
from uie.enhancement.udcp import udcp_dehaze
from uie.pipeline import UnderwaterEnhancer
from uie.preprocessing.color_correction import gray_world

LAB_L_TO_UINT8 = 2.55
NUM_BINS = 256

# Canonical method keys and display names (DESIGN.md §3.1)
CANONICAL_BASELINES: tuple[str, ...] = (
    "raw",
    "he_global",
    "gray_world",
    "clahe_only",
    "opencv_clahe",
    "udcp_only",
    "gw_clahe",
    "proposed",
)

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "raw": "Raw",
    "he_global": "Hist. Eq.",
    "gray_world": "Gray-World",
    "clahe_only": "CLAHE (ours)",
    "opencv_clahe": "CLAHE (OpenCV, ref.)",
    "udcp_only": "UDCP (ours)",
    "gw_clahe": "GW + CLAHE",
    "proposed": "Proposed (fusion)",
    "abl_no_denoise": "Abl: No Denoise",
    "abl_no_redcomp": "Abl: No Red-Comp.",
    "abl_no_grayworld": "Abl: No Gray-World",
    "abl_no_clahe_branch": "Abl: No CLAHE Branch (UDCP only)",
    "abl_no_udcp_branch": "Abl: No UDCP Branch (CLAHE only)",
    "abl_naive_blend": "Abl: Naive Weighted Blend",
    "abl_avg_blend": "Abl: Average Blend",
    "abl_no_sharpen": "Abl: No Sharpen",
}

ABLATION_OVERRIDES: dict[str, dict[str, object]] = {
    "abl_no_denoise": {"preprocess.denoise.enabled": False},
    "abl_no_redcomp": {"preprocess.red_compensation.enabled": False},
    "abl_no_grayworld": {"preprocess.gray_world.enabled": False},
    "abl_no_clahe_branch": {"enhance.clahe.enabled": False},
    "abl_no_udcp_branch": {"enhance.udcp.enabled": False},
    "abl_naive_blend": {"fusion.mode": "naive_weighted"},
    "abl_avg_blend": {"fusion.mode": "average"},
    "abl_no_sharpen": {"sharpen.enabled": False},
}


def global_he_gray(img_u8: np.ndarray) -> np.ndarray:
    """Custom global 256-bin histogram equalisation on a 2-D `uint8` grayscale image."""
    if not isinstance(img_u8, np.ndarray) or img_u8.ndim != 2 or img_u8.dtype != np.uint8:
        raise ValueError("global_he_gray expects a 2-D uint8 array")

    hist = np.bincount(img_u8.ravel(), minlength=NUM_BINS).astype(np.int64)
    cdf = np.cumsum(hist)
    non_zero = cdf[cdf > 0]
    if non_zero.size == 0:
        return img_u8.copy()

    cdf_min = int(non_zero[0])
    total_pixels = int(img_u8.size)
    denom = total_pixels - cdf_min
    if denom <= 0:
        # Constant image: all pixels share a single intensity bin -> preserve unchanged
        return img_u8.copy()

    lut = np.clip(
        np.rint((cdf - cdf_min).astype(np.float64) * 255.0 / float(denom)),
        0.0,
        255.0,
    ).astype(np.uint8)
    return np.ascontiguousarray(lut[img_u8], dtype=np.uint8)


def global_he_lab(img: np.ndarray) -> np.ndarray:
    """Apply custom global histogram equalisation to the CIE-LAB `L` lightness channel."""
    validate_rgb_float(img)
    lab = rgb_to_lab(img)
    l8 = np.clip(np.rint(lab[:, :, 0] * np.float32(LAB_L_TO_UINT8)), 0.0, 255.0).astype(np.uint8)
    l8_eq = global_he_gray(l8)

    lab_out = lab.copy()
    lab_out[:, :, 0] = l8_eq.astype(np.float32) / np.float32(LAB_L_TO_UINT8)
    return lab_to_rgb(lab_out)


def opencv_clahe_lab_reference(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply OpenCV's `cv2.createCLAHE` to CIE-LAB `L` (LIBRARY REFERENCE BASELINE ONLY)."""
    validate_rgb_float(img)
    lab = rgb_to_lab(img)
    l8 = np.clip(np.rint(lab[:, :, 0] * np.float32(LAB_L_TO_UINT8)), 0.0, 255.0).astype(np.uint8)
    cv_clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
    l8_eq = cv_clahe.apply(l8)

    lab_out = lab.copy()
    lab_out[:, :, 0] = l8_eq.astype(np.float32) / np.float32(LAB_L_TO_UINT8)
    return lab_to_rgb(lab_out)


def build_methods(
    cfg: PipelineConfig | None = None,
    include_ablations: bool = True,
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Build the registry of enhancement methods bound to the active `PipelineConfig`."""
    active_cfg = cfg if cfg is not None else PipelineConfig()
    active_cfg.validate()

    clip_lim = active_cfg.enhance.clahe.clip_limit
    t_grid = active_cfg.enhance.clahe.tile_grid
    udcp_cfg = active_cfg.enhance.udcp
    proposed_enhancer = UnderwaterEnhancer(active_cfg)

    registry: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "raw": lambda img: np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32).copy(),
        "he_global": global_he_lab,
        "gray_world": gray_world,
        "clahe_only": lambda img: clahe_lab(img, clip_limit=clip_lim, tile_grid=t_grid),
        "opencv_clahe": lambda img: opencv_clahe_lab_reference(
            img, clip_limit=clip_lim, tile_grid=t_grid
        ),
        "udcp_only": lambda img: udcp_dehaze(img, udcp_cfg)[0],
        "gw_clahe": lambda img: clahe_lab(gray_world(img), clip_limit=clip_lim, tile_grid=t_grid),
        "proposed": lambda img: proposed_enhancer.enhance(img, return_intermediates=False).output,
    }

    if include_ablations:
        for abl_key, overrides in ABLATION_OVERRIDES.items():
            abl_cfg = apply_overrides(active_cfg, overrides)
            abl_enhancer = UnderwaterEnhancer(abl_cfg)
            registry[abl_key] = lambda img, enh=abl_enhancer: (
                enh.enhance(img, return_intermediates=False).output
            )

    return registry


# Default registry bound to initial default configuration (ARCHITECTURE.md §5.7)
METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = build_methods(
    PipelineConfig(),
    include_ablations=True,
)
