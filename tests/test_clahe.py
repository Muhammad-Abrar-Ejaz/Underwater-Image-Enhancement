"""Unit tests for custom CLAHE (`clahe_gray`, `clahe_lab`) and `apply_gamma` (T-301..T-303).

References:
    ARCHITECTURE.md §5.3, §8; RULES.md §6; TASKS.md T-301, T-302, T-303.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from uie.color import lab_to_rgb, luminance, rgb_to_lab
from uie.enhancement.clahe import apply_gamma, clahe_gray, clahe_lab
from uie.io_utils import to_uint8


def test_clahe_gray_constant_image_stability() -> None:
    """1. Constant grayscale images remain valid uint8 without NaN, overflow, or seams."""
    for val in (0, 64, 128, 255):
        const_u8 = np.full((32, 48), val, dtype=np.uint8)
        orig = const_u8.copy()
        out = clahe_gray(const_u8, clip_limit=2.0, tile_grid=(4, 4))

        assert np.array_equal(const_u8, orig)
        assert out.shape == const_u8.shape
        assert out.dtype == np.uint8
        # Every tile is identical, so output must be spatially uniform across the whole image
        assert int(np.max(out)) == int(np.min(out))


def test_clahe_gray_smooth_gradient_no_visible_tile_borders() -> None:
    """2 & 6. Smooth 2-D gradient has bounded neighbouring-pixel jumps (no tile border seams)."""
    h, w = 64, 96
    yy = np.linspace(20, 230, h, dtype=np.float32)[:, None]
    xx = np.linspace(20, 230, w, dtype=np.float32)[None, :]
    grad_u8 = np.rint(0.5 * (yy + xx)).astype(np.uint8)

    out = clahe_gray(grad_u8, clip_limit=2.5, tile_grid=(8, 8))
    assert out.shape == (h, w)
    assert out.dtype == np.uint8

    # Check maximum step between adjacent horizontal and vertical pixels across tile boundaries
    diff_y = np.abs(np.diff(out.astype(np.int32), axis=0))
    diff_x = np.abs(np.diff(out.astype(np.int32), axis=1))
    assert int(np.max(diff_y)) <= 8
    assert int(np.max(diff_x)) <= 8


def test_clahe_gray_widens_low_contrast_histogram_and_clip_limit_monotonicity(
    hazy_img: np.ndarray,
) -> None:
    """3. Low-contrast image histogram widens, and larger `clip_limit` yields higher contrast."""
    gray_u8 = to_uint8(luminance(hazy_img))
    # Use (4, 4) tiles on 64x80 so each tile has 320 >= 256 pixels and distinct integer clip_abs
    out_low_clip = clahe_gray(gray_u8, clip_limit=1.0, tile_grid=(4, 4))
    out_mid_clip = clahe_gray(gray_u8, clip_limit=2.5, tile_grid=(4, 4))
    out_high_clip = clahe_gray(gray_u8, clip_limit=6.0, tile_grid=(4, 4))

    std_in = float(np.std(gray_u8.astype(np.float32)))
    std_low = float(np.std(out_low_clip.astype(np.float32)))
    std_mid = float(np.std(out_mid_clip.astype(np.float32)))
    std_high = float(np.std(out_high_clip.astype(np.float32)))

    assert std_low > std_in
    assert std_mid > std_low
    assert std_high > std_mid

    # Dynamic range (p99 - p1) widens compared to the compressed hazy input
    p_range_in = float(np.percentile(gray_u8, 99) - np.percentile(gray_u8, 1))
    p_range_mid = float(np.percentile(out_mid_clip, 99) - np.percentile(out_mid_clip, 1))
    assert p_range_mid > p_range_in * 1.4


@pytest.mark.parametrize(
    ("shape", "tile_grid"),
    [
        ((63, 79), (8, 8)),
        ((47, 53), (6, 5)),
        ((17, 23), (4, 4)),
        ((11, 13), (1, 1)),
        ((9, 10), (3, 7)),
        ((5, 5), (8, 8)),  # tile_grid larger than image dimensions
    ],
)
def test_clahe_gray_non_divisible_and_small_unusual_tile_grids(
    shape: tuple[int, int],
    tile_grid: tuple[int, int],
) -> None:
    """4 & 5. Non-divisible dimensions, small images, and unusual tile grids preserve shape."""
    rng = np.random.default_rng(55)
    img_u8 = rng.integers(10, 240, size=shape, dtype=np.uint8)
    out = clahe_gray(img_u8, clip_limit=2.0, tile_grid=tile_grid)

    assert out.shape == shape
    assert out.dtype == np.uint8
    assert int(np.min(out)) >= 0
    assert int(np.max(out)) <= 255


def test_clahe_lab_modifies_only_l_channel_and_preserves_ab_chromaticity(
    bluegreen_img: np.ndarray,
) -> None:
    """7, 8 & 9. `clahe_lab` modifies only `L` in CIE-LAB while keeping `a, b` unchanged."""
    orig = bluegreen_img.copy()
    lab_before = rgb_to_lab(bluegreen_img)

    out_rgb = clahe_lab(bluegreen_img, clip_limit=2.0, tile_grid=(4, 4))
    assert np.array_equal(bluegreen_img, orig)
    assert out_rgb.shape == bluegreen_img.shape
    assert out_rgb.dtype == np.float32
    assert float(np.min(out_rgb)) >= 0.0
    assert float(np.max(out_rgb)) <= 1.0
    assert not np.any(np.isnan(out_rgb))
    assert not np.any(np.isinf(out_rgb))

    # Measure LAB before vs after: L contrast must increase, and for in-gamut pixels
    # a and b are preserved within the float32 LAB->RGB->LAB round-trip tolerance
    lab_after = rgb_to_lab(out_rgb)
    assert float(np.std(lab_after[:, :, 0])) > float(np.std(lab_before[:, :, 0])) * 1.15
    assert float(np.median(np.abs(lab_after[:, :, 1] - lab_before[:, :, 1]))) <= 0.5
    assert float(np.median(np.abs(lab_after[:, :, 2] - lab_before[:, :, 2]))) <= 0.5

    # Compare against explicitly replacing L and doing a single lab_to_rgb
    l8 = np.clip(np.rint(lab_before[:, :, 0] * 2.55), 0.0, 255.0).astype(np.uint8)
    l8_eq = clahe_gray(l8, clip_limit=2.0, tile_grid=(4, 4))
    lab_expected = lab_before.copy()
    lab_expected[:, :, 0] = l8_eq.astype(np.float32) / np.float32(2.55)
    rgb_expected = lab_to_rgb(lab_expected)
    assert np.array_equal(out_rgb, rgb_expected)


def test_apply_gamma_behavior_and_determinism(bluegreen_img: np.ndarray) -> None:
    """10 & 11. `apply_gamma` brightens for `gamma < 1`, darkens for `gamma > 1`, deterministic."""
    orig = bluegreen_img.copy()
    bright = apply_gamma(bluegreen_img, gamma=0.8)
    dark = apply_gamma(bluegreen_img, gamma=1.25)
    ident = apply_gamma(bluegreen_img, gamma=1.0)

    assert np.array_equal(bluegreen_img, orig)
    assert np.allclose(ident, bluegreen_img, atol=1e-7)
    assert float(np.mean(bright)) > float(np.mean(bluegreen_img))
    assert float(np.mean(dark)) < float(np.mean(bluegreen_img))
    assert float(np.min(bright)) >= 0.0 and float(np.max(bright)) <= 1.0

    # Verify exact mathematical formula img ** gamma
    expected = np.power(np.clip(bluegreen_img, 0.0, 1.0), np.float32(0.8))
    assert np.allclose(bright, expected, atol=1e-6)

    # Determinism check for full Branch A (clahe_lab + apply_gamma)
    run1 = apply_gamma(clahe_lab(bluegreen_img, clip_limit=2.0, tile_grid=(8, 8)), gamma=0.9)
    run2 = apply_gamma(clahe_lab(bluegreen_img, clip_limit=2.0, tile_grid=(8, 8)), gamma=0.9)
    assert np.array_equal(run1, run2)


@pytest.mark.parametrize("clip_limit", [1.5, 2.0, 4.0])
@pytest.mark.parametrize("tile_grid", [(4, 4), (8, 8)])
def test_clahe_gray_sanity_crosscheck_against_opencv_createclahe(
    clean_img: np.ndarray,
    hazy_img: np.ndarray,
    bluegreen_img: np.ndarray,
    clip_limit: float,
    tile_grid: tuple[int, int],
) -> None:
    """12. Sanity cross-check vs `cv2.createCLAHE` (used in tests ONLY per RULES.md §2.1 & §6).

    Note on tolerances (TASKS.md T-303 & MEMORY.md G-008):
    Exact equality with OpenCV's C++ `cv2.createCLAHE` is not expected because OpenCV's
    internal LUT renormalization (`lutScale = 255.0 / tileSize`), remainder redistribution
    loop, and fixed-point interpolation rounding differ slightly by 1-2 grey levels.
    Per TASKS.md T-303, we verify Pearson correlation >= 0.98 and mean absolute difference
    <= 6.0 grey levels on 0-255 uint8 images.
    """
    cv_clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    for fixture in (clean_img, hazy_img, bluegreen_img):
        gray_u8 = to_uint8(luminance(fixture))
        ours_u8 = clahe_gray(gray_u8, clip_limit=clip_limit, tile_grid=tile_grid)
        ref_u8 = cv_clahe.apply(gray_u8)

        ours_f = ours_u8.astype(np.float64).ravel()
        ref_f = ref_u8.astype(np.float64).ravel()

        corr = float(np.corrcoef(ours_f, ref_f)[0, 1])
        mad = float(np.mean(np.abs(ours_f - ref_f)))

        assert corr >= 0.98, (
            f"Correlation {corr:.4f} < 0.98 for clip={clip_limit}, grid={tile_grid}"
        )
        assert mad <= 6.0, f"Mean abs diff {mad:.2f} > 6.0 for clip={clip_limit}, grid={tile_grid}"


def test_clahe_invalid_inputs_raise(clean_img: np.ndarray) -> None:
    """Invalid dtypes, dimensions, clip limits, tile grids, or gamma values raise ValueError."""
    with pytest.raises(ValueError, match="2-D"):
        clahe_gray(to_uint8(clean_img))
    with pytest.raises(ValueError, match="uint8"):
        clahe_gray(luminance(clean_img))
    with pytest.raises(ValueError, match="clip_limit"):
        clahe_lab(clean_img, clip_limit=0.0)
    with pytest.raises(ValueError, match="tile_grid"):
        clahe_lab(clean_img, tile_grid=(8, 0))
    with pytest.raises(ValueError, match="gamma"):
        apply_gamma(clean_img, gamma=0.0)
    with pytest.raises(ValueError, match="gamma"):
        apply_gamma(clean_img, gamma=-0.5)


def test_clahe_gray_visual_strip_96x128_regression_against_opencv() -> None:
    """13. Regression test on all 6 96x128 synthetic scenes with default (clip=2.0, grid=8x8).

    Verifies that with `clip_abs = max(1, int(clip_limit * ht * wt / 256))` (ARCHITECTURE.md §5.3)
    and strided remainder redistribution, all six 96x128 scenes satisfy `corr >= 0.98` and
    `MAD <= 6.0` (actual: `corr >= 0.9994` and `MAD <= 0.72` grey levels).
    """
    from pathlib import Path

    from scripts.check_preprocessing import _collect_inputs
    from uie.preprocessing import denoise, gray_world, red_channel_compensation

    samples = _collect_inputs(Path("nonexistent_uieb_dir"), seed=42)
    assert len(samples) == 6
    cv_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for label, img_raw in samples:
        img_c = gray_world(red_channel_compensation(denoise(img_raw, method="median", ksize=3)))
        lab_c = rgb_to_lab(img_c)
        l8_in = np.clip(np.rint(lab_c[:, :, 0] * 2.55), 0.0, 255.0).astype(np.uint8)

        ours_u8 = clahe_gray(l8_in, clip_limit=2.0, tile_grid=(8, 8))
        ref_u8 = cv_clahe.apply(l8_in)

        ours_f = ours_u8.astype(np.float64).ravel()
        ref_f = ref_u8.astype(np.float64).ravel()
        corr = float(np.corrcoef(ours_f, ref_f)[0, 1])
        mad = float(np.mean(np.abs(ours_f - ref_f)))

        assert corr >= 0.98, f"{label}: correlation {corr:.4f} < 0.98"
        assert mad <= 6.0, f"{label}: MAD {mad:.2f} > 6.0"
