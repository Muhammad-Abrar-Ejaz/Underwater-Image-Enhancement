"""Unit tests for multi-scale pyramid fusion and unsharp-mask sharpening (T-403, T-404).

References:
    ARCHITECTURE.md §5.5, §8; TASKS.md T-403, T-404.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from uie.color import luminance
from uie.fusion.fusion import fuse_average, fuse_naive, fuse_pyramid
from uie.fusion.sharpen import unsharp_mask
from uie.fusion.weights import compute_branch_weights


def _average_gradient_gray(img: np.ndarray) -> float:
    """Compute mean spatial gradient magnitude on luminance for sharpness verification."""
    lum = luminance(img).astype(np.float64)
    gy = np.diff(lum, axis=0, append=lum[-1:, :])
    gx = np.diff(lum, axis=1, append=lum[:, -1:])
    return float(np.mean(np.sqrt(0.5 * (gx * gx + gy * gy))))


def test_fuse_pyramid_self_fusion_reconstructs_input(clean_img: np.ndarray) -> None:
    """Fusing `[x, x]` with any normalised weights `[W, 1 - W]` returns `≈ x`."""
    rng = np.random.default_rng(42)
    w_a = rng.uniform(0.1, 0.9, size=clean_img.shape[:2]).astype(np.float32)
    w_b = np.float32(1.0) - w_a

    fused = fuse_pyramid([clean_img, clean_img], [w_a, w_b], levels=5)
    assert fused.shape == clean_img.shape
    assert fused.dtype == np.float32
    assert float(np.min(fused)) >= 0.0
    assert float(np.max(fused)) <= 1.0
    assert np.allclose(fused, clean_img, atol=1e-5)


def test_fuse_pyramid_extreme_one_zero_weights_matches_selected_branch(
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
) -> None:
    """With uniform weights `[1, 0]`, `fuse_pyramid` and `fuse_naive` return the first input."""
    h, w = clean_img.shape[:2]
    ones = np.ones((h, w), dtype=np.float32)
    zeros = np.zeros((h, w), dtype=np.float32)

    pyr_out = fuse_pyramid([clean_img, bluegreen_img], [ones, zeros], levels=4)
    naive_out = fuse_naive([clean_img, bluegreen_img], [ones, zeros])
    avg_out = fuse_average([clean_img, bluegreen_img])

    assert np.allclose(pyr_out, clean_img, atol=1e-5)
    assert np.allclose(naive_out, clean_img, atol=1e-6)
    assert np.allclose(avg_out, 0.5 * (clean_img + bluegreen_img), atol=1e-6)


def test_fuse_pyramid_smoother_seam_than_fuse_naive_on_hard_mask() -> None:
    """Across a hard step-edge weight mask, `fuse_pyramid` has a much smaller seam jump."""
    h, w = 64, 80
    dark_branch = np.full((h, w, 3), 0.20, dtype=np.float32)
    bright_branch = np.full((h, w, 3), 0.80, dtype=np.float32)

    # Hard vertical binary mask splitting left half (Branch A) and right half (Branch B)
    w_a = np.zeros((h, w), dtype=np.float32)
    w_a[:, : w // 2] = 1.0
    w_b = np.float32(1.0) - w_a

    naive = fuse_naive([dark_branch, bright_branch], [w_a, w_b])
    pyr = fuse_pyramid([dark_branch, bright_branch], [w_a, w_b], levels=4)

    # Maximum horizontal gradient across the seam column (w//2 - 1 -> w//2)
    naive_seam_jump = float(np.max(np.abs(naive[:, w // 2, :] - naive[:, w // 2 - 1, :])))
    pyr_seam_jump = float(np.max(np.abs(pyr[:, w // 2, :] - pyr[:, w // 2 - 1, :])))

    assert naive_seam_jump == pytest.approx(0.60, abs=1e-5)
    assert pyr_seam_jump < naive_seam_jump * 0.45


def test_fuse_pyramid_with_computed_branch_weights_and_odd_sizes(
    clean_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """End-to-end weight extraction + pyramid fusion works on odd sizes (`61x77`) without NaNs."""
    img_a = clean_img[:61, :77, :].copy()
    img_b = hazy_img[:61, :77, :].copy()

    norm_w, _ = compute_branch_weights([img_a, img_b], sigma=0.25, delta=0.1)
    fused = fuse_pyramid([img_a, img_b], norm_w, levels=5)

    assert fused.shape == (61, 77, 3)
    assert fused.dtype == np.float32
    assert not np.any(np.isnan(fused))
    assert float(np.min(fused)) >= 0.0
    assert float(np.max(fused)) <= 1.0


def test_unsharp_mask_amount_zero_and_gradient_increase(clean_img: np.ndarray) -> None:
    """`unsharp_mask` with `amount=0` returns input; `amount > 0` increases average gradient."""
    blurred = gaussian_filter(clean_img, sigma=(1.5, 1.5, 0.0), mode="reflect").astype(np.float32)
    orig = blurred.copy()

    unchanged = unsharp_mask(blurred, sigma=2.0, amount=0.0)
    assert unchanged is not blurred
    assert np.array_equal(unchanged, orig)

    sharpened = unsharp_mask(blurred, sigma=2.0, amount=0.7)
    assert np.array_equal(blurred, orig)
    assert sharpened.shape == blurred.shape
    assert sharpened.dtype == np.float32
    assert float(np.min(sharpened)) >= 0.0
    assert float(np.max(sharpened)) <= 1.0
    assert not np.any(np.isnan(sharpened))

    grad_before = _average_gradient_gray(blurred)
    grad_after = _average_gradient_gray(sharpened)
    assert grad_after > grad_before * 1.15


def test_fusion_and_sharpen_invalid_inputs_raise(clean_img: np.ndarray) -> None:
    """Invalid parameters or mismatched shapes raise ValueError."""
    w_ok = np.full(clean_img.shape[:2], 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty"):
        fuse_pyramid([], [])
    with pytest.raises(ValueError, match="weights must be a list of length"):
        fuse_pyramid([clean_img, clean_img], [w_ok])
    with pytest.raises(ValueError, match="sigma"):
        unsharp_mask(clean_img, sigma=0.0, amount=0.5)
    with pytest.raises(ValueError, match="amount"):
        unsharp_mask(clean_img, sigma=2.0, amount=-0.1)
