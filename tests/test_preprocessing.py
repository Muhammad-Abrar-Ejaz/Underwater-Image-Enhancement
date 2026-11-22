"""Unit tests for Phase 1 preprocessing (`denoise`, `red_channel_compensation`, `gray_world`).

References:
    ARCHITECTURE.md §5.2, §8; TASKS.md T-101, T-102, T-103.
"""

from __future__ import annotations

import numpy as np
import pytest

from uie.preprocessing import denoise, gray_world, red_channel_compensation


def test_denoise_median_reduces_impulse_noise_and_preserves_shape(clean_img: np.ndarray) -> None:
    """`denoise(method='median', ksize=3)` suppresses salt-and-pepper speckles on `clean_img`."""
    rng = np.random.default_rng(123)
    noisy = clean_img.copy()
    mask_salt = rng.random(clean_img.shape[:2]) < 0.04
    mask_pepper = rng.random(clean_img.shape[:2]) < 0.04
    noisy[mask_salt] = 1.0
    noisy[mask_pepper] = 0.0

    noisy_copy = noisy.copy()
    denoised = denoise(noisy, method="median", ksize=3)

    # Pure function check: input not mutated
    assert np.array_equal(noisy, noisy_copy)
    assert denoised.shape == clean_img.shape
    assert denoised.dtype == np.float32
    assert float(np.min(denoised)) >= 0.0
    assert float(np.max(denoised)) <= 1.0
    assert not np.any(np.isnan(denoised))

    mae_before = float(np.mean(np.abs(noisy - clean_img)))
    mae_after = float(np.mean(np.abs(denoised - clean_img)))
    assert mae_after < mae_before * 0.45


def test_denoise_bilateral_and_none(clean_img: np.ndarray) -> None:
    """`denoise` supports `'bilateral'` and `'none'` while preserving dtype and [0, 1] range."""
    rng = np.random.default_rng(99)
    gaussian_noisy = np.clip(
        clean_img + rng.normal(0.0, 0.03, size=clean_img.shape).astype(np.float32),
        0.0,
        1.0,
    )
    bilat = denoise(gaussian_noisy, method="bilateral", ksize=3)
    assert bilat.shape == clean_img.shape
    assert bilat.dtype == np.float32
    assert float(np.min(bilat)) >= 0.0
    assert float(np.max(bilat)) <= 1.0
    assert float(np.mean(np.abs(bilat - clean_img))) < float(
        np.mean(np.abs(gaussian_noisy - clean_img))
    )

    none_out = denoise(clean_img, method="none", ksize=3)
    assert none_out is not clean_img
    assert np.allclose(none_out, clean_img, atol=1e-7)


@pytest.mark.parametrize(
    ("method", "ksize", "err_match"),
    [
        ("median", 2, "odd integer"),
        ("median", 4, "odd integer"),
        ("median", 0, "odd integer"),
        ("median", -3, "odd integer"),
        ("median", True, "odd integer"),
        ("unknown", 3, "denoise method"),
    ],
)
def test_denoise_invalid_parameters_raise(
    clean_img: np.ndarray,
    method: str,
    ksize: int,
    err_match: str,
) -> None:
    """Even, non-positive, or boolean `ksize` and unknown `method` raise ValueError."""
    with pytest.raises(ValueError, match=err_match):
        denoise(clean_img, method=method, ksize=ksize)


def test_red_channel_compensation_on_bluegreen_image(bluegreen_img: np.ndarray) -> None:
    """Red-channel compensation increases mean red on `bluegreen_img` without NaNs or overflow."""
    orig = bluegreen_img.copy()
    comp = red_channel_compensation(bluegreen_img, alpha=1.0, only_if_deficient=True)

    assert np.array_equal(bluegreen_img, orig)
    assert comp.shape == bluegreen_img.shape
    assert comp.dtype == np.float32
    assert not np.any(np.isnan(comp))
    assert float(np.min(comp)) >= 0.0
    assert float(np.max(comp)) <= 1.0

    mean_r_before = float(np.mean(bluegreen_img[:, :, 0]))
    mean_g_before = float(np.mean(bluegreen_img[:, :, 1]))
    mean_r_after = float(np.mean(comp[:, :, 0]))

    assert mean_r_before < mean_g_before
    assert mean_r_after > mean_r_before
    # G and B are untouched when compensate_blue=False
    assert np.array_equal(comp[:, :, 1], bluegreen_img[:, :, 1])
    assert np.array_equal(comp[:, :, 2], bluegreen_img[:, :, 2])

    # Verify exact Ancuti formula pixel-by-pixel
    expected_r = np.clip(
        orig[:, :, 0]
        + 1.0 * (mean_g_before - mean_r_before) * (1.0 - orig[:, :, 0]) * orig[:, :, 1],
        0.0,
        1.0,
    )
    assert np.allclose(comp[:, :, 0], expected_r, atol=1e-6)


def test_red_channel_compensation_only_if_deficient_leaves_warm_image_unchanged() -> None:
    """When `only_if_deficient=True` and `mean(Ir) >= mean(Ig)`, output equals input."""
    warm = np.zeros((32, 32, 3), dtype=np.float32)
    warm[:, :, 0] = 0.65
    warm[:, :, 1] = 0.40
    warm[:, :, 2] = 0.30

    out = red_channel_compensation(warm, alpha=1.0, only_if_deficient=True)
    assert out is not warm
    assert np.array_equal(out, warm)


def test_red_channel_compensation_blue_option(turbid_green_img: np.ndarray) -> None:
    """When `compensate_blue=True` on a turbid green image, both red and blue increase."""
    out = red_channel_compensation(
        turbid_green_img,
        alpha=1.0,
        only_if_deficient=True,
        compensate_blue=True,
    )
    assert float(np.mean(out[:, :, 0])) > float(np.mean(turbid_green_img[:, :, 0]))
    assert float(np.mean(out[:, :, 2])) > float(np.mean(turbid_green_img[:, :, 2]))
    assert float(np.max(out)) <= 1.0
    assert not np.any(np.isnan(out))


def test_gray_world_equalizes_channel_means_on_midtone_image(clean_img: np.ndarray) -> None:
    """On an unclipped mid-tone image with a colour cast, gray-world equalizes channel means."""
    # Scale clean_img into mid-tones [0.05, 0.55] with a strong blue-green cast so no pixel clips
    midtone_cast = np.empty_like(clean_img)
    midtone_cast[:, :, 0] = clean_img[:, :, 0] * 0.22
    midtone_cast[:, :, 1] = clean_img[:, :, 1] * 0.45
    midtone_cast[:, :, 2] = clean_img[:, :, 2] * 0.55

    balanced = gray_world(midtone_cast)
    assert balanced.shape == midtone_cast.shape
    assert balanced.dtype == np.float32
    assert float(np.min(balanced)) >= 0.0
    assert float(np.max(balanced)) <= 1.0
    assert not np.any(np.isnan(balanced))

    mean_r = float(np.mean(balanced[:, :, 0]))
    mean_g = float(np.mean(balanced[:, :, 1]))
    mean_b = float(np.mean(balanced[:, :, 2]))
    assert abs(mean_r - mean_g) <= 1e-3
    assert abs(mean_g - mean_b) <= 1e-3
    assert abs(mean_r - mean_b) <= 1e-3


def test_gray_world_all_black_and_extreme_channels_safe() -> None:
    """`gray_world` handles all-black or single-zero-channel images without NaN or Inf."""
    black = np.zeros((16, 16, 3), dtype=np.float32)
    out_black = gray_world(black)
    assert not np.any(np.isnan(out_black))
    assert not np.any(np.isinf(out_black))
    assert np.allclose(out_black, 0.0)

    no_red = np.zeros((16, 16, 3), dtype=np.float32)
    no_red[:, :, 1] = 0.5
    no_red[:, :, 2] = 0.5
    out_no_red = gray_world(no_red)
    assert not np.any(np.isnan(out_no_red))
    assert not np.any(np.isinf(out_no_red))
    assert float(np.max(out_no_red)) <= 1.0
