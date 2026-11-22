"""Unit tests for `src/uie/enhancement/udcp.py` (T-202, T-203).

References:
    ARCHITECTURE.md §5.4, §8; TASKS.md T-202, T-203.
"""

from __future__ import annotations

import numpy as np
import pytest

from uie.color import luminance
from uie.config import UDCPConfig, load_config
from uie.enhancement.udcp import (
    dark_channel_gb,
    estimate_background_light,
    estimate_transmission,
    recover_scene,
    refine_transmission,
    udcp_dehaze,
)


def test_dark_channel_gb_ignores_red_channel() -> None:
    """`dark_channel_gb` depends ONLY on G and B and is completely invariant to the R channel."""
    rng = np.random.default_rng(42)
    img1 = rng.uniform(0.2, 0.9, size=(32, 40, 3)).astype(np.float32)
    img2 = img1.copy()
    # Set R channel to 0 in img1 and 1 in img2
    img1[:, :, 0] = 0.0
    img2[:, :, 0] = 1.0

    d1 = dark_channel_gb(img1, patch=7)
    d2 = dark_channel_gb(img2, patch=7)

    assert d1.shape == (32, 40)
    assert d1.dtype == np.float32
    assert np.array_equal(d1, d2)
    assert float(np.min(d1)) >= 0.0
    assert float(np.max(d1)) <= 1.0


def test_estimate_background_light_brightest_and_mean_and_tiny_image(
    hazy_img: np.ndarray,
) -> None:
    """Background light `B` on `hazy_img` is bluish-green, within [0.05, 1.0], and works on 2x2."""
    dark = dark_channel_gb(hazy_img, patch=15)

    b_bright = estimate_background_light(hazy_img, dark, top_percent=0.1, method="brightest")
    b_mean = estimate_background_light(hazy_img, dark, top_percent=0.1, method="mean")

    for b_vec in (b_bright, b_mean):
        assert b_vec.shape == (3,)
        assert b_vec.dtype == np.float32
        assert np.all(b_vec >= 0.05)
        assert np.all(b_vec <= 1.0)
        # Hazy synthetic background light is bluish-green (B_G > B_R and B_B > B_R)
        assert float(b_vec[1]) > float(b_vec[0])
        assert float(b_vec[2]) > float(b_vec[0])

    # Tiny 2x2 image must still select at least 1 candidate pixel without failing
    tiny = np.array(
        [
            [[0.0, 0.2, 0.3], [0.0, 0.8, 0.9]],
            [[0.0, 0.4, 0.5], [0.0, 0.1, 0.2]],
        ],
        dtype=np.float32,
    )
    tiny_dark = dark_channel_gb(tiny, patch=1)
    b_tiny = estimate_background_light(tiny, tiny_dark, top_percent=0.1, method="brightest")
    # Pixel (0, 1) has highest dark channel (0.8); R=0.0 is clamped to 0.05
    assert np.allclose(b_tiny, np.array([0.05, 0.8, 0.9], dtype=np.float32), atol=1e-6)


def test_transmission_refinement_and_scene_recovery_increase_contrast_on_hazy_image(
    hazy_img: np.ndarray,
) -> None:
    """Full `udcp_dehaze` returns valid intermediates in [0, 1] and increases luminance contrast."""
    cfg = load_config("configs/default.yaml")
    orig = hazy_img.copy()

    dehazed, info = udcp_dehaze(hazy_img, cfg)

    assert np.array_equal(hazy_img, orig)
    assert dehazed.shape == hazy_img.shape
    assert dehazed.dtype == np.float32
    assert float(np.min(dehazed)) >= 0.0
    assert float(np.max(dehazed)) <= 1.0
    assert not np.any(np.isnan(dehazed))

    # Required intermediate keys per ARCHITECTURE.md §5.4
    for key in ("dark", "B", "t_raw", "t"):
        assert key in info
        assert not np.any(np.isnan(info[key]))

    t_raw = info["t_raw"]
    t_ref = info["t"]
    assert t_raw.shape == hazy_img.shape[:2]
    assert t_ref.shape == hazy_img.shape[:2]
    assert float(np.min(t_raw)) >= 0.0 and float(np.max(t_raw)) <= 1.0
    assert float(np.min(t_ref)) >= 0.0 and float(np.max(t_ref)) <= 1.0

    # Contrast (std of luminance) increases after UDCP dehazing on hazy_img
    std_before = float(np.std(luminance(hazy_img)))
    std_after = float(np.std(luminance(dehazed)))
    assert std_after > std_before * 1.25


def test_recover_scene_enforces_t0_floor() -> None:
    """`recover_scene` uses `max(t, t0)` so `t = 0` equals `t = t0` and never divides by zero."""
    img = np.full((16, 16, 3), 0.3, dtype=np.float32)
    b_light = np.array([0.1, 0.5, 0.6], dtype=np.float32)
    t_zero = np.zeros((16, 16), dtype=np.float32)
    t_floor = np.full((16, 16), 0.15, dtype=np.float32)

    rec_zero = recover_scene(img, t_zero, b_light, t0=0.15)
    rec_floor = recover_scene(img, t_floor, b_light, t0=0.15)

    assert not np.any(np.isnan(rec_zero))
    assert not np.any(np.isinf(rec_zero))
    assert np.allclose(rec_zero, rec_floor, atol=1e-6)


@pytest.mark.parametrize("const_val", [0.0, 0.5, 1.0])
def test_udcp_all_black_mid_and_all_white_images_produce_no_nans(const_val: float) -> None:
    """Extreme constant images (all-black 0.0, uniform 0.5, all-white 1.0) produce zero NaNs."""
    img = np.full((24, 32, 3), const_val, dtype=np.float32)
    cfg = UDCPConfig(post_stretch=True)
    out, info = udcp_dehaze(img, cfg)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))
    assert float(np.min(out)) >= 0.0
    assert float(np.max(out)) <= 1.0
    for val in info.values():
        if isinstance(val, np.ndarray):
            assert not np.any(np.isnan(val))
            assert not np.any(np.isinf(val))


def test_udcp_invalid_parameters_raise(clean_img: np.ndarray) -> None:
    """Invalid patch size, omega, t0, or background method raise ValueError."""
    with pytest.raises(ValueError, match="odd integer"):
        dark_channel_gb(clean_img, patch=8)

    dark = dark_channel_gb(clean_img, patch=5)
    with pytest.raises(ValueError, match="top_percent"):
        estimate_background_light(clean_img, dark, top_percent=0.0)
    with pytest.raises(ValueError, match="method"):
        estimate_background_light(clean_img, dark, method="median")

    b_vec = estimate_background_light(clean_img, dark)
    with pytest.raises(ValueError, match="omega"):
        estimate_transmission(clean_img, b_vec, patch=5, omega=1.2)

    t_raw = estimate_transmission(clean_img, b_vec, patch=5, omega=0.9)
    t_ref = refine_transmission(clean_img, t_raw, radius=4, eps=1e-3)
    with pytest.raises(ValueError, match="t0"):
        recover_scene(clean_img, t_ref, b_vec, t0=0.0)
