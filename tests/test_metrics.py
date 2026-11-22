"""Unit tests for full-reference metrics (`fullref.py`, T-601) and timing (`timing.py`, T-604).

References:
    ARCHITECTURE.md §5.8, §8; MEMORY.md G-010, G-011; TASKS.md T-601, T-604.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from uie.io_utils import to_uint8
from uie.metrics.fullref import PSNR_INF_CAP, cap_psnr_for_mean, mse, psnr, ssim
from uie.metrics.noref import (
    PLIP_GAMMA,
    UCIQE_C1,
    UCIQE_C2,
    UCIQE_C3,
    UIQM_C1,
    UIQM_C2,
    UIQM_C3,
    average_gradient,
    entropy,
    plip_contrast_entropy_term,
    uciqe,
    uciqe_components,
    uicm,
    uiconm,
    uiqm,
)
from uie.metrics.timing import (
    Timer,
    benchmark,
    benchmark_detailed,
    benchmark_resolutions,
    get_machine_info,
)


def _reference_ssim_exact(
    a: np.ndarray,
    b: np.ndarray,
    data_range: float = 255.0,
) -> float:
    """Independent reference SSIM matching `skimage.metrics.structural_similarity` settings.

    Settings: `channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    data_range=data_range` (11x11 normalized Gaussian kernel `exp(-d^2 / (2 * 1.5^2))` with
    valid 5-pixel border crop). If `scikit-image` is installed in the environment, we ALSO
    cross-check directly against `skimage.metrics.structural_similarity`.
    """
    try:
        from skimage.metrics import structural_similarity as sk_ssim  # type: ignore[import-not-found]

        return float(
            sk_ssim(
                a,
                b,
                channel_axis=2 if a.ndim == 3 else None,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                data_range=data_range,
            )
        )
    except ImportError:
        # Exact analytical 11x11 Gaussian convolution matching skimage's implementation
        from scipy.ndimage import convolve1d

        coords = np.arange(-5, 6, dtype=np.float64)
        w_1d = np.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        w_1d /= np.sum(w_1d)

        def _conv2(arr: np.ndarray) -> np.ndarray:
            return convolve1d(
                convolve1d(arr, w_1d, axis=0, mode="reflect"),
                w_1d,
                axis=1,
                mode="reflect",
            )

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        chans = [a] if a.ndim == 2 else [a[:, :, idx] for idx in range(a.shape[2])]
        chans_b = [b] if b.ndim == 2 else [b[:, :, idx] for idx in range(b.shape[2])]
        vals: list[float] = []
        for x, y in zip(chans, chans_b):
            xf = x.astype(np.float64)
            yf = y.astype(np.float64)
            mux = _conv2(xf)
            muy = _conv2(yf)
            sigx2 = np.maximum(_conv2(xf * xf) - mux * mux, 0.0)
            sigy2 = np.maximum(_conv2(yf * yf) - muy * muy, 0.0)
            sigxy = _conv2(xf * yf) - mux * muy
            s_map = ((2.0 * mux * muy + c1) * (2.0 * sigxy + c2)) / (
                (mux * mux + muy * muy + c1) * (sigx2 + sigy2 + c2)
            )
            vals.append(float(np.mean(s_map[5:-5, 5:-5])))
        return float(np.mean(vals))


def _reference_psnr_exact(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """Independent reference PSNR (uses `skimage.metrics.peak_signal_noise_ratio` if installed)."""
    try:
        from skimage.metrics import peak_signal_noise_ratio as sk_psnr  # type: ignore[import-not-found]

        return float(sk_psnr(a, b, data_range=data_range))
    except ImportError:
        diff = a.astype(np.float64) - b.astype(np.float64)
        err = float(np.mean(diff * diff))
        if err == 0.0:
            return float("inf")
        return float(10.0 * math.log10((data_range * data_range) / err))


def test_identical_images_mse_zero_psnr_inf_and_ssim_one(clean_img: np.ndarray) -> None:
    """Identical images produce `MSE == 0.0`, raw `PSNR == +inf`, and `SSIM == 1.0`."""
    assert mse(clean_img, clean_img) == 0.0
    assert mse(clean_img, clean_img, data_range=1.0) == 0.0

    raw_p = psnr(clean_img, clean_img)
    assert math.isinf(raw_p) and raw_p > 0
    assert math.isinf(psnr(clean_img, clean_img, data_range=1.0))

    # Capping is applied ONLY via cap_psnr_for_mean(), never silently inside psnr()
    assert cap_psnr_for_mean(raw_p) == pytest.approx(PSNR_INF_CAP)
    assert cap_psnr_for_mean(32.5) == pytest.approx(32.5)

    assert ssim(clean_img, clean_img) == pytest.approx(1.0, abs=1e-7)
    assert ssim(clean_img, clean_img, data_range=1.0) == pytest.approx(1.0, abs=1e-7)


def test_psnr_and_ssim_match_independent_reference_on_float_and_uint8(
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
    turbid_green_img: np.ndarray,
) -> None:
    """`psnr` matches reference within `1e-6` and `ssim` within `1e-3` on [0,1] and [0,255]."""
    for degraded in (bluegreen_img, hazy_img, turbid_green_img):
        # 1. Float32 [0, 1] with data_range=1.0 and default data_range=255.0
        p_01 = psnr(clean_img, degraded, data_range=1.0)
        p_255 = psnr(clean_img, degraded, data_range=255.0)
        p_ref = _reference_psnr_exact(clean_img, degraded, data_range=1.0)
        assert p_01 == pytest.approx(p_ref, abs=1e-6)
        assert p_255 == pytest.approx(p_ref, abs=1e-6)

        s_01 = ssim(clean_img, degraded, data_range=1.0)
        s_255 = ssim(clean_img, degraded, data_range=255.0)
        s_ref_01 = _reference_ssim_exact(clean_img, degraded, data_range=1.0)
        assert s_01 == pytest.approx(s_ref_01, abs=1e-3)
        assert s_255 == pytest.approx(s_ref_01, abs=1e-3)

        # 2. Uint8 [0, 255] with data_range=255.0
        clean_u8 = to_uint8(clean_img)
        deg_u8 = to_uint8(degraded)
        p_u8 = psnr(clean_u8, deg_u8, data_range=255.0)
        p_u8_ref = _reference_psnr_exact(clean_u8, deg_u8, data_range=255.0)
        assert p_u8 == pytest.approx(p_u8_ref, abs=1e-6)

        s_u8 = ssim(clean_u8, deg_u8, data_range=255.0)
        s_u8_ref = _reference_ssim_exact(clean_u8, deg_u8, data_range=255.0)
        assert s_u8 == pytest.approx(s_u8_ref, abs=1e-3)


def test_fullref_monotonicity_across_noise_blur_and_strong_distortion(
    clean_img: np.ndarray,
) -> None:
    """Mildly noisy/blurred images score higher PSNR & SSIM than strongly distorted images."""
    rng = np.random.default_rng(42)
    mild_noise = np.clip(
        clean_img + rng.normal(0.0, 0.02, size=clean_img.shape).astype(np.float32),
        0.0,
        1.0,
    )
    heavy_noise = np.clip(
        clean_img + rng.normal(0.0, 0.15, size=clean_img.shape).astype(np.float32),
        0.0,
        1.0,
    )
    mild_blur = gaussian_filter(clean_img, sigma=(1.0, 1.0, 0.0), mode="reflect").astype(np.float32)
    heavy_blur = gaussian_filter(clean_img, sigma=(5.0, 5.0, 0.0), mode="reflect").astype(
        np.float32
    )

    assert mse(clean_img, mild_noise) < mse(clean_img, heavy_noise)
    assert psnr(clean_img, mild_noise) > psnr(clean_img, heavy_noise)
    assert ssim(clean_img, mild_noise) > ssim(clean_img, heavy_noise)

    assert mse(clean_img, mild_blur) < mse(clean_img, heavy_blur)
    assert psnr(clean_img, mild_blur) > psnr(clean_img, heavy_blur)
    assert ssim(clean_img, mild_blur) > ssim(clean_img, heavy_blur)

    # Constant black vs constant white has maximal MSE (255^2 on 0-255 scale, 1.0 on 0-1 scale)
    black = np.zeros((32, 32, 3), dtype=np.float32)
    white = np.ones((32, 32, 3), dtype=np.float32)
    assert mse(black, white, data_range=255.0) == pytest.approx(255.0 * 255.0, abs=1e-6)
    assert mse(black, white, data_range=1.0) == pytest.approx(1.0, abs=1e-6)
    assert psnr(black, white, data_range=1.0) == pytest.approx(0.0, abs=1e-6)
    assert ssim(black, white) < 0.01


def test_fullref_invalid_inputs_raise(clean_img: np.ndarray) -> None:
    """Mismatched shapes, NaNs, bad data_range, or even window sizes raise ValueError."""
    with pytest.raises(ValueError, match="shapes must match"):
        mse(clean_img, clean_img[:32, :32, :])
    with pytest.raises(ValueError, match="data_range"):
        psnr(clean_img, clean_img, data_range=0.0)
    with pytest.raises(ValueError, match="odd integer"):
        ssim(clean_img, clean_img, win=10)

    nan_img = clean_img.copy()
    nan_img[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        mse(clean_img, nan_img)

    # Anti-inflation safety checks:
    # 1. Passing uint8 [0, 255] with data_range=1.0 must be rejected
    clean_u8 = to_uint8(clean_img)
    with pytest.raises(ValueError, match="uint8 images in \\[0, 255\\] require data_range=255.0"):
        psnr(clean_u8, clean_u8, data_range=1.0)
    # 2. Passing [0, 1] float with an arbitrary mismatched data_range (e.g. 10.0) is rejected
    with pytest.raises(ValueError, match="prevent PSNR inflation"):
        psnr(clean_img, clean_img * 0.9, data_range=10.0)
    # 3. Mixed dtypes (float32 vs uint8) are rejected so callers never mix scales accidentally
    with pytest.raises(ValueError, match="dtypes must match"):
        psnr(clean_img, clean_u8)
    # 4. Exact scale consistency between float32 [0, 1] quantized to 1/255 steps and uint8 [0, 255]
    deg_u8 = to_uint8(clean_img * np.float32(0.85))
    clean_q01 = clean_u8.astype(np.float32) / np.float32(255.0)
    deg_q01 = deg_u8.astype(np.float32) / np.float32(255.0)
    assert psnr(clean_q01, deg_q01, data_range=1.0) == pytest.approx(
        psnr(clean_u8, deg_u8, data_range=255.0), abs=1e-6
    )
    assert ssim(clean_q01, deg_q01, data_range=1.0) == pytest.approx(
        ssim(clean_u8, deg_u8, data_range=255.0), abs=1e-6
    )


def test_timer_and_serial_benchmark_utilities(bluegreen_img: np.ndarray) -> None:
    """`Timer`, `benchmark`, `benchmark_detailed`, and `benchmark_resolutions` run serially."""
    with Timer() as t:
        _ = np.sum(bluegreen_img * 2.0)
    assert t.elapsed_ms > 0.0

    stats = benchmark_detailed(lambda x: x * 0.5, bluegreen_img, repeats=5, warmup=2)
    assert stats.repeats == 5
    assert stats.warmup == 2
    assert len(stats.samples_ms) == 5
    assert stats.cold_start_ms > 0.0
    assert stats.min_ms <= stats.p25_ms <= stats.median_ms <= stats.p75_ms <= stats.max_ms

    med_ms = benchmark(lambda x: x * 0.5, bluegreen_img, repeats=3, warmup=1)
    assert med_ms > 0.0

    # Test resolution benchmark at small sides (32, 64) for fast unit-test execution
    df = benchmark_resolutions(
        [bluegreen_img],
        resolutions=(32, 64),
        repeats=2,
        warmup=1,
    )
    assert list(df["max_side"].unique()) == [32, 64]
    assert set(df["stage"].unique()) == {
        "denoise",
        "red_compensation",
        "gray_world",
        "branch_clahe",
        "branch_udcp",
        "fusion",
        "sharpen",
        "total",
    }
    assert (df["median_ms"] >= 0.0).all()
    assert (df["cold_start_ms"] >= 0.0).all()
    info = get_machine_info()
    assert "processor" in info and "python_version" in info


def test_uiconm_entropy_term_non_monotonicity_regression() -> None:
    """Prove `-r * ln(r)` increases on `(0, 1/e)`, peaks at `1/e`, and decreases on `(1/e, 1)`."""
    e_inv = 1.0 / math.e
    r_inc = np.array([0.0, 0.05, 0.15, 0.25, 0.35, e_inv], dtype=np.float64)
    vals_inc = plip_contrast_entropy_term(r_inc)

    # Strictly increasing on [0, 1/e]
    assert vals_inc[0] == 0.0
    assert np.all(np.diff(vals_inc) > 0.0)
    assert vals_inc[-1] == pytest.approx(e_inv, abs=1e-12)

    # Strictly decreasing on [1/e, 1] back down to 0 at r = 1
    r_dec = np.array([e_inv, 0.45, 0.60, 0.75, 0.90, 0.99, 1.0], dtype=np.float64)
    vals_dec = plip_contrast_entropy_term(r_dec)
    assert np.all(np.diff(vals_dec) < 0.0)
    assert vals_dec[-1] == 0.0

    # Also verify on actual 8x8 image blocks with I_min = 0 and I_max > 0 -> r_b = 1 -> UIConM = 0
    binary_block_img = np.zeros((16, 16, 3), dtype=np.float32)
    binary_block_img[:, 1:, :] = (
        0.8  # Every 8x8 block has both 0.0 and 0.8 -> I_min=0, I_max=204 -> r=1
    )
    assert uiconm(binary_block_img) == pytest.approx(0.0, abs=1e-7)

    # Mid-contrast block where I_min = 100/255, I_max = 180/255 has 0 < r < 1 and positive UIConM
    mid_block_img = np.full((16, 16, 3), 100.0 / 255.0, dtype=np.float32)
    mid_block_img[::2, ::2, :] = 180.0 / 255.0
    expected_delta = (180.0 - 100.0) / (1.0 - 100.0 / PLIP_GAMMA)
    expected_sigma = 180.0 + 100.0 - (180.0 * 100.0) / PLIP_GAMMA
    expected_r = expected_delta / expected_sigma
    expected_uiconm = -expected_r * math.log(expected_r)
    assert uiconm(mid_block_img) == pytest.approx(expected_uiconm, abs=1e-5)


def test_uicm_independent_analytical_verification() -> None:
    """Verify `uicm` against hand-calculated opponent stats on constant and two-colour images."""
    # 1. Any grayscale image (R == G == B) has RG = 0 and YB = 0 everywhere -> UICM == 0.0
    gray_ramp = np.linspace(0.1, 0.9, 64, dtype=np.float32).reshape(8, 8, 1)
    gray_rgb = np.repeat(gray_ramp, 3, axis=2)
    assert uicm(gray_rgb) == pytest.approx(0.0, abs=1e-7)

    # 2. Two-half image: top half RGB=(200, 100, 50)/255, bottom half RGB=(100, 150, 200)/255
    img = np.zeros((20, 20, 3), dtype=np.float32)
    img[:10, :, :] = np.array([200.0, 100.0, 50.0], dtype=np.float32) / 255.0
    img[10:, :, :] = np.array([100.0, 150.0, 200.0], dtype=np.float32) / 255.0

    # Top half: RG = +100, YB = 150 - 50 = +100 (200 pixels)
    # Bottom half: RG = -50, YB = 125 - 200 = -75 (200 pixels)
    # After 10% symmetric trim (40 pixels trimmed from each tail -> 160 of each value remain):
    # mu_RG = 0.5*(100 - 50) = 25.0, sigma_RG^2 = 75^2 = 5625.0
    # mu_YB = 0.5*(100 - 75) = 12.5, sigma_YB^2 = 87.5^2 = 7656.25
    expected_mean = math.sqrt(25.0**2 + 12.5**2)
    expected_std = math.sqrt(5625.0 + 7656.25)
    expected_uicm = -0.0268 * expected_mean + 0.1586 * expected_std
    assert uicm(img) == pytest.approx(expected_uicm, abs=1e-4)


def test_uiqm_extreme_images_and_composite_identity(
    clean_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """`uiqm` returns finite components on black/white/gray/noisy images and matches sum."""
    for val in (0.0, 0.5, 1.0):
        const_img = np.full((32, 32, 3), val, dtype=np.float32)
        res = uiqm(const_img)
        assert set(res.keys()) == {"uicm", "uism", "uiconm", "uiqm"}
        for k, v in res.items():
            assert math.isfinite(v), f"{k} not finite on constant {val}"
            assert v == pytest.approx(0.0, abs=1e-7)

    # Check exact linear combination identity and uint8 vs float32 [0,1] equivalence
    clean_u8 = to_uint8(clean_img)
    clean_q01 = clean_u8.astype(np.float32) / np.float32(255.0)
    res_f = uiqm(clean_q01)
    res_u8 = uiqm(clean_u8)

    expected_comp = UIQM_C1 * res_f["uicm"] + UIQM_C2 * res_f["uism"] + UIQM_C3 * res_f["uiconm"]
    assert res_f["uiqm"] == pytest.approx(expected_comp, abs=1e-9)
    for key in ("uicm", "uism", "uiconm", "uiqm"):
        assert res_f[key] == pytest.approx(res_u8[key], abs=1e-5)

    # Clean structured pattern has higher sharpness (UISM), colorfulness (UICM), and UIQM than hazy
    res_hazy = uiqm(hazy_img)
    assert res_f["uicm"] > res_hazy["uicm"]
    assert res_f["uism"] > res_hazy["uism"]
    assert res_f["uiqm"] > res_hazy["uiqm"]


def test_uciqe_grayscale_extreme_and_convention_differences(
    clean_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """Verify `uciqe` on black/white/grayscale/dark/saturated images and convention modes."""
    # 1. All-black and all-white images have sigma_c = 0, con_l = 0, mu_s = 0 -> UCIQE = 0
    for val in (0.0, 0.5, 1.0):
        const_img = np.full((32, 32, 3), val, dtype=np.float32)
        comp = uciqe_components(const_img)
        assert comp["sigma_c"] == pytest.approx(0.0, abs=1e-6)
        assert comp["con_l"] == pytest.approx(0.0, abs=1e-6)
        assert comp["mu_s"] == pytest.approx(0.0, abs=1e-5)
        assert comp["uciqe"] == pytest.approx(0.0, abs=1e-5)

    # 2. Non-uniform neutral grayscale gradient: a* = b* = 0 -> sigma_c = 0 and mu_s = 0, con_l > 0
    ramp = np.linspace(0.1, 0.9, 1600, dtype=np.float32).reshape(40, 40, 1)
    gray_grad = np.repeat(ramp, 3, axis=2)
    comp_gray = uciqe_components(gray_grad)
    assert comp_gray["sigma_c"] == pytest.approx(0.0, abs=1e-5)
    assert comp_gray["mu_s"] == pytest.approx(0.0, abs=1e-5)
    assert comp_gray["con_l"] > 0.70
    assert comp_gray["uciqe"] == pytest.approx(UCIQE_C2 * comp_gray["con_l"], abs=1e-5)

    # 3. Extremely dark noisy image (0 < L* < 1): verify dark-pixel floor prevents blow-up
    rng = np.random.default_rng(7)
    very_dark = rng.uniform(0.0, 0.004, size=(32, 32, 3)).astype(np.float32)
    comp_dark = uciqe_components(very_dark, sat_mode="paper_cl")
    assert all(math.isfinite(v) for v in comp_dark.values())
    assert comp_dark["mu_s"] < 1.0

    # 4. Expose mathematical difference between con_l_mode='tail_mean_1pct' and 'percentile_99_1'
    # Construct an image where top 0.5% is 1.0, bottom 0.5% is 0.0, and the remaining 99% is 0.5
    spike_img = np.full((20, 50, 3), 0.5, dtype=np.float32)  # 1000 pixels; 1% = 10 pixels
    spike_img.reshape(-1, 3)[:5, :] = 0.0  # 5 black pixels (0.5%)
    spike_img.reshape(-1, 3)[-5:, :] = 1.0  # 5 white pixels (0.5%)

    c_tail = uciqe_components(spike_img, con_l_mode="tail_mean_1pct")
    c_pct = uciqe_components(spike_img, con_l_mode="percentile_99_1")
    # At the 1st and 99th percentiles (index 10 and 990), L is still 0.5 -> percentile_99_1 is ~0,
    # whereas tail_mean_1pct averages the 5 extreme pixels and 5 mid pixels -> con_l > 0.4!
    assert c_tail["con_l"] > 0.40
    assert c_pct["con_l"] < 0.05
    assert c_tail["uciqe"] > c_pct["uciqe"]

    # 5. Expose difference between sat_mode='paper_cl' (C/L) and 'sin_cl' (C/sqrt(C^2+L^2))
    c_paper = uciqe_components(clean_img, sat_mode="paper_cl")
    c_sin = uciqe_components(clean_img, sat_mode="sin_cl")
    # Since C / L > C / sqrt(C^2 + L^2) whenever C > 0 and L < 1, paper_cl has strictly larger mu_s
    assert c_paper["mu_s"] > c_sin["mu_s"]
    assert c_paper["uciqe"] > c_sin["uciqe"]
    assert uciqe(clean_img) == pytest.approx(
        UCIQE_C1 * c_paper["sigma_c"] + UCIQE_C2 * c_paper["con_l"] + UCIQE_C3 * c_paper["mu_s"],
        abs=1e-9,
    )
    assert uciqe(clean_img) > uciqe(hazy_img)


def test_entropy_and_average_gradient_analytical_values(clean_img: np.ndarray) -> None:
    """Verify `entropy` (0 on constant, 8 on uniform 256-level) and `average_gradient`."""
    const_img = np.full((32, 32, 3), 0.3, dtype=np.float32)
    assert entropy(const_img) == pytest.approx(0.0, abs=1e-7)
    assert average_gradient(const_img) == pytest.approx(0.0, abs=1e-7)

    # Construct an image containing each grey level 0..255 exactly 16 times -> entropy == 8.0 bits
    levels_u8 = np.repeat(np.arange(256, dtype=np.uint8), 16).reshape(64, 64, 1)
    uniform_256 = np.repeat(levels_u8, 3, axis=2)
    assert entropy(uniform_256) == pytest.approx(8.0, abs=1e-6)

    # Analytical average gradient on a linear horizontal ramp L(y, x) = x / (W - 1)
    # gx = 1 / (W - 1), gy = 0 -> sqrt((gx^2 + 0)/2) = (1 / (W - 1)) / sqrt(2)
    w = 41
    ramp_x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    ramp_img = np.broadcast_to(ramp_x, (20, w, 3)).copy()
    expected_ag = (1.0 / float(w - 1)) / math.sqrt(2.0)
    assert average_gradient(ramp_img) == pytest.approx(expected_ag, abs=1e-6)

    # Sharpening increases average gradient on clean_img
    from uie.fusion.sharpen import unsharp_mask

    sharp = unsharp_mask(clean_img, sigma=2.0, amount=0.6)
    assert average_gradient(sharp) > average_gradient(clean_img)
