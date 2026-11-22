"""Unit tests for the four feature weight maps and per-pixel normalisation (`weights.py`, T-402).

References:
    ARCHITECTURE.md §5.5, §8; TASKS.md T-402.
"""

from __future__ import annotations

import numpy as np
import pytest

from uie.color import luminance
from uie.fusion.weights import (
    combine_weights,
    compute_branch_weights,
    normalize_weights,
    scale_map_to_unit_max,
    weight_exposedness,
    weight_laplacian_contrast,
    weight_local_contrast,
    weight_saliency,
)


def test_individual_weight_maps_properties_and_ranges(
    clean_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """Each scaled weight map is in [0, 1] without NaNs; flat/edge/midtone properties hold."""
    lum = luminance(clean_img)

    w_lap = weight_laplacian_contrast(lum)
    w_lc = weight_local_contrast(lum)
    w_sal = weight_saliency(clean_img)
    w_exp = weight_exposedness(lum, sigma=0.25)

    for raw_map in (w_lap, w_lc, w_sal, w_exp):
        assert raw_map.shape == lum.shape
        assert raw_map.dtype == np.float32
        assert not np.any(np.isnan(raw_map))
        assert not np.any(np.isinf(raw_map))
        assert float(np.min(raw_map)) >= 0.0

        scaled = scale_map_to_unit_max(raw_map)
        assert float(np.min(scaled)) >= 0.0
        assert float(np.max(scaled)) <= 1.0 + 1e-6

    # Exposedness peaks analytically at L = 0.5 (value = 1.0) and decays symmetrically toward 0 & 1
    test_l = np.array([[0.0, 0.25, 0.5, 0.75, 1.0]], dtype=np.float32)
    exp_vals = weight_exposedness(test_l, sigma=0.25)
    assert float(exp_vals[0, 2]) == pytest.approx(1.0, abs=1e-6)
    assert float(exp_vals[0, 1]) == pytest.approx(float(exp_vals[0, 3]), abs=1e-6)
    assert float(exp_vals[0, 0]) == pytest.approx(float(exp_vals[0, 4]), abs=1e-6)
    assert float(exp_vals[0, 2]) > float(exp_vals[0, 1]) > float(exp_vals[0, 0])

    # Laplacian & local contrast are ~0 on a flat image and high on a step edge
    flat_l = np.full((24, 24), 0.4, dtype=np.float32)
    assert float(np.max(weight_laplacian_contrast(flat_l))) == pytest.approx(0.0, abs=1e-6)
    assert float(np.max(weight_local_contrast(flat_l))) == pytest.approx(0.0, abs=1e-6)

    step_l = np.zeros((24, 24), dtype=np.float32)
    step_l[:, 12:] = 1.0
    lap_step = weight_laplacian_contrast(step_l)
    assert float(np.mean(lap_step[:, 11:13])) > 0.9
    assert float(np.mean(lap_step[:, :10])) == pytest.approx(0.0, abs=1e-6)

    # Clean image has higher mean raw Laplacian contrast than hazy image
    assert float(np.mean(w_lap)) > float(np.mean(weight_laplacian_contrast(luminance(hazy_img))))


def test_normalize_weights_sums_to_one_and_handles_degenerate_zero_weights(
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
) -> None:
    """Normalised weights for K=2 are in [0, 1] and sum to 1 per pixel (`atol=1e-5`)."""
    norm_w, breakdowns = compute_branch_weights([clean_img, bluegreen_img], sigma=0.25, delta=0.1)
    assert len(norm_w) == 2
    assert len(breakdowns) == 2

    w_sum = norm_w[0] + norm_w[1]
    assert np.allclose(w_sum, 1.0, atol=1e-5)
    for w_k in norm_w:
        assert w_k.dtype == np.float32
        assert float(np.min(w_k)) >= 0.0
        assert float(np.max(w_k)) <= 1.0

    # Degenerate all-zero weight maps with delta > 0 and delta == 0
    z1 = np.zeros((16, 16), dtype=np.float32)
    z2 = np.zeros((16, 16), dtype=np.float32)

    norm_delta = normalize_weights([z1, z2], delta=0.1)
    assert np.allclose(norm_delta[0], 0.5, atol=1e-6)
    assert np.allclose(norm_delta[1], 0.5, atol=1e-6)

    norm_zero_delta = normalize_weights([z1, z2], delta=0.0)
    assert not np.any(np.isnan(norm_zero_delta[0]))
    assert np.allclose(norm_zero_delta[0], 0.5, atol=1e-6)
    assert np.allclose(norm_zero_delta[0] + norm_zero_delta[1], 1.0, atol=1e-6)


def test_combine_weights_with_custom_coeffs_and_flat_inputs() -> None:
    """`combine_weights` supports custom coefficients and stays finite on all-black/all-white."""
    for val in (0.0, 0.5, 1.0):
        const_rgb = np.full((20, 20, 3), val, dtype=np.float32)
        norm_w, bd = compute_branch_weights(
            [const_rgb, const_rgb],
            sigma=0.25,
            delta=0.1,
            coeffs={"laplacian": 1.0, "local_contrast": 0.5, "saliency": 1.5, "exposedness": 2.0},
        )
        assert not np.any(np.isnan(norm_w[0]))
        assert np.allclose(norm_w[0], 0.5, atol=1e-5)
        for m in bd[0].values():
            assert not np.any(np.isnan(m))
            assert not np.any(np.isinf(m))


def test_weights_invalid_inputs_raise() -> None:
    """Invalid dimensions, sigma <= 0, delta < 0, or mismatched shapes raise ValueError."""
    with pytest.raises(ValueError, match="sigma"):
        weight_exposedness(np.zeros((8, 8), dtype=np.float32), sigma=0.0)
    with pytest.raises(ValueError, match="4 weight maps"):
        combine_weights([np.zeros((8, 8), dtype=np.float32)])
    with pytest.raises(ValueError, match="delta"):
        normalize_weights([np.zeros((8, 8), dtype=np.float32)], delta=-0.1)
