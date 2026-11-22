"""Unit tests for custom Gaussian and Laplacian pyramids (`src/uie/fusion/pyramids.py`, T-401).

References:
    ARCHITECTURE.md §5.5, §8; TASKS.md T-401.
"""

from __future__ import annotations

import numpy as np
import pytest

from uie.fusion.pyramids import (
    blur_binomial,
    collapse,
    effective_levels,
    expand,
    gaussian_pyramid,
    laplacian_pyramid,
)


@pytest.mark.parametrize(
    ("shape", "levels"),
    [
        ((64, 80, 3), 5),
        ((64, 80), 5),
        ((63, 79, 3), 5),  # both dimensions odd
        ((63, 79), 5),
        ((45, 70, 3), 4),  # odd height, even width
        ((68, 51, 3), 4),  # even height, odd width
        ((33, 33, 3), 6),  # capped by effective_levels
        ((17, 19, 3), 3),
        ((9, 11, 3), 5),  # tiny odd image where levels_eff caps to 1
    ],
)
def test_laplacian_pyramid_exact_reconstruction_even_and_odd_2d_and_3d(
    shape: tuple[int, ...],
    levels: int,
) -> None:
    """`collapse(laplacian_pyramid(x, levels))` matches `x` within `atol=1e-5`."""
    rng = np.random.default_rng(42 + len(shape) + shape[0])
    arr = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    orig = arr.copy()

    l_pyr = laplacian_pyramid(arr, levels=levels)
    reconstructed = collapse(l_pyr)

    assert np.array_equal(arr, orig)
    assert reconstructed.shape == shape
    assert reconstructed.dtype == np.float32
    max_err = float(np.max(np.abs(reconstructed - arr)))
    assert max_err <= 1e-5, f"Max reconstruction error {max_err:.2e} > 1e-5 for shape={shape}"


def test_pyramid_level_shapes_halve_and_level_cap_formula() -> None:
    """Each pyramid level is `ceil(H/2) x ceil(W/2)` of the previous; level cap follows formula."""
    img = np.ones((63, 79, 3), dtype=np.float32) * 0.5
    # min(63, 79) = 63 -> floor(log2(63)) - 3 = 5 - 3 = 2
    assert effective_levels(63, 79, 5) == 2

    g_pyr = gaussian_pyramid(img, levels=5)
    assert len(g_pyr) == 2
    assert g_pyr[0].shape == (63, 79, 3)
    assert g_pyr[1].shape == (32, 40, 3)

    # Larger image 128x128: floor(log2(128)) - 3 = 7 - 3 = 4
    big = np.ones((128, 128), dtype=np.float32)
    g_big = gaussian_pyramid(big, levels=6)
    assert len(g_big) == 4
    assert [lvl.shape for lvl in g_big] == [(128, 128), (64, 64), (32, 32), (16, 16)]

    # Very small image (min_side=8): floor(log2(8)) - 3 = 0 -> capped to at least 1
    assert effective_levels(8, 12, 5) == 1


def test_expand_preserves_constant_signal_on_even_and_odd_shapes() -> None:
    """`expand` preserves a constant image (`expand(c) == c`) for even and odd target shapes."""
    for target_shape in [(32, 40), (31, 39), (17, 24, 3), (25, 19, 3)]:
        in_h = (target_shape[0] + 1) // 2
        in_w = (target_shape[1] + 1) // 2
        in_shape = (in_h, in_w, target_shape[2]) if len(target_shape) == 3 else (in_h, in_w)
        const_in = np.full(in_shape, 0.42, dtype=np.float32)
        expanded = expand(const_in, target_shape)
        assert expanded.shape == target_shape
        assert np.allclose(expanded, 0.42, atol=1e-5)


def test_pyramids_invalid_inputs_raise() -> None:
    """Invalid dimensions, incompatible `expand` shapes, or invalid levels raise ValueError."""
    with pytest.raises(ValueError, match="2-D or 3-D"):
        blur_binomial(np.zeros((10,), dtype=np.float32))
    with pytest.raises(ValueError, match="levels"):
        gaussian_pyramid(np.zeros((32, 32), dtype=np.float32), levels=0)
    with pytest.raises(ValueError, match="incompatible"):
        expand(np.zeros((10, 10), dtype=np.float32), (30, 30))
    with pytest.raises(ValueError, match="non-empty"):
        collapse([])
