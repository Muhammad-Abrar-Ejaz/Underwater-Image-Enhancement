"""Unit tests for `src/uie/enhancement/guided_filter.py` (T-201).

References:
    ARCHITECTURE.md §5.4, §8; TASKS.md T-201.
"""

from __future__ import annotations

import numpy as np
import pytest

from uie.enhancement.guided_filter import box_filter, guided_filter


def _brute_force_box_filter(x: np.ndarray, radius: int) -> np.ndarray:
    """Reference double-loop truncated window mean for validating O(N) `box_filter`."""
    h, w = x.shape
    out = np.zeros((h, w), dtype=np.float64)
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        for col in range(w):
            x0 = max(0, col - radius)
            x1 = min(w, col + radius + 1)
            out[y, col] = np.mean(x[y0:y1, x0:x1], dtype=np.float64)
    return out.astype(np.float32)


@pytest.mark.parametrize("radius", [0, 1, 2, 3, 5, 7, 15, 25])
@pytest.mark.parametrize("shape", [(16, 16), (11, 17), (19, 8)])
def test_box_filter_matches_brute_force_mean(radius: int, shape: tuple[int, int]) -> None:
    """Cumulative-sum `box_filter` matches brute-force window average within `atol=1e-6`."""
    rng = np.random.default_rng(42 + radius)
    arr = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    orig = arr.copy()

    fast = box_filter(arr, radius=radius)
    ref = _brute_force_box_filter(arr, radius=radius)

    assert np.array_equal(arr, orig)
    assert fast.shape == shape
    assert fast.dtype == np.float32
    assert np.allclose(fast, ref, atol=1e-6)


def test_box_filter_constant_array_is_invariant() -> None:
    """`box_filter` on any constant 2-D image returns the exact same constant everywhere."""
    const = np.full((23, 29), 0.37, dtype=np.float32)
    out = box_filter(const, radius=6)
    assert np.allclose(out, 0.37, atol=1e-7)


def test_guided_filter_large_eps_converges_to_iterated_box_blur() -> None:
    """When `eps` is very large (`var_I << eps`), `a -> 0`, `b -> box(p)`, `q -> box(box(p))`."""
    rng = np.random.default_rng(77)
    guide = rng.uniform(0.0, 1.0, size=(24, 30)).astype(np.float32)
    src = rng.uniform(0.0, 1.0, size=(24, 30)).astype(np.float32)

    q_large_eps = guided_filter(guide, src, radius=3, eps=1e6)
    expected_box_of_box = box_filter(box_filter(src, radius=3), radius=3)

    assert q_large_eps.shape == src.shape
    assert q_large_eps.dtype == np.float32
    assert np.allclose(q_large_eps, expected_box_of_box, atol=1e-5)


def test_guided_filter_self_guidance_small_eps_preserves_signal() -> None:
    """When `guide == src` and `eps` is very small, `a -> 1`, `b -> 0`, and `q -> src`."""
    rng = np.random.default_rng(101)
    img = rng.uniform(0.1, 0.9, size=(20, 24)).astype(np.float32)
    q = guided_filter(img, img, radius=2, eps=1e-8)
    assert np.allclose(q, img, atol=1e-3)


def test_guided_filter_preserves_step_edge_sharper_than_box_blur() -> None:
    """On a vertical step edge with additive noise, guided filter keeps the edge sharper."""
    rng = np.random.default_rng(202)
    h, w = 32, 48
    step = np.zeros((h, w), dtype=np.float32)
    step[:, w // 2 :] = 1.0

    # Source is a blocky/noisy version of the step edge
    noisy_src = np.clip(
        step + rng.normal(0.0, 0.08, size=(h, w)).astype(np.float32),
        0.0,
        1.0,
    )

    gf_out = guided_filter(guide=step, src=noisy_src, radius=4, eps=1e-4)
    box_out = box_filter(noisy_src, radius=4)

    # Measure edge jump across the boundary columns (w//2 - 1 vs w//2)
    gf_edge_jump = float(np.mean(gf_out[:, w // 2] - gf_out[:, w // 2 - 1]))
    box_edge_jump = float(np.mean(box_out[:, w // 2] - box_out[:, w // 2 - 1]))

    assert gf_edge_jump > 0.85
    assert gf_edge_jump > box_edge_jump * 3.0


def test_guided_filter_constant_guide_and_constant_source_stability() -> None:
    """Constant guide or constant source produces zero NaNs and exact constant preservation."""
    const_guide = np.full((20, 20), 0.5, dtype=np.float32)
    const_src = np.full((20, 20), 0.25, dtype=np.float32)

    out = guided_filter(const_guide, const_src, radius=4, eps=1e-3)
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))
    assert np.allclose(out, 0.25, atol=1e-6)


@pytest.mark.parametrize(
    ("guide", "src", "radius", "eps", "match_str"),
    [
        (np.zeros((8, 8, 3), dtype=np.float32), np.zeros((8, 8), dtype=np.float32), 2, 1e-3, "2-D"),
        (np.zeros((8, 8), dtype=np.float32), np.zeros((8, 9), dtype=np.float32), 2, 1e-3, "match"),
        (np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32), 0, 1e-3, "radius"),
        (np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32), 2, 0.0, "eps"),
    ],
)
def test_guided_filter_invalid_inputs_raise(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
    match_str: str,
) -> None:
    """Invalid array shapes, radii, or eps values raise ValueError."""
    with pytest.raises(ValueError, match=match_str):
        guided_filter(guide, src, radius=radius, eps=eps)
