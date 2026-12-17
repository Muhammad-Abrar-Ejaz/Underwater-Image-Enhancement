"""Checks for the intensity-region analysis stage."""

from __future__ import annotations

import numpy as np
import pytest

from uie.analysis import segment_intensity_regions


def test_dark_region_survives_morphology_while_isolated_speck_is_removed() -> None:
    image = np.full((64, 64, 3), 0.8, dtype=np.float32)
    image[20:44, 20:44] = 0.15
    image[5, 5] = 0.15
    before = image.copy()

    result = segment_intensity_regions(image, kernel_size=5, min_area_fraction=0.01)

    assert result.cleaned_mask.shape == image.shape[:2]
    assert result.cleaned_mask.dtype == np.uint8
    assert result.cleaned_mask[30, 30] == 255
    assert result.cleaned_mask[5, 5] == 0
    assert result.region_count == 1
    assert 0.1 < result.mask_fraction < 0.2
    assert result.overlay.shape == image.shape
    assert result.sobel_edges.shape == image.shape[:2]
    assert result.laplacian_edges.shape == image.shape[:2]
    assert np.array_equal(image, before)


def test_adaptive_and_bright_modes_produce_valid_masks() -> None:
    image = np.full((48, 48, 3), 0.2, dtype=np.float32)
    image[12:36, 12:36] = 0.85
    result = segment_intensity_regions(image, method="adaptive", polarity="bright")
    assert set(np.unique(result.initial_mask)).issubset({0, 255})
    assert result.threshold is None
    assert result.region_count >= 1


def test_fixed_global_threshold_changes_mask_as_expected() -> None:
    image = np.full((32, 32, 3), 0.8, dtype=np.float32)
    image[8:24, 8:24] = 0.3
    low = segment_intensity_regions(image, method="global", global_threshold=20)
    high = segment_intensity_regions(image, method="global", global_threshold=150)
    assert low.threshold == 20
    assert high.threshold == 150
    assert low.mask_fraction < high.mask_fraction


def test_invalid_segmentation_settings_are_rejected() -> None:
    image = np.ones((16, 16, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="kernel_size"):
        segment_intensity_regions(image, kernel_size=4)
    with pytest.raises(ValueError, match="polarity"):
        segment_intensity_regions(image, polarity="unknown")
