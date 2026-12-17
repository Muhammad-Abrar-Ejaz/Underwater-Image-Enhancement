"""Segment intensity regions after enhancement.

The mask is an intensity partition, not a semantic fish or coral detector. Otsu's
threshold minimizes within-class variance; opening removes small bright specks and
closing fills small dark gaps. Contours describe the remaining connected regions.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from uie.color import validate_rgb_float
from uie.io_utils import to_uint8


@dataclass(frozen=True)
class RegionAnalysis:
    lightness: np.ndarray
    initial_mask: np.ndarray
    eroded: np.ndarray
    opened: np.ndarray
    dilated: np.ndarray
    cleaned_mask: np.ndarray
    edges: np.ndarray
    sobel_edges: np.ndarray
    laplacian_edges: np.ndarray
    overlay: np.ndarray
    threshold: float | None
    region_count: int
    mask_fraction: float
    region_areas: tuple[int, ...]


def segment_intensity_regions(
    enhanced: np.ndarray,
    *,
    method: str = "otsu",
    global_threshold: int = 128,
    polarity: str = "dark",
    kernel_size: int = 5,
    min_area_fraction: float = 0.001,
    adaptive_block_size: int = 31,
    adaptive_c: float = 3.0,
    canny_low: int = 60,
    canny_high: int = 140,
) -> RegionAnalysis:
    """Return an intensity mask, morphology stages, edges, and region contours.

    Otsu chooses the threshold that best separates two lightness classes. Adaptive
    thresholding uses a local mean. Opening is erosion then dilation; closing is
    dilation then erosion with an elliptical structuring element. These operations
    can lose small real details, and bright water may be selected as a region.
    """
    validate_rgb_float(enhanced)
    if method not in ("otsu", "adaptive", "global"):
        raise ValueError("method must be 'otsu', 'adaptive', or 'global'")
    if not 0 <= global_threshold <= 255:
        raise ValueError("global_threshold must be in [0, 255]")
    if polarity not in ("dark", "bright"):
        raise ValueError("polarity must be 'dark' or 'bright'")
    if isinstance(kernel_size, bool) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if not 0.0 <= min_area_fraction < 1.0:
        raise ValueError("min_area_fraction must be in [0, 1)")
    if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
        raise ValueError("adaptive_block_size must be odd and at least 3")
    if not 0 <= canny_low < canny_high <= 255:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")

    rgb = to_uint8(enhanced)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0]
    threshold_type = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    if method == "otsu":
        threshold, initial = cv2.threshold(lightness, 0, 255, threshold_type | cv2.THRESH_OTSU)
    elif method == "adaptive":
        threshold = None
        initial = cv2.adaptiveThreshold(
            lightness,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            threshold_type,
            adaptive_block_size,
            adaptive_c,
        )
    else:
        threshold, initial = cv2.threshold(lightness, global_threshold, 255, threshold_type)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded = cv2.erode(initial, kernel)
    opened = cv2.dilate(eroded, kernel)
    dilated = cv2.dilate(opened, kernel)
    closed = cv2.erode(dilated, kernel)

    min_area = max(1, int(round(min_area_fraction * closed.size)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(closed)
    areas: list[int] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == label] = 255
            areas.append(area)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = rgb.copy()
    cv2.drawContours(overlay, contours, -1, (255, 110, 30), 2)
    edges = cv2.Canny(lightness, canny_low, canny_high)
    dx = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=3)
    sobel_edges = cv2.normalize(cv2.magnitude(dx, dy), None, 0, 255, cv2.NORM_MINMAX).astype(
        np.uint8
    )
    laplacian = cv2.Laplacian(lightness, cv2.CV_32F, ksize=3)
    laplacian_edges = cv2.normalize(np.abs(laplacian), None, 0, 255, cv2.NORM_MINMAX).astype(
        np.uint8
    )
    return RegionAnalysis(
        lightness=lightness.copy(),
        initial_mask=initial.copy(),
        eroded=eroded.copy(),
        opened=opened.copy(),
        dilated=dilated.copy(),
        cleaned_mask=cleaned,
        edges=edges,
        sobel_edges=sobel_edges,
        laplacian_edges=laplacian_edges,
        overlay=overlay,
        threshold=float(threshold) if threshold is not None else None,
        region_count=len(areas),
        mask_fraction=float(np.count_nonzero(cleaned) / cleaned.size),
        region_areas=tuple(areas),
    )
