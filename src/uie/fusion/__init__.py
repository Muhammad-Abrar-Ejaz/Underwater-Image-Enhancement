"""Feature extraction, multi-scale pyramid fusion, and sharpening package."""

from uie.fusion.fusion import fuse_average, fuse_naive, fuse_pyramid
from uie.fusion.pyramids import (
    KERNEL_1D,
    blur_binomial,
    collapse,
    downsample,
    effective_levels,
    expand,
    gaussian_pyramid,
    laplacian_pyramid,
)
from uie.fusion.sharpen import unsharp_mask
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

__all__ = [
    "KERNEL_1D",
    "blur_binomial",
    "collapse",
    "combine_weights",
    "compute_branch_weights",
    "downsample",
    "effective_levels",
    "expand",
    "fuse_average",
    "fuse_naive",
    "fuse_pyramid",
    "gaussian_pyramid",
    "laplacian_pyramid",
    "normalize_weights",
    "scale_map_to_unit_max",
    "unsharp_mask",
    "weight_exposedness",
    "weight_laplacian_contrast",
    "weight_local_contrast",
    "weight_saliency",
]
