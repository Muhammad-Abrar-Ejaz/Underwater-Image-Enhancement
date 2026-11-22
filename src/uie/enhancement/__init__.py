"""Enhancement branches package: Branch A (CLAHE + gamma) and Branch B (UDCP + guided filter)."""

from uie.enhancement.clahe import apply_gamma, clahe_gray, clahe_lab
from uie.enhancement.guided_filter import box_filter, guided_filter
from uie.enhancement.udcp import (
    dark_channel_gb,
    estimate_background_light,
    estimate_transmission,
    recover_scene,
    refine_transmission,
    udcp_dehaze,
)

__all__ = [
    "apply_gamma",
    "box_filter",
    "clahe_gray",
    "clahe_lab",
    "dark_channel_gb",
    "estimate_background_light",
    "estimate_transmission",
    "guided_filter",
    "recover_scene",
    "refine_transmission",
    "udcp_dehaze",
]
