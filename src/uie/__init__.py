"""Underwater Image Enhancement (UIE) — Classical Digital Image Processing package."""

from uie.config import (
    PipelineConfig,
    config_hash,
    load_config,
    save_config_snapshot,
)
from uie.pipeline import EnhanceResult, UnderwaterEnhancer

__version__ = "0.1.0"

__all__ = [
    "EnhanceResult",
    "PipelineConfig",
    "UnderwaterEnhancer",
    "config_hash",
    "load_config",
    "save_config_snapshot",
    "__version__",
]
