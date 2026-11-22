"""Shared pytest fixtures (`clean_img`, `hazy_img`, `bluegreen_img`, `turbid_green_img`).

References:
    ARCHITECTURE.md §8 (Testing strategy); TASKS.md T-005.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.make_synthetic import (  # noqa: E402
    BETA_BLUEGREEN,
    BETA_HAZY,
    BETA_TURBID_GREEN,
    BG_BLUEGREEN,
    BG_HAZY,
    BG_TURBID_GREEN,
    make_clean_pattern,
    synthesize_underwater,
)


@pytest.fixture(scope="session")
def clean_img() -> np.ndarray:
    """Deterministic clean 64x80 float32 RGB test scene in [0, 1]."""
    return make_clean_pattern(height=64, width=80, seed=42)


@pytest.fixture(scope="session")
def bluegreen_img(clean_img: np.ndarray) -> np.ndarray:
    """Deterministic blue-green colour-cast underwater image (64x80 float32 RGB in [0, 1])."""
    img, _ = synthesize_underwater(
        clean_img,
        beta=BETA_BLUEGREEN,
        bg_light=BG_BLUEGREEN,
        noise_std=0.008,
        speckle_prob=0.003,
        seed=43,
    )
    return img


@pytest.fixture(scope="session")
def hazy_img(clean_img: np.ndarray) -> np.ndarray:
    """Deterministic hazy/backscatter-dominated underwater image (64x80 float32 RGB in [0, 1])."""
    img, _ = synthesize_underwater(
        clean_img,
        beta=BETA_HAZY,
        bg_light=BG_HAZY,
        noise_std=0.004,
        speckle_prob=0.0,
        seed=44,
    )
    return img


@pytest.fixture(scope="session")
def turbid_green_img(clean_img: np.ndarray) -> np.ndarray:
    """Deterministic turbid green underwater image (64x80 float32 RGB in [0, 1])."""
    img, _ = synthesize_underwater(
        clean_img,
        beta=BETA_TURBID_GREEN,
        bg_light=BG_TURBID_GREEN,
        noise_std=0.008,
        speckle_prob=0.003,
        seed=45,
    )
    return img
