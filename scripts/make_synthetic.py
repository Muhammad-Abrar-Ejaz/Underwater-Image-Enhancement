"""Deterministic synthetic underwater degradation generator for unit tests and dev checks.

Equations:
    Underwater image formation model (Jaffe-McGlamery simplified):
        t_c(x) = exp(-beta_c * d(x)),   with beta_R > beta_G > beta_B
        I_c(x) = J_c(x) * t_c(x) + B_c * (1 - t_c(x)) + n(x) + s(x)
    where:
        J_c(x) : clean RGB scene radiance in [0, 1]
        d(x)   : normalized scene depth map in [0.2, 1.0]
        beta_c : wavelength-dependent attenuation coefficients
        B_c    : background (veiling) light colour (bluish-green)
        n(x)   : zero-mean Gaussian sensor noise
        s(x)   : sparse bright impulse speckles simulating marine snow

References:
    Chiang & Chen (2012); Ancuti et al. (2012); PRD.md §3, §6.3 (FR-36);
    ARCHITECTURE.md §8; TASKS.md T-005.

Viva notes:
    Real underwater photographs suffer simultaneously from wavelength-dependent
    absorption (red vanishes fastest because water absorbs long wavelengths),
    backscatter veiling (`B * (1 - t)`), and marine snow specks. Generating synthetic
    test pairs from this physical model lets us unit-test every stage against a known
    clean source `J` during development. Per RULES.md §4, synthetic images are strictly
    for tests and development checks and are NEVER used for final reported tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from uie.io_utils import save_image  # noqa: E402

# Named physical model constants for synthetic underwater degradation
BETA_BLUEGREEN = (1.8, 0.55, 0.35)  # beta_R > beta_G > beta_B (red attenuated strongly)
BG_BLUEGREEN = (0.08, 0.48, 0.62)  # typical blue-green underwater veiling light
BETA_DEEP_BLUE = (2.6, 0.90, 0.25)  # deep open-ocean blue cast (extreme red loss)
BG_DEEP_BLUE = (0.04, 0.28, 0.68)
BETA_HAZY = (2.1, 1.15, 0.90)  # strong scattering across all channels
BG_HAZY = (0.15, 0.58, 0.68)  # dense milky blue-green backscatter
BETA_TURBID_GREEN = (2.2, 0.45, 1.35)  # coastal green water (red and blue attenuated)
BG_TURBID_GREEN = (0.10, 0.60, 0.25)
BETA_DARK = (2.4, 1.50, 1.25)  # low-light deep/murky water
BG_DARK = (0.03, 0.14, 0.20)
BETA_SHALLOW_SPECKLE = (1.1, 0.35, 0.25)  # shallow reef water with heavy marine snow
BG_SHALLOW_SPECKLE = (0.18, 0.55, 0.62)


def make_clean_pattern(height: int = 96, width: int = 128, seed: int = 42) -> np.ndarray:
    """Create a deterministic, structured clean RGB test scene in `float32` `[0, 1]`.

    Includes colour blocks (red, green, blue, yellow, neutral grey), sharp geometric
    step edges, fine high-frequency stripes, and smooth spatial gradients so contrast,
    colour recovery, edge preservation, and sharpness can all be measured.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )

    # Smooth natural-looking background gradient
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[:, :, 0] = 0.25 + 0.50 * xx
    img[:, :, 1] = 0.20 + 0.55 * yy
    img[:, :, 2] = 0.30 + 0.40 * (1.0 - 0.5 * (xx + yy))

    # Vivid red/coral patch (top-left quadrant)
    h1, h2 = height // 6, height // 2
    w1, w2 = width // 8, width // 2 - 4
    img[h1:h2, w1:w2, 0] = 0.88
    img[h1:h2, w1:w2, 1] = 0.22
    img[h1:h2, w1:w2, 2] = 0.18

    # Bright yellow/orange patch (top-right quadrant)
    w3, w4 = width // 2 + 4, width - width // 8
    img[h1:h2, w3:w4, 0] = 0.90
    img[h1:h2, w3:w4, 1] = 0.78
    img[h1:h2, w3:w4, 2] = 0.15

    # High-frequency alternating detail bars (bottom-left quadrant)
    h3, h4 = height // 2 + 4, height - height // 6
    bars = ((np.arange(w2 - w1) // 3) % 2).astype(np.float32)
    img[h3:h4, w1:w2, 0] = 0.20 + 0.65 * bars[None, :]
    img[h3:h4, w1:w2, 1] = 0.25 + 0.60 * bars[None, :]
    img[h3:h4, w1:w2, 2] = 0.25 + 0.60 * bars[None, :]

    # Neutral mid-grey circular target (bottom-right quadrant)
    cy = 0.5 * (h3 + h4)
    cx = 0.5 * (w3 + w4)
    rad = min(h4 - h3, w4 - w3) * 0.38
    yy_px, xx_px = np.ogrid[:height, :width]
    mask = (yy_px - cy) ** 2 + (xx_px - cx) ** 2 <= rad**2
    img[mask, 0] = 0.62
    img[mask, 1] = 0.62
    img[mask, 2] = 0.62

    # Tiny low-amplitude texture so tiles have non-degenerate histograms
    micro_texture = rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(img + micro_texture, 0.05, 0.95), dtype=np.float32)


def make_depth_map(height: int, width: int) -> np.ndarray:
    """Build a deterministic smooth depth ramp `d(x)` in `[0.25, 1.0]`."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    depth = 0.25 + 0.75 * (0.65 * (1.0 - yy) + 0.35 * xx)
    return np.ascontiguousarray(np.clip(depth, 0.20, 1.0), dtype=np.float32)


def synthesize_underwater(
    clean_img: np.ndarray,
    beta: tuple[float, float, float] = BETA_BLUEGREEN,
    bg_light: tuple[float, float, float] = BG_BLUEGREEN,
    noise_std: float = 0.01,
    speckle_prob: float = 0.004,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Apply physical underwater attenuation, backscatter, Gaussian noise, and marine snow.

    Parameters
    ----------
    clean_img : np.ndarray
        Clean RGB float32 image `J` in `[0, 1]` of shape `(H, W, 3)`.
    beta : tuple[float, float, float]
        Attenuation coefficients `(beta_R, beta_G, beta_B)` with `beta_R > beta_G > beta_B`.
    bg_light : tuple[float, float, float]
        Background veiling light `(B_R, B_G, B_B)` in `[0, 1]`.
    noise_std : float
        Standard deviation of additive Gaussian sensor noise.
    speckle_prob : float
        Fraction of pixels corrupted by bright marine-snow speckles.
    seed : int
        Fixed RNG seed for deterministic output.

    Returns
    -------
    tuple[np.ndarray, dict[str, np.ndarray]]
        Degraded float32 RGB image `I` in `[0, 1]` and dict with `"depth"`, `"transmission"`,
        and `"B"`.
    """
    h, w, _ = clean_img.shape
    rng = np.random.default_rng(seed)

    depth = make_depth_map(h, w)
    beta_arr = np.array(beta, dtype=np.float32).reshape(1, 1, 3)
    bg_arr = np.array(bg_light, dtype=np.float32).reshape(1, 1, 3)

    transmission = np.exp(-beta_arr * depth[:, :, None]).astype(np.float32)
    degraded = clean_img * transmission + bg_arr * (1.0 - transmission)

    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=degraded.shape).astype(np.float32)
        degraded = degraded + noise

    if speckle_prob > 0.0:
        speckle_mask = rng.random((h, w)) < speckle_prob
        speckle_vals = rng.uniform(0.82, 0.98, size=(int(np.sum(speckle_mask)), 1)).astype(
            np.float32
        )
        degraded[speckle_mask] = speckle_vals

    out = np.ascontiguousarray(np.clip(degraded, 0.0, 1.0), dtype=np.float32)
    meta = {
        "depth": depth,
        "transmission": transmission,
        "B": bg_arr.reshape(3),
    }
    return out, meta


def generate_synthetic_suite(
    output_dir: str | Path = "data/synthetic",
    height: int = 96,
    width: int = 128,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate and save a standard suite of synthetic test images to `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    clean = make_clean_pattern(height=height, width=width, seed=seed)
    bluegreen, _ = synthesize_underwater(
        clean,
        beta=BETA_BLUEGREEN,
        bg_light=BG_BLUEGREEN,
        noise_std=0.008,
        speckle_prob=0.003,
        seed=seed + 1,
    )
    hazy, _ = synthesize_underwater(
        clean,
        beta=BETA_HAZY,
        bg_light=BG_HAZY,
        noise_std=0.005,
        speckle_prob=0.001,
        seed=seed + 2,
    )
    turbid_green, _ = synthesize_underwater(
        clean,
        beta=BETA_TURBID_GREEN,
        bg_light=BG_TURBID_GREEN,
        noise_std=0.01,
        speckle_prob=0.005,
        seed=seed + 3,
    )
    deep_blue, _ = synthesize_underwater(
        clean,
        beta=BETA_DEEP_BLUE,
        bg_light=BG_DEEP_BLUE,
        noise_std=0.008,
        speckle_prob=0.002,
        seed=seed + 4,
    )
    dark_water, _ = synthesize_underwater(
        clean * np.float32(0.55),
        beta=BETA_DARK,
        bg_light=BG_DARK,
        noise_std=0.012,
        speckle_prob=0.004,
        seed=seed + 5,
    )
    shallow_speckle, _ = synthesize_underwater(
        clean,
        beta=BETA_SHALLOW_SPECKLE,
        bg_light=BG_SHALLOW_SPECKLE,
        noise_std=0.010,
        speckle_prob=0.018,
        seed=seed + 6,
    )

    files = {
        "clean": out_path / "clean_01.png",
        "bluegreen": out_path / "bluegreen_01.png",
        "hazy": out_path / "hazy_01.png",
        "turbid_green": out_path / "turbid_green_01.png",
        "deep_blue": out_path / "deep_blue_01.png",
        "dark_water": out_path / "dark_water_01.png",
        "shallow_speckle": out_path / "shallow_speckle_01.png",
    }
    for key, img_arr in (
        ("clean", clean),
        ("bluegreen", bluegreen),
        ("hazy", hazy),
        ("turbid_green", turbid_green),
        ("deep_blue", deep_blue),
        ("dark_water", dark_water),
        ("shallow_speckle", shallow_speckle),
    ):
        save_image(files[key], img_arr)
    return files


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python scripts/make_synthetic.py`."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic underwater image pairs for dev and tests."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Output folder for synthetic PNG fixtures (default: data/synthetic).",
    )
    parser.add_argument("--height", type=int, default=96, help="Image height (default: 96).")
    parser.add_argument("--width", type=int, default=128, help="Image width (default: 128).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    args = parser.parse_args(argv)

    files = generate_synthetic_suite(
        output_dir=args.output_dir,
        height=args.height,
        width=args.width,
        seed=args.seed,
    )
    for key, path in files.items():
        print(f"Generated synthetic {key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
