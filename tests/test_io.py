"""Unit tests for `src/uie/io_utils.py`, `src/uie/color.py`, and synthetic/split scripts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.check_dataset import verify_uieb_dataset
from scripts.make_splits import create_splits
from uie.color import lab_to_rgb, luminance, rgb_to_lab
from uie.io_utils import (
    list_split,
    load_image,
    load_pair,
    resize_max_side,
    save_image,
    to_float,
    to_uint8,
)


def test_load_save_roundtrip_and_channel_order(tmp_path: Path, clean_img: np.ndarray) -> None:
    """Round-trip save/load stays within 1/255 and preserves RGB channel ordering."""
    out_file = tmp_path / "sub" / "roundtrip.png"
    save_image(out_file, clean_img)
    assert out_file.exists()

    loaded = load_image(out_file)
    assert loaded.dtype == np.float32
    assert loaded.shape == clean_img.shape
    assert np.max(np.abs(loaded - clean_img)) <= (1.0 / 255.0 + 1e-6)

    # Pure red test to guarantee BGR<->RGB is never swapped
    pure_red = np.zeros((16, 16, 3), dtype=np.float32)
    pure_red[:, :, 0] = 1.0
    red_path = tmp_path / "pure_red.png"
    save_image(red_path, pure_red)
    loaded_red = load_image(red_path)
    assert float(np.mean(loaded_red[:, :, 0])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.mean(loaded_red[:, :, 1])) == pytest.approx(0.0, abs=1e-5)
    assert float(np.mean(loaded_red[:, :, 2])) == pytest.approx(0.0, abs=1e-5)


def test_grayscale_and_rgba_inputs_converted_to_rgb(tmp_path: Path) -> None:
    """Grayscale (2-D) and RGBA (4-channel) images load as 3-channel float32 RGB."""
    gray_u8 = np.full((20, 30), 128, dtype=np.uint8)
    gray_path = tmp_path / "gray.png"
    cv2.imwrite(str(gray_path), gray_u8)

    loaded_gray = load_image(gray_path)
    assert loaded_gray.shape == (20, 30, 3)
    assert loaded_gray.dtype == np.float32
    assert np.allclose(loaded_gray, 128.0 / 255.0, atol=1e-5)

    bgra_u8 = np.zeros((20, 30, 4), dtype=np.uint8)
    bgra_u8[:, :, 2] = 200  # R in BGRA
    bgra_u8[:, :, 3] = 255  # Alpha
    rgba_path = tmp_path / "rgba.png"
    cv2.imwrite(str(rgba_path), bgra_u8)

    loaded_rgba = load_image(rgba_path)
    assert loaded_rgba.shape == (20, 30, 3)
    assert loaded_rgba.dtype == np.float32
    assert float(np.mean(loaded_rgba[:, :, 0])) == pytest.approx(200.0 / 255.0, abs=1e-5)


def test_resize_max_side_never_upscales(clean_img: np.ndarray) -> None:
    """`resize_max_side` downscales images larger than `max_side` and never upscales small ones."""
    small = resize_max_side(clean_img, max_side=1024)
    assert small.shape == clean_img.shape
    assert small is not clean_img

    down = resize_max_side(clean_img, max_side=40)
    assert max(down.shape[:2]) == 40
    assert down.dtype == np.float32


def test_load_pair_normalizes_mismatched_shapes(tmp_path: Path, clean_img: np.ndarray) -> None:
    """`load_pair` aligns mismatched reference shapes to raw shape and downscales both."""
    raw_path = tmp_path / "raw.png"
    ref_path = tmp_path / "ref.png"
    save_image(raw_path, clean_img)  # 64x80

    big_ref = cv2.resize(clean_img, (160, 128), interpolation=cv2.INTER_LINEAR)
    save_image(ref_path, big_ref)

    raw_out, ref_out = load_pair(raw_path, ref_path, max_side=40)
    assert raw_out.shape == ref_out.shape
    assert raw_out.shape == (32, 40, 3)


def test_color_wrappers_and_luminance(clean_img: np.ndarray) -> None:
    """`rgb_to_lab` and `lab_to_rgb` round-trip cleanly and `luminance` is in [0, 1]."""
    lab = rgb_to_lab(clean_img)
    assert lab.shape == clean_img.shape
    assert lab.dtype == np.float32
    assert float(np.min(lab[:, :, 0])) >= -1e-3
    assert float(np.max(lab[:, :, 0])) <= 100.0 + 1e-3

    rgb_back = lab_to_rgb(lab)
    assert rgb_back.shape == clean_img.shape
    assert rgb_back.dtype == np.float32
    # OpenCV float32 RGB<->LAB uses a piecewise 12-bit LUT (~0.002 max error, < 1/255)
    assert np.allclose(rgb_back, clean_img, atol=3e-3)

    lum = luminance(clean_img)
    assert lum.shape == clean_img.shape[:2]
    assert lum.dtype == np.float32
    assert float(np.min(lum)) >= 0.0
    assert float(np.max(lum)) <= 1.0


def test_to_uint8_and_to_float() -> None:
    """`to_uint8` and `to_float` clip out-of-range values safely."""
    arr = np.array([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float32)
    u8 = to_uint8(arr)
    assert u8.dtype == np.uint8
    assert u8.tolist() == [0, 0, 128, 255, 255]
    fl = to_float(u8)
    assert fl.dtype == np.float32
    assert fl[0] == 0.0 and fl[-1] == 1.0


def test_synthetic_degradation_properties(
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """Synthetic degraded fixtures have lower mean red and lower contrast than clean source."""
    assert bluegreen_img.shape == clean_img.shape
    assert bluegreen_img.dtype == np.float32
    assert float(np.mean(bluegreen_img[:, :, 0])) < float(np.mean(clean_img[:, :, 0]))
    assert float(np.std(luminance(hazy_img))) < float(np.std(luminance(clean_img)))


def test_split_generation_determinism_on_mock_uieb(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
) -> None:
    """`create_splits` produces disjoint, deterministic split files on a mock dataset folder."""
    uieb_root = tmp_path / "UIEB"
    raw_dir = uieb_root / "raw-890"
    ref_dir = uieb_root / "reference-890"
    chal_dir = uieb_root / "challenging-60"

    for i in range(15):
        name = f"img_{i:03d}.png"
        save_image(raw_dir / name, bluegreen_img if i % 2 == 0 else clean_img)
        save_image(ref_dir / name, clean_img)
    for i in range(4):
        save_image(chal_dir / f"chal_{i:02d}.png", bluegreen_img)

    report = verify_uieb_dataset(uieb_root, strict_counts=False)
    assert report.is_valid

    splits_dir1 = tmp_path / "splits1"
    splits_dir2 = tmp_path / "splits2"
    p1 = create_splits(
        uieb_root, splits_dir1, seed=42, tune_size=5, showcase_size=6, strict_counts=False
    )
    p2 = create_splits(
        uieb_root, splits_dir2, seed=42, tune_size=5, showcase_size=6, strict_counts=False
    )

    tune1 = list_split(p1["tune_100"], uieb_root)
    test1 = list_split(p1["test_790"], uieb_root)
    chal1 = list_split(p1["challenging_60"], uieb_root)
    show1 = list_split(p1["showcase"], uieb_root)

    assert len(tune1) == 5
    assert len(test1) == 10
    assert len(chal1) == 4
    assert len(show1) == 6
    assert set(tune1).isdisjoint(set(test1))
    assert set(show1).issubset(set(test1))

    for key in p1:
        assert p1[key].read_text(encoding="utf-8") == p2[key].read_text(encoding="utf-8")
