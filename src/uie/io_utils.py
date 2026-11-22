"""Image I/O, dtype conversion, resolution standardization, and split file utilities.

References:
    ARCHITECTURE.md §4 (Global conventions), §5.1 (`io_utils.py`).

Viva notes:
    All internal pipeline stages operate on C-contiguous `float32` RGB arrays in `[0, 1]`.
    Because OpenCV reads and writes BGR `uint8` by default, `load_image` and `save_image`
    act as a strict boundary layer: converting BGR<->RGB, handling grayscale or RGBA inputs,
    and enforcing the resolution rule (`resize_max_side` with `cv2.INTER_AREA` and no upscaling)
    identically on raw and reference pairs before enhancement or metric evaluation.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

UINT8_MAX = 255.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a float image in `[0, 1]` to `uint8` in `[0, 255]` via rounding after clipping."""
    clipped = np.clip(img, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(clipped * UINT8_MAX), dtype=np.uint8)


def to_float(img_u8: np.ndarray) -> np.ndarray:
    """Convert a `uint8` image in `[0, 255]` to `float32` in `[0, 1]`."""
    if not isinstance(img_u8, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray, got {type(img_u8).__name__}")
    arr = img_u8.astype(np.float32) / np.float32(UINT8_MAX)
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file from disk as a `float32` RGB array in `[0, 1]` of shape `(H, W, 3)`.

    Handles grayscale (2-D) and 4-channel (BGRA) images by converting them to 3-channel RGB.
    Uses `np.fromfile` + `cv2.imdecode` so Unicode/Windows paths work reliably.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    try:
        raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"Could not read file {file_path}: {exc}") from exc

    if raw_bytes.size == 0:
        raise ValueError(f"Empty or unreadable image file: {file_path}")

    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Failed to decode image file: {file_path}")

    if decoded.ndim == 2:
        rgb_u8 = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        rgb_u8 = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        rgb_u8 = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(f"Unsupported image shape {decoded.shape} in {file_path}")

    if rgb_u8.dtype == np.uint16:
        arr = rgb_u8.astype(np.float32) / np.float32(65535.0)
        return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)

    return to_float(rgb_u8)


def save_image(path: str | Path, img: np.ndarray) -> None:
    """Save a `float32` RGB image (or 2-D grayscale map) in `[0, 1]` to disk as `uint8`."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    u8 = to_uint8(img)
    if u8.ndim == 3 and u8.shape[2] == 3:
        out_u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    elif u8.ndim == 2:
        out_u8 = u8
    else:
        raise ValueError(f"save_image expects shape (H, W, 3) or (H, W), got {img.shape}")

    ext = file_path.suffix if file_path.suffix else ".png"
    ok, buf = cv2.imencode(ext, out_u8)
    if not ok:
        raise ValueError(f"Failed to encode image for path: {file_path}")
    buf.tofile(str(file_path))


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale `img` with `cv2.INTER_AREA` so `max(H, W) <= max_side`. Never upscales."""
    if max_side <= 0:
        raise ValueError(f"max_side must be > 0, got {max_side}")
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2-D or 3-D array, got shape {img.shape}")

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return np.ascontiguousarray(img.copy(), dtype=img.dtype)

    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if img.dtype == np.float32:
        resized = np.clip(resized, 0.0, 1.0)
    return np.ascontiguousarray(resized, dtype=img.dtype)


def load_pair(
    raw_path: str | Path,
    ref_path: str | Path,
    max_side: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a raw/reference image pair and enforce identical shapes with `max_side` cap.

    If the reference image has a different resolution from the raw image, the reference
    is first resized to the raw image's shape using `cv2.INTER_AREA`, and then both
    are resized identically via `resize_max_side`.
    """
    raw = load_image(raw_path)
    ref = load_image(ref_path)

    if ref.shape[:2] != raw.shape[:2]:
        raw_h, raw_w = raw.shape[:2]
        ref = cv2.resize(ref, (raw_w, raw_h), interpolation=cv2.INTER_AREA)
        ref = np.ascontiguousarray(np.clip(ref, 0.0, 1.0), dtype=np.float32)

    raw_out = resize_max_side(raw, max_side=max_side)
    ref_out = resize_max_side(ref, max_side=max_side)
    return raw_out, ref_out


def list_split(split_file: str | Path, root: str | Path | None = None) -> list[str]:
    """Read image IDs (filenames) from a split text file, ignoring blank lines and `#` comments.

    If `root` is provided, verifies that the directory exists.
    """
    sp = Path(split_file)
    if not sp.exists():
        raise FileNotFoundError(f"Split file not found: {sp}")
    if root is not None:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Dataset root directory not found: {root_path}")

    ids: list[str] = []
    for line in sp.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ids.append(stripped)
    return ids
