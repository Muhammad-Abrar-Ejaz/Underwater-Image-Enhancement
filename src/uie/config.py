"""Configuration dataclasses, YAML loader, dotted-key overrides, validation, and hashing.

References:
    ARCHITECTURE.md §6 (Configuration schema and defaults).

Viva notes:
    Keeping all algorithm hyper-parameters in a strongly typed, validated dataclass
    tree guarantees that no magic numbers hide inside the algorithm functions.
    Every evaluation run computes a deterministic 10-character SHA-256 hash of the
    canonical JSON configuration and snapshots the YAML file into the results directory
    so any table or figure can be traced back to the exact parameter set that produced it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_DENOISE_METHODS = ("median", "bilateral", "none")
VALID_BG_METHODS = ("brightest", "mean")
VALID_FUSION_MODES = ("pyramid", "naive_weighted", "average")
VALID_SAVE_OUTPUTS = ("all", "showcase", "none")


@dataclass
class IOConfig:
    """Image input/output configuration."""

    max_side: int = 1024


@dataclass
class DenoiseConfig:
    """Denoising stage configuration."""

    enabled: bool = True
    method: str = "median"
    ksize: int = 3


@dataclass
class RedCompensationConfig:
    """Red-channel compensation stage configuration."""

    enabled: bool = True
    alpha: float = 1.0
    only_if_deficient: bool = True
    compensate_blue: bool = False


@dataclass
class GrayWorldConfig:
    """Gray-world white balance stage configuration."""

    enabled: bool = True


@dataclass
class PreprocessConfig:
    """Combined preprocessing configuration."""

    denoise: DenoiseConfig = field(default_factory=DenoiseConfig)
    red_compensation: RedCompensationConfig = field(default_factory=RedCompensationConfig)
    gray_world: GrayWorldConfig = field(default_factory=GrayWorldConfig)


@dataclass
class CLAHEConfig:
    """Branch A (CLAHE on CIE-LAB L channel + gamma) configuration."""

    enabled: bool = True
    clip_limit: float = 2.0
    tile_grid: tuple[int, int] = (8, 8)
    gamma: float = 0.9


@dataclass
class UDCPConfig:
    """Branch B (Underwater Dark Channel Prior dehazing + guided filter) configuration."""

    enabled: bool = True
    patch: int = 15
    omega: float = 0.9
    t0: float = 0.1
    bg_top_percent: float = 0.1
    bg_method: str = "brightest"
    guided_radius_frac: float = 0.04
    guided_eps: float = 0.001
    post_stretch: bool = False


@dataclass
class EnhanceConfig:
    """Combined enhancement branches configuration."""

    clahe: CLAHEConfig = field(default_factory=CLAHEConfig)
    udcp: UDCPConfig = field(default_factory=UDCPConfig)


@dataclass
class FusionCoeffsConfig:
    """Linear combination weights for the four fusion weight maps."""

    laplacian: float = 1.0
    local_contrast: float = 1.0
    saliency: float = 1.0
    exposedness: float = 1.0


@dataclass
class FusionConfig:
    """Multi-scale pyramid fusion stage configuration."""

    enabled: bool = True
    mode: str = "pyramid"
    levels: int = 5
    delta: float = 0.1
    exposedness_sigma: float = 0.25
    coeffs: FusionCoeffsConfig = field(default_factory=FusionCoeffsConfig)


@dataclass
class SharpenConfig:
    """Unsharp-mask sharpening stage configuration."""

    enabled: bool = True
    sigma: float = 2.0
    amount: float = 0.5


@dataclass
class EvalConfig:
    """Batch evaluation runner configuration."""

    save_outputs: str = "showcase"
    workers: int = 1


@dataclass
class PipelineConfig:
    """Top-level configuration contract for the Underwater Image Enhancement pipeline."""

    seed: int = 42
    io: IOConfig = field(default_factory=IOConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    sharpen: SharpenConfig = field(default_factory=SharpenConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        """Validate all configuration parameters and raise ValueError on invalid ranges."""
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if self.io.max_side <= 0:
            raise ValueError(f"io.max_side must be > 0, got {self.io.max_side}")

        # Preprocess: denoise
        if self.preprocess.denoise.method not in VALID_DENOISE_METHODS:
            raise ValueError(
                f"preprocess.denoise.method must be one of {VALID_DENOISE_METHODS}, "
                f"got {self.preprocess.denoise.method!r}"
            )
        if self.preprocess.denoise.ksize < 1 or self.preprocess.denoise.ksize % 2 == 0:
            raise ValueError(
                f"preprocess.denoise.ksize must be a positive odd integer, "
                f"got {self.preprocess.denoise.ksize}"
            )

        # Preprocess: red compensation
        if self.preprocess.red_compensation.alpha < 0.0:
            raise ValueError(
                f"preprocess.red_compensation.alpha must be >= 0, "
                f"got {self.preprocess.red_compensation.alpha}"
            )

        # Enhance: CLAHE
        if self.enhance.clahe.clip_limit <= 0.0:
            raise ValueError(
                f"enhance.clahe.clip_limit must be > 0, got {self.enhance.clahe.clip_limit}"
            )
        if (
            not isinstance(self.enhance.clahe.tile_grid, tuple)
            or len(self.enhance.clahe.tile_grid) != 2
            or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 1
                for v in self.enhance.clahe.tile_grid
            )
        ):
            raise ValueError(
                f"enhance.clahe.tile_grid must be a 2-tuple of positive integers, "
                f"got {self.enhance.clahe.tile_grid!r}"
            )
        if self.enhance.clahe.gamma <= 0.0:
            raise ValueError(f"enhance.clahe.gamma must be > 0, got {self.enhance.clahe.gamma}")

        # Enhance: UDCP
        if self.enhance.udcp.patch < 1 or self.enhance.udcp.patch % 2 == 0:
            raise ValueError(
                f"enhance.udcp.patch must be a positive odd integer, got {self.enhance.udcp.patch}"
            )
        if not (0.0 < self.enhance.udcp.omega <= 1.0):
            raise ValueError(
                f"enhance.udcp.omega must satisfy 0 < omega <= 1, got {self.enhance.udcp.omega}"
            )
        if not (0.0 < self.enhance.udcp.t0 < 1.0):
            raise ValueError(f"enhance.udcp.t0 must satisfy 0 < t0 < 1, got {self.enhance.udcp.t0}")
        if not (0.0 < self.enhance.udcp.bg_top_percent <= 100.0):
            raise ValueError(
                f"enhance.udcp.bg_top_percent must satisfy 0 < bg_top_percent <= 100, "
                f"got {self.enhance.udcp.bg_top_percent}"
            )
        if self.enhance.udcp.bg_method not in VALID_BG_METHODS:
            raise ValueError(
                f"enhance.udcp.bg_method must be one of {VALID_BG_METHODS}, "
                f"got {self.enhance.udcp.bg_method!r}"
            )
        if self.enhance.udcp.guided_radius_frac <= 0.0:
            raise ValueError(
                f"enhance.udcp.guided_radius_frac must be > 0, "
                f"got {self.enhance.udcp.guided_radius_frac}"
            )
        if self.enhance.udcp.guided_eps <= 0.0:
            raise ValueError(
                f"enhance.udcp.guided_eps must be > 0, got {self.enhance.udcp.guided_eps}"
            )

        # Fusion
        if self.fusion.mode not in VALID_FUSION_MODES:
            raise ValueError(
                f"fusion.mode must be one of {VALID_FUSION_MODES}, got {self.fusion.mode!r}"
            )
        if not isinstance(self.fusion.levels, int) or self.fusion.levels < 1:
            raise ValueError(f"fusion.levels must be an integer >= 1, got {self.fusion.levels}")
        if self.fusion.delta < 0.0:
            raise ValueError(f"fusion.delta must be >= 0, got {self.fusion.delta}")
        if self.fusion.exposedness_sigma <= 0.0:
            raise ValueError(
                f"fusion.exposedness_sigma must be > 0, got {self.fusion.exposedness_sigma}"
            )
        for coeff_name in ("laplacian", "local_contrast", "saliency", "exposedness"):
            val = getattr(self.fusion.coeffs, coeff_name)
            if val < 0.0:
                raise ValueError(f"fusion.coeffs.{coeff_name} must be >= 0, got {val}")

        # Sharpen
        if self.sharpen.sigma <= 0.0:
            raise ValueError(f"sharpen.sigma must be > 0, got {self.sharpen.sigma}")
        if self.sharpen.amount < 0.0:
            raise ValueError(f"sharpen.amount must be >= 0, got {self.sharpen.amount}")

        # Eval
        if self.eval.save_outputs not in VALID_SAVE_OUTPUTS:
            raise ValueError(
                f"eval.save_outputs must be one of {VALID_SAVE_OUTPUTS}, "
                f"got {self.eval.save_outputs!r}"
            )
        if not isinstance(self.eval.workers, int) or self.eval.workers < 1:
            raise ValueError(f"eval.workers must be an integer >= 1, got {self.eval.workers}")


def config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    """Convert a PipelineConfig into a plain YAML/JSON-serializable dictionary."""
    raw = dataclasses.asdict(cfg)
    raw["enhance"]["clahe"]["tile_grid"] = list(cfg.enhance.clahe.tile_grid)
    return raw


def _parse_tile_grid(val: Any) -> tuple[int, int]:
    """Parse a tile_grid value from list, tuple, or string into a 2-tuple of ints."""
    if isinstance(val, str):
        cleaned = val.strip().strip("()[]")
        parts = [p.strip() for p in cleaned.replace("x", ",").split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Cannot parse tile_grid from {val!r}")
        return (int(parts[0]), int(parts[1]))
    if isinstance(val, (list, tuple)) and len(val) == 2:
        if any(isinstance(x, bool) for x in val):
            raise ValueError(f"Invalid boolean in tile_grid: {val!r}")
        return (int(val[0]), int(val[1]))
    raise ValueError(f"Invalid tile_grid representation: {val!r}")


def _coerce_value(current: Any, new_val: Any, key_path: str) -> Any:
    """Coerce a raw override value (possibly from CLI string) to match the target field type."""
    if key_path.endswith("tile_grid"):
        return _parse_tile_grid(new_val)
    if isinstance(current, bool):
        if isinstance(new_val, bool):
            return new_val
        if isinstance(new_val, str):
            low = new_val.strip().lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
        raise ValueError(f"Expected boolean for {key_path!r}, got {new_val!r}")
    if isinstance(current, int):
        if isinstance(new_val, bool):
            raise ValueError(f"Expected integer for {key_path!r}, got boolean {new_val!r}")
        if isinstance(new_val, int):
            return new_val
        if isinstance(new_val, str):
            return int(new_val.strip())
        if isinstance(new_val, float) and new_val.is_integer():
            return int(new_val)
        raise ValueError(f"Expected integer for {key_path!r}, got {new_val!r}")
    if isinstance(current, float):
        if isinstance(new_val, bool):
            raise ValueError(f"Expected float for {key_path!r}, got boolean {new_val!r}")
        return float(new_val)
    if isinstance(current, str):
        return str(new_val)
    return new_val


def _apply_nested_dict(target: Any, source: dict[str, Any], prefix: str = "") -> None:
    """Recursively populate a dataclass instance from a nested dictionary."""
    if not isinstance(source, dict):
        raise ValueError(f"Expected mapping at {prefix or 'root'}, got {type(source).__name__}")
    valid_fields = {f.name for f in dataclasses.fields(target)}
    for key, val in source.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if key not in valid_fields:
            raise ValueError(f"Unknown configuration key: {full_key!r}")
        current_attr = getattr(target, key)
        if dataclasses.is_dataclass(current_attr):
            if not isinstance(val, dict):
                raise ValueError(f"Expected nested section at {full_key!r}, got {val!r}")
            _apply_nested_dict(current_attr, val, prefix=full_key)
        else:
            setattr(target, key, _coerce_value(current_attr, val, full_key))


def apply_overrides(cfg: PipelineConfig, overrides: dict[str, Any] | None) -> PipelineConfig:
    """Return a new validated PipelineConfig with dotted-key overrides applied."""
    new_cfg = copy.deepcopy(cfg)
    if not overrides:
        new_cfg.validate()
        return new_cfg

    for dotted_key, raw_val in overrides.items():
        parts = dotted_key.split(".")
        if not parts or any(not p for p in parts):
            raise ValueError(f"Invalid dotted override key: {dotted_key!r}")
        cursor: Any = new_cfg
        for part in parts[:-1]:
            if not dataclasses.is_dataclass(cursor) or not hasattr(cursor, part):
                raise ValueError(f"Unknown configuration path in override: {dotted_key!r}")
            cursor = getattr(cursor, part)
        leaf = parts[-1]
        if not dataclasses.is_dataclass(cursor) or not hasattr(cursor, leaf):
            raise ValueError(f"Unknown configuration key in override: {dotted_key!r}")
        current_val = getattr(cursor, leaf)
        if dataclasses.is_dataclass(current_val):
            raise ValueError(f"Cannot override entire section {dotted_key!r} with a scalar")
        setattr(cursor, leaf, _coerce_value(current_val, raw_val, dotted_key))

    new_cfg.validate()
    return new_cfg


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load a PipelineConfig from a YAML file (or defaults if None) and apply overrides.

    Parameters
    ----------
    path : str | Path | None
        Path to YAML configuration file. If None, uses built-in dataclass defaults.
    overrides : dict[str, Any] | None
        Optional mapping of dotted keys (e.g. ``{"enhance.udcp.omega": 0.95}``) to override.

    Returns
    -------
    PipelineConfig
        Validated configuration object.
    """
    cfg = PipelineConfig()
    if path is not None:
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if data is not None:
            _apply_nested_dict(cfg, data)

    cfg = apply_overrides(cfg, overrides)
    return cfg


def config_hash(cfg: PipelineConfig) -> str:
    """Return the first 10 hex characters of the SHA-256 of canonical JSON for `cfg`."""
    canonical_json = json.dumps(
        config_to_dict(cfg),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:10]


def save_config_snapshot(cfg: PipelineConfig, out_dir: str | Path) -> tuple[Path, Path]:
    """Save `config_snapshot.yaml` and `config_hash.txt` into `out_dir`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = target_dir / "config_snapshot.yaml"
    hash_path = target_dir / "config_hash.txt"

    with snapshot_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False)

    h_val = config_hash(cfg)
    hash_path.write_text(f"{h_val}\n", encoding="utf-8")
    return snapshot_path, hash_path
