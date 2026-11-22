"""Unit tests for `src/uie/config.py` and `configs/default.yaml` (T-002)."""

from __future__ import annotations

from pathlib import Path

import pytest

from uie.config import (
    PipelineConfig,
    config_hash,
    load_config,
    save_config_snapshot,
)


def test_default_yaml_loads_and_matches_defaults() -> None:
    """Loading `configs/default.yaml` matches the default dataclass values."""
    cfg_yaml = load_config("configs/default.yaml")
    cfg_default = PipelineConfig()
    assert cfg_yaml == cfg_default
    assert cfg_yaml.seed == 42
    assert cfg_yaml.io.max_side == 1024
    assert cfg_yaml.enhance.clahe.tile_grid == (8, 8)
    assert cfg_yaml.enhance.udcp.omega == pytest.approx(0.9)


def test_dotted_key_overrides() -> None:
    """Dotted key overrides apply cleanly without mutating the base config."""
    cfg = load_config(
        "configs/default.yaml",
        overrides={
            "enhance.udcp.omega": 0.95,
            "enhance.clahe.tile_grid": "16,16",
            "preprocess.denoise.enabled": "false",
            "fusion.levels": "4",
        },
    )
    assert cfg.enhance.udcp.omega == pytest.approx(0.95)
    assert cfg.enhance.clahe.tile_grid == (16, 16)
    assert cfg.preprocess.denoise.enabled is False
    assert cfg.fusion.levels == 4


@pytest.mark.parametrize(
    ("bad_override", "match_substr"),
    [
        ({"preprocess.denoise.ksize": 4}, "odd integer"),
        ({"preprocess.denoise.method": "gaussian"}, "preprocess.denoise.method"),
        ({"enhance.udcp.omega": 0.0}, "0 < omega <= 1"),
        ({"enhance.udcp.omega": 1.05}, "0 < omega <= 1"),
        ({"enhance.udcp.t0": 0.0}, "0 < t0 < 1"),
        ({"enhance.udcp.patch": 8}, "odd integer"),
        ({"fusion.levels": 0}, "levels"),
        ({"fusion.mode": "magic"}, "fusion.mode"),
        ({"enhance.clahe.clip_limit": -1.0}, "clip_limit"),
        ({"nonexistent.key": 1}, "Unknown configuration"),
    ],
)
def test_invalid_config_values_raise_value_error(
    bad_override: dict[str, object],
    match_substr: str,
) -> None:
    """Invalid parameter values or unknown keys raise a descriptive ValueError."""
    with pytest.raises(ValueError, match=match_substr):
        load_config("configs/default.yaml", overrides=bad_override)


def test_config_hash_stability_and_sensitivity() -> None:
    """`config_hash` is a deterministic 10-char hex string that changes when parameters change."""
    cfg1 = load_config("configs/default.yaml")
    cfg2 = load_config("configs/default.yaml")
    cfg3 = load_config("configs/default.yaml", overrides={"enhance.udcp.omega": 0.85})

    h1 = config_hash(cfg1)
    h2 = config_hash(cfg2)
    h3 = config_hash(cfg3)

    assert len(h1) == 10
    assert h1 == h2
    assert h1 != h3


def test_save_config_snapshot_roundtrip(tmp_path: Path) -> None:
    """`save_config_snapshot` writes both `config_snapshot.yaml` and `config_hash.txt`."""
    cfg = load_config("configs/default.yaml", overrides={"sharpen.amount": 0.75})
    snap_path, hash_path = save_config_snapshot(cfg, tmp_path)

    assert snap_path.exists()
    assert hash_path.exists()
    assert hash_path.read_text(encoding="utf-8").strip() == config_hash(cfg)

    reloaded = load_config(snap_path)
    assert reloaded == cfg
    assert config_hash(reloaded) == config_hash(cfg)
