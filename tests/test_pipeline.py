"""End-to-end unit tests for `UnderwaterEnhancer` and `EnhanceResult` (`pipeline.py`, T-501).

References:
    ARCHITECTURE.md §5.6, §8; TASKS.md T-501, T-503.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uie import EnhanceResult, PipelineConfig, UnderwaterEnhancer, load_config
from uie.fusion.fusion import fuse_average, fuse_naive


def test_full_pipeline_end_to_end_and_intermediates(bluegreen_img: np.ndarray) -> None:
    """Full pipeline runs end-to-end, returns all required intermediate keys, and logs timings."""
    cfg = load_config("configs/default.yaml")
    enhancer = UnderwaterEnhancer(cfg)
    orig = bluegreen_img.copy()

    res = enhancer.enhance(bluegreen_img, return_intermediates=True)

    assert isinstance(res, EnhanceResult)
    assert np.array_equal(bluegreen_img, orig)
    assert res.output.shape == bluegreen_img.shape
    assert res.output.dtype == np.float32
    assert float(np.min(res.output)) >= 0.0
    assert float(np.max(res.output)) <= 1.0
    assert not np.any(np.isnan(res.output))
    assert not np.any(np.isinf(res.output))

    expected_inter_keys = {
        "denoised",
        "red_compensated",
        "color_corrected",
        "branch_clahe",
        "branch_udcp",
        "dark_channel",
        "transmission_raw",
        "transmission",
        "weights_A",
        "weights_B",
        "fused",
        "sharpened",
    }
    assert expected_inter_keys.issubset(set(res.intermediates.keys()))

    for key in expected_inter_keys:
        arr = res.intermediates[key]
        assert arr.dtype == np.float32
        assert not np.any(np.isnan(arr))
        assert float(np.min(arr)) >= 0.0
        assert float(np.max(arr)) <= 1.0 + 1e-6

    assert np.array_equal(res.output, res.intermediates["sharpened"])
    assert np.allclose(
        res.intermediates["weights_A"] + res.intermediates["weights_B"],
        1.0,
        atol=1e-5,
    )

    expected_timing_keys = {
        "denoise",
        "red_compensation",
        "gray_world",
        "branch_clahe",
        "branch_udcp",
        "fusion",
        "sharpen",
        "total",
    }
    assert expected_timing_keys == set(res.timings_ms.keys())
    assert all(t >= 0.0 for t in res.timings_ms.values())
    assert res.timings_ms["total"] > 0.0
    assert res.info["fusion_mode_used"] == "pyramid"
    assert res.info["stages_skipped"] == []


def test_pipeline_without_intermediates_returns_empty_dict(bluegreen_img: np.ndarray) -> None:
    """When `return_intermediates=False`, `res.intermediates` is empty and output is identical."""
    enhancer = UnderwaterEnhancer.from_yaml("configs/default.yaml")
    res_no_inter = enhancer.enhance(bluegreen_img, return_intermediates=False)
    res_with_inter = enhancer.enhance(bluegreen_img, return_intermediates=True)

    assert res_no_inter.intermediates == {}
    assert np.array_equal(res_no_inter.output, res_with_inter.output)


def test_pipeline_repeated_run_determinism(hazy_img: np.ndarray) -> None:
    """Running `enhance()` twice on the same image and config yields bit-identical outputs."""
    enhancer = UnderwaterEnhancer.from_yaml("configs/default.yaml")
    r1 = enhancer.enhance(hazy_img, return_intermediates=True)
    r2 = enhancer.enhance(hazy_img, return_intermediates=True)

    assert np.array_equal(r1.output, r2.output)
    for k in r1.intermediates:
        assert np.array_equal(r1.intermediates[k], r2.intermediates[k])


def test_pipeline_branch_a_only_and_branch_b_only(bluegreen_img: np.ndarray) -> None:
    """When only one branch is enabled, fusion is skipped and that branch feeds sharpening."""
    # Branch A only (CLAHE + gamma)
    cfg_a = load_config("configs/default.yaml", overrides={"enhance.udcp.enabled": False})
    res_a = UnderwaterEnhancer(cfg_a).enhance(bluegreen_img, return_intermediates=True)
    assert "branch_clahe" in res_a.intermediates
    assert "branch_udcp" not in res_a.intermediates
    assert "branch_udcp" in res_a.info["stages_skipped"]
    assert "fusion" in res_a.info["stages_skipped"]
    assert np.array_equal(res_a.intermediates["fused"], res_a.intermediates["branch_clahe"])

    # Branch B only (UDCP)
    cfg_b = load_config("configs/default.yaml", overrides={"enhance.clahe.enabled": False})
    res_b = UnderwaterEnhancer(cfg_b).enhance(bluegreen_img, return_intermediates=True)
    assert "branch_udcp" in res_b.intermediates
    assert "branch_clahe" not in res_b.intermediates
    assert "branch_clahe" in res_b.info["stages_skipped"]
    assert "fusion" in res_b.info["stages_skipped"]
    assert np.array_equal(res_b.intermediates["fused"], res_b.intermediates["branch_udcp"])


def test_pipeline_neither_branch_enabled_returns_color_corrected(
    bluegreen_img: np.ndarray,
) -> None:
    """Per ARCHITECTURE.md §5.6: if neither branch is enabled, colour-corrected image is output."""
    cfg_none = load_config(
        "configs/default.yaml",
        overrides={
            "enhance.clahe.enabled": False,
            "enhance.udcp.enabled": False,
        },
    )
    res = UnderwaterEnhancer(cfg_none).enhance(bluegreen_img, return_intermediates=True)
    assert np.array_equal(res.output, res.intermediates["color_corrected"])
    assert "branch_clahe" in res.info["stages_skipped"]
    assert "branch_udcp" in res.info["stages_skipped"]


@pytest.mark.parametrize("fusion_mode", ["pyramid", "naive_weighted", "average"])
def test_pipeline_fusion_modes_and_fusion_disabled(
    bluegreen_img: np.ndarray,
    fusion_mode: str,
) -> None:
    """All three `fusion.mode` values and `fusion.enabled=False` run and match expected logic."""
    cfg = load_config(
        "configs/default.yaml",
        overrides={"fusion.mode": fusion_mode, "sharpen.enabled": False},
    )
    res = UnderwaterEnhancer(cfg).enhance(bluegreen_img, return_intermediates=True)
    assert res.info["fusion_mode_used"] == fusion_mode

    branch_a = res.intermediates["branch_clahe"]
    branch_b = res.intermediates["branch_udcp"]
    w_a = res.intermediates["weights_A"]
    w_b = res.intermediates["weights_B"]

    if fusion_mode == "naive_weighted":
        expected = fuse_naive([branch_a, branch_b], [w_a, w_b])
        assert np.allclose(res.output, expected, atol=1e-6)
    elif fusion_mode == "average":
        expected = fuse_average([branch_a, branch_b])
        assert np.allclose(res.output, expected, atol=1e-6)

    # Also test fusion.enabled = False when both branches are enabled -> average blend
    cfg_dis = load_config(
        "configs/default.yaml",
        overrides={"fusion.enabled": False, "sharpen.enabled": False},
    )
    res_dis = UnderwaterEnhancer(cfg_dis).enhance(bluegreen_img, return_intermediates=True)
    assert res_dis.info["fusion_mode_used"] == "average"
    assert "fusion" in res_dis.info["stages_skipped"]
    assert np.allclose(
        res_dis.output,
        fuse_average([res_dis.intermediates["branch_clahe"], res_dis.intermediates["branch_udcp"]]),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"preprocess.denoise.enabled": False},
        {"preprocess.red_compensation.enabled": False},
        {"preprocess.gray_world.enabled": False},
        {
            "preprocess.denoise.enabled": False,
            "preprocess.red_compensation.enabled": False,
            "preprocess.gray_world.enabled": False,
        },
        {"sharpen.enabled": False},
        {
            "preprocess.denoise.enabled": False,
            "preprocess.red_compensation.enabled": False,
            "preprocess.gray_world.enabled": False,
            "enhance.clahe.enabled": False,
            "enhance.udcp.enabled": False,
            "fusion.enabled": False,
            "sharpen.enabled": False,
        },
    ],
)
def test_pipeline_stage_switch_combinations(
    bluegreen_img: np.ndarray,
    overrides: dict[str, object],
) -> None:
    """Every preprocessing, branch, fusion, and sharpen switch combination runs cleanly."""
    cfg = load_config("configs/default.yaml", overrides=overrides)
    res = UnderwaterEnhancer(cfg).enhance(bluegreen_img, return_intermediates=True)

    assert res.output.shape == bluegreen_img.shape
    assert res.output.dtype == np.float32
    assert not np.any(np.isnan(res.output))
    assert float(np.min(res.output)) >= 0.0
    assert float(np.max(res.output)) <= 1.0

    # If all stages are disabled, output equals input
    if all(v is False for v in overrides.values()) and len(overrides) == 7:
        assert np.allclose(res.output, bluegreen_img, atol=1e-7)


def test_pipeline_invalid_inputs_and_configs_raise(tmp_path: Path) -> None:
    """Invalid image arrays or invalid configuration parameters raise descriptive errors."""
    enhancer = UnderwaterEnhancer(PipelineConfig())

    with pytest.raises(ValueError, match="shape"):
        enhancer.enhance(np.zeros((32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype float32"):
        enhancer.enhance(np.zeros((32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="PipelineConfig"):
        UnderwaterEnhancer("not_a_config")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        UnderwaterEnhancer.from_yaml(tmp_path / "missing.yaml")
