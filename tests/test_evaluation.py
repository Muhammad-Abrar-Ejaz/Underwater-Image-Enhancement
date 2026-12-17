"""Unit tests for Phase 7 evaluation (`baselines`, `runner`, `sweep`, `ablation`, `stats`).

References:
    ARCHITECTURE.md §5.7, §5.9, §8; TASKS.md T-701, T-702, T-703, T-706, T-708.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.demo import main as demo_main
from scripts.make_splits import create_splits
from uie.baselines import (
    ABLATION_OVERRIDES,
    CANONICAL_BASELINES,
    METHODS,
    build_methods,
    global_he_gray,
)
from uie.cli import main as cli_main
from uie.config import load_config
from uie.evaluation.ablation import ABLATION_METHODS, run_ablation
from uie.evaluation.report import (
    FIGURE_SPECS,
    verify_markdown_matches_csv,
)
from uie.evaluation.runner import RAW_CSV_COLUMNS, evaluate
from uie.evaluation.stats import (
    format_summary_markdown,
    summarize,
    wilcoxon_table,
    win_rate,
)
from uie.evaluation.sweep import (
    DEFAULT_SWEEPS,
    _PerImageStageCache,
    run_all_default_sweeps,
    run_sweep,
)
from uie.io_utils import save_image
from uie.pipeline import UnderwaterEnhancer


def _build_mock_uieb_workspace(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
    n_paired: int = 10,
    n_challenging: int = 3,
    tune_size: int = 4,
) -> tuple[Path, Path]:
    """Create a deterministic mock UIEB folder and split files for testing `runner.py`."""
    data_root = tmp_path / "UIEB"
    splits_dir = tmp_path / "splits"
    raw_dir = data_root / "raw-890"
    ref_dir = data_root / "reference-890"
    chal_dir = data_root / "challenging-60"

    small_clean = clean_img[:32, :40, :].copy()
    small_bg = bluegreen_img[:32, :40, :].copy()
    small_hazy = hazy_img[:32, :40, :].copy()

    for i in range(n_paired):
        fname = f"pair_{i:03d}.png"
        src = small_bg if i % 2 == 0 else small_hazy
        save_image(raw_dir / fname, src)
        save_image(ref_dir / fname, small_clean)

    for i in range(n_challenging):
        fname = f"chal_{i:02d}.png"
        save_image(chal_dir / fname, small_hazy)

    create_splits(
        data_root=data_root,
        splits_dir=splits_dir,
        seed=42,
        tune_size=tune_size,
        showcase_size=2,
        strict_counts=False,
    )
    return data_root, splits_dir


def test_baselines_registry_all_methods_and_ablations_run(
    bluegreen_img: np.ndarray,
) -> None:
    """`T-701`: All 8 canonical baselines and 8 `abl_*` variants return float32 RGB in [0, 1]."""
    cfg = load_config("configs/default.yaml")
    reg = build_methods(cfg, include_ablations=True)

    expected_keys = set(CANONICAL_BASELINES) | set(ABLATION_OVERRIDES.keys())
    assert set(reg.keys()) == expected_keys
    assert set(METHODS.keys()) == expected_keys

    small_in = bluegreen_img[:32, :40, :].copy()
    orig = small_in.copy()

    for key, fn in reg.items():
        out = fn(small_in)
        assert np.array_equal(small_in, orig), f"Method {key} mutated input array"
        assert out.shape == small_in.shape, f"Method {key} changed shape"
        assert out.dtype == np.float32, f"Method {key} returned {out.dtype}"
        assert not np.any(np.isnan(out)), f"Method {key} produced NaNs"
        assert not np.any(np.isinf(out)), f"Method {key} produced Infs"
        assert float(np.min(out)) >= 0.0
        assert float(np.max(out)) <= 1.0

    # Constant image stability for global_he_gray
    const_u8 = np.full((16, 16), 90, dtype=np.uint8)
    assert np.array_equal(global_he_gray(const_u8), const_u8)


def test_evaluation_runner_10_images_all_methods_resume_and_corrupt_handling(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """`T-702`: Run on 10 images x all methods, verify resume and corrupt-file resilience."""
    # Create 14 paired images with tune_size=4 so test_790.txt has exactly 10 images
    data_root, splits_dir = _build_mock_uieb_workspace(
        tmp_path,
        clean_img,
        bluegreen_img,
        hazy_img,
        n_paired=14,
        n_challenging=3,
        tune_size=4,
    )
    cfg = load_config("configs/default.yaml")
    out_dir = tmp_path / "results" / "test_run_10"

    # 1. Partial run with 2 methods first
    df_part = evaluate(
        methods=["raw", "gray_world"],
        split="test",
        cfg=cfg,
        out_dir=out_dir,
        save_outputs="showcase",
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert len(df_part) == 10 * 2
    assert tuple(df_part.columns) == RAW_CSV_COLUMNS

    # 2. Resume run with all 8 canonical methods -> must skip existing 20 rows and add 60 rows
    df_all = evaluate(
        methods="all",
        split="test",
        cfg=cfg,
        out_dir=out_dir,
        save_outputs="showcase",
        resume=True,
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert len(df_all) == 10 * len(CANONICAL_BASELINES)
    assert len(df_all.drop_duplicates(subset=["image_id", "method"])) == 10 * len(
        CANONICAL_BASELINES
    )
    assert (df_all["status"] == "ok").all()
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "stats.csv").exists()
    assert (out_dir / "run_info.json").exists()
    assert (out_dir / "config_snapshot.yaml").exists()
    assert (out_dir / "config_hash.txt").exists()

    # Showcase images saved (2 showcase images per method)
    saved_proposed = list((out_dir / "images" / "proposed").glob("*.png"))
    assert len(saved_proposed) == 2

    # 3. Reference-free challenging split -> full-reference columns (mse, psnr, ssim) are empty/NaN
    out_chal = tmp_path / "results" / "chal_run"
    df_chal = evaluate(
        methods=["raw", "proposed"],
        split="challenging",
        cfg=cfg,
        out_dir=out_chal,
        save_outputs="none",
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert len(df_chal) == 3 * 2
    assert df_chal["mse"].isna().all()
    assert df_chal["psnr"].isna().all()
    assert df_chal["ssim"].isna().all()
    assert df_chal["uiqm"].notna().all()
    assert df_chal["uciqe"].notna().all()

    # 4. Injected corrupt file in tune split is logged with status='error' and run continues
    tune_ids = (splits_dir / "tune_100.txt").read_text(encoding="utf-8").splitlines()
    corrupt_id = tune_ids[0].strip()
    (data_root / "raw-890" / corrupt_id).write_bytes(b"corrupt image bytes")

    out_corrupt = tmp_path / "results" / "corrupt_run"
    df_corrupt = evaluate(
        methods=["raw", "proposed"],
        split="tune",
        cfg=cfg,
        out_dir=out_corrupt,
        save_outputs="none",
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert len(df_corrupt) == 4 * 2
    err_rows = df_corrupt[df_corrupt["image_id"] == corrupt_id]
    ok_rows = df_corrupt[df_corrupt["image_id"] != corrupt_id]
    assert (err_rows["status"] == "error").all()
    assert (ok_rows["status"] == "ok").all()


def test_sweep_runs_on_tune_and_rejects_test_split(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """`T-703`: `run_sweep` writes `sweeps/<param>.csv` on `tune` and forbids `test` split."""
    data_root, splits_dir = _build_mock_uieb_workspace(
        tmp_path,
        clean_img,
        bluegreen_img,
        hazy_img,
        n_paired=6,
        n_challenging=2,
        tune_size=3,
    )
    cfg = load_config("configs/default.yaml")
    out_dir = tmp_path / "results" / "sweep_run"

    for forbidden_split in ("test", "test_790", "challenging", "challenging_60"):
        with pytest.raises(ValueError, match="must run on 'tune'"):
            run_sweep(
                param="enhance.udcp.omega",
                values=[0.8, 0.9],
                cfg=cfg,
                out_dir=out_dir,
                split=forbidden_split,
                data_root=data_root,
                splits_dir=splits_dir,
                show_progress=False,
            )
        with pytest.raises(ValueError, match="must run on 'tune'"):
            run_all_default_sweeps(
                cfg=cfg,
                out_dir=out_dir,
                split=forbidden_split,
                data_root=data_root,
                splits_dir=splits_dir,
                show_progress=False,
            )

    sweep_df = run_sweep(
        param="enhance.udcp.omega",
        values=[0.7, 0.9, 0.95],
        cfg=cfg,
        out_dir=out_dir,
        split="tune",
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    csv_path = out_dir / "sweeps" / "enhance.udcp.omega.csv"
    assert csv_path.exists()
    assert len(sweep_df) == 3
    assert list(sweep_df["value"]) == ["0.7", "0.9", "0.95"]
    # 0.9 is the default in configs/default.yaml
    assert list(sweep_df["is_default"]) == [False, True, False]
    assert sweep_df["psnr_mean"].notna().all()
    assert sweep_df["time_ms_mean"].notna().all()

    # Verify _PerImageStageCache is bit-for-bit identical to UnderwaterEnhancer across all sweeps
    from uie.config import apply_overrides

    sample_in = bluegreen_img[:32, :40, :].copy()
    stage_cache = _PerImageStageCache(sample_in)
    for p_key, p_vals in DEFAULT_SWEEPS.items():
        for v in p_vals:
            v_cfg = apply_overrides(cfg, {p_key: v})
            cached_out, cached_ms = stage_cache.enhance_for_config(v_cfg)
            direct_out = UnderwaterEnhancer(v_cfg).enhance(sample_in).output
            assert np.array_equal(cached_out, direct_out), f"Mismatch for {p_key}={v}"
            assert cached_ms > 0.0


def test_ablation_runner_and_deltas(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """`T-706`: `run_ablation` evaluates `proposed` + 8 `abl_*` variants and computes deltas."""
    data_root, splits_dir = _build_mock_uieb_workspace(
        tmp_path,
        clean_img,
        bluegreen_img,
        hazy_img,
        n_paired=5,
        n_challenging=2,
        tune_size=2,
    )
    cfg = load_config("configs/default.yaml")
    out_dir = tmp_path / "results" / "abl_run"

    abl_df = run_ablation(
        split="tune",
        cfg=cfg,
        out_dir=out_dir,
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert (out_dir / "ablation.csv").exists()
    assert len(abl_df) == len(ABLATION_METHODS)
    prop_row = abl_df[abl_df["method"] == "proposed"].iloc[0]
    assert prop_row["psnr_delta_vs_proposed"] == pytest.approx(0.0, abs=1e-9)
    assert prop_row["uiqm_delta_vs_proposed"] == pytest.approx(0.0, abs=1e-9)


def test_stats_summaries_winrate_wilcoxon_and_markdown_table() -> None:
    """`T-708`: Test `summarize`, `win_rate`, `wilcoxon_table`, and `format_summary_markdown`."""
    rows = []
    for i in range(8):
        img_id = f"img_{i:02d}.png"
        # Proposed beats raw on all 8 images for PSNR, SSIM, UIQM, UCIQE
        rows.append(
            {
                "run_name": "toy",
                "split": "test",
                "image_id": img_id,
                "method": "raw",
                "mse": 0.05 + 0.002 * i,
                "psnr": 13.0 + 0.2 * i,
                "ssim": 0.60 + 0.01 * i,
                "uicm": 3.0,
                "uism": 5.0,
                "uiconm": 0.20,
                "uiqm": 2.30 + 0.02 * i,
                "uciqe": 0.38 + 0.01 * i,
                "entropy": 6.1,
                "avg_gradient": 0.020,
                "time_ms": 1.0,
                "status": "ok",
                "error": "",
            }
        )
        rows.append(
            {
                "run_name": "toy",
                "split": "test",
                "image_id": img_id,
                "method": "proposed",
                "mse": 0.02 + 0.001 * i,
                "psnr": float("inf") if i == 0 else (18.0 + 0.3 * i),
                "ssim": 0.78 + 0.01 * i,
                "uicm": 7.0,
                "uism": 6.8,
                "uiconm": 0.23,
                "uiqm": 3.05 + 0.03 * i,
                "uciqe": 0.50 + 0.01 * i,
                "entropy": 6.8,
                "avg_gradient": 0.033,
                "time_ms": 45.0,
                "status": "ok",
                "error": "",
            }
        )

    df = pd.DataFrame(rows)
    sum_df = summarize(df)
    assert list(sum_df["method"]) == ["raw", "proposed"]
    # Infinite PSNR on image 0 must be capped at 100 dB, so mean is finite
    prop_psnr_mean = float(sum_df[sum_df["method"] == "proposed"]["psnr_mean"].iloc[0])
    assert np.isfinite(prop_psnr_mean) and prop_psnr_mean < 100.0

    assert win_rate(df, "proposed", "raw", "psnr") == pytest.approx(100.0)
    assert win_rate(df, "proposed", "raw", "mse") == pytest.approx(100.0)
    assert win_rate(df, "raw", "proposed", "psnr") == pytest.approx(0.0)

    w_tbl = wilcoxon_table(df, ref="proposed")
    assert len(w_tbl) == 6
    psnr_row = w_tbl[w_tbl["metric"] == "psnr"].iloc[0]
    assert psnr_row["win_rate_pct"] == pytest.approx(100.0)
    assert psnr_row["wilcoxon_p_descriptive"] < 0.05

    md = format_summary_markdown(sum_df, split="test", config_hash_str="f67ce3afc7")
    assert "**Proposed (fusion)**" in md
    assert "UIEB reference caveat" in md
    assert "f67ce3afc7" in md

    # Also test reference-free summary table where PSNR/SSIM/MSE are NaN -> shown as '–'
    df_noref = df.copy()
    df_noref["mse"] = np.nan
    df_noref["psnr"] = np.nan
    df_noref["ssim"] = np.nan
    md_noref = format_summary_markdown(summarize(df_noref), split="challenging")
    assert "| – |" in md_noref


def test_cli_eval_sweep_ablation_and_timing_subcommands(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI subcommands `eval`, `sweep`, `ablation`, and `timing` on a mock UIEB folder."""
    data_root, splits_dir = _build_mock_uieb_workspace(
        tmp_path,
        clean_img,
        bluegreen_img,
        hazy_img,
        n_paired=5,
        n_challenging=2,
        tune_size=2,
    )
    results_root = tmp_path / "results"

    # 1. uie eval
    c_eval = cli_main(
        [
            "eval",
            "--split",
            "tune",
            "--methods",
            "raw,proposed",
            "--run-name",
            "cli_eval_test",
            "--save-outputs",
            "none",
            "--data-root",
            str(data_root),
            "--splits-dir",
            str(splits_dir),
            "--results-root",
            str(results_root),
        ]
    )
    _ = capsys.readouterr()
    assert c_eval == 0
    assert (results_root / "cli_eval_test" / "metrics_raw.csv").exists()
    assert (results_root / "cli_eval_test" / "summary.md").exists()

    # 2. uie sweep
    c_sweep = cli_main(
        [
            "sweep",
            "--param",
            "fusion.levels",
            "--values",
            "3",
            "4",
            "--split",
            "tune",
            "--run-name",
            "cli_sweep_test",
            "--data-root",
            str(data_root),
            "--splits-dir",
            str(splits_dir),
            "--results-root",
            str(results_root),
        ]
    )
    _ = capsys.readouterr()
    assert c_sweep == 0
    assert (results_root / "cli_sweep_test" / "sweeps" / "fusion.levels.csv").exists()

    # 3. uie ablation
    c_abl = cli_main(
        [
            "ablation",
            "--split",
            "tune",
            "--run-name",
            "cli_abl_test",
            "--data-root",
            str(data_root),
            "--splits-dir",
            str(splits_dir),
            "--results-root",
            str(results_root),
        ]
    )
    _ = capsys.readouterr()
    assert c_abl == 0
    assert (results_root / "cli_abl_test" / "ablation.csv").exists()

    # 4. uie timing
    c_tim = cli_main(
        [
            "timing",
            "--images",
            "1",
            "--repeats",
            "1",
            "--run-name",
            "cli_timing_test",
            "--data-root",
            str(data_root),
            "--splits-dir",
            str(splits_dir),
            "--results-root",
            str(results_root),
        ]
    )
    _ = capsys.readouterr()
    assert c_tim == 0
    assert (results_root / "cli_timing_test" / "timing.csv").exists()

    # 5. uie figures (T-801)
    c_fig = cli_main(
        [
            "figures",
            "--results",
            str(results_root / "cli_eval_test"),
            "--results",
            str(results_root / "cli_abl_test"),
            "--results",
            str(results_root / "cli_sweep_test"),
            "--results",
            str(results_root / "cli_timing_test"),
        ]
    )
    _ = capsys.readouterr()
    assert c_fig == 0
    fig_dir = results_root / "cli_eval_test" / "figures"
    for fid, (fname, _) in FIGURE_SPECS.items():
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing {fid} ({fname})"
        assert fpath.stat().st_size > 1000
    assert (fig_dir / "captions.md").exists()


def test_resume_safety_rejects_mismatched_config_hash_or_split(
    tmp_path: Path,
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
) -> None:
    """`T-702 / T-806`: Resuming with a different config hash or split raises ValueError."""
    data_root, splits_dir = _build_mock_uieb_workspace(
        tmp_path,
        clean_img,
        bluegreen_img,
        hazy_img,
        n_paired=5,
        n_challenging=2,
        tune_size=2,
    )
    cfg1 = load_config("configs/default.yaml")
    out_dir = tmp_path / "results" / "resume_guard_run"

    evaluate(
        methods=["raw"],
        split="tune",
        cfg=cfg1,
        out_dir=out_dir,
        save_outputs="none",
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )

    # 1. Resuming with a modified configuration must raise ValueError
    cfg2 = load_config("configs/default.yaml", overrides={"enhance.clahe.clip_limit": 4.5})
    with pytest.raises(ValueError, match="config_hash"):
        evaluate(
            methods=["raw", "gray_world"],
            split="tune",
            cfg=cfg2,
            out_dir=out_dir,
            save_outputs="none",
            resume=True,
            data_root=data_root,
            splits_dir=splits_dir,
            show_progress=False,
        )

    # 2. Resuming with a different split must raise ValueError
    with pytest.raises(ValueError, match="split"):
        evaluate(
            methods=["raw", "gray_world"],
            split="test",
            cfg=cfg1,
            out_dir=out_dir,
            save_outputs="none",
            resume=True,
            data_root=data_root,
            splits_dir=splits_dir,
            show_progress=False,
        )

    # Failed rows must be retried without duplicating an image/method pair.
    raw_csv = out_dir / "metrics_raw.csv"
    saved = pd.read_csv(raw_csv)
    saved.loc[0, "status"] = "error"
    saved.to_csv(raw_csv, index=False)
    retried = evaluate(
        methods=["raw"],
        split="tune",
        cfg=cfg1,
        out_dir=out_dir,
        save_outputs="none",
        resume=True,
        data_root=data_root,
        splits_dir=splits_dir,
        show_progress=False,
    )
    assert len(retried) == len(saved)
    assert (retried["status"] == "ok").all()

    # Changing the manifest must invalidate existing output even with the same split name.
    manifest = splits_dir / "tune_100.txt"
    entries = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text("\n".join(reversed(entries)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="input fingerprint"):
        evaluate(
            methods=["raw"],
            split="tune",
            cfg=cfg1,
            out_dir=out_dir,
            save_outputs="none",
            resume=True,
            data_root=data_root,
            splits_dir=splits_dir,
            show_progress=False,
        )


def test_verify_markdown_matches_csv_detects_tampering(tmp_path: Path) -> None:
    """`T-802`: `verify_markdown_matches_csv` passes on valid tables and fails on tampering."""
    rows = []
    for i in range(4):
        rows.append(
            {
                "run_name": "t802",
                "split": "test",
                "image_id": f"im_{i}.png",
                "method": "raw",
                "mse": 0.045,
                "psnr": 13.47,
                "ssim": 0.612,
                "uicm": 3.2,
                "uism": 5.4,
                "uiconm": 0.21,
                "uiqm": 2.435,
                "uciqe": 0.395,
                "entropy": 6.12,
                "avg_gradient": 0.0241,
                "time_ms": 2.0,
                "status": "ok",
                "error": "",
            }
        )
        rows.append(
            {
                "run_name": "t802",
                "split": "test",
                "image_id": f"im_{i}.png",
                "method": "proposed",
                "mse": 0.021,
                "psnr": 16.78,
                "ssim": 0.745,
                "uicm": 6.8,
                "uism": 6.9,
                "uiconm": 0.23,
                "uiqm": 3.052,
                "uciqe": 0.492,
                "entropy": 6.75,
                "avg_gradient": 0.0345,
                "time_ms": 48.0,
                "status": "ok",
                "error": "",
            }
        )
    df = pd.DataFrame(rows)
    sum_df = summarize(df)
    csv_path = tmp_path / "summary.csv"
    md_path = tmp_path / "summary.md"
    sum_df.to_csv(csv_path, index=False)
    md_text = format_summary_markdown(sum_df, split="test", config_hash_str="f67ce3afc7")
    md_path.write_text(md_text, encoding="utf-8")

    # Passes when untampered
    assert verify_markdown_matches_csv(md_path, csv_path) is True

    # Tamper with a PSNR number in summary.md -> must raise ValueError
    tampered = md_text.replace("16.78", "19.99")
    md_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(ValueError, match="Mismatch in summary.md"):
        verify_markdown_matches_csv(md_path, csv_path)

    # Swapping two valid numbers used to pass the substring-only checker.
    swapped = md_text.replace("16.78", "SWAP").replace("13.47", "16.78").replace("SWAP", "13.47")
    with pytest.raises(ValueError, match="Mismatch in summary.md"):
        verify_markdown_matches_csv(sum_df, swapped)


def test_demo_script_on_valid_and_missing_inputs(
    tmp_path: Path,
    bluegreen_img: np.ndarray,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`T-804`: `scripts/demo.py` produces enhanced PNGs/strips and handles bad inputs."""
    in_img = tmp_path / "demo_scene.png"
    out_dir = tmp_path / "demo_out"
    save_image(in_img, bluegreen_img)

    code_ok = demo_main(["--input", str(in_img), "--output", str(out_dir)])
    _ = capsys.readouterr()
    assert code_ok == 0
    assert (out_dir / "demo_scene_enhanced.png").exists()
    assert (out_dir / "demo_scene_stage_strip.png").exists()
    assert (out_dir / "demo_scene_before_after.png").exists()
    assert (out_dir / "demo_scene__branch_clahe.png").exists()
    assert (out_dir / "run_info.json").exists()

    # Missing file -> returns exit code 1 with ERROR message on stderr
    code_err = demo_main(
        ["--input", str(tmp_path / "does_not_exist.png"), "--output", str(out_dir)]
    )
    captured_err = capsys.readouterr()
    assert code_err == 1
    assert "ERROR:" in captured_err.err

    # Corrupt file -> returns exit code 1 with ERROR message on stderr
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a valid png file")
    code_corrupt = demo_main(["--input", str(corrupt_img), "--output", str(out_dir)])
    captured_corrupt = capsys.readouterr()
    assert code_corrupt == 1
    assert "ERROR:" in captured_corrupt.err


def test_final_config_hash_and_fast_fullref_equivalence(
    clean_img: np.ndarray,
    bluegreen_img: np.ndarray,
) -> None:
    """`T-704 / T-806`: `configs/final.yaml` hashes to `09eda136ca` & matches fullref."""
    from uie.config import config_hash
    from uie.evaluation.runner import _fast_exact_fullref, _precompute_ref_ssim_stats
    from uie.metrics.fullref import mse, psnr, ssim

    final_cfg = load_config("configs/final.yaml")
    assert config_hash(final_cfg) == "09eda136ca"
    assert final_cfg.enhance.udcp.patch == 21
    assert final_cfg.enhance.udcp.omega == 0.8

    x_f, ch_stats = _precompute_ref_ssim_stats(clean_img)
    f_mse, f_psnr, f_ssim = _fast_exact_fullref(x_f, ch_stats, bluegreen_img)
    assert f_mse == pytest.approx(mse(clean_img, bluegreen_img, data_range=1.0), abs=1e-12)
    assert f_psnr == pytest.approx(psnr(clean_img, bluegreen_img, data_range=1.0), abs=1e-10)
    assert f_ssim == pytest.approx(ssim(clean_img, bluegreen_img, data_range=1.0), abs=1e-12)
