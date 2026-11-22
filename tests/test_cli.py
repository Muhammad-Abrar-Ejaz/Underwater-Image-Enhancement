"""Unit tests for `src/uie/cli.py` and `src/uie/run_info.py` (T-006, T-502, T-503)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uie.cli import main
from uie.config import config_hash, load_config
from uie.io_utils import load_image, save_image
from uie.run_info import write_run_info


@pytest.mark.parametrize(
    "subcmd",
    [
        [],
        ["splits"],
        ["enhance"],
        ["eval"],
        ["sweep"],
        ["ablation"],
        ["timing"],
        ["figures"],
    ],
)
def test_cli_help_exits_zero(subcmd: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """`python -m uie --help` and `<subcommand> --help` all exit with code 0."""
    code = main([*subcmd, "--help"])
    captured = capsys.readouterr()
    assert code == 0
    assert "usage:" in captured.out.lower()


def test_cli_bad_arguments_exit_two(capsys: pytest.CaptureFixture[str]) -> None:
    """Invalid arguments return exit code 2."""
    code = main(["not_a_valid_command"])
    _ = capsys.readouterr()
    assert code == 2


def test_cli_missing_dataset_exits_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Running `uie splits` when UIEB is missing returns handled error exit code 1."""
    missing_dir = tmp_path / "nonexistent_uieb"
    code = main(["splits", "--data-root", str(missing_dir)])
    captured = capsys.readouterr()
    assert code == 1
    assert "ERROR:" in captured.err


def test_write_run_info_creates_reproducibility_files(tmp_path: Path) -> None:
    """`write_run_info` creates `run_info.json`, `config_snapshot.yaml`, and `config_hash.txt`."""
    cfg = load_config("configs/default.yaml")
    info_path = write_run_info(tmp_path, cfg, argv=["uie", "eval", "--split", "tune"])

    assert info_path.exists()
    assert (tmp_path / "config_snapshot.yaml").exists()
    assert (tmp_path / "config_hash.txt").exists()

    payload = json.loads(info_path.read_text(encoding="utf-8"))
    assert payload["config_hash"] == (tmp_path / "config_hash.txt").read_text().strip()
    assert payload["command_line"] == ["uie", "eval", "--split", "tune"]
    assert "numpy" in payload["packages"]
    assert "platform" in payload


def test_cli_enhance_single_file_with_intermediates_and_overrides(
    tmp_path: Path,
    bluegreen_img: np.ndarray,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`uie enhance` enhances a single file, saves `<id>__<stage>.png`, and writes run_info."""
    in_file = tmp_path / "sample_01.png"
    out_dir = tmp_path / "out_single"
    save_image(in_file, bluegreen_img)

    code = main(
        [
            "enhance",
            "--input",
            str(in_file),
            "--output",
            str(out_dir),
            "--config",
            "configs/default.yaml",
            "--save-intermediates",
            "--set",
            "enhance.clahe.clip_limit=2.5",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0

    expected_cfg = load_config(
        "configs/default.yaml",
        overrides={"enhance.clahe.clip_limit": 2.5},
    )
    assert config_hash(expected_cfg) in captured.out

    # Verify main output image and reproducibility artifacts
    main_out = out_dir / "sample_01.png"
    assert main_out.exists()
    assert (out_dir / "run_info.json").exists()
    assert (out_dir / "config_snapshot.yaml").exists()
    assert (out_dir / "config_hash.txt").exists()

    loaded_out = load_image(main_out)
    assert loaded_out.shape == bluegreen_img.shape
    assert loaded_out.dtype == np.float32

    # Verify intermediate stage images `<id>__<stage>.png`
    for stage in (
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
    ):
        inter_file = out_dir / f"sample_01__{stage}.png"
        assert inter_file.exists(), f"Missing intermediate file {inter_file}"


def test_cli_enhance_batch_folder_with_mixed_valid_and_corrupt_files(
    tmp_path: Path,
    bluegreen_img: np.ndarray,
    hazy_img: np.ndarray,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`uie enhance` processes valid images in a folder while logging and skipping corrupt files."""
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir(parents=True)

    save_image(in_dir / "valid_a.png", bluegreen_img)
    save_image(in_dir / "valid_b.png", hazy_img)
    (in_dir / "corrupt_file.png").write_bytes(b"not a valid png image stream")
    (in_dir / "notes.txt").write_text("plain text file, not an image", encoding="utf-8")

    code = main(["enhance", "--input", str(in_dir), "--output", str(out_dir)])
    captured = capsys.readouterr()

    assert code == 0
    assert (out_dir / "valid_a.png").exists()
    assert (out_dir / "valid_b.png").exists()
    assert not (out_dir / "corrupt_file.png").exists()
    assert "Enhanced 2/4 image(s) (warnings=2)" in captured.out
    assert "WARN" in captured.err


def test_cli_enhance_from_outside_repository_directory(
    tmp_path: Path,
    bluegreen_img: np.ndarray,
) -> None:
    """Running `python -m uie enhance` from a working directory outside the repo succeeds."""
    in_file = tmp_path / "ext_input.png"
    out_dir = tmp_path / "ext_out"
    save_image(in_file, bluegreen_img)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "uie",
            "enhance",
            "--input",
            str(in_file),
            "--output",
            str(out_dir),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed from external cwd: {proc.stderr}"
    assert (out_dir / "ext_input.png").exists()
    assert (out_dir / "run_info.json").exists()


def test_demo_auto_generates_missing_synthetic_dir(tmp_path: Path) -> None:
    """`scripts.demo._resolve_demo_inputs` generates synthetic samples when missing."""
    from scripts.demo import _resolve_demo_inputs

    synth_dir = tmp_path / "fresh_synthetic"
    assert not synth_dir.exists()
    paths = _resolve_demo_inputs(input_path=None, default_synthetic_dir=synth_dir)
    assert len(paths) == 3
    assert all(p.is_file() for p in paths)

