"""Offline demonstration script for the Underwater Image Enhancement pipeline (`T-804`).

References:
    DESIGN.md §4 (Optional demo), §5 (Viva demonstration plan); TASKS.md T-804.

Usage:
    # Run on 3 contrasting sample underwater scenes (auto-generates synthetic samples if needed):
    python scripts/demo.py

    # Run on a specific user image or directory of images:
    python scripts/demo.py --input path/to/image.png --output results/demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.make_synthetic import generate_synthetic_suite
from uie.analysis import segment_intensity_regions
from uie.config import PipelineConfig, config_hash, load_config
from uie.io_utils import load_image, resize_max_side, save_image, to_float
from uie.metrics.noref import average_gradient, entropy, uciqe, uiqm
from uie.pipeline import EnhanceResult, UnderwaterEnhancer
from uie.run_info import write_run_info


def _save_stage_strip(
    img_in: np.ndarray,
    result: EnhanceResult,
    stem: str,
    out_path: Path,
) -> Path:
    """Save a 1x8 stage walkthrough strip from Raw Input through Sharpened Out."""
    inter = result.intermediates
    panels = [
        ("1. Raw Input", img_in),
        ("2. Denoised", inter.get("denoised", img_in)),
        ("3. Red-Comp.", inter.get("red_compensated", img_in)),
        ("4. Gray-World (C)", inter.get("color_corrected", img_in)),
        ("5. Branch A (CLAHE+γ)", inter.get("branch_clahe", result.output)),
        ("6. Branch B (UDCP)", inter.get("branch_udcp", result.output)),
        ("7. Pyramid Fused", inter.get("fused", result.output)),
        ("8. Sharpened Out", result.output),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(18.0, 2.8), dpi=200)
    for ax, (title, arr) in zip(axes, panels, strict=True):
        if arr.ndim == 2:
            ax.imshow(np.clip(arr, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        else:
            ax.imshow(np.clip(arr, 0.0, 1.0))
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    total_ms = result.timings_ms.get("total", 0.0)
    fig.suptitle(
        f"Classical Underwater Enhancement Stage Walkthrough — {stem} ({total_ms:.1f} ms)",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_before_after_comparison(
    img_in: np.ndarray,
    img_out: np.ndarray,
    stem: str,
    metrics_before: dict[str, float],
    metrics_after: dict[str, float],
    out_path: Path,
) -> Path:
    """Save a 1x3 before/after + RGB histogram comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=200)

    axes[0].imshow(np.clip(img_in, 0.0, 1.0))
    axes[0].set_title(
        f"Before (Raw Input)\n"
        f"UIQM={metrics_before['uiqm']:.3f} | UCIQE={metrics_before['uciqe']:.3f}",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(np.clip(img_out, 0.0, 1.0))
    axes[1].set_title(
        f"After (Proposed Classical Fusion)\n"
        f"UIQM={metrics_after['uiqm']:.3f} | UCIQE={metrics_after['uciqe']:.3f}",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    ax_h = axes[2]
    colors = [("#D55E00", "R"), ("#009E73", "G"), ("#0072B2", "B")]
    bins = np.linspace(0.0, 1.0, 48)
    for c_idx, (color, label) in enumerate(colors):
        ax_h.hist(
            img_in[:, :, c_idx].ravel(),
            bins=bins,
            density=True,
            histtype="step",
            linestyle="--",
            linewidth=1.1,
            color=color,
            alpha=0.55,
            label=f"{label} before",
        )
        ax_h.hist(
            img_out[:, :, c_idx].ravel(),
            bins=bins,
            density=True,
            histtype="step",
            linestyle="-",
            linewidth=1.6,
            color=color,
            label=f"{label} after",
        )
    ax_h.set_title("RGB Intensity Histograms (dashed=before, solid=after)", fontsize=9.0)
    ax_h.set_xlabel("Normalized Intensity [0, 1]", fontsize=8.5)
    ax_h.set_ylabel("Density", fontsize=8.5)
    ax_h.legend(fontsize=7.0, ncol=2, loc="upper right")
    ax_h.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Underwater Image Enhancement Comparison — {stem}", fontsize=11, fontweight="bold"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _resolve_demo_inputs(
    input_path: Path | None,
    default_synthetic_dir: Path = Path("data/synthetic"),
) -> list[Path]:
    """Resolve explicit `--input` file/folder or fall back to 3 contrasting synthetic scenes."""
    if input_path is not None:
        if not input_path.exists():
            raise FileNotFoundError(f"Demo input path not found: {input_path}")
        if input_path.is_file():
            return [input_path]
        if input_path.is_dir():
            files = sorted(
                p
                for p in input_path.iterdir()
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif"}
            )
            if not files:
                raise FileNotFoundError(f"No image files found in directory: {input_path}")
            return files
        raise ValueError(f"Unsupported demo input path: {input_path}")

    # Default offline fallback: 3 contrasting synthetic scenes (blue-green, hazy, turbid green)
    default_names = ["bluegreen_01.png", "hazy_01.png", "turbid_green_01.png"]
    if not all((default_synthetic_dir / name).exists() for name in default_names):
        generate_synthetic_suite(output_dir=default_synthetic_dir, height=192, width=256, seed=42)
    return [default_synthetic_dir / name for name in default_names]


def run_demo(
    input_path: Path | None = None,
    output_dir: Path = Path("results/demo"),
    cfg: PipelineConfig | None = None,
    save_intermediates: bool = True,
    save_mysql: bool = False,
) -> list[Path]:
    """Run the full enhancement pipeline on demo image(s) and save strips and comparisons."""
    active_cfg = cfg if cfg is not None else load_config("configs/default.yaml")
    candidates = _resolve_demo_inputs(input_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_info(output_dir, active_cfg, argv=sys.argv)
    enhancer = UnderwaterEnhancer(active_cfg)

    saved_files: list[Path] = []
    print("=" * 88)
    print(
        f"Underwater Image Enhancement — Classical DIP Demo | "
        f"config_hash: {config_hash(active_cfg)} | out: {output_dir}"
    )
    print("=" * 88)

    for img_path in candidates:
        raw_img = load_image(img_path)
        proc_img = resize_max_side(raw_img, max_side=active_cfg.io.max_side)
        result = enhancer.enhance(proc_img, return_intermediates=True)

        stem = img_path.stem
        out_enhanced = output_dir / f"{stem}_enhanced.png"
        save_image(out_enhanced, result.output)
        saved_files.append(out_enhanced)

        analysis = segment_intensity_regions(result.output, method="otsu", polarity="dark")
        mask_path = output_dir / f"{stem}_mask.png"
        edges_path = output_dir / f"{stem}_edges.png"
        sobel_path = output_dir / f"{stem}_sobel.png"
        laplacian_path = output_dir / f"{stem}_laplacian.png"
        contours_path = output_dir / f"{stem}_contours.png"
        save_image(mask_path, to_float(analysis.cleaned_mask))
        save_image(edges_path, to_float(analysis.edges))
        save_image(sobel_path, to_float(analysis.sobel_edges))
        save_image(laplacian_path, to_float(analysis.laplacian_edges))
        save_image(contours_path, to_float(analysis.overlay))
        saved_files.extend([mask_path, edges_path, sobel_path, laplacian_path, contours_path])

        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=180)
        for ax, (title, arr) in zip(
            axes,
            [
                ("Raw", proc_img),
                ("Enhanced", result.output),
                ("Cleaned mask", analysis.cleaned_mask),
                ("Contours", analysis.overlay),
            ],
            strict=True,
        ):
            ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.tight_layout()
        analysis_path = output_dir / f"{stem}_analysis_stages.png"
        fig.savefig(analysis_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(analysis_path)

        if save_intermediates:
            for stage_key, stage_arr in result.intermediates.items():
                inter_file = output_dir / f"{stem}__{stage_key}.png"
                save_image(inter_file, stage_arr)
                saved_files.append(inter_file)

        strip_path = _save_stage_strip(
            proc_img,
            result,
            stem=stem,
            out_path=output_dir / f"{stem}_stage_strip.png",
        )
        saved_files.append(strip_path)

        m_before = {
            **uiqm(proc_img),
            "uciqe": uciqe(proc_img),
            "entropy": entropy(proc_img),
            "avg_gradient": average_gradient(proc_img),
        }
        m_after = {
            **uiqm(result.output),
            "uciqe": uciqe(result.output),
            "entropy": entropy(result.output),
            "avg_gradient": average_gradient(result.output),
        }
        ba_path = _save_before_after_comparison(
            proc_img,
            result.output,
            stem=stem,
            metrics_before=m_before,
            metrics_after=m_after,
            out_path=output_dir / f"{stem}_before_after.png",
        )
        saved_files.append(ba_path)

        t_ms = result.timings_ms
        print(f"\nImage: {img_path.name} (shape={proc_img.shape[1]}x{proc_img.shape[0]})")
        print(
            f"  Metrics Before -> UIQM: {m_before['uiqm']:.3f} | UCIQE: {m_before['uciqe']:.3f} | "
            f"Entropy: {m_before['entropy']:.2f} | AvgGrad: {m_before['avg_gradient']:.4f}"
        )
        print(
            f"  Metrics After  -> UIQM: {m_after['uiqm']:.3f} | UCIQE: {m_after['uciqe']:.3f} | "
            f"Entropy: {m_after['entropy']:.2f} | AvgGrad: {m_after['avg_gradient']:.4f}"
        )
        print(
            f"  Timings (ms)   -> total: {t_ms.get('total', 0.0):.2f} "
            f"(denoise={t_ms.get('denoise', 0.0):.2f}, "
            f"red_comp={t_ms.get('red_compensation', 0.0):.2f}, "
            f"gw={t_ms.get('gray_world', 0.0):.2f}, "
            f"clahe={t_ms.get('branch_clahe', 0.0):.2f}, "
            f"udcp={t_ms.get('branch_udcp', 0.0):.2f}, "
            f"fusion={t_ms.get('fusion', 0.0):.2f}, "
            f"sharpen={t_ms.get('sharpen', 0.0):.2f})"
        )
        print(f"  Saved enhanced : {out_enhanced}")
        print(f"  Saved strip    : {strip_path}")
        print(f"  Saved comparison: {ba_path}")
        print(
            f"  Segmented regions: {analysis.region_count}; "
            f"mask coverage: {analysis.mask_fraction:.3f}"
        )
        print(f"  Saved analysis: {analysis_path}")

        if save_mysql:
            from uie.database.mysql_results import save_rows

            common = {
                "split": "demo",
                "run_name": output_dir.name,
                "image_id": img_path.name,
            }
            save_rows(
                [
                    {
                        **common,
                        "method": "raw",
                        **m_before,
                        "time_ms": 0.0,
                    },
                    {
                        **common,
                        "method": "proposed",
                        **m_after,
                        "time_ms": t_ms.get("total"),
                        "region_count": analysis.region_count,
                        "mask_fraction": analysis.mask_fraction,
                        "enhanced_path": str(out_enhanced),
                    },
                ]
            )
            print(f"  MySQL partition: p_demo (raw and proposed rows for {img_path.name})")

    print("\n" + "=" * 88)
    print(f"Demo complete. Processed {len(candidates)} image(s) -> {output_dir}")
    print("=" * 88)
    return saved_files


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `scripts/demo.py`."""
    parser = argparse.ArgumentParser(
        description="Run the classical underwater image enhancement pipeline demo (T-804)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional input image file or folder (defaults to 3 contrasting synthetic scenes).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/demo"),
        help="Output directory for enhanced images and stage strips (default: results/demo).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config file (defaults to configs/final.yaml or configs/default.yaml).",
    )
    parser.add_argument(
        "--no-intermediates",
        action="store_true",
        help="Do not save individual intermediate <stem>__<stage>.png files.",
    )
    parser.add_argument(
        "--save-mysql",
        action="store_true",
        help="Also save raw and enhanced measurements to the MySQL demo partition.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for `scripts/demo.py`, returning 0 on success or 1 on error."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    try:
        cfg_path = args.config
        if cfg_path is None:
            final_yaml = Path("configs/final.yaml")
            default_yaml = Path("configs/default.yaml")
            cfg_path = final_yaml if final_yaml.exists() else default_yaml
        cfg = load_config(cfg_path if cfg_path.exists() else None)
        run_demo(
            input_path=args.input,
            output_dir=args.output,
            cfg=cfg,
            save_intermediates=not args.no_intermediates,
            save_mysql=args.save_mysql,
        )
        return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
