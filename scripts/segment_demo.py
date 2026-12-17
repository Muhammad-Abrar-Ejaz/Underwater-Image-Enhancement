"""Run the complete enhancement and intensity-region analysis workflow.

Example:
    python scripts/segment_demo.py --input data/raw/UIEB/raw-890/872_img_.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uie.analysis import segment_intensity_regions
from uie.config import load_config
from uie.io_utils import load_image, resize_max_side, save_image, to_float
from uie.pipeline import UnderwaterEnhancer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enhance an image and analyse intensity regions")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/segmentation_demo"))
    parser.add_argument("--config", type=Path, default=Path("configs/final.yaml"))
    parser.add_argument("--method", choices=("otsu", "adaptive", "global"), default="otsu")
    parser.add_argument("--global-threshold", type=int, default=128)
    parser.add_argument("--polarity", choices=("dark", "bright"), default="dark")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--min-area-fraction", type=float, default=0.001)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw = resize_max_side(load_image(args.input), cfg.io.max_side)
    result = UnderwaterEnhancer(cfg).enhance(raw, return_intermediates=True)
    analysis = segment_intensity_regions(
        result.output,
        method=args.method,
        global_threshold=args.global_threshold,
        polarity=args.polarity,
        kernel_size=args.kernel_size,
        min_area_fraction=args.min_area_fraction,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    save_image(args.output / f"{stem}_enhanced.png", result.output)
    save_image(args.output / f"{stem}_mask_initial.png", to_float(analysis.initial_mask))
    save_image(args.output / f"{stem}_mask_opened.png", to_float(analysis.opened))
    save_image(args.output / f"{stem}_mask_cleaned.png", to_float(analysis.cleaned_mask))
    save_image(args.output / f"{stem}_edges.png", to_float(analysis.edges))
    save_image(args.output / f"{stem}_sobel.png", to_float(analysis.sobel_edges))
    save_image(args.output / f"{stem}_laplacian.png", to_float(analysis.laplacian_edges))
    save_image(args.output / f"{stem}_contours.png", to_float(analysis.overlay))

    panels = [
        ("Raw input", raw),
        ("Denoised", result.intermediates["denoised"]),
        ("Enhanced", result.output),
        ("Intensity mask", analysis.initial_mask),
        ("After opening", analysis.opened),
        ("Cleaned mask", analysis.cleaned_mask),
        ("Canny edges", analysis.edges),
        ("Region contours", analysis.overlay),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=180)
    for ax, (title, image) in zip(axes.ravel(), panels, strict=True):
        ax.imshow(
            image,
            cmap="gray" if image.ndim == 2 else None,
            vmin=0 if image.ndim == 2 else None,
            vmax=255 if image.ndim == 2 else None,
        )
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    panel_path = args.output / f"{stem}_segmentation_stages.png"
    fig.savefig(panel_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    csv_path = args.output / "region_analysis.csv"
    first_write = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "image",
                "method",
                "polarity",
                "kernel_size",
                "threshold",
                "region_count",
                "mask_fraction",
                "region_areas",
            ],
        )
        if first_write:
            writer.writeheader()
        writer.writerow(
            {
                "image": args.input.name,
                "method": args.method,
                "polarity": args.polarity,
                "kernel_size": args.kernel_size,
                "threshold": analysis.threshold if analysis.threshold is not None else "local",
                "region_count": analysis.region_count,
                "mask_fraction": analysis.mask_fraction,
                "region_areas": ";".join(str(area) for area in analysis.region_areas),
            }
        )
    print(f"Saved {panel_path}")
    print(f"Regions: {analysis.region_count}; mask fraction: {analysis.mask_fraction:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
