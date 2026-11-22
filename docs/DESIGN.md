# DESIGN — Underwater Image Enhancement

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Doc version:** 1.0 (2026-11-21)
> **Scope:** how the project *looks and feels* to its users: the Python API, the command-line interface, console output, every figure and table, the optional demo app, and the viva demo script.
> `ARCHITECTURE.md` says how things work inside; this file says how they are presented and used.

---

## 1. Design principles

1. **Explainable first.** Every stage must be visible: the user can always see the image before and after each stage.
2. **Same inputs → same outputs.** Deterministic, config-driven; nothing hidden.
3. **Visual-first reporting.** Results are shown as images and plots before tables; tables carry the exact numbers.
4. **One way to do each thing.** One config file, one CLI, one results folder layout.
5. **Fair comparison.** Every method is shown on identical inputs, in a fixed order, with identical metric definitions.
6. **Accessible.** Colour-blind-safe palette, readable font sizes, no meaning carried by colour alone.

## 2. Interfaces

### 2.1 Python API (library users and the demo app)

```python
from uie import UnderwaterEnhancer, load_config
from uie.io_utils import load_image, save_image

cfg = load_config("configs/default.yaml", overrides={"enhance.udcp.omega": 0.95})
enhancer = UnderwaterEnhancer(cfg)

img = load_image("data/raw/UIEB/raw-890/12_img_.png")
result = enhancer.enhance(img, return_intermediates=True)

save_image("out.png", result.output)
result.intermediates["color_corrected"]   # every stage image
result.timings_ms                         # {"denoise": 12.3, ..., "total": 840.1}
```

Public surface (everything else is internal): `UnderwaterEnhancer`, `EnhanceResult`, `load_config`, `config_hash`, `io_utils.*`, `baselines.METHODS`, `metrics.fullref.*`, `metrics.noref.*`.

### 2.2 Command-line interface

`python -m uie <command> [options]` (also available as `uie` if installed with `pip install -e .`).

| Command | Purpose | Key options | Example |
|---|---|---|---|
| `splits` | Create/verify the fixed split files | `--seed 42 --data-root data/raw/UIEB` | `python -m uie splits --seed 42` |
| `enhance` | Enhance one image or a folder | `--input PATH --output DIR --config YAML --save-intermediates` | `python -m uie enhance --input pic.png --output out/ --save-intermediates` |
| `eval` | Evaluate methods on a split | `--split {tune,test,challenging} --methods all\|a,b,c --config YAML --run-name NAME --save-outputs {all,showcase,none} --workers N --no-resume` | `python -m uie eval --split tune --methods all --run-name 20261201_tune_default` |
| `sweep` | One-at-a-time parameter sweep (tune set) | `--param KEY --values V1 V2 ... --split tune --run-name NAME` | `python -m uie sweep --param enhance.udcp.omega --values 0.7 0.8 0.9 0.95` |
| `ablation` | Ablation variants | `--split {tune,test} --config YAML --run-name NAME` | `python -m uie ablation --split test --config configs/final.yaml` |
| `timing` | Runtime benchmarks per stage and resolution | `--config YAML --images N --repeats 3` | `python -m uie timing --images 20` |
| `figures` | Build all figures and markdown tables from CSVs | `--results results/<run> [--results ...]` | `python -m uie figures --results results/20261215_test_final` |

Conventions:

- `--config` defaults to `configs/default.yaml` (before tuning) and `configs/final.yaml` once it exists.
- Dotted overrides: `--set enhance.clahe.clip_limit=3`. May be repeated.
- `--methods all` means every key in `baselines.METHODS` that applies to the split (reference-free splits skip nothing, but full-reference columns stay empty).
- Exit codes: `0` success, `1` handled runtime error (message on stderr), `2` invalid arguments.
- Every command prints, at the end, the output folder path and the config hash.

### 2.3 Console output design

- Use `tqdm` progress bars labelled `method | split` showing `n/N`, elapsed, ETA.
- Final summary printed as a fixed-width table (method rows, metric columns, `mean ± std`), sorted in the canonical method order (§3.1).
- Warnings (failed image, NaN metric) are one line each: `WARN  uiqm NaN  image=123_img_.png  method=udcp_only`. A count of warnings is printed at the end.
- Never print raw stack traces unless `--verbose`.

### 2.4 Results folder design

```
results/20261215_test_final/
├── config_snapshot.yaml      config_hash.txt      run_info.json
├── metrics_raw.csv           # one row per (image, method)
├── summary.csv               # mean/std/median per method × metric
├── summary.md                # same table as Markdown, ready to paste
├── stats.csv                 # win-rate and Wilcoxon p-values
├── ablation.csv   timing.csv
├── sweeps/<param>.csv
├── images/<method>/<image_id>.png     # per --save-outputs
└── figures/*.png
```

## 3. Visual design for figures and tables

### 3.1 Canonical method order and names (use everywhere)

| Key | Display name | Role |
|---|---|---|
| `raw` | Raw | input |
| `he_global` | Hist. Eq. | baseline |
| `gray_world` | Gray-World | baseline |
| `clahe_only` | CLAHE (ours) | baseline (custom) |
| `opencv_clahe` | CLAHE (OpenCV, ref.) | library reference |
| `udcp_only` | UDCP (ours) | baseline (custom) |
| `gw_clahe` | GW + CLAHE | baseline |
| `proposed` | **Proposed (fusion)** | main method (bold in tables, accent colour in plots) |
| `reference` | Reference (UIEB) | shown only in image grids |

### 3.2 Style tokens

| Token | Value |
|---|---|
| Palette (Okabe–Ito, colour-blind-safe) | Raw `#7F7F7F`, baselines `#E69F00`, `#56B4E9`, `#009E73`, `#F0E442`, `#CC79A7`, Proposed `#D55E00` (accent), Reference `#0072B2` |
| Font | `DejaVu Sans` (Matplotlib default) or `Carlito`/`Calibri` if installed; consistent across all figures |
| Sizes | title 12 pt bold, axis labels 10 pt, ticks 9 pt, annotations 8 pt |
| Figure widths | single-column 3.5 in, double-column / page-width 7.0 in; export **300 dpi PNG** (and optional SVG) |
| Grid | light grey `#DDDDDD`, behind data, only on the value axis |
| Error bars | ± 1 std, thin black caps |
| Background | white; transparent PNGs not used |
| Metric arrows | in captions/axis labels show ↑ (higher better) or ↓ (lower better): PSNR ↑, SSIM ↑, MSE ↓, UIQM ↑, UCIQE ↑, Time ↓ |

### 3.3 Table design

- Markdown tables with `mean ± std` (e.g., `22.41 ± 3.10`), same decimals per column (PSNR 2, SSIM 3, UIQM 3, UCIQE 3, time 0 ms).
- **Best value per column in bold, second best underlined (or italic in Markdown).** Proposed row highlighted by bold method name.
- Caption states: split name, number of images, resolution rule, config hash, and the UIEB-reference caveat for full-reference columns.
- Missing values shown as `–`, never `0` or `NaN`.

### 3.4 Required figures (generated by `uie figures`, from CSVs only)

| # | File | Content | Layout |
|---|---|---|---|
| F01 | `fig01_pipeline_block_diagram.png` | The 4-stage pipeline diagram (same as in the proposal) | 7.0 × 2.6 in |
| F02 | `fig02_qualitative_grid.png` | **Qualitative comparison:** rows = 6 showcase images (blue cast, green cast, hazy, dark, turbid, shallow/clear), columns = Raw, Hist. Eq., Gray-World, CLAHE, UDCP, Proposed, Reference | 7.0 in wide, images 1:1 aspect crop, small column titles, optional per-cell PSNR/UIQM caption (8 pt) |
| F03 | `fig03_stage_strip.png` | One image through every stage: Input → Denoised → Red-compensated → Gray-world → Branch A → Branch B → Fused → Sharpened | single row, 8 panels, stage name under each |
| F04 | `fig04_branches_and_weights.png` | Branch A, Branch B, their 4 weight maps each (normalised), and the fused output | 3 rows × 4–5 cols |
| F05 | `fig05_transmission_and_dark_channel.png` | Input, dark channel, raw transmission, refined transmission (colour-mapped `viridis`, with colour bar), dehazed result | 1 × 5 |
| F06 | `fig06_histograms.png` | RGB histograms: Raw vs Proposed for 3 showcase images (red channel shift visible) | 2 rows × 3 cols |
| F07 | `fig07_metric_bars.png` | Mean ± std of PSNR, SSIM, UIQM, UCIQE per method on `test_790` (4 subplots, canonical order, Proposed in accent colour) | 7.0 × 3.5 in |
| F08 | `fig08_winrate.png` | % of test images where Proposed beats each baseline, per metric (grouped bars; 50% reference line) | 7.0 × 3.0 in |
| F09 | `fig09_ablation.png` | Delta in each metric when a stage is removed (horizontal bars, 0 line, sorted) | 7.0 × 3.5 in |
| F10 | `fig10_sweeps.png` | One small-multiples panel per swept parameter: x = value, left y = quality metric(s), right y = time (ms); chosen default marked | grid of ≤ 8 panels |
| F11 | `fig11_quality_vs_time.png` | Scatter: x = time (ms/image), y = UIQM (second figure: SSIM), one point per method/config; Pareto frontier line | 3.5–7.0 in wide |
| F12 | `fig12_timing_stages.png` | Stacked bar: time per stage at 256/512/768/1024 px | 7.0 × 3.0 in |
| F13 | `fig13_failure_cases.png` | 3 images where the method fails (over-saturation, halo, noise amplification) with one-line explanations | 3 × 3 |
| F14 | `fig14_challenging_set.png` | Raw vs Proposed on 6 images from `challenging_60` (no reference) | 2 rows × 6 |

Every figure has a descriptive caption string saved in `figures/captions.md` so the report can reuse it. Figures contain no hand-typed numbers.

### 3.5 Image grid rules

- Identical crop and resize for all columns; never rescale one method differently.
- Show images at the processing resolution downsampled for display only (`INTER_AREA`).
- Column titles use display names from §3.1. If a metric caption is shown, use the same decimals as tables.
- Add a thin 1 px neutral border to each tile so dark underwater images don't blend into the page.

## 4. Optional demo app (Streamlit) — only after all Must tasks are done

Purpose: live demo in the viva and a friendly way to explore parameters. It calls `UnderwaterEnhancer` directly (no duplicated logic) and never stores uploaded images.

### 4.1 Layout (wide mode)

```
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│ Underwater Image Enhancement — classical DIP pipeline                                      │
├──────────────────────┬────────────────────────────────────────────────────────────────────┤
│ SIDEBAR              │  [ Upload image ]  or  [ Pick a sample ▾ ]                           │
│                      │  ┌───────────────────────────┬───────────────────────────┐          │
│ ▸ Preprocessing      │  │        Original           │         Enhanced          │          │
│   Denoise  [on]      │  │                           │                           │          │
│   Red comp. α [1.0]  │  └───────────────────────────┴───────────────────────────┘          │
│   Gray-world [on]    │  Tabs:  Before / After │ Stages │ Branches & weights │ Metrics │ Hist │
│ ▸ Branch A (CLAHE)   │                                                                      │
│   Clip limit [2.0]   │  Metrics row:  UIQM ↑  UCIQE ↑  Entropy ↑  Avg. gradient ↑  Time ms │
│   Tile grid  [8×8]   │  (original → enhanced, with deltas)                                  │
│   Gamma      [0.9]   │                                                                      │
│ ▸ Branch B (UDCP)    │  [ Download enhanced PNG ]   [ Reset parameters ]                    │
│   Patch [15]  ω [0.9]│                                                                      │
│   t0 [0.1]           │                                                                      │
│ ▸ Fusion & sharpen   │                                                                      │
│   Levels [5]         │                                                                      │
│   Amount [0.5]       │                                                                      │
│ [Run]  [Reset]       │                                                                      │
└──────────────────────┴────────────────────────────────────────────────────────────────────┘
```

### 4.2 Behaviour

- Sliders map one-to-one to config keys (`enhance.clahe.clip_limit`, …) with the ranges allowed by `config.py` validation.
- Processing runs on **Run** (not on every slider move) because the pipeline takes seconds; show a spinner with the current stage name.
- Cache by `(image hash, config hash)` with `st.cache_data`.
- Tabs: **Before/After** (side by side), **Stages** (grid of all intermediates), **Branches & weights** (F04 layout), **Metrics** (no-reference metrics; full-reference only if a reference is uploaded), **Hist** (RGB histograms before/after).
- States: *empty* (prompt to upload/select), *loading* (spinner), *error* (friendly message, e.g., "Could not read this file"), *result*.
- Limits: images larger than 1024 px on the long side are downscaled with a visible note.
- Accessibility: all controls labelled; the palette in §3.2; no information conveyed by colour alone.

## 5. Viva demo script (5 minutes)

Prepare `scripts/demo.py` (or notebook `notebooks/demo.ipynb`) that runs offline in one command.

| Time | What to show | Command / artefact |
|---|---|---|
| 0:00–0:30 | The problem: 3 raw images (blue cast, green cast, hazy) | `fig02` first column |
| 0:30–1:30 | The pipeline diagram and the image-formation equation | `fig01`, whiteboard `I = J·t + B(1−t)` |
| 1:30–3:00 | One image through the stages; show the red channel recovery, CLAHE contrast, the transmission map, the weight maps | `fig03`, `fig05`, `fig04` |
| 3:00–4:00 | Numbers: summary table, win-rate, one trade-off plot (clip limit or ω vs runtime) | `summary.md`, `fig10`, `fig11` |
| 4:00–4:30 | Honest limitation: a failure case and the reference-image caveat | `fig13` |
| 4:30–5:00 | Live: run `python -m uie enhance` on an unseen image | terminal or Streamlit |

Rules for the demo: runs without internet; uses images already in the repo or a USB copy; has a pre-rendered backup of every figure in case the live run fails; each student presents at least two stages (balanced participation).

## 6. Writing style for docs and captions

- Plain English first, equation second. Avoid jargon without a one-line explanation the first time.
- Units and arrows on every metric. Words like "better/worse" always say *on which metric* and *on which split*.
- Captions are complete sentences ending with the split, image count, and config hash.
