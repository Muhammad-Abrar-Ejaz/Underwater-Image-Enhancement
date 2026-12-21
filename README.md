# Underwater Image Enhancement — Classical Digital Image Processing Pipeline

> **Course:** Digital Image Processing Lab (CEN 444) — Bahria University Islamabad Campus (H-11)
> **Instructor:** Mr Ihtisham Ullah
> **Team:** Muhammad Abrar Ejaz (Owner A) & Abubakar Burki (Owner B)
> **Standard:** NCEAC Complex Computing Problem (CCP) — Classical Digital Image Processing Only (No Deep Learning)

A modular, reproducible **classical Digital Image Processing (DIP)** pipeline for underwater image enhancement and intensity-region analysis. It implements **3×3 median denoising**, **red-channel compensation**, **Gray-World white balance**, **custom CLAHE on CIE-LAB $L^*$ and gamma correction (Branch A)**, **UDCP dehazing with a guided filter (Branch B)**, **feature-weighted pyramid fusion**, and **unsharp masking**. The demo continues with **Otsu segmentation, morphological opening and closing, Canny, Sobel and Laplacian edges, and contour analysis**. Evaluation includes `MSE`, `PSNR`, `SSIM`, `UIQM`, `UCIQE`, entropy, and average gradient.

---

## 1. Pipeline Architecture

```text
Input Image I (RGB, float32 in [0, 1], longest side <= 1024 px)
   │
   ▼  Stage 1 — Preprocessing & Colour Correction (Owner A)
   ├── 1a. 3×3 Median Denoising (suppresses marine snow & impulse noise)
   ├── 1b. Red-Channel Compensation: I'_R = I_R + α (mean(I_G) - mean(I_R))(1 - I_R) I_G
   └── 1c. Gray-World White Balance: C_c = clip(C'_c * g / mean(C'_c), 0, 1)
   │
   ├───────────────────────────────────────────┐
   ▼  Stage 2A — Branch A (Owner A)            ▼  Stage 2B — Branch B (Owner B)
   Custom 4-Step CLAHE on CIE-LAB L*           UDCP Dehazing on {G, B} Dark Channel
   + Bilinear Tile LUT Interpolation           + Top 0.1% Background Light B
   + Gamma Correction (γ = 0.9)                + Custom O(N) Guided-Filter Transmission t
   ──► Produces Image A (well-exposed,         ──► Produces Image B (backscatter veil
       hue-stable, rescues dark scenes)            removed, rescues dense hazy scenes)
   │                                           │
   └───────────────────┬───────────────────────┘
                       ▼  Stage 3 — Feature Weighting & Multi-Scale Fusion (Owner B)
                       ├── 3a. Four Weight Maps per Branch:
                       │       Laplacian Contrast (W_L) + Local 5×5 Contrast (W_LC)
                       │       + Frequency-Tuned LAB Saliency (W_S) + Exposedness (W_E)
                       ├── 3b. Per-Pixel Regularised Normalisation (δ = 0.1): W̄_A + W̄_B = 1
                       └── 3c. Custom 5-Level Gaussian/Laplacian Pyramid Fusion
                       │
                       ▼  Stage 4 — Post-Processing (Owner B)
                       Unsharp Masking: F + amount * (F - G_σ(F))  (σ = 2.0, amount = 0.5)
                       │
                       ▼
                 Enhanced Output (RGB, float32 in [0, 1])
                       │
                       ▼  Stage 5 — Segmentation and Region Analysis
                 LAB lightness → Otsu threshold → opening → closing
                       │
                       ▼
                 Cleaned mask, Canny/Sobel/Laplacian edges, contours
```

---

## 2. Repository Structure

```text
.
├── README.md                          # Project overview, dataset instructions, reproduction guide
├── pyproject.toml                     # Package metadata, pytest & ruff config (line-length 100)
├── _local_backend.py                  # Stdlib PEP 517/660 backend for offline editable install
├── requirements.txt                   # Core Python dependencies
├── configs/
│   ├── default.yaml                   # Initial default parameters (config_hash: f67ce3afc7)
│   └── final.yaml                     # Frozen tuned configuration from tune_100 (config_hash: 09eda136ca)
├── src/uie/
│   ├── config.py                      # Validated nested dataclasses, YAML loader, config_hash
│   ├── color.py                       # float32 RGB <-> CIE-LAB (achromatic-safe) & Rec.601 luminance
│   ├── io_utils.py                    # BGR<->RGB I/O, resize_max_side (INTER_AREA, no upscale)
│   ├── run_info.py                    # Writes run_info.json, config_snapshot.yaml, config_hash.txt
│   ├── cli.py                         # Unified CLI: python -m uie {splits,enhance,eval,sweep,ablation,timing,figures}
│   ├── pipeline.py                    # UnderwaterEnhancer & EnhanceResult orchestrator
│   ├── baselines.py                   # 8 canonical methods + 8 abl_* variants registry
│   ├── analysis/segmentation.py       # Thresholding, morphology, edges and contours
│   ├── preprocessing/
│   │   ├── denoise.py                 # 3×3 median filter & optional bilateral filter
│   │   └── color_correction.py        # Ancuti red-channel compensation & Gray-World white balance
│   ├── enhancement/
│   │   ├── clahe.py                   # Custom 4-step clahe_gray, clahe_lab, apply_gamma
│   │   ├── guided_filter.py           # Custom O(N) cumulative-sum box_filter & He guided_filter
│   │   └── udcp.py                    # {G,B} dark channel, background light B, transmission & recovery
│   ├── fusion/
│   │   ├── weights.py                 # 4 perceptual weight maps & per-pixel δ-normalisation
│   │   ├── pyramids.py                # 5-tap binomial filter, odd-safe expand, Gaussian/Laplacian pyramids
│   │   ├── fusion.py                  # fuse_pyramid, fuse_naive, fuse_average
│   │   └── sharpen.py                 # Spatial unsharp_mask
│   ├── metrics/
│   │   ├── fullref.py                 # Custom MSE, PSNR (with 100 dB mean cap), 11×11 Gaussian SSIM
│   │   ├── noref.py                   # Locked UIQM (D-012), locked UCIQE (D-013), Entropy, Avg Gradient
│   │   └── timing.py                  # Timer, cold/warm serial benchmark, benchmark_resolutions
│   └── evaluation/
│       ├── runner.py                  # Resumable batch evaluator with hash/split guard & error capture
│       ├── sweep.py                   # Tune-only one-at-a-time parameter sweep engine
│       ├── ablation.py                # 8-variant ablation runner with delta computation
│       ├── stats.py                   # summarize, win_rate, wilcoxon_table, format_summary_markdown
│       └── report.py                  # Generates F01-F14 (300 dpi, Okabe-Ito palette) & verifies tables
├── scripts/
│   ├── demo.py                        # Enhancement, segmentation and visual demo
│   ├── segment_demo.py                # Adjustable threshold and morphology demo
│   ├── check_dataset.py               # Verifies UIEB counts (890/890/60) & pair matching
│   ├── make_splits.py                 # Deterministic seed-42 split generator (tune_100, test_790, challenging_60)
│   └── make_synthetic.py              # Physical Jaffe-McGlamery synthetic underwater test generator
└── tests/                             # Automated pytest unit and integration tests
```

---

## 3. Installation (Windows & Linux)

Requires **Python $\ge 3.10$** (tested on Windows 11 with Python 3.14.7). Always invoke tools via `python -m ...`:

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Install the `uie` package in editable mode (works offline via _local_backend.py)
python -m pip install -e . --no-build-isolation --no-deps

# 3. Verify installation, CLI, lint, and full test suite
python -m uie --help
python -m pytest -q
python -m ruff check src tests scripts _local_backend.py
python -m ruff format --check src tests scripts _local_backend.py
```

The direct runtime dependencies are listed in `requirements.txt` and `pyproject.toml`.

---

## 4. Official UIEB Dataset Download & Exact Placement Instructions

### 4.1 Official Academic Dataset Source
The primary evaluation benchmark is the **Underwater Image Enhancement Benchmark (UIEB)** introduced by:
- **Citation:** Chongyi Li, Chunle Guo, Wenqi Ren, Runmin Cong, Junhui Hou, Sam Kwong, and Dacheng Tao, *"An Underwater Image Enhancement Benchmark Dataset and Beyond,"* **IEEE Transactions on Image Processing (TIP)**, vol. 29, pp. 4376–4389, 2020.
- **Official Project Page & Download Links:** [https://li-chongyi.github.io/proj_benchmark.html](https://li-chongyi.github.io/proj_benchmark.html) (provides the official Google Drive / Baidu Cloud archives for `raw-890`, `reference-890`, and `challenging-60`).

### 4.2 Exact Required Local Directory Layout
After downloading and extracting the official UIEB archives, place the three folders under `data/raw/UIEB/` with the exact directory names below:

```text
data/
└── raw/
    └── UIEB/
        ├── raw-890/          # 890 raw degraded underwater images (.png / .jpg)
        ├── reference-890/    # 890 paired reference images (filenames MUST match raw-890 exactly)
        └── challenging-60/   # 60 unpaired challenging underwater images (no references)
```

### 4.3 Verifying the Dataset & Generating the Fixed Splits (`T-004`)
Once `data/raw/UIEB/` is populated, run:

```bash
# 1. Verify exact image counts (890 / 890 / 60) and 1-to-1 raw/reference filename pairing
python scripts/check_dataset.py --data-root data/raw/UIEB

# 2. Generate deterministic seed-42 splits in data/splits/ (tune_100.txt, test_790.txt, challenging_60.txt, showcase.txt)
python -m uie splits --seed 42 --data-root data/raw/UIEB --splits-dir data/splits
```

---

## 5. Reproducing Every Experiment & Demo Command

### MySQL result partitioning (Advanced Database demonstration)

The optional MySQL feature stores experiment measurements in one logical `image_results`
table. MySQL physically separates rows into `tune`, `test`, `challenging`, and `demo`
partitions using `LIST COLUMNS (split)`. The enhancement pipeline and its CSV outputs still
work without MySQL. The three genuine UIEB measurement CSVs needed to populate the first
three partitions are in `data/mysql_seed/`.

On Windows with Docker Desktop, run the setup once. It creates a separate local MySQL
8 container on port `3307`, an encrypted local credential file, the partitioned table,
and imports the saved experiment measurements:

```powershell
python -m pip install -e ".[mysql]" --no-build-isolation
./scripts/setup_mysql.ps1
```

In each new PowerShell session, load the connection settings before running database
commands (the first dot and space are required):

```powershell
. ./scripts/use_mysql.ps1
python scripts/mysql_results.py counts
```

To view the database in MySQL Workbench, create a Standard TCP/IP connection with host
`127.0.0.1`, port `3307`, user `root`, and schema `uie_results`. Run
`. ./scripts/use_mysql.ps1 -CopyPassword` to copy the local password to the clipboard,
then paste it into Workbench's password prompt. The credential file is encrypted for
your Windows account and is ignored by Git. If you already have your own MySQL Server,
you can instead set the `UIE_MYSQL_*` environment variables and run
`python scripts/mysql_results.py init` and `import` manually.

Run a live image through the same enhancement demo and record raw and enhanced quality
measurements in the `demo` partition:

```powershell
python scripts/demo.py --input "C:\Users\Lenovo\Downloads\images.jpg" --output "results\db_demo" --save-mysql
python scripts/mysql_results.py show demo
python scripts/mysql_results.py explain demo
```

In MySQL Workbench, `SELECT split, COUNT(*) FROM image_results GROUP BY split;` shows the
row groups. `EXPLAIN SELECT * FROM image_results WHERE split = 'demo';` shows the
`partitions` column as `p_demo`, demonstrating partition pruning. Re-importing an existing
CSV or re-running the same demo image updates its rows rather than duplicating them.
The MySQL feature stores scores and image paths, not image pixels. No database password is
stored in project files.

### 5.1 Run the Offline Demo Script (`T-804`, works immediately without UIEB)
```bash
# Run on 3 contrasting synthetic underwater scenes (saves enhanced PNGs, 1x8 stage strips, and before/after histograms)
python scripts/demo.py --output results/demo

# Or enhance any custom underwater image file or folder:
python scripts/demo.py --input path/to/underwater_image.png --output results/demo
```

The normal demo saves the enhanced image, a cleaned intensity mask, Canny, Sobel, and Laplacian edge views, a contour overlay, and an analysis-stage figure. The mask marks lightness regions; it does not assign semantic labels such as fish or coral. To compare Otsu, adaptive, and fixed global thresholds or change the morphology kernel, run:

```bash
python scripts/segment_demo.py --input path/to/underwater_image.png --method adaptive --kernel-size 5
python scripts/segment_demo.py --input path/to/underwater_image.png --method global --global-threshold 128
```

### 5.2 Enhance Single Images or Folders via the CLI (`T-502`)
```bash
python -m uie enhance --input data/synthetic/bluegreen_01.png --output results/enhanced_single --save-intermediates
```

### 5.3 Full UIEB Experimental Protocol (`T-703` through `T-802`, once UIEB is placed in `data/raw/UIEB/`)
Use fresh run names for reproduction. The archived result folders predate input fingerprints, so resuming into those folders is intentionally rejected to prevent mixing old and new measurements.
```bash
# Step 1 (T-703): Run one-at-a-time parameter sweeps STRICTLY on tune_100
python -m uie sweep --param all --split tune --run-name uieb_tune_sweeps_reproduced

# Step 2 (T-704): After reviewing tune_100 sweep plots and freezing configs/final.yaml,
#                 run the final baseline comparison on untouched test_790 and challenging_60
python -m uie eval --split test --config configs/final.yaml --methods all --run-name uieb_test_reproduced
python -m uie eval --split challenging --config configs/final.yaml --methods all --run-name uieb_challenging_reproduced

# Step 3 (T-706): Run the 8-variant ablation study on test_790
python -m uie ablation --split test --config configs/final.yaml --run-name uieb_ablation_reproduced

# Step 4 (T-707): Run serial per-stage and per-resolution (256, 512, 768, 1024 px) timing benchmark
python -m uie timing --images 20 --repeats 3 --config configs/final.yaml --run-name uieb_timing_reproduced

# Step 5 (T-801 & T-802): Generate all 14 300-dpi report figures (F01-F14) and verify summary.md == summary.csv
python -m uie figures \
  --results results/uieb_test_reproduced \
  --results results/uieb_challenging_reproduced \
  --results results/uieb_ablation_reproduced \
  --results results/uieb_tune_sweeps_reproduced \
  --results results/uieb_timing_reproduced
```

---

## 6. Locked Mathematical Metric Conventions (`D-012`, `D-013`)

Public implementations of no-reference underwater quality metrics vary significantly across papers. All methods here use the same conventions below:

1. **Full-Reference `MSE`, `PSNR`, `SSIM` (`src/uie/metrics/fullref.py`):**
   - Computed on `float32` RGB images in $[0, 1]$ at `max_side <= 1024` (`cv2.INTER_AREA`, no upscaling) with explicit `data_range = 1.0`.
   - Raw per-image `psnr(x, x)` returns `inf`; dataset means/medians cap infinite values at **`100.0 dB`** via `cap_psnr_for_mean()`.
   - `ssim` uses an $11 \times 11$ Gaussian window ($\sigma = 1.5$), population covariance (`use_sample_covariance=False`), $C_1 = 0.01^2, C_2 = 0.03^2$, and a 5-px valid border crop averaged over `(R, G, B)`.
   - **UIEB Reference Caveat (`G-015`):** UIEB references are volunteer-selected best enhancement outputs from existing methods, not physical ground truth.
2. **Locked `UIQM` (`D-012`, `src/uie/metrics/noref.py`):**
   - Operates on 8-bit-equivalent RGB `float64` in $[0, 255]$ with Panetta et al. (2016) composite weights:
     $$\operatorname{UIQM} = 0.0282\,\operatorname{UICM} + 0.2953\,\operatorname{UISM} + 3.5753\,\operatorname{UIConM}$$
   - `UICM`: Opponent planes $RG = R - G$, $YB = 0.5(R + G) - B$, symmetric $10\%$ tail trim ($\lfloor 0.10\,N \rfloor$ per tail), and population variance ($\div N_{\text{kept}}$).
   - `UISM` *(documented stabilized variant)*: $3 \times 3$ Sobel magnitude $S_c$, fixed scaling $E_c = I_c(S_c / 255.0)$, non-overlapping $8 \times 8$ blocks, and $+1.0$ log-ratio regularization $\operatorname{EME}_c = \frac{2}{k_1 k_2}\sum_b \ln\bigl((E_{\max,b} + 1.0)/(E_{\min,b} + 1.0)\bigr)$ weighted by $(0.299, 0.587, 0.114)$.
   - `UIConM` *(documented benchmark variant)*: Non-overlapping $8 \times 8$ blocks on grayscale $I \in [0, 255]$, PLIP constant $M = 1026.0$, contrast ratio $r_b = \frac{(I_{\max}-I_{\min})/(1 - I_{\min}/M)}{I_{\max}+I_{\min}-I_{\max}I_{\min}/M}$, and arithmetic block mean of $-r_b \ln r_b$ ($0\ln 0 := 0, 1\ln 1 := 0$; note $-r\ln r$ is non-monotonic on $(0, 1)$, peaking at $r = 1/e$).
3. **Locked `UCIQE` (`D-013`, `src/uie/metrics/noref.py`):**
   - Operates on unshifted CIE 1976 $(L^*, a^*, b^*)$ (`rgb_to_lab`, with $a^* = b^* = 0$ on exact achromatic $R=G=B$ pixels) normalized by $100.0$ ($L_n = L^*/100, a_n = a^*/100, b_n = b^*/100$) with Yang & Sowmya (2015) weights:
     $$\operatorname{UCIQE} = 0.4680\,\sigma_c + 0.2745\,\operatorname{con}_L + 0.2576\,\mu_s$$
   - $\sigma_c = \operatorname{std}\bigl(\sqrt{a_n^2 + b_n^2}\bigr)$; $\operatorname{con}_L$ (`tail_mean_1pct`) = mean of top $1\%$ brightest $L_n$ pixels minus mean of bottom $1\%$ darkest $L_n$ pixels; $\mu_s$ (`paper_cl`) = mean of $C_n / \max(L_n, 0.01)$ (with $S = 0$ where $L_n \le 10^{-6}$).

---

## 7. Experimental Results on Official UIEB (`config_hash: 09eda136ca`)

All final benchmark experiments below were executed using the frozen tuned configuration [`configs/final.yaml`](configs/final.yaml) (`enhance.udcp.patch = 21`, `enhance.udcp.omega = 0.8`, `config_hash: 09eda136ca`), selected exclusively on the 100-image `tune_100` split (`PSNR: 17.36 -> 17.98 dB`, `SSIM: 0.7990 -> 0.8051`) before running a single held-out test evaluation. **Zero test images overlapped with tuning (`0 / 790`), and zero evaluations failed (`0` errors across all runs).** The archived final `run_info.json` files record `git_commit: null` because these evaluations preceded the repository's first commit; their config snapshots, hashes, package versions, commands, and timestamps remain available. Future runs record the source commit when Git is available.

### 7.1 Held-Out `test_790` Baseline Comparison (`results/uieb_test_final/summary.md`)
**Split:** `test` ($N = 790$ paired images) · **Resolution rule:** `max_side <= 1024` (`cv2.INTER_AREA`, no upscaling) · **Config hash:** `09eda136ca` · **Bold** = best, *italics* = second best.

| Method | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ | UIQM ↑ | UCIQE ↑ | Entropy ↑ | Avg. Grad. ↑ | Time (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 17.31 ± 4.54 | 0.771 ± 0.126 | 0.0275 ± 0.0236 | 2.377 ± 0.469 | 0.378 ± 0.103 | 6.87 ± 0.56 | 0.0208 ± 0.0138 | **10 ± 9** |
| Hist. Eq. | 16.50 ± 2.91 | 0.761 ± 0.108 | 0.0275 ± 0.0180 | 2.790 ± 0.345 | *0.494 ± 0.076* | **7.63 ± 0.33** | *0.0398 ± 0.0217* | 140 ± 111 |
| Gray-World | 16.93 ± 3.53 | 0.774 ± 0.120 | 0.0274 ± 0.0227 | 2.598 ± 0.451 | 0.336 ± 0.107 | 6.89 ± 0.54 | 0.0250 ± 0.0157 | *84 ± 59* |
| CLAHE (ours) | 17.58 ± 3.41 | *0.823 ± 0.085* | 0.0231 ± 0.0187 | 2.805 ± 0.342 | 0.410 ± 0.081 | 7.33 ± 0.39 | 0.0397 ± 0.0219 | 292 ± 204 |
| CLAHE (OpenCV, ref.) | *17.59 ± 3.42* | **0.823 ± 0.086** | *0.0231 ± 0.0187* | 2.804 ± 0.342 | 0.410 ± 0.081 | 7.33 ± 0.39 | 0.0397 ± 0.0219 | 126 ± 90 |
| UDCP (ours) | 14.17 ± 2.89 | 0.706 ± 0.117 | 0.0466 ± 0.0292 | 2.496 ± 0.441 | **0.551 ± 0.155** | 6.91 ± 0.48 | 0.0257 ± 0.0155 | 1988 ± 1398 |
| GW + CLAHE | 17.59 ± 3.46 | 0.822 ± 0.111 | 0.0232 ± 0.0194 | **2.970 ± 0.346** | 0.361 ± 0.083 | *7.34 ± 0.39* | **0.0447 ± 0.0237** | 366 ± 240 |
| **Proposed (fusion)** | **17.87 ± 2.66** | 0.808 ± 0.078 | **0.0196 ± 0.0134** | *2.844 ± 0.339* | 0.363 ± 0.088 | 7.20 ± 0.42 | 0.0287 ± 0.0133 | 5762 ± 3906 |

> **UIEB reference caveat (`G-015`):** UIEB reference images are volunteer-selected outputs of existing enhancement methods rather than physically verified clean ground truth; full-reference metrics (`PSNR`, `SSIM`, `MSE`, where infinite `PSNR` is capped at `100` dB) therefore measure agreement with the selected UIEB references rather than physical scene restoration. Paired Wilcoxon tests (`results/uieb_test_final/stats.csv`) show `Proposed` beats every baseline on `PSNR` (`p <= 8.396e-4`, win-rates `55.3%–88.9%`) and achieves `99.9%` win-rate over `Raw` on `UIQM` (`p = 6.0e-131`).
>
> **Runtime measurement methodology note:** `Time (ms)` in §7.1 (`5762 ms` for `Proposed`, `366 ms` for `GW + CLAHE`), §7.2 (`3812 ms`), and §7.3 was logged per image inside **6 concurrent `ProcessPoolExecutor` workers** (CPU/memory-bus contention across parallel workers inflates per-image wall time roughly `2–3×`, and §7.3 also uses `_PerImageStageCache` stage memoization across variants). By contrast, **§7.4 reports the dedicated single-threaded (`workers=1`, uncached) benchmark (`1928.01 ms` median at `1024 px`)**, which is the authoritative serial latency measurement for deployment/NFR-02 compliance.

### 7.2 Reference-Free `challenging_60` Results (`results/uieb_challenging_final/summary.md`)
**Split:** `challenging` ($N = 60$ unpaired images; no full-reference metrics exist) · **Config hash:** `09eda136ca`.

| Method | UIQM ↑ | UCIQE ↑ | Entropy ↑ | Avg. Grad. ↑ | Time (ms) ↓ |
|---|---:|---:|---:|---:|---:|
| Raw | 1.719 ± 0.556 | 0.376 ± 0.101 | 6.44 ± 0.65 | 0.0081 ± 0.0061 | **6 ± 3** |
| Hist. Eq. | *2.316 ± 0.439* | *0.475 ± 0.095* | **7.27 ± 0.65** | *0.0177 ± 0.0116* | 81 ± 25 |
| Gray-World | 1.858 ± 0.552 | 0.291 ± 0.100 | 6.44 ± 0.63 | 0.0096 ± 0.0070 | *56 ± 20* |
| CLAHE (ours) | 2.254 ± 0.507 | 0.395 ± 0.086 | 6.94 ± 0.57 | 0.0168 ± 0.0110 | 163 ± 55 |
| CLAHE (OpenCV, ref.) | 2.254 ± 0.507 | 0.395 ± 0.086 | 6.94 ± 0.57 | 0.0168 ± 0.0110 | 80 ± 25 |
| UDCP (ours) | 1.823 ± 0.552 | **0.588 ± 0.205** | 6.35 ± 0.75 | 0.0101 ± 0.0074 | 1367 ± 437 |
| GW + CLAHE | **2.364 ± 0.510** | 0.312 ± 0.083 | *6.94 ± 0.60* | **0.0188 ± 0.0121** | 222 ± 66 |
| **Proposed (fusion)** | 2.284 ± 0.483 | 0.310 ± 0.077 | 6.79 ± 0.64 | 0.0153 ± 0.0093 | 3812 ± 1194 |

### 7.3 Held-Out 8-Variant Ablation Study on `test_790` (`results/uieb_ablation_final/ablation.csv`)
| Variant | Description | PSNR (dB) ↑ | $\Delta$PSNR | SSIM ↑ | $\Delta$SSIM | UIQM ↑ | $\Delta$UIQM | UCIQE ↑ | $\Delta$UCIQE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`proposed`** | **Full 7-stage pipeline (`09eda136ca`)** | **17.87** | **0.00** | **0.808** | **0.000** | **2.844** | **0.000** | **0.363** | **0.000** |
| `abl_no_denoise` | Skip $3 \times 3$ median denoising | 18.02 | +0.15 | 0.844 | +0.036 | 2.895 | +0.051 | 0.372 | +0.010 |
| `abl_no_redcomp` | Skip Ancuti red compensation | 16.85 | **-1.03** | 0.772 | **-0.036** | 2.945 | +0.101 | 0.395 | +0.032 |
| `abl_no_grayworld` | Skip Gray-World white balance | 18.15 | +0.28 | 0.807 | -0.001 | 2.798 | -0.046 | 0.425 | +0.062 |
| `abl_no_clahe_branch` | Branch B (UDCP) only | 14.52 | **-3.35** | 0.702 | **-0.106** | 2.664 | **-0.180** | 0.497 | +0.135 |
| `abl_no_udcp_branch` | Branch A (CLAHE+$\gamma$) only | 17.08 | **-0.79** | 0.782 | -0.026 | 2.921 | +0.077 | 0.325 | -0.038 |
| `abl_naive_blend` | Single-scale `fuse_naive` ($L=1$) | 17.86 | -0.02 | 0.805 | -0.003 | 2.826 | -0.018 | 0.359 | -0.003 |
| `abl_avg_blend` | Equal 50/50 branch averaging | 17.84 | -0.04 | 0.810 | +0.002 | 2.820 | -0.024 | 0.374 | +0.011 |
| `abl_no_sharpen` | Skip unsharp masking | 17.90 | +0.03 | 0.801 | -0.007 | 2.707 | **-0.137** | 0.346 | -0.017 |

### 7.4 Real UIEB Serial Resolution Runtime Benchmark (`results/uieb_timing_final/timing.csv`)
Measured serially (`workers=1`, `20` UIEB images $\times$ `3` repeats after `1` warm-up, Intel Core i7 CPU `Intel64 Family 6 Model 154 Stepping 4`, Windows 11, Python 3.14.7):
- **`256 px`:** median `78.77 ms` (mean `85.20 ± 26.38 ms`)
- **`512 px`:** median `384.03 ms` (mean `360.52 ± 58.20 ms`)
- **`768 px`:** median `907.91 ms` (mean `884.73 ± 161.48 ms`)
- **`1024 px`:** median **`1928.01 ms`** (`~1.93 s`, mean `1914.92 ± 531.46 ms`; stage medians: `fusion: 791.0 ms`, `branch_udcp: 684.8 ms`, `denoise: 244.0 ms`, `branch_clahe: 83.2 ms`, `sharpen: 68.9 ms`, `gray_world: 22.0 ms`, `red_compensation: 17.8 ms`).

## 8. Honest Limitations & Engineering Trade-Offs

1. **Baseline Metric & Speed Trade-Offs vs. Proposed Pipeline (`test_790` & `challenging_60`):** `Proposed` achieves the **highest mean `PSNR` (`17.87 dB`)** and **lowest `MSE` (`0.0196`)** across the 790 held-out UIEB pairs by fusing colour-compensated dual branches smoothly, whereas simpler baselines lead individual secondary metrics:
   - `CLAHE (ours/OpenCV)` (`SSIM = 0.823`) and `GW + CLAHE` (`SSIM = 0.822`, `UIQM = 2.970`, `Avg. Grad. = 0.0447`) preserve raw unsmoothed local gradients directly from the 1-stage luminance/gain transforms, beating `Proposed` (`SSIM = 0.808`, `UIQM = 2.844`, `Avg. Grad. = 0.0287`) while also running ~16× faster (`366 ms` vs `5762 ms` in parallel-worker evaluation; `Proposed` takes `1928.01 ms` median serially at `1024 px` in §7.4).
   - `UDCP (ours)` scores the highest `UCIQE` (`0.551` on `test_790`, `0.588` on `challenging_60`) despite the **worst `PSNR` (`14.17 dB`) and `SSIM` (`0.706`)** because low-light darkening shrinks $L_n$ in the saturation term $C_n / \max(L_n, 0.01)$ (`G-022`).
   - `Hist. Eq.` scores highest on `Entropy` (`7.63` vs `7.20`) via uniform 8-bit bin stretching, at the expense of washed-out tone fidelity (`PSNR = 16.50 dB`, `SSIM = 0.761`).
2. **UDCP Low-Light Darkening vs. Branch A Exposure Rescue (`G-007`):** Subtracting veiling light $B(1-t)$ and dividing by $t < 1$ darkens low-light scenes (`udcp_only` scores `PSNR = 14.17 dB`, `SSIM = 0.706`; e.g., on showcase image `12290.png`, raw $\mu_L = 0.10 \to 0.07$ in UDCP). Multi-scale fusion with Branch A (`CLAHE + gamma=0.9`, $\mu_L = 0.20$) rescues brightness to $\mu_L = 0.15$ and improves `PSNR` to `17.87 dB` (`+3.71 dB` over `udcp_only`, `88.9%` win-rate).
3. **Asymmetric Background Light Colour Shifts:** In turbid greenish scenes where the top $0.1\%$ dark-channel background estimate has $B_R < B_G, B_B$ (e.g., `568_img_`), UDCP introduces a warm orange-magenta cast that carries into the fused image at attenuated strength.
4. **Ablation Trade-Offs — Why Removing Denoising, Gray-World, or Sharpening Raises PSNR (`T-706`):**
   - **`abl_no_denoise` (`+0.15 dB` PSNR, `+0.036` SSIM, `+0.051` UIQM):** Most real UIEB images lack heavy salt-and-pepper marine snow, whereas $3\times 3$ median filtering mildly attenuates fine textures (`Avg. Grad.: 0.0483 -> 0.0287`, `UISM: 6.287 -> 5.974`). Because UIEB's volunteer references are crisp un-median-filtered images, keeping micro-texture/grain intact agrees slightly better with those references on average, trading impulse-noise robustness for high-frequency detail.
   - **`abl_no_grayworld` (`+0.28 dB` PSNR, `+0.062` UCIQE, `-1.025` UICM, `-0.046` UIQM):** Gray-World increases opponent colourfulness spread (`UICM: 3.206 -> 4.231`) and `UIQM` by forcing equal R/G/B means, but in dominantly blue/green open-water scenes this global shift can diverge from the colour balance preserved in UIEB references, lowering full-reference `PSNR` (`18.15 -> 17.87 dB`).
   - **`abl_no_sharpen` (`+0.03 dB` PSNR, `-0.007` SSIM, `-0.137` UIQM):** Unsharp masking (`amount = 0.5`) raises `UIQM` (`2.707 -> 2.844`) and `Avg. Grad.` (`0.0214 -> 0.0287`) via edge acutance at the cost of a `0.029 dB` squared-error overshoot and up to `~1.0%` highlight clipping on sunlit surfaces (e.g., showcase `706_img_`: `1.86% -> 2.86%`).
5. **Pre-Registered Frozen Pipeline (`D-014`):** Because `configs/final.yaml` (`09eda136ca`) was frozen solely from `tune_100` before ever evaluating `test_790`, these observed `test_790` ablation patterns are reported transparently as genuine empirical findings rather than post-hoc tuning targets.

---

## 9. Academic References

1. **Ancuti, C., Ancuti, C. O., Haber, T., & Bekaert, P. (2012).** *Enhancing underwater images and videos by fusion.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 81–88.
2. **Ancuti, C. O., Ancuti, C., De Vleeschouwer, C., & Bekaert, P. (2018).** *Color balance and fusion for underwater image enhancement.* IEEE Transactions on Image Processing, 27(1), 379–393.
3. **Buchsbaum, G. (1980).** *A spatial processor model for object colour perception.* Journal of the Franklin Institute, 310(1), 1–26.
4. **Zuiderveld, K. (1994).** *Contrast limited adaptive histogram equalization.* In Graphics Gems IV, pp. 474–485.
5. **He, K., Sun, J., & Tang, X. (2011).** *Single image haze removal using dark channel prior.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 33(12), 2341–2353.
6. **Drews, P., Nascimento, E., Moraes, F., Botelho, S., & Campos, M. (2013).** *Transmission estimation in underwater single images.* IEEE International Conference on Computer Vision Workshops (ICCVW), pp. 825–830.
7. **He, K., Sun, J., & Tang, X. (2013).** *Guided image filtering.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 35(6), 1397–1409.
8. **Burt, P. J., & Adelson, E. H. (1983).** *The Laplacian pyramid as a compact image code.* IEEE Transactions on Communications, 31(4), 532–540.
9. **Mertens, T., Kautz, J., & Van Reeth, F. (2007).** *Exposure fusion.* Pacific Conference on Computer Graphics and Applications, pp. 382–390.
10. **Achanta, R., Hemami, S., Estrada, F., & Susstrunk, S. (2009).** *Frequency-tuned salient region detection.* IEEE CVPR, pp. 1597–1604.
11. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004).** *Image quality assessment: From error visibility to structural similarity.* IEEE Transactions on Image Processing, 13(4), 600–612.
12. **Panetta, K., Gao, C., & Agaian, S. (2016).** *Human-visual-system-inspired underwater image quality measures (UIQM).* IEEE Journal of Oceanic Engineering, 41(3), 541–551.
13. **Yang, M., & Sowmya, A. (2015).** *An underwater color image quality evaluation metric (UCIQE).* IEEE Transactions on Image Processing, 24(12), 6062–6071.
14. **Li, C., Guo, C., Ren, W., Cong, R., Hou, J., Kwong, S., & Tao, D. (2020).** *An underwater image enhancement benchmark dataset and beyond (UIEB).* IEEE Transactions on Image Processing, 29, 4376–4389.


## GitHub repository contents

This repository includes the project code, configuration, tests, seven synthetic demo images, the saved evaluation and segmentation results, and the editable project report in `report/`. The raw UIEB dataset is distributed separately by its authors; follow Section 4 to download it and reproduce the full benchmark.
