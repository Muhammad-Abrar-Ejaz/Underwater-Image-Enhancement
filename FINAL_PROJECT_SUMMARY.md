# Underwater Image Enhancement Using Classical Digital Image Processing — Final Project Summary

**Course:** CEN 444 — Digital Image Processing (Bahria University, Islamabad Campus)  
**Instructor:** Mr Ihtisham Ullah  
**Team Members:** Muhammad Abrar Ejaz & Abubakar Burki  
**Frozen Final Configuration:** [`configs/final.yaml`](configs/final.yaml) (`config_hash: 09eda136ca`)  
**Repository Status:** Technically complete and evaluated on the real UIEB dataset (`T-001` through `T-806`)

---

## 1. Project Objectives & Design Philosophy

Underwater photographs suffer simultaneously from wavelength-selective light absorption (red attenuates first, leaving a blue-green colour cast) and suspended-particle scattering (veiling backscatter haze and blurred edges). This project builds a **100% classical, transparent, non-learning underwater image enhancement pipeline** (`Python 3.14`, NumPy, SciPy, scikit-image, matplotlib) in which every core enhancement algorithm—$3 \times 3$ median denoising, Ancuti red-channel compensation, Gray-World white balance, 4-step bilinear CIE-LAB CLAHE, gamma adjustment, Underwater Dark Channel Prior (UDCP) dehazing, $O(N)$ guided filtering, four fusion weight maps, multi-scale Gaussian/Laplacian pyramid fusion, and unsharp masking—is implemented from mathematical first principles. OpenCV (`cv2`) is restricted strictly to I/O, resizing/colour utilities, reference baselines (`opencv_clahe`), and independent test validation (`tests/test_rules.py`).

---

## 2. Enhancement Pipeline Methodology (`src/uie/pipeline.py`)

Given an RGB image normalized to `float32` $\in [0, 1]$ (with benchmark resizing `max_side <= 1024`, `cv2.INTER_AREA`, no upscaling):

1. **Denoising (`preprocess/denoise.py`):** Per-channel $3 \times 3$ median filtering suppresses impulsive marine-snow speckles prior to multiplicative gains.
2. **Colour Correction (`preprocess/color_balance.py`):**
   - **Ancuti Red-Channel Compensation ($\alpha = 1.0$):** Reconstructs attenuated red spatially from green before global gains (`R' = R + alpha * (G_mean - R_mean) * (1 - R) * G`).
   - **Gray-World White Balance:** Scales each channel toward equal global luminance mean.
3. **Branch A — Contrast & Exposure (`enhancement/clahe.py`):** Custom 4-step bilinear CLAHE on CIE-LAB $L^*$ (`clip_limit = 3.0`, `8 x 8` tiles, no tile-border artefacts) followed by shadow-lifting gamma correction ($\gamma = 0.9$).
4. **Branch B — Physical Dehazing (`enhancement/udcp.py`, `enhancement/guided_filter.py`):** Computes the Underwater Dark Channel on $\{G, B\}$ (`patch = 21`, tuned on `tune_100`), estimates background light $B$ from top $0.1\%$ brightest dark-channel pixels, computes raw transmission with haziness retention (`omega = 0.8`, tuned on `tune_100`), refines transmission via a custom $O(N)$ box-filter Guided Filter (`radius = max(16, min(H, W) // 40)`, `eps = 1e-3`), and recovers haze-free radiance floored at $t_0 = 0.1$.
5. **Multi-Scale Pyramid Fusion (`fusion/weights.py`, `fusion/pyramids.py`, `fusion/fusion.py`):** Computes four normalized per-branch weight maps (Laplacian contrast $W_L$, $5 \times 5$ local contrast $W_{LC}$, frequency-tuned CIE-LAB saliency $W_S$, and Gaussian mid-tone exposedness $W_E$) and blends Branch A and Branch B smoothly across a 5-level normalized Gaussian/Laplacian pyramid.
6. **Sharpening (`fusion/sharpen.py`):** Mild unsharp masking (`sigma = 1.2`, `amount = 0.5`) followed by `[0, 1]` bounds clipping.

---

## 3. Experimental Protocol & Reproducibility

- **Real UIEB Dataset Verification (`T-004`):** Verified `890` paired `raw-890/` & `reference-890/` PNGs plus `60` unpaired `challenging-60/` PNGs with `0` missing/duplicate IDs and `0` unreadable files (`scripts/check_dataset.py`).
- **Deterministic Non-Overlapping Splits (`seed=42`, `data/splits/`):**
  - `tune_100.txt` (`100` paired images): Used **exclusively** for one-at-a-time parameter sweeps (`results/uieb_tune_sweeps/`). Enforced in code so sweeping on test splits raises `ValueError`.
  - `test_790.txt` (`790` paired images): Held out completely (`0` overlap with `tune_100`), evaluated once after freezing [`configs/final.yaml`](configs/final.yaml) (`hash: 09eda136ca`).
  - `challenging_60.txt` (`60` unpaired hard underwater images): Reference-free evaluation.
  - `showcase.txt` (`12` representative images inside `test_790`): Saved for qualitative grids and failure-case inspection.
- **Tuning Selection (`T-703 -> T-704`):** Updating `enhance.udcp.patch: 15 -> 21` and `enhance.udcp.omega: 0.9 -> 0.8` improved `tune_100` PSNR from `17.36 dB` (`default.yaml`, `f67ce3afc7`) to `17.98 dB` (`final.yaml`, `09eda136ca`) and SSIM from `0.7990` to `0.8051`.
- **Locked Metric Conventions (`D-012`, `D-013`):** Documented `UIQM` (`0.0282 UICM + 0.2953 UISM + 3.5753 UIConM`, including 10% trimmed opponent colourfulness variance, $+1.0$-regularized $8\times 8$ Sobel EME sharpness, PLIP entropy contrast with non-monotonic $-r\ln r$ peak at $r = 1/e$) and `UCIQE` (`0.4680 sigma_c + 0.2745 con_L + 0.2576 mu_s` using 1% tail-mean `con_L` and `L_floor = 0.01`).

---

## 4. Key Quantitative Results (`config_hash: 09eda136ca`, Zero Errors)

### 4.1 Held-Out `test_790` Baseline Comparison (`N = 790`, `results/uieb_test_final/summary.csv`)

| Method | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ | UIQM ↑ | UCIQE ↑ | Entropy ↑ | Avg. Grad. ↑ | Time (ms)* ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 17.31 ± 4.54 | 0.771 ± 0.126 | 0.0275 ± 0.0236 | 2.377 ± 0.469 | 0.378 ± 0.103 | 6.87 ± 0.56 | 0.0208 ± 0.0138 | **10 ± 9** |
| Hist. Eq. | 16.50 ± 2.91 | 0.761 ± 0.108 | 0.0275 ± 0.0180 | 2.790 ± 0.345 | *0.494 ± 0.076* | **7.63 ± 0.33** | *0.0398 ± 0.0217* | 140 ± 111 |
| Gray-World | 16.93 ± 3.53 | 0.774 ± 0.120 | 0.0274 ± 0.0227 | 2.598 ± 0.451 | 0.336 ± 0.107 | 6.89 ± 0.54 | 0.0250 ± 0.0157 | *84 ± 59* |
| CLAHE (ours) | 17.58 ± 3.41 | *0.823 ± 0.085* | 0.0231 ± 0.0187 | 2.805 ± 0.342 | 0.410 ± 0.081 | 7.33 ± 0.39 | 0.0397 ± 0.0219 | 292 ± 204 |
| CLAHE (OpenCV, ref.) | *17.59 ± 3.42* | **0.823 ± 0.086** | *0.0231 ± 0.0187* | 2.804 ± 0.342 | 0.410 ± 0.081 | 7.33 ± 0.39 | 0.0397 ± 0.0219 | 126 ± 90 |
| UDCP (ours) | 14.17 ± 2.89 | 0.706 ± 0.117 | 0.0466 ± 0.0292 | 2.496 ± 0.441 | **0.551 ± 0.155** | 6.91 ± 0.48 | 0.0257 ± 0.0155 | 1988 ± 1398 |
| GW + CLAHE | 17.59 ± 3.46 | 0.822 ± 0.111 | 0.0232 ± 0.0194 | **2.970 ± 0.346** | 0.361 ± 0.083 | *7.34 ± 0.39* | **0.0447 ± 0.0237** | 366 ± 240 |
| **Proposed (fusion)** | **17.87 ± 2.66** | 0.808 ± 0.078 | **0.0196 ± 0.0134** | *2.844 ± 0.339* | 0.363 ± 0.088 | 7.20 ± 0.42 | 0.0287 ± 0.0133 | 5762 ± 3906 |

*\*Runtime methodology note: `Time (ms)` in the table above was captured inside 6 concurrent `ProcessPoolExecutor` workers (subject to parallel CPU/memory-bus contention). In the dedicated serial (`workers=1`, uncached) benchmark (`results/uieb_timing_final/timing.csv`, 20 UIEB images × 3 repeats after 1 warm-up on Windows 11 Intel Core i7), `Proposed` runs in **`1928.01 ms` median at `1024 px`** (`384.03 ms` at `512 px`, `78.77 ms` at `256 px`), meeting the $\le 5.0\text{ s}$ `NFR-02` target.*

### 4.2 Unpaired `challenging_60` Summary (`N = 60`, `results/uieb_challenging_final/summary.csv`)

On `challenging_60` (no ground-truth references exist), `Proposed` improves mean `UIQM` from `1.719 ± 0.556` (`Raw`) to `2.284 ± 0.483`, `Entropy` from `6.44` to `6.79`, and `Avg. Grad.` from `0.0081` to `0.0153`, trailing `GW + CLAHE` (`UIQM = 2.364`) and `Hist. Eq.` (`UIQM = 2.316`, `Entropy = 7.27`), while `UDCP` scores `UCIQE = 0.588` due to low-light darkening.

### 4.3 Held-Out `test_790` 8-Variant Ablation (`N = 790`, `results/uieb_ablation_final/ablation.csv`)

| Variant | PSNR (dB) | $\Delta$PSNR | SSIM | $\Delta$SSIM | UIQM | $\Delta$UIQM | UCIQE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`proposed`** | **17.87** | **0.00** | **0.808** | **0.000** | **2.844** | **0.000** | **0.363** |
| `abl_no_clahe_branch` | 14.52 | **-3.35** | 0.702 | **-0.106** | 2.664 | **-0.180** | 0.497 |
| `abl_no_redcomp` | 16.85 | **-1.03** | 0.772 | **-0.036** | 2.945 | +0.101 | 0.395 |
| `abl_no_udcp_branch` | 17.08 | **-0.79** | 0.782 | -0.026 | 2.921 | +0.077 | 0.325 |
| `abl_naive_blend` | 17.86 | -0.02 | 0.805 | -0.003 | 2.826 | -0.018 | 0.359 |
| `abl_avg_blend` | 17.84 | -0.04 | 0.810 | +0.002 | 2.820 | -0.024 | 0.374 |
| `abl_no_sharpen` | 17.90 | +0.03 | 0.801 | -0.007 | 2.707 | **-0.137** | 0.346 |
| `abl_no_denoise` | 18.02 | +0.15 | 0.844 | +0.036 | 2.895 | +0.051 | 0.372 |
| `abl_no_grayworld` | 18.15 | +0.28 | 0.807 | -0.001 | 2.798 | -0.046 | 0.425 |

---

## 5. Scientific Conclusions, Caveats & Honest Trade-Offs

1. **PSNR / MSE Leadership vs. Secondary Metric Trade-Offs:** `Proposed` achieves the **best mean `PSNR` (`17.87 dB`)** and **lowest `MSE` (`0.0196`)** across all 790 test pairs (paired Wilcoxon $p \le 8.396 \times 10^{-4}$ vs every baseline; `99.87%` `UIQM` win-rate over `Raw`, $p = 6.0 \times 10^{-131}$). Conversely, unsmoothed single-branch contrast methods (`CLAHE`, `GW + CLAHE`) lead `SSIM` (`0.823`/`0.822`) and `UIQM` (`2.970`) at lower runtime because they skip median smoothing and dual-branch UDCP blending, while `UDCP` artificially inflates `UCIQE` (`0.551`) despite having the worst `PSNR` (`14.17 dB`) and `SSIM` (`0.706`) because under-exposure shrinks $L_n$ in $C_n/\max(L_n, 0.01)$.
2. **Core Architecture Validation:** Removing Branch A drops `PSNR` by `-3.35 dB` and `SSIM` by `-0.106`; removing Red Compensation drops `PSNR` by `-1.03 dB` and `SSIM` by `-0.036`; removing Branch B drops `PSNR` by `-0.79 dB` and `SSIM` by `-0.026`—confirming both fusion branches and pre-balance red reconstruction drive the dominant restoration gains.
3. **Why Skipping Denoise, Gray-World, or Sharpening Raises Raw UIEB PSNR:**
   - `abl_no_denoise` (`+0.15 dB` PSNR, `+0.036` SSIM, `+0.051` UIQM): Clean UIEB photographs rarely contain heavy impulse speckles, whereas $3\times 3$ median filtering slightly smooths textures (`Avg. Grad.: 0.0483 -> 0.0287`), reducing agreement with sharp UIEB references in exchange for marine-snow robustness.
   - `abl_no_grayworld` (`+0.28 dB` PSNR, `-1.025` UICM, `-0.046` UIQM): Gray-World broadens colourfulness variance (`UICM`) yet global channel equalization can shift ambient tint away from volunteer-selected reference hues in monochromatic water scenes.
   - `abl_no_sharpen` (`+0.03 dB` PSNR, `-0.137` UIQM): Mild unsharp masking improves edge crispness (`+0.137` UIQM, `+34%` Avg. Grad.) at the expense of a tiny `0.029 dB` squared-error offset and slight highlight clipping.
4. **UIEB Reference Caveat:** UIEB `reference-890` targets are human-chosen outputs from existing enhancement algorithms rather than true physical water-free ground truth; `PSNR`/`SSIM`/`MSE` therefore measure fidelity to preferred enhanced references.

---

## 6. Package Contents & Reproducibility Commands

- Source package: [`src/uie/`](src/uie/), configuration snapshots [`configs/`](configs/), dataset split manifests [`data/splits/`](data/splits/), test suite [`tests/`](tests/), verification & demo scripts [`scripts/`](scripts/), full project documentation [`docs/`](docs/), all 14 300-dpi publication figures [`results/uieb_test_final/figures/`](results/uieb_test_final/figures/), numeric experiment tables [`results/`](results/), and synthetic showcase outputs [`results/demo_final/`](results/demo_final/).
- Install & verify cleanly inside a Python environment:
  ```bash
  python -m pip install -e . --no-build-isolation --no-deps
  python -m pytest -q
  python scripts/demo.py
  python -m uie --help
  ```

