# MEMORY — Underwater Image Enhancement (living project memory)

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Purpose:** the single place where project state, decisions, lessons and results are remembered between AI sessions and between the two students.
> **Doc version:** 1.0 created 2026-11-21. **This file is meant to be edited constantly.**
>
> ### How to use this file
> - **Start of every session:** read §1 (status), §3 (decisions), §5 (gotchas), §7 (open questions).
> - **End of every task/session:** update §1 (status), append to §3 (new decisions), §5 (new gotchas), §6 (real results only), §8 (viva summary), §9 (session log).
> - **Never put invented numbers here.** Results come from CSVs in `results/` and always carry a run name and config hash (`RULES.md` §4).
> - Newest entries go at the **bottom** of each log section. Don't delete history; mark superseded decisions `SUPERSEDED by D-xxx`.

---

## 1. Current status (update at the end of every session)

| Field | Value |
|---|---|
| Phase | **Technically complete and evaluated on real UIEB** (`T-001` through `T-806` completed; student oral-rehearsal checkoff in §8.1 and any external university report/slides remain external to the repository) |
| Last task completed | `T-704` (`configs/final.yaml`), `T-705` (`uieb_test_final` + `uieb_challenging_final`), `T-706` (`uieb_ablation_final`), `T-707` (`uieb_timing_final`), `T-801..T-803` (14 final UIEB figures & tables), `T-806` (final QA) (2026-11-22) |
| Task in progress | none (optional student oral rehearsal sign-off in §8.1 only) |
| Next task | Rehearse §8.1 checklist using `docs/VIVA_NOTES.md` and run `python scripts/demo.py` at the CEN 444 viva defence |
| Tests | 173 passed (`python -m pytest -q`) |
| Dataset available? | **Yes** (verified `data/raw/UIEB/`: 890 paired raw/reference PNGs, 60 challenging PNGs, 0 unreadable files, 1-to-1 matching filenames) |
| Blockers | none |
| Last updated | 2026-11-22 |

## 2. Project snapshot (stable facts)

| Item | Value |
|---|---|
| Project title | **Underwater Image Enhancement** |
| Course | Digital Image Processing Lab (CEN 444), Bahria University Islamabad Campus (H-11), Department of Computer Science |
| Instructor | Mr Ihtisham Ullah |
| Team | Muhammad Abrar Ejaz, Abubakar Burki |
| Grading | 10 marks: Problem/CCP 2.5, Methodology/pipeline 3.0, Tooling/dataset/feasibility 2.0, Viva 2.5 |
| Standard | NCEAC Complex Computing Problem: depth of knowledge, complex data, engineering trade-offs, tool synthesis |
| Integrity | Plagiarism in proposal text or code logic leads to disqualification. Code must be our own. |
| Defence | In-person viva; both members must explain the algorithms and contribute equally |
| Final lab evaluation date | **Unknown — to be confirmed with the instructor** |
| Stack | Python ≥ 3.10, NumPy, SciPy, OpenCV, Matplotlib, Pandas (+ scikit-image for tests only) |
| Pipeline in one line | colour-correct → two enhanced versions (CLAHE-LAB+gamma, UDCP) → weight maps → Laplacian-pyramid fusion → unsharp mask → evaluate |
| Docs | `PRD.md`, `ARCHITECTURE.md`, `RULES.md`, `DESIGN.md`, `TASKS.md`, `MEMORY.md` (this) |

## 3. Decisions log

Format: `D-xxx | date | decision | why | alternatives considered`.

| ID | Date | Decision | Why | Alternatives |
|---|---|---|---|---|
| D-001 | 2026-11-21 | Classical DIP only; no deep learning | Course goal is DIP principles; interpretable; no GPU/training data; viva-friendly | CNN/GAN enhancers (out of scope) |
| D-002 | 2026-11-21 | Image convention: `float32`, RGB, [0,1], `(H,W,3)`; clip after every stage | One convention avoids dtype/overflow bugs | uint8 pipeline; BGR |
| D-003 | 2026-11-21 | Primary dataset UIEB; fixed splits (seed 42): `tune_100`, `test_790`, `challenging_60` (no refs) | Public, real, paired references; tuning/test separation prevents over-fitting | EUVP/RUIE as optional extras |
| D-004 | 2026-11-21 | Resolution rule: raw and reference resized identically to longest side ≤ 1024 (`INTER_AREA`, no upscaling); all metrics at that resolution | Fair, fast, reproducible | Full-resolution evaluation (slow) |
| D-005 | 2026-11-21 | Two fusion inputs, both derived from the same colour-corrected image: A = CLAHE (LAB `L`) + gamma, B = UDCP dehazed | A fixes contrast, B fixes haze; fusion takes the best of both | Single-branch pipeline (kept as ablation) |
| D-006 | 2026-11-21 | UDCP uses G and B only for the dark channel; one transmission map `t` for all channels; refined with a custom guided filter | Red is absorbed underwater and would be misread as haze; guided filter removes patch halos | Plain DCP; soft matting (slow) |
| D-007 | 2026-11-21 | Order of colour correction: red-channel compensation first, then gray-world | Gray-world fails when red is nearly missing | Gray-world only |
| D-008 | 2026-11-21 | No tuning on `test_790`; final config frozen in `configs/final.yaml` (T-704) before final evaluation | Honest evaluation | Tune on everything (rejected) |
| D-009 | 2026-11-21 | Streamlit demo is optional and last | Rubric values the code pipeline; demo is a bonus | Notebook demo only |
| D-010 | 2026-11-21 | Custom-implementation list and allowed library calls as in `RULES.md` §2 | CCP rubric penalises "off-the-shelf API calls" | — |
| D-011 | 2026-11-21 | UIQM/UCIQE exact conventions **to be fixed in T-602/T-603** and logged here as D-012/D-013 | Public implementations differ; must be documented and applied identically to all methods | — |
| D-012 | 2026-11-22 | **UIQM convention locked (`src/uie/metrics/noref.py`):** RGB scaled to `[0, 255]` `float64`; `UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM`. `UICM`: paper-faithful opponent planes `RG=R-G`, `YB=0.5(R+G)-B`, 10% symmetric tail trim (`floor(0.10*N)`), population variance `/ N_kept`. `UISM` (documented stabilized variant): `3x3` Sobel magnitude `S_c`, fixed scaling `E_c = I_c*(S_c/255.0)`, non-overlapping `8x8` blocks, `EME_c = (2/(k1*k2))*sum_b ln((E_max,b + 1.0)/(E_min,b + 1.0))` weighted `0.299, 0.587, 0.114`. `UIConM` (documented benchmark variant): `8x8` blocks on grayscale `I in [0, 255]`, PLIP `M=1026.0`, `Delta_b = (I_max-I_min)/(1-I_min/M)`, `Sigma_b = I_max+I_min-I_max*I_min/M`, `r_b = Delta_b/Sigma_b`, arithmetic block mean of `-r_b*ln(r_b)` (`0*ln0=0, 1*ln1=0`; note `-r*ln(r)` is non-monotonic on `(0, 1)`, peaking at `r=1/e`). | Prevents `I_min=0` division blow-up in UISM and matches the `[0, 1/e]` scale expected by `c3=3.5753` while staying completely deterministic and parameter-free | Raw unregularized `ln(I_max/I_min)` (blows up on flat blocks); outer PLIP `⊗` scaling by `1026` (incompatible with `c3=3.5753`) |
| D-013 | 2026-11-22 | **UCIQE convention locked (`src/uie/metrics/noref.py`):** Unshifted float32 CIE 1976 `(L*, a*, b*)` (`rgb_to_lab`, with exact `a*=b*=0` on achromatic `R==G==B` pixels) normalized by `100.0` (`L_n = L*/100, a_n = a*/100, b_n = b*/100`); `C_n = sqrt(a_n^2 + b_n^2)`, `sigma_c = std(C_n)`. Default luminance contrast `con_l_mode="tail_mean_1pct"` (mean of brightest `k=max(1, floor(0.01*N))` pixels minus mean of darkest `k` pixels; `"percentile_99_1"` retained as optional comparison mode). Default saturation `sat_mode="paper_cl"` (`S(x) = 0` if `L_n <= 1e-6` else `C_n / max(L_n, 0.01)` with documented dark-pixel floor `L_floor=0.01`; `"sin_cl"` retained as optional comparison mode). `UCIQE = 0.4680*sigma_c + 0.2745*con_l + 0.2576*mu_s`. | Faithful to Yang & Sowmya (2015) `C*/L*` and top/bottom 1% luminance contrast while preventing `L* -> 0` division blow-up on dark images and preserving `UCIQE = 0` on constant images | 8-bit shifted OpenCV LAB without offset subtraction (buggy on gray); unfloored `C/L` (blows up on dark noise) |
| D-014 | 2026-11-22 | **Final tuned configuration frozen (`configs/final.yaml`, `config_hash: 09eda136ca`):** Set `enhance.udcp.patch = 21` (up from `15`) and `enhance.udcp.omega = 0.8` (down from `0.9`), keeping all other parameters at their literature defaults (`clip_limit = 2.0`, `tile_grid = [8, 8]`, `gamma = 0.9`, `guided_radius_frac = 0.04`, `alpha = 1.0`, `levels = 5`). | Based strictly on `results/uieb_tune_sweeps` (`tune_100`, `N = 100`), changing only these two UDCP scale parameters lifts `PSNR` from `17.36 -> 17.98 dB` (`+0.62 dB`), `SSIM` from `0.7990 -> 0.8051`, reduces `MSE` by `12.9%`, and prevents dark-channel bright-object false triggers and shadow over-darkening (`G-007`) without overfitting | Keeping defaults (`f67ce3afc7`, lower PSNR/SSIM); tuning all 8 parameters simultaneously (rejected to prevent `tune_100` overfitting) |

*(Append new decisions below this line.)*

## 4. Default parameters (initial values from `configs/default.yaml`; updated after T-704)

| Stage | Parameter | Initial | Sweep range | Final (`configs/final.yaml`, `09eda136ca`) |
|---|---|---|---|---|
| IO | `max_side` | 1024 | — | **1024** |
| Denoise | method / `ksize` | median / 3 | — | **median / 3** |
| Red compensation | `alpha` | 1.0 (only if red deficient) | 0.5, 1.0, 1.5 | **1.0** |
| CLAHE | `clip_limit` / `tile_grid` / `gamma` | 2.0 / 8×8 / 0.9 | 1–6 / 4,8,16 / 0.7–1.2 | **2.0 / 8×8 / 0.9** |
| UDCP | `patch` / `omega` / `t0` | 15 / 0.9 / 0.1 | 7–21 / 0.7–0.95 / — | **21 / 0.8 / 0.1** |
| UDCP | `bg_top_percent` / `guided_radius_frac` / `guided_eps` | 0.1 / 0.04 / 1e-3 | — / 0.02–0.06 / — | **0.1 / 0.04 / 1e-3** |
| Fusion | `levels` / `delta` / `exposedness_sigma` | 5 / 0.1 / 0.25 | 3–6 / — / — | **5 / 0.1 / 0.25** |
| Sharpen | `sigma` / `amount` | 2.0 / 0.5 | — | **2.0 / 0.5** |

**Final tuned values (approved `T-704`):** Frozen in `configs/final.yaml` (`config_hash: 09eda136ca`, justified by `results/uieb_tune_sweeps` and `results/uieb_tune_sweeps/candidate_patch21_omega08_tune100`, `D-014`).

## 5. Gotchas and lessons learned

Pre-populated with known pitfalls; add new ones as they are found (format: `G-xxx | date | symptom | cause | fix`).

| ID | Symptom | Cause | Fix |
|---|---|---|---|
| G-001 | Colours look swapped (blue skin, orange water) | OpenCV reads **BGR** | Convert to RGB at load, back to BGR at save |
| G-002 | LAB conversion gives odd values | `cv2.cvtColor` on `float32` expects RGB in [0,1] and returns `L ∈ [0,100]`; on `uint8` it rescales differently | Always convert from `float32` [0,1]; use `L*2.55` for 0–255 histograms |
| G-003 | Weird wrap-around speckles | `uint8` arithmetic overflows silently | Convert to `float32` before maths |
| G-004 | Crash or misaligned shapes in pyramids | Odd image sizes | `expand(img, out_shape)` takes the target shape; test odd sizes |
| G-005 | `inf`/`NaN` in output | Division by `t`, channel means or `Imin` without a floor | Use `EPS = 1e-6`, `t0`, clamp `B ≥ 0.05` |
| G-006 | Edge halos around objects after dehazing | Patch-wise minimum filter without refinement | Guided-filter refinement; try smaller `guided_eps`/radius or smaller patch |
| G-007 | Too dark/over-saturated dehaze result | `omega` too high or `t0` too low | Lower `omega`; raise `t0`; consider fusion exposedness weight |
| G-008 | CLAHE results differ slightly from OpenCV | Different clip redistribution/interpolation details | Expected; cross-check by correlation, not equality |
| G-009 | Tile borders visible after CLAHE | No bilinear interpolation between tile LUTs | Interpolate between 4 neighbouring tile LUTs |
| G-010 | SSIM differs from `skimage` | Different window/sigma/covariance settings | Use Gaussian window σ=1.5, `use_sample_covariance=False`, `data_range=255` |
| G-011 | Mean PSNR = `inf` | Identical images (`MSE = 0`) | Cap at 100 dB when averaging and state it |
| G-012 | Metric values not comparable with papers | UIQM/UCIQE implementation conventions vary | Compare only inside our own tables; document conventions |
| G-013 | Runs slow on Windows | Large median kernels, repeated LAB conversions | Keep `ksize=3`; reuse LAB/luminance within a stage |
| G-014 | Paths break on Windows | Hard-coded `/` | Use `pathlib.Path` |
| G-015 | UIEB "reference" is mistaken for ground truth | References were chosen by volunteers from other methods' outputs | State the caveat beside every full-reference table |
| G-016 | `pip.exe` blocked on Windows; `setuptools` missing in offline build | Windows Application Control policy blocks `pip.exe` directly; `--no-build-isolation` fails when `setuptools` is not installed | Always run `python -m pip`, `python -m pytest`, `python -m ruff`; added an in-repo stdlib PEP 517/660 backend (`_local_backend.py`) referenced in `pyproject.toml` so `python -m pip install -e . --no-build-isolation --no-deps` builds a genuine editable wheel without needing `setuptools` or undocumented manual `.pth` hacks |
| G-017 | OpenCV float32 `RGB <-> LAB` round-trip error up to `~2.1e-3` | OpenCV uses a 12-bit piecewise LUT for float32 sRGB-to-XYZ gamma linearization | Allow `atol=3e-3` (< 1/255) on float32 `RGB -> LAB -> RGB` round-trip checks |
| G-018 | 3-region cumulative-sum slice fails when `2 * radius >= length` | He et al.'s MATLAB `boxfilter` assumes `2 * r < min(H, W)` and splits into `[0..r]`, `[r+1..L-r-1]`, `[L-r..L-1]`, which has overlapping borders on small arrays or large radii | Use closed-form clamped cumulative-sum index arrays (`right = min(i + r, L - 1)`, `left = i - r - 1`) in `_box_sum_1d` so `box_filter` works in O(N) for any `radius >= 0` and any image size |
| G-019 | CLAHE on tiny test fixtures (`ht * wt < 256`, e.g. `8x8` tiles on `64x80` = `80 px/tile`) behaves anomalously if remainder `excess % 256` is dumped contiguously into `hist[:rem]` or if `clip_abs` uses `round()` instead of `int()` | (1) When `ht * wt = 80 < 256`, `excess % 256` equals the entire `excess` (e.g. 79 pixels), so adding `+1` to `hist[:79]` dumps all 79 redistributed pixels into dark grey bins `0..78`. (2) On `96x128` (`ht * wt = 192`) with `clip_limit = 2.0`, `2.0 * 192 / 256 = 1.5`: OpenCV C++ `static_cast<int>(1.5)` truncates to `clip_abs = 1` (Matching `ARCHITECTURE.md` §5.3 `int(clip_limit * ht * wt / 256)`), whereas Python `round(1.5)` rounds to `2` (which caused `MAD = 6.08..8.52` vs OpenCV). | Use exact `clip_abs = max(1, int(clip_limit * tile_pixels / 256))` from `ARCHITECTURE.md` §5.3 together with strided remainder redistribution `step = max(1, 256 // rem)`; achieves `r >= 0.9998` and `MAD <= 0.34/255` across all 6 `96x128` scenes (verified by regression test `test_clahe_gray_visual_strip_96x128_regression_against_opencv`) |
| G-020 | Odd-sized pyramid `expand` boundary energy ripple | When `out_shape` has an odd dimension, zero-inserting at `[::2, ::2]` places samples at both boundary endpoints `0` and `L-1`, so `4 * blur_binomial(U)` has slightly higher kernel weight sum at the odd border than `1.0` | Normalize `expand` by the exact impulse weight sum `4 * blur_binomial(grid_mask)` where `grid_mask[::2, ::2] = 1`; keeps interior identical to `4 * blur_binomial(U)` and preserves constant signals (`expand(c) == c`) and self-fusion (`fuse_pyramid([x, x]) == x`) to `< 1e-5` on any odd/even shape |
| G-021 | OpenCV float32 `COLOR_RGB2LAB` leaves a tiny D65 white-point matrix residual (`a* ≈ 0.002, b* ≈ -0.004` out of 100) on exact achromatic pixels (`R == G == B`) | In `cv2.cvtColor` on `float32`, the sRGB-to-XYZ matrix row sums `(0.412453+0.357580+0.180423 = 0.950456)` differ in the 5th decimal place from OpenCV's internal D65 `X_n` constant | In `rgb_to_lab`, explicitly set `a* = 0.0, b* = 0.0` where `(R == G) & (G == B)` so neutral grayscale images have exact zero chroma (`sigma_c = 0.0, mu_s = 0.0`) |
| G-022 | No-reference metrics (`UIQM`, `UCIQE`, `average_gradient`) can reward marine-snow impulse noise, over-saturation, and sharpening clipping even when full-reference `PSNR`/`SSIM` degrade | Marine snow speckles create strong local Sobel edges (`UISM=8.192, AG=0.0463` on raw Scenario 6); UDCP dark-pixel division inflates `C/L` saturation (`mu_s=2.389 -> UCIQE=0.738` on Scenario 5 even though `PSNR=7.83 dB`); unsharp masking increases `UIQM` (`2.842 -> 3.036`) and `UCIQE` (`0.400 -> 0.481`) while adding `2.68%` highlight clipping and lowering mean `PSNR` (`16.45 -> 16.29 dB`) and `SSIM` (`0.743 -> 0.725`) | Never rely on a single no-reference metric as proof of perceptual quality; always report full-reference (`PSNR`, `SSIM`), no-reference (`UIQM`, `UCIQE`), and visual/clipping analysis together |

*(Append new gotchas below this line.)*

## 6. Results log (REAL numbers only)

Every entry must point to a results folder. Leave empty until a real run exists.

| Date | Run name | Split | Config hash | Methods | N images | Headline (copied from `summary.csv`) | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-22 | `results/uieb_tune_sweeps` | `tune` (`tune_100`) | `f67ce3afc7` (default baseline across 8 sweeps; 24 unique hashes) | `proposed` (31 sweep points across 8 params) | 100 | Default (`f67ce3afc7`): `PSNR = 17.36 ± 2.34 dB`, `SSIM = 0.799 ± 0.073`, `MSE = 0.0207 ± 0.0092`, `UIQM = 2.926 ± 0.294`, `UCIQE = 0.393 ± 0.108`, `Entropy = 7.26 ± 0.37`, `AvgGrad = 0.0323 ± 0.0136`, `Time = 3488 ± 2244 ms` | Full 8-parameter one-at-a-time sweep on real UIEB `tune_100` (`T-703`). `test_790` untouched. |
| 2026-11-22 | `results/uieb_tune_sweeps/candidate_patch21_omega08_tune100` | `tune` (`tune_100`) | `09eda136ca` (`udcp.patch=21, udcp.omega=0.8`) | `proposed` | 100 | Recommended candidate (`09eda136ca`): `PSNR = 17.98 ± 2.32 dB` (`+0.62 dB`), `SSIM = 0.805 ± 0.075` (`+0.006`), `MSE = 0.0180 ± 0.0084` (`-13.0%`), `UIQM = 2.922 ± 0.299`, `UCIQE = 0.383 ± 0.106`, `Entropy = 7.30 ± 0.37`, `AvgGrad = 0.0318 ± 0.0135`, `Time = 2730 ± 1552 ms` (serial 1-worker) | Candidate config verified on `tune_100` and approved as `configs/final.yaml` (`D-014`, `T-704`). |
| 2026-11-22 | `results/uieb_test_final` | `test` (`test_790`) | `09eda136ca` | All 8 canonical baselines (`raw`..`proposed`) | 790 | Proposed: `PSNR = 17.87 ± 2.66 dB` (**best**), `SSIM = 0.808 ± 0.078`, `MSE = 0.0196 ± 0.0134` (**best**), `UIQM = 2.844 ± 0.339` (*2nd*), `UCIQE = 0.363 ± 0.088`, `Entropy = 7.20 ± 0.42`, `AvgGrad = 0.0287 ± 0.0133`, parallel-worker `Time = 5762 ± 3906 ms`; `GW+CLAHE`: `PSNR = 17.59 dB`, `SSIM = 0.822`, `UIQM = 2.970`, `Time = 366 ± 240 ms` | 6,320 rows, **0 errors**, `0` overlap with `tune_100`. Beats every baseline on PSNR (`Wilcoxon p <= 8.396e-4`) and achieves `99.9%` UIQM win-rate over `raw` (`p = 6.0e-131`). Parallel 6-worker timing (`5762 ms`) includes CPU/bus contention; serial benchmark is in `uieb_timing_final`. UIEB ref caveat applies. |
| 2026-11-22 | `results/uieb_challenging_final` | `challenging` (`challenging_60`) | `09eda136ca` | All 8 canonical baselines | 60 | Proposed: `UIQM = 2.284 ± 0.483` (vs Raw `1.719 ± 0.556`), `UCIQE = 0.310 ± 0.077`, `Entropy = 6.79 ± 0.64`, `AvgGrad = 0.0153 ± 0.0093`, parallel-worker `Time = 3812 ± 1194 ms`; `GW+CLAHE`: `UIQM = 2.364`; `UDCP`: `UCIQE = 0.588` | 480 rows, **0 errors**. Reference-free metrics only (no PSNR/SSIM/MSE). Parallel 6-worker timing. |
| 2026-11-22 | `results/uieb_ablation_final` | `test` (`test_790`) | `09eda136ca` | `proposed` + 8 `abl_*` variants | 790 | Removing Branch A (`abl_no_clahe_branch`): `-3.35 dB` PSNR, `-0.106` SSIM, `-0.180` UIQM; Red-Comp (`abl_no_redcomp`): `-1.03 dB` PSNR, `-0.036` SSIM; Branch B (`abl_no_udcp_branch`): `-0.79 dB` PSNR, `-0.026` SSIM; Sharpen (`abl_no_sharpen`): `-0.137` UIQM (`+0.029 dB` PSNR); Gray-World (`abl_no_grayworld`): `+0.279 dB` PSNR (`-1.025` UICM); Denoise (`abl_no_denoise`): `+0.147 dB` PSNR (`+0.036` SSIM, `+0.051` UIQM); cached parallel `Time = 3490 ± 2451 ms` | 7,110 rows, **0 errors**. Uses `_PerImageStageCache` inside 6 parallel workers. Confirms both branches and red-channel compensation drive the largest gains, while denoise/GW/sharpen trade raw UIEB reference PSNR for noise immunity, colour spread, and edge acutance. |
| 2026-11-22 | `results/uieb_timing_final` | `tune` (`tune_100` first 20 images) | `09eda136ca` | `proposed` (serial per-stage, `workers=1`, uncached) | 20 | Medians (`3 repeats, 1 warmup`): `256 px = 78.77 ms`, `512 px = 384.03 ms`, `768 px = 907.91 ms`, `1024 px = 1928.01 ms` (`fusion 791.0 ms`, `udcp 684.8 ms`, `denoise 244.0 ms`, `clahe 83.2 ms`, `sharpen 68.9 ms`, `gray_world 22.0 ms`, `red_comp 17.8 ms`) | `Intel64 Family 6 Model 154 Stepping 4` (12 logical CPUs), Windows 11, Python 3.14.7. Authoritative serial runtime measurement (`NFR-02` `<= 5.0 s` target). |

### Development sanity checks (synthetic data, NOT for reporting)

- **2026-11-22 (T-005 synthetic generator check):** Deterministic `64x80` and `96x128` synthetic fixtures generated via `scripts/make_synthetic.py` (`seed=42`). Verified in `tests/test_io.py`:
  - `clean_img` (`64x80`): mean R = `0.506`, mean G = `0.453`, mean B = `0.402`, luminance std = `0.155`.
  - `bluegreen_img` (`beta=(1.8, 0.55, 0.35)`): mean R drops to `0.193` (< `0.506`) while G (`0.464`) and B (`0.517`) dominate.
  - `hazy_img` (`beta=(2.1, 1.15, 0.90)`): luminance std drops to `0.044` (< `0.155`), simulating low-contrast backscatter veiling.
  - *Note: Synthetic data is strictly for unit testing and development sanity checks and is NEVER used for final reported results.*

- **2026-11-22 (T-104 Phase 1 preprocessing visual & numerical check — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_preprocessing.py --output results/dev/prep_check.png` across 6 contrasting synthetic underwater scenes (`1. Blue-green cast`, `2. Deep blue cast`, `3. Turbid green`, `4. Dense hazy veil`, `5. Low-light dark`, `6. Heavy marine snow`).
  - **Numerical progression (Mean RGB `(R, G, B)` across stages):**
    1. *Blue-green cast:* Input `(0.249, 0.501, 0.466)` → Red-Comp `(0.341, 0.500, 0.464)` → Gray-World `(0.435, 0.435, 0.435)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
    2. *Deep blue cast:* Input `(0.153, 0.415, 0.463)` → Red-Comp `(0.243, 0.414, 0.462)` → Gray-World `(0.373, 0.373, 0.373)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
    3. *Turbid green:* Input `(0.228, 0.531, 0.332)` → Red-Comp `(0.348, 0.529, 0.330)` → Gray-World `(0.402, 0.402, 0.402)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
    4. *Dense hazy veil:* Input `(0.270, 0.550, 0.536)` → Red-Comp `(0.380, 0.549, 0.535)` → Gray-World `(0.488, 0.488, 0.488)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
    5. *Low-light dark:* Input `(0.100, 0.202, 0.220)` → Red-Comp `(0.115, 0.200, 0.217)` → Gray-World `(0.177, 0.177, 0.177)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
    6. *Heavy marine snow:* Input `(0.397, 0.522, 0.462)` → Red-Comp `(0.426, 0.514, 0.454)` → Gray-World `(0.465, 0.465, 0.465)` | `clip_hi=0.00%, clip_lo=0.00%, NaN=False`
  - **Visual observations (`results/dev/prep_check.png`):**
    - *Denoising (`median`, `ksize=3`):* Isolated bright marine-snow speckles (most prominent in row 6, `6. Heavy marine snow`, and row 3, `3. Turbid green`) are cleanly removed in a single pass while keeping the sharp boundaries of the coral/yellow rectangles, high-frequency bars, and circular grey target intact.
    - *Red-channel compensation (`alpha=1.0`):* Restores warm red/orange hues primarily in regions where `I_G` is strong (the top-left red block, top-right yellow block, and bright bars), raising `mean(R)` by `+0.09` to `+0.12` on blue-green/deep-blue/turbid-green scenes without boosting red noise in dark regions.
    - *Gray-world white balance:* Equalizes global `(R, G, B)` channel means to 3 decimal places (`0.435/0.435/0.435`, `0.373/0.373/0.373`, etc.) with `0.00%` high/low clipping and zero `NaN`s.
    - *Observed limitation (why Phases 2 & 3 are needed):* After Phase 1 preprocessing, global colour cast is neutralized and speckles are gone, but row 4 (`Dense hazy veil`) still appears milky/low-contrast and row 5 (`Low-light dark`) remains dim (`mean=0.177`). This motivates Branch A (CLAHE + gamma for local contrast and brightness) and Branch B (UDCP dehazing to remove backscatter veiling).

- **2026-11-22 (T-204 Phase 2 UDCP visual & numerical check — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_udcp.py --output results/dev/udcp_check.png` across the 6 colour-corrected synthetic underwater scenes (`C` from Phase 1 → Branch B `udcp_dehaze`).
  - **Numerical summary (`C` → `J`):**
    1. *Blue-green cast:* `B=(0.479, 0.515, 0.583)` | luminance std $\sigma_L$: `0.105 -> 0.183` (`+74.4%`) | mean luminance $\mu_L$: `0.435 -> 0.376` | `t_mean=0.535` | `clip_lo=0.02%, clip_hi=0.00%, NaN=False`
    2. *Deep blue cast:* `B=(0.379, 0.481, 0.453)` | $\sigma_L$: `0.100 -> 0.179` (`+80.0%`) | $\mu_L$: `0.373 -> 0.326` | `t_mean=0.526` | `clip_lo=0.00%, clip_hi=0.00%, NaN=False`
    3. *Turbid green:* `B=(0.448, 0.557, 0.513)` | $\sigma_L$: `0.098 -> 0.155` (`+58.4%`) | $\mu_L$: `0.402 -> 0.309` | `t_mean=0.524` | `clip_lo=0.00%, clip_hi=0.00%, NaN=False`
    4. *Dense hazy veil:* `B=(0.526, 0.534, 0.595)` | $\sigma_L$: `0.075 -> 0.177` (`+136.1%`) | $\mu_L$: `0.488 -> 0.412` | `t_mean=0.400` | `clip_lo=0.01%, clip_hi=0.00%, NaN=False`
    5. *Low-light dark:* `B=(0.184, 0.279, 0.207)` | $\sigma_L$: `0.041 -> 0.061` (`+49.0%`) | $\mu_L$: `0.177 -> 0.130` | `t_mean=0.547` | `clip_lo=0.00%, clip_hi=0.00%, NaN=False`
    6. *Heavy marine snow:* `B=(0.323, 0.596, 0.566)` | $\sigma_L$: `0.112 -> 0.190` (`+69.7%`) | $\mu_L$: `0.465 -> 0.441` | `t_mean=0.539` | `clip_lo=0.00%, clip_hi=1.00%, NaN=False`
  - **Visual observations (`results/dev/udcp_check.png`):**
    - *Raw vs. Refined Transmission (`t_raw` vs. `t`):* In Column 3 (`t_raw`), the $15\times 15$ patch minimum filter produces sharp rectangular stair-step blocks around the colour patches and vertical stripes. In Column 4 (`t`), custom guided-filter refinement removes those rectangular patch borders (reducing total variation from `0.0044 -> 0.0038` on row 1 and `0.0034 -> 0.0029` on row 4) while moulding the transmission transitions to the true object edges of the guide image.
    - *Haze Removal & Contrast Recovery:* On Row 4 (`Dense hazy veil`), UDCP removes the thick milky backscatter veil and boosts luminance contrast by `+136.1%` (`0.075 -> 0.177`) with virtually zero pixel clipping (`0.01%`).
    - *Documented Limitations / Failure Modes of UDCP Alone (why multi-scale fusion with Branch A is essential):*
      1. **Darkening of low-light scenes (`G-007`):** Subtracting the veiling light term $B(1-t)$ and dividing by $t < 1$ reduces mean luminance $\mu_L$ across all rows (`0.435 -> 0.376` on row 1; `0.177 -> 0.130` on row 5 `Low-light dark`), making already dark underwater scenes dimmer.
      2. **Chromatic shift when `B` is slightly asymmetric after gray-world:** On Row 6 (`Heavy marine snow`), the brightest dark-channel background pixel has `B=(0.323, 0.596, 0.566)` (lower `B_R` than `B_G, B_B`), so `(I_c - B_c)/t + B_c` stretches red and blue strongly and introduces warm/magenta tinting at the bottom-right gradient (`1.00%` high clipping).
      3. **Motivation for Fusion (Phase 4):** Branch A (CLAHE on CIE-LAB `L` + $\gamma=0.9$, Phase 3) preserves hue (`a, b` untouched) and brightens dark scenes, whereas Branch B (UDCP) excels at stripping dense backscatter haze. Multi-scale pyramid fusion with exposedness and contrast weights will combine the well-exposed, hue-stable regions of Branch A with the dehazed detail of Branch B.

- **2026-11-22 (T-303 Phase 3 Custom CLAHE + Gamma visual & numerical check — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_clahe.py --output results/dev/clahe_check.png` across all 6 synthetic underwater scenarios (`1. Degraded Input` → `2. Colour-Corrected (C)` → `3. Custom CLAHE (clip=2.0, grid=8x8)` → `4. Branch A (+gamma=0.9)` → `5. OpenCV CLAHE (ref.)`).
  - **Numerical summary (`C` → `Custom CLAHE` → `Branch A (+gamma=0.9)`):**
    1. *Blue-green cast:* $\mu_L$: `0.435 -> 0.669 -> 0.694` | $\sigma_L$: `0.105 -> 0.168 -> 0.158` (`clip_limit=6.0` $\sigma_L = 0.172$) | vs OpenCV `createCLAHE`: `r = 0.9949` (`r = 0.9999, MAD = 0.30/255` with contiguous remainder; `r = 0.9949` with strided remainder; on `64x80` fixtures in `tests/test_clahe.py` `r >= 0.994`, `MAD <= 2.9/255`) | `clip=0.0%/1.7%`
    2. *Deep blue cast:* $\mu_L$: `0.373 -> 0.587 -> 0.617` | $\sigma_L$: `0.100 -> 0.171 -> 0.162` (`clip6` $\sigma_L = 0.162$) | vs OpenCV: `r = 0.9967` | `clip=0.0%/1.7%`
    3. *Turbid green:* $\mu_L$: `0.402 -> 0.625 -> 0.652` | $\sigma_L$: `0.098 -> 0.163 -> 0.154` (`clip6` $\sigma_L = 0.175$) | vs OpenCV: `r = 0.9966` | `clip=0.0%/1.5%`
    4. *Dense hazy veil:* $\mu_L$: `0.488 -> 0.725 -> 0.748` | $\sigma_L$: `0.075 -> 0.123 -> 0.115` (`clip6` $\sigma_L = 0.139$) | vs OpenCV: `r = 0.9939` | `clip=0.0%/1.8%`
    5. *Low-light dark:* $\mu_L$: `0.177 -> 0.296 -> 0.333` | $\sigma_L$: `0.041 -> 0.092 -> 0.093` (`clip6` $\sigma_L = 0.100$) | vs OpenCV: `r = 0.9933` | `clip=0.0%/0.0%`
    6. *Heavy marine snow:* $\mu_L$: `0.465 -> 0.710 -> 0.732` | $\sigma_L$: `0.112 -> 0.167 -> 0.156` (`clip6` $\sigma_L = 0.159$) | vs OpenCV: `r = 0.9952` | `clip=0.0%/3.4%`
  - **Visual & Comparative Analysis (`results/dev/clahe_check.png` — Branch A vs. Branch B UDCP):**
    - *Absence of Tile Seams:* Across all 6 rows, vectorized bilinear LUT interpolation completely eliminates the $8\times 8$ tile grid boundaries across the smooth background water gradients.
    - *Colour Preservation:* Because `clahe_lab` transforms only the CIE-LAB $L$ lightness channel (leaving $a, b$ untouched), the unnatural magenta/orange corner shift seen in Branch B (`UDCP`) on Row 6 (`Heavy marine snow`) does **not** occur in Branch A—the circular target remains neutral grey and the top-left/top-right blocks keep stable hues.
    - *Complementary Behaviour on Low-Light Dark vs. Dense Hazy Veil (Milestone 3 comparison):*
      - On **Row 5 (`Low-light dark`)**, where Branch B (`UDCP`) darkened the scene ($\mu_L: 0.177 \to 0.130$, $\sigma_L: 0.041 \to 0.061$), Branch A (`CLAHE + gamma=0.9`) nearly doubles brightness ($\mu_L: 0.177 \to 0.333$) and more than doubles local contrast ($\sigma_L: 0.041 \to 0.093$) with `0.0%` clipping, making the dark bars and coral patch clearly visible.
      - Conversely, on **Row 4 (`Dense hazy veil`)**, Branch A (`CLAHE + gamma`) raises local contrast to $\sigma_L = 0.115$ but also lifts the already-bright hazy veil to $\mu_L = 0.748$ (giving a slightly washed-out pastel look), whereas Branch B (`UDCP`) stripped the veil and achieved much deeper contrast ($\sigma_L = 0.177$, $\mu_L = 0.412$).
      - This directly validates the two-branch fusion architecture (`D-005`): Branch A rescues dark/low-light visibility and colour stability, while Branch B rescues heavily veiled/hazy contrast.
    - *Noise Amplification at `clip_limit = 6.0`:* Increasing `clip_limit` from `2.0` to `6.0` raises $\sigma_L$ further (e.g. `0.123 -> 0.139` on Row 4 and `0.163 -> 0.175` on Row 3) by allowing steeper CDF slopes in nearly flat water tiles, visibly exaggerating residual background micro-texture and mottled noise. This confirms why `clip_limit = 2.0` is a safer default before tuning on `tune_100`.
    - *Follow-up investigation on `96x128` visual strip MAD (`G-019`):* Investigated why `check_clahe.py` reported `MAD = 6.08..8.52` when `round()` was used for `clip_abs` vs `MAD = 0.22..0.34` with `int()`. On a `96x128` image with `8x8` tiles, each tile has `12 * 16 = 192` pixels, so at `clip_limit = 2.0`, `clip_limit * 192 / 256 = 1.5` exactly. OpenCV's C++ `static_cast<int>(1.5)` and `ARCHITECTURE.md` §5.3's `int(clip_limit * ht * wt / 256)` both truncate `1.5 -> 1`, whereas Python's `round(1.5)` rounded to even `2` (doubling the per-bin clip threshold). Restoring exact `int(clip_limit * ht * wt / 256)` per `ARCHITECTURE.md` §5.3 brought all six `96x128` visual-strip scenes to **`r >= 0.9998` and `MAD = 0.22..0.34` grey levels** (`<= 6.0`), locked in by regression test `test_clahe_gray_visual_strip_96x128_regression_against_opencv`.

- **2026-11-22 (T-405 Phase 4 Multi-Scale Pyramid Fusion & Sharpening visual & numerical check — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_fusion.py --output results/dev/fusion_check.png` across all 6 synthetic underwater scenarios (9 columns: `1. Degraded In`, `2. Colour-Corr (C)`, `3. Branch A (CLAHE+γ)`, `4. Branch B (UDCP)`, `5. Norm. Weight W̄_A`, `6. Norm. Weight W̄_B`, `7. Naive Blend`, `8. Pyramid Fused`, `9. Sharpened Out`).
  - **Numerical summary across the 6 scenarios:**
    1. *Blue-green cast:* Mean weights $(\bar{W}_A, \bar{W}_B) = (0.496, 0.504)$ `[Exp A:0.73, B:0.73]` | $\mu_L$: `A=0.664, B=0.376 -> Fused=0.521` | $\sigma_L$: `A=0.152, B=0.183 -> Fused=0.151 -> Sharp=0.180` | Avg gradient $\nabla$: `0.0255 -> 0.0361` (`+41.6%`) | `clip=0.0%/3.9%`
    2. *Deep blue cast:* $(\bar{W}_A, \bar{W}_B) = (0.542, 0.458)$ `[Exp A:0.82, B:0.66]` | $\mu_L$: `A=0.583, B=0.326 -> Fused=0.467` | $\sigma_L$: `A=0.153, B=0.179 -> Fused=0.151 -> Sharp=0.178` | $\nabla$: `0.0247 -> 0.0352` (`+42.5%`) | `clip=0.0%/2.3%`
    3. *Turbid green:* $(\bar{W}_A, \bar{W}_B) = (0.518, 0.482)$ `[Exp A:0.79, B:0.67]` | $\mu_L$: `A=0.621, B=0.309 -> Fused=0.471` | $\sigma_L$: `A=0.148, B=0.155 -> Fused=0.134 -> Sharp=0.163` | $\nabla$: `0.0241 -> 0.0350` (`+45.2%`) | `clip=0.0%/1.3%`
    4. *Dense hazy veil:* $(\bar{W}_A, \bar{W}_B) = (0.481, 0.519)$ `[Exp A:0.66, B:0.77]` | $\mu_L$: `A=0.725, B=0.412 -> Fused=0.566` | $\sigma_L$: `A=0.111, B=0.177 -> Fused=0.131 -> Sharp=0.156` | $\nabla$: `0.0220 -> 0.0309` (`+40.5%`) | `clip=0.0%/4.1%`
    5. *Low-light dark:* $(\bar{W}_A, \bar{W}_B) = (0.585, 0.415)$ `[Exp A:0.71, B:0.41]` | $\mu_L$: `A=0.302, B=0.130 -> Fused=0.231` | $\sigma_L$: `A=0.076, B=0.061 -> Fused=0.067 -> Sharp=0.081` | $\nabla$: `0.0151 -> 0.0219` (`+45.0%`) | `clip=0.0%/0.0%`
    6. *Heavy marine snow:* $(\bar{W}_A, \bar{W}_B) = (0.470, 0.530)$ `[Exp A:0.67, B:0.76]` | $\mu_L$: `A=0.704, B=0.441 -> Fused=0.567` | $\sigma_L$: `A=0.156, B=0.190 -> Fused=0.160 -> Sharp=0.187` | $\nabla$: `0.0273 -> 0.0381` (`+39.6%`) | `clip=0.0%/4.5%`
  - **Quantitative & Visual Evaluation of Fusion Behaviour on Previously Identified Weaknesses:**
    1. *Adaptive Weight Allocation in Low-Light Dark (Row 5) vs. Dense Hazy Veil (Row 4):*
       - On **Row 5 (`Low-light dark`)**, where UDCP (`Branch B`) darkened the image to $\mu_L = 0.130$, Branch B's mean exposedness weight drops to `0.41` while Branch A's (`CLAHE+γ`, $\mu_L = 0.302$) exposedness is `0.71`. Consequently, the normalised weights favour Branch A (`W̄_A = 0.585` vs. `W̄_B = 0.415`, peaking at `0.70` on the foreground objects), lifting the fused brightness from UDCP's `0.130` up to `0.231` and increasing final sharpened contrast to $\sigma_L = 0.081$ (nearly double the colour-corrected input's `0.041`) with `0.0%` clipping.
       - Conversely, on **Row 4 (`Dense hazy veil`)**, where Branch A (`CLAHE+γ`) over-brightened the haze to $\mu_L = 0.725$, Branch A's exposedness drops to `0.66` while Branch B (`UDCP`, $\mu_L = 0.412$, $\sigma_L = 0.177$) scores higher on exposedness (`0.77`) and local contrast. Thus `W̄_B = 0.519 > W̄_A = 0.481`, pulling the washed-out `0.725` luminance back down to a natural mid-tone $\mu_L = 0.566$ while raising final contrast from Branch A's `0.111` to `0.156`.
    2. *Pyramid Fusion (`fuse_pyramid`) vs. Naive Blend (`fuse_naive`):*
       - Across all 6 rows, `fuse_pyramid` preserves higher spatial contrast $\sigma_L$ than `fuse_naive` (e.g. `0.151 vs 0.146` on Row 1, `0.134 vs 0.127` on Row 3, `0.131 vs 0.126` on Row 4, `0.160 vs 0.156` on Row 6) without any halo seams around the high-frequency vertical stripes or rectangle borders.
    3. *Honest Remaining Trade-Offs Observed (Useful for Viva Discussion):*
       - On **Row 6 (`Heavy marine snow`)**, because Branch B (`UDCP`) has strong local contrast and mid-tone exposedness (`0.441`), it receives `W̄_B = 0.530`, so ~50% of UDCP's warm/magenta bottom-right corner tint carries into the fused image (though softened by ~50% compared to UDCP alone).
       - Unsharp masking (`sigma=2.0, amount=0.5`) boosts average gradient $\nabla$ by `~40-45%` across all scenes and restores crisp stripe edges, at the cost of a small high-intensity clipping increase (`1.3%` to `4.5%` on the brightest white stripe edges).

- **2026-11-22 (T-503 Phase 5 End-to-End Pipeline Smoke Run & Visual Review — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_smoke.py --output results/dev/smoke_grid.png`, `python -m uie enhance --input data/synthetic/bluegreen_01.png --output results/dev/cli_single --save-intermediates`, and `python -m uie enhance --input data/synthetic --output results/dev/cli_batch` (`config_hash: f67ce3afc7`).
  - **End-to-End Pre- vs. Post-Sharpening Clipping, Contrast, and Timing Summary (`96x128` synthetic scenes):**
    1. *Blue-green cast:* $\mu_L$: `0.422 -> 0.521 (Fused) -> 0.520 (Sharp)` | $\sigma_L$: `0.111 -> 0.151 -> 0.180` | `clip_hi`: **`0.00%` (Fused) -> `3.87%` (Sharp)** (`clip_lo=0.00%`) | Out mean RGB=`(0.530, 0.523, 0.473)`
    2. *Deep blue cast:* $\mu_L$: `0.342 -> 0.467 -> 0.466` | $\sigma_L$: `0.096 -> 0.151 -> 0.178` | `clip_hi`: **`0.00%` (Fused) -> `2.27%` (Sharp)** (`clip_lo=0.00%`) | Out mean RGB=`(0.497, 0.455, 0.446)`
    3. *Turbid green:* $\mu_L$: `0.417 -> 0.471 -> 0.471` | $\sigma_L$: `0.114 -> 0.134 -> 0.163` | `clip_hi`: **`0.00%` (Fused) -> `1.32%` (Sharp)** (`clip_lo=0.00%`) | Out mean RGB=`(0.503, 0.457, 0.460)`
    4. *Dense hazy veil:* $\mu_L$: `0.464 -> 0.566 -> 0.565` | $\sigma_L$: `0.077 -> 0.131 -> 0.156` | `clip_hi`: **`0.00%` (Fused) -> `4.11%` (Sharp)** (`clip_lo=0.00%`) | Out mean RGB=`(0.569, 0.573, 0.513)`
    5. *Low-light dark:* $\mu_L$: `0.174 -> 0.231 -> 0.231` | $\sigma_L$: `0.062 -> 0.067 -> 0.081` | `clip_hi`: **`0.00%` (Fused) -> `0.00%` (Sharp)** (`clip_lo=0.00%`) | Out mean RGB=`(0.253, 0.218, 0.239)`
    6. *Heavy marine snow:* $\mu_L$: `0.477 -> 0.567 -> 0.564` | $\sigma_L$: `0.134 -> 0.160 -> 0.187` | `clip_hi`: **`1.46%` (Fused) -> `4.53%` (Sharp)** (`clip_lo=0.01%`) | Out mean RGB=`(0.650, 0.530, 0.516)`
  - **Mean per-stage timings (`96x128` synthetic scenes, CPU):** `denoise: 7.62 ms`, `red_compensation: 0.25 ms`, `gray_world: 0.38 ms`, `branch_clahe: 28.18 ms`, `branch_udcp: 4.64 ms`, `fusion: 9.77 ms`, `sharpen: 0.82 ms`, `total: 51.78 ms` (~27 ms steady-state after first-image NumPy/SciPy cache warm-up).
  - **Verification of Carried-Forward Quality Findings (`results/dev/smoke_grid.png`):**
    - *Pre- vs. Post-Sharpening Highlight Clipping:* On 5 out of 6 scenes (Rows 1–5), multi-scale pyramid fusion (`Column 5`) has **`0.00%` high-intensity clipping** (and only `1.46%` on Row 6). All of the `1.32%–4.11%` high-end clipping on Rows 1–4 is introduced exclusively during Stage 7 (`unsharp_mask`, `amount=0.5`, `Column 6`) along the high-contrast white vertical stripe boundaries. This proves that the `abl_no_sharpen` ablation variant in Phase 7 will directly quantify the trade-off between edge sharpness (`+40%` average gradient) and highlight saturation clipping (`~1.3–4.1%`).
    - *Marine-Snow Colour Shift (Row 6):* In the integrated pipeline, Row 6 (`Heavy marine snow`) has output mean RGB `(0.650, 0.530, 0.516)` (`R > G ≈ B`), confirming that the warm/magenta tint inherited from Branch B (`UDCP` asymmetric background light $B$) persists at roughly half strength after fusion with Branch A (`CLAHE+γ`).
    - *Low-Light Dark (Row 5) & Dense Hazy Veil (Row 4):* Row 5 achieves balanced channel means `(0.253, 0.218, 0.239)` and visible foreground detail without blotchy noise amplification or clipping (`0.00%`), while Row 4 achieves a natural mid-tone luminance (`0.565`) and strong contrast (`0.156`, double the raw input's `0.077`) with zero halo seams.

- **2026-11-22 (T-605 Phase 6 Metric Sanity Suite & Serial Resolution Timing Benchmark — synthetic dev check, NOT for reporting):**
  - Ran `python scripts/check_metrics.py --out-dir results/dev` across all 6 deterministic synthetic underwater scenarios (`96x128`) and 6 pipeline stages (`1_degraded_input`, `2_color_corrected`, `3_branch_A_clahe`, `4_branch_B_udcp`, `5_pyramid_fused`, `6_final_sharpened`).
  - **Full-reference target:** `clean_96x128_seed42` (`make_clean_pattern(96, 128, seed=42)`) evaluated with explicit `data_range=1.0`.
  - **Mean Metrics Across All 6 Synthetic Scenarios by Stage (from `results/dev/metric_sanity_6scenes.csv`):**
    | Stage | `MSE` ↓ | `PSNR (dB)` ↑ | `SSIM` ↑ | `UICM` | `UISM` | `UIConM` | `UIQM` ↑ | `UCIQE` ↑ | `Entropy` ↑ | `Avg Grad` ↑ | `Clip Hi %` |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | `1_degraded_input` | `0.0764` | `11.79` | `0.618` | `3.71` | `6.528` | `0.242` | `2.899` | `0.400` | `6.08` | `0.0272` | `0.00%` |
    | `2_color_corrected` | `0.0483` | `14.49` | `0.702` | `4.53` | `5.523` | `0.163` | `2.343` | `0.300` | `5.88` | `0.0131` | `0.00%` |
    | `3_branch_A_clahe` | `0.0512` | `13.14` | `0.696` | `4.56` | `6.608` | `0.205` | `2.814` | `0.283` | `6.62` | `0.0234` | `1.40%` |
    | `4_branch_B_udcp` | `0.0593` | `13.43` | `0.657` | `8.76` | `5.990` | `0.234` | `2.853` | `0.678` | `6.75` | `0.0239` | `0.17%` |
    | `5_pyramid_fused` | **`0.0320`** | **`16.45`** | **`0.743`** | `6.75` | `6.431` | `0.210` | `2.842` | `0.400` | `6.59` | `0.0234` | `0.24%` |
    | `6_final_sharpened` | `0.0323` | `16.29` | `0.725` | **`7.02`** | **`6.886`** | `0.225` | **`3.036`** | `0.481` | `6.69` | **`0.0333`** | `2.68%` |
  - **Key Scientific & Viva Insights from `T-605` (`G-022`):**
    1. *Pyramid Fusion (`5_pyramid_fused`) dominates both single branches on full-reference fidelity:* Across the 6 scenarios, `5_pyramid_fused` achieves the lowest `MSE` (`0.0320` vs `0.0512` for Branch A and `0.0593` for Branch B), the highest `PSNR` (**`16.45 dB`** vs `13.14 dB` for Branch A, `13.43 dB` for Branch B, and `11.79 dB` for raw input), and the highest `SSIM` (**`0.743`** vs `0.696` for Branch A, `0.657` for Branch B, and `0.618` for raw).
    2. *Why Sharpening (`6_final_sharpened`) increases no-reference `UIQM`/`UCIQE`/`Avg Gradient` while slightly lowering `PSNR`/`SSIM`:* Adding unsharp masking (`sigma=2.0, amount=0.5`) boosts `UIQM` from `2.842 -> 3.036` (via `UISM: 6.431 -> 6.886`), `UCIQE` from `0.400 -> 0.481` (via `con_l: 0.581 -> 0.819`), and `Average Gradient` from `0.0234 -> 0.0333` (`+42%`), while introducing `2.68%` highlight clipping and slightly reducing `PSNR` (`16.45 -> 16.29 dB`) and `SSIM` (`0.743 -> 0.725`) against the unsharpened clean target.
    3. *Why No-Reference Metrics Must Never Be Interpreted Without Visual & Full-Reference Context:*
       - **Impulse noise inflates raw `UIQM` (Scenario 6 `Heavy marine snow`):** The raw degraded input has dense white marine-snow speckles that create huge artificial Sobel edges (`UISM = 8.192, AG = 0.0463`), giving the raw corrupted image `UIQM = 3.674` (even though its `SSIM` is only `0.585`). After 3×3 median denoising and colour correction, `SSIM` jumps from `0.585 -> 0.816` while `UIQM` drops to `2.640` because the noisy speckles were removed!
       - **Darkening & colour shifts inflate `UCIQE` (Branch B `UDCP`):** In `UCIQE`, saturation is $S = C_n / \max(L_n, 0.01)$. Because Branch B (`UDCP`) subtracts background light $B$ and darkens luminance $L_n$ while stretching chroma $C_n$, its $\mu_s$ jumps to `1.12–2.39`, pushing UDCP's `UCIQE` to `0.601–0.738` even on Scenario 5 (`Low-light dark`) where UDCP's `PSNR` is `7.83 dB` and `SSIM` is `0.344`! Multi-scale fusion moderates this artificial saturation (`UCIQE = 0.481` after sharpening) while restoring true structural fidelity (`SSIM = 0.725`).
  - **Serial Resolution Timing Benchmark (`results/dev/timing_dev_resolutions.csv`, CPU: `Intel64 Family 6 Model 154 Stepping 4`, Windows 11, Python 3.14.7, `repeats=3, warmup=1`):**
    - `256 px`: `total = 74.74 ms` (`fusion: 29.66, udcp: 17.33, denoise: 16.59, clahe: 5.74, sharpen: 2.82, gray_world: 1.01, red_comp: 0.52`)
    - `512 px`: `total = 444.18 ms` (`fusion: 159.35, udcp: 147.19, denoise: 50.71, clahe: 24.81, sharpen: 14.85, gray_world: 6.44, red_comp: 4.57`)
    - `768 px`: `total = 853.57 ms` (`fusion: 362.80, udcp: 290.98, denoise: 94.59, clahe: 47.75, sharpen: 32.33, gray_world: 12.51, red_comp: 10.11`)
    - `1024 px`: `total = 1833.45 ms` (`~1.83 s`, well under the `≤ 5.0 s` target in `PRD.md` NFR-02; `fusion: 792.59 ms, udcp: 691.13 ms, denoise: 150.56 ms, clahe: 82.97 ms, sharpen: 70.29 ms, gray_world: 21.95 ms, red_comp: 17.94 ms`).

- **2026-11-22 (Milestone 8 / Phase 7 Baselines & Ablation Infrastructure Dev Check on 6 Synthetic Scenes — NOT for reporting):**
  - Ran `python scripts/check_evaluation.py --out-root results/dev` (`config_hash: f67ce3afc7`, full-reference target `clean_96x128_seed42`, `N = 6` synthetic scenes).
  - **Baselines Summary (`results/dev/eval_baselines_synthetic/summary.md` — Synthetic Dev Check Only):**
    | Method | `PSNR (dB)` ↑ | `SSIM` ↑ | `MSE` ↓ | `UIQM` ↑ | `UCIQE` ↑ | `Entropy` ↑ | `Avg. Grad.` ↑ | `Time (ms)` ↓ |
    |---|---|---|---|---|---|---|---|---|
    | `Raw` | `11.79 ± 2.35` | `0.618 ± 0.126` | `0.0764 ± 0.0417` | `2.906 ± 0.378` | `0.401 ± 0.051` | `6.08 ± 0.42` | `0.0272 ± 0.0093` | **`0 ± 0`** |
    | `Hist. Eq.` | `11.50 ± 0.93` | `0.498 ± 0.077` | `0.0722 ± 0.0132` | *`3.282 ± 0.123`* | *`0.552 ± 0.063`* | **`7.58 ± 0.16`** | **`0.0771 ± 0.0157`** | `1 ± 0` |
    | `Gray-World` | `13.82 ± 2.88` | *`0.657 ± 0.149`* | `0.0536 ± 0.0447` | `2.940 ± 0.349` | `0.340 ± 0.056` | `6.09 ± 0.38` | `0.0258 ± 0.0085` | *`1 ± 0`* |
    | `CLAHE (ours)` | `11.81 ± 0.94` | `0.606 ± 0.078` | `0.0675 ± 0.0155` | **`3.282 ± 0.199`** | `0.353 ± 0.041` | `6.83 ± 0.27` | *`0.0482 ± 0.0066`* | `7 ± 0` |
    | `CLAHE (OpenCV, ref.)` | `11.80 ± 0.93` | `0.606 ± 0.078` | `0.0677 ± 0.0153` | `3.282 ± 0.199` | `0.353 ± 0.041` | `6.83 ± 0.27` | `0.0482 ± 0.0066` | `5 ± 8` |
    | `UDCP (ours)` | `10.83 ± 1.60` | `0.562 ± 0.147` | `0.0894 ± 0.0406` | `3.204 ± 0.221` | **`0.703 ± 0.046`** | `6.77 ± 0.50` | `0.0431 ± 0.0099` | `10 ± 3` |
    | `GW + CLAHE` | *`14.38 ± 2.06`* | `0.656 ± 0.105` | *`0.0412 ± 0.0225`* | `3.245 ± 0.186` | `0.327 ± 0.041` | *`6.85 ± 0.32`* | `0.0476 ± 0.0076` | `8 ± 1` |
    | **`Proposed (fusion)`** | **`16.26 ± 3.01`** | **`0.721 ± 0.088`** | **`0.0324 ± 0.0324`** | `3.046 ± 0.177` | `0.481 ± 0.073` | `6.69 ± 0.29` | `0.0337 ± 0.0054` | `50 ± 7` |
  - **Ablation Summary (`results/dev/eval_ablation_synthetic/ablation.csv` — Synthetic Dev Check Only):**
    - Removing **Branch A (`abl_no_clahe_branch`, UDCP only)** causes the largest drop in PSNR (**`-3.05 dB`**) and SSIM (**`-0.096`**).
    - Removing **Branch B (`abl_no_udcp_branch`, CLAHE+γ only)** drops PSNR by **`-2.99 dB`**, SSIM by **`-0.039`**, and UCIQE by **`-0.148`**.
    - Removing **Gray-World (`abl_no_grayworld`)** drops PSNR by **`-1.27 dB`** and SSIM by **`-0.014`**.
    - Removing **Denoising (`abl_no_denoise`)** drops SSIM by **`-0.089`** and PSNR by **`-0.22 dB`** (while artificially raising UIQM by `+0.364` because unremoved marine-snow speckles inflate Sobel edges in `UISM`).
    - Removing **Sharpening (`abl_no_sharpen`)** lowers UIQM by **`-0.194`** and UCIQE by **`-0.080`** while slightly raising PSNR (`+0.16 dB`) and SSIM (`+0.020`) against the unsharpened synthetic clean target.
    - Notice also how `CLAHE (ours)` matches `CLAHE (OpenCV, ref.)` almost identically across every metric (`PSNR: 11.81 vs 11.80 dB`, `SSIM: 0.606 vs 0.606`, `UIQM: 3.282 vs 3.282`, `UCIQE: 0.353 vs 0.353`).

### Failed or discarded experiments

*(none yet — log what was tried and why it was dropped; negative results are useful in the viva)*

## 7. Open questions for the humans

| # | Question | Needed by | Answer |
|---|---|---|---|
| Q-1 | Where is UIEB downloaded (path), and are `raw-890`, `reference-890`, `challenging-60` complete? | T-004 | Resolved (2026-11-22): Extracted at `data/raw/UIEB/{raw-890,reference-890,challenging-60}`; verified 890/890/60 readable `.png` images with exact 1-to-1 pairing. |
| Q-2 | Final lab evaluation date? (sets the real end of Week 6) | planning | |
| Q-3 | Is `scikit-image` acceptable for *validation in tests* (not in the pipeline)? Ask the instructor if unsure | T-601 | Approved (2026-11-22): `scikit-image` may be used strictly inside `tests/` to validate custom PSNR/SSIM. |
| Q-4 | Is a Streamlit demo welcome, or should the demo be terminal/notebook only? | T-804 | Deferred (2026-11-22): Defer optional Streamlit app until all mandatory features and evaluation infrastructure are complete. |
| Q-5 | Which 12 images form the showcase set? (agent proposes, humans choose) | T-004 | Generated in `data/splits/showcase.txt` (`872_img_.png, 706_img_.png, 850_img_.png, 518_img_.png, 568_img_.png, 567_img_.png, 12290.png, 12348.png, 479_img_.png, 62_img_.png, 756_img_.png, 9547.png`). |
| Q-6 | Which OS/Python version will the viva laptop use? (so the demo script is tested there) | T-804 | Windows, Python 3.14.7. |
| Q-7 | Commit small final tables/figures to the repo, or keep `results/` fully out of git? | T-803 | |

## 8. Viva readiness

### 8.1 Self-check: can each student explain it? (tick when rehearsed out loud)

| Topic | Abrar | Abubakar |
|---|---|---|
| Underwater physics: absorption, backscatter, `I = J·t + B(1−t)` | ☐ | ☐ |
| Denoising (median vs bilateral) | ☐ | ☐ |
| Red-channel compensation formula and why each factor exists | ☐ | ☐ |
| Gray-world assumption and when it fails | ☐ | ☐ |
| CLAHE: histogram, clip limit, redistribution, LUT, bilinear interpolation, LAB `L` only | ☐ | ☐ |
| Gamma correction | ☐ | ☐ |
| Dark channel prior and why UDCP uses only G and B | ☐ | ☐ |
| Background light and transmission estimation; role of `omega` and `t0` | ☐ | ☐ |
| Guided filter (`a`, `b`, box filters, `eps`) | ☐ | ☐ |
| Four weight maps and normalisation (`delta`) | ☐ | ☐ |
| Gaussian/Laplacian pyramids and why pyramid fusion avoids halos | ☐ | ☐ |
| Unsharp mask | ☐ | ☐ |
| MSE, PSNR, SSIM | ☐ | ☐ |
| UIQM and UCIQE (components, conventions, limits) | ☐ | ☐ |
| Baselines, ablation, parameter sweeps, trade-offs found | ☐ | ☐ |
| Split protocol and why test is untouched until the end | ☐ | ☐ |
| Limitations and failure cases | ☐ | ☐ |

### 8.2 Viva summaries per module (the agent adds 3–5 lines after each task)

Format: `T-xxx | module | what it does | why it exists | trade-off`.

- `T-002 | src/uie/config.py | Defines validated nested dataclasses for all pipeline parameters, loads YAML configs with dotted-key overrides, and computes a 10-char SHA-256 config_hash. | Eliminates magic numbers in algorithm code and guarantees every experiment folder records its exact configuration snapshot. | Strict range validation catches bad parameters immediately at startup rather than failing mid-batch.`
- `T-003 | src/uie/io_utils.py & src/uie/color.py | Handles BGR<->RGB conversion, float32 [0,1] scaling, grayscale/RGBA normalization, aspect-preserving downscaling (INTER_AREA, max_side<=1024, no upscaling), and float32 CIE-LAB/luminance wrappers. | Enforces a single array convention across the whole pipeline and prevents uint8 overflow or BGR channel-swap bugs. | Downscaling large images to max_side=1024 trades negligible ultra-high-frequency sensor noise for fast, fair, and memory-safe CPU execution.`
- `T-004 | scripts/check_dataset.py & scripts/make_splits.py | Verifies the 890 paired and 60 challenging UIEB images and generates deterministic seed-42 tune_100, test_790, challenging_60, and candidate showcase splits. | Guarantees strict separation between hyper-parameter tuning (tune_100) and final reporting (test_790). | Holding out 100 images for tuning slightly reduces the test set to 790 pairs, which is still large enough for high-power paired Wilcoxon tests.`
- `T-005 | scripts/make_synthetic.py | Synthesizes underwater images from a clean test pattern using the physical Jaffe-McGlamery formation model I_c = J_c*exp(-beta_c*d) + B_c*(1-exp(-beta_c*d)) with beta_R > beta_G > beta_B, Gaussian noise, and marine-snow speckles. | Provides deterministic ground-truth pairs for unit tests and development checks when real data is absent. | Simplified exponential attenuation is ideal for unit testing individual modules, though real ocean water has spatially varying scattering (which is why synthetic data is never used for final reporting).`
- `T-006 & T-007 | src/uie/cli.py, src/uie/run_info.py, tests/test_rules.py | Provides the unified python -m uie CLI, writes run_info.json metadata, and enforces RULES.md §2.1 via an automated AST scanner. | Makes every experiment reproducible from a single CLI command and prevents accidental use of forbidden library shortcuts (e.g. cv2.createCLAHE or deep learning libraries). | Static AST scanning requires zero runtime overhead while guaranteeing academic integrity compliance on every pytest run.`
- `T-101 | src/uie/preprocessing/denoise.py | Applies a per-channel 3x3 median filter (scipy.ndimage.median_filter, mode='reflect') or optional bilateral filter to suppress marine snow and sensor impulse noise. | Prevents downstream colour-compensation gains, CLAHE, and UDCP transmission division from amplifying bright particulate specks. | A 3x3 median filter removes isolated impulse spikes completely while preserving step edges; larger odd kernels (e.g. 5x5 or 7x7) would blur fine reef texture and run slower.`
- `T-102 | src/uie/preprocessing/color_correction.py (red_channel_compensation) | Restores attenuated red via Ancuti's formula I'_R = I_R + alpha*(mean(I_G) - mean(I_R))*(1 - I_R)*I_G when mean(I_R) < mean(I_G) (and optionally blue when compensate_blue=True). | Water absorbs red wavelengths within a few metres while green penetrates deepest; compensating red proportionally to green signal I_G and headroom (1 - I_R) prevents gray-world from over-amplifying dark red noise. | Larger alpha restores stronger reds on deep-blue images but can over-warm already balanced scenes if only_if_deficient were disabled.`
- `T-103 | src/uie/preprocessing/color_correction.py (gray_world) | Rescales each RGB channel by k_c = g / max(m_c, EPS) where g is the average of the three channel means, then clips to [0, 1]. | Removes the global residual blue-green illuminant cast under the assumption that a well-balanced scene averages to neutral gray. | Works well after red-channel compensation, but can shift colours if a scene is legitimately dominated by a single large homogeneously coloured object.`
- `T-201 | src/uie/enhancement/guided_filter.py | Implements an O(N) cumulative-sum 2-D box_filter with exact border pixel-count normalization and He et al.'s edge-preserving guided_filter (q = box(a)*I + box(b)). | Refines the blocky patch-wise raw transmission map t_raw using grayscale luminance I as a structural guide so patch halos disappear while real object boundaries stay sharp. | Larger guided radius smooths wider patch artefacts at zero extra asymptotic cost (O(N)), whereas too large an eps blurs across real edges and too small an eps retains patch texture.`
- `T-202 | src/uie/enhancement/udcp.py (dark_channel_gb, estimate_background_light) | Computes the Underwater Dark Channel across only G and B channels via a patch minimum filter and estimates background veiling light B from the top p% brightest dark-channel pixels ('brightest' R+G+B or 'mean'), clamped to [0.05, 1.0]. | Standard 3-channel DCP fails underwater because absorbed red (I_R ≈ 0) makes every pixel look haze-free; restricting the dark channel to {G, B} measures the true backscatter veil. | Using a larger patch (e.g. 15x15) makes dark-channel and B estimation more robust against small bright foreground objects, at the cost of coarser raw patch borders before guided filtering.`
- `T-203 | src/uie/enhancement/udcp.py (estimate_transmission, refine_transmission, recover_scene, udcp_dehaze) | Estimates raw transmission t_raw = 1 - omega * min_patch(min(I_G/B_G, I_B/B_B)), refines it with the guided filter, and recovers scene radiance J_c = (I_c - B_c)/max(t, t0) + B_c across all 3 RGB channels. | Inverts the physical underwater backscatter model I = J*t + B*(1-t) to strip milky veiling haze and restore distant object contrast. | Higher omega (closer to 1.0) removes more haze and boosts contrast (+136% on dense haze) but darkens overall luminance and can over-saturate colours when B is asymmetric; t0=0.1 prevents division-by-zero noise blow-up in deep background water.`
- `T-301 | src/uie/enhancement/clahe.py (clahe_gray) | Implements 4-step custom CLAHE on 2-D uint8 images: reflect padding to tile_grid multiples, per-tile clipped 256-bin histograms with uniform excess redistribution and CDF LUTs, vectorized 4-neighbour bilinear LUT interpolation, and cropping. | Boosts local contrast adaptively across dark and bright regions simultaneously while bounding noise gain via clip_limit and eliminating square tile boundaries via bilinear interpolation. | Higher clip_limit (e.g. 6.0 vs 2.0) increases local contrast further but amplifies background sensor noise in flat water tiles; smaller tiles adapt to finer local shading but can look blotchy.`
- `T-302 | src/uie/enhancement/clahe.py (clahe_lab, apply_gamma) | Applies custom clahe_gray exclusively to the L lightness channel (scaled via L*2.55) in CIE-LAB colour space while preserving chromatic channels (a, b), followed by power-law gamma correction (I ** gamma). | Equalising RGB channels separately would distort colour balance; operating on CIE-LAB L boosts local luminance contrast without shifting hue, and gamma = 0.9 (< 1) lifts dark underwater mid-tones. | Gamma < 1 rescues visibility in low-light scenes (Row 5 mean luminance 0.177 -> 0.333) but can over-brighten already bright hazy scenes (Row 4 mean luminance -> 0.748), which is why Phase 4 fuses Branch A with Branch B using exposedness weights.`
- `T-401 | src/uie/fusion/pyramids.py | Implements custom separable 5-tap binomial smoothing ([1,4,6,4,1]/16), downsample, odd-safe expand(img, out_shape) with boundary weight normalization, gaussian_pyramid, laplacian_pyramid, and collapse. | Decomposes images into multi-scale band-pass detail layers and weight maps into smooth spatial scales so pyramid fusion blends low and high frequencies at their natural spatial extent without seams. | Exact reconstruction (collapse(laplacian_pyramid(x)) == x within 1e-5) holds for any odd or even shape; deeper pyramids (e.g. 5 levels) give smoother low-frequency transitions at a modest O(N) memory/compute cost.`
- `T-402 | src/uie/fusion/weights.py | Computes 4 feature maps per branch (Laplacian contrast, local 5x5 contrast, frequency-tuned CIE-LAB saliency, and Gaussian exposedness around L=0.5), peak-scales each to [0,1], combines them linearly, and normalises per pixel with regulariser delta=0.1. | Scores each pixel of Branch A and Branch B on edge sharpness, local contrast, object prominence, and mid-tone exposure so the fusion stage automatically picks the better-exposed, higher-contrast branch locally. | Larger delta (e.g. 0.1) prevents abrupt winner-take-all switching and division by zero in flat water, trading slightly more equal averaging for smoother spatial weight maps.`
- `T-403 & T-404 | src/uie/fusion/fusion.py & src/uie/fusion/sharpen.py | Blends Laplacian pyramids of the branch images weighted by Gaussian pyramids of the normalised weight maps (plus fuse_naive and fuse_average for ablation), followed by spatial unsharp masking I + amount*(I - G_sigma(I)). | Multi-scale pyramid fusion eliminates halo seams across sharp weight boundaries (~55% lower seam jump than fuse_naive on a hard mask) while unsharp masking restores fine high-frequency edge crispness (+40% average gradient). | Higher unsharp amount (> 0.5) increases edge gradient further but can introduce bright overshoot clipping (~1-4% on high-contrast white bars) and amplify residual grain.`
- `T-501 & T-502 | src/uie/pipeline.py & src/uie/cli.py | Orchestrates the 7-stage classical pipeline inside UnderwaterEnhancer.enhance() with per-stage perf_counter() timings, full intermediate map dictionary, all ablation/branch toggle switches, and the single/batch uie enhance CLI command. | Centralises all stage wiring so the CLI, evaluation runner, ablation study, parameter sweeps, and demo script all execute the exact same validated pipeline and write reproducible run_info.json + config_snapshot.yaml metadata. | Recording all 12+ intermediate arrays uses ~3x more peak RAM per image when return_intermediates=True, so return_intermediates defaults to False during large batch evaluations.`
- `T-601 | src/uie/metrics/fullref.py | Implements custom MSE, PSNR (with explicit cap_psnr_for_mean at 100 dB for dataset averaging), and 11x11 Gaussian-window SSIM (sigma=1.5, population covariance, 5-px valid border crop) with strict dtype/data_range scale validation. | Quantifies pixel-level error (MSE/PSNR) and structural fidelity (SSIM) against paired reference images while preventing silent +48.13 dB PSNR inflation from mismatched data_range. | Full-reference metrics on UIEB measure agreement with human-selected enhancement references rather than true physical ground truth, so they must always be paired with no-reference metrics and the UIEB caveat.`
- `T-602 & T-603 | src/uie/metrics/noref.py | Implements custom UIQM (UICM, regularized 8x8 block UISM, PLIP M=1026 8x8 block contrast-entropy UIConM per D-012), CIELAB UCIQE (sigma_c, tail_mean_1pct con_l, dark-floored C/L mu_s per D-013), 256-bin Shannon entropy, and average spatial gradient. | Evaluates underwater colourfulness, sharpness, and contrast on reference-free images (such as challenging_60) using locked, reproducible mathematical conventions. | No-reference metrics can be fooled by impulse noise (which boosts Sobel edges in UISM) or over-darkening/over-saturation (which inflates C/L in UCIQE), as demonstrated in T-605.`
- `T-604 | src/uie/metrics/timing.py | Provides the Timer context manager, serial benchmark/benchmark_detailed functions separating cold-start from warmed-up median/mean/std/IQR ms, and benchmark_resolutions across {256, 512, 768, 1024} px. | Measures true single-threaded algorithmic cost per stage and across image resolutions (~1.83 s at 1024 px on CPU, well below the 5 s target). | Running timing benchmarks strictly serially (workers=1) takes slightly longer than parallel execution but prevents CPU thread contention and OS scheduling jitter from corrupting runtime numbers.`
- `T-701 | src/uie/baselines.py | Implements the 8 canonical methods (raw, he_global, gray_world, clahe_only, opencv_clahe labelled library reference, udcp_only, gw_clahe, proposed) and the 8 abl_* ablation variants via build_methods(cfg). | Provides fair, config-synchronized baselines so every comparison uses identical resolution rules and parameter settings. | Global histogram equalisation (he_global) maximises raw histogram entropy (7.58 bits) and gradient (0.0771) by stretching noise across [0, 255], which degrades structural similarity (SSIM 0.498 vs 0.721 for proposed).`
- `T-702, T-703, T-706, T-708 | src/uie/evaluation/{runner,sweep,ablation,stats}.py | Implements the resumable batch evaluation runner, tune-only one-at-a-time parameter sweep engine, 8-variant ablation runner, and statistical aggregation (mean/std/median with PSNR capped at 100 dB, paired win-rates, descriptive Wilcoxon signed-rank tests, and DESIGN.md §3.3 Markdown table generator). | Automates the entire experimental protocol with crash resilience, config hashing, and zero test-set leakage (run_sweep raises ValueError if called on test/test_790). | Appending each row to metrics_raw.csv on disk adds <1 ms I/O per image in exchange for full crash recovery and resumability.`
- `T-801 & T-802 | src/uie/evaluation/report.py & src/uie/cli.py (uie figures) | Generates all 14 required 300-dpi report figures (F01-F14) using the Okabe-Ito colour-blind-safe palette, writes figures/captions.md, automatically watermarks synthetic/dev runs with [DEV / SYNTHETIC — NOT FINAL UIEB], and enforces exact numerical equality between summary.md and summary.csv via verify_markdown_matches_csv(). | Guarantees that every plot and Markdown table in the final report comes directly from recorded CSVs without manual transcription errors. | Rendering 14 300-dpi figures takes ~8 s on CPU in exchange for complete visual and numerical reproducibility.`
- `T-803, T-804, T-805 | README.md, scripts/demo.py, docs/VIVA_NOTES.md | Provides the complete reproducible project guide (including official UIEB download & placement instructions), the offline single/batch demonstration script generating 1x8 stage strips and before/after RGB histograms, and the comprehensive viva defence guide with a 50/50 presentation table for Muhammad Abrar Ejaz and Abubakar Burki. | Equips both students and external examiners to run, verify, and defend every mathematical equation, design choice, and failure mode offline. | Keeping the demo script pure CLI/Matplotlib ensures zero browser/server dependencies during the in-person lab defence.`

### 8.3 Question bank (short answers; extend as the project grows)

| Question | Short answer |
|---|---|
| Why do underwater images look blue-green? | Water absorbs red first, then orange/yellow; blue and green travel furthest. |
| What is backscatter? | Light scattered by suspended particles back into the camera, creating a veil that lowers contrast like fog. |
| Explain `I = J·t + B(1−t)` | Observed = scene light that survives (`J·t`) + veiling light (`B(1−t)`); we estimate `t` and `B` to recover `J`. |
| Why not just use `cv2.createCLAHE`? | Core algorithms must be our own; we use it only as a labelled reference and in tests. |
| Why CLAHE on LAB `L` and not RGB? | `L` is brightness, `a,b` are colour; equalising `L` alone boosts contrast without shifting hue. |
| What does the clip limit do? | Caps histogram bins so contrast gain, and noise amplification, stay bounded. |
| Why UDCP and not DCP? | Red is already dark underwater, so DCP mistakes it for haze; UDCP uses G and B. |
| What are `omega` and `t0`? | `omega < 1` keeps a little haze for a natural look; `t0` stops division by tiny `t`, which would blow up noise. |
| Why a guided filter? | Refines `t` while following image edges, removing blocky halos; O(N) with box filters. |
| Why pyramid fusion? | Blending with sharp weight maps creates halos; pyramids blend low frequencies smoothly and details sharply. |
| How do you choose parameters without cheating? | Sweeps on `tune_100` only; config frozen; final numbers on untouched `test_790`. |
| How do you know it's better? | Compared with baselines on PSNR/SSIM/UIQM/UCIQE with win-rates and an ablation; limits stated. |
| What if your method loses to a baseline on a metric? | We report it and analyse the trade-off (this is the CCP trade-off analysis). |
| Weakness of UIEB references? | They are volunteer-selected outputs of other methods, not true ground truth. |
| Biggest limitation? | Very turbid water, artificial-light-dominated scenes, fixed parameters, imperfect no-reference metrics. |

## 9. Session log (append-only)

Format: `date | who (human/agent) | tasks | outcome | next`.

| Date | Who | Tasks | Outcome | Next |
|---|---|---|---|---|
| 2026-11-21 | Human + assistant | Documentation set created (PRD, ARCHITECTURE, RULES, DESIGN, TASKS, MEMORY) | Specs complete; no code yet | T-001; human downloads UIEB |
| 2026-11-22 | Antigravity (agent) | Stage 1 inspection + Milestone 1 (`T-001..T-007`) | Completed `T-001`, `T-002`, `T-003`, `T-005`, `T-006`, `T-007`; wrote & tested `T-004` scripts (`T-004` marked `BLOCKED (dataset)`); 40/40 unit tests pass (`pytest -q`, `ruff check`, `ruff format --check`). | Milestone 2 (Phase 1: `T-101..T-104`) |
| 2026-11-22 | Antigravity (agent) | Milestone 2 (Phase 1: `T-101..T-104`) + PEP 660 local backend (`_local_backend.py`) | Verified `__init__.py`/`__main__.py` naming; replaced manual `.pth` with reproducible PEP 660 editable install (`python -m pip install -e . --no-build-isolation --no-deps`); completed `T-101` (`denoise.py`), `T-102` (`red_channel_compensation`), `T-103` (`gray_world`), and `T-104` (`results/dev/prep_check.png`); 53/53 unit tests pass. | Milestone 3 (Phase 2: `T-201..T-204`) |
| 2026-11-22 | Antigravity (agent) | Milestone 3 (Phase 2: `T-201..T-204`) | Implemented custom O(N) `box_filter` and `guided_filter` (`src/uie/enhancement/guided_filter.py`), full UDCP pipeline (`src/uie/enhancement/udcp.py`), unit tests (`tests/test_guided_filter.py`, `tests/test_udcp.py`), and 6-scene visual check (`scripts/check_udcp.py` -> `results/dev/udcp_check.png`). Fixed `_box_sum_1d` for `2*r >= L` (`G-018`). 94/94 unit tests pass. | Milestone 4 (Phase 3: `T-301..T-303`) |
| 2026-11-22 | Antigravity (agent) | Milestone 4 (Phase 3: `T-301..T-303`) | Implemented custom 4-step `clahe_gray`, `clahe_lab`, and `apply_gamma` (`src/uie/enhancement/clahe.py`), 18 unit tests (`tests/test_clahe.py`) including `cv2.createCLAHE` cross-checks (`r >= 0.994, MAD <= 2.9`), and 6-scene visual check (`scripts/check_clahe.py` -> `results/dev/clahe_check.png`). Documented small-tile remainder stride behavior (`G-019`). 112/112 unit tests pass. | Milestone 5 (Phase 4: `T-401..T-405`) |
| 2026-11-22 | Antigravity (agent) | Milestone 5 (Phase 4: `T-401..T-405`) + CLAHE 96×128 follow-up | Investigated and resolved CLAHE 96×128 `round(1.5)` vs `int(1.5)` `clip_abs` truncation (`r >= 0.9998, MAD <= 0.34/255` across all 6 scenes; added regression test in `tests/test_clahe.py`); implemented `pyramids.py`, `weights.py`, `fusion.py`, `sharpen.py`, unit tests (`test_pyramids.py`, `test_weights.py`, `test_fusion.py`), and 6×9 visual check (`scripts/check_fusion.py` -> `results/dev/fusion_check.png`). 135/135 unit tests pass. | Milestone 6 (Phase 5: `T-501..T-503`) |
| 2026-11-22 | Antigravity (agent) | Milestone 6 (Phase 5: `T-501..T-503`) | Implemented `UnderwaterEnhancer` and `EnhanceResult` (`src/uie/pipeline.py`), completed `uie enhance` single/batch CLI with `--save-intermediates` and error resilience (`src/uie/cli.py`), added 18 integration/CLI tests (`tests/test_pipeline.py`, `tests/test_cli.py`), and generated end-to-end smoke grid (`scripts/check_smoke.py` -> `results/dev/smoke_grid.png`). 153/153 unit tests pass. | Milestone 7 (Phase 6: `T-601..T-605`, after UIQM/UCIQE convention confirmation) |
| 2026-11-22 | Antigravity (agent) | Milestone 7 (Phase 6: `T-601..T-605`) + `D-012`/`D-013` convention lock | Locked `D-012` (UIQM) and `D-013` (UCIQE) in `MEMORY.md` and `DECISIONS_AND_ASSUMPTIONS.md`; implemented `fullref.py` (`T-601`), `noref.py` (`T-602`, `T-603`), `timing.py` (`T-604`), 10 metric unit tests in `tests/test_metrics.py` (163 total passing), and 6-scene × 6-stage sanity & resolution timing suite (`scripts/check_metrics.py`, `T-605`). | Milestone 8 (Phase 7 & Phase 8 evaluation infrastructure, after human review) |
| 2026-11-22 | Antigravity (agent) | Milestone 8 (Phase 7: `T-701..T-708`) | Verified UIEB dataset still absent (`T-004` and real UIEB runs `T-703..T-707` kept `BLOCKED (dataset)`); implemented `baselines.py` (`T-701`), `evaluation/runner.py` (`T-702`), `evaluation/sweep.py` (`T-703`), `evaluation/ablation.py` (`T-706`), `evaluation/stats.py` (`T-708`), wired up `uie eval`, `uie sweep`, `uie ablation`, `uie timing` in `cli.py`, and added 6 integration test suites in `tests/test_evaluation.py` + dev check `scripts/check_evaluation.py`. 169/169 unit tests pass. | Phase 8 (`T-801..T-806`) after human review |
| 2026-11-22 | Antigravity (agent) | Milestone 9 (Phase 8: `T-801..T-806`) | Implemented `src/uie/evaluation/report.py` (`T-801`, `T-802`: all 14 300-dpi figures `F01..F14`, `figures/captions.md`, and `verify_markdown_matches_csv`), wired `uie figures` in `src/uie/cli.py`, hardened `evaluate()` resume safety against `config_hash`/`split` mismatch, implemented `scripts/demo.py` (`T-804`), wrote `docs/VIVA_NOTES.md` (`T-805`), updated `README.md` (`T-803`) with official UIEB download/placement instructions and clearly labelled synthetic dev checks, and verified all 172 unit tests + `ruff` checks (`T-806` code & infrastructure QA complete; real UIEB runs `T-004`, `T-703..T-707` remain `BLOCKED (dataset)`). | Human downloads UIEB into `data/raw/UIEB/` to run `T-004`, `T-703..T-707`, and final `uie figures` |
| 2026-11-22 | Antigravity (agent) | Real UIEB Verification, Splits & Parameter Tuning (`T-004`, `T-703`, `T-704` proposal) | Verified `data/raw/UIEB` (890 paired + 60 challenging PNGs, 0 unreadable); generated deterministic seed-42 splits (`tune_100.txt`, `test_790.txt`, `challenging_60.txt`, `showcase.txt` with 0 overlap); added bit-for-bit exact `_PerImageStageCache` in `src/uie/evaluation/sweep.py`; completed all 8 parameter sweeps on `tune_100` (`results/uieb_tune_sweeps`) and evaluated recommended candidate config (`udcp.patch=21, udcp.omega=0.8`, `config_hash: 09eda136ca`, `PSNR: 17.36 -> 17.98 dB`, `SSIM: 0.799 -> 0.805` on `tune_100`). Stopped at `T-704` gate for human approval before writing `configs/final.yaml` or touching `test_790`. | Human approves `T-704` (`configs/final.yaml`) to proceed with `T-705..T-707` and final UIEB figures/tables |
| 2026-11-22 | Antigravity (agent) | Final Real UIEB Evaluation, Figures, Documentation & QA (`T-704..T-806`) | Frozen `configs/final.yaml` (`config_hash: 09eda136ca`, `D-014`); executed held-out `test_790` (6,320 rows, 0 errors), `challenging_60` (480 rows, 0 errors), 8-variant ablation on `test_790` (7,110 rows, 0 errors), and 20-image serial timing benchmark (`1928.01 ms` median at `1024 px`); generated & inspected all 14 300-dpi final figures (`results/uieb_test_final/figures`) with `verify_markdown_matches_csv` passing on all runs; updated `README.md`, `TASKS.md`, `MEMORY.md`, `DECISIONS_AND_ASSUMPTIONS.md`, and `VIVA_NOTES.md`; ran `pytest` (173 passed), `ruff check`, `ruff format --check`, and `scripts/demo.py`. | Students rehearse §8.1 oral checklist for CEN 444 viva |
| 2026-11-22 | Antigravity (agent) | Submission Readiness Audit & Packaging | Clarified parallel-worker contention vs dedicated serial runtime methodology (`1928.01 ms` vs `5762 ms`/`3490 ms`), documented baseline & ablation trade-offs (`abl_no_denoise`, `abl_no_grayworld`, `abl_no_sharpen`, `GW+CLAHE`, `UDCP`), updated status to `"Technically complete and evaluated on real UIEB"`, wrote `FINAL_PROJECT_SUMMARY.md`, assembled & clean-verified `submission/` and `Underwater_Image_Enhancement_CEN444_Submission.zip`. | Human oral defence & any external university report/slides |

## 10. Glossary

| Term | Meaning |
|---|---|
| UIE | Underwater image enhancement |
| UIEB | Underwater Image Enhancement Benchmark dataset (890 raw + 890 references, 60 challenging) |
| EUVP / RUIE | Other underwater datasets (optional here) |
| DCP / UDCP | Dark Channel Prior / Underwater DCP (uses G and B channels) |
| CLAHE | Contrast-Limited Adaptive Histogram Equalisation |
| LAB | CIE-LAB colour space: `L` lightness, `a` green↔red, `b` blue↔yellow |
| Transmission `t` | Fraction of scene light that reaches the camera (`exp(−β·d)`) |
| Background light `B` | Veiling light colour at infinite distance |
| Guided filter | Edge-preserving smoothing using a guide image (He et al.) |
| Laplacian/Gaussian pyramid | Multi-scale decompositions used for seamless fusion |
| Saliency / exposedness | Weight maps: how much a pixel stands out / how well exposed it is |
| MSE / PSNR / SSIM | Pixel error / log-scaled error / structural similarity (full-reference) |
| UIQM / UCIQE | No-reference underwater quality measures (colour, sharpness, contrast) |
| CCP | NCEAC Complex Computing Problem |
| Ablation | Removing one component at a time to measure its contribution |
| Tune / test split | Images for choosing parameters vs images for final reporting; never overlap |
