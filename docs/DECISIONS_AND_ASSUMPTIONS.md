# DECISIONS AND ASSUMPTIONS — Underwater Image Enhancement

> **Purpose:** Keep proposal commitments, implementation choices, and unresolved items distinguishable.
> **Status:** Review with the project team and instructor before treating open items as approved.
> **Rule:** Do not silently convert an assumption into a fact or change a technical contract without logging a decision in `MEMORY.md`.

## 1. Source hierarchy

Use the following order when documents appear to disagree:

1. The approved course proposal and instructor instructions govern academic scope and grading commitments.
2. `PRD.md` defines the product requirements and measurable outcomes.
3. `RULES.md` defines non-negotiable agent, academic-integrity, and implementation constraints.
4. `ARCHITECTURE.md` defines module boundaries, function contracts, data conventions, and defaults.
5. `DESIGN.md` defines CLI/API presentation, figures, tables, and demo behavior.
6. `TASKS.md` defines execution order and acceptance checks.
7. `MEMORY.md` records the current state and approved decisions.

The original ChatGPT handoff README supplied useful operational guidance: inspect an existing repository before modifying it, preserve existing work, map the plan to task IDs, identify ambiguities, and obtain human approval before broad implementation. Those instructions are incorporated here and in the package README.

## 2. Confirm before final academic submission

| Item | Current specification | Required confirmation |
|---|---|---|
| Course/institution metadata | CEN 444, Bahria University Islamabad Campus | Verify exact course title, department, campus, and current instructor details against the official course brief |
| Team metadata | Muhammad Abrar Ejaz and Abubakar Burki | Confirm spelling, team membership, and assigned roles |
| Rubric and CCP framing | PRD describes a 10-mark rubric and four CCP attributes | Verify the rubric wording and marks against the instructor's latest document |
| UIEB dataset counts | 890 paired raw/reference images plus 60 challenging images | Verify the downloaded release, filenames, counts, and license/usage terms locally |
| Split protocol | Seed 42; 100 tune / 790 test / 60 challenging | Treat as the current experiment protocol, but obtain team/instructor approval before generating final splits |
| Six-week schedule | Week-based plan in PRD/TASKS | Rebase dates to the actual proposal approval and final evaluation dates |
| Optional datasets | EUVP and RUIE are secondary/optional | Do not let optional datasets delay all Must requirements |
| Runtime target | Approximately 5 seconds per 1024-pixel image on a modern laptop | A target only; record machine details and report measured timings |
| Streamlit | Optional stretch deliverable | Do not begin until all required pipeline, evaluation, and documentation tasks are complete |

## 3. Technical choices that must remain explicit

### 3.1 Classical DIP scope

The project is classical image processing only. Do not introduce CNNs, GANs, transformers, pretrained models, GPU dependencies, cloud inference, or network calls at runtime.

### 3.2 Custom implementations

Core algorithmic logic is to be implemented by the project team using NumPy/SciPy. Library primitives are allowed only where `RULES.md` explicitly permits them. OpenCV CLAHE may be used as a labelled comparison/reference implementation, not as the submitted custom CLAHE implementation.

### 3.3 UIEB references are not pristine ground truth

The UIEB reference images are human-selected enhancement references, not physically verified clean ground truth. Reports must describe full-reference metrics as agreement with the selected UIEB references, not proof of physical scene restoration.

### 3.4 Metric conventions

UIQM and UCIQE have implementation variants across papers and codebases. The project must choose and document exact conventions (including scaling, colour space, block size, trimming, logarithm base, and constants), apply the same implementation to all methods, and avoid claiming direct comparability with external papers unless conventions match.

### 3.5 No fabricated outcomes

All final numbers, figures, claims, and conclusions must be generated from recorded experiment outputs. Synthetic images may support unit tests and development sanity checks only; they must never be mixed into final UIEB evaluation results.

## 4. Potential ambiguity / review log

| ID | Topic | Current handling | Status |
|---|---|---|---|
| D-01 | Academic metadata and rubric provenance | Use values in PRD provisionally | Confirm |
| D-02 | Dataset release and file naming | Verified `data/raw/UIEB/{raw-890,reference-890,challenging-60}`: 890/890/60 readable `.png` images with exact 1-to-1 pairing | Approved & Verified (2026-11-22) |
| D-03 | UIQM/UCIQE mathematical conventions | Locked in `D-012` (UIQM) and `D-013` (UCIQE) after human review (2026-11-22); see §6 below and `MEMORY.md` §3 | Approved & Recorded (2026-11-22) |
| D-04 | Whether optional bilateral denoising is implemented | Median is required; bilateral remains optional/conditional | Deferred |
| D-05 | Whether optional Streamlit app is delivered | Only after all Must tasks pass | Deferred |
| D-06 | Final tuned parameters | Locked in `D-014` (`configs/final.yaml`, `config_hash: 09eda136ca`) from `tune_100` sweeps after explicit human approval (2026-11-22) | Approved & Frozen (2026-11-22) |
| D-07 | Final showcase images | Deterministic 12-image `data/splits/showcase.txt` generated from `test_790` | Approved & Generated (2026-11-22) |

## 5. Decision record template

Append approved changes to `MEMORY.md` using this structure:

```text
### YYYY-MM-DD — D-XX: Short decision title
- Context:
- Options considered:
- Decision:
- Reason:
- Documents/files affected:
- Validation required:
- Approved by:
```

Do not overwrite historical decisions. If a decision is reversed, add a new entry that references the earlier decision.

## 6. Approved Metric Convention Decisions (`D-012` and `D-013`, 2026-11-22)

### 2026-11-22 — D-012: Reproducible UIQM Mathematical Convention (`src/uie/metrics/noref.py`)
- **Context:** Panetta, Gao & Agaian (2016) define UIQM = `0.0282*UICM + 0.2953*UISM + 3.5753*UIConM`, but public implementations diverge on RGB scaling, zero-minimum EME blocks in UISM, and PLIP aggregation vs. arithmetic mean of block contrast entropy in UIConM.
- **Options considered:**
  1. Unregularized paper ratios (`ln(I_max / I_min)`) vs. skipping zero-minimum blocks vs. fixed-scale `+1.0` EME regularization.
  2. Outer nonlinear PLIP aggregation vs. arithmetic block average of `-r_b * ln(r_b)` where `r_b = (I_max ⊖ I_min) / (I_max ⊕ I_min)` with `M = 1026.0`.
- **Decision:**
  - **RGB scale:** Scale `[0, 1]` float RGB by `255.0` to `float64` `[0, 255]`. Retain published coefficients `c1=0.0282, c2=0.2953, c3=3.5753`.
  - **UICM (paper-faithful):** `RG = R - G`, `YB = 0.5*(R + G) - B`; sort `N = H*W` pixels, trim `T = floor(0.10*N)` from each tail (`alpha_L = alpha_R = 0.10`), compute trimmed mean and population variance (`/ N_kept`); `UICM = -0.0268*sqrt(mu_RG^2 + mu_YB^2) + 0.1586*sqrt(sigma_RG^2 + sigma_YB^2)`.
  - **UISM (documented stabilized variant):** `3x3` Sobel magnitude `S_c = sqrt(Gx^2 + Gy^2)` on `[0, 255]`, fixed scaling `E_c = I_c * (S_c / 255.0)` (no image-dependent global peak normalization), non-overlapping `8x8` blocks (`H//8`, `W//8`), `EME_c = (2 / (k1*k2)) * sum_b ln((E_max,b + 1.0) / (E_min,b + 1.0))`, weighted by `0.299, 0.587, 0.114`.
  - **UIConM (documented benchmark variant):** On grayscale `I = 0.299R + 0.587G + 0.114B in [0, 255]` over `8x8` blocks with PLIP `M = 1026.0`, compute `Delta_b = (I_max - I_min) / (1 - I_min/M)`, `Sigma_b = I_max + I_min - I_max*I_min/M`, `r_b = Delta_b / Sigma_b` (`0` if `Sigma_b <= 0`), and arithmetic mean `UIConM = (1 / (k1*k2)) * sum_b (-r_b * ln(r_b))` with `0*ln(0) := 0` and `1*ln(1) := 0`. Explicitly document that `-r*ln(r)` is non-monotonic on `(0, 1)` (increasing on `(0, 1/e)`, peaking at `r = 1/e ≈ 0.3679`, and decreasing to `0` as `r -> 1`).
- **Documents/files affected:** `src/uie/metrics/noref.py`, `tests/test_metrics.py`, `docs/MEMORY.md`, `docs/DECISIONS_AND_ASSUMPTIONS.md`.
- **Validation required:** Independent analytical tests, `-r*ln(r)` non-monotonicity regression test, constant/extreme image tests.
- **Approved by:** Human project review (2026-11-22).

### 2026-11-22 — D-013: Reproducible UCIQE Mathematical Convention (`src/uie/metrics/noref.py`)
- **Context:** Yang & Sowmya (2015) define `UCIQE = 0.4680*sigma_c + 0.2745*con_l + 0.2576*mu_s` in CIELAB, while `ARCHITECTURE.md` §5.8 describes `con_l` as `"top 1% minus bottom 1% of L"` and requires fixing the exact CIELAB normalization and saturation formula.
- **Options considered:**
  1. Unshifted float32 CIE 1976 `(L*, a*, b*) / 100.0` vs. 8-bit shifted OpenCV LAB `/ 255.0`.
  2. `con_l_mode = "tail_mean_1pct"` (mean of brightest 1% minus mean of darkest 1%) vs. `"percentile_99_1"` (99th minus 1st percentile).
  3. `sat_mode = "paper_cl"` (`C_n / max(L_n, 0.01)` with dark-pixel floor `L_floor = 0.01`) vs. `"sin_cl"` (`C_n / sqrt(C_n^2 + L_n^2)`).
- **Decision:**
  - Use unshifted float32 CIE 1976 `(L*, a*, b*)` (`rgb_to_lab`, with exact `a* = b* = 0` on achromatic `R == G == B` pixels) normalized by reference white lightness `100.0`: `L_n = L*/100.0`, `a_n = a*/100.0`, `b_n = b*/100.0`, `C_n = sqrt(a_n^2 + b_n^2)`, `sigma_c = std(C_n)`.
  - Set default luminance contrast mode to `con_l_mode = "tail_mean_1pct"` (mean of top `k = max(1, floor(0.01*N))` brightest pixels minus mean of bottom `k` darkest pixels), while retaining `"percentile_99_1"` as an explicit comparison mode.
  - Set default saturation mode to `sat_mode = "paper_cl"` (`S(x) = 0` if `L_n <= 1e-6` else `C_n / max(L_n, 0.01)`, identifying `L_floor = 0.01` as a numerical stability modification for `0 < L* < 1`), while retaining `"sin_cl"` as an explicit comparison mode.
  - Retain published coefficients `0.4680, 0.2745, 0.2576` and expose individual components via `uciqe_components()`.
- **Documents/files affected:** `src/uie/metrics/noref.py`, `src/uie/color.py`, `tests/test_metrics.py`, `docs/MEMORY.md`, `docs/DECISIONS_AND_ASSUMPTIONS.md`.
- **Validation required:** All-black, grayscale, low-light, saturated, and noisy image tests, plus explicit tests comparing `"tail_mean_1pct"` vs. `"percentile_99_1"` and `"paper_cl"` vs. `"sin_cl"`.
- **Approved by:** Human project review (2026-11-22).

### 2026-11-22 — D-014: Freeze Final Tuned Configuration (`configs/final.yaml`, `T-704`)
- **Context:** All eight one-at-a-time parameter sweeps (`T-703`) were executed exclusively on the 100-image `tune_100` split (`results/uieb_tune_sweeps`) with `test_790` completely untouched.
- **Options considered:**
  1. Keep all default parameters (`configs/default.yaml`, `config_hash: f67ce3afc7`, `PSNR = 17.36 ± 2.34 dB`, `SSIM = 0.7990 ± 0.0734` on `tune_100`).
  2. Update `enhance.udcp.patch: 15 -> 21` and `enhance.udcp.omega: 0.9 -> 0.8` while keeping all other 6 parameters at their literature defaults (`config_hash: 09eda136ca`, `PSNR = 17.98 ± 2.32 dB`, `SSIM = 0.8051 ± 0.0745`, `MSE = 0.0180 ± 0.0084`, `UICM = 4.493`, `UIQM = 2.922`, `UCIQE = 0.383`, `Entropy = 7.30` on `tune_100`).
  3. Aggressively tune all 8 parameters simultaneously to `tune_100` (rejected to avoid overfitting and because high `clip_limit` / `gamma = 1.2` artificially inflate no-reference metrics via noise or dark-pixel saturation while degrading `PSNR` and `SSIM`).
- **Decision:** Freeze `configs/final.yaml` (`config_hash: 09eda136ca`) with `enhance.udcp.patch = 21`, `enhance.udcp.omega = 0.8`, and all other parameters unchanged from `configs/default.yaml`.
- **Reason:** At $\le 1024\text{ px}$ resolution, a $21 \times 21$ dark-channel patch prevents false low-transmission triggers on bright foreground objects, and $\omega = 0.8$ prevents shadow over-darkening (`G-007`) and asymmetric-$B$ chromatic shifts, improving `PSNR` by `+0.62 dB`, `SSIM` by `+0.0060`, `MSE` by `-12.9%`, `UICM` by `+0.027`, and `Entropy` by `+0.034 bits` on `tune_100`.
- **Documents/files affected:** `configs/final.yaml`, `docs/MEMORY.md`, `docs/DECISIONS_AND_ASSUMPTIONS.md`, `docs/TASKS.md`.
- **Validation required:** Confirm `config_hash(load_config("configs/final.yaml")) == "09eda136ca"` and hold `configs/final.yaml` strictly immutable throughout `T-705` (`test_790` and `challenging_60`), `T-706` (ablation), and `T-707` (timing).
- **Approved by:** Human project review (2026-11-22).
