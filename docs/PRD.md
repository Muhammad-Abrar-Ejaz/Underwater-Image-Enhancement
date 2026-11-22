# PRD — Underwater Image Enhancement (Classical DIP Pipeline)

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Document type:** Product Requirements Document
> **Project:** Underwater Image Enhancement
> **Course:** Digital Image Processing Lab (CEN 444), Bahria University Islamabad Campus, Department of Computer Science
> **Instructor:** Mr Ihtisham Ullah
> **Team:** Muhammad Abrar Ejaz, Abubakar Burki (group of 2)
> **Doc version:** 1.0 (2026-11-21)
> **Read order for the AI agent:** `RULES.md` → `MEMORY.md` → `PRD.md` (this file) → `ARCHITECTURE.md` → `DESIGN.md` → `TASKS.md`

---

## 1. One-line summary

Build a **Python pipeline, using only classical Digital Image Processing (no deep learning)**, that takes a single raw underwater photograph and outputs an enhanced image with corrected colour, restored contrast, reduced haze and recovered detail. Then **measure scientifically** how much better it is than simpler methods.

## 2. Context and why this project exists

This is the semester lab project for Digital Image Processing. It is graded on a 10-mark rubric and must qualify as an **NCEAC Complex Computing Problem (CCP)**. It is defended in an in-person viva where both members must show deep understanding of every algorithm.

Consequences for how the project is built:

1. **Custom algorithmic logic is mandatory.** Calling one-line library functions (e.g. `cv2.createCLAHE`) for the core algorithms earns "Unsatisfactory" on the CCP rubric. The core algorithms must be implemented by us in NumPy/SciPy.
2. **Quantitative evaluation is mandatory.** Trade-offs must be measured (PSNR, MSE, SSIM, UIQM, UCIQE, execution time), not just described.
3. **Explainability is a feature.** Students must explain the code in a viva. Readable, well-documented code is a requirement, not a nice-to-have.
4. **Honesty is a requirement.** All reported numbers must come from real runs.

### Rubric the project is graded against (from the instructor's guidelines)

| Criterion | Marks | What the examiner looks for |
|---|---|---|
| Problem Definition & CCP Alignment | 2.5 | Clear real-world problem, explicit CCP attributes |
| Technical Methodology & Pipeline Design | 3.0 | Sound DIP algorithms, block diagram, preprocessing → enhancement → feature extraction |
| Tooling, Dataset & Feasibility | 2.0 | Python stack (OpenCV/NumPy/Matplotlib/SciPy/Pandas), accessible dataset, realistic schedule |
| Proposal Defense & Viva | 2.5 | Deep conceptual grasp, balanced team contribution |

CCP attributes (all four must be demonstrable in the final project):
**Depth of Knowledge**, **Problem Complexity & Data**, **Engineering Trade-Offs**, **Synthesis & Tool Usage**.

## 3. Problem statement

Light behaves differently in water than in air:

- **Absorption** is wavelength dependent. Red light disappears within a few metres, then orange and yellow, so images drift to blue/green.
- **Backscatter** (light scattered by suspended particles back into the lens) creates a milky veil that lowers contrast, like fog.
- **Forward scattering, turbidity, marine snow and uneven artificial lighting** add blur, noise and non-uniform illumination.

Image formation model used throughout the project:

```
I_c(x) = J_c(x) · t_c(x) + B_c · (1 − t_c(x)),      c ∈ {R, G, B}
```

`I` = observed image, `J` = clean scene we want, `t` = transmission (how much scene light survives, `t = exp(−β·d)`), `B` = background (veiling) light.

**Problem:** automatically restore natural colour, contrast and visible detail in single underwater images, across different water types and depths, with few manually tuned parameters, using classical image processing only.

**Why it matters:** marine biology and reef surveys, underwater archaeology, hull and pipeline inspection, aquaculture monitoring, underwater robotics (ROV/AUV vision). A classical pipeline needs no GPU or training data, is interpretable, and is fast.

## 4. Goals and non-goals

### Goals

- **G1.** An end-to-end enhancement pipeline: Preprocessing → Enhancement (two branches) → Feature extraction and multi-scale fusion → Sharpening.
- **G2.** Core algorithms implemented from scratch in NumPy/SciPy (see list in §6.1).
- **G3.** A rigorous evaluation framework: full-reference and no-reference metrics, baselines, ablation study, parameter sweeps, runtime profiling, statistics.
- **G4.** Fully reproducible results (fixed seeds, fixed splits, config snapshots).
- **G5.** Publication-quality figures and tables ready for the report and viva.
- **G6.** A clean, documented codebase that two students can fully explain.

### Non-goals

- No deep learning, no GAN/CNN/transformer models, no pretrained networks, no GPU requirement.
- No video or real-time enhancement (single images only).
- No claim of beating state-of-the-art deep models. The claim is: *our classical pipeline clearly improves raw images and compares favourably against simpler classical baselines; trade-offs are quantified.*
- No cloud services or network calls at runtime.

## 5. Users and stakeholders

| Stakeholder | Need |
|---|---|
| Instructor / examiner | Evidence of depth, CCP attributes, quantitative trade-off analysis, original code, balanced contribution |
| Students (Abrar, Abubakar) | Working project, readable code, results they can explain, demo for the viva |
| Future reader of the repo | `README.md` that reproduces every table and figure with a few commands |

## 6. Functional requirements

### 6.1 Core pipeline

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Load an RGB image (PNG/JPG), convert to `float32` in [0,1], optionally resize so the longest side ≤ 1024 px (no upscaling) | Must |
| FR-02 | **Denoise** (median; optional bilateral) to suppress sensor noise and marine snow | Must |
| FR-03 | **Red-channel compensation** from the well-preserved green channel (formula in ARCHITECTURE §5.2) | Must |
| FR-04 | **Gray-world white balance** | Must |
| FR-05 | **Branch A:** CLAHE on the L channel of CIE-LAB (custom implementation: per-tile histograms, clip-limit redistribution, bilinear LUT interpolation) plus gamma correction | Must |
| FR-06 | **Branch B:** Underwater Dark Channel Prior (UDCP) dehazing on G and B channels: dark channel, background light, transmission, **guided-filter refinement (custom, box-filter based)**, scene recovery | Must |
| FR-07 | **Weight maps** per branch: Laplacian contrast, local contrast, saliency, exposedness; normalised per pixel | Must |
| FR-08 | **Multi-scale fusion** with Laplacian pyramids (inputs) and Gaussian pyramids (weights), custom pyramids | Must |
| FR-09 | **Unsharp-mask** sharpening of the fused result | Must |
| FR-10 | Every stage can be switched on/off from config (needed for ablation) | Must |
| FR-11 | Pipeline can return all intermediate images (for figures and viva demo) | Must |
| FR-12 | Per-stage execution timing | Must |

**Algorithms that MUST be custom-implemented (no library shortcut):** red-channel compensation, gray-world, CLAHE, dark channel / background light / transmission / recovery, guided filter, weight maps, Gaussian and Laplacian pyramids, pyramid fusion, unsharp mask, MSE/PSNR/SSIM, UIQM, UCIQE, entropy, average gradient.
**Library calls that ARE allowed:** I/O, colour-space conversion, resize, `scipy.ndimage` primitive filters (min/uniform/gaussian/median/convolve), plotting, dataframes. Full list in `RULES.md`.

### 6.2 Evaluation

| ID | Requirement | Priority |
|---|---|---|
| FR-20 | Full-reference metrics vs UIEB reference images: **MSE, PSNR, SSIM** | Must |
| FR-21 | No-reference metrics: **UIQM** (UICM, UISM, UIConM), **UCIQE**, **entropy**, **average gradient** | Must |
| FR-22 | Execution time per image, per stage, and versus image resolution | Must |
| FR-23 | Baselines: raw, global histogram equalisation, gray-world, CLAHE-only, UDCP-only, gray-world+CLAHE, (OpenCV CLAHE as library reference) | Must |
| FR-24 | **Ablation study:** remove one stage at a time, plus "naive blend instead of pyramid fusion" | Must |
| FR-25 | **One-at-a-time parameter sweeps** on the tuning set: CLAHE clip limit, tile grid, gamma; UDCP patch, ω, guided radius; red-compensation α; fusion levels | Must |
| FR-26 | Quality-versus-runtime trade-off analysis (plots and a short written analysis) | Must |
| FR-27 | Summary statistics: mean ± std, median, per-image win-rate, paired Wilcoxon signed-rank test (proposed vs each baseline) | Should |
| FR-28 | Results written to CSV (`metrics_raw.csv`) plus summary tables in CSV and Markdown | Must |

### 6.3 Interfaces and deliverables

| ID | Requirement | Priority |
|---|---|---|
| FR-30 | CLI: `enhance`, `eval`, `sweep`, `ablation`, `timing`, `figures`, `splits` (see DESIGN §2) | Must |
| FR-31 | YAML config for all parameters; every results folder stores the config snapshot and hash | Must |
| FR-32 | Figure set for the report/viva (see DESIGN §3.4) | Must |
| FR-33 | `README.md` with setup, data layout, one-command reproduction, and **real** results tables | Must |
| FR-34 | `docs/VIVA_NOTES.md`: plain-language explanation of every module, formula and trade-off | Must |
| FR-35 | Optional Streamlit demo (upload image, tune parameters, see stages and metrics) | Could |
| FR-36 | Synthetic-degradation generator used for unit tests and as a fallback when datasets are unavailable during development (never used for final reported results) | Should |

## 7. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | Runs on a laptop CPU, Windows/Linux/macOS, Python 3.10+. No GPU, no deep-learning libraries. |
| NFR-02 | Speed target: ≤ ~5 s per 1024-px image for the full pipeline on a modern laptop (a target, not a hard gate; report actual numbers). |
| NFR-03 | Deterministic: same input + same config + same seed gives identical output. |
| NFR-04 | Code readable by a third-year student: type hints, docstrings with equations and paper references, no clever one-liners. |
| NFR-05 | Test coverage of every algorithm module with unit tests (`pytest`). |
| NFR-06 | Memory: processing a 1024-px image must stay well under 2 GB. |
| NFR-07 | Cross-platform paths (`pathlib`); do not assume Linux or `make` is available (provide Python entry points). |

## 8. Data

| Dataset | Use | Notes |
|---|---|---|
| **UIEB** (Li et al.) | **Primary.** 890 real raw underwater images with reference images; plus 60 challenging images without references | The references were selected by volunteers from the outputs of several enhancement methods. They are *not* true ground truth. Always say so. |
| **EUVP** (Islam et al.) | Optional secondary: paired/unpaired underwater images | Use a small subset only if time permits. |
| **RUIE** (Liu et al.) | Optional: real-world unpaired images for no-reference testing | Same. |

**The human downloads datasets manually** (the agent has no internet access at runtime and must not invent download URLs). Expected layout is in ARCHITECTURE §3.

**Split protocol (fixed, seed = 42):**

- `tune_100` — 100 random UIEB raw/reference pairs, used for parameter tuning and sweeps only.
- `test_790` — the remaining 790 pairs, used for final reporting only.
- `challenging_60` — UIEB challenging set, no references, no-reference metrics and visual comparison only.

Tuning and test sets must never overlap. Splits are stored as text files of image IDs and committed to the repo.

## 9. Success criteria and definition of done

Quantitative targets (these are **aims, not guarantees**; if they are not met, report honestly and analyse why):

- The pipeline runs on **100% of the test and challenging images** without crashing (failures are logged and counted).
- On `test_790`, the proposed method has higher **mean PSNR and SSIM** than the *raw* input, and higher mean **UIQM and UCIQE** than raw.
- The proposed method is competitive with or better than each single-technique baseline on at least some metrics, and the **trade-off versus runtime is quantified** in a plot.
- The ablation shows the contribution (or lack of contribution) of each stage, with numbers.

Project is **done** when:

1. All "Must" requirements are implemented and tested.
2. `pytest` passes on a fresh clone.
3. One documented command sequence reproduces every table and figure.
4. `README.md` and `docs/VIVA_NOTES.md` are complete and contain only real numbers.
5. Both students can explain each module (self-check list in `MEMORY.md` §Viva readiness).

## 10. CCP mapping (where each attribute is demonstrated)

| CCP attribute | Evidence in this project |
|---|---|
| **Depth of Knowledge** | Custom CLAHE, UDCP, guided filter, pyramid fusion, weight maps, SSIM/UIQM/UCIQE written from the equations in NumPy/SciPy |
| **Problem Complexity & Data** | Real UIEB images: wavelength-dependent attenuation, colour casts, backscatter, turbidity, marine snow, uneven lighting; unknown depth and water parameters; 60 challenging images |
| **Engineering Trade-Offs** | Sweeps and ablation: clip limit vs noise, patch size/ω vs halos and over-saturation, guided radius and pyramid levels vs runtime, red gain vs noise; quality-vs-time plots |
| **Synthesis & Tool Usage** | OpenCV + NumPy + SciPy + Matplotlib + Pandas in one reproducible, configurable pipeline with CLI, tests, CSV outputs and figures |

## 11. Timeline and roles (6 weeks, from proposal approval to final lab evaluation)

Week 1 starts when the proposal is approved. Week 6 ends before the final lab evaluation (date to be confirmed by the instructor).

| Work package | Owner | Weeks |
|---|---|---|
| Setup, dataset, splits, config, I/O | Both | W1 |
| Preprocessing: denoise, red-channel compensation, gray-world | Abrar | W1–W2 |
| UDCP dehazing + guided filter | Abubakar | W1–W3 |
| CLAHE (LAB) + gamma | Abrar | W2–W3 |
| Weight maps, pyramid fusion, sharpening | Abubakar | W3–W4 |
| Pipeline integration, batch runner, CLI | Both | W4 |
| Metrics: MSE/PSNR/SSIM (Abrar); UIQM/UCIQE/timing (Abubakar) | Both | W4–W5 |
| Baselines, ablation, sweeps, final evaluation | Both | W5–W6 |
| Figures, README, viva notes, demo, rehearsal | Both | W6 |

Detailed, ordered tasks are in `TASKS.md`.

## 12. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Dataset download is slow or unavailable | Medium | Human downloads in W1; synthetic generator (FR-36) keeps development unblocked; start with the 60 challenging images if needed |
| UDCP/guided filter too slow in pure NumPy | Medium | Box filter via cumulative sums (O(N)); process at ≤1024 px; `float32`; report honest timings |
| Fusion produces halos or colour artefacts | Medium | Pyramid depth sweep; compare with naive blend; check weights normalisation |
| Our pipeline does not beat a baseline on some metric | Medium | Allowed and expected. Report honestly, analyse trade-offs (that *is* the CCP trade-off requirement) |
| UIQM/UCIQE implementation details differ between papers/codebases | High | Fix one convention, document it in `MEMORY.md`, apply it identically to all methods; compare methods only within our own tables |
| Over-tuning to the test set | Low | Strict tune/test split; test set touched only in final evaluation |
| One member cannot explain the other's modules | Medium | Viva notes per module; docstrings with "Viva notes"; paired walkthroughs in W6 |
| Time runs out | Medium | Layered build: gray-world + CLAHE first, then UDCP, then fusion. Each layer is a working result |

## 13. Out of scope / stretch ideas (only after all Must items are done)

- Adaptive clip-limit selection per image (a small original contribution worth mentioning in the viva).
- Automatic water-type detection (blue vs green cast) to choose parameters.
- Bilateral filter implemented from scratch.
- Additional datasets (EUVP, RUIE) for no-reference comparison.
- Streamlit demo polish (before/after slider, stage viewer).

## 14. Viva readiness requirements

The instructor evaluates clarity, depth of algorithm comprehension, and equal participation. Therefore the project must ship with:

- `docs/VIVA_NOTES.md` — for each stage: what it does, why it exists, the equation, the parameters, the trade-off, one failure case.
- Docstrings with a short **Viva notes** paragraph in every algorithm module.
- A 5-minute demo script (DESIGN §5) that runs the full pipeline on 3 contrasting images and shows stage-by-stage outputs.
- A question bank maintained in `MEMORY.md` (Viva Q&A section).
