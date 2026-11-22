# TASKS — Underwater Image Enhancement

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Doc version:** 1.0 (2026-11-21)
> **How to use:** work top to bottom. Pick the first task that is `TODO` and whose dependencies are `DONE`. Set it to `IN PROGRESS`, finish it per `RULES.md` §11 (Definition of Done), set it to `DONE (YYYY-MM-DD)`, then update `MEMORY.md`.
> **Status values:** `TODO` · `IN PROGRESS` · `BLOCKED (reason)` · `DONE (date)`
> **Owners:** **A** = Muhammad Abrar Ejaz · **B** = Abubakar Burki · **Both**. The owner is the person who must be able to explain the module in the viva; the agent implements, the owner reviews and rehearses. Week numbers (W1–W6) follow `PRD.md` §11.
> Specs for every function and default value are in `ARCHITECTURE.md`; do not re-invent them here.

## Progress overview

| Phase | Theme | Owner | Weeks | Tasks | Status |
|---|---|---|---|---|---|
| 0 | Setup, data, config, I/O, CLI skeleton | Both | W1 | T-001 … T-007 | DONE (2026-11-22) |
| 1 | Preprocessing and colour correction | A | W1–W2 | T-101 … T-104 | DONE (2026-11-22) |
| 2 | UDCP dehazing + guided filter (Branch B) | B | W1–W3 | T-201 … T-204 | DONE (2026-11-22) |
| 3 | CLAHE + gamma (Branch A) | A | W2–W3 | T-301 … T-303 | DONE (2026-11-22) |
| 4 | Weight maps, pyramids, fusion, sharpening | B | W3–W4 | T-401 … T-405 | DONE (2026-11-22) |
| 5 | Pipeline integration and CLI | Both | W4 | T-501 … T-503 | DONE (2026-11-22) |
| 6 | Metrics | A (fullref) / B (noref, timing) | W4–W5 | T-601 … T-605 | DONE (2026-11-22) |
| 7 | Experiments: baselines, tuning, ablation, final evaluation | Both | W5–W6 | T-701 … T-708 | DONE (2026-11-22; `config_hash: 09eda136ca`) |
| 8 | Figures, README, viva pack, QA | Both | W6 | T-801 … T-806 | DONE (2026-11-22; student oral rehearsal checkboxes in `MEMORY.md` §8.1 remain for human checkoff) |

**Critical path:** Phase 0 → (1, 2, 3 in parallel) → 4 → 5 → 6 → 7 → 8. The agent works sequentially, so follow ID order; phases 1–3 can be done in any order.

**Layered fallback (if time runs short):** after Phase 1 + 3 you already have gray-world + CLAHE (a working enhancer); after Phase 2 you have dehazing; after Phase 4–5 you have the full fusion pipeline. Never leave the repo in a state where the previous layer stops working.

---

## Phase 0 — Setup (Both, W1)

### T-001 Repo scaffold and environment — DONE (2026-11-22)
- **Files:** whole layout from `ARCHITECTURE.md` §3 (empty packages with `__init__.py`), `requirements.txt`, `pyproject.toml` (package `uie`, black line length 100, pytest config), `.gitignore`, `README.md` stub, optional `Makefile`.
- **Steps:** create the tree; create a virtual environment; `pip install -r requirements.txt` then `pip install -e .`; freeze to `requirements-lock.txt`; add `python -m uie --help` stub.
- **Acceptance:** fresh clone → `pip install -e .` → `python -c "import uie"` works on Windows and Linux paths; `pytest -q` runs (0 tests collected is OK).

### T-002 Config system — DONE (2026-11-22) — Depends: T-001
- **Files:** `src/uie/config.py`, `configs/default.yaml`, `tests/test_config.py`.
- **Steps:** nested dataclasses mirroring `ARCHITECTURE.md` §6; `load_config(path, overrides)` with dotted keys; validation (ranges, odd `ksize`, `levels ≥ 1`, `0 < omega ≤ 1`, `t0 > 0`); `config_hash`; `save_config_snapshot`.
- **Acceptance:** defaults load; overrides work; invalid values raise `ValueError` with a clear message; hash is stable across runs; tests pass.

### T-003 I/O utilities — DONE (2026-11-22) — Depends: T-001
- **Files:** `src/uie/io_utils.py`, `src/uie/color.py`, `tests/test_io.py`.
- **Steps:** implement the functions in `ARCHITECTURE.md` §5.1 (BGR↔RGB, float32 [0,1], `resize_max_side`, `load_pair`, `list_split`); `color.py` with `rgb_to_lab`, `lab_to_rgb`, `luminance`.
- **Acceptance:** round-trip error ≤ 1/255; never upscales; grayscale/RGBA inputs become 3-channel RGB; pair shapes equal after `load_pair`.

### T-004 Dataset check and fixed splits — DONE (2026-11-22) — Depends: T-003
- **Files:** `scripts/check_dataset.py`, `scripts/make_splits.py`, `data/splits/{tune_100,test_790,challenging_60,showcase}.txt`, `uie splits` command.
- **Pre-condition (human):** UIEB downloaded into `data/raw/UIEB/{raw-890,reference-890,challenging-60}` (see `ARCHITECTURE.md` §3). If missing → set `BLOCKED (dataset)` and continue with T-005 and Phase 1–4 using synthetic data.
- **Steps:** verify counts (890/890/60) and that every raw has a same-named reference; with `seed=42` sample 100 ids into `tune_100`, rest into `test_790`; list `challenging_60`; `showcase.txt` = 12 test ids chosen by the human (blue cast, green cast, hazy, dark, turbid, clear) — the agent proposes a candidate list using simple colour statistics and asks the human to confirm.
- **Acceptance:** splits disjoint; sizes 100/790/60; files committed; running twice gives identical files.

### T-005 Synthetic degradation generator and test fixtures — DONE (2026-11-22) — Depends: T-003
- **Files:** `scripts/make_synthetic.py`, `tests/conftest.py`, `data/synthetic/` (generated, not committed).
- **Steps:** from a clean image, build a depth ramp `d(x)`, per-channel attenuation `β_R > β_G > β_B`, `t_c = exp(−β_c·d)`, background light `B` (blue-green), `I = J·t + B(1−t)`, add Gaussian noise and bright speckles (marine snow). Provide pytest fixtures: `clean_img`, `hazy_img`, `bluegreen_img` (≤ 128×128, seeded).
- **Acceptance:** generator deterministic; degraded image has lower mean red, lower contrast; fixtures load in tests. Note in `MEMORY.md`: synthetic data is never used for final results.

### T-006 CLI skeleton, logging and run_info — DONE (2026-11-22) — Depends: T-002
- **Files:** `src/uie/cli.py`, `src/uie/__main__.py`, `src/uie/run_info.py`, `tests/test_cli.py`.
- **Steps:** argparse sub-commands from `DESIGN.md` §2.2 (stubs that print "not implemented yet" except `splits`); logging setup with `--verbose`; `write_run_info(out_dir, cfg, argv)` (git commit if available, timestamp, platform, package versions, config hash).
- **Acceptance:** `python -m uie --help` and each `<command> --help` work; exit codes as specified.

### T-007 Rules guard test — DONE (2026-11-22) — Depends: T-001
- **Files:** `tests/test_rules.py`.
- **Steps:** a test that scans `src/uie/` (excluding `baselines.py`) for forbidden imports/calls from `RULES.md` §2.1 (`torch`, `tensorflow`, `cv2.createCLAHE`, `cv2.equalizeHist`, `cv2.ximgproc`, `cv2.xphoto`, `cv2.pyrDown`, `cv2.pyrUp`, `skimage` outside tests) using `ast`/text search.
- **Acceptance:** test passes on the clean repo and fails if a forbidden call is added (verify with a temporary file).

---

## Phase 1 — Preprocessing and colour correction (Owner A, W1–W2)

### T-101 Denoise — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/preprocessing/denoise.py`, tests.
- **Steps:** `denoise(img, method, ksize)` per `ARCHITECTURE.md` §5.2.
- **Acceptance:** salt-and-pepper speckles on a fixture are reduced (measure with mean abs error to clean); shape/dtype preserved; `ksize` even → `ValueError`.

### T-102 Red-channel compensation — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/preprocessing/color_correction.py`, tests.
- **Steps:** implement the formula, `only_if_deficient`, optional blue compensation, clipping.
- **Acceptance:** on `bluegreen_img`, mean red increases and stays ≤ 1; on a red-heavy image with `only_if_deficient=True` output equals input; no NaNs.

### T-103 Gray-world — DONE (2026-11-22) — Depends: T-102
- **Files:** same module, tests.
- **Acceptance:** after gray-world, channel means equal within 1e-3 (unless clipping occurred — test on a mid-tone image); output in [0,1].

### T-104 Preprocessing visual check — DONE (2026-11-22, synthetic; re-run on 6 UIEB images when dataset unblocked) — Depends: T-101..T-103
- **Steps:** script that runs denoise → red-comp → gray-world on 6 UIEB images (or synthetic if dataset blocked) and saves a before/after strip to `results/dev/prep_check.png`; agent describes what it sees (cast reduced? noise reduced? any clipping?).
- **Acceptance:** agent's written observation in `MEMORY.md`; no NaNs; human glance approves.

---

## Phase 2 — UDCP dehazing (Owner B, W1–W3)

### T-201 Box filter and guided filter — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/enhancement/guided_filter.py`, `tests/test_guided_filter.py`.
- **Steps:** O(N) cumulative-sum `box_filter` with border normalisation; `guided_filter` per `ARCHITECTURE.md` §5.4.
- **Acceptance:** `box_filter` equals a brute-force mean on a 16×16 random array (atol 1e-6) for several radii; very large `eps` ≈ box blur of the source; step-edge image keeps the edge sharper than a plain box blur of the same radius.

### T-202 Dark channel and background light — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/enhancement/udcp.py` (part 1), tests.
- **Steps:** `dark_channel_gb`, `estimate_background_light` (`brightest` and `mean`).
- **Acceptance:** dark channel uses only G and B; on a synthetic hazy image `B` is bright and bluish-green and within [0.05,1]; at least one candidate pixel even for tiny images.

### T-203 Transmission, refinement, recovery — DONE (2026-11-22) — Depends: T-201, T-202
- **Files:** `udcp.py` (part 2), tests.
- **Steps:** `estimate_transmission`, `refine_transmission`, `recover_scene`, `udcp_dehaze` returning `(J, info)`.
- **Acceptance:** refined `t` in [0,1]; `max(t, t0)` used in recovery; on a synthetic hazy image contrast (std of luminance) increases vs input and output stays in [0,1]; no NaNs on an all-black image or an all-white image.

### T-204 UDCP visual check — DONE (2026-11-22, synthetic; re-run on 6 UIEB images when dataset unblocked) — Depends: T-203
- **Steps:** run on 6 contrasting images; save a strip: input, dark channel, raw `t`, refined `t`, dehazed. Note halos or over-saturation in `MEMORY.md`.
- **Acceptance:** refined `t` visibly smoother than raw `t` while keeping object edges; observations logged.

---

## Phase 3 — CLAHE + gamma, Branch A (Owner A, W2–W3)

### T-301 `clahe_gray` (custom) — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/enhancement/clahe.py`, `tests/test_clahe.py`.
- **Steps:** implement the 4 numbered steps in `ARCHITECTURE.md` §5.3 exactly (pad, per-tile clipped histogram → LUT, bilinear LUT interpolation, crop).
- **Acceptance:** output `uint8`, same shape as input (including sizes not divisible by tile grid); a low-contrast image's histogram spread increases; larger `clip_limit` → larger std than smaller `clip_limit`; no visible tile borders on a smooth gradient (max neighbouring-pixel jump bounded).

### T-302 `clahe_lab` and `apply_gamma` — DONE (2026-11-22) — Depends: T-301
- **Steps:** LAB wrapper (only `L` changes) + gamma.
- **Acceptance:** `a,b` channels unchanged within tolerance after round-trip; `gamma < 1` brightens (mean increases).

### T-303 CLAHE sanity cross-check and visual check — DONE (2026-11-22, synthetic; re-run on 6 UIEB images when dataset unblocked) — Depends: T-302
- **Steps:** compare with `cv2.createCLAHE` **in tests only**: correlation of outputs ≥ 0.98 and mean absolute difference ≤ ~6 grey levels on a fixture; document in the test comment that exact equality is not expected (implementation details differ). Save a 6-image before/after strip.
- **Acceptance:** tests pass; observations logged in `MEMORY.md` (including any noise amplification seen at `clip_limit = 6`).

---

## Phase 4 — Feature extraction and fusion (Owner B, W3–W4)

### T-401 Pyramids — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/fusion/pyramids.py`, `tests/test_pyramids.py`.
- **Acceptance:** exact reconstruction `collapse(laplacian_pyramid(x))` within 1e-5 for even **and odd** sizes and for 2-D and 3-D arrays; each level is about half the previous; level cap formula from `ARCHITECTURE.md` works for small images.

### T-402 Weight maps — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/fusion/weights.py`, `tests/test_weights.py`.
- **Acceptance:** each map in [0,1] after scaling; exposedness peaks at luminance 0.5; Laplacian weight is ~0 on a flat image and high on edges; normalised weights sum to 1 per pixel (atol 1e-5) for K = 2.

### T-403 Fusion — DONE (2026-11-22) — Depends: T-401, T-402
- **Files:** `src/uie/fusion/fusion.py`, `tests/test_fusion.py`.
- **Steps:** `fuse_pyramid`, `fuse_naive`, `fuse_average`.
- **Acceptance:** fusing `[x, x]` returns ≈ `x`; output in [0,1]; with weights ≈ [1,0] output ≈ first input; on a pair with a hard-edged weight mask, pyramid fusion shows a smoother transition than `fuse_naive` (measure max gradient across the seam).

### T-404 Unsharp mask — DONE (2026-11-22) — Depends: T-003
- **Files:** `src/uie/fusion/sharpen.py`, tests.
- **Acceptance:** `amount = 0` returns input; sharpening increases average gradient on a blurred fixture; output clipped to [0,1].

### T-405 Fusion visual check — DONE (2026-11-22, synthetic; re-run on 6 UIEB images when dataset unblocked) — Depends: T-403, T-404
- **Steps:** produce, for 3 images, Branch A, Branch B, weight maps, fused, sharpened (needs Phases 2–3). Compare `fuse_pyramid` vs `fuse_naive`; note halos/seams.
- **Acceptance:** observations logged; no colour banding or visible seams.

---

## Phase 5 — Integration (Both, W4)

### T-501 Pipeline orchestrator — DONE (2026-11-22) — Depends: T-103, T-203, T-302, T-405
- **Files:** `src/uie/pipeline.py`, `tests/test_pipeline.py`.
- **Steps:** `UnderwaterEnhancer`, `EnhanceResult`, stage switches and intermediate keys exactly as `ARCHITECTURE.md` §5.6; per-stage timing.
- **Acceptance:** end-to-end on fixtures; every switch combination runs (parametrised test, incl. one-branch and no-branch cases); deterministic across two runs; intermediates keys present; total time recorded.

### T-502 `enhance` command and batch mode — DONE (2026-11-22) — Depends: T-501, T-006
- **Steps:** `uie enhance --input file|folder --output dir [--save-intermediates]`; skip unreadable files with a logged warning; write `run_info.json` and `config_snapshot.yaml`.
- **Acceptance:** works on a single file and a folder; intermediates saved as `<id>__<stage>.png`; exit codes correct.

### T-503 Smoke run and visual review — DONE (2026-11-22, synthetic; re-run on 12 UIEB showcase images when dataset unblocked) — Depends: T-502
- **Steps:** run on the 12 showcase images (or fixtures if dataset blocked); save a quick grid; agent describes failure modes (over-saturation, noise, halos, colour shifts). **No metric claims yet.**
- **Acceptance:** zero crashes; written observations in `MEMORY.md`; human sign-off to start Phase 6/7.

---

## Phase 6 — Metrics (A: full-reference; B: no-reference + timing; W4–W5)

### T-601 MSE, PSNR, SSIM — DONE (2026-11-22) (A) — Depends: T-003
- **Files:** `src/uie/metrics/fullref.py`, tests.
- **Acceptance:** `psnr` equals `skimage.metrics.peak_signal_noise_ratio` (atol 1e-6); `ssim` within 1e-3 of `skimage.metrics.structural_similarity(channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=255)`; `ssim(x, x) = 1`; identical images → MSE 0 and PSNR `inf` handled as specified (cap documented).

### T-602 UIQM — DONE (2026-11-22) (B) — Depends: T-003
- **Files:** `src/uie/metrics/noref.py` (part 1), tests.
- **Steps:** UICM, UISM, UIConM and the weighted sum as in `ARCHITECTURE.md` §5.8; write the exact conventions used (log base, block size, trim, PLIP constants, scaling) at the top of the module and in `MEMORY.md` (Decision).
- **Acceptance:** returns finite values on typical and extreme images (all-black, all-white, noise); a heavily blurred+desaturated version of an image scores lower UIQM than the original on most fixtures; conventions documented. If any definition is ambiguous → ask the human (`RULES.md` §10).

### T-603 UCIQE, entropy, average gradient — DONE (2026-11-22) (B) — Depends: T-003
- **Files:** `noref.py` (part 2), tests.
- **Acceptance:** entropy of a constant image is 0 and of uniform noise is close to 8 bits; average gradient increases after sharpening; UCIQE finite and documented normalisation; desaturated low-contrast image scores lower than the original.

### T-604 Timing utilities — DONE (2026-11-22) (B) — Depends: T-501
- **Files:** `src/uie/metrics/timing.py`, tests.
- **Acceptance:** `benchmark` returns median ms with warm-up; resolution benchmark works at 256/512/768/1024; results are serial.

### T-605 Metric sanity suite — DONE (2026-11-22) (Both) — Depends: T-601..T-603
- **Steps:** on synthetic pairs (clean vs degraded vs partly corrected), verify metrics move in sensible directions; record the table in `MEMORY.md` as a dev sanity check (labelled synthetic).
- **Acceptance:** documented directions; no NaN/inf in means.

---

## Phase 7 — Experiments (Both, W5–W6)

### T-701 Baselines registry — DONE (2026-11-22) — Depends: T-501
- **Files:** `src/uie/baselines.py`, tests.
- **Steps:** all keys in `ARCHITECTURE.md` §5.7, including `opencv_clahe` labelled library reference and the `abl_*` variants (built from config overrides).
- **Acceptance:** each method runs on a fixture and returns float32 RGB [0,1] of the same shape.

### T-702 Evaluation runner and `eval` command — DONE (2026-11-22) — Depends: T-601..T-604, T-701
- **Files:** `src/uie/evaluation/runner.py`, CLI, tests.
- **Steps:** row schema, resume, per-image error capture, `--save-outputs`, `--workers`, `run_info.json`, config snapshot; console summary table.
- **Acceptance:** run on 10 images × all methods → CSV has the expected columns and 10 × methods rows; killing and re-running resumes without duplicates; an injected corrupt file is logged and counted, run continues.

### T-703 Parameter sweeps on `tune_100` — DONE (2026-11-22, `results/uieb_tune_sweeps`) — Depends: T-702
- **Files:** `src/uie/evaluation/sweep.py`, CLI.
- **Steps:** run all sweeps in `ARCHITECTURE.md` §5.9; save per-parameter CSVs (mean metrics + mean time).
- **Acceptance:** CSV per parameter with all values; defaults marked; total runtime reported. **Do not touch `test_790`.**

### T-704 Freeze final config — DONE (2026-11-22, `configs/final.yaml`, `config_hash: 09eda136ca`, `D-014`) — Depends: T-703 — *human decision required*
- **Steps:** agent proposes a final parameter set with a short justification table (quality vs runtime, which metrics improved/degraded) and plots; humans choose; write `configs/final.yaml`; log **Decision** in `MEMORY.md` with the sweep run names and config hash.
- **Acceptance:** `final.yaml` committed; no later changes without a logged Decision and a full re-run.

### T-705 Final evaluation — DONE (2026-11-22, `results/uieb_test_final` [790 paired] & `results/uieb_challenging_final` [60 unpaired], 0 failures) — Depends: T-704
- **Steps:** `uie eval --split test --config configs/final.yaml --methods all` and `--split challenging` (no-reference only).
- **Acceptance:** complete CSVs; failure count reported; run names/hashes recorded in `MEMORY.md` results log.

### T-706 Ablation — DONE (2026-11-22, `results/uieb_ablation_final`, 790 × 9 variants = 7,110 rows) — Depends: T-704
- **Steps:** `uie ablation --split test --config configs/final.yaml`.
- **Acceptance:** `ablation.csv` with one row group per variant; deltas vs the full pipeline computed.

### T-707 Timing benchmark — DONE (2026-11-22, `results/uieb_timing_final`, 20 UIEB images × 3 repeats across 256/512/768/1024 px) — Depends: T-704
- **Steps:** `uie timing`: per-stage and per-resolution times on ≥ 20 images; record machine description.
- **Acceptance:** `timing.csv` produced; times measured serially.

### T-708 Statistics — DONE (2026-11-22, `results/uieb_test_final/{summary,stats}.csv`, `results/uieb_challenging_final/summary.csv`) — Depends: T-705
- **Files:** `src/uie/evaluation/stats.py`, tests.
- **Steps:** summaries, win-rates (proposed vs each baseline), Wilcoxon table.
- **Acceptance:** `summary.csv`, `stats.csv` written; handles missing full-reference values; tests on a toy DataFrame.

---

## Phase 8 — Figures, documentation, viva pack (Both, W6)

### T-801 Figures — DONE (2026-11-22, F01–F14 + `captions.md` generated from real UIEB runs in `results/uieb_test_final/figures`) — Depends: T-705..T-708
- **Files:** `src/uie/evaluation/report.py`, `uie figures`.
- **Steps:** F01–F14 from `DESIGN.md` §3.4 with the palette and sizes; `figures/captions.md`.
- **Acceptance:** all figures generated from CSVs only; 300 dpi; no overlapping text; canonical method order and names.

### T-802 Results tables — DONE (2026-11-22, `summary.md` verified exact against `summary.csv` via `verify_markdown_matches_csv` across all final runs) — Depends: T-708
- **Steps:** `summary.md` with best/second-best formatting, caption text with split, N, resolution rule, config hash, UIEB caveat.
- **Acceptance:** numbers match the CSV exactly (add an automated check).

### T-803 README — DONE (2026-11-22, updated with real UIEB `test_790`, `challenging_60`, `ablation`, and `timing` results & reproduction steps) — Depends: T-801, T-802
- **Steps:** project overview, install (Windows + Linux), data layout, one command per experiment, results tables copied from `summary.md`, figures, limitations, honest discussion (where the method wins/loses and why), citations (papers in `ARCHITECTURE.md`).
- **Acceptance:** a person can reproduce everything from a fresh clone following the README; every number traceable to a run name.

### T-804 Demo script (and optional Streamlit app) — DONE (2026-11-22) — Depends: T-501
- **Files:** `scripts/demo.py`; optional `app/streamlit_app.py` per `DESIGN.md` §4.
- **Acceptance:** `python scripts/demo.py` runs offline in under 2 minutes on 3 images and produces the stage strip; Streamlit app only if all Must tasks are done.

### T-805 Viva notes — DONE (2026-11-22; student oral rehearsal checkboxes in `MEMORY.md` §8.1 left for Abrar & Abubakar) — Depends: T-801
- **Files:** `docs/VIVA_NOTES.md`.
- **Steps:** for each stage/metric: plain-English explanation, equation, parameters, trade-off, one failure case, 2–3 likely examiner questions with short answers; "who explains what" table so both students present equally.
- **Acceptance:** each module has an entry; both students have confirmed they can explain every entry (checkbox list in `MEMORY.md`).

### T-806 Final QA — DONE (2026-11-22; `pytest`, `ruff`, AST rules guard, CSV/MD parity, splits, 14 final UIEB figures, demo script, and clean git status verified) — Depends: all
- **Steps:** fresh clone in a new folder; follow README; run `pytest -q`; run `scripts/demo.py`; check no forbidden imports (`tests/test_rules.py`); check repo size and `.gitignore`; confirm every number in README/VIVA_NOTES matches CSVs.
- **Acceptance:** everything passes; `MEMORY.md` status reflects `"Technically complete and evaluated on real UIEB"` once real UIEB experiments (`T-004`, `T-703..T-707`) are run.

---

## Parking lot (only after T-806, only with human approval)

- P-1 Adaptive clip limit from image statistics.
- P-2 Water-type detection (blue vs green) → parameter presets.
- P-3 Bilateral filter from scratch.
- P-4 EUVP/RUIE extra no-reference comparison.
- P-5 Before/after slider in the demo app.
