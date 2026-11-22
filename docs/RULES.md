# RULES — Operating Rules for the AI Coding Agent

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Doc version:** 1.0 (2026-11-21)
> **Applies to:** every task, every file, every session of the *Underwater Image Enhancement* project.
> **Priority:** if anything in another doc conflicts with this file, this file wins. If you think a rule is wrong, **stop and ask the human**; do not silently deviate.

---

## 0. Start-of-session checklist (do this every time)

1. Read `RULES.md` (this file), then `MEMORY.md` (current status, decisions, gotchas), then the relevant sections of `PRD.md`, `ARCHITECTURE.md`, `DESIGN.md`, and `TASKS.md`.
2. Find the **next unfinished task** in `TASKS.md` (lowest ID whose dependencies are done). Work on that task only.
3. State, in one or two sentences, which task you are doing and what "done" means for it (copy the acceptance criteria).
4. Mark the task `IN PROGRESS` in `TASKS.md`.

## 1. Mission and priorities

Build a classical (non-deep-learning) underwater image enhancement pipeline and a rigorous evaluation of it, as specified in `PRD.md`. Priorities, in order:

1. **Correctness and honesty** (real results, correct algorithms).
2. **Explainability** (two students must defend every line in a viva).
3. **Reproducibility** (same command → same numbers).
4. **Test coverage.**
5. **Speed** (only after 1–4).
6. **Polish** (only after all Must tasks are done).

## 2. Hard technical constraints

### 2.1 Allowed and forbidden libraries

| Allowed | Where |
|---|---|
| `numpy`, `scipy` (`ndimage`, `signal`, `stats`) | everywhere |
| `opencv-python` | **only** `imread`, `imwrite`, `cvtColor`, `resize`, `bilateralFilter` in the pipeline |
| `matplotlib`, `pandas`, `pyyaml`, `tqdm` | evaluation/reporting/config/CLI |
| `scikit-image` | **tests and validation only** (e.g., cross-check SSIM/PSNR) |
| `pytest` | tests |
| `streamlit` | `app/` only (optional) |

| **Forbidden** | Reason |
|---|---|
| `torch`, `tensorflow`, `keras`, `onnx*`, `cv2.dnn`, any pretrained model | project is classical DIP only |
| `cv2.createCLAHE`, `cv2.equalizeHist` in the proposed pipeline | CLAHE is a required custom algorithm (allowed only in `baselines.py` as a labelled library-reference baseline, and in tests) |
| `cv2.ximgproc.*` (e.g., guided filter), `cv2.xphoto.*`, `skimage.restoration`, `skimage.exposure.equalize_adapthist` | would replace required custom algorithms |
| `cv2.pyrDown`, `cv2.pyrUp` | we write our own pyramids |
| Network access at runtime, telemetry, auto-downloading datasets | offline, reproducible |

### 2.2 Custom-implementation list (MUST be written by us)

Red-channel compensation, gray-world, CLAHE, dark channel / background light / transmission / scene recovery, box filter and guided filter, the four weight maps and their normalisation, Gaussian and Laplacian pyramids, pyramid fusion, unsharp mask, MSE/PSNR/SSIM, UIQM (UICM, UISM, UIConM), UCIQE, entropy, average gradient.

### 2.3 Platform

Python ≥ 3.10, CPU only. Must run on **Windows, Linux and macOS**: use `pathlib`, never hard-code `/` or `\`; do not rely on `make`, bash or `sed` in the only path to run something (every `Makefile` target needs a `python -m uie ...` equivalent documented in the README).

## 3. Academic integrity and originality (critical)

The instructor disqualifies plagiarised code logic. Therefore:

- **Write the algorithms yourself from the equations** in `ARCHITECTURE.md` and the cited papers. Do **not** copy or adapt code from GitHub repositories, blog posts or other projects. If you recall a public implementation, do not reproduce it; derive your version from the maths.
- Every algorithm function has a docstring with: the equation(s), what each parameter does, a `References:` line (author, year), and a **`Viva notes:`** paragraph (2–5 sentences, plain English: what it does, why it exists, one trade-off).
- Comments explain *why*, in plain English. No obfuscated or "clever" one-liners. A third-year student must be able to read the function and explain it.
- Keep functions short (aim ≤ 40 lines); split long algorithms into named helpers that map to the numbered steps in `ARCHITECTURE.md`.
- Do not paste large blocks of text from papers. Paraphrase.

## 4. Honesty rules for results (critical)

- **Never invent, estimate, round-up or "expect" numbers.** Every number in `README.md`, `VIVA_NOTES.md`, `MEMORY.md` or figures must come from a CSV in `results/` produced by a real run. Write the run name and config hash next to it.
- If a result is bad, surprising or contradicts the hypothesis, **report it as is** and add a short analysis. A negative result with a clear explanation scores better than a hidden one.
- **No test-set tuning.** Parameters are chosen on `tune_100` only. `test_790` is touched only after `configs/final.yaml` is frozen (T-704) and is then evaluated once for the final table (re-runs only for bug fixes, logged in `MEMORY.md`).
- Don't change a metric's implementation after seeing results to make numbers look better. If a metric bug is found, fix it, re-run **all** methods, and log it.
- Synthetic images are for tests/dev only. Never use them in final tables.
- If something could not be run (e.g., dataset missing), say so explicitly; do not fabricate placeholders that look like real results.

## 5. Code style and structure

- Format with **black** (line length 100); lint-clean with **ruff** if available. No wildcard imports. Imports grouped: stdlib, third-party, local.
- **Type hints** on every public function; NumPy-style docstrings.
- Naming: `snake_case` functions/variables, `PascalCase` classes, `UPPER_CASE` constants. Names are descriptive (`red_channel_compensation`, not `rcc`).
- **No magic numbers** in algorithm code: parameters come from config or are named constants at module top with a comment citing the source (e.g., `UIQM_C1 = 0.0282  # Panetta et al. 2016`).
- Functions are **pure** (no mutation of arguments, no globals, no hidden state). Use `np.copy`/new arrays.
- Image conventions (see `ARCHITECTURE.md` §4) are mandatory: `float32`, RGB, [0,1], `(H, W, 3)`; clip at the end of each stage; `EPS = 1e-6` for denominators.
- No `print` in library code; use `logging`. CLI may print tables.
- No dead code, no commented-out experiments, no `TODO` without a matching task ID in `TASKS.md`.
- Public API changes need a Decision entry in `MEMORY.md`.

## 6. Testing rules

- Write tests **in the same task** as the code. A task without tests is not done.
- Run `pytest -q` before marking any task done; all tests must pass.
- Library cross-checks (skimage, OpenCV CLAHE) live **only in tests**, with tolerances stated and justified in a comment.
- Tests must be fast (< 30 s total for the unit suite) and deterministic (fixed seeds, small synthetic images ≤ 128×128).
- Add a regression test for every bug found.

## 7. Reproducibility rules

- All randomness uses the seed from config (`seed: 42`). Split files are committed.
- Every results folder contains `config_snapshot.yaml`, `config_hash.txt` and `run_info.json`.
- Pin dependencies after the first install (`requirements-lock.txt`).
- Evaluation runs are resumable and never overwrite a finished run; use a new run name (`<date>_<split>_<tag>`).

## 8. Git rules

- Small, focused commits. Message format: `<area>: <imperative summary>` (e.g., `udcp: add guided-filter refinement of transmission`). Reference task IDs in the body (`T-203`).
- Never commit datasets, large result images, `.venv`, or `__pycache__`. Commit: code, configs, docs, split files, tests, small final tables/figures (if the team decides).
- Do not rewrite history on shared branches.
- Do not commit secrets or personal data.

## 9. Workflow rules

1. **One task at a time**, in `TASKS.md` order unless dependencies allow otherwise and the human agrees.
2. Before coding a module, re-read its spec in `ARCHITECTURE.md`. Implement exactly the signatures and defaults specified.
3. After coding: tests green → visually inspect outputs on at least 3 contrasting images when the task changes pixels → update docs.
4. **After each task, update `MEMORY.md`:** status, decisions made (with reasons), gotchas found, and a 3–5 line **Viva summary** of what was built (what/why/trade-off). Mark the task `DONE` in `TASKS.md` with the date.
5. Do not skip ahead, do not start Phase 7 before Phases 1–6 pass their acceptance criteria.
6. Do not change the contracts in `ARCHITECTURE.md` silently. If a contract must change: write a Decision in `MEMORY.md` (what, why, alternatives), update `ARCHITECTURE.md`, then proceed.
7. Keep diffs focused: no drive-by refactors unrelated to the task.
8. If a task is bigger than expected, split it in `TASKS.md` (new IDs) and tell the human.

## 10. When you MUST stop and ask the human

- A dataset is missing or the folder layout differs from `ARCHITECTURE.md` §3.
- A metric's definition is ambiguous (UIQM/UCIQE conventions) and you cannot justify one choice from the paper structure.
- You would need a forbidden library or a network call.
- Two documents conflict.
- Results look implausible (e.g., PSNR > 40 dB between raw and enhanced, SSIM ≈ 1 everywhere, NaNs) — investigate first; then report.
- Anything that could change the scope in `PRD.md`.
- The human's instruction would violate §3 (originality) or §4 (honesty): explain and offer an alternative.

## 11. Definition of Done (for every task)

- [ ] Implementation matches the spec (signatures, defaults, conventions).
- [ ] Docstrings include equation, references and **Viva notes**.
- [ ] Unit tests added; `pytest -q` passes.
- [ ] Visual sanity check done when pixels change (3 contrasting images; no NaNs, no clipped-white or black frames).
- [ ] No forbidden library usage (run the import check in `tests/test_rules.py` if present).
- [ ] `TASKS.md` updated; `MEMORY.md` updated (status, decisions, gotchas, viva summary).
- [ ] Code formatted; no stray files.

## 12. Output and reporting rules

- Figures: follow `DESIGN.md` §3 (palette, sizes, naming, 300 dpi PNG). Every figure and table is generated by code from the CSVs, never edited by hand.
- Tables: `mean ± std` with 2–3 significant decimals, same decimals within a column; state the split and number of images.
- File naming: lowercase `snake_case`; run folders `YYYYMMDD_<split>_<tag>`.
- Always state the evaluation resolution rule (longest side ≤ 1024, `INTER_AREA`) and the UIEB-reference caveat (references are volunteer-selected outputs of other methods, not true ground truth) next to full-reference results.

## 12a. Performance rules

- Profile before optimising. Optimise only what the stage timers show to be slow.
- Never trade away correctness or readability for a speed-up smaller than ~20% unless the human asks.
- Report speed numbers measured serially on the same machine; state CPU model if available.

## 13. Security and privacy

- No secrets, tokens or personal data in the repo.
- No uploading images or results anywhere.
- The Streamlit demo (if built) must run locally only and must not persist uploaded images.

## 14. Communication style (agent ↔ humans)

- Be concise and concrete: what you did, what passed/failed, what you need.
- The humans are 3rd-year students: when you explain an algorithm, use plain English first, then the equation.
- If you are unsure, say so and give your best option with the reasoning.
- End each work session with: (a) what was completed, (b) test status, (c) next task ID, (d) anything blocked.

## 15. Quick reference: things that commonly go wrong

(Also tracked and extended in `MEMORY.md` → Gotchas.)

- OpenCV loads **BGR**; convert to RGB at load and back at save.
- OpenCV LAB on `float32` expects RGB in [0,1] and returns `L ∈ [0,100]`; on `uint8` it rescales differently. Don't mix.
- `uint8` arithmetic overflows silently; convert to `float32` before maths.
- Odd-sized images break naive pyramid code; `expand` must take the target shape.
- Dividing by `t` or by channel means without a floor produces `inf/NaN`.
- Median filtering a large image with a big kernel is slow; keep `ksize = 3`.
- SSIM must use the same window/sigma/data-range settings as the validation call.
- Don't average `psnr = inf` into means; cap and document.
