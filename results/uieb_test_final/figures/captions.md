# Figure Captions — Run `uieb_test_final` (config hash `09eda136ca`)

## F01 — `fig01_pipeline_block_diagram.png`

Figure 1: Four-stage classical Digital Image Processing architecture for underwater image enhancement: preprocessing (median denoising, red-channel compensation, gray-world), parallel branches (Branch A: custom CIE-LAB CLAHE + gamma; Branch B: UDCP dehazing + O(N) guided filter), four-weight multi-scale Laplacian pyramid fusion, and unsharp-mask sharpening.

## F02 — `fig02_qualitative_grid.png`

Figure 2: Qualitative comparison across 6 showcase scenes (columns: Raw, Hist. Eq., Gray-World, CLAHE, UDCP, Proposed, Reference; config hash `09eda136ca`).

## F03 — `fig03_stage_strip.png`

Figure 3: Stage-by-stage progression on `872_img_` (Input → Denoised → Red-compensated → Gray-world → Branch A → Branch B → Fused → Sharpened; config hash `09eda136ca`).

## F04 — `fig04_branches_and_weights.png`

Figure 4: Branch A (top) and Branch B (bottom) with their four individual feature weight maps (Laplacian contrast, local contrast, saliency, exposedness) and normalised weights W̄_A, W̄_B on `872_img_` (`09eda136ca`).

## F05 — `fig05_transmission_and_dark_channel.png`

Figure 5: Underwater Dark Channel Prior (UDCP) stages on `518_img_`: colour-corrected input, G/B dark channel, raw transmission, guided-filter refined transmission, and dehazed output (`09eda136ca`).

## F06 — `fig06_histograms.png`

Figure 6: RGB channel intensity distributions before (top) and after (bottom) enhancement across three scenes, showing red-channel recovery and dynamic range expansion (config hash `09eda136ca`).

## F07 — `fig07_metric_bars.png`

Figure 7: Mean ± 1 SD of PSNR (↑), SSIM (↑), UIQM (↑), and UCIQE (↑) across baselines and proposed method on `test` (`N = 790`, config hash `09eda136ca`). UIEB references are human-selected method outputs.

## F08 — `fig08_winrate.png`

Figure 8: Percentage of images on split `test` where the proposed fusion pipeline outperforms each baseline on PSNR, SSIM, UIQM, and UCIQE (dashed line marks 50% parity; config hash `09eda136ca`).

## F09 — `fig09_ablation.png`

Figure 9: Ablation study on split `test` showing signed metric deltas (`Variant - Proposed`) when removing or replacing one stage at a time (negative bars in orange indicate that removing the component degrades performance; config hash `09eda136ca`).

## F10 — `fig10_sweeps.png`

Figure 10: One-at-a-time parameter sweeps on the tuning split (solid orange: quality metric; dotted grey: runtime in ms; vertical dashed blue line: chosen default parameter; config hash `09eda136ca`).

## F11 — `fig11_quality_vs_time.png`

Figure 11: Quality-versus-runtime trade-off scatter plot and Pareto frontier across methods on split `test` (config hash `09eda136ca`).

## F12 — `fig12_timing_stages.png`

Figure 12: Stacked per-stage execution time (median ms, serial CPU execution) at longest side 256, 512, 768, and 1024 px (config hash `09eda136ca`).

## F13 — `fig13_failure_cases.png`

Figure 13: Analysis of classical pipeline limitations: backscatter over-brightening in CLAHE, low-light darkening in UDCP, chromatic shifts under asymmetric B, and unsharp-mask highlight clipping (`09eda136ca`).

## F14 — `fig14_challenging_set.png`

Figure 14: Qualitative enhancement on 6 reference-free scenes (top: Raw input; bottom: Proposed fusion output; config hash `09eda136ca`).
