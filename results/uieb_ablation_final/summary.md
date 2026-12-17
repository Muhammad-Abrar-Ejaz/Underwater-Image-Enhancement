| Method | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ | UIQM ↑ | UCIQE ↑ | Entropy ↑ | Avg. Grad. ↑ | Time (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Proposed (fusion)** | 17.87 ± 2.66 | 0.808 ± 0.078 | 0.0196 ± 0.0134 | 2.844 ± 0.339 | 0.363 ± 0.088 | 7.20 ± 0.42 | 0.0287 ± 0.0133 | 3490 ± 2451 |
| Abl: Average Blend | 17.84 ± 2.71 | *0.810 ± 0.079* | 0.0200 ± 0.0144 | 2.820 ± 0.349 | 0.374 ± 0.089 | 7.21 ± 0.41 | 0.0279 ± 0.0132 | 2645 ± 1838 |
| Abl: Naive Weighted Blend | 17.86 ± 2.65 | 0.805 ± 0.080 | 0.0197 ± 0.0134 | 2.826 ± 0.335 | 0.359 ± 0.088 | 7.17 ± 0.43 | 0.0275 ± 0.0128 | 2675 ± 1856 |
| Abl: No CLAHE Branch (UDCP only) | 14.52 ± 2.46 | 0.702 ± 0.106 | 0.0411 ± 0.0236 | 2.664 ± 0.394 | **0.497 ± 0.136** | 7.01 ± 0.46 | 0.0227 ± 0.0111 | *1792 ± 1268* |
| Abl: No Denoise | *18.02 ± 2.76* | **0.844 ± 0.071** | *0.0192 ± 0.0135* | 2.895 ± 0.318 | 0.372 ± 0.088 | *7.27 ± 0.42* | **0.0483 ± 0.0269** | 3031 ± 2157 |
| Abl: No Gray-World | **18.15 ± 2.59** | 0.807 ± 0.077 | **0.0184 ± 0.0130** | 2.798 ± 0.350 | *0.425 ± 0.097* | 7.20 ± 0.41 | 0.0283 ± 0.0134 | 3381 ± 2378 |
| Abl: No Red-Comp. | 16.85 ± 3.10 | 0.772 ± 0.101 | 0.0267 ± 0.0220 | **2.945 ± 0.355** | 0.395 ± 0.091 | 7.19 ± 0.41 | 0.0314 ± 0.0145 | 3404 ± 2399 |
| Abl: No Sharpen | 17.90 ± 2.68 | 0.801 ± 0.089 | 0.0195 ± 0.0134 | 2.707 ± 0.364 | 0.346 ± 0.084 | 7.13 ± 0.41 | 0.0214 ± 0.0097 | 3365 ± 2363 |
| Abl: No UDCP Branch (CLAHE only) | 17.08 ± 2.70 | 0.782 ± 0.079 | 0.0235 ± 0.0152 | *2.921 ± 0.322* | 0.325 ± 0.080 | **7.37 ± 0.40** | *0.0333 ± 0.0153* | **865 ± 579** |

> **Table caption:** Quantitative comparison on split `test` (`N = 790` images; config hash `09eda136ca`). All raw and reference images are resized identically so the longest side ≤ `1024` px (`cv2.INTER_AREA`, no upscaling) prior to processing. Best value per column is shown in **bold**, second-best in *italics*. **UIEB reference caveat:** UIEB reference images are human-selected outputs of existing enhancement methods rather than physically verified clean ground truth; full-reference metrics (`PSNR`, `SSIM`, `MSE`, where infinite `PSNR` is capped at `100` dB) therefore measure agreement with the selected UIEB references rather than physical scene restoration. Paired Wilcoxon p-values in `stats.csv` are descriptive.
