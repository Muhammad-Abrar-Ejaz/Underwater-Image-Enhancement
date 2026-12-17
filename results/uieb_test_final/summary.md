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

> **Table caption:** Quantitative comparison on split `test` (`N = 790` images; config hash `09eda136ca`). All raw and reference images are resized identically so the longest side ≤ `1024` px (`cv2.INTER_AREA`, no upscaling) prior to processing. Best value per column is shown in **bold**, second-best in *italics*. **UIEB reference caveat:** UIEB reference images are human-selected outputs of existing enhancement methods rather than physically verified clean ground truth; full-reference metrics (`PSNR`, `SSIM`, `MSE`, where infinite `PSNR` is capped at `100` dB) therefore measure agreement with the selected UIEB references rather than physical scene restoration. Paired Wilcoxon p-values in `stats.csv` are descriptive.
