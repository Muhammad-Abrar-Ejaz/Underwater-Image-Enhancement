| Method | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ | UIQM ↑ | UCIQE ↑ | Entropy ↑ | Avg. Grad. ↑ | Time (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | – | – | – | 1.719 ± 0.556 | 0.376 ± 0.101 | 6.44 ± 0.65 | 0.0081 ± 0.0061 | **6 ± 3** |
| Hist. Eq. | – | – | – | *2.316 ± 0.439* | *0.475 ± 0.095* | **7.27 ± 0.65** | *0.0177 ± 0.0116* | 81 ± 25 |
| Gray-World | – | – | – | 1.858 ± 0.552 | 0.291 ± 0.100 | 6.44 ± 0.63 | 0.0096 ± 0.0070 | *56 ± 20* |
| CLAHE (ours) | – | – | – | 2.254 ± 0.507 | 0.395 ± 0.086 | 6.94 ± 0.57 | 0.0168 ± 0.0110 | 163 ± 55 |
| CLAHE (OpenCV, ref.) | – | – | – | 2.254 ± 0.507 | 0.395 ± 0.086 | 6.94 ± 0.57 | 0.0168 ± 0.0110 | 80 ± 25 |
| UDCP (ours) | – | – | – | 1.823 ± 0.552 | **0.588 ± 0.205** | 6.35 ± 0.75 | 0.0101 ± 0.0074 | 1367 ± 437 |
| GW + CLAHE | – | – | – | **2.364 ± 0.510** | 0.312 ± 0.083 | *6.94 ± 0.60* | **0.0188 ± 0.0121** | 222 ± 66 |
| **Proposed (fusion)** | – | – | – | 2.284 ± 0.483 | 0.310 ± 0.077 | 6.79 ± 0.64 | 0.0153 ± 0.0093 | 3812 ± 1194 |

> **Table caption:** Quantitative comparison on split `challenging` (`N = 60` images; config hash `09eda136ca`). All raw and reference images are resized identically so the longest side ≤ `1024` px (`cv2.INTER_AREA`, no upscaling) prior to processing. Best value per column is shown in **bold**, second-best in *italics*. **UIEB reference caveat:** UIEB reference images are human-selected outputs of existing enhancement methods rather than physically verified clean ground truth; full-reference metrics (`PSNR`, `SSIM`, `MSE`, where infinite `PSNR` is capped at `100` dB) therefore measure agreement with the selected UIEB references rather than physical scene restoration. Paired Wilcoxon p-values in `stats.csv` are descriptive.
