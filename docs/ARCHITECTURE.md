# ARCHITECTURE — Underwater Image Enhancement

> **Refined specification note:** This document retains the detailed implementation contract from the supplied Claude draft.
> Cross-document usage, source provenance, and unresolved decisions are governed by the package `README.md` and `docs/DECISIONS_AND_ASSUMPTIONS.md`.


> **Doc version:** 1.0 (2026-11-21)
> **Audience:** the AI coding agent (Antigravity) and the two students.
> **Contract:** function names, file paths, defaults and conventions in this file are the project contract. If you must change one, log a Decision in `MEMORY.md` first.

---

## 1. System overview

```
                         ┌──────────────────────────── PREPROCESSING ────────────────────────────┐
 raw RGB  ──►  load ──►  │ denoise (median) ─► red-channel compensation ─► gray-world balance     │
 (uint8)      resize     └────────────────────────────────────────┬───────────────────────────────┘
              float32                                             │ colour-corrected image  C
                                      ┌───────────────────────────┴──────────────────────────┐
                                      ▼                                                      ▼
                         ┌──── ENHANCEMENT: BRANCH A ────┐                      ┌──── ENHANCEMENT: BRANCH B ────┐
                         │ CLAHE on L of CIE-LAB + gamma │                      │ UDCP dehazing (G,B dark chan.) │
                         │ (custom, tile LUT + bilinear) │                      │ + custom guided filter         │
                         └───────────────┬───────────────┘                      └───────────────┬───────────────┘
                                         │ I_A                                                  │ I_B
                                         ▼                                                      ▼
                         ┌─────────────── FEATURE EXTRACTION & FUSION ───────────────────────────┐
                         │ weight maps per input: Laplacian contrast, local contrast, saliency,   │
                         │ exposedness  ─► normalise ─► Gaussian pyramids of weights              │
                         │ Laplacian pyramids of inputs ─► per-level blend ─► collapse            │
                         └───────────────────────────────┬───────────────────────────────────────┘
                                                         ▼
                                              unsharp-mask sharpening ─► ENHANCED OUTPUT
                                                         │
                         ┌──────────────────────── EVALUATION ───────────────────────────────────┐
                         │ full-ref: MSE / PSNR / SSIM (vs UIEB reference)                        │
                         │ no-ref:   UIQM / UCIQE / entropy / average gradient                    │
                         │ time per stage │ baselines │ ablation │ sweeps │ statistics │ figures  │
                         └────────────────────────────────────────────────────────────────────────┘
```

Single-image, CPU-only, deterministic. Both branches start from the **same** colour-corrected image `C`.

## 2. Tech stack

| Purpose | Library | Allowed inside the proposed pipeline? |
|---|---|---|
| Arrays, all custom maths | `numpy` | Yes |
| Min/uniform/gaussian/median/convolve filters, stats tests | `scipy` (`scipy.ndimage`, `scipy.signal`, `scipy.stats`) | Yes (primitive filters only) |
| I/O, colour conversion, resize | `opencv-python` (`cv2`) | Only `imread`, `imwrite`, `cvtColor`, `resize`, `bilateralFilter` |
| Plots | `matplotlib` | Reporting only |
| Tables, CSV | `pandas` | Evaluation only |
| Config | `pyyaml` | Yes |
| Progress bars | `tqdm` | Yes |
| Tests | `pytest` | Tests only |
| Metric cross-checks | `scikit-image` | **Tests and validation only** |
| Optional demo | `streamlit` | `app/` only |

Python ≥ 3.10. Minimum versions for `requirements.txt`: numpy ≥ 1.26, scipy ≥ 1.11, opencv-python ≥ 4.8, matplotlib ≥ 3.8, pandas ≥ 2.1, scikit-image ≥ 0.22, pyyaml ≥ 6, tqdm ≥ 4.66, pytest ≥ 8. After the first successful install, freeze actual versions into `requirements-lock.txt`.

**Forbidden:** `torch`, `tensorflow`, `keras`, `onnx*`, `cv2.dnn`, `cv2.xphoto`, `cv2.ximgproc`, `skimage.exposure.equalize_adapthist`, `skimage.restoration`, `cv2.createCLAHE`/`cv2.equalizeHist` inside the proposed pipeline (allowed only in `baselines.py` for the labelled library-reference baseline and in tests), `cv2.pyrDown`/`cv2.pyrUp` (we write our own pyramids).

## 3. Repository layout

```
underwater-image-enhancement/
├── README.md
├── requirements.txt                 # minimum versions
├── requirements-lock.txt            # frozen after first install
├── pyproject.toml                   # package metadata + black/pytest config
├── .gitignore                       # data/, results/, __pycache__/, .venv/, *.npy
├── Makefile                         # optional convenience; every target also has a python equivalent
├── docs/
│   ├── PRD.md  ARCHITECTURE.md  RULES.md  DESIGN.md  TASKS.md  MEMORY.md
│   └── VIVA_NOTES.md                # written during T-805
├── configs/
│   ├── default.yaml                 # initial defaults (section 6)
│   └── final.yaml                   # frozen after tuning (T-704)
├── data/                            # NOT committed
│   ├── raw/UIEB/
│   │   ├── raw-890/                 # 890 raw images
│   │   ├── reference-890/           # 890 reference images, same file names
│   │   └── challenging-60/          # 60 challenging images (no references)
│   ├── raw/EUVP/ , raw/RUIE/        # optional
│   ├── splits/                      # COMMITTED: tune_100.txt, test_790.txt, challenging_60.txt
│   └── synthetic/                   # generated fixtures for dev/tests
├── src/uie/
│   ├── __init__.py
│   ├── __main__.py                  # python -m uie ...
│   ├── cli.py                       # argparse commands
│   ├── config.py                    # dataclasses, load_config, config_hash
│   ├── io_utils.py                  # load/save/resize/pairs
│   ├── color.py                     # thin wrappers: rgb<->lab, luminance
│   ├── preprocessing/
│   │   ├── denoise.py
│   │   └── color_correction.py      # red_channel_compensation, gray_world
│   ├── enhancement/
│   │   ├── clahe.py                 # clahe_gray, clahe_lab, apply_gamma
│   │   ├── guided_filter.py         # box_filter, guided_filter
│   │   └── udcp.py                  # dark channel, background light, transmission, recover
│   ├── fusion/
│   │   ├── weights.py               # 4 weight maps + normalisation
│   │   ├── pyramids.py              # gaussian/laplacian pyramid, expand, collapse
│   │   ├── fusion.py                # fuse_pyramid, fuse_naive
│   │   └── sharpen.py               # unsharp_mask
│   ├── pipeline.py                  # UnderwaterEnhancer
│   ├── baselines.py                 # method registry
│   ├── metrics/
│   │   ├── fullref.py               # mse, psnr, ssim
│   │   ├── noref.py                 # uiqm, uciqe, entropy, average_gradient
│   │   └── timing.py                # Timer, benchmark helpers
│   └── evaluation/
│       ├── runner.py                # evaluate(methods, split) -> DataFrame/CSV
│       ├── sweep.py                 # one-at-a-time parameter sweeps
│       ├── ablation.py
│       ├── stats.py                 # summaries, win-rate, Wilcoxon
│       └── report.py                # figures + markdown tables
├── scripts/
│   ├── make_splits.py
│   ├── make_synthetic.py            # synthetic underwater degradation (dev/tests only)
│   └── check_dataset.py
├── app/streamlit_app.py             # optional demo
├── notebooks/demo.ipynb             # optional
├── tests/
│   ├── conftest.py                  # synthetic fixtures
│   ├── test_io.py test_preprocessing.py test_clahe.py test_guided_filter.py
│   ├── test_udcp.py test_pyramids.py test_weights.py test_fusion.py
│   ├── test_pipeline.py test_metrics.py test_config.py test_cli.py
└── results/                         # NOT committed (except small final tables/figures if the team decides)
    └── <run_name>/
        ├── config_snapshot.yaml  config_hash.txt
        ├── metrics_raw.csv  summary.csv  summary.md
        ├── images/<method>/<image_id>.png
        └── figures/
```

## 4. Global conventions (apply to every module)

1. **Image representation:** `np.ndarray`, dtype `float32`, shape `(H, W, 3)`, channel order **RGB**, values in **[0, 1]**, C-contiguous. `uint8` exists only at I/O boundaries and inside histogram-based code (CLAHE) and metrics that require 0–255.
2. **Grayscale / single-channel maps:** shape `(H, W)`, `float32`.
3. **Pure functions:** never mutate inputs; return new arrays. No global state; no hidden randomness.
4. **Clipping:** every stage that can leave [0,1] ends with `np.clip(x, 0.0, 1.0)`.
5. **Numerical safety:** use `EPS = 1e-6` for denominators; never divide by a raw array without a floor.
6. **OpenCV LAB (float32):** input must be RGB `float32` in [0,1]; output `L ∈ [0,100]`, `a,b ∈ ≈[−127,127]`. Convert `L` to 0–255 for histogram work via `L * 2.55`.
7. **Resolution rule:** raw image and reference are resized *identically* (longest side ≤ `io.max_side`, `cv2.INTER_AREA`, no upscaling) **before** any processing. All metrics are computed at this processed resolution.
8. **Randomness:** only splits and synthetic data use RNG. Seed from config (`seed: 42`).
9. **Type hints and NumPy-style docstrings** everywhere. Each algorithm function's docstring contains: equation(s), parameters, a `References:` line, and a short `Viva notes:` paragraph.

## 5. Module specifications

### 5.1 `io_utils.py`

```python
def load_image(path: str | Path) -> np.ndarray                       # float32 RGB [0,1]; raises FileNotFoundError/ValueError
def save_image(path: str | Path, img: np.ndarray) -> None            # clip, round, uint8, RGB->BGR, imwrite; creates parent dirs
def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray    # INTER_AREA, never upscales
def to_uint8(img: np.ndarray) -> np.ndarray                          # round(clip(x,0,1)*255)
def to_float(img_u8: np.ndarray) -> np.ndarray                       # /255, float32
def load_pair(raw_path, ref_path, max_side) -> tuple[np.ndarray, np.ndarray]
    # if shapes differ, resize ref to raw's shape first; then apply resize_max_side to BOTH with the same scale
def list_split(split_file: str | Path, root: str | Path) -> list[str]  # image ids (file names) from a split file
```

Edge cases: grayscale or RGBA inputs → convert to 3-channel RGB; unreadable files raise a clear error that the batch runner catches, logs and counts.

### 5.2 Preprocessing

**`preprocessing/denoise.py`**

```python
def denoise(img, method: str = "median", ksize: int = 3) -> np.ndarray
```
- `"median"`: `scipy.ndimage.median_filter(channel, size=ksize, mode="reflect")` per channel. Removes marine snow (bright specks) and impulse noise while preserving edges.
- `"bilateral"`: `cv2.bilateralFilter` on uint8 (`d=5, sigmaColor=25, sigmaSpace=5`). Slower, edge-preserving.
- `"none"`: identity.

**`preprocessing/color_correction.py`**

```python
def red_channel_compensation(img, alpha=1.0, only_if_deficient=True, compensate_blue=False) -> np.ndarray
```
Equation (Ancuti et al.):
```
Ir' = Ir + alpha * (mean(Ig) - mean(Ir)) * (1 - Ir) * Ig
```
- `(mean(Ig) − mean(Ir))`: how much red was lost relative to green (green is best preserved underwater).
- `(1 − Ir)`: stops already-bright red pixels saturating.
- `· Ig`: adds red only where there is real signal, so noise in dark areas is not amplified.
- If `only_if_deficient` and `mean(Ir) >= mean(Ig)`, return the image unchanged (avoids over-reddening already warm images).
- If `compensate_blue` (turbid green water): `Ib' = Ib + alpha * (mean(Ig) - mean(Ib)) * (1 - Ib) * Ig`, applied only when `mean(Ib) < mean(Ig)`. Default off.
- Clip to [0,1].

```python
def gray_world(img) -> np.ndarray
```
- Per-channel means `m_c`; target gray `g = mean(m_R, m_G, m_B)`; scale `k_c = g / max(m_c, EPS)`; `out_c = clip(img_c * k_c, 0, 1)`.
- Assumption: the average colour of a natural scene is gray. Fails when one colour truly dominates, which is why red compensation runs first.

### 5.3 Enhancement — Branch A (CLAHE)

**`enhancement/clahe.py`** (custom — no `cv2.createCLAHE`)

```python
def clahe_gray(img_u8: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int,int] = (8,8)) -> np.ndarray  # uint8 (H,W)
def clahe_lab(img: np.ndarray, clip_limit=2.0, tile_grid=(8,8)) -> np.ndarray     # float32 RGB in/out
def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray                        # img ** gamma
```

`clahe_gray` algorithm (write it exactly in these steps so it can be explained in the viva):

1. **Pad** (reflect) so `H` and `W` are divisible by `tile_grid` → tile size `(ht, wt)`. Remember the padding to crop at the end.
2. **For each tile `(i, j)`:**
   - `hist = np.bincount(tile.ravel(), minlength=256)`
   - `clip_abs = max(1, int(clip_limit * ht * wt / 256))` (OpenCV semantics: clip limit is a multiple of the average bin count)
   - `excess = sum(max(hist − clip_abs, 0))`; `hist = minimum(hist, clip_abs)`
   - Redistribute: `hist += excess // 256`; then add `1` to the first `excess % 256` bins.
   - `cdf = cumsum(hist)`; `lut[i, j, :] = round(cdf * 255 / (ht * wt))`, clipped to 0–255.
3. **Interpolate** (this removes visible tile borders). For every pixel `(y, x)` with grey value `p`:
   - Tile-centre coordinates: `ty = (y + 0.5) / ht − 0.5`, `tx = (x + 0.5) / wt − 0.5`
   - `i0 = floor(ty)`, `i1 = i0 + 1`, `wy = ty − i0`; clamp `i0, i1` to `[0, n_ty−1]` and `wy` to `[0,1]`; same for `x`.
   - `out = (1−wy)(1−wx)·lut[i0,j0,p] + (1−wy)·wx·lut[i0,j1,p] + wy(1−wx)·lut[i1,j0,p] + wy·wx·lut[i1,j1,p]`
   - Vectorise with fancy indexing: precompute `i0, i1, wy` as `(H,1)` arrays and `j0, j1, wx` as `(1,W)`, `p` as `(H,W)`.
4. Crop padding, round, return `uint8`.

`clahe_lab`: RGB → LAB (`cv2.cvtColor`, float32) → `L8 = round(clip(L*2.55, 0, 255))` → `clahe_gray` → `L' = L8 / 2.55` → LAB → RGB → clip. Only `L` changes, so hue is preserved.

Parameters and trade-off: higher `clip_limit` → more local contrast and more noise amplification; smaller tiles → more local adaptation and more risk of blotchy artefacts.
`apply_gamma`: `gamma < 1` brightens, `gamma > 1` darkens.

### 5.4 Enhancement — Branch B (UDCP)

**`enhancement/guided_filter.py`**

```python
def box_filter(x: np.ndarray, radius: int) -> np.ndarray
def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray
```
- `box_filter`: mean over a `(2r+1)×(2r+1)` window, **O(N)** using cumulative sums along each axis (as in He et al.'s reference MATLAB). Normalise by the per-pixel window count so borders are handled correctly (compute `N = box_sum(ones)`).
- `guided_filter` (He et al., 2010/2013), single-channel gray guide `I` and source `p`:
```
mean_I = box(I)          mean_p = box(p)
corr_I = box(I*I)        corr_Ip = box(I*p)
var_I  = corr_I − mean_I²
cov_Ip = corr_Ip − mean_I*mean_p
a = cov_Ip / (var_I + eps)
b = mean_p − a*mean_I
q = box(a)*I + box(b)
```
Behaviour: where the guide has strong edges (`var_I >> eps`) → `a ≈ cov/var`, edges preserved; in flat regions (`var_I << eps`) → `a ≈ 0`, output ≈ local mean (smoothing).

**`enhancement/udcp.py`**

```python
def dark_channel_gb(img, patch: int) -> np.ndarray
def estimate_background_light(img, dark, top_percent: float = 0.1, method: str = "brightest") -> np.ndarray  # shape (3,)
def estimate_transmission(img, B, patch: int, omega: float) -> np.ndarray
def refine_transmission(img, t, radius: int, eps: float) -> np.ndarray
def recover_scene(img, t, B, t0: float) -> np.ndarray
def udcp_dehaze(img, cfg) -> tuple[np.ndarray, dict]    # returns J and {"dark":..., "B":..., "t_raw":..., "t":...}
```

1. **Dark channel (G and B only, because red is already absorbed and would be mistaken for thick haze):**
   `m(x) = min(I_G(x), I_B(x))`; `dark(x) = minimum_filter(m, size=patch, mode="nearest")`.
2. **Background light `B`:** take the top `top_percent`% brightest pixels of `dark` (use `np.argpartition`; at least 1 pixel). Among those candidates choose the one whose input colour has the highest `R+G+B` (`method="brightest"`) or average the candidates' colours (`method="mean"`). `B = img[that pixel]`; clamp each component to `[0.05, 1.0]`.
3. **Raw transmission:** `t_raw(x) = 1 − omega * minimum_filter(min(I_G/B_G, I_B/B_B), size=patch)`, clipped to [0,1]. `omega < 1` keeps a trace of haze so the result looks natural.
4. **Refine:** `radius = max(4, round(guided_radius_frac * max(H, W)))`; `t = guided_filter(gray(img), t_raw, radius, guided_eps)`; clip to [0,1]. This removes the blocky halos of patch-wise minimum filtering.
5. **Recover:** `J_c = (I_c − B_c) / max(t, t0) + B_c` for all three channels (same `t`), clip to [0,1]. `t0` stops division by tiny values from blowing up noise.
6. Optional `post_stretch` (default off): per-channel 1–99 percentile stretch.

Trade-offs: larger `patch` → more robust `t` but more halos; smaller `patch` → risk of over-saturation; larger `omega` → stronger haze removal and more risk of dark, over-saturated output; larger guided radius → smoother `t` and slower.

### 5.5 Feature extraction and fusion

**`fusion/weights.py`** — computed on each input image `I_k` (`k = A, B`). `L` = luminance `0.299R + 0.587G + 0.114B`.

```python
def weight_laplacian_contrast(L) -> np.ndarray   # |conv(L, [[0,1,0],[1,-4,1],[0,1,0]])|
def weight_local_contrast(L) -> np.ndarray       # |L − binomial5x5_blur(L)|   (kernel [1,4,6,4,1]/16 separable)
def weight_saliency(img) -> np.ndarray           # frequency-tuned: ||Lab_mean − Lab_blurred(x)||₂
def weight_exposedness(L, sigma=0.25) -> np.ndarray   # exp(−(L − 0.5)² / (2σ²))
def combine_weights(maps: list[np.ndarray], coeffs) -> np.ndarray
def normalize_weights(W: list[np.ndarray], delta=0.1) -> list[np.ndarray]
```
- Each map is scaled to [0,1] by dividing by its max (floor `EPS`) before combining.
- `W_k = c1·W_lap + c2·W_lc + c3·W_sal + c4·W_exp` (all `c = 1.0` by default).
- Normalisation per pixel over the `K` inputs: `W̄_k = (W_k + delta) / (Σ_k W_k + K·delta)` → weights sum to 1 at every pixel; `delta` keeps the result defined where all weights are ~0.
- Saliency: convert to LAB (float), `mean` over image per channel, blur the LAB image with the binomial kernel, `S = sqrt(ΔL² + Δa² + Δb²)`.

**`fusion/pyramids.py`** (custom; no `cv2.pyrDown/pyrUp`)

```python
KERNEL_1D = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
def blur_binomial(img) -> np.ndarray                              # separable via scipy.ndimage.convolve1d, mode="reflect"
def downsample(img) -> np.ndarray                                  # blur then [::2, ::2]
def expand(img, out_shape) -> np.ndarray                           # zero-insert to out_shape, blur, multiply by 4
def gaussian_pyramid(img, levels) -> list[np.ndarray]
def laplacian_pyramid(img, levels) -> list[np.ndarray]             # L_i = G_i − expand(G_{i+1}, shape(G_i)); last = G_last
def collapse(lap_pyr) -> np.ndarray                                # from coarsest: x = L_last; x = expand(x) + L_i ...
```
- `expand` takes `out_shape` explicitly so odd image sizes work.
- Works for 2-D and 3-D arrays (blur applies to spatial axes only).
- **Exact reconstruction property:** `collapse(laplacian_pyramid(x)) == x` to float precision (test it).
- `levels` is capped: `levels_eff = min(levels, floor(log2(min(H, W))) − 3)`, at least 1.

**`fusion/fusion.py`**

```python
def fuse_pyramid(inputs: list[np.ndarray], weights: list[np.ndarray], levels: int) -> np.ndarray
def fuse_naive(inputs, weights) -> np.ndarray       # sum_k W̄_k * I_k at full resolution (ablation)
def fuse_average(inputs) -> np.ndarray              # plain mean of inputs (ablation)
```
- `fuse_pyramid`: for each input `k` and colour channel: `LP_k = laplacian_pyramid(I_k, levels)`; for each weight map `GP_k = gaussian_pyramid(W̄_k, levels)`; per level `R_l = Σ_k GP_k[l][..., None] · LP_k[l]`; output `= clip(collapse(R), 0, 1)`.
- Why a pyramid: blending with sharp weight maps directly causes halos and seams. Low frequencies blend over wide transitions, high frequencies over narrow ones.

**`fusion/sharpen.py`**

```python
def unsharp_mask(img, sigma=2.0, amount=0.5) -> np.ndarray     # clip(img + amount * (img − gaussian_filter(img, sigma)))
```
Use `scipy.ndimage.gaussian_filter` on the two spatial axes only (`sigma=(s, s, 0)`).

### 5.6 `pipeline.py`

```python
@dataclass
class EnhanceResult:
    output: np.ndarray
    intermediates: dict[str, np.ndarray]    # only populated when requested
    timings_ms: dict[str, float]
    info: dict                              # e.g. background light B, levels used, stages skipped

class UnderwaterEnhancer:
    def __init__(self, cfg: PipelineConfig): ...
    def enhance(self, img: np.ndarray, return_intermediates: bool = False) -> EnhanceResult
    @classmethod
    def from_yaml(cls, path) -> "UnderwaterEnhancer"
```
Stage order and intermediate keys:

| Order | Stage key | Config switch |
|---|---|---|
| 1 | `denoised` | `preprocess.denoise.enabled` |
| 2 | `red_compensated` | `preprocess.red_compensation.enabled` |
| 3 | `color_corrected` (gray-world) | `preprocess.gray_world.enabled` |
| 4a | `branch_clahe` | `enhance.clahe.enabled` |
| 4b | `branch_udcp` (+ `transmission`, `dark_channel`) | `enhance.udcp.enabled` |
| 5 | `weights_A`, `weights_B` (normalised) | part of fusion |
| 6 | `fused` | `fusion.enabled`, `fusion.mode` |
| 7 | `sharpened` (= `output`) | `sharpen.enabled` |

Rules: if only one branch is enabled, fusion is skipped and that branch feeds sharpening; if neither branch is enabled, the colour-corrected image is the output. If `fusion.enabled` is false but both branches are enabled, use `fusion.mode` (`average`). Timing uses `time.perf_counter()` around each stage.

### 5.7 `baselines.py`

Registry `METHODS: dict[str, Callable[[np.ndarray], np.ndarray]]`, each taking and returning float32 RGB:

| Key | Description |
|---|---|
| `raw` | identity |
| `he_global` | global histogram equalisation on the L channel (custom, simple) |
| `gray_world` | gray-world only |
| `clahe_only` | our custom CLAHE-LAB on the raw image |
| `udcp_only` | our UDCP on the raw image |
| `gw_clahe` | gray-world then CLAHE-LAB |
| `opencv_clahe` | `cv2.createCLAHE` on L — **library reference only**, labelled as such in every table |
| `proposed` | the full pipeline from the active config |
| `abl_*` | ablation variants (see 5.9), generated by flipping config switches |

### 5.8 Metrics

All metric functions take `uint8` or float images and convert internally. Inputs are RGB.

**`metrics/fullref.py`**
```python
def mse(a, b) -> float                          # on 0–255 float64, mean over all pixels and channels
def psnr(a, b, data_range=255.0) -> float       # 10*log10(R² / MSE); return inf if MSE==0 (cap at 100 when averaging and say so)
def ssim(a, b, data_range=255.0, win=11, sigma=1.5, k1=0.01, k2=0.03) -> float
```
SSIM: Gaussian-weighted local means, variances and covariance via `scipy.ndimage.gaussian_filter(…, sigma=1.5, truncate=3.5)` (≈ 11×11); per-channel SSIM map averaged over pixels; mean over channels. `C1 = (k1·R)²`, `C2 = (k2·R)²`. Validate against `skimage.metrics.structural_similarity(channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=255)` in tests (tolerance ≈ 1e-3).

**`metrics/noref.py`**
```python
def uiqm(img) -> dict   # keys: uicm, uism, uiconm, uiqm
def uciqe(img) -> float
def entropy(img) -> float            # Shannon entropy (bits) of the 256-bin grayscale histogram
def average_gradient(img) -> float   # mean of sqrt((gx² + gy²) / 2) on grayscale
```
- **UIQM** (Panetta et al., 2016): `UIQM = c1·UICM + c2·UISM + c3·UIConM`, `c1 = 0.0282, c2 = 0.2953, c3 = 3.5753`.
  - **UICM:** `RG = R − G`, `YB = (R + G)/2 − B`; asymmetric alpha-trimmed mean/variance (trim 10% each side) per opponent channel: `UICM = −0.0268·sqrt(μ_RG² + μ_YB²) + 0.1586·sqrt(σ_RG² + σ_YB²)`.
  - **UISM:** Sobel edge map per channel (`scipy.ndimage.sobel`), multiply with the channel, then EME over 8×8 blocks (`EME = (2/(k1k2)) Σ log(Imax/Imin)` with a floor on `Imin`), combined with weights `0.299, 0.587, 0.114` for R, G, B.
  - **UIConM:** `logAMEE` on the intensity image over 8×8 blocks using PLIP operations (`γ = 1026`).
  - **Convention warning:** public implementations differ in details (log base, block handling, scaling). Follow the paper's structure and the widely used reference implementation's behaviour, **document the exact convention in `MEMORY.md`, and use it identically for every method.** Absolute values are only comparable inside our own tables.
- **UCIQE** (Yang & Sowmya, 2015): `UCIQE = 0.4680·σ_c + 0.2745·con_l + 0.2576·μ_s` in CIELab: `σ_c` = std of chroma `C = sqrt(a² + b²)`, `con_l` = contrast of luminance (top 1% minus bottom 1% of `L`), `μ_s` = mean saturation. State the normalisation (L, a, b scaled to [0,1] or not; saturation definition) in `MEMORY.md` and keep it fixed.

**`metrics/timing.py`:** `Timer` context manager; `benchmark(fn, img, repeats=3, warmup=1)` returns median ms; per-stage times from `EnhanceResult.timings_ms`; resolution benchmark at longest side `{256, 512, 768, 1024}`.

### 5.9 Evaluation (`evaluation/`)

**`runner.py`**
```python
def evaluate(methods: list[str], split: str, cfg: PipelineConfig, out_dir: Path,
             save_outputs: str = "showcase", workers: int = 1, resume: bool = True) -> pd.DataFrame
```
- For each image id in the split: `load_pair` (or `load_image` for `challenging_60`), run each method, compute metrics, append one row.
- Row schema (`metrics_raw.csv`): `run_name, split, image_id, method, mse, psnr, ssim, uicm, uism, uiconm, uiqm, uciqe, entropy, avg_gradient, time_ms, status, error`.
- For `challenging_60`, full-reference columns are empty.
- **Resume:** skip `(image_id, method)` pairs already in the CSV. **Failures** are logged with `status="error"` and do not stop the run.
- `save_outputs`: `all` | `showcase` (a fixed list of 12 image ids in `data/splits/showcase.txt`) | `none`.
- Parallelism (`workers > 1`) is allowed for metric runs only. **Timing benchmarks run serially.**

**`ablation.py`** — variants built by overriding config switches on the active config:

| Variant key | Change |
|---|---|
| `abl_no_denoise` | `preprocess.denoise.enabled = false` |
| `abl_no_redcomp` | `preprocess.red_compensation.enabled = false` |
| `abl_no_grayworld` | `preprocess.gray_world.enabled = false` |
| `abl_no_clahe_branch` | `enhance.clahe.enabled = false` (UDCP branch only) |
| `abl_no_udcp_branch` | `enhance.udcp.enabled = false` (CLAHE branch only) |
| `abl_naive_blend` | `fusion.mode = "naive_weighted"` (no pyramids) |
| `abl_avg_blend` | `fusion.mode = "average"` |
| `abl_no_sharpen` | `sharpen.enabled = false` |

**`sweep.py`** — one-at-a-time sweeps around the default config **on `tune_100` only**:

| Parameter | Values |
|---|---|
| `enhance.clahe.clip_limit` | 1, 2, 3, 4, 6 |
| `enhance.clahe.tile_grid` | (4,4), (8,8), (16,16) |
| `enhance.clahe.gamma` | 0.7, 0.85, 1.0, 1.2 |
| `enhance.udcp.patch` | 7, 11, 15, 21 |
| `enhance.udcp.omega` | 0.7, 0.8, 0.9, 0.95 |
| `enhance.udcp.guided_radius_frac` | 0.02, 0.04, 0.06 |
| `preprocess.red_compensation.alpha` | 0.5, 1.0, 1.5 |
| `fusion.levels` | 3, 4, 5, 6 |

Output: `sweeps/<param>.csv` with mean metrics and mean time per value; plots in `figures/`.

**`stats.py`:** `summarize(df)` → mean, std, median per method and metric; `win_rate(df, a, b, metric)`; `wilcoxon_table(df, ref="proposed")` using `scipy.stats.wilcoxon` (skip pairs with too few samples; report p-values and say they are descriptive).

**`report.py`:** produces every figure and table in DESIGN §3.4 from the CSVs only (never from hard-coded numbers).

### 5.10 `cli.py`

`python -m uie <command>` (argparse). Commands and flags are specified in DESIGN §2. Exit code 0 on success, 1 on handled error, 2 on bad arguments.

## 6. Configuration schema and defaults

`configs/default.yaml` (initial values; `final.yaml` is written after tuning):

```yaml
seed: 42
io:
  max_side: 1024
preprocess:
  denoise:            {enabled: true, method: median, ksize: 3}
  red_compensation:   {enabled: true, alpha: 1.0, only_if_deficient: true, compensate_blue: false}
  gray_world:         {enabled: true}
enhance:
  clahe:              {enabled: true, clip_limit: 2.0, tile_grid: [8, 8], gamma: 0.9}
  udcp:
    enabled: true
    patch: 15
    omega: 0.9
    t0: 0.1
    bg_top_percent: 0.1
    bg_method: brightest
    guided_radius_frac: 0.04
    guided_eps: 0.001
    post_stretch: false
fusion:
  enabled: true
  mode: pyramid                 # pyramid | naive_weighted | average
  levels: 5
  delta: 0.1
  exposedness_sigma: 0.25
  coeffs: {laplacian: 1.0, local_contrast: 1.0, saliency: 1.0, exposedness: 1.0}
sharpen:              {enabled: true, sigma: 2.0, amount: 0.5}
eval:
  save_outputs: showcase
  workers: 1
```

`config.py`: nested dataclasses mirroring this schema; `load_config(path, overrides: dict | None)` supports dotted-key overrides (`"enhance.udcp.omega": 0.95`); validates ranges (e.g., `0 < omega ≤ 1`, `ksize` odd, `levels ≥ 1`); `config_hash(cfg)` = first 10 hex chars of SHA-256 of canonical JSON.

## 7. Data flow for a full evaluation run

```
uie splits  ──►  data/splits/*.txt
uie eval --split tune --methods all  ──►  results/<run>/metrics_raw.csv  (+ images, config snapshot)
uie sweep  --param enhance.udcp.omega --values 0.7 0.8 0.9 0.95 --split tune  ──►  results/<run>/sweeps/*.csv
        │  human + agent choose best trade-off  ──►  configs/final.yaml  (log Decision in MEMORY.md)
uie eval --split test --config configs/final.yaml --methods all   ──►  final numbers
uie eval --split challenging --methods all                          ──►  no-reference only
uie ablation --split test        uie timing        uie figures --results results/<run>
```

## 8. Testing strategy

| Module | Tests (examples) |
|---|---|
| `io_utils` | round-trip load/save within 1/255; resize never upscales; pair shapes equal; RGBA/gray handled |
| `config` | defaults load; overrides apply; invalid values rejected; hash stable |
| `denoise` | impulse noise reduced; shape/dtype preserved |
| `color_correction` | gray-world equalises channel means (±1e-3); red compensation raises mean red on a blue-green synthetic image and leaves a red-heavy image unchanged when `only_if_deficient` |
| `clahe` | output uint8, same shape; histogram of a low-contrast image widens; `clip_limit` large → more contrast than small; sanity vs `cv2.createCLAHE` (high correlation, mean abs diff small, **not** equality) |
| `guided_filter` | `box_filter` equals brute-force mean on a small array; large `eps` → box blur; edges preserved on a step image |
| `udcp` | `t ∈ [t0, 1]` after refine; hazy synthetic image gets higher contrast; `B` within [0.05, 1] |
| `pyramids` | exact reconstruction (`atol=1e-5`) incl. odd sizes; level shapes halve |
| `weights` | each map in [0,1]; normalised weights sum to 1 per pixel |
| `fusion` | fusing an image with itself returns ≈ the image; output in [0,1] |
| `pipeline` | end-to-end on synthetic image; all switch combinations run; deterministic across two runs; intermediates keys present |
| `metrics` | `psnr` equals skimage; `ssim` within 1e-3 of skimage; `ssim(x,x)=1`; entropy of constant image = 0; UIQM/UCIQE finite; sanity: degraded synthetic image scores lower than its clean source on most metrics |
| `cli` | `--help` works; `enhance` writes an output file on a fixture |

Fixtures come from `scripts/make_synthetic.py`: clean image → apply the image-formation model with per-channel attenuation (`β_R > β_G > β_B`), a depth ramp, background light, plus noise and speckles. **Synthetic data is for tests and development only. Never report results on it as final.**

## 9. Performance guidance

- Work in `float32`; avoid Python loops over pixels. Loops over tiles (CLAHE) and pyramid levels are fine.
- Box filter by cumulative sum, not by naive convolution.
- Compute LAB and luminance once and reuse inside a stage.
- Typical bottlenecks: `minimum_filter` with large `patch`, Gaussian pyramids, the CLAHE interpolation gather. Profile with the built-in stage timers before optimising.
- `uie timing` reports median ms per stage at 256/512/768/1024 px and writes `timing.csv`.

## 10. Logging and error handling

- Standard `logging`; `--verbose` sets DEBUG. No `print` in library code (CLI tables excepted).
- Library functions raise `ValueError`/`FileNotFoundError` with actionable messages; the batch runner catches per-image exceptions, records them, and continues.
- Every results folder gets `run_info.json` with: git commit (if available), timestamp, platform, Python/package versions, config hash, command line.

## 11. Extension points (do not build before all Must tasks are done)

- Adaptive clip limit from image statistics (new function in `clahe.py`, new config key `clahe.adaptive`).
- Water-type detector (mean R/G/B ratios) selecting parameter presets.
- Additional weight maps or a third fusion input.
- `app/streamlit_app.py` calling `UnderwaterEnhancer` directly (no logic duplication).
