# VIVA_NOTES — Underwater Image Enhancement (CEN 444 Defence Guide)

> **Course:** Digital Image Processing Lab (CEN 444) — Bahria University Islamabad Campus (H-11)
> **Instructor:** Mr Ihtisham Ullah
> **Team Members:** **Muhammad Abrar Ejaz (Owner A)** & **Abubakar Burki (Owner B)**
> **Standard:** NCEAC Complex Computing Problem (CCP) — Classical Digital Image Processing Only

---

## 1. Executive Summary & 5-Minute Viva Demo Plan (`DESIGN.md` §5)

### 1.1 The Problem in One Sentence
Underwater images suffer from **wavelength-dependent exponential light absorption** ($\beta_R > \beta_G > \beta_B$, destroying red within 3–5 m and leaving a heavy blue-green cast), **forward/backward particulate scattering** (creating a milky veiling haze that reduces contrast), and **marine snow** (bright out-of-focus suspended organic speckles).

### 1.2 Our Classical DIP Solution in One Sentence
We first suppress marine snow with a **$3 \times 3$ median filter** and neutralise the colour cast via **Ancuti red-channel compensation followed by Buchsbaum Gray-World white balance**, then feed the colour-corrected image into **two complementary branches**—**Branch A (Custom CLAHE on CIE-LAB $L^*$ + gamma $\gamma=0.9$)** for local contrast and low-light visibility, and **Branch B (Underwater Dark Channel Prior $\{G, B\}$ dehazing refined with a custom $O(N)$ guided filter)** for physical haze removal—and finally blend them seamlessly via **5-level Gaussian/Laplacian pyramid fusion** driven by **four normalised pixel-wise quality weights** (Laplacian contrast, local contrast, frequency-tuned LAB saliency, and mid-tone exposedness) followed by **unsharp masking**.

### 1.3 Why Classical DIP Instead of Deep Learning (`D-001`)
1. **Course & NCEAC CCP Alignment:** CEN 444 evaluates mastery of spatial filtering, colour spaces, histogram processing, physical image formation, multi-scale pyramids, and quantitative metric trade-offs—not black-box neural network training.
2. **Full Mathematical Interpretability:** Every single pixel transformation is governed by an explicit closed-form equation whose failure modes and parameter trade-offs can be derived and explained on a whiteboard.
3. **Zero Training Data or GPU Requirement:** Runs deterministically on a standard laptop CPU in **`1928.01 ms` (~1.93 s median)** at $1024\text{ px}$ resolution (`results/uieb_timing_final/timing.csv`).
4. **Generalisation Without Domain Overfitting:** Deep underwater enhancers trained on synthetic pairs often hallucinate colours on new water types; physics-based priors adapt directly to each image's statistics.

### 1.4 5-Minute Viva Walkthrough (`DESIGN.md` §5)
1. **Minute 1 — Problem & Physics (Both):** Show the Jaffe–McGlamery formation equation $I_c(x) = J_c(x)t_c(x) + B_c(1 - t_c(x))$ and explain why $\beta_R \gg \beta_G, \beta_B$ breaks both naive Gray-World and standard 3-channel Dark Channel Prior.
2. **Minute 2 — Stage Walkthrough Strip (Abrar — Owner A):** Run `python scripts/demo.py` (or open `results/uieb_test_final/figures/fig03_stage_strip.png` and `fig02_qualitative_grid.png`). Walk through Panels 1–5: raw input $\to$ $3\times 3$ median denoise $\to$ red compensation $\to$ Gray-World $\to$ Branch A (custom 4-step CLAHE on LAB $L^*$ + $\gamma=0.9$).
3. **Minute 3 — UDCP, Guided Filter & Pyramid Fusion (Abubakar — Owner B):** Walk through Panels 6–8 and `fig05_transmission_and_dark_channel.png` / `fig04_branches_and_weights.png`: $\{G, B\}$ dark channel ($21 \times 21$) $\to$ raw blocky transmission $t_{\text{raw}}$ ($\omega = 0.8$) $\to$ custom $O(N)$ guided-filter refined transmission $t$ $\to$ Branch B dehazed $\to$ 4 weight maps ($\bar{W}_A, \bar{W}_B$) $\to$ 5-level Laplacian pyramid fusion $\to$ unsharp mask.
4. **Minute 4 — Quantitative Evaluation, Ablation & Sweeps (Both):** Show the 790-image held-out comparison table (`results/uieb_test_final/summary.md`), ablation delta plot (`fig09_ablation.png`), and `tune_100` sweep curves (`fig10_sweeps.png`). Explain why `Proposed` wins `PSNR` (`17.87 dB`) and `MSE` (`0.0196`) across all 790 test images, why removing Branch A or Red-Comp drops PSNR by `-3.35 dB` and `-1.03 dB`, and explain the locked `D-012` (UIQM) and `D-013` (UCIQE) metric conventions.
5. **Minute 5 — Honest Failure Modes & CCP Trade-Offs (Both):** Show `fig13_failure_cases.png` and discuss the 4 documented trade-offs: (i) UDCP darkening on low-light scenes (`12290.png`: $\mu_L = 0.10 \to 0.07$) rescued by Branch A's exposedness weight ($\to 0.15$), (ii) UDCP warm/magenta shift in turbid green water (`568_img_`) when $B_R < B_G, B_B$, (iii) unsharp-mask highlight clipping (`706_img_`: $1.86\% \to 2.86\%$) vs `UIQM` gain ($+0.137$), and (iv) how residual grain/noise or dark-pixel saturation can fool no-reference `UIQM`/`UCIQE` (`G-022`).

---

## 2. Equal Viva Presentation Division ("Who Explains What")

Both team members can explain the entire pipeline, with primary ownership split 50 / 50 as follows:

| Viva Section | Primary Speaker | Backup / Cross-Question Partner | Code Modules & Figures Covered |
|---|---|---|---|
| **1. Underwater Physics & Formation Model** | **Both (Joint Intro)** | Both | `scripts/make_synthetic.py`, `F01` (`fig01_pipeline_block_diagram.png`) |
| **2. Config, I/O Conventions & CIE-LAB / Luminance** | **Muhammad Abrar Ejaz (A)** | Abubakar Burki (B) | `src/uie/config.py`, `src/uie/io_utils.py`, `src/uie/color.py` |
| **3. Phase 1: Denoising, Red Compensation & Gray-World** | **Muhammad Abrar Ejaz (A)** | Abubakar Burki (B) | `src/uie/preprocessing/denoise.py`, `src/uie/preprocessing/color_correction.py`, `F02` |
| **4. Phase 3 (Branch A): Custom 4-Step CLAHE & Gamma** | **Muhammad Abrar Ejaz (A)** | Abubakar Burki (B) | `src/uie/enhancement/clahe.py`, `F04` (`fig04_clahe_tile_grid.png`) |
| **5. Phase 2 (Branch B): $O(N)$ Box/Guided Filter & UDCP** | **Abubakar Burki (B)** | Muhammad Abrar Ejaz (A) | `src/uie/enhancement/guided_filter.py`, `src/uie/enhancement/udcp.py`, `F03` |
| **6. Phase 4: Four Weight Maps, Pyramids, Fusion & Sharpen** | **Abubakar Burki (B)** | Muhammad Abrar Ejaz (A) | `src/uie/fusion/{weights,pyramids,fusion,sharpen}.py`, `F05` |
| **7. Phase 6a: Full-Reference Metrics (`MSE`, `PSNR`, `SSIM`) & UIEB Caveat** | **Muhammad Abrar Ejaz (A)** | Abubakar Burki (B) | `src/uie/metrics/fullref.py`, `F08` (`fig08_metric_boxplots.png`) |
| **8. Phase 6b: No-Reference Metrics (`UIQM` `D-012`, `UCIQE` `D-013`, `Entropy`, `AG`) & Timing** | **Abubakar Burki (B)** | Muhammad Abrar Ejaz (A) | `src/uie/metrics/noref.py`, `src/uie/metrics/timing.py`, `F11`, `F12` |
| **9. Phase 7 & 8: Split Protocol, Baselines, Ablation, Sweeps & Failure Cases** | **Both (Joint Conclusion)** | Both | `src/uie/baselines.py`, `src/uie/evaluation/*.py`, `F06`–`F10`, `F13`, `F14` |

---

## 3. Underwater Image Degradation Physics

### 3.1 Physical Image Formation Equation (Simplified Jaffe–McGlamery Model)
At each pixel $x$ and RGB colour channel $c \in \{R, G, B\}$:

$$I_c(x) = J_c(x)\,t_c(x) + B_c\,\bigl(1 - t_c(x)\bigr)$$

where:
- $I_c(x) \in [0, 1]$ is the **observed degraded image** captured by the camera.
- $J_c(x) \in [0, 1]$ is the **true scene radiance** we wish to recover.
- $B_c \in [0, 1]$ is the **homogeneous background (veiling) ambient light** at infinite distance ($d \to \infty$).
- $t_c(x) = \exp\bigl(-\beta_c\,d(x)\bigr) \in (0, 1]$ is the **medium transmission map**, representing the fraction of scene light that survives distance $d(x)$ without being absorbed or scattered.
- $\beta_c > 0$ is the wavelength-dependent **beam attenuation coefficient** (absorption + scattering).

### 3.2 Three Distinct Physical Degradations
1. **Selective Wavelength Attenuation ($\beta_R > \beta_G > \beta_B$):**
   - Water molecules absorb long wavelengths (red, $\sim 620\text{–}750\text{ nm}$) within 3–5 metres, orange/yellow by 10–15 metres, while blue ($\sim 450\text{ nm}$) and green ($\sim 520\text{ nm}$) penetrate deepest.
   - *Consequence:* $I_R(x) \approx 0$ in moderate/deep water, causing severe blue-green colour casts.
2. **Backward Scattering (Veiling Light $B_c(1 - t_c(x))$):**
   - Ambient downwelling light hits suspended particles between the camera and the object and scatters back into the lens.
   - *Consequence:* Adds a bright, featureless veil $B_c(1 - t_c(x))$ that compresses dynamic range and reduces local contrast like dense fog.
3. **Forward Scattering & Marine Snow:**
   - Small-angle deflection of object rays blurs high-frequency edges, while large out-of-focus organic/mineral particles illuminated near the lens produce bright impulse speckles ("marine snow").

---

## 4. Stage-by-Stage Technical Guide & Viva Q&A

---

### 4.1 Module 0 — Array Conventions, I/O & Colour Spaces (`src/uie/io_utils.py`, `src/uie/color.py`)
- **Owner:** Muhammad Abrar Ejaz (A)
- **Plain-English Explanation:** Every image entering the pipeline is immediately converted from OpenCV's default 8-bit BGR layout into a single canonical internal representation: **3-channel RGB, `np.float32`, range $[0.0, 1.0]$, shape `(H, W, 3)`**. Large images are aspect-ratio downscaled so their longest side is at most `max_side = 1024` using area averaging (`cv2.INTER_AREA`), and never upscaled.
- **Equations:**
  - **8-bit to float32 scaling:** $I_{\text{float}} = \text{clip}(I_{\text{uint8}} / 255.0,\ 0,\ 1)$
  - **Rec. 601 Luminance (`color.luminance`):**
    $$L(x) = 0.299\,I_R(x) + 0.587\,I_G(x) + 0.114\,I_B(x) \in [0, 1]$$
  - **CIE 1976 $(L^*, a^*, b^*)$ (`color.rgb_to_lab`):** Converts `float32` sRGB $[0,1]$ via D65 white point to $L^* \in [0, 100]$ and $a^*, b^* \in [-128, 127]$, explicitly forcing $a^* = b^* = 0$ on exact achromatic pixels ($I_R = I_G = I_B$) to eliminate OpenCV's $\sim 10^{-3}$ D65 matrix residual (`G-021`).
- **Parameters & Defaults:** `io.max_side = 1024`.
- **Engineering Trade-Off:** Downscaling images larger than 1024 px with `INTER_AREA` trades negligible ultra-high-frequency sensor noise for fast ($\le 2\text{ s}$), deterministic, memory-safe CPU execution across all baselines.
- **Failure Case:** If an algorithm forgets to convert OpenCV BGR to RGB at load time (`G-001`), red-channel compensation boosts the blue channel instead of red, turning water orange.
- **Likely Examiner Questions:**
  1. *Q: Why use `float32` in $[0,1]$ instead of `uint8` in $[0,255]$ throughout the pipeline?*
     **A:** `uint8` arithmetic silently wraps around modulo 256 on overflow/underflow and loses precision during exponentials, logarithms, and division by transmission $t$. Using `float32` in $[0,1]$ with explicit `np.clip(x, 0.0, 1.0)` after every stage prevents wrap-around speckles (`G-003`).
  2. *Q: Why use `cv2.INTER_AREA` when resizing down?*
     **A:** `INTER_AREA` performs box-area resampling (anti-aliased integration over the source pixel footprint), whereas bilinear or nearest-neighbour downsampling aliases high-frequency textures.

---

### 4.2 Stage 1a — Denoising (`src/uie/preprocessing/denoise.py`)
- **Owner:** Muhammad Abrar Ejaz (A)
- **Plain-English Explanation:** Before amplifying dim channels or dividing by small transmission values, we apply a $3 \times 3$ per-channel spatial median filter (with reflect padding) to remove isolated bright marine-snow speckles and salt-and-pepper sensor noise without blurring step edges.
- **Equation:**
  $$I_{\text{den}, c}(y, x) = \operatorname{median}_{(u, v) \in \mathcal{N}_{k \times k}(y, x)} I_c(u, v), \quad k = 3$$
- **Parameters & Defaults:** `preprocess.denoise.method = "median"` (`"median" | "bilateral" | "none"`), `ksize = 3` (odd integer $\ge 3$).
- **Engineering Trade-Off:** A $3 \times 3$ median filter eliminates 1–2 px impulse spikes in $\sim 150\text{ ms}$ at $1024\text{ px}$ while keeping step edges sharp; larger kernels ($5 \times 5$ or $7 \times 7$) remove larger particles but round corners, blur fine coral texture, and increase runtime quadratically.
- **Failure Case:** Dense, large out-of-focus marine-snow blobs larger than half the $3\times 3$ window ($\ge 5$ of 9 pixels) survive the median filter and can be picked as background-light candidates or sharpened later.
- **Likely Examiner Questions:**
  1. *Q: Why is denoising placed at the very start of the pipeline rather than at the end?*
     **A:** Downstream stages—especially red-channel compensation, CLAHE local histogram stretching, UDCP division by $t_0 = 0.1$, and unsharp masking—have high high-frequency gain. Any impulse spike left in the input would be amplified into a large halo if not removed first.
  2. *Q: Why is a median filter preferred over a Gaussian filter for marine snow?*
     **A:** Marine snow behaves like impulse (salt) noise. A linear Gaussian filter smears bright spikes into wider grey blobs and blurs object edges, whereas the non-linear order-statistic median filter replaces an isolated outlier completely with a neighbouring value while preserving monotonic step edges.
  3. *Q: Why must `ksize` be odd?*
     **A:** An odd kernel size $k = 2r + 1$ has a unique integer centre pixel $(y, x)$ and a symmetric neighbourhood $[-r, +r]$, preventing a half-pixel spatial shift.

---

### 4.3 Stage 1b — Red-Channel Compensation (`src/uie/preprocessing/color_correction.py`)
- **Owner:** Muhammad Abrar Ejaz (A)
- **Plain-English Explanation:** Because red light is heavily absorbed underwater while green light penetrates well, we restore the attenuated red channel proportionally to the global green-minus-red deficiency $(\bar{I}_G - \bar{I}_R)$, the local green signal $I_G(x)$, and the remaining red headroom $(1 - I_R(x))$ (Ancuti et al., 2018).
- **Equation:**
  $$I'_R(x) = \operatorname{clip}\Bigl(I_R(x) + \alpha\,\bigl(\bar{I}_G - \bar{I}_R\bigr)\,\bigl(1 - I_R(x)\bigr)\,I_G(x),\ 0,\ 1\Bigr)$$
  where $\bar{I}_c = \frac{1}{HW}\sum_x I_c(x)$. When `only_if_deficient = True`, compensation is applied only if $\bar{I}_R < \bar{I}_G$. (If `compensate_blue = True` and $\bar{I}_B < \bar{I}_G$ in green-turbid coastal water, the analogous formula is applied to $I_B$.)
- **Parameters & Defaults:** `alpha = 1.0` (swept over $\{0.5, 1.0, 1.5\}$), `only_if_deficient = True`, `compensate_blue = False`.
- **Engineering Trade-Off:** Higher $\alpha$ (e.g. $1.5$) restores stronger warm hues in deep blue water but risks over-reddening mid-tones; multiplying by $I_G(x)$ ensures red is only added where real scene reflection exists (preventing red noise floor lift in dark shadows).
- **Failure Case:** In scenes lit by a strong artificial warm dive torch where $\bar{I}_R < \bar{I}_G$ globally due to a large blue water background, red compensation can over-saturate the already well-lit red foreground object.
- **Likely Examiner Questions:**
  1. *Q: Explain the physical role of each of the three factors $(\bar{I}_G - \bar{I}_R)$, $(1 - I_R(x))$, and $I_G(x)$ in Ancuti's equation.*
     **A:** (1) $(\bar{I}_G - \bar{I}_R)$ measures the global severity of red attenuation relative to green; (2) $(1 - I_R(x))$ is a saturation-protection factor so already bright red pixels ($I_R \to 1$) are not clipped; (3) $I_G(x)$ uses the well-preserved green channel as a spatial prior so we only add red where an object actually reflects light, not in dark shadow regions.
  2. *Q: Why must red-channel compensation run BEFORE Gray-World white balance (`D-007`)?*
     **A:** In deep water $\bar{I}_R$ is near zero (e.g. $0.03$). If Gray-World ran first, its multiplicative gain $g / \bar{I}_R$ would be huge ($> 10\times$), catastrophically amplifying quantization noise and dark red compression artefacts. Restoring red via the green channel first brings $\bar{I}'_R$ to a safe level before Gray-World equalises the residual cast.

---

### 4.4 Stage 1c — Gray-World White Balance (`src/uie/preprocessing/color_correction.py`)
- **Owner:** Muhammad Abrar Ejaz (A)
- **Plain-English Explanation:** Under the Gray-World hypothesis (Buchsbaum, 1980), the spatial average of a colour-balanced natural scene is achromatic (neutral grey). We scale each channel so all three RGB channels share the same global mean $g$.
- **Equations:**
  $$m_c = \frac{1}{HW}\sum_{x} I'_c(x), \qquad g = \frac{m_R + m_G + m_B}{3}$$
  $$k_c = \frac{g}{\max(m_c, \varepsilon)}, \qquad C_c(x) = \operatorname{clip}\bigl(k_c\,I'_c(x),\ 0,\ 1\bigr), \quad \varepsilon = 10^{-6}$$
- **Parameters & Defaults:** Parameter-free ($\varepsilon = 10^{-6}$ floor against division by zero on all-black images).
- **Engineering Trade-Off:** Fast ($O(N)$, $< 25\text{ ms}$ at $1024\text{ px}$) and closed-form; removes residual global blue/green illuminant casts cleanly after red compensation.
- **Failure Case:** When a scene is legitimately dominated by a single large coloured region (e.g. a close-up of a yellow sponge or open blue water with no reef), the Gray-World assumption is violated and forces the dominant colour toward neutral grey.
- **Likely Examiner Questions:**
  1. *Q: Why do we need $\max(m_c, 10^{-6})$ in the denominator?*
     **A:** If a channel is completely black ($m_c = 0$), dividing by $m_c$ produces `NaN`/`inf` (`G-005`). Flooring at $\varepsilon = 10^{-6}$ guarantees numerical stability on extreme inputs.
  2. *Q: Does Gray-World always produce exact equal channel means after clipping?*
     **A:** On mid-tone images without clipping, yes—all three channel means equal $g$ within floating-point precision ($< 10^{-6}$). If bright pixels in a boosted channel exceed $1.0$ and get clipped by $\operatorname{clip}(\cdot, 0, 1)$, that channel's post-clip mean will be slightly below $g$.

---

### 4.5 Stage 2, Branch A — Custom 4-Step CLAHE on CIE-LAB $L^*$ + Gamma (`src/uie/enhancement/clahe.py`)
- **Owner:** Muhammad Abrar Ejaz (A)
- **Plain-English Explanation:** Branch A converts the colour-corrected RGB image $C$ to CIE-LAB, applies our **from-scratch Contrast-Limited Adaptive Histogram Equalisation (`clahe_gray`)** exclusively to the quantized 8-bit lightness channel $L_{\text{u8}} = \operatorname{round}(L^* \cdot 2.55) \in [0, 255]$ while keeping chroma $(a^*, b^*)$ untouched, converts back to RGB, and applies power-law gamma correction ($\gamma = 0.9 < 1$) to lift dim underwater mid-tones.
- **Four Custom Steps of `clahe_gray(img_u8, clip_limit, tile_grid=(ty, tx))` (`ARCHITECTURE.md` §5.3):**
  1. **Reflect-Padding:** Pad `(H, W)` with `np.pad(..., mode="reflect")` on the bottom/right to `(Hp, Wp)` so $H_p$ is divisible by $t_y$ and $W_p$ by $t_x$, giving $t_y \times t_x$ tiles of size $h_t \times w_t$ ($N_{\text{tile}} = h_t w_t$).
  2. **Per-Tile Clipped Histogram & Redistribution:** For each tile $(j, i)$, compute the 256-bin histogram $h[0..255]$ and absolute clip threshold:
     $$c_{\text{abs}} = \max\!\left(1,\ \left\lfloor \frac{\text{clip\_limit} \cdot h_t \cdot w_t}{256} \right\rfloor\right)$$
     Count total excess above $c_{\text{abs}}$:
     $$E = \sum_{b=0}^{255} \max\bigl(0,\ h[b] - c_{\text{abs}}\bigr), \qquad h[b] \leftarrow \min(h[b], c_{\text{abs}})$$
     Redistribute $q = \lfloor E / 256 \rfloor$ uniformly to every bin ($h[b] \leftarrow h[b] + q$), and distribute the remainder $r = E \bmod 256$ across $r$ bins with uniform stride $s = \max(1, \lfloor 256 / r \rfloor)$ (`G-019`). Build the tile Lookup Table (LUT) from the cumulative distribution function $\operatorname{cdf}[b] = \sum_{k=0}^{b} h[k]$:
     $$\operatorname{LUT}_{j, i}[b] = \operatorname{round}\!\left(\frac{\operatorname{cdf}[b] - \operatorname{cdf}_{\min}}{\max(1,\ h_t w_t - \operatorname{cdf}_{\min})} \cdot 255\right) \in [0, 255]$$
  3. **Vectorized 4-Neighbour Bilinear LUT Interpolation:** For every pixel $(y, x)$, map to tile-centre coordinates:
     $$f_y = \frac{y + 0.5}{h_t} - 0.5, \qquad f_x = \frac{x + 0.5}{w_t} - 0.5$$
     Let $j_0 = \operatorname{clip}(\lfloor f_y \rfloor, 0, t_y - 1)$, $j_1 = \operatorname{clip}(j_0 + 1, 0, t_y - 1)$, $\alpha_y = \operatorname{clip}(f_y - \lfloor f_y \rfloor, 0, 1)$ (and similarly $i_0, i_1, \alpha_x$). Look up the pixel intensity $v = I(y, x)$ in the four surrounding tile LUTs and blend bilinearly:
     $$I_{\text{out}}(y, x) = (1 - \alpha_y)(1 - \alpha_x)\operatorname{LUT}_{j_0, i_0}[v] + (1 - \alpha_y)\alpha_x\operatorname{LUT}_{j_0, i_1}[v] + \alpha_y(1 - \alpha_x)\operatorname{LUT}_{j_1, i_0}[v] + \alpha_y\alpha_x\operatorname{LUT}_{j_1, i_1}[v]$$
  4. **Crop & Gamma:** Crop `(Hp, Wp)` back to `(H, W)`, scale $L^* = I_{\text{out}} / 2.55$, convert LAB $\to$ RGB, and apply:
     $$A(x) = \operatorname{clip}\bigl(I_{\text{clahe}}(x)^{\gamma},\ 0,\ 1\bigr)$$
- **Parameters & Defaults:** `clip_limit = 2.0` (swept over $\{1.0, 2.0, 3.0, 4.0, 6.0\}$), `tile_grid = (8, 8)` (swept over $\{4, 8, 16\}$), `gamma = 0.9` (swept over $\{0.7, 0.85, 1.0, 1.2\}$).
- **Engineering Trade-Off:** Since the slope of a histogram equalisation LUT is proportional to bin count $h[b]$, capping $h[b] \le c_{\text{abs}}$ bounds the maximum local contrast amplification slope. Small `clip_limit` ($1.0\text{–}2.0$) prevents background sensor noise amplification in uniform water tiles; large `clip_limit` ($6.0$) produces aggressive contrast but mottles flat water (`T-303`).
- **Failure Case:** Without bilinear interpolation between the 4 neighbouring tile LUTs (`G-009`), sharp artificial rectangular grid seams appear across smooth open-water gradients (`fig04_clahe_tile_grid.png`). Also, on already bright hazy scenes (Scenario 4), $\gamma = 0.9 < 1$ lifts the hazy veil to $\mu_L \approx 0.75$ (washed-out pastel look), requiring Branch B (UDCP) to strip the veil.
- **Likely Examiner Questions:**
  1. *Q: Why apply CLAHE only to the $L^*$ channel in CIE-LAB instead of applying it to R, G, and B separately?*
     **A:** CIE-LAB separates perceptual lightness $L^*$ from chromaticity $(a^*, b^*)$. Equalising R, G, and B independently alters their pixel-wise ratios and introduces severe hue distortions. Operating only on $L^*$ enhances local luminance contrast while keeping chroma $(a^*, b^*)$ invariant.
  2. *Q: What happens to the clipped histogram counts above $c_{\text{abs}}$? Why can we not simply discard them?*
     **A:** If we discarded the excess counts $E$, the total sum of the histogram $\operatorname{cdf}[255]$ would be less than $h_t w_t$, distorting the probability distribution. Redistributing $E$ uniformly across all 256 bins adds a constant linear slope (identity offset) to the CDF while preserving total pixel count $h_t w_t$.
  3. *Q: How close is our custom `clahe_gray` to OpenCV's C++ `cv2.createCLAHE`?*
     **A:** Across our 6 synthetic benchmark scenes (`96×128`), Pearson correlation is $r \ge 0.9998$ and Mean Absolute Difference is $\text{MAD} \le 0.34 / 255$ grey levels (`G-019`), and in baseline evaluation `clahe_only` vs `opencv_clahe` produces identical SSIM (`0.606`) and UIQM (`3.282`).

---

### 4.6 Stage 2, Branch B (Part 1) — Custom $O(N)$ Box Filter & Edge-Preserving Guided Filter (`src/uie/enhancement/guided_filter.py`)
- **Owner:** Abubakar Burki (B)
- **Plain-English Explanation:** Because UDCP computes transmission over $15 \times 15$ patches, the raw transmission map $t_{\text{raw}}$ has blocky rectangular patch borders that cause halo artefacts around object silhouettes. We smooth $t_{\text{raw}}$ using He et al.'s (2013) **Guided Filter** with the colour-corrected luminance $I = \operatorname{luminance}(C)$ as the structural guide. Behind the scenes, every local window mean is computed in **$O(N)$ time independent of radius $r$** via a separable 2-D cumulative-sum box filter with exact boundary pixel-count normalisation.
- **Equations:**
  - **1-D Clamped Cumulative-Sum Window Sum (`_box_sum_1d`, `G-018`):** For a 1-D vector $v[0..L-1]$ with cumulative sum $S[k] = \sum_{m=0}^{k} v[m]$, the window sum over $[\max(0, i-r),\ \min(L-1, i+r)]$ is:
    $$W[i] = S\bigl[\min(i + r, L - 1)\bigr] - \begin{cases} S[i - r - 1] & \text{if } i - r - 1 \ge 0 \\ 0 & \text{otherwise} \end{cases}$$
    Applying `_box_sum_1d` along axis 0 then axis 1 and dividing by `_box_sum_2d(1_{H\times W}, r)` yields the exact local window mean $\operatorname{box}(X, r)$ in $O(HW)$ operations for any radius $r \ge 0$.
  - **Guided Filter (`guided_filter(guide=I, src=p, radius=r, eps=\varepsilon)`):** Within every $(2r+1)\times(2r+1)$ window $\omega_k$, assume the output $q$ is a local linear transform of the guide $I$: $q_i = a_k I_i + b_k$. Minimising ridge-regression cost $\sum_{i \in \omega_k} \bigl((a_k I_i + b_k - p_i)^2 + \varepsilon a_k^2\bigr)$ gives:
    $$\mu_I = \operatorname{box}(I, r), \qquad \mu_p = \operatorname{box}(p, r)$$
    $$\sigma_I^2 = \max\bigl(\operatorname{box}(I^2, r) - \mu_I^2,\ 0\bigr), \qquad \operatorname{cov}_{Ip} = \operatorname{box}(I \cdot p, r) - \mu_I \mu_p$$
    $$a = \frac{\operatorname{cov}_{Ip}}{\sigma_I^2 + \varepsilon}, \qquad b = \mu_p - a\,\mu_I$$
    $$\bar{a} = \operatorname{box}(a, r), \qquad \bar{b} = \operatorname{box}(b, r), \qquad q = \bar{a}\,I + \bar{b}$$
- **Parameters & Defaults:** `guided_radius_frac = 0.04` ($r = \max(3, \operatorname{round}(0.04 \cdot \min(H, W)))$, swept over $\{0.02, 0.04, 0.06\}$), `guided_eps = 1e-3`.
- **Engineering Trade-Off:** Regularisation $\varepsilon$ controls the threshold between "flat patch" and "real edge":
  - In a flat window where $\sigma_I^2 \ll \varepsilon$, $a \approx 0$ and $b \approx \mu_p$, so $q$ reduces to a smooth box blur of $p$ (erasing blocky patch boundaries).
  - Across a strong guide edge where $\sigma_I^2 \gg \varepsilon$, $a \approx \operatorname{cov}_{Ip}/\sigma_I^2$ and $\nabla q \approx \bar{a}\nabla I$, forcing $q$ to follow the exact edge geometry of the guide image $I$.
- **Failure Case:** If $\varepsilon$ is set too large (e.g. $\varepsilon = 1.0$), $a \to 0$ everywhere and the guided filter degenerates into a plain box blur, leaking background transmission across foreground edges and bringing back soft halos.
- **Likely Examiner Questions:**
  1. *Q: Why is the cumulative-sum `box_filter` $O(N)$ regardless of whether the radius is $r=3$ or $r=60$?*
     **A:** A naive 2-D sliding window does $(2r+1)^2$ additions per pixel ($O(N r^2)$). By prefix-summing along rows and columns once, any 1-D range sum is computed with a single subtraction $S[\text{right}] - S[\text{left}]$, requiring a constant number of operations per pixel independent of $r$.
  2. *Q: Why do we divide by `box_sum(ones)` instead of dividing every pixel by $(2r+1)^2$?*
     **A:** Near image borders, a clamped window contains fewer than $(2r+1)^2$ valid pixels (e.g. $(r+1)\times(r+1)$ at a corner). Dividing by $(2r+1)^2$ would artificially darken border pixels; dividing by the exact window pixel count `box_sum(ones)` guarantees that a constant array of ones maps to ones everywhere.

---

### 4.7 Stage 2, Branch B (Part 2) — Underwater Dark Channel Prior (UDCP) Dehazing (`src/uie/enhancement/udcp.py`)
- **Owner:** Abubakar Burki (B)
- **Plain-English Explanation:** Standard terrestrial Dark Channel Prior (He et al., 2011) takes the minimum across all three RGB channels $(R, G, B)$. Underwater, red is absorbed so $I_R \approx 0$ everywhere, making the 3-channel dark channel trivially near zero even in thick haze (`D-006`). **Underwater Dark Channel Prior (UDCP, Drews et al., 2013)** computes the dark channel over **only the green and blue channels $\{G, B\}$**, estimates the background veiling light $B \in \mathbb{R}^3$ from the top $0.1\%$ brightest dark-channel pixels, computes raw transmission $t_{\text{raw}}$, refines $t$ with the guided filter, and inverts the physical backscatter equation across all three channels.
- **Equations:**
  1. **Green–Blue Underwater Dark Channel (`dark_channel_gb`):**
     $$D_{GB}(x) = \min_{y \in \Omega_p(x)}\ \min_{c \in \{G, B\}} C_c(y)$$
     computed via `scipy.ndimage.minimum_filter(np.minimum(C_G, C_B), size=patch, mode="nearest")`.
  2. **Background Light Estimation (`estimate_background_light`):** Select the top $k = \max(1, \lfloor \frac{\text{top\_percent}}{100} \cdot HW \rfloor)$ pixels with largest $D_{GB}(x)$. Among those candidates, pick either the pixel with maximum intensity sum $C_R + C_G + C_B$ (`method="brightest"`) or their mean RGB (`method="mean"`), and clamp $B_c \in [0.05, 1.0]$.
  3. **Raw Transmission (`estimate_transmission`):**
     $$t_{\text{raw}}(x) = \operatorname{clip}\!\left(1 - \omega\,\min_{y \in \Omega_p(x)} \min_{c \in \{G, B\}} \frac{C_c(y)}{\max(B_c, \varepsilon)},\ 0,\ 1\right)$$
  4. **Guided-Filter Refinement (`refine_transmission`):**
     $$t(x) = \operatorname{clip}\bigl(\operatorname{GuidedFilter}(\text{guide}=\operatorname{luminance}(C),\ \text{src}=t_{\text{raw}},\ r,\ \varepsilon),\ 0,\ 1\bigr)$$
  5. **Scene Radiance Recovery (`recover_scene`):**
     $$J_c(x) = \operatorname{clip}\!\left(\frac{C_c(x) - B_c}{\max\bigl(t(x),\ t_0\bigr)} + B_c,\ 0,\ 1\right), \quad \forall c \in \{R, G, B\}$$
- **Parameters (Frozen `configs/final.yaml`, `09eda136ca`):** `patch = 21` (tuned from initial `15` on `tune_100`), `omega = 0.8` (tuned from initial `0.9` on `tune_100`), `t0 = 0.1`, `bg_top_percent = 0.1`, `bg_method = "brightest"`.
- **Engineering Trade-Off:**
  - **Role of $\omega \in (0, 1]$:** Keeping $\omega = 0.8 < 1$ leaves $20\%$ of distant haze for natural depth perception ("aerial perspective") and prevents shadow over-darkening (`G-007`) and asymmetric-$B$ colour shifts (boosting `tune_100` PSNR by `+0.45 dB`).
  - **Role of `patch = 21`:** At UIEB evaluation resolutions ($\le 1024\text{ px}$), larger patches avoid misreading small bright foreground objects as hazy pixels (`+0.22 dB` PSNR on `tune_100`).
  - **Role of $t_0 = 0.1$:** Floors the transmission denominator so deep background regions where $t(x) \to 0$ do not amplify noise by more than $1/t_0 = 10\times$.
- **Failure Cases (`T-204` observations):**
  1. **Darkening of Low-Light Scenes (`G-007`):** Because $C_c(x) < B_c$ in dim scenes, subtracting $B_c$ and dividing by $t < 1$ pulls mean luminance down (e.g. Scenario 5 $\mu_L: 0.177 \to 0.130$).
  2. **Chromatic Shift under Asymmetric $B$:** When a bright marine-snow particle or foreground object skews $B = (B_R, B_G, B_B)$ so $B_R \ll B_G, B_B$ (Scenario 6), recovering $J_c = (C_c - B_c)/t + B_c$ stretches channels unevenly and introduces a warm/magenta corner cast.
- **Likely Examiner Questions:**
  1. *Q: Why does UDCP estimate transmission using only $\{G, B\}$ but apply scene recovery $J_c = (C_c - B_c)/\max(t, t_0) + B_c$ to all three channels $\{R, G, B\}$?*
     **A:** After Phase 1 red-channel compensation and Gray-World, the colour-corrected image $C$ has balanced RGB channels, while the spatial haze veil map $t(x)$ is best estimated from the green and blue channels that physically carry the water column's scattering information. Applying the single refined transmission map $t(x)$ across all three channels of $C$ removes the veil consistently without creating per-channel edge fringes.
  2. *Q: Why do we clamp $B_c \ge 0.05$?*
     **A:** In the transmission equation we divide $C_c(y)$ by $B_c$. On an extremely dark or all-black image where $B_c \to 0$, clamping $B_c \ge 0.05$ prevents division blow-up and keeps transmission well-posed.

---

### 4.8 Stage 3a — Four Custom Weight Maps & Per-Pixel Normalisation (`src/uie/fusion/weights.py`)
- **Owner:** Abubakar Burki (B)
- **Plain-English Explanation:** To combine the best regions of Branch A ($I^{(1)}$, well-exposed and hue-stable) and Branch B ($I^{(2)}$, dehazed and high-contrast), we compute four perceptual quality maps for each branch $k \in \{1, 2\}$, peak-scale each map to $[0, 1]$, sum them, and normalise per pixel with regulariser $\delta = 0.1$ so $\bar{W}_1(x) + \bar{W}_2(x) = 1$ everywhere (Ancuti et al., 2012/2018).
- **Equations (for branch $k$ with luminance $L_k$):**
  1. **Laplacian Contrast Weight ($W_{L, k}$ — edge sharpness):**
     $$W_{L, k}(x) = \bigl|(K_{\text{Lap}} * L_k)(x)\bigr|, \qquad K_{\text{Lap}} = \begin{bmatrix}0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0\end{bmatrix}$$
  2. **Local Contrast Weight ($W_{LC, k}$ — local $5 \times 5$ texture deviation):**
     $$W_{LC, k}(x) = \sqrt{\frac{1}{3}\sum_{c \in \{R, G, B\}} \bigl(I^{(k)}_c(x) - \operatorname{box}(I^{(k)}_c,\ r=2)(x)\bigr)^2}$$
  3. **Frequency-Tuned Saliency Weight ($W_{S, k}$ — Achanta et al., 2009):** Blur $I^{(k)}$ with the 5-tap binomial filter, convert to CIE-LAB, and compute Euclidean distance from the global mean LAB vector $(\bar{L}^*, \bar{a}^*, \bar{b}^*)$:
     $$W_{S, k}(x) = (L^*_{\text{blur}}(x) - \bar{L}^*)^2 + (a^*_{\text{blur}}(x) - \bar{a}^*)^2 + (b^*_{\text{blur}}(x) - \bar{b}^*)^2$$
  4. **Exposedness Weight ($W_{E, k}$ — mid-tone luminance preference around $0.5$):**
     $$W_{E, k}(x) = \exp\!\left(-\frac{\bigl(L_k(x) - 0.5\bigr)^2}{2\,\sigma_E^2}\right), \qquad \sigma_E = 0.25$$
  5. **Peak-Scaling & Regularised Per-Pixel Normalisation:** Each raw map $M \in \{W_L, W_{LC}, W_S\}$ is peak-scaled by $M / \max(\max(M), \varepsilon)$ ($W_E$ is already in $(0, 1]$). Then:
     $$W_k(x) = w_L W_{L, k}(x) + w_{LC} W_{LC, k}(x) + w_S W_{S, k}(x) + w_E W_{E, k}(x)$$
     $$\bar{W}_k(x) = \frac{W_k(x) + \delta}{\sum_{j=1}^{K} \bigl(W_j(x) + \delta\bigr)}, \qquad \delta = 0.1$$
- **Parameters & Defaults:** `exposedness_sigma = 0.25`, `delta = 0.1`, weights `(1.0, 1.0, 1.0, 1.0)`.
- **Engineering Trade-Off:** The regulariser $\delta = 0.1$ prevents `0 / 0` in completely flat dark regions and softens abrupt winner-take-all transitions between Branch A and Branch B, while still allowing clear quality differences to shift weights strongly (e.g. on Scenario 5 `Low-light dark`, Branch A gets $\bar{W}_A = 0.585$ vs $\bar{W}_B = 0.415$ because UDCP darkened the scene away from $L = 0.5$).
- **Failure Case:** When Branch B (UDCP) introduces a high-contrast colour cast at mid-tone luminance ($L \approx 0.44$, as in Scenario 6 `Heavy marine snow`), all four weight maps score Branch B slightly higher ($\bar{W}_B = 0.530$), allowing $\sim 50\%$ of that colour cast into the fused image.
- **Likely Examiner Questions:**
  1. *Q: Why does the exposedness weight $W_E$ peak at $L = 0.5$?*
     **A:** Both under-exposed dark shadows ($L \to 0$, common in UDCP) and over-exposed washed-out highlights ($L \to 1$, common in CLAHE+gamma on bright haze) lose visual detail. The Gaussian centred at $0.5$ penalises both extremes and selects the branch whose local brightness sits in the well-exposed mid-tone range.
  2. *Q: Verify mathematically that $\sum_{k=1}^{K} \bar{W}_k(x) = 1$ even when all raw weights $W_k(x) = 0$.*
     **A:** When $W_k(x) = 0$ for all $k$, $\bar{W}_k(x) = \frac{0 + \delta}{K\delta} = \frac{1}{K}$ (so $\bar{W}_1 = \bar{W}_2 = 0.5$), which sums exactly to $1.0$ without division by zero.

---

### 4.9 Stage 3b — Custom Gaussian/Laplacian Pyramids & Multi-Scale Fusion (`src/uie/fusion/pyramids.py`, `src/uie/fusion/fusion.py`)
- **Owner:** Abubakar Burki (B)
- **Plain-English Explanation:** Directly multiplying each branch by its spatial weight map $F_{\text{naive}}(x) = \sum_k \bar{W}_k(x) I^{(k)}(x)$ creates visible halo seams whenever $\bar{W}_k(x)$ changes rapidly across an edge (`T-403`). Following Burt & Adelson (1983) and Mertens et al. (2007), we decompose each branch image $I^{(k)}$ into an $L$-level **Laplacian pyramid** (band-pass spatial detail bands + low-pass residual base) and each normalised weight map $\bar{W}_k$ into an $L$-level **Gaussian pyramid**, blend each pyramid level $\ell$ separately, and collapse the fused Laplacian pyramid back to full resolution.
- **Equations:**
  - **5-Tap Separable Binomial Filter (`blur_binomial`):** $g = \frac{1}{16}[1,\ 4,\ 6,\ 4,\ 1]$, 2-D kernel $G = g^T g$.
  - **Downsample & Odd-Safe Upsample (`downsample`, `expand`, `G-020`):**
    $$\operatorname{downsample}(X) = \operatorname{blur\_binomial}(X)[::2,\ ::2]$$
    For `expand(X, out_shape=(H, W))`, zero-insert $X$ at even indices $U[::2, ::2] = X$ and normalize by the exact impulse grid weight sum $M = 4\,\operatorname{blur\_binomial}(1_{\text{even}})$ so constant signals are preserved without odd-dimension border ripple:
    $$\operatorname{expand}(X) = \frac{4\,\operatorname{blur\_binomial}(U)}{M}$$
  - **Laplacian Pyramid (`laplacian_pyramid`):** With Gaussian levels $G_0 = X,\ G_{\ell+1} = \operatorname{downsample}(G_\ell)$ for $\ell = 0, \dots, L-1$:
    $$L_\ell = G_\ell - \operatorname{expand}\bigl(G_{\ell+1},\ \operatorname{shape}(G_\ell)\bigr) \quad (\ell = 0, \dots, L-2), \qquad L_{L-1} = G_{L-1}$$
  - **Multi-Scale Pyramid Fusion (`fuse_pyramid`):**
    $$L^{\text{fused}}_\ell(x) = \sum_{k=1}^{K} G_\ell\{\bar{W}_k\}(x)\cdot L_\ell\{I^{(k)}\}(x), \qquad F = \operatorname{clip}\bigl(\operatorname{collapse}(L^{\text{fused}}),\ 0,\ 1\bigr)$$
- **Parameters & Defaults:** `fusion.levels = 5` (swept over $\{3, 4, 5, 6\}$; automatically capped at $1 + \lfloor\log_2(\min(H, W)/4)\rfloor$ for tiny images).
- **Engineering Trade-Off:** Multi-scale fusion blends coarse illumination differences over wide spatial windows at deep pyramid levels ($\ell = 4$) while blending fine edge details over narrow windows at level $\ell = 0$, cutting seam gradient jumps by $> 55\%$ compared to `fuse_naive` at a cost of $\sim 790\text{ ms}$ at $1024\text{ px}$.
- **Failure Case:** If `expand()` does not pass the exact parent `out_shape` when $H$ or $W$ is odd (`G-004`), $2 \times \lfloor H/2 \rfloor \ne H$ causes a 1-pixel shape mismatch crash during subtraction or collapse.
- **Likely Examiner Questions:**
  1. *Q: How do you prove your Laplacian pyramid implementation is lossless?*
     **A:** By telescoping cancellation: $\operatorname{collapse}(L)$ adds $L_{L-2} + \operatorname{expand}(L_{L-1}) = (G_{L-2} - \operatorname{expand}(G_{L-1})) + \operatorname{expand}(G_{L-1}) = G_{L-2}$, and so on down to $G_0 = X$. In `tests/test_pyramids.py`, we verify $\|\operatorname{collapse}(\operatorname{laplacian\_pyramid}(X)) - X\|_\infty \le 1.2 \times 10^{-7} \ll 10^{-5}$ across both even and odd image dimensions.
  2. *Q: Why do we use a Gaussian pyramid for the weight maps $\bar{W}_k$ and a Laplacian pyramid for the images $I^{(k)}$?*
     **A:** The images are decomposed into band-pass frequency layers (Laplacian pyramid) so each spatial frequency band can be blended independently. The weights at each band must remain smooth non-negative convex combinations that sum to $\approx 1$, which is satisfied by low-pass filtering and downsampling the weights (Gaussian pyramid).

---

### 4.10 Stage 4 — Unsharp Masking (`src/uie/fusion/sharpen.py`)
- **Owner:** Abubakar Burki (B)
- **Plain-English Explanation:** To counter forward-scattering softness and mild pyramid-blending smoothing, we subtract a Gaussian-blurred version of the fused image from itself to extract a high-frequency detail mask and add it back scaled by `amount = 0.5`.
- **Equation:**
  $$I_{\text{out}}(x) = \operatorname{clip}\Bigl(F(x) + \text{amount}\cdot\bigl(F(x) - (G_\sigma * F)(x)\bigr),\ 0,\ 1\Bigr)$$
- **Parameters & Defaults:** `sharpen.enabled = True`, `sigma = 2.0`, `amount = 0.5`.
- **Engineering Trade-Off (`T-503` & `T-605` finding):** Setting `amount = 0.5` increases average spatial gradient by $+40\text{–}45\%$, `UIQM` from `2.842 -> 3.036`, and `UCIQE` from `0.400 -> 0.481`, at the cost of introducing $\sim 1.3\%\text{–}4.1\%$ highlight clipping along high-contrast white edges (`abl_no_sharpen` has `0.00%` clipping and $+0.16\text{ dB}$ higher PSNR against an unsharpened synthetic target).
- **Failure Case:** High `amount` ($> 1.0$) produces bright/dark overshoot ("ringing") along high-contrast object boundaries and amplifies any surviving grain.
- **Likely Examiner Questions:**
  1. *Q: Why does disabling unsharp masking (`abl_no_sharpen`) slightly increase synthetic PSNR (`16.26 -> 16.42 dB`) while decreasing UIQM (`3.046 -> 2.852`) and UCIQE (`0.481 -> 0.400`)?*
     **A:** Unsharp masking deliberately boosts local edge contrast beyond the original smooth synthetic ground-truth pattern (overshooting bright edge pixels to $1.0$), which slightly increases pixel-wise $L_2$ error (`MSE`) relative to the unsharpened template while increasing Sobel edge sharpness (`UISM` in `UIQM`) and luminance contrast (`con_l` in `UCIQE`).

---

## 5. Image Quality Metrics & Locked Mathematical Conventions (`D-012`, `D-013`)

---

### 5.1 Full-Reference Metrics (`src/uie/metrics/fullref.py`) — Owner: Muhammad Abrar Ejaz (A)
All full-reference metrics operate on `float32` RGB images $X, Y \in [0, 1]^{H \times W \times 3}$ with explicit **`data_range = 1.0`**:
1. **Mean Squared Error (`mse`):**
   $$\operatorname{MSE}(X, Y) = \frac{1}{3HW}\sum_{y, x, c} \bigl(X_c(y, x) - Y_c(y, x)\bigr)^2 \in [0, 1]$$
2. **Peak Signal-to-Noise Ratio (`psnr` & `cap_psnr_for_mean`):**
   $$\operatorname{PSNR}(X, Y) = \begin{cases} +\infty & \text{if } \operatorname{MSE}(X, Y) = 0 \\ 10\log_{10}\!\left(\frac{1.0^2}{\operatorname{MSE}(X, Y)}\right) & \text{otherwise} \end{cases}$$
   *Reporting convention (`G-011`):* Raw per-image `psnr(X, X)` returns `float("inf")`. Only when computing dataset means/medians in `summarize()`, infinite values are capped at **`100.0 dB`** via `cap_psnr_for_mean()`.
3. **Structural Similarity Index (`ssim` — Wang et al., 2004):**
   - Computed independently per RGB channel using an $11 \times 11$ normalized Gaussian window $w$ with $\sigma = 1.5$, population covariance (`use_sample_covariance=False`), constants $C_1 = (0.01 \cdot 1.0)^2 = 10^{-4}$ and $C_2 = (0.03 \cdot 1.0)^2 = 9 \times 10^{-4}$, cropped to the valid interior (`pad = 5` px border crop), and averaged across the 3 channels:
     $$\operatorname{SSIM}_c(x) = \frac{(2\mu_X\mu_Y + C_1)(2\sigma_{XY} + C_2)}{(\mu_X^2 + \mu_Y^2 + C_1)(\sigma_X^2 + \sigma_Y^2 + C_2)}$$
   - Matches `skimage.metrics.structural_similarity(..., channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0)` within $< 10^{-6}$.
4. **Mandatory UIEB Reference Caveat (`G-015`):**
   - UIEB's 890 `reference-890` images are **not** physical water-free ground truth; they were selected by human volunteers from the outputs of 12 existing enhancement methods (including fusion and CLAHE-based methods). Higher PSNR/SSIM on UIEB indicates closer agreement with human-preferred enhanced references, not true physical radiance recovery.

---

### 5.2 Locked UIQM Convention (`D-012`, `src/uie/metrics/noref.py`) — Owner: Abubakar Burki (B)
Following Panetta et al. (2016), inputs in $[0, 1]$ are scaled to 8-bit-equivalent `float64` RGB $I_{255} = 255.0 \cdot \operatorname{clip}(I, 0, 1) \in [0, 255]$:

$$\operatorname{UIQM} = 0.0282\,\operatorname{UICM} + 0.2953\,\operatorname{UISM} + 3.5753\,\operatorname{UIConM}$$

1. **UICM (Underwater Image Colourfulness Measure — Paper-Faithful):**
   - Opponent planes: $RG = R - G$, $YB = 0.5(R + G) - B$.
   - Symmetric $\alpha = 0.10$ tail trim: sort all $N = HW$ pixels, drop $k_{\text{trim}} = \lfloor 0.10\,N \rfloor$ from each end ($N_{\text{kept}} = N - 2k_{\text{trim}}$).
   - Trimmed mean $\mu$ and population variance $\sigma^2 = \frac{1}{N_{\text{kept}}}\sum (x_i - \mu)^2$:
     $$\operatorname{UICM} = -0.0268\sqrt{\mu_{RG}^2 + \mu_{YB}^2} + 0.1586\sqrt{\sigma_{RG}^2 + \sigma_{YB}^2}$$
2. **UISM (Underwater Image Sharpness Measure — Documented Stabilized Variant):**
   - Per channel $c \in \{R, G, B\}$, compute $3 \times 3$ Sobel gradient magnitude $S_c = \sqrt{G_{x,c}^2 + G_{y,c}^2}$ and fixed-scale edge map $E_c = I_{255,c}\cdot(S_c / 255.0)$.
   - Over $k_1 \times k_2$ non-overlapping $8 \times 8$ blocks (cropped to multiples of 8), compute regularized EME with $+1.0$ offset (preventing $E_{\min} = 0$ division blow-up):
     $$\operatorname{EME}_c = \frac{2}{k_1 k_2}\sum_{b=1}^{k_1 k_2} \ln\!\left(\frac{E_{\max, b} + 1.0}{E_{\min, b} + 1.0}\right), \qquad \operatorname{UISM} = 0.299\,\operatorname{EME}_R + 0.587\,\operatorname{EME}_G + 0.114\,\operatorname{EME}_B$$
3. **UIConM (Underwater Image Contrast Measure — Documented Benchmark Variant):**
   - Over $k_1 \times k_2$ non-overlapping $8 \times 8$ blocks on grayscale $I_{\text{gray}} = 0.299 R + 0.587 G + 0.114 B \in [0, 255]$ with PLIP range constant $M = 1026.0$:
     $$\Delta_b = \frac{I_{\max, b} - I_{\min, b}}{1 - I_{\min, b}/M}, \qquad \Sigma_b = I_{\max, b} + I_{\min, b} - \frac{I_{\max, b} I_{\min, b}}{M}, \qquad r_b = \frac{\Delta_b}{\Sigma_b} \in [0, 1)$$
     $$\operatorname{UIConM} = \frac{1}{k_1 k_2}\sum_{b=1}^{k_1 k_2} \bigl(-r_b \ln r_b\bigr) \in [0, 1/e]$$
   - **Important Mathematical Property (`D-012`):** With $0\ln 0 := 0$ and $1\ln 1 := 0$, the entropy-like curve $h(r) = -r\ln r$ is **not** monotonically increasing on $(0, 1)$: its derivative $h'(r) = -(1 + \ln r)$ vanishes at $r = 1/e \approx 0.3679$ (where $h_{\max} = 1/e \approx 0.3679$), increasing on $(0, 1/e)$ and decreasing on $(1/e, 1)$.

---

### 5.3 Locked UCIQE Convention (`D-013`, `src/uie/metrics/noref.py`) — Owner: Abubakar Burki (B)
Following Yang & Sowmya (2015), convert `float32` RGB $[0, 1]$ to unshifted CIE 1976 $(L^*, a^*, b^*)$ (`rgb_to_lab`) and normalise by $100.0$:
$$L_n = \frac{L^*}{100.0} \in [0, 1], \qquad a_n = \frac{a^*}{100.0}, \qquad b_n = \frac{b^*}{100.0}$$

$$\operatorname{UCIQE} = 0.4680\,\sigma_c + 0.2745\,\operatorname{con}_L + 0.2576\,\mu_s$$

1. **Chroma Standard Deviation ($\sigma_c$):**
   $$C_n(x) = \sqrt{a_n(x)^2 + b_n(x)^2}, \qquad \sigma_c = \operatorname{std}(C_n)$$
2. **Luminance Contrast ($\operatorname{con}_L$, default `con_l_mode="tail_mean_1pct"`):**
   - Let $k = \max(1, \lfloor 0.01\,HW \rfloor)$. Sort $L_n$ ascending:
     $$\operatorname{con}_L = \frac{1}{k}\sum_{i=HW-k}^{HW-1} L_{n,(i)} - \frac{1}{k}\sum_{i=0}^{k-1} L_{n,(i)} \in [0, 1]$$
   - (`"percentile_99_1"` $P_{99}(L_n) - P_1(L_n)$ is also supported as an optional comparison mode.)
3. **Mean Saturation ($\mu_s$, default `sat_mode="paper_cl"` with dark floor $L_{\text{floor}} = 0.01$):**
   $$S(x) = \begin{cases} 0 & \text{if } L_n(x) \le 10^{-6} \\ \dfrac{C_n(x)}{\max\bigl(L_n(x),\ 0.01\bigr)} & \text{otherwise} \end{cases}, \qquad \mu_s = \operatorname{mean}(S)$$
   - Flooring the denominator at $L_{\text{floor}} = 0.01$ ($L^* = 1.0$) prevents extreme saturation blow-up on near-black underwater shadow pixels while preserving $\operatorname{UCIQE} = 0$ on constant grey/black/white images.

---

### 5.4 Entropy & Average Gradient (`src/uie/metrics/noref.py`) — Owner: Abubakar Burki (B)
1. **Shannon Entropy (`entropy`):** On 8-bit quantized grayscale $L_{\text{u8}} = \operatorname{round}(255 \cdot L) \in \{0, \dots, 255\}$ with normalized histogram probabilities $p_b = h[b] / (HW)$:
   $$H = -\sum_{b:\ p_b > 0} p_b \log_2 p_b \in [0, 8]\ \text{bits}$$
2. **Average Spatial Gradient (`average_gradient`):** Forward finite differences on float32 luminance $L \in [0, 1]$:
   $$\operatorname{AG} = \frac{1}{(H-1)(W-1)}\sum_{y=0}^{H-2}\sum_{x=0}^{W-2}\sqrt{\frac{\bigl(L(y, x+1) - L(y, x)\bigr)^2 + \bigl(L(y+1, x) - L(y, x)\bigr)^2}{2}}$$

---

### 5.5 Crucial Viva Insight: How No-Reference Metrics Can Be Fooled (`G-022`)
Our synthetic sanity check (`T-605`, `results/dev/metric_sanity_6scenes.csv`) and baseline/ablation checks (`results/dev/eval_baselines_synthetic/summary.md`) reveal three textbook cases where no-reference metrics disagree with true image fidelity:
1. **Marine Snow Inflates `UIQM` and `Average Gradient`:** On Scenario 6 (`Heavy marine snow`), the raw corrupted image has dense white impulse speckles that create large Sobel gradients (`UISM = 8.192`, `UIQM = 3.674`, while `SSIM = 0.585`). After $3 \times 3$ median denoising removes the speckles, `SSIM` jumps to `0.816` while `UIQM` drops to `2.640`! Similarly, in the ablation study, `abl_no_denoise` has $+0.364$ higher `UIQM` than `proposed` but $-0.089$ worse `SSIM`.
2. **Darkening Inflates `UCIQE` Saturation (`UDCP`):** In `UCIQE`, saturation is $C_n / \max(L_n, 0.01)$. Because `udcp_only` subtracts background light $B$ and darkens luminance $L_n$, its $\mu_s$ jumps to $1.12\text{–}2.39$, giving `udcp_only` the highest `UCIQE` (`0.703`) even though it has the worst full-reference `PSNR` (`10.83 dB`) and `SSIM` (`0.562`) due to low-light darkening!
3. **Global Histogram Equalisation Inflates `Entropy` and `Average Gradient`:** `he_global` stretches histogram bins uniformly across $[0, 255]$, achieving the highest `Entropy` (`7.58 bits`) and `Average Gradient` (`0.0771`) while destroying structural similarity (`SSIM = 0.498`, the worst of all methods).
- **Viva Takeaway:** Never optimize or judge an enhancement pipeline by a single no-reference metric in isolation; always evaluate full-reference (`PSNR`, `SSIM`), no-reference (`UIQM`, `UCIQE`), and visual/clipping behavior together.

---

## 6. Experimental Protocol, Baselines & Ablation Summary

### 6.1 Strict Split Separation (`D-003`, `D-008`)
- `tune_100.txt` (100 paired UIEB images, `seed=42`): Used **exclusively** for one-at-a-time parameter sweeps (`uie sweep`). Calling `run_sweep()` on `test` or `test_790` raises a hard `ValueError`.
- `test_790.txt` (remaining 790 paired UIEB images): Untouched during tuning; used only once after `configs/final.yaml` is frozen (`T-704`) for the final baseline comparison (`T-705`) and ablation study (`T-706`).
- `challenging_60.txt` (60 unpaired challenging UIEB images): Evaluated with reference-free metrics (`UIQM`, `UCIQE`, `Entropy`, `Average Gradient`, `Time`).

### 6.2 Final Real UIEB Evaluation, Baselines & Ablation Insights (`config_hash: 09eda136ca`)
1. **Held-Out 790-Image Baseline Comparison (`results/uieb_test_final/summary.md` & `stats.csv`):**
   - **`Proposed (fusion)`** achieves the **best `PSNR = 17.87 ± 2.66 dB`** and **lowest `MSE = 0.0196 ± 0.0134`**, beating every baseline with statistically significant Wilcoxon paired differences ($p \le 8.3 \times 10^{-4}$; win-rates $55.3\%\text{–}88.9\%$) and achieving **$99.87\%$ UIQM win-rate over `Raw`** ($2.844$ vs $2.377$, $p = 6.0 \times 10^{-131}$).
   - **Honest Trade-Off vs `GW + CLAHE` & Timing Procedure Distinction:** `GW + CLAHE` achieves slightly higher `UIQM` (`2.970` vs `2.844`), `SSIM` (`0.822` vs `0.808`), and `Avg. Grad.` (`0.0447` vs `0.0287`) because it skips median smoothing and attenuating UDCP fusion. Its `366 ms` (vs `5762 ms` for `Proposed` in `test_790`) reflects per-method timing inside **6 parallel workers**; in the **dedicated serial (`workers=1`, uncached) benchmark (`uieb_timing_final`)**, `Proposed` takes **`1928.01 ms` median at `1024 px`** (`384.03 ms` at `512 px`), whereas `Proposed` achieves lower pixel-wise squared error (`MSE: 0.0196 vs 0.0232`) and highest `PSNR` (`17.87 dB`).
   - **`udcp_only` vs `Proposed` (`G-007`, `G-022`):** `udcp_only` scores the highest `UCIQE` (`0.551` on `test_790`, `0.588` on `challenging_60`) despite the **worst `PSNR` (`14.17 dB`) and `SSIM` (`0.706`)** because under-exposed darkening shrinks $L_n$ in the saturation ratio $C_n / \max(L_n, 0.01)$.
2. **Held-Out 790-Image Ablation Findings (`results/uieb_ablation_final/ablation.csv`):**
   - **Full Proposed (`proposed`):** `PSNR = 17.87 dB`, `SSIM = 0.808`, `UIQM = 2.844`, `UCIQE = 0.363`.
   - **Without Branch A (`abl_no_clahe_branch`, UDCP only):** `PSNR` plunges by **`-3.35 dB`** (`14.52 dB`), `SSIM` by **`-0.106`** (`0.702`), and `UIQM` by **`-0.180`** (`2.664`).
   - **Without Red-Comp (`abl_no_redcomp`):** `PSNR` drops by **`-1.03 dB`** (`16.85 dB`) and `SSIM` by **`-0.036`** (`0.772`).
   - **Without Branch B (`abl_no_udcp_branch`, CLAHE+$\gamma$ only):** `PSNR` drops by **`-0.79 dB`** (`17.08 dB`), `SSIM` by **`-0.026`** (`0.782`), and `UCIQE` by **`-0.038`** (`0.325`).
   - **Without Sharpening (`abl_no_sharpen`):** `UIQM` drops by **`-0.137`** (`2.707`) and `Avg. Grad.` drops (`0.0287 -> 0.0214`) while `PSNR` rises marginally (`+0.029 dB`) due to absence of minor edge overshoot/clipping.
   - **Without Gray-World (`abl_no_grayworld`):** `UICM` drops by **`-1.025`** (`4.231 -> 3.206`) and `UIQM` drops by **`-0.046`** (`2.798`), while `PSNR` increases **`+0.28 dB`** (`18.15 dB`) and `UCIQE` rises `+0.062` because Gray-World's global channel-mean equalisation boosts perceptual colour spread yet can shift hue relative to UIEB's volunteer-selected reference balance on scenes with dominant monochromatic water/sand backgrounds.
   - **Without Denoise (`abl_no_denoise`):** Removing $3\times 3$ median filtering leaves high-frequency texture/grain intact relative to UIEB's sharp CLAHE-based references (`Avg. Grad.` rises $+68\%$ from `0.0287 -> 0.0483`, inflating `UIQM +0.051`, `SSIM +0.036`, and `PSNR +0.15 dB` on average across clean real photos), confirming the classical trade-off between impulse-noise immunity (`T-101`) and subtle micro-texture smoothing.

---

## 7. Quick-Fire Viva Flashcards (Top 15 Examiner Questions)

1. **What is the difference between absorption and scattering underwater?**
   Absorption converts light energy into heat inside water molecules (strongly wavelength-dependent: red dies first), causing **colour casts**. Scattering deflects photon directions off suspended particles (backward scattering into the lens adds the $B(1-t)$ veil; forward scattering blurs edges), causing **haze and contrast loss**.
2. **Write the physical underwater image formation equation.**
   $I_c(x) = J_c(x)t_c(x) + B_c(1 - t_c(x))$, with $t_c(x) = e^{-\beta_c d(x)}$.
3. **Why does standard terrestrial Dark Channel Prior fail underwater?**
   Standard DCP computes $\min_{c \in \{R,G,B\}} I_c$. Because water absorbs red ($\beta_R \gg \beta_G, \beta_B$), $I_R \approx 0$ everywhere underwater even in thick haze, tricking DCP into estimating $t \approx 1$ (no dehazing). UDCP restricts the dark channel to $\{G, B\}$.
4. **Why do we run Red-Channel Compensation before Gray-World?**
   When red is nearly extinct ($\bar{I}_R \to 0$), Gray-World's multiplicative gain $g/\bar{I}_R$ explodes, amplifying dark red sensor noise. Ancuti's red compensation first reconstructs red spatially from the well-preserved green channel $I_G$.
5. **Why do we apply CLAHE in CIE-LAB on $L^*$ instead of RGB?**
   CIE-LAB decouples perceptual lightness $L^*$ from chromaticity $(a^*, b^*)$. Equalising $L^*$ alone boosts local contrast without distorting hue or saturation.
6. **How does CLAHE prevent noise amplification in flat water regions, and how does it avoid square tile borders?**
   It clips each tile's 256-bin histogram at $c_{\text{abs}} = \max(1, \lfloor \text{clip\_limit}\cdot h_t w_t / 256 \rfloor)$ and redistributes the excess uniformly, bounding the maximum CDF slope. It eliminates tile borders via 4-neighbour bilinear interpolation across adjacent tile LUTs.
7. **What are $\omega$ and $t_0$ in UDCP?**
   $\omega = 0.8 \in (0, 1]$ (tuned on `tune_100` from initial $0.9$) retains $20\%$ of background haze for natural depth cues and prevents shadow over-darkening (`+0.45 dB` PSNR gain). $t_0 = 0.1$ floors the denominator $\max(t(x), t_0)$ during scene recovery so noise is never amplified by more than $10\times$.
8. **Why do we refine transmission $t_{\text{raw}}$ with a Guided Filter instead of a Gaussian blur?**
   $t_{\text{raw}}$ is constant over $15 \times 15$ patches, creating blocky halos around objects. A Gaussian blur smears transmission across object edges (worsening halos), whereas the Guided Filter uses the high-resolution luminance image as a structural guide to smooth inside flat regions while snapping transmission transitions to exact object boundaries in $O(N)$ time.
9. **Name the four weight maps used in our fusion stage.**
   (1) Laplacian contrast $W_L$ (edge sharpness), (2) Local contrast $W_{LC}$ ($5 \times 5$ local standard deviation), (3) Frequency-tuned CIE-LAB saliency $W_S$ (regional prominence from mean LAB), and (4) Exposedness $W_E = \exp(-(L - 0.5)^2 / (2\sigma_E^2))$ (preference for mid-tone brightness).
10. **Why use multi-scale Laplacian/Gaussian pyramid fusion instead of naive pixel-wise weighted averaging?**
    Naive pixel-wise blending $F = \sum \bar{W}_k I^{(k)}$ creates visible halo seams where weights change rapidly. Pyramid fusion blends coarse illumination bands over wide spatial scales and fine edge bands over narrow scales, cutting seam gradient jumps by $> 55\%$.
11. **Why is our pyramid reconstruction exact even for odd image dimensions?**
    Every `expand(img, out_shape)` call receives the exact parent `(H, W)` shape and normalises the zero-inserted binomial convolution by the impulse grid weight sum $4\,\operatorname{blur\_binomial}(1_{\text{even}})$, achieving $\|\operatorname{collapse}(\operatorname{laplacian\_pyramid}(x)) - x\|_\infty < 10^{-5}$.
12. **What are the two biggest pitfalls when computing PSNR and SSIM?**
    (1) Passing `float32` $[0, 1]$ arrays into a function expecting `data_range=255` inflates PSNR by $+48.13\text{ dB}$ ($20\log_{10} 255$). (2) Identical images have $\text{MSE} = 0 \implies \text{PSNR} = \infty$, which must be capped at $100\text{ dB}$ when computing dataset means.
13. **Is the UIConM function $-r\ln r$ monotonically increasing on $(0, 1)$?**
    No (`D-012`). Its derivative is $-(1 + \ln r)$, so $-r\ln r$ increases on $(0, 1/e)$, peaks at $r = 1/e \approx 0.3679$, and decreases on $(1/e, 1)$ back toward $0$ as $r \to 1$.
14. **Can an image have higher UIQM or UCIQE than our proposed method and still look much worse?**
    Yes (`G-022`). Unremoved marine-snow impulse noise inflates Sobel gradients in `UISM` (`UIQM`), severe under-exposure inflates $C/L$ saturation in `UCIQE` (`UDCP`), and global histogram equalisation inflates `Entropy` and `Average Gradient` while collapsing `SSIM` (`0.498`).
15. **How do you guarantee no test-set data leakage and complete reproducibility?**
    Parameter sweeps are strictly restricted to `tune_100` (`run_sweep` raises `ValueError` on `test`), every run folder records `config_snapshot.yaml`, `config_hash.txt` (10-char SHA-256), and `run_info.json`, resume mode rejects mismatched `config_hash` or `split`, and `verify_markdown_matches_csv` checks that every number in `summary.md` matches `summary.csv`.

