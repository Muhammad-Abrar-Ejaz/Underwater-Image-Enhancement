"""End-to-end Underwater Image Enhancement pipeline orchestrator (`src/uie/pipeline.py`).

Equations & Data Flow:
    1. Preprocessing (`C`):
        I_1 = denoise(I_in, method, ksize)                  [if preprocess.denoise.enabled]
        I_2 = red_channel_compensation(I_1, alpha, ...)     [if preprocess.red_compensation.enabled]
        C   = gray_world(I_2)                               [if preprocess.gray_world.enabled]

    2. Dual Enhancement Branches (both starting from the same colour-corrected image `C`):
        Branch A (`I_A`): apply_gamma(clahe_lab(C, clip_limit, tile_grid), gamma)
                          [if enhance.clahe.enabled]
        Branch B (`I_B`): udcp_dehaze(C, cfg.enhance.udcp)
                          [if enhance.udcp.enabled]

    3. Feature Extraction & Multi-Scale Fusion (`I_fused`):
        - If both Branch A and Branch B are enabled:
            - Compute 4 weight maps per branch and per-pixel normalised weights `(W̄_A, W̄_B)`.
            - If `not fusion.enabled` or `fusion.mode == "average"`:
                I_fused = fuse_average([I_A, I_B])
            - Else if `fusion.mode == "naive_weighted"`:
                I_fused = fuse_naive([I_A, I_B], [W̄_A, W̄_B])
            - Else (`fusion.mode == "pyramid"`):
                I_fused = fuse_pyramid([I_A, I_B], [W̄_A, W̄_B], levels=fusion.levels)
        - If only one branch is enabled:
            - Fusion is skipped and that active branch feeds sharpening directly.
        - If neither branch is enabled:
            - Both fusion and sharpening are bypassed (`C` is the output per ARCHITECTURE.md §5.6:
              "if neither branch is enabled, the colour-corrected image is the output").

    4. Post-Processing Sharpening (`output`):
        I_out = unsharp_mask(I_fused, sigma, amount)             [if sharpen.enabled]

References:
    Ancuti et al. (2012 / 2018); Drews et al. (2013); He et al. (2013); Zuiderveld (1994);
    ARCHITECTURE.md §1, §5.6 (`pipeline.py`); DESIGN.md §2.1; TASKS.md T-501.

Viva notes:
    `UnderwaterEnhancer` connects all four classical DIP phases into a single deterministic,
    configurable object. Because every stage has an `.enabled` switch in `PipelineConfig`,
    the exact same class runs the full proposed method, single-branch baselines, and all
    eight ablation variants (`abl_no_denoise`, `abl_no_redcomp`, `abl_no_grayworld`,
    `abl_no_clahe_branch`, `abl_no_udcp_branch`, `abl_naive_blend`, `abl_avg_blend`,
    `abl_no_sharpen`) without duplicating any algorithm code. Wrapping each stage in
    `time.perf_counter()` timers records real per-stage execution times in milliseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from uie.color import validate_rgb_float
from uie.config import PipelineConfig, load_config
from uie.enhancement.clahe import apply_gamma, clahe_lab
from uie.enhancement.udcp import udcp_dehaze
from uie.fusion.fusion import fuse_average, fuse_naive, fuse_pyramid
from uie.fusion.pyramids import effective_levels
from uie.fusion.sharpen import unsharp_mask
from uie.fusion.weights import compute_branch_weights
from uie.preprocessing.color_correction import gray_world, red_channel_compensation
from uie.preprocessing.denoise import denoise


@dataclass
class EnhanceResult:
    """Container returned by `UnderwaterEnhancer.enhance()`."""

    output: np.ndarray
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class UnderwaterEnhancer:
    """Configurable classical DIP underwater image enhancement pipeline."""

    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        if cfg is None:
            cfg = PipelineConfig()
        if not isinstance(cfg, PipelineConfig):
            raise ValueError(f"cfg must be a PipelineConfig instance, got {type(cfg).__name__}")
        cfg.validate()
        self.cfg = cfg

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        overrides: dict[str, Any] | None = None,
    ) -> UnderwaterEnhancer:
        """Construct an `UnderwaterEnhancer` from a YAML configuration file."""
        cfg = load_config(path, overrides=overrides)
        return cls(cfg)

    def _run_preprocessing(
        self,
        src: np.ndarray,
        return_intermediates: bool,
        intermediates: dict[str, np.ndarray],
        timings_ms: dict[str, float],
        stages_skipped: list[str],
    ) -> np.ndarray:
        """Run Stage 1-3: denoise -> red_channel_compensation -> gray_world."""
        # Stage 1: Denoise
        t0 = time.perf_counter()
        if self.cfg.preprocess.denoise.enabled:
            img_den = denoise(
                src,
                method=self.cfg.preprocess.denoise.method,
                ksize=self.cfg.preprocess.denoise.ksize,
            )
        else:
            img_den = src.copy()
            stages_skipped.append("denoise")
        timings_ms["denoise"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["denoised"] = img_den.copy()

        # Stage 2: Red-channel compensation
        t0 = time.perf_counter()
        if self.cfg.preprocess.red_compensation.enabled:
            img_red = red_channel_compensation(
                img_den,
                alpha=self.cfg.preprocess.red_compensation.alpha,
                only_if_deficient=self.cfg.preprocess.red_compensation.only_if_deficient,
                compensate_blue=self.cfg.preprocess.red_compensation.compensate_blue,
            )
        else:
            img_red = img_den.copy()
            stages_skipped.append("red_compensation")
        timings_ms["red_compensation"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["red_compensated"] = img_red.copy()

        # Stage 3: Gray-world white balance
        t0 = time.perf_counter()
        if self.cfg.preprocess.gray_world.enabled:
            img_cc = gray_world(img_red)
        else:
            img_cc = img_red.copy()
            stages_skipped.append("gray_world")
        timings_ms["gray_world"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["color_corrected"] = img_cc.copy()

        return img_cc

    def _run_branches(
        self,
        img_cc: np.ndarray,
        return_intermediates: bool,
        intermediates: dict[str, np.ndarray],
        timings_ms: dict[str, float],
        info: dict[str, Any],
        stages_skipped: list[str],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Run Stage 4a (Branch A: CLAHE + gamma) and Stage 4b (Branch B: UDCP dehazing)."""
        branch_a: np.ndarray | None = None
        branch_b: np.ndarray | None = None

        # Stage 4a: Branch A (CLAHE on LAB L + gamma)
        t0 = time.perf_counter()
        if self.cfg.enhance.clahe.enabled:
            clahe_out = clahe_lab(
                img_cc,
                clip_limit=self.cfg.enhance.clahe.clip_limit,
                tile_grid=self.cfg.enhance.clahe.tile_grid,
            )
            branch_a = apply_gamma(clahe_out, gamma=self.cfg.enhance.clahe.gamma)
            if return_intermediates:
                intermediates["branch_clahe"] = branch_a.copy()
        else:
            stages_skipped.append("branch_clahe")
        timings_ms["branch_clahe"] = (time.perf_counter() - t0) * 1000.0

        # Stage 4b: Branch B (UDCP dehazing + guided filter)
        t0 = time.perf_counter()
        if self.cfg.enhance.udcp.enabled:
            branch_b, udcp_info = udcp_dehaze(img_cc, self.cfg.enhance.udcp)
            info["background_light"] = udcp_info["B"].tolist()
            info["guided_radius"] = int(udcp_info["guided_radius"])
            if return_intermediates:
                intermediates["branch_udcp"] = branch_b.copy()
                intermediates["dark_channel"] = udcp_info["dark"].copy()
                intermediates["transmission_raw"] = udcp_info["t_raw"].copy()
                intermediates["transmission"] = udcp_info["t"].copy()
        else:
            stages_skipped.append("branch_udcp")
        timings_ms["branch_udcp"] = (time.perf_counter() - t0) * 1000.0

        return branch_a, branch_b

    def _run_fusion(
        self,
        img_cc: np.ndarray,
        branch_a: np.ndarray | None,
        branch_b: np.ndarray | None,
        return_intermediates: bool,
        intermediates: dict[str, np.ndarray],
        timings_ms: dict[str, float],
        info: dict[str, Any],
        stages_skipped: list[str],
    ) -> np.ndarray:
        """Run Stage 5 (weight maps) and Stage 6 (multi-scale pyramid or baseline fusion)."""
        t0 = time.perf_counter()
        h, w = img_cc.shape[:2]

        if branch_a is not None and branch_b is not None:
            norm_weights, breakdowns = compute_branch_weights(
                [branch_a, branch_b],
                sigma=self.cfg.fusion.exposedness_sigma,
                delta=self.cfg.fusion.delta,
                coeffs=self.cfg.fusion.coeffs,
            )
            w_a, w_b = norm_weights[0], norm_weights[1]
            if return_intermediates:
                intermediates["weights_A"] = w_a.copy()
                intermediates["weights_B"] = w_b.copy()
                for m_name in ("laplacian", "local_contrast", "saliency", "exposedness"):
                    intermediates[f"weight_A_{m_name}"] = breakdowns[0][m_name].copy()
                    intermediates[f"weight_B_{m_name}"] = breakdowns[1][m_name].copy()

            if not self.cfg.fusion.enabled:
                stages_skipped.append("fusion")
                fused = fuse_average([branch_a, branch_b])
                info["fusion_mode_used"] = "average"
                info["levels_used"] = 0
            elif self.cfg.fusion.mode == "average":
                fused = fuse_average([branch_a, branch_b])
                info["fusion_mode_used"] = "average"
                info["levels_used"] = 0
            elif self.cfg.fusion.mode == "naive_weighted":
                fused = fuse_naive([branch_a, branch_b], [w_a, w_b])
                info["fusion_mode_used"] = "naive_weighted"
                info["levels_used"] = 1
            else:
                used_levels = effective_levels(h, w, self.cfg.fusion.levels)
                fused = fuse_pyramid(
                    [branch_a, branch_b], [w_a, w_b], levels=self.cfg.fusion.levels
                )
                info["fusion_mode_used"] = "pyramid"
                info["levels_used"] = used_levels
        elif branch_a is not None:
            stages_skipped.append("fusion")
            fused = branch_a.copy()
            info["fusion_mode_used"] = "single_branch_clahe"
            info["levels_used"] = 0
            if return_intermediates:
                intermediates["weights_A"] = np.ones((h, w), dtype=np.float32)
                intermediates["weights_B"] = np.zeros((h, w), dtype=np.float32)
        elif branch_b is not None:
            stages_skipped.append("fusion")
            fused = branch_b.copy()
            info["fusion_mode_used"] = "single_branch_udcp"
            info["levels_used"] = 0
            if return_intermediates:
                intermediates["weights_A"] = np.zeros((h, w), dtype=np.float32)
                intermediates["weights_B"] = np.ones((h, w), dtype=np.float32)
        else:
            # ARCHITECTURE.md §5.6: if neither branch is enabled, colour-corrected image is output
            stages_skipped.append("fusion")
            fused = img_cc.copy()
            info["fusion_mode_used"] = "none"
            info["levels_used"] = 0

        timings_ms["fusion"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["fused"] = fused.copy()
        return fused

    def enhance(
        self,
        img: np.ndarray,
        return_intermediates: bool = False,
    ) -> EnhanceResult:
        """Enhance a single float32 RGB image in `[0, 1]` and return an `EnhanceResult`."""
        validate_rgb_float(img)
        t_total_start = time.perf_counter()

        src = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
        intermediates: dict[str, np.ndarray] = {}
        timings_ms: dict[str, float] = {}
        stages_skipped: list[str] = []
        info: dict[str, Any] = {}

        # 1-3: Preprocessing
        img_cc = self._run_preprocessing(
            src,
            return_intermediates=return_intermediates,
            intermediates=intermediates,
            timings_ms=timings_ms,
            stages_skipped=stages_skipped,
        )

        # 4a-4b: Enhancement branches
        branch_a, branch_b = self._run_branches(
            img_cc,
            return_intermediates=return_intermediates,
            intermediates=intermediates,
            timings_ms=timings_ms,
            info=info,
            stages_skipped=stages_skipped,
        )

        # 5-6: Weight maps & fusion
        fused = self._run_fusion(
            img_cc,
            branch_a=branch_a,
            branch_b=branch_b,
            return_intermediates=return_intermediates,
            intermediates=intermediates,
            timings_ms=timings_ms,
            info=info,
            stages_skipped=stages_skipped,
        )

        # 7: Sharpening
        # Note: per ARCHITECTURE.md §5.6, "if neither branch is enabled, the colour-corrected
        # image is the output".
        t0 = time.perf_counter()
        neither_branch = (branch_a is None) and (branch_b is None)
        if self.cfg.sharpen.enabled and not neither_branch:
            sharpened = unsharp_mask(
                fused,
                sigma=self.cfg.sharpen.sigma,
                amount=self.cfg.sharpen.amount,
            )
        else:
            sharpened = fused.copy()
            stages_skipped.append("sharpen")
        timings_ms["sharpen"] = (time.perf_counter() - t0) * 1000.0
        timings_ms["total"] = (time.perf_counter() - t_total_start) * 1000.0

        output = np.ascontiguousarray(np.clip(sharpened, 0.0, 1.0), dtype=np.float32)
        if return_intermediates:
            intermediates["sharpened"] = output.copy()

        info["stages_skipped"] = stages_skipped
        return EnhanceResult(
            output=output,
            intermediates=intermediates,
            timings_ms=timings_ms,
            info=info,
        )
