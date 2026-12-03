"""
Cinema Renderer — Bleach-Bypass Grade + Halation Bloom + Film Grain + Letterbox + HUD

Data Flow:
    Raw Webcam Frame (BGR)
        │
        ▼
    Bleach-Bypass Grade (desaturate + S-curve LUT + cold tint + vignette)
        │
        ▼
    VFX Layer (modes draw physics/optical effects here, alpha-blended)
        │
        ▼
    Halation Bloom (2-pass downsampled Gaussian on VFX highlights)
        │
        ▼
    Composite: graded_frame + bloom_vfx
        │
        ▼
    Film Grain (vectorized Gaussian noise)
        │
        ▼
    2.39:1 Letterbox (black bars top/bottom)
        │
        ▼
    HUD Overlay (hairline text in letterbox margin)
        │
        ▼
    Final Output Frame
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    DESATURATE_FACTOR, SHADOW_CRUSH, HIGHLIGHT_ROLL,
    COLD_TINT_STRENGTH, VIGNETTE_STRENGTH, VIGNETTE_EXPONENT,
    BLOOM_THRESHOLD, BLOOM_GAIN, BLOOM_KNEE, BLOOM_RADIUS_1, BLOOM_RADIUS_2,
    BLOOM_COMPOSITE_GAIN,
    GRAIN_INTENSITY, GRAIN_SIZE,
    LETTERBOX_RATIO, HUD_FONT_SCALE, HUD_LINE_THICKNESS,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON,
)


@dataclass
class CinemaRenderer:
    """
    Stateless-ish renderer maintaining precomputed LUTs, vignette mask,
    bloom downsample pyramids, and grain noise buffers.
    """
    width: int = FRAME_WIDTH
    height: int = FRAME_HEIGHT

    # Precomputed assets (initialized in _build_assets)
    _lut_bypass: np.ndarray = None          # (256, 1, 3) BGR LUT for bleach-bypass
    _vignette: np.ndarray = None            # (H, W, 1) radial falloff [0,1]
    _letterbox_mask: np.ndarray = None      # (H, W, 3) black bars mask
    _letterbox_top: int = 0                 # Top bar height (px)
    _letterbox_bottom: int = 0              # Bottom bar start (px)
    _bloom_ds1_shape: tuple = None          # (H//4, W//4)
    _bloom_ds2_shape: tuple = None          # (H//8, W//8)
    _grain_buffer: np.ndarray = None        # (H, W, 3) reusable noise buffer

    def __post_init__(self):
        self._build_assets()

    def _build_assets(self):
        """Precompute all static lookup tables and masks."""
        w, h = self.width, self.height

        # ─── Bleach-Bypass LUT ─────────────────────────────────────
        # Desaturate → S-curve crush/roll → Cold tint in shadows
        x = np.linspace(0, 1, 256, dtype=np.float32)

        # S-curve: toe crush shadows, shoulder roll highlights
        # f(x) = x^γ / (x^γ + (1-x)^γ)  (smoothstep-like)
        # Simplified: piecewise power curves for toe/shoulder
        toe = x < SHADOW_CRUSH
        shoulder = x > HIGHLIGHT_ROLL
        mid = ~(toe | shoulder)

        y = np.zeros_like(x)
        y[toe] = (x[toe] / SHADOW_CRUSH) ** 0.6 * SHADOW_CRUSH  # Crush: lift blacks
        y[shoulder] = 1.0 - (1.0 - x[shoulder]) ** 0.7 * (1.0 - HIGHLIGHT_ROLL)  # Roll: compress highlights
        y[mid] = SHADOW_CRUSH + (x[mid] - SHADOW_CRUSH) / (HIGHLIGHT_ROLL - SHADOW_CRUSH) * (1.0 - HIGHLIGHT_ROLL - SHADOW_CRUSH)

        # Desaturate: blend RGB → luminance
        # LUT stores BGR multipliers per input luminance
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            val = y[i]
            # Cold tint: push blue in shadows, neutral in highlights
            blue_gain = 1.0 + COLD_TINT_STRENGTH * (1.0 - val)
            red_gain = 1.0 - COLD_TINT_STRENGTH * 0.5 * (1.0 - val)
            lut[i, 0, 0] = np.clip(val * blue_gain * 255, 0, 255)   # B
            lut[i, 0, 1] = np.clip(val * 255, 0, 255)               # G
            lut[i, 0, 2] = np.clip(val * red_gain * 255, 0, 255)    # R
        self._lut_bypass = lut

        # ─── Vignette Mask ─────────────────────────────────────────
        # Radial falloff: cos^4(theta) ≈ (1 - r^2)^2 for small angles
        # Exponent 2.2 ≈ physical lens cosine^4 falloff
        yy, xx = np.ogrid[:h, :w]
        cx, cy = w * 0.5, h * 0.5
        rx = (xx - cx) / (w * 0.5)
        ry = (yy - cy) / (h * 0.5)
        r2 = rx * rx + ry * ry
        vignette = np.clip(1.0 - r2, 0, 1) ** VIGNETTE_EXPONENT
        self._vignette = (1.0 - VIGNETTE_STRENGTH * (1.0 - vignette))[:, :, np.newaxis].astype(np.float32)

        # ─── Letterbox (2.39:1) ────────────────────────────────────
        target_h = int(w / LETTERBOX_RATIO)
        if target_h < h:
            top = (h - target_h) // 2
            bottom = top + target_h
        else:
            top = 0
            bottom = h
        self._letterbox_top = top
        self._letterbox_bottom = bottom

        mask = np.ones((h, w, 3), dtype=np.float32)
        if top > 0:
            mask[:top] = 0.0
        if bottom < h:
            mask[bottom:] = 0.0
        self._letterbox_mask = mask

        # ─── Bloom Downsample Shapes ───────────────────────────────
        self._bloom_ds1_shape = (h // 4, w // 4)
        self._bloom_ds2_shape = (h // 8, w // 8)

        # ─── Grain Buffer ──────────────────────────────────────────
        self._grain_buffer = np.zeros((h, w, 3), dtype=np.float32)

    # ──────────────────────────────────────────────────────────────
    # Public Pipeline
    # ──────────────────────────────────────────────────────────────
    def render(self, raw_frame: np.ndarray, vfx_layer: np.ndarray,
               mode_name: str, fps: float, dt: float,
               extra_hud: dict[str, str] | None = None) -> np.ndarray:
        """
        Full cinema pipeline: grade → bloom → composite → grain → letterbox → HUD.
        raw_frame: (H, W, 3) uint8 BGR from webcam
        vfx_layer: (H, W, 3) float32 [0,1] or uint8 from mode renderer
        Returns: final display frame (H, W, 3) uint8 BGR
        """
        # 1. Bleach-bypass grade raw frame
        graded = self._grade_frame(raw_frame)

        # 2. Prepare VFX layer (ensure float32 [0,1])
        if vfx_layer.dtype != np.float32:
            vfx = vfx_layer.astype(np.float32) / 255.0
        else:
            vfx = vfx_layer

        # 3. Halation bloom on VFX highlights
        bloom = self._halation_bloom(vfx)

        # 4. Composite: graded (base) + bloom (additive)
        # graded is uint8 [0,255], bloom is float32 [0,1]
        comp = graded.astype(np.float32) / 255.0
        comp += bloom * BLOOM_COMPOSITE_GAIN
        comp = np.clip(comp, 0, 1)

        # 5. Film grain
        comp = self._apply_grain(comp)

        # 6. Back to uint8
        out = (comp * 255).astype(np.uint8)

        # 7. Letterbox (multiply by mask)
        out = (out.astype(np.float32) * self._letterbox_mask).astype(np.uint8)

        # 8. HUD overlay
        self._draw_hud(out, mode_name, fps, dt, extra_hud)

        return out

    # ──────────────────────────────────────────────────────────────
    # Bleach-Bypass Grade
    # ──────────────────────────────────────────────────────────────
    def _grade_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply bleach-bypass look: desaturate + S-curve + cold tint + vignette.
        Uses precomputed LUT for speed.
        """
        # Desaturate: convert to YUV, scale saturation, back to BGR
        # But LUT already encodes desaturation + curve + tint
        # So just apply LUT directly to each channel
        graded = cv2.LUT(frame, self._lut_bypass)

        # Apply vignette (multiply)
        graded = (graded.astype(np.float32) * self._vignette).astype(np.uint8)

        return graded

    # ──────────────────────────────────────────────────────────────
    # Halation Bloom (2-pass downsampled Gaussian)
    # ──────────────────────────────────────────────────────────────
    def _halation_bloom(self, vfx: np.ndarray) -> np.ndarray:
        """
        Extract highlights from VFX layer, blur at 1/4 and 1/8 resolution,
        upsample and combine for organic film halation.
        vfx: (H, W, 3) float32 [0,1]
        Returns: bloom layer (H, W, 3) float32 [0,1]
        """
        h, w = vfx.shape[:2]

        # Luminance for threshold (ITU-R BT.709)
        lum = 0.2126 * vfx[:, :, 2] + 0.7152 * vfx[:, :, 1] + 0.0722 * vfx[:, :, 0]

        # Soft threshold with knee (smoothstep)
        # f(x) = 0 if x < thresh-knee; (x-thresh+knee)^2/(4*knee) if in knee; x-thresh if > thresh+knee
        knee = BLOOM_KNEE
        thresh = BLOOM_THRESHOLD
        t_low = thresh - knee
        t_high = thresh + knee

        mask = np.zeros_like(lum)
        # Below low threshold: 0
        # In knee: quadratic rise
        in_knee = (lum > t_low) & (lum <= t_high)
        mask[in_knee] = ((lum[in_knee] - t_low) / (2 * knee)) ** 2
        # Above high: linear
        above = lum > t_high
        mask[above] = (lum[above] - thresh) / (1.0 - thresh)

        # Apply gain
        highlights = vfx * mask[:, :, np.newaxis] * BLOOM_GAIN

        # Pass 1: 1/4 resolution
        ds1 = cv2.resize(highlights, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        ds1 = cv2.GaussianBlur(ds1, (0, 0), BLOOM_RADIUS_1 / 4.0)

        # Pass 2: 1/8 resolution
        ds2 = cv2.resize(ds1, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        ds2 = cv2.GaussianBlur(ds2, (0, 0), BLOOM_RADIUS_2 / 8.0)

        # Upsample and combine
        up1 = cv2.resize(ds2, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR)
        combined_ds = cv2.addWeighted(ds1, 0.6, up1, 0.4, 0)

        # Final upsample to full resolution
        bloom = cv2.resize(combined_ds, (w, h), interpolation=cv2.INTER_LINEAR)

        return np.clip(bloom, 0, 1)

    # ──────────────────────────────────────────────────────────────
    # Film Grain
    # ──────────────────────────────────────────────────────────────
    def _apply_grain(self, frame: np.ndarray) -> np.ndarray:
        """
        Add subtle live film grain. Vectorized Gaussian noise.
        frame: (H, W, 3) float32 [0,1]
        """
        h, w = frame.shape[:2]

        if GRAIN_SIZE == 1:
            noise = np.random.normal(0, GRAIN_INTENSITY, (h, w, 3)).astype(np.float32)
        else:
            # Block grain for performance
            bh, bw = h // GRAIN_SIZE, w // GRAIN_SIZE
            noise_small = np.random.normal(0, GRAIN_INTENSITY, (bh, bw, 3)).astype(np.float32)
            noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_NEAREST)

        return np.clip(frame + noise, 0, 1)

    # ──────────────────────────────────────────────────────────────
    # HUD Overlay
    # ──────────────────────────────────────────────────────────────
    def _draw_hud(self, frame: np.ndarray, mode_name: str, fps: float, dt: float,
                  extra: dict[str, str] | None):
        """
        Razor-thin hairline HUD inside letterbox margin.
        Bone-white text, crimson accents for warnings.
        """
        h, w = frame.shape[:2]
        top = self._letterbox_top
        bottom = self._letterbox_bottom

        # Y positions: top margin (inside letterbox) and bottom margin
        y_top = max(12, top // 2)
        y_bot = min(h - 12, bottom + (h - bottom) // 2)

        font = cv2.FONT_HERSHEY_PLAIN
        scale = HUD_FONT_SCALE
        thick = HUD_LINE_THICKNESS
        color_wht = COLOR_BONE_WHITE
        color_crm = COLOR_BLOOD_CRIMSON

        # Top-left: Mode name
        cv2.putText(frame, f"[{mode_name}]", (8, y_top), font, scale, color_wht, thick, cv2.LINE_AA)

        # Top-right: FPS
        fps_text = f"{fps:.0f} FPS  {dt*1000:.1f}ms"
        (tw, _), _ = cv2.getTextSize(fps_text, font, scale, thick)
        cv2.putText(frame, fps_text, (w - tw - 8, y_top), font, scale, color_wht, thick, cv2.LINE_AA)

        # Bottom-left: Extra telemetry
        if extra:
            x = 8
            for key, val in extra.items():
                text = f"{key}: {val}"
                cv2.putText(frame, text, (x, y_bot), font, scale, color_wht, thick, cv2.LINE_AA)
                (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
                x += tw + 16

        # Bottom-right: Gesture hint (crimson)
        hint = "PEACE 1.5s → NEXT MODE"
        (tw, _), _ = cv2.getTextSize(hint, font, scale, thick)
        cv2.putText(frame, hint, (w - tw - 8, y_bot), font, scale, color_crm, thick, cv2.LINE_AA)

        # Hairline separators at letterbox edges
        if top > 0:
            cv2.line(frame, (0, top), (w, top), color_wht, 1, cv2.LINE_AA)
        if bottom < h:
            cv2.line(frame, (0, bottom), (w, bottom), color_wht, 1, cv2.LINE_AA)