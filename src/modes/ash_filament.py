"""
Mode 5: Ash Filament — Ash Field & Exposed Filaments

Smoke/Ash Buffer:
    Persistent 1/4-resolution float32 density buffer.
    Each frame: diffuse (Gaussian blur) + advect upward (buoyancy) + decay (0.95).
    Hand movement stirs density via velocity splatting.

High-Voltage Filaments:
    When both hands detected, pair fingertips across hands.
    Render ultra-fine white-hot filaments with crimson halation
    using recursive midpoint displacement (cracking across negative space).

Data Flow:
    HandState[] → velocity splats → density buffer (diffuse + advect + decay)
        │
        ▼
    Upsample density → VFX layer (charcoal smoke + crimson embers)
        │
        ▼
    Two hands → fingertip pairing → midpoint displacement filaments
        │
        ▼
    Composite filaments (additive) onto VFX layer
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    ASH_BUFFER_SCALE, ASH_DIFFUSION, ASH_BUOYANCY, ASH_BLUR_KERNEL,
    FILAMENT_RECURSION, FILAMENT_HALATION,
    PARTICLE_DRAG, GRAVITY_ACCEL,
    MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_CHARCOAL, COLOR_ASH,
    COLOR_BURNT_EMBER,
)
from src.tracker import Gesture
from src.modes.base import BaseMode, create_vfx_layer, clear_vfx_layer
from src.tracker import HandState


@dataclass
class Filament:
    """Midpoint displacement filament between two points."""
    start: np.ndarray
    end: np.ndarray
    life: float
    max_life: float
    segments: list[np.ndarray] = field(default_factory=list)

    def generate(self, recursion: int = FILAMENT_RECURSION, jitter_scale: float = 1.0):
        """Recursive midpoint displacement."""
        self.segments = [self.start.copy(), self.end.copy()]

        def displace(pts: list, depth: int):
            if depth >= recursion:
                return
            new_pts = []
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                mid = (a + b) * 0.5
                # Perpendicular jitter
                perp = np.array([-(b[1] - a[1]), b[0] - a[0]], dtype=np.float32)
                perp_len = np.linalg.norm(perp)
                if perp_len > 0:
                    # Jitter decreases with depth
                    jitter = random.uniform(-jitter_scale, jitter_scale) * (0.5 ** depth)
                    perp = perp / perp_len * jitter
                mid += perp
                new_pts.extend([a, mid])
            new_pts.append(pts[-1])
            return displace(new_pts, depth + 1)

        displace(self.segments, 0)

    def render(self, vfx: np.ndarray, color: tuple, halation_color: tuple,
               intensity: float, halation_radius: int):
        """Draw filament with halation glow."""
        if len(self.segments) < 2:
            return

        core_color = tuple((np.array(color, dtype=np.float32) * intensity).tolist())
        halo_color = tuple((np.array(halation_color, dtype=np.float32) * intensity * 0.15).tolist())

        # Draw halation (wider, dimmer)
        if halation_radius > 0:
            pts_halo = np.array(self.segments, dtype=np.int32)
            cv2.polylines(vfx, [pts_halo], False, halo_color, halation_radius, cv2.LINE_AA)

        # Draw core (thin, bright)
        pts_core = np.array(self.segments, dtype=np.int32)
        cv2.polylines(vfx, [pts_core], False, core_color, 1, cv2.LINE_AA)


class AshFilamentMode(BaseMode):
    name = "ASH_FILAMENT"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

        # Density buffer at 1/4 resolution
        self.buffer_h = int(height * ASH_BUFFER_SCALE)
        self.buffer_w = int(width * ASH_BUFFER_SCALE)
        self.density = np.zeros((self.buffer_h, self.buffer_w), dtype=np.float32)
        self.velocity_x = np.zeros((self.buffer_h, self.buffer_w), dtype=np.float32)
        self.velocity_y = np.zeros((self.buffer_h, self.buffer_w), dtype=np.float32)

        # Filaments
        self.filaments: list[Filament] = []

        # Ember particles (for stirring visualization)
        self.embers: list = []

    def reset(self):
        super().reset()
        self.density.fill(0.0)
        self.velocity_x.fill(0.0)
        self.velocity_y.fill(0.0)
        self.filaments.clear()
        self.embers.clear()

    def _splat_velocity(self, hands: list[HandState]):
        """Add hand velocity to density buffer velocity field."""
        for h in hands:
            for i in range(21):
                x = h.landmarks[i, 0] * ASH_BUFFER_SCALE
                y = h.landmarks[i, 1] * ASH_BUFFER_SCALE
                vx = h.velocity[i, 0] * ASH_BUFFER_SCALE
                vy = h.velocity[i, 1] * ASH_BUFFER_SCALE

                ix, iy = int(x), int(y)
                if 0 <= ix < self.buffer_w and 0 <= iy < self.buffer_h:
                    # Splats with Gaussian falloff
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            sx, sy = ix + dx, iy + dy
                            if 0 <= sx < self.buffer_w and 0 <= sy < self.buffer_h:
                                w = math.exp(-(dx*dx + dy*dy) / 2.0)
                                self.velocity_x[sy, sx] += vx * w * 0.1
                                self.velocity_y[sy, sx] += vy * w * 0.1

    def _advect_diffuse_decay(self, dt: float):
        """Semi-Lagrangian advection + Gaussian diffusion + exponential decay."""
        # Simple Eulerian advection (stable for small dt)
        # We'll use a simpler approach: blur + upward bias + decay

        # Diffusion via Gaussian blur
        if ASH_BLUR_KERNEL > 0:
            self.density = cv2.GaussianBlur(self.density, (ASH_BLUR_KERNEL, ASH_BLUR_KERNEL), 0)

        # Buoyancy: shift density upward
        if ASH_BUOYANCY > 0:
            shift_px = int(ASH_BUOYANCY * dt * ASH_BUFFER_SCALE)
            if shift_px > 0:
                self.density[:-shift_px, :] = self.density[shift_px:, :].copy()
                self.density[-shift_px:, :] = 0

        # Decay
        self.density *= ASH_DIFFUSION

        # Clamp
        np.clip(self.density, 0.0, 1.0, out=self.density)

    def _spawn_filaments(self, hands: list[HandState]):
        """Create filaments between paired fingertips of two hands."""
        self.filaments.clear()
        if len(hands) != 2:
            return

        tip_indices = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky

        for i, tip_idx in enumerate(tip_indices):
            start = hands[0].landmarks[tip_idx].astype(np.float32)
            end = hands[1].landmarks[tip_idx].astype(np.float32)

            # Only create if hands are reasonably separated
            dist = np.linalg.norm(start - end)
            if dist > 50:
                fil = Filament(
                    start=start,
                    end=end,
                    life=0.5,  # Short life, regenerate each frame
                    max_life=0.5
                )
                fil.generate()
                self.filaments.append(fil)

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        # ─── Velocity Splatting ────────────────────────────────────
        self._splat_velocity(hands)

        # ─── Density Advection-Diffusion-Decay ─────────────────────
        self._advect_diffuse_decay(dt)

        # ─── Add Density from Hand Presence ────────────────────────
        for h in hands:
            # Add density at palm positions
            px = int(h.palm_center[0] * ASH_BUFFER_SCALE)
            py = int(h.palm_center[1] * ASH_BUFFER_SCALE)
            if 0 <= px < self.buffer_w and 0 <= py < self.buffer_h:
                cv2.circle(self.density, (px, py), 8, 0.3, -1)

        # ─── Filaments ─────────────────────────────────────────────
        self._spawn_filaments(hands)

    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        clear_vfx_layer(vfx_layer)

        # ─── Upsample Density Buffer to VFX ────────────────────────
        if np.any(self.density > 0.01):
            # Upsample to full resolution
            density_up = cv2.resize(self.density, (self.width, self.height),
                                   interpolation=cv2.INTER_LINEAR)

            # Charcoal smoke base
            vfx_layer[:, :, 0] += density_up * 0.35  # Blue (charcoal)
            vfx_layer[:, :, 1] += density_up * 0.30  # Green
            vfx_layer[:, :, 2] += density_up * 0.25  # Red

            # Crimson ember highlights in high-density regions
            ember_mask = density_up > 0.4
            if np.any(ember_mask):
                vfx_layer[ember_mask, 0] += density_up[ember_mask] * 0.15  # Blue
                vfx_layer[ember_mask, 1] += density_up[ember_mask] * 0.05  # Green
                vfx_layer[ember_mask, 2] += density_up[ember_mask] * 0.40  # Red (crimson)

        # ─── Filaments ─────────────────────────────────────────────
        for fil in self.filaments:
            fil.render(vfx_layer,
                      COLOR_BONE_WHITE,
                      COLOR_BLOOD_CRIMSON,
                      intensity=0.8,
                      halation_radius=FILAMENT_HALATION)

        # ─── Subtle Central Glow when Two Hands ───────────────────
        # (Handled by filament density naturally)