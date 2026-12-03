"""
Mode 1: Singularity — Gravitational Lensing Event Horizon

Physics:
    Schwarzschild metric radial deflection (weak-field approximation):
        Δr = R_s² / (r + ε)
    where R_s = Schwarzschild radius, r = distance from center, ε = softening.

    Inverse mapping for cv2.remap: given output pixel (x,y), find input pixel
    that maps to it via lensing equation. This avoids holes in the output.

    Photon sphere at r = 1.5 R_s rendered as bone-white ring with halation.
    Ash particles orbit with centripetal gravity + drag.

Data Flow:
    HandState (CLOSED_FIST anchors position, two-hand distance scales R_s)
        │
        ▼
    Update singularity position, velocity, R_s
        │
        ▼
    Precompute remap grids (map_x, map_y) for lensing shader
        │
        ▼
    Render: remap graded frame → mask horizon → draw photon ring → orbit ash
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    SINGULARITY_BASE_RS, SINGULARITY_MIN_RS, SINGULARITY_MAX_RS,
    PHOTON_RING_WIDTH, PHOTON_RING_FADE, ASH_PARTICLE_COUNT,
    ORBIT_GRAVITY, ORBIT_DRAG, PARTICLE_DRAG, GRAVITY_ACCEL,
    MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_BURNT_EMBER, COLOR_ASH,
)
from src.tracker import Gesture
from src.modes.base import BaseMode, create_vfx_layer, clear_vfx_layer
from src.tracker import HandState


@dataclass
class AshParticle:
    """Orbiting ash/ember particle with position, velocity, life."""
    pos: np.ndarray          # (2,) float32 screen px
    vel: np.ndarray          # (2,) float32 px/s
    life: float              # Remaining life (s)
    max_life: float          # Initial life (s)
    color: np.ndarray        # (3,) float32 BGR [0,1]
    size: float              # Radius (px)

    def update(self, dt: float, center: np.ndarray, rs: float):
        """Physics: central gravity + drag + subtle brownian motion."""
        # Vector to center
        to_center = center - self.pos
        dist = np.linalg.norm(to_center) + 1e-3

        # Gravitational acceleration toward center (inverse square)
        if dist > rs:
            accel_mag = ORBIT_GRAVITY * (rs * rs) / (dist * dist)
            accel = to_center * (accel_mag / dist)
        else:
            # Inside horizon: fall inward rapidly
            accel = to_center * (ORBIT_GRAVITY * 10.0 / dist)

        # Drag
        self.vel *= ORBIT_DRAG
        self.vel += accel * dt

        # Subtle thermal jitter
        self.vel += np.random.normal(0, 5.0, 2)

        # Integrate
        self.pos += self.vel * dt
        self.life -= dt

        # Respawn if dead or captured
        if self.life <= 0 or dist < rs * 0.5:
            self.respawn(center, rs)

    def respawn(self, center: np.ndarray, rs: float):
        """Spawn in orbital ring around photon sphere (1.5-3 R_s)."""
        angle = np.random.uniform(0, 2 * math.pi)
        r = np.random.uniform(1.5 * rs, 3.0 * rs)
        self.pos = center + np.array([r * math.cos(angle), r * math.sin(angle)], dtype=np.float32)

        # Tangential velocity for orbit
        v_orbital = math.sqrt(ORBIT_GRAVITY * rs * rs / r) * 0.7  # Sub-Keplerian
        tang = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float32)
        self.vel = tang * v_orbital + np.random.normal(0, 10.0, 2).astype(np.float32)

        self.life = self.max_life = np.random.uniform(MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE)
        # Color: bone-white → ember → ash
        choice = np.random.random()
        if choice < 0.4:
            self.color = np.array(COLOR_BONE_WHITE, dtype=np.float32) / 255.0
        elif choice < 0.7:
            self.color = np.array(COLOR_BURNT_EMBER, dtype=np.float32) / 255.0
        else:
            self.color = np.array(COLOR_ASH, dtype=np.float32) / 255.0
        self.size = np.random.uniform(1.0, 2.5)


class SingularityMode(BaseMode):
    name = "SINGULARITY"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

        # Singularity state
        self.center = np.array([width * 0.5, height * 0.5], dtype=np.float32)
        self.velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.rs = SINGULARITY_BASE_RS  # Schwarzschild radius (px)

        # Lensing remap grids (precomputed when rs changes significantly)
        self._map_x: np.ndarray | None = None
        self._map_y: np.ndarray | None = None
        self._last_rs = -1.0
        self._grid_dirty = True

        # Ash particles
        self.particles: list[AshParticle] = []

        # Impact flash state
        self._flash_timer = 0.0
        self._slingshot_armed = False

    def reset(self):
        super().reset()
        self.center = np.array([self.width * 0.5, self.height * 0.5], dtype=np.float32)
        self.velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.rs = SINGULARITY_BASE_RS
        self._grid_dirty = True
        self._flash_timer = 0.0
        self._slingshot_armed = False
        self.particles.clear()
        for _ in range(ASH_PARTICLE_COUNT):
            p = AshParticle(
                pos=np.zeros(2, dtype=np.float32),
                vel=np.zeros(2, dtype=np.float32),
                life=0.0, max_life=0.0,
                color=np.zeros(3, dtype=np.float32),
                size=1.0
            )
            p.respawn(self.center, self.rs)
            self.particles.append(p)

    def _update_remap_grids(self):
        """Precompute inverse lensing maps for cv2.remap."""
        if not self._grid_dirty and abs(self.rs - self._last_rs) < 2.0:
            return

        h, w = self.height, self.width
        cx, cy = self.center
        rs = self.rs
        rs2 = rs * rs

        # Create coordinate grids
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        r = np.hypot(dx, dy) + 1e-3

        # Inverse lensing: find source coordinate that maps to (xx, yy)
        # Forward: r_out = r_in + rs2 / r_in
        # Inverse: solve r_in^2 - r_out*r_in + rs2 = 0
        # r_in = (r_out - sqrt(r_out^2 - 4*rs2)) / 2  (for r_out > 2*rs)
        # For r_out <= 2*rs: inside photon sphere, map to horizon boundary

        discriminant = r * r - 4.0 * rs2
        mask_outside = discriminant > 0
        r_in = np.zeros_like(r)

        # Outside photon sphere: two solutions, take the outer one (larger r_in)
        r_in[mask_outside] = (r[mask_outside] + np.sqrt(discriminant[mask_outside])) * 0.5

        # Inside or at photon sphere: clamp to horizon (r = rs)
        r_in[~mask_outside] = rs

        # Scale factor from output radius to input radius
        scale = r_in / r
        scale[r < rs] = 0.0  # Event horizon: map to single point (will be masked black)

        map_x = (cx + dx * scale).astype(np.float32)
        map_y = (cy + dy * scale).astype(np.float32)

        self._map_x = map_x
        self._map_y = map_y
        self._last_rs = rs
        self._grid_dirty = False

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        # ─── Input: Anchor & Scale ─────────────────────────────────
        fist_hands = [h for h in hands if h.gesture == Gesture.CLOSED_FIST]

        if fist_hands:
            # Anchor to first fist (palm center)
            target = fist_hands[0].palm_center.astype(np.float32)
            self._slingshot_armed = True

            # Spring-damper to target (critical damping)
            spring_k = 30.0
            damp_c = 2.0 * math.sqrt(spring_k)
            to_target = target - self.center
            accel = to_target * spring_k - self.velocity * damp_c
            self.velocity += accel * dt
        else:
            # No anchor: free motion with drag
            if self._slingshot_armed:
                # Just released: impart velocity from hand if moving fast
                for h in hands:
                    palm_vel = np.mean(h.velocity, axis=0)
                    if np.linalg.norm(palm_vel) > 400:  # px/s threshold
                        self.velocity = palm_vel.astype(np.float32)
                        break
                self._slingshot_armed = False

            self.velocity *= PARTICLE_DRAG  # Air drag
            # Subtle gravity toward frame center
            to_center = np.array([self.width * 0.5, self.height * 0.5], dtype=np.float32) - self.center
            self.velocity += to_center * 0.5 * dt

        # Integrate position
        self.center += self.velocity * dt

        # Clamp to frame with bounce
        margin = self.rs + 20
        for i, (pos, vel, lim) in enumerate(zip(self.center, self.velocity, [self.width, self.height])):
            if pos < margin:
                self.center[i] = margin
                self.velocity[i] *= -0.5
            elif pos > lim - margin:
                self.center[i] = lim - margin
                self.velocity[i] *= -0.5

        # ─── Two-hand scale ────────────────────────────────────────
        if len(hands) == 2:
            d = np.linalg.norm(hands[0].palm_center - hands[1].palm_center)
            # Normalize by frame diagonal
            norm_d = d / math.hypot(self.width, self.height)
            # Map to scale range
            scale = np.interp(norm_d, [0.1, 0.6], [SINGULARITY_MIN_RS / SINGULARITY_BASE_RS, SINGULARITY_MAX_RS / SINGULARITY_BASE_RS])
            new_rs = np.clip(SINGULARITY_BASE_RS * scale, SINGULARITY_MIN_RS, SINGULARITY_MAX_RS)
            if abs(new_rs - self.rs) > 1.0:
                self.rs = new_rs
                self._grid_dirty = True

        # ─── Update particles ──────────────────────────────────────
        for p in self.particles:
            p.update(dt, self.center, self.rs)

        # ─── Update remap grids ────────────────────────────────────
        self._update_remap_grids()

    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        clear_vfx_layer(vfx_layer)

        if self._map_x is None or self._map_y is None:
            return

        # ─── Gravitational Lensing (remap graded frame) ────────────
        # Note: frame here is RAW webcam frame. CinemaRenderer will grade it.
        # But we need the GRADED frame for lensing. Since renderer grades first,
        # we can't lens the graded frame here. Instead, lens the raw frame
        # and let renderer grade the result? No — the architecture says:
        # "VFX layer where modes draw their physics/optical effects"
        # and lensing is an optical effect on the BACKGROUND.
        #
        # Correct approach: Mode 1 renders lensed background INTO vfx_layer
        # as an additive/replacement layer. But vfx_layer is composited ADDITIVELY
        # on top of graded frame. For lensing, we need REPLACEMENT.
        #
        # Solution: Render lensed frame to vfx_layer with alpha=1 (opaque),
        # then CinemaRenderer should use "replace" blend for this mode.
        # But architecture says additive. Compromise: render lensed frame
        # as vfx_layer, and in renderer, if vfx_layer has high luminance,
        # it dominates. Or: render lensed DIFFERENCE.
        #
        # Simpler: Since this is Mode 1 and defines the aesthetic,
        # render the full lensed scene to vfx_layer, and modify renderer
        # to detect "background replacement" modes. But that breaks abstraction.
        #
        # BEST: Render lensed raw frame to vfx_layer, then in renderer's
        # composite step, use vfx_layer as the base if it's "dense".
        # For now: render lensed frame to vfx_layer at full opacity.
        # The bloom + grain will still apply on top.

        # Remap raw frame through lensing
        lensed = cv2.remap(frame, self._map_x, self._map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Convert to float32 [0,1] for vfx_layer
        vfx_layer[:, :] = lensed.astype(np.float32) / 255.0

        # ─── Event Horizon Mask (pure black) ───────────────────────
        h, w = vfx_layer.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        dx = xx - self.center[0]
        dy = yy - self.center[1]
        r2 = dx * dx + dy * dy
        horizon_mask = r2 < (self.rs * self.rs)
        vfx_layer[horizon_mask] = 0.0

        # ─── Photon Ring (1.5 * R_s) ──────────────────────────────
        photon_r = 1.5 * self.rs
        ring_mask = np.abs(np.sqrt(r2) - photon_r) < (PHOTON_RING_WIDTH * 0.5)
        # Bone-white core
        vfx_layer[ring_mask] = np.array(COLOR_BONE_WHITE, dtype=np.float32) / 255.0

        # Outer halo fade (burnt ember / crimson)
        outer_mask = (np.sqrt(r2) > photon_r) & (np.sqrt(r2) < photon_r * 1.4)
        if np.any(outer_mask):
            fade = 1.0 - (np.sqrt(r2[outer_mask]) - photon_r) / (photon_r * 0.4)
            fade = np.clip(fade ** PHOTON_RING_FADE, 0, 1)
            halo_color = np.array(COLOR_BURNT_EMBER, dtype=np.float32) / 255.0
            vfx_layer[outer_mask] += halo_color * fade[:, np.newaxis] * 0.3

        # ─── Orbiting Ash Particles ───────────────────────────────
        for p in self.particles:
            x, y = int(p.pos[0]), int(p.pos[1])
            if 0 <= x < w and 0 <= y < h:
                alpha = p.life / p.max_life
                vfx_layer[y, x] += p.color * alpha * 0.8

        # ─── Singularity Core Glow (subtle) ───────────────────────
        # Faint crimson glow at horizon edge
        core_mask = (r2 > self.rs * self.rs) & (r2 < (self.rs * 1.05) ** 2)
        if np.any(core_mask):
            glow = 1.0 - (np.sqrt(r2[core_mask]) - self.rs) / (self.rs * 0.05)
            vfx_layer[core_mask] += np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0 * glow[:, np.newaxis] * 0.15