"""
Mode 2: Fracture — Impact Frame & Fracture (Duality)

State Machine:
    SEPARATE -> IMPACT (0.2s psychological impact frame) -> FUSED -> COOLDOWN

Physics:
    SEPARATE: Left hand = gravity well (bone-white/silver, inward pull)
              Right hand = shockwave field (blood-crimson, outward push)

    IMPACT:   When palm distance < PALM_COLLISION_THRESH
              0.2s high-contrast negative/invert flash
              Horizontal crimson chromatic split (±14px decaying to 0)

    FUSED:    Unstable crackling core between hands
              Procedural lightning filaments (midpoint displacement)
              Snapping between fingertips

Data Flow:
    HandState[] (two hands)
        │
        ▼
    State machine update (distance, gestures, timer)
        │
        ▼
    Render: gravity well particles + shockwave rings + lightning
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum, auto

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    IMPACT_FLASH_DURATION, CHROMATIC_SPLIT_MAX,
    FUSED_CORE_LIFE, LIGHTNING_SEGMENTS, LIGHTNING_JITTER,
    PALM_COLLISION_THRESH,
    PARTICLE_DRAG, GRAVITY_ACCEL,
    MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_SILVER, COLOR_ASH,
    COLOR_BURNT_EMBER,
)
from src.tracker import Gesture
from src.modes.base import BaseMode, create_vfx_layer, clear_vfx_layer, draw_line_vfx
from src.tracker import HandState


class FractureState(Enum):
    SEPARATE = auto()
    IMPACT = auto()
    FUSED = auto()
    COOLDOWN = auto()


@dataclass
class GravityParticle:
    """Particle pulled toward left hand (gravity well)."""
    pos: np.ndarray
    vel: np.ndarray
    life: float
    max_life: float
    color: np.ndarray
    size: float

    def update(self, dt: float, center: np.ndarray, pull_strength: float):
        to_center = center - self.pos
        dist = np.linalg.norm(to_center) + 1e-3
        # Inverse square pull
        accel = to_center * (pull_strength / (dist * dist))
        self.vel *= PARTICLE_DRAG
        self.vel += accel * dt
        self.vel += np.random.normal(0, 5.0, 2)
        self.pos += self.vel * dt
        self.life -= dt

    def respawn(self, center: np.ndarray, radius: float):
        angle = random.uniform(0, 2 * math.pi)
        r = random.uniform(radius * 1.5, radius * 3.0)
        self.pos = center + np.array([r * math.cos(angle), r * math.sin(angle)], dtype=np.float32)
        self.vel = np.random.normal(0, 20.0, 2).astype(np.float32)
        self.life = self.max_life = random.uniform(MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE)
        self.color = np.array(random.choice([COLOR_BONE_WHITE, COLOR_SILVER]), dtype=np.float32) / 255.0
        self.size = random.uniform(1.0, 2.0)


@dataclass
class ShockwaveParticle:
    """Particle pushed outward from right hand (shockwave)."""
    pos: np.ndarray
    vel: np.ndarray
    life: float
    max_life: float
    color: np.ndarray
    size: float

    def update(self, dt: float, center: np.ndarray, push_strength: float):
        to_center = self.pos - center
        dist = np.linalg.norm(to_center) + 1e-3
        # Inverse square push
        accel = to_center * (push_strength / (dist * dist))
        self.vel *= PARTICLE_DRAG
        self.vel += accel * dt
        self.vel += np.random.normal(0, 8.0, 2)
        self.pos += self.vel * dt
        self.life -= dt

    def respawn(self, center: np.ndarray, radius: float):
        angle = random.uniform(0, 2 * math.pi)
        r = random.uniform(radius * 0.5, radius * 1.5)
        self.pos = center + np.array([r * math.cos(angle), r * math.sin(angle)], dtype=np.float32)
        # Initial burst velocity
        speed = random.uniform(200, 400)
        self.vel = np.array([speed * math.cos(angle), speed * math.sin(angle)], dtype=np.float32)
        self.life = self.max_life = random.uniform(0.3, 1.0)
        self.color = np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0
        self.size = random.uniform(2.0, 4.0)


@dataclass
class LightningFilament:
    """Midpoint displacement lightning between two points."""
    start: np.ndarray
    end: np.ndarray
    life: float
    max_life: float
    segments: list[np.ndarray] = field(default_factory=list)

    def generate(self, recursion: int = LIGHTNING_SEGMENTS, jitter: float = LIGHTNING_JITTER):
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
                    perp = perp / perp_len * random.uniform(-jitter, jitter) * (0.5 ** depth)
                mid += perp
                new_pts.extend([a, mid])
            new_pts.append(pts[-1])
            return displace(new_pts, depth + 1)

        displace(self.segments, 0)

    def update(self, dt: float):
        self.life -= dt
        # Regenerate every frame for crackling effect
        self.generate()

    def render(self, vfx: np.ndarray, color: tuple, intensity: float):
        if len(self.segments) < 2:
            return
        pts = np.array(self.segments, dtype=np.int32)
        cv2.polylines(vfx, [pts], False, np.array(color, dtype=np.float32) * intensity, 1, cv2.LINE_AA)


class FractureMode(BaseMode):
    name = "FRACTURE"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

        # State machine
        self.state = FractureState.SEPARATE
        self.state_timer = 0.0

        # Hand references
        self.left_hand: HandState | None = None
        self.right_hand: HandState | None = None

        # Particle systems
        self.gravity_particles: list[GravityParticle] = []
        self.shockwave_particles: list[ShockwaveParticle] = []
        self.lightnings: list[LightningFilament] = []

        # Impact flash
        self.impact_flash_timer = 0.0
        self.chromatic_split = 0.0

        # Fused core
        self.fused_core_pos = np.array([width * 0.5, height * 0.5], dtype=np.float32)
        self.fused_core_life = 0.0

    def reset(self):
        super().reset()
        self.state = FractureState.SEPARATE
        self.state_timer = 0.0
        self.left_hand = None
        self.right_hand = None
        self.gravity_particles.clear()
        self.shockwave_particles.clear()
        self.lightnings.clear()
        self.impact_flash_timer = 0.0
        self.chromatic_split = 0.0
        self.fused_core_life = 0.0

        # Initialize particles
        for _ in range(60):
            p = GravityParticle(
                pos=np.zeros(2, dtype=np.float32), vel=np.zeros(2, dtype=np.float32),
                life=0.0, max_life=0.0, color=np.zeros(3), size=1.0
            )
            self.gravity_particles.append(p)
        for _ in range(40):
            p = ShockwaveParticle(
                pos=np.zeros(2, dtype=np.float32), vel=np.zeros(2, dtype=np.float32),
                life=0.0, max_life=0.0, color=np.zeros(3), size=1.0
            )
            self.shockwave_particles.append(p)

    def _assign_hands(self, hands: list[HandState]):
        """Identify left/right hands by MediaPipe handedness."""
        self.left_hand = None
        self.right_hand = None
        for h in hands:
            if h.handedness == "Left":
                self.left_hand = h
            elif h.handedness == "Right":
                self.right_hand = h

    def _palm_distance(self) -> float:
        if self.left_hand and self.right_hand:
            return np.linalg.norm(self.left_hand.palm_center - self.right_hand.palm_center)
        return float('inf')

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        self._assign_hands(hands)
        dist = self._palm_distance()
        norm_dist = dist / math.hypot(self.width, self.height)

        # ─── State Machine ─────────────────────────────────────────
        if self.state == FractureState.SEPARATE:
            if norm_dist < PALM_COLLISION_THRESH:
                self.state = FractureState.IMPACT
                self.state_timer = IMPACT_FLASH_DURATION
                self.impact_flash_timer = IMPACT_FLASH_DURATION
                self.chromatic_split = CHROMATIC_SPLIT_MAX
                # Spawn fused core at midpoint
                if self.left_hand and self.right_hand:
                    self.fused_core_pos = (self.left_hand.palm_center + self.right_hand.palm_center) * 0.5
                    self.fused_core_life = FUSED_CORE_LIFE
                    # Create lightning filaments between fingertips
                    self._spawn_lightnings()

        elif self.state == FractureState.IMPACT:
            self.state_timer -= dt
            self.impact_flash_timer -= dt
            self.chromatic_split = max(0.0, self.chromatic_split - CHROMATIC_SPLIT_MAX * (dt / IMPACT_FLASH_DURATION))
            if self.state_timer <= 0:
                self.state = FractureState.FUSED

        elif self.state == FractureState.FUSED:
            self.fused_core_life -= dt
            # Check if hands separated
            if norm_dist > PALM_COLLISION_THRESH * 1.5:
                self.state = FractureState.COOLDOWN
                self.state_timer = 1.0

        elif self.state == FractureState.COOLDOWN:
            self.state_timer -= dt
            if self.state_timer <= 0:
                self.state = FractureState.SEPARATE

        # ─── Particle Updates ──────────────────────────────────────
        # Gravity well (left hand)
        if self.left_hand:
            center = self.left_hand.palm_center.astype(np.float32)
            scale = self.left_hand.hand_scale
            for p in self.gravity_particles:
                p.update(dt, center, scale * 5000.0)
                if p.life <= 0 or np.linalg.norm(p.pos - center) < scale * 0.3:
                    p.respawn(center, scale)

        # Shockwave (right hand)
        if self.right_hand:
            center = self.right_hand.palm_center.astype(np.float32)
            scale = self.right_hand.hand_scale
            for p in self.shockwave_particles:
                p.update(dt, center, scale * 3000.0)
                if p.life <= 0 or np.linalg.norm(p.pos - center) > scale * 4.0:
                    p.respawn(center, scale)

        # Lightnings (fused state)
        if self.state == FractureState.FUSED:
            for lg in self.lightnings:
                lg.update(dt)

    def _spawn_lightnings(self):
        """Create lightning between fingertips of both hands."""
        self.lightnings.clear()
        if not (self.left_hand and self.right_hand):
            return

        # Pair fingertips: thumb, index, middle, ring, pinky
        tip_indices = [4, 8, 12, 16, 20]
        for l_tip, r_tip in zip(tip_indices, tip_indices):
            start = self.left_hand.landmarks[l_tip].astype(np.float32)
            end = self.right_hand.landmarks[r_tip].astype(np.float32)
            lg = LightningFilament(start=start, end=end, life=FUSED_CORE_LIFE, max_life=FUSED_CORE_LIFE)
            lg.generate()
            self.lightnings.append(lg)

    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        clear_vfx_layer(vfx_layer)

        # ─── SEPARATE: Gravity Well + Shockwave ────────────────────
        if self.state in (FractureState.SEPARATE, FractureState.IMPACT, FractureState.FUSED):
            # Gravity particles (bone-white/silver)
            for p in self.gravity_particles:
                if p.life > 0:
                    x, y = int(p.pos[0]), int(p.pos[1])
                    if 0 <= x < self.width and 0 <= y < self.height:
                        alpha = p.life / p.max_life
                        vfx_layer[y, x] += p.color * alpha * 0.7

            # Shockwave particles (blood-crimson)
            for p in self.shockwave_particles:
                if p.life > 0:
                    x, y = int(p.pos[0]), int(p.pos[1])
                    if 0 <= x < self.width and 0 <= y < self.height:
                        alpha = p.life / p.max_life
                        vfx_layer[y, x] += p.color * alpha * 0.9

            # Shockwave rings (expanding circles from right hand)
            if self.right_hand:
                center = tuple(self.right_hand.palm_center.astype(int))
                scale = self.right_hand.hand_scale
                for i in range(3):
                    r = int(scale * (1.5 + i * 1.2 + self.state_timer * 200))
                    if r > 0:
                        alpha = 1.0 - (self.state_timer / IMPACT_FLASH_DURATION) * 0.5
                        color = tuple((np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0 * alpha * 0.3).tolist())
                        cv2.circle(vfx_layer, center, r, color, 1, cv2.LINE_AA)

        # ─── IMPACT: Chromatic aberration handled in main.py ───────
        # (main.py applies global frame effect during flash)

        # ─── FUSED: Core + Lightnings ──────────────────────────────
        if self.state == FractureState.FUSED and self.fused_core_life > 0:
            core_alpha = self.fused_core_life / FUSED_CORE_LIFE

            # Unstable core (white-hot with crimson fringe)
            cx, cy = int(self.fused_core_pos[0]), int(self.fused_core_pos[1])
            for r, intensity, col in [
                (30, 1.0, COLOR_BONE_WHITE),
                (50, 0.5, COLOR_BLOOD_CRIMSON),
                (80, 0.2, COLOR_BONE_WHITE),
            ]:
                color = tuple((np.array(col, dtype=np.float32) / 255.0 * core_alpha * intensity).tolist())
                cv2.circle(vfx_layer, (cx, cy), r, color, 1, cv2.LINE_AA)

            # Lightning filaments
            for lg in self.lightnings:
                alpha = lg.life / lg.max_life
                # Alternate bone-white and crimson
                color = COLOR_BONE_WHITE if random.random() > 0.5 else COLOR_BLOOD_CRIMSON
                lg.render(vfx_layer, color, alpha * 0.8)

            # Ember sparks from core
            for _ in range(3):
                angle = random.uniform(0, 2 * math.pi)
                r = random.uniform(30, 80)
                sx = cx + r * math.cos(angle)
                sy = cy + r * math.sin(angle)
                if 0 <= sx < self.width and 0 <= sy < self.height:
                    vfx_layer[int(sy), int(sx)] += np.array(COLOR_BURNT_EMBER, dtype=np.float32) / 255.0 * core_alpha * 0.5