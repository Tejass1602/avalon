"""
Mode 3: Phantom Echo — Memory Afterimage

Ghost Ring Buffer:
    collections.deque(maxlen=14) storing downsampled foreground silhouettes
    Fast frame-differencing + dilated hand/body motion masks

Haunting Trails:
    Composite historical silhouettes behind live movement
    Fading monochrome/charcoal apparitions with exponential alpha decay
    Subtle edge-detected crimson outlines on high-velocity movement

Ash Ribbons:
    15-frame fingertip histories → calligraphic ink/smoke trails
    Taper and dissolve into drifting ash particles

Data Flow:
    Raw frame → Frame diff + hand mask → Downsample → Ring buffer
        │
        ▼
    Composite: Σ (buffer[i] * α^i) with crimson edge detection on ∇v
        │
        ▼
    Fingertip trails → Ribbon geometry → Ash particle emission
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    ECHO_BUFFER_LEN, ECHO_ALPHA_DECAY, ECHO_CRIMSON_VEL_THRESH,
    FINGERTIP_TRAIL_LEN,
    PARTICLE_DRAG, GRAVITY_ACCEL,
    MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_CHARCOAL, COLOR_ASH,
    COLOR_BURNT_EMBER, COLOR_SILVER,
)
from src.tracker import Gesture
from src.modes.base import BaseMode, create_vfx_layer, clear_vfx_layer
from src.tracker import HandState


@dataclass
class EchoFrame:
    """Downsampled silhouette with motion metadata."""
    silhouette: np.ndarray          # (h, w) float32 [0,1] - binary mask
    motion_mask: np.ndarray         # (h, w) float32 [0,1] - high velocity regions
    timestamp: float


@dataclass
class FingertipTrail:
    """Calligraphic ribbon from fingertip history."""
    history: deque                  # deque of (x, y, timestamp, velocity)
    color: np.ndarray               # Base color (BGR float32 [0,1])
    max_len: int = FINGERTIP_TRAIL_LEN

    def add(self, pos: np.ndarray, vel: np.ndarray, t: float):
        self.history.append((pos[0], pos[1], t, np.linalg.norm(vel)))

    def render(self, vfx: np.ndarray, dt: float):
        """Draw tapered ribbon with exponential fade."""
        if len(self.history) < 2:
            return

        pts = list(self.history)
        for i in range(len(pts) - 1):
            x1, y1, t1, v1 = pts[i]
            x2, y2, t2, v2 = pts[i + 1]

            # Age-based alpha (older = more faded)
            age = pts[-1][2] - t1
            alpha = math.exp(-age * 3.0)  # Decay constant

            # Velocity-based width (faster = thicker)
            width = max(1, int(3 * (1.0 + min(v1, v2) / 500.0)))

            # Color: charcoal → crimson at high velocity
            vel_avg = (v1 + v2) * 0.5
            if vel_avg > ECHO_CRIMSON_VEL_THRESH:
                color = tuple((np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0 * alpha * 0.6).tolist())
            else:
                color = tuple((np.array(COLOR_CHARCOAL, dtype=np.float32) / 255.0 * alpha * 0.6).tolist())

            cv2.line(vfx, (int(x1), int(y1)), (int(x2), int(y2)),
                     color, width, cv2.LINE_AA)

            # Emit ash particles at high velocity
            if vel_avg > ECHO_CRIMSON_VEL_THRESH and random.random() < 0.1:
                emit_ash_at(vfx, (x2, y2), color)


@dataclass
class AshParticle:
    """Drifting ash from ribbon dissolution."""
    pos: np.ndarray
    vel: np.ndarray
    life: float
    max_life: float
    color: np.ndarray
    size: float

    def update(self, dt: float):
        self.vel *= PARTICLE_DRAG
        self.vel[1] -= GRAVITY_ACCEL * dt * 0.1  # Slow fall
        self.vel += np.random.normal(0, 3.0, 2)
        self.pos += self.vel * dt
        self.life -= dt


def emit_ash_at(vfx: np.ndarray, pos: tuple, color: np.ndarray):
    """Helper to add ash particle to global list (handled in mode)."""
    pass  # Particles managed by mode


class PhantomEchoMode(BaseMode):
    name = "PHANTOM_ECHO"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

        # Downsample factor for echo buffer (performance)
        self.ds_scale = 0.25
        self.ds_h = int(height * self.ds_scale)
        self.ds_w = int(width * self.ds_scale)

        # Ring buffer of echo frames
        self.echo_buffer: deque[EchoFrame] = deque(maxlen=ECHO_BUFFER_LEN)

        # Previous frame for differencing
        self.prev_frame_gray: np.ndarray | None = None

        # Fingertip trails (one per fingertip per hand)
        self.trails: dict[tuple, FingertipTrail] = {}  # (handedness, tip_idx) -> trail

        # Ash particles from ribbon dissolution
        self.ash_particles: list[AshParticle] = []

        # Background model for frame differencing
        self.bg_model: np.ndarray | None = None
        self.bg_alpha = 0.01  # Slow background adaptation

    def reset(self):
        super().reset()
        self.echo_buffer.clear()
        self.prev_frame_gray = None
        self.trails.clear()
        self.ash_particles.clear()
        self.bg_model = None

    def _compute_silhouette(self, frame: np.ndarray, hands: list[HandState]) -> tuple[np.ndarray, np.ndarray]:
        """
        Fast foreground silhouette: frame difference + hand masks.
        Returns (silhouette_mask, motion_mask) at downsampled resolution.
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # Initialize background model
        if self.bg_model is None:
            self.bg_model = gray.copy()
            return np.zeros((self.ds_h, self.ds_w), dtype=np.float32), np.zeros((self.ds_h, self.ds_w), dtype=np.float32)

        # Frame difference
        diff = cv2.absdiff(gray, self.bg_model)
        _, fg_mask = cv2.threshold(diff, 0.08, 1.0, cv2.THRESH_BINARY)

        # Update background model slowly
        cv2.accumulateWeighted(gray, self.bg_model, self.bg_alpha)

        # Add hand masks (dilated)
        hand_mask = np.zeros_like(gray)
        for h_state in hands:
            # Convex hull of landmarks
            pts = h_state.landmarks.astype(np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(hand_mask, hull, 1.0)

        # Dilate hand mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        hand_mask = cv2.dilate(hand_mask, kernel)

        # Combine
        silhouette = cv2.max(fg_mask, hand_mask)

        # Motion mask: high velocity regions
        motion_mask = np.zeros_like(gray)
        for h_state in hands:
            for i, vel in enumerate(h_state.velocity):
                speed = np.linalg.norm(vel)
                if speed > 100:  # px/s threshold
                    x, y = int(h_state.landmarks[i, 0]), int(h_state.landmarks[i, 1])
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(motion_mask, (x, y), int(20 * (speed / 500.0)), 1.0, -1)

        # Downsample
        silo_ds = cv2.resize(silhouette, (self.ds_w, self.ds_h), interpolation=cv2.INTER_AREA)
        motion_ds = cv2.resize(motion_mask, (self.ds_w, self.ds_h), interpolation=cv2.INTER_AREA)

        return silo_ds, motion_ds

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        # ─── Compute & Store Echo Frame ────────────────────────────
        silo, motion = self._compute_silhouette(frame, hands)
        self.echo_buffer.append(EchoFrame(
            silhouette=silo,
            motion_mask=motion,
            timestamp=time.time() if 'time' in globals() else 0.0
        ))

        # ─── Update Fingertip Trails ───────────────────────────────
        tip_indices = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
        for h_state in hands:
            for tip_idx in tip_indices:
                key = (h_state.handedness, tip_idx)
                if key not in self.trails:
                    # Color by finger: thumb=white, index=crimson, middle=ember, ring=ash, pinky=silver
                    colors = [COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_BURNT_EMBER, COLOR_ASH, COLOR_SILVER]
                    self.trails[key] = FingertipTrail(
                        history=deque(maxlen=FINGERTIP_TRAIL_LEN),
                        color=np.array(colors[tip_indices.index(tip_idx)], dtype=np.float32) / 255.0
                    )
                pos = h_state.landmarks[tip_idx]
                vel = h_state.velocity[tip_idx]
                self.trails[key].add(pos, vel, time.time())

        # Remove trails for lost hands
        active_keys = {(h.handedness, tip) for h in hands for tip in tip_indices}
        self.trails = {k: v for k, v in self.trails.items() if k in active_keys}

        # ─── Update Ash Particles ──────────────────────────────────
        for p in self.ash_particles:
            p.update(dt)
        self.ash_particles = [p for p in self.ash_particles if p.life > 0]

        # Emit ash from high-velocity fingertips
        for h_state in hands:
            for tip_idx in tip_indices:
                vel = h_state.velocity[tip_idx]
                speed = np.linalg.norm(vel)
                if speed > ECHO_CRIMSON_VEL_THRESH and random.random() < 0.05:
                    pos = h_state.landmarks[tip_idx]
                    self.ash_particles.append(AshParticle(
                        pos=pos.astype(np.float32),
                        vel=np.random.normal(0, 50.0, 2).astype(np.float32),
                        life=random.uniform(MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE),
                        max_life=0.0,
                        color=np.array(COLOR_ASH, dtype=np.float32) / 255.0,
                        size=random.uniform(1.0, 2.5)
                    ))

    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        clear_vfx_layer(vfx_layer)

        if not self.echo_buffer:
            return

        # ─── Composite Historical Echoes ───────────────────────────
        # Upsample each echo frame and composite with exponential decay
        for i, echo in enumerate(self.echo_buffer):
            age = len(self.echo_buffer) - 1 - i  # 0 = newest
            alpha = ECHO_ALPHA_DECAY ** age

            if alpha < 0.02:
                continue

            # Upsample silhouette
            silo_up = cv2.resize(echo.silhouette, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            motion_up = cv2.resize(echo.motion_mask, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

            # Base charcoal apparition
            vfx_layer[:, :, 0] += silo_up * alpha * 0.4  # Blue channel (charcoal)
            vfx_layer[:, :, 1] += silo_up * alpha * 0.35
            vfx_layer[:, :, 2] += silo_up * alpha * 0.3

            # Crimson edge outlines on high-motion regions
            # Edge detection on motion mask
            edges = cv2.Canny((motion_up * 255).astype(np.uint8), 50, 150)
            edges = edges.astype(np.float32) / 255.0
            crimson = np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0
            vfx_layer += edges[:, :, np.newaxis] * crimson * alpha * 0.5

        # ─── Fingertip Trails (Ribbons) ────────────────────────────
        for trail in self.trails.values():
            trail.render(vfx_layer, 0.016)  # dt approximate

        # ─── Ash Particles ────────────────────────────────────────
        for p in self.ash_particles:
            x, y = int(p.pos[0]), int(p.pos[1])
            if 0 <= x < self.width and 0 <= y < self.height:
                alpha = p.life / p.max_life
                vfx_layer[y, x] += p.color * alpha * 0.5


# Need to import time and random
import time
import random