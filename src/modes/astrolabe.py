"""
Mode 4: Astrolabe — 3D Celestial Reticle (Tactical Astrolabe)

3D Palm Orientation:
    Compute palm normal via cross product of (index_mcp - wrist) × (pinky_mcp - wrist)
    from MediaPipe's 3D landmarks (normalized [0,1] + depth).
    Project geometry with true 3D-to-2D perspective matrix.

Stark Geometry:
    Counter-rotating architectural rings, crosshair ticks, inscribed chords,
    degree markings in bone-white and blood-crimson.

Expansion:
    Two-hand distance scales central astrolabe radius, sheds ember sparks tangentially.

Data Flow:
    HandState (landmarks_3d) → palm normal (cross product) → rotation matrix
        │
        ▼
    Project 3D ring vertices → 2D screen → draw with perspective foreshortening
        │
        ▼
    Two-hand distance → scale factor → expand/contract + ember emission
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT,
    ASTROLABE_BASE_RADIUS, ASTROLABE_RING_COUNT, ASTROLABE_TICK_COUNT,
    ASTROLABE_ROT_SPEED, ASTROLABE_EXPAND_SPEED,
    TWO_HAND_SCALE_MIN, TWO_HAND_SCALE_MAX,
    PARTICLE_DRAG, GRAVITY_ACCEL,
    MIN_PARTICLE_LIFE, MAX_PARTICLE_LIFE,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON, COLOR_BURNT_EMBER, COLOR_SILVER,
    COLOR_ASH,
)
from src.tracker import Gesture
from src.modes.base import BaseMode, create_vfx_layer, clear_vfx_layer
from src.tracker import HandState


@dataclass
class EmberSpark:
    """Tangential ember spark shed during expansion."""
    pos: np.ndarray
    vel: np.ndarray
    life: float
    max_life: float
    color: np.ndarray
    size: float

    def update(self, dt: float):
        self.vel *= PARTICLE_DRAG
        self.vel[1] += GRAVITY_ACCEL * dt * 0.05  # Very slow fall
        self.vel += np.random.normal(0, 2.0, 2)
        self.pos += self.vel * dt
        self.life -= dt


class AstrolabeMode(BaseMode):
    name = "ASTROLABE"

    def __init__(self, width: int, height: int):
        super().__init__(width, height)

        # Astrolabe state
        self.rotation_angle = 0.0
        self.target_radius = ASTROLABE_BASE_RADIUS
        self.current_radius = ASTROLABE_BASE_RADIUS

        # Palm orientation (3D)
        self.palm_normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)  # Facing camera
        self.palm_center_3d = np.array([0.5, 0.5, 0.0], dtype=np.float32)

        # Perspective projection
        self.focal_length = width * 1.2  # Approximate focal length in pixels
        self.principal_point = np.array([width * 0.5, height * 0.5], dtype=np.float32)

        # Ember sparks
        self.sparks: list[EmberSpark] = []

        # Ring rotation offsets (counter-rotating)
        self.ring_phases = [random.uniform(0, 2 * math.pi) for _ in range(ASTROLABE_RING_COUNT)]
        self.ring_speeds = [ASTROLABE_ROT_SPEED * (1.0 + i * 0.15) * (1 if i % 2 == 0 else -1)
                           for i in range(ASTROLABE_RING_COUNT)]

    def reset(self):
        super().reset()
        self.rotation_angle = 0.0
        self.target_radius = ASTROLABE_BASE_RADIUS
        self.current_radius = ASTROLABE_BASE_RADIUS
        self.palm_normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.palm_center_3d = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        self.sparks.clear()
        self.ring_phases = [random.uniform(0, 2 * math.pi) for _ in range(ASTROLABE_RING_COUNT)]

    def _compute_palm_orientation(self, hand: HandState) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute 3D palm normal and center from MediaPipe landmarks.
        Uses cross product: (index_mcp - wrist) × (pinky_mcp - wrist)
        MediaPipe landmarks are in normalized coordinates [0,1] with z = depth.
        """
        # Landmark indices
        wrist = hand.landmarks_3d[0]           # Wrist
        index_mcp = hand.landmarks_3d[5]       # Index MCP
        pinky_mcp = hand.landmarks_3d[17]      # Pinky MCP

        # Vectors along palm plane
        v_index = index_mcp - wrist
        v_pinky = pinky_mcp - wrist

        # Cross product gives palm normal (pointing out of palm)
        normal = np.cross(v_index, v_pinky)
        norm_len = np.linalg.norm(normal)
        if norm_len > 1e-4:
            normal = normal / norm_len
        else:
            normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        # Ensure normal points toward camera (negative z in MediaPipe = forward)
        if normal[2] > 0:
            normal = -normal

        return normal.astype(np.float32), wrist.astype(np.float32)

    def _project_3d_to_2d(self, point_3d: np.ndarray) -> np.ndarray:
        """
        Perspective projection: 3D normalized → 2D screen pixels.
        point_3d: (x, y, z) in MediaPipe normalized coords [0,1], z = depth
        """
        # MediaPipe: x right, y down, z forward (out of screen)
        # Camera at origin, looking along -z
        x, y, z = point_3d
        # Shift to camera space: center at (0.5, 0.5, 0)
        x_cam = (x - 0.5) * self.width
        y_cam = (y - 0.5) * self.height
        z_cam = -z * self.width  # Depth scaling

        # Perspective divide
        if z_cam < 1.0:
            z_cam = 1.0
        scale = self.focal_length / z_cam

        px = self.principal_point[0] + x_cam * scale
        py = self.principal_point[1] + y_cam * scale

        return np.array([px, py], dtype=np.float32)

    def _generate_ring_vertices(self, radius: float, ring_idx: int, phase: float,
                                 normal: np.ndarray, center_3d: np.ndarray) -> list[np.ndarray]:
        """Generate 3D vertices for a ring, rotated by phase around palm normal."""
        vertices = []
        n_segments = ASTROLABE_TICK_COUNT

        # Build orthonormal basis from normal
        # Find a vector not parallel to normal
        if abs(normal[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        u = np.cross(normal, ref)
        u = u / (np.linalg.norm(u) + 1e-6)
        v = np.cross(normal, u)

        for i in range(n_segments):
            angle = (2 * math.pi * i / n_segments) + phase
            # Point on ring in 3D
            point_3d = center_3d + radius * (u * math.cos(angle) + v * math.sin(angle)) / max(self.width, self.height)
            vertices.append(point_3d)

        return vertices

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        # ─── Palm Orientation (use first detected hand) ─────────────
        if hands:
            normal, center_3d = self._compute_palm_orientation(hands[0])
            # Smooth normal (EMA)
            self.palm_normal = 0.9 * self.palm_normal + 0.1 * normal
            self.palm_normal = self.palm_normal / (np.linalg.norm(self.palm_normal) + 1e-6)
            self.palm_center_3d = 0.9 * self.palm_center_3d + 0.1 * center_3d

        # ─── Rotation ──────────────────────────────────────────────
        self.rotation_angle += ASTROLABE_ROT_SPEED * dt

        # ─── Two-Hand Expansion ────────────────────────────────────
        if len(hands) == 2:
            d = np.linalg.norm(hands[0].palm_center - hands[1].palm_center)
            norm_d = d / math.hypot(self.width, self.height)
            # Map distance to scale
            scale = np.interp(norm_d, [0.08, 0.5], [TWO_HAND_SCALE_MIN, TWO_HAND_SCALE_MAX])
            self.target_radius = ASTROLABE_BASE_RADIUS * scale

            # Emit ember sparks tangentially during expansion
            if self.target_radius > self.current_radius:
                expand_rate = self.target_radius - self.current_radius
                if expand_rate > 5.0:  # Only emit when expanding noticeably
                    for _ in range(2):
                        angle = random.uniform(0, 2 * math.pi)
                        # Tangential velocity
                        speed = expand_rate * 0.5
                        vel = np.array([-speed * math.sin(angle), speed * math.cos(angle)], dtype=np.float32)
                        # Start at ring edge
                        cx = self.width * 0.5
                        cy = self.height * 0.5
                        pos = np.array([cx + self.current_radius * math.cos(angle),
                                       cy + self.current_radius * math.sin(angle)], dtype=np.float32)
                        life_val = random.uniform(0.5, 1.5)
                        self.sparks.append(EmberSpark(
                            pos=pos,
                            vel=vel,
                            life=life_val,
                            max_life=life_val,
                            color=np.array(COLOR_BURNT_EMBER, dtype=np.float32) / 255.0,
                            size=random.uniform(1.5, 3.0)
                        ))

        # Smooth radius interpolation
        self.current_radius += (self.target_radius - self.current_radius) * min(1.0, dt * 5.0)
        self.current_radius = np.clip(self.current_radius, ASTROLABE_BASE_RADIUS * 0.3, ASTROLABE_BASE_RADIUS * 3.0)

        # ─── Update Ring Phases ────────────────────────────────────
        for i in range(ASTROLABE_RING_COUNT):
            self.ring_phases[i] += self.ring_speeds[i] * dt

        # ─── Update Sparks ─────────────────────────────────────────
        for spark in self.sparks:
            spark.update(dt)
        self.sparks = [s for s in self.sparks if s.life > 0]

    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        clear_vfx_layer(vfx_layer)

        cx = self.width * 0.5
        cy = self.height * 0.5

        # ─── Project Palm Center ───────────────────────────────────
        palm_center_2d = self._project_3d_to_2d(self.palm_center_3d)
        px, py = int(palm_center_2d[0]), int(palm_center_2d[1])

        # ─── Draw Counter-Rotating Rings ───────────────────────────
        for ring_idx in range(ASTROLABE_RING_COUNT):
            # Ring radius varies slightly per ring
            ring_r = self.current_radius * (0.4 + 0.6 * ring_idx / max(1, ASTROLABE_RING_COUNT - 1))
            if ring_r < 10:
                continue

            phase = self.ring_phases[ring_idx] + self.rotation_angle
            vertices_3d = self._generate_ring_vertices(ring_r / max(self.width, self.height), ring_idx, phase,
                                                        self.palm_normal, self.palm_center_3d)

            # Project all vertices
            vertices_2d = [self._project_3d_to_2d(v) for v in vertices_3d]

            # Draw ring as connected line segments
            color = COLOR_BONE_WHITE if ring_idx % 2 == 0 else COLOR_BLOOD_CRIMSON
            col_arr = tuple((np.array(color, dtype=np.float32) / 255.0 * 0.6).tolist())

            for i in range(len(vertices_2d)):
                p1 = tuple(vertices_2d[i].astype(int))
                p2 = tuple(vertices_2d[(i + 1) % len(vertices_2d)].astype(int))
                cv2.line(vfx_layer, p1, p2, col_arr, 1, cv2.LINE_AA)

        # ─── Crosshair Ticks (Cardinal Directions) ────────────────
        # Project 4 cardinal points on outermost ring
        outer_r = self.current_radius
        if outer_r > 20:
            cardinal_angles = [0, math.pi/2, math.pi, 3*math.pi/2]
            tick_color = tuple((np.array(COLOR_BONE_WHITE, dtype=np.float32) / 255.0 * 0.8).tolist())
            for ca in cardinal_angles:
                angle = ca + self.rotation_angle
                v3d = self.palm_center_3d + (outer_r / max(self.width, self.height)) * \
                      np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float32)
                v2d = self._project_3d_to_2d(v3d)
                # Tick line outward
                tick_len = 15
                tx = v2d[0] + tick_len * math.cos(angle)
                ty = v2d[1] + tick_len * math.sin(angle)
                cv2.line(vfx_layer,
                        tuple(v2d.astype(int)),
                        (int(tx), int(ty)),
                        tick_color, 1, cv2.LINE_AA)

        # ─── Inscribed Geometric Chords ───────────────────────────
        # Draw chords between tick marks (star polygon pattern)
        n_ticks = 12
        if self.current_radius > 40:
            chord_vertices = []
            for i in range(n_ticks):
                angle = (2 * math.pi * i / n_ticks) + self.rotation_angle
                v3d = self.palm_center_3d + (self.current_radius * 0.7 / max(self.width, self.height)) * \
                      np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float32)
                v2d = self._project_3d_to_2d(v3d)
                chord_vertices.append(v2d)

            # Connect every 5th vertex (star polygon {12/5})
            skip = 5
            chord_color = tuple((np.array(COLOR_BLOOD_CRIMSON, dtype=np.float32) / 255.0 * 0.4).tolist())
            for i in range(n_ticks):
                p1 = tuple(chord_vertices[i].astype(int))
                p2 = tuple(chord_vertices[(i + skip) % n_ticks].astype(int))
                cv2.line(vfx_layer, p1, p2, chord_color, 1, cv2.LINE_AA)

        # ─── Degree Markings (Subtle Ticks) ───────────────────────
        if self.current_radius > 60:
            tick_color = tuple((np.array(COLOR_SILVER, dtype=np.float32) / 255.0 * 0.3).tolist())
            for i in range(36):  # Every 10 degrees
                angle = (2 * math.pi * i / 36) + self.rotation_angle
                r_inner = self.current_radius * 0.85
                r_outer = self.current_radius * 0.95
                v3d_in = self.palm_center_3d + (r_inner / max(self.width, self.height)) * \
                         np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float32)
                v3d_out = self.palm_center_3d + (r_outer / max(self.width, self.height)) * \
                          np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float32)
                v2d_in = self._project_3d_to_2d(v3d_in)
                v2d_out = self._project_3d_to_2d(v3d_out)
                cv2.line(vfx_layer,
                        tuple(v2d_in.astype(int)),
                        tuple(v2d_out.astype(int)),
                        tick_color, 1, cv2.LINE_AA)

        # ─── Central Reticle Crosshair ────────────────────────────
        cross_size = 8
        cross_color = tuple((np.array(COLOR_BONE_WHITE, dtype=np.float32) / 255.0 * 0.7).tolist())
        cv2.line(vfx_layer, (px - cross_size, py), (px + cross_size, py), cross_color, 1, cv2.LINE_AA)
        cv2.line(vfx_layer, (px, py - cross_size), (px, py + cross_size), cross_color, 1, cv2.LINE_AA)

        # ─── Ember Sparks ──────────────────────────────────────────
        for spark in self.sparks:
            x, y = int(spark.pos[0]), int(spark.pos[1])
            if 0 <= x < self.width and 0 <= y < self.height:
                alpha = spark.life / spark.max_life
                vfx_layer[y, x] += spark.color * alpha * 0.7