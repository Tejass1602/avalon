"""
Base Mode — Abstract interface for all visual modes.

Data Flow:
    HandState[] (from tracker)
        │
        ▼
    Mode.update(hands, frame, dt)  ──► Internal physics/particles update
        │
        ▼
    Mode.render(frame, vfx_layer)  ──► Draw into VFX layer (float32 [0,1])
        │
        ▼
    CinemaRenderer composites VFX onto graded frame
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from src.tracker import HandState


class BaseMode(ABC):
    """
    Abstract base class for visual modes.
    Each mode manages its own particle systems, physics, and internal state.
    """

    name: str = "BASE"

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.vfx_layer = np.zeros((height, width, 3), dtype=np.float32)
        self._initialized = False

    @abstractmethod
    def update(self, hands: List[HandState], frame: np.ndarray, dt: float):
        """
        Update internal simulation state.
        hands: List of HandState from tracker (0-2 hands)
        frame: Raw webcam frame (H, W, 3) uint8 BGR (for modes needing pixel data)
        dt: Frame delta time in seconds
        """
        pass

    @abstractmethod
    def render(self, frame: np.ndarray, vfx_layer: np.ndarray):
        """
        Render mode effects into the provided VFX layer.
        frame: Raw webcam frame (for modes using camera pixels, e.g., lensing)
        vfx_layer: (H, W, 3) float32 [0,1] — ADDITIVE layer composited by CinemaRenderer
        """
        pass

    def reset(self):
        """Called when switching TO this mode. Reinitialize volatile state."""
        self.vfx_layer.fill(0.0)
        self._initialized = True

    def on_exit(self):
        """Called when switching AWAY from this mode. Cleanup if needed."""
        pass


def create_vfx_layer(height: int, width: int) -> np.ndarray:
    """Factory for a fresh VFX layer. Args follow NumPy convention (H, W)."""
    return np.zeros((height, width, 3), dtype=np.float32)


def clear_vfx_layer(vfx: np.ndarray):
    """In-place clear."""
    vfx.fill(0.0)


def add_to_vfx(vfx: np.ndarray, x: int, y: int, color: tuple, intensity: float, radius: int = 1):
    """
    Add a colored point to VFX layer with bounds checking.
    color: (B, G, R) in 0-255, intensity: 0-1 multiplier
    """
    h, w = vfx.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        vfx[y, x] += np.array(color, dtype=np.float32) * (intensity / 255.0)


def draw_line_vfx(vfx: np.ndarray, pt1: tuple, pt2: tuple, color: tuple, intensity: float, thickness: int = 1):
    """Draw anti-aliased line into VFX layer."""
    cv2.line(vfx, pt1, pt2, np.array(color, dtype=np.float32) * (intensity / 255.0), thickness, cv2.LINE_AA)


def draw_circle_vfx(vfx: np.ndarray, center: tuple, radius: int, color: tuple, intensity: float, thickness: int = 1):
    """Draw anti-aliased circle into VFX layer."""
    cv2.circle(vfx, center, radius, np.array(color, dtype=np.float32) * (intensity / 255.0), thickness, cv2.LINE_AA)


# Re-export cv2 for modes that need it
import cv2