"""
Main Loop — Mode Manager, Input Handling, Gesture Switching

Data Flow:
    HandTracker.process_frame() → hands[]
        │
        ▼
    ModeManager.update(hands, dt) → current_mode.update()
        │
        ▼
    CinemaRenderer.render(raw_frame, mode.vfx_layer) → display_frame
        │
        ▼
    cv2.imshow → Keyboard/Gesture input → ModeManager.switch()
"""
from __future__ import annotations

import time
import sys

import cv2
import numpy as np

from config import (
    FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS,
    PEACE_HOLD_DURATION, LETTERBOX_RATIO,
    COLOR_BONE_WHITE, COLOR_BLOOD_CRIMSON,
)
from src.tracker import HandTracker, HandState, Gesture
from src.renderer import CinemaRenderer
from src.modes.base import BaseMode, create_vfx_layer
from src.modes.singularity import SingularityMode
from src.modes.fracture import FractureMode
from src.modes.phantom_echo import PhantomEchoMode
from src.modes.astrolabe import AstrolabeMode
from src.modes.ash_filament import AshFilamentMode


class ModeManager:
    """
    Manages mode lifecycle, switching, and gesture-based transitions.
    """

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.modes: dict[str, BaseMode] = {}
        self.mode_order: list[str] = []
        self.current_idx = 0
        self.current_mode: BaseMode | None = None

        # Gesture switch state
        self._peace_hold_start: float | None = None
        self._switch_flash_timer = 0.0
        self._flash_duration = 0.15  # Impact frame flash duration (s)

        # Register modes
        self._register_modes()

    def _register_modes(self):
        """Register all available modes in order."""
        # Mode 1: Singularity
        self.register_mode("singularity", SingularityMode(self.width, self.height))
        # Mode 2: Fracture
        self.register_mode("fracture", FractureMode(self.width, self.height))
        # Mode 3: Phantom Echo
        self.register_mode("phantom_echo", PhantomEchoMode(self.width, self.height))
        # Mode 4: Astrolabe
        self.register_mode("astrolabe", AstrolabeMode(self.width, self.height))
        # Mode 5: Ash Filament
        self.register_mode("ash_filament", AshFilamentMode(self.width, self.height))

    def register_mode(self, name: str, mode: BaseMode):
        self.modes[name] = mode
        self.mode_order.append(name)
        if self.current_mode is None:
            self.switch_to(0)

    def switch_to(self, idx: int):
        """Switch to mode by index with transition flash."""
        if not self.mode_order:
            return
        idx = idx % len(self.mode_order)
        if self.current_mode:
            self.current_mode.on_exit()
        self.current_idx = idx
        name = self.mode_order[idx]
        self.current_mode = self.modes[name]
        self.current_mode.reset()
        self._switch_flash_timer = self._flash_duration

    def next_mode(self):
        self.switch_to(self.current_idx + 1)

    def prev_mode(self):
        self.switch_to(self.current_idx - 1)

    def update_gesture_switch(self, hands: list[HandState], dt: float):
        """Check for peace-sign hold to cycle modes."""
        peace_held = any(h.gesture == Gesture.PEACE_SIGN for h in hands)

        if peace_held:
            if self._peace_hold_start is None:
                self._peace_hold_start = time.time()
            elif time.time() - self._peace_hold_start >= PEACE_HOLD_DURATION:
                self.next_mode()
                self._peace_hold_start = None  # Prevent immediate re-trigger
        else:
            self._peace_hold_start = None

        # Flash timer
        if self._switch_flash_timer > 0:
            self._switch_flash_timer -= dt

    def update(self, hands: list[HandState], frame: np.ndarray, dt: float):
        self.update_gesture_switch(hands, dt)
        if self.current_mode:
            self.current_mode.update(hands, frame, dt)

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Render current mode into its VFX layer and return it."""
        if self.current_mode:
            vfx = create_vfx_layer(self.height, self.width)
            self.current_mode.render(frame, vfx)
            return vfx
        return create_vfx_layer(self.height, self.width)

    @property
    def current_mode_name(self) -> str:
        return self.current_mode.name if self.current_mode else "NONE"

    @property
    def is_flashing(self) -> bool:
        return self._switch_flash_timer > 0


def main():
    # Initialize subsystems
    tracker = HandTracker()
    renderer = CinemaRenderer(FRAME_WIDTH, FRAME_HEIGHT)
    mode_mgr = ModeManager(FRAME_WIDTH, FRAME_HEIGHT)

    # Timing
    prev_time = time.time()
    fps_smooth = 30.0
    frame_count = 0

    # Window setup
    cv2.namedWindow("Avalon", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Avalon", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("Avalon — Hand-Tracking Cinema")
    print("Controls: 1-5 modes | q/ESC quit | PEACE_SIGN 1.5s → next mode")

    try:
        while True:
            # ─── Frame Timing ──────────────────────────────────────
            now = time.time()
            dt = now - prev_time
            prev_time = now

            # Clamp dt for physics stability (max 2 frames worth)
            max_dt = 2.0 / TARGET_FPS
            if dt > max_dt:
                dt = max_dt

            # Exponential moving average FPS
            inst_fps = 1.0 / dt if dt > 0 else 0
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps

            # ─── Tracker ───────────────────────────────────────────
            raw_frame, hands = tracker.process_frame()
            if raw_frame is None:
                continue

            # ─── Mode Update ───────────────────────────────────────
            mode_mgr.update(hands, raw_frame, dt)

            # ─── Mode Render ───────────────────────────────────────
            vfx_layer = mode_mgr.render(raw_frame)

            # ─── Cinema Render ─────────────────────────────────────
            # Mode transition flash: monochrome invert
            extra_hud = {}
            if mode_mgr.is_flashing:
                extra_hud["TRANSITION"] = "MODE SWITCH"

            display = renderer.render(
                raw_frame, vfx_layer,
                mode_mgr.current_mode_name,
                fps_smooth, dt,
                extra_hud
            )

            # Apply mode switch flash (stark monochrome invert)
            if mode_mgr.is_flashing:
                flash_alpha = mode_mgr._switch_flash_timer / mode_mgr._flash_duration
                # Invert + desaturate to monochrome
                gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
                inverted = 255 - gray
                mono = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
                display = cv2.addWeighted(display, 1.0 - flash_alpha, mono, flash_alpha, 0)

            # ─── Display ───────────────────────────────────────────
            cv2.imshow("Avalon", display)

            # ─── Input ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):  # q or ESC
                break
            elif key >= ord('1') and key <= ord('5'):
                idx = key - ord('1')
                if idx < len(mode_mgr.mode_order):
                    mode_mgr.switch_to(idx)

            frame_count += 1

    except KeyboardInterrupt:
        pass
    finally:
        tracker.release()
        cv2.destroyAllWindows()
        print(f"\nSession: {frame_count} frames, avg {fps_smooth:.1f} FPS")


if __name__ == "__main__":
    main()