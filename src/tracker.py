"""
Hand Tracker — MediaPipe Hands + One-Euro/EMA smoothing + Gesture State Machine

Data Flow:
    Webcam Frame (BGR)
        │
        ▼
    MediaPipe Hands (RGB, normalized landmarks [0,1])
        │
        ├─► 21 landmarks × 2 hands (x, y, z, visibility)
        │
        ▼
    Coordinate Transform: normalized [0,1] → screen px (mirrored X for selfie view)
        │
        ▼
    One-Euro Filter per landmark (position + velocity)
        │
        ├─► Smoothed landmarks (px)
        ├─► Velocity (px/s) per landmark
        │
        ▼
    Gesture State Machine (hysteresis thresholds)
        │
        ▼
    HandState: landmarks, velocity, gesture, palm_center, hand_scale, confidence
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    MAX_NUM_HANDS, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE,
    SMOOTHING_ALPHA, VELOCITY_ALPHA,
    ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA, ONE_EURO_D_CUTOFF,
    PINCH_ENTER_THRESH, PINCH_EXIT_THRESH,
    FIST_ENTER_THRESH, FIST_EXIT_THRESH,
    PEACE_ENTER_THRESH, PEACE_EXIT_THRESH,
    OPEN_ENTER_THRESH, OPEN_EXIT_THRESH,
    PALM_COLLISION_THRESH,
)


class Gesture(Enum):
    """Discrete gesture states with hysteresis-backed transitions."""
    NONE = auto()
    OPEN_PALM = auto()
    CLOSED_FIST = auto()
    PINCH = auto()
    PEACE_SIGN = auto()


@dataclass
class LandmarkSmoother:
    """
    One-Euro filter for a single 2D landmark.
    Combines low-pass filtering with velocity-adaptive cutoff.
    """
    min_cutoff: float = ONE_EURO_MIN_CUTOFF
    beta: float = ONE_EURO_BETA
    d_cutoff: float = ONE_EURO_D_CUTOFF

    _x_prev: float = 0.0
    _y_prev: float = 0.0
    _dx_prev: float = 0.0
    _dy_prev: float = 0.0
    _t_prev: float = 0.0
    _initialized: bool = False

    def _alpha(self, cutoff: float, dt: float) -> float:
        """Smoothing factor for given cutoff frequency and timestep."""
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, x: float, y: float, t: float) -> tuple[float, float, float, float]:
        """
        Update filter with new raw position.
        Returns: (smooth_x, smooth_y, vel_x, vel_y) in px and px/s.
        """
        if not self._initialized:
            self._x_prev = x
            self._y_prev = y
            self._t_prev = t
            self._initialized = True
            return x, y, 0.0, 0.0

        dt = t - self._t_prev
        if dt <= 0:
            dt = 1e-3

        # Raw velocity (derivative)
        dx_raw = (x - self._x_prev) / dt
        dy_raw = (y - self._y_prev) / dt

        # Filtered velocity (low-pass on derivative)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_filt = a_d * dx_raw + (1.0 - a_d) * self._dx_prev
        dy_filt = a_d * dy_raw + (1.0 - a_d) * self._dy_prev

        # Adaptive cutoff based on speed magnitude
        speed = np.hypot(dx_filt, dy_filt)
        cutoff = self.min_cutoff + self.beta * speed

        # Filtered position
        a = self._alpha(cutoff, dt)
        x_filt = a * x + (1.0 - a) * self._x_prev
        y_filt = a * y + (1.0 - a) * self._y_prev

        # Store for next frame
        self._x_prev = x_filt
        self._y_prev = y_filt
        self._dx_prev = dx_filt
        self._dy_prev = dy_filt
        self._t_prev = t

        return x_filt, y_filt, dx_filt, dy_filt

    def reset(self):
        self._initialized = False


@dataclass
class HandState:
    """Complete state for one detected hand."""
    landmarks: np.ndarray          # (21, 2) smoothed screen px (x, y)
    landmarks_3d: np.ndarray       # (21, 3) raw MediaPipe normalized (x, y, z)
    velocity: np.ndarray           # (21, 2) px/s per landmark
    gesture: Gesture               # Current discrete gesture
    gesture_confidence: float      # 0-1, based on distance from threshold boundaries
    palm_center: np.ndarray        # (2,) screen px
    hand_scale: float              # Mean fingertip-to-palm distance (px)
    handedness: str                # "Left" or "Right"
    confidence: float              # MediaPipe detection confidence
    timestamp: float               # Frame timestamp (s)


class HandTracker:
    """
    Webcam capture + MediaPipe Hands + smoothing + gesture classification.
    Produces up to 2 HandState objects per frame.
    """

    # Landmark indices (MediaPipe Hand Landmark model)
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    FINGERTIPS = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_PIPS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
    FINGER_MCPS = [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")

        self.mp_hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            model_complexity=1,
        )

        # One smoother per landmark per hand (max 2 hands × 21 landmarks)
        self.smoothers: list[list[LandmarkSmoother]] = [
            [LandmarkSmoother() for _ in range(21)] for _ in range(MAX_NUM_HANDS)
        ]

        self.prev_gestures: list[Gesture] = [Gesture.NONE] * MAX_NUM_HANDS
        self.frame_count = 0

    def _normalize_to_screen(self, lm: mp.framework.formats.landmark_pb2.NormalizedLandmark,
                              w: int, h: int) -> tuple[float, float]:
        """
        Convert MediaPipe normalized [0,1] to screen pixels.
        X is mirrored for selfie view: screen_x = (1 - x_norm) * w
        """
        x = (1.0 - lm.x) * w
        y = lm.y * h
        return x, y

    def _compute_hand_scale(self, landmarks_px: np.ndarray) -> float:
        """Mean distance from fingertips to palm center (landmark 0)."""
        palm = landmarks_px[self.WRIST]
        tips = landmarks_px[self.FINGERTIPS]
        dists = np.linalg.norm(tips - palm, axis=1)
        return float(np.mean(dists))

    def _compute_palm_center(self, landmarks_px: np.ndarray) -> np.ndarray:
        """Palm center ≈ wrist (landmark 0) for consistency."""
        return landmarks_px[self.WRIST].copy()

    def _classify_gesture(self, landmarks_px: np.ndarray, hand_scale: float,
                          prev_gesture: Gesture) -> tuple[Gesture, float]:
        """
        Hysteresis-backed gesture classification.
        Returns (gesture, confidence) where confidence is distance from threshold boundary.
        """
        # Distances normalized by hand_scale
        thumb_tip = landmarks_px[self.THUMB_TIP]
        index_tip = landmarks_px[self.INDEX_TIP]
        middle_tip = landmarks_px[self.MIDDLE_TIP]
        ring_tip = landmarks_px[self.RING_TIP]
        pinky_tip = landmarks_px[self.PINKY_TIP]
        palm = landmarks_px[self.WRIST]

        # Pinch: thumb-index tip distance
        pinch_dist = np.linalg.norm(thumb_tip - index_tip) / hand_scale

        # Fist: mean fingertip-to-palm distance
        fingertip_dists = np.linalg.norm(landmarks_px[self.FINGERTIPS] - palm, axis=1)
        fist_metric = float(np.mean(fingertip_dists) / hand_scale)

        # Peace: index/middle extended, ring/pinky folded
        # Extended = tip further from palm than PIP; Folded = tip closer than PIP
        index_ext = np.linalg.norm(index_tip - palm) > np.linalg.norm(landmarks_px[self.INDEX_PIP] - palm)
        middle_ext = np.linalg.norm(middle_tip - palm) > np.linalg.norm(landmarks_px[self.MIDDLE_PIP] - palm)
        ring_fold = np.linalg.norm(ring_tip - palm) < np.linalg.norm(landmarks_px[self.RING_PIP] - palm)
        pinky_fold = np.linalg.norm(pinky_tip - palm) < np.linalg.norm(landmarks_px[self.PINKY_PIP] - palm)
        peace_metric = (index_ext and middle_ext and ring_fold and pinky_fold)

        # Open palm: all fingertips extended beyond PIP
        open_metric = all(
            np.linalg.norm(landmarks_px[tip] - palm) > np.linalg.norm(landmarks_px[pip] - palm)
            for tip, pip in zip(self.FINGERTIPS, self.FINGER_PIPS)
        )

        # Hysteresis thresholds: enter on ENTER_THRESH, exit on EXIT_THRESH
        pinch_enter, pinch_exit = PINCH_ENTER_THRESH, PINCH_EXIT_THRESH
        fist_enter, fist_exit = FIST_ENTER_THRESH, FIST_EXIT_THRESH
        peace_enter, peace_exit = PEACE_ENTER_THRESH, PEACE_EXIT_THRESH
        open_enter, open_exit = OPEN_ENTER_THRESH, OPEN_EXIT_THRESH

        # Priority: PINCH > FIST > PEACE > OPEN_PALM > NONE
        gesture = Gesture.NONE
        confidence = 0.0

        # PINCH hysteresis
        if prev_gesture == Gesture.PINCH:
            if pinch_dist > pinch_exit:
                gesture = Gesture.NONE  # Exit pinch
            else:
                gesture = Gesture.PINCH  # Hold pinch
                confidence = 1.0 - (pinch_dist / pinch_exit)
        elif pinch_dist < pinch_enter:
            gesture = Gesture.PINCH  # Enter pinch
            confidence = 1.0 - (pinch_dist / pinch_enter)

        # FIST hysteresis (only if not PINCH)
        if gesture == Gesture.NONE:
            if prev_gesture == Gesture.CLOSED_FIST:
                if fist_metric > fist_exit:
                    gesture = Gesture.NONE
                else:
                    gesture = Gesture.CLOSED_FIST
                    confidence = 1.0 - (fist_metric / fist_exit)
            elif fist_metric < fist_enter:
                gesture = Gesture.CLOSED_FIST
                confidence = 1.0 - (fist_metric / fist_enter)

        # PEACE (no hysteresis needed, discrete)
        if gesture == Gesture.NONE and peace_metric:
            gesture = Gesture.PEACE_SIGN
            confidence = 1.0

        # OPEN_PALM (only if none of above)
        if gesture == Gesture.NONE and open_metric:
            gesture = Gesture.OPEN_PALM
            confidence = 1.0

        return gesture, max(0.0, min(1.0, confidence))

    def process_frame(self) -> tuple[Optional[np.ndarray], list[HandState]]:
        """
        Capture frame, run MediaPipe, smooth landmarks, classify gestures.
        Returns: (raw_bgr_frame, list[HandState])
        """
        ret, frame = self.cap.read()
        if not ret:
            return None, []

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.mp_hands.process(rgb)
        rgb.flags.writeable = True

        current_time = time.time()
        hands: list[HandState] = []

        if results.multi_hand_landmarks:
            for hand_idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                if hand_idx >= MAX_NUM_HANDS:
                    break

                # Raw landmarks: normalized [0,1] + z (depth)
                raw_3d = np.array([
                    (lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark
                ], dtype=np.float32)  # (21, 3)

                # Screen-space landmarks (px)
                raw_px = np.array([
                    self._normalize_to_screen(lm, w, h) for lm in hand_landmarks.landmark
                ], dtype=np.float32)  # (21, 2)

                # Smooth each landmark with One-Euro filter
                smooth_px = np.zeros_like(raw_px)
                velocity = np.zeros_like(raw_px)
                for i in range(21):
                    sx, sy, vx, vy = self.smoothers[hand_idx][i].update(
                        raw_px[i, 0], raw_px[i, 1], current_time
                    )
                    smooth_px[i] = (sx, sy)
                    velocity[i] = (vx, vy)

                hand_scale = self._compute_hand_scale(smooth_px)
                palm_center = self._compute_palm_center(smooth_px)

                prev_gesture = self.prev_gestures[hand_idx]
                gesture, gesture_conf = self._classify_gesture(
                    smooth_px, hand_scale, prev_gesture
                )
                self.prev_gestures[hand_idx] = gesture

                handedness_label = handedness.classification[0].label  # "Left" or "Right"
                detection_conf = handedness.classification[0].score

                hands.append(HandState(
                    landmarks=smooth_px,
                    landmarks_3d=raw_3d,
                    velocity=velocity,
                    gesture=gesture,
                    gesture_confidence=gesture_conf,
                    palm_center=palm_center,
                    hand_scale=hand_scale,
                    handedness=handedness_label,
                    confidence=detection_conf,
                    timestamp=current_time,
                ))

        self.frame_count += 1
        return frame, hands

    def release(self):
        self.cap.release()
        self.mp_hands.close()