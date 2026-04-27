"""
eye_features.py — Feature Engineering Layer: Eye Features
Computes EAR (Eye Aspect Ratio), PERCLOS, blink rate, and eye closure time.
"""

import numpy as np
import time
import collections
import logging
from dataclasses import dataclass, field
from typing import Deque

logger = logging.getLogger(__name__)


@dataclass
class EyeFeatures:
    ear: float            # Eye Aspect Ratio [0.0–0.5]
    left_ear: float       # Left eye EAR
    right_ear: float      # Right eye EAR
    blink_rate: float     # Blinks per minute (rolling 60s)
    perclos: float        # % frames with EAR < threshold in last 60s [0–1]
    eye_closure_ms: float # Duration of current/last eye closure in ms
    is_blinking: bool     # True if currently in a blink


def _eye_aspect_ratio(eye_pts: np.ndarray) -> float:
    """
    Compute EAR for a 6-point eye landmark array.
    Formula: EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|)

    Landmark order: [inner_corner, top1, top2, outer_corner, bot1, bot2]
    """
    # Vertical distances
    A = np.linalg.norm(eye_pts[1] - eye_pts[5])   # top1 — bot2
    B = np.linalg.norm(eye_pts[2] - eye_pts[4])   # top2 — bot1
    # Horizontal distance
    C = np.linalg.norm(eye_pts[0] - eye_pts[3])   # inner — outer

    if C < 1e-6:
        return 0.0
    return (A + B) / (2.0 * C)


class EyeFeatureExtractor:
    """
    Stateful extractor for all eye-related features.
    Must be called once per frame with the LandmarkResult.
    """

    def __init__(
        self,
        ear_threshold: float = 0.21,
        blink_consec_frames: int = 2,
        perclos_window_sec: int = 60,
        fps: float = 30.0,
    ):
        self.ear_threshold     = ear_threshold
        self.blink_consec_frames = blink_consec_frames
        self.perclos_window_sec  = perclos_window_sec
        self._fps              = fps

        # Blink state
        self._consec_closed    = 0
        self._blink_count      = 0
        self._is_blinking      = False

        # Closure timing
        self._close_start_ts: float = 0.0
        self._last_closure_ms: float = 0.0

        # PERCLOS rolling buffer: 1 = closed frame, 0 = open
        max_buf = int(perclos_window_sec * fps)
        self._closure_buf: Deque[int] = collections.deque(maxlen=max_buf)

        # Blink timestamps for blink rate
        max_blink_buf = perclos_window_sec * 4    # plenty of room
        self._blink_times: Deque[float] = collections.deque(maxlen=max_blink_buf)

    # ──────────────────────────────────────────────────────────────────────
    def compute(
        self,
        left_eye: np.ndarray,   # (6, 3)
        right_eye: np.ndarray,  # (6, 3)
    ) -> EyeFeatures:
        """Compute all eye features for the current frame."""
        left_ear  = _eye_aspect_ratio(left_eye[:, :2])   # use x,y only
        right_ear = _eye_aspect_ratio(right_eye[:, :2])
        ear       = (left_ear + right_ear) / 2.0

        now = time.monotonic()
        closed = ear < self.ear_threshold

        # PERCLOS update
        self._closure_buf.append(1 if closed else 0)
        perclos = sum(self._closure_buf) / len(self._closure_buf) if self._closure_buf else 0.0

        # Blink detection
        if closed:
            self._consec_closed += 1
            if not self._is_blinking:
                self._is_blinking = True
                self._close_start_ts = now
        else:
            if self._is_blinking and self._consec_closed >= self.blink_consec_frames:
                # Blink completed
                self._blink_count += 1
                self._blink_times.append(now)
                self._last_closure_ms = (now - self._close_start_ts) * 1000.0
            self._consec_closed = 0
            self._is_blinking   = False

        # Eye closure duration
        if self._is_blinking:
            current_closure_ms = (now - self._close_start_ts) * 1000.0
        else:
            current_closure_ms = self._last_closure_ms

        # Blink rate (blinks per minute in last 60s window)
        cutoff = now - 60.0
        recent_blinks = sum(1 for t in self._blink_times if t > cutoff)
        blink_rate = recent_blinks  # blinks/min (already last 60s)

        return EyeFeatures(
            ear=float(ear),
            left_ear=float(left_ear),
            right_ear=float(right_ear),
            blink_rate=float(blink_rate),
            perclos=float(perclos),
            eye_closure_ms=float(current_closure_ms),
            is_blinking=self._is_blinking,
        )
