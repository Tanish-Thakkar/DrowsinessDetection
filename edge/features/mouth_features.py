"""
mouth_features.py — Feature Engineering Layer: Mouth Features
Computes MAR (Mouth Aspect Ratio) and yawn detection.
"""

import numpy as np
import time
import collections
import logging
from dataclasses import dataclass
from typing import Deque

logger = logging.getLogger(__name__)


@dataclass
class MouthFeatures:
    mar: float             # Mouth Aspect Ratio [0.0–1.0]
    mar_delta: float       # Change in MAR from previous frame
    is_yawning: bool       # True if yawn in progress
    yawn_count: int        # Total yawns this session


def _mouth_aspect_ratio(mouth_pts: np.ndarray) -> float:
    """
    Compute MAR for a 6-point mouth landmark array.
    Points: [top_center, bottom_center, left_corner, right_corner, top_inner, bot_inner]

    Formula: MAR = (|P1-P2| + |P5-P6|) / (2 * |P3-P4|)
    where P1=top lip, P2=bot lip, P3=left corner, P4=right corner
    """
    # Vertical distances
    A = np.linalg.norm(mouth_pts[0] - mouth_pts[1])   # top — bottom
    B = np.linalg.norm(mouth_pts[4] - mouth_pts[5])   # inner top — inner bot
    # Horizontal distance
    C = np.linalg.norm(mouth_pts[2] - mouth_pts[3])   # left — right corner

    if C < 1e-6:
        return 0.0
    return (A + B) / (2.0 * C)


class MouthFeatureExtractor:
    """
    Stateful extractor for mouth/yawn features.
    Tracks MAR over time and detects sustained mouth-open events as yawns.
    """

    def __init__(
        self,
        mar_threshold: float = 0.50,
        yawn_consec_frames: int = 10,   # ~0.33s at 30 FPS
    ):
        self.mar_threshold     = mar_threshold
        self.yawn_consec_frames = yawn_consec_frames

        self._prev_mar         = 0.0
        self._consec_open      = 0
        self._yawn_count       = 0
        self._is_yawning       = False
        self._yawn_cooldown    = 0     # frames to skip after a yawn

    # ──────────────────────────────────────────────────────────────────────
    def compute(self, mouth_pts: np.ndarray) -> MouthFeatures:
        """Compute MAR and yawn state for the current frame."""
        mar   = _mouth_aspect_ratio(mouth_pts[:, :2])   # use x,y only
        delta = mar - self._prev_mar
        self._prev_mar = mar

        # Yawn detection
        if self._yawn_cooldown > 0:
            self._yawn_cooldown -= 1
            is_yawning = False
        else:
            if mar > self.mar_threshold:
                self._consec_open += 1
            else:
                # Yawn ended
                if self._is_yawning:
                    self._yawn_count    += 1
                    self._yawn_cooldown  = 30   # 1s cool-down at 30 FPS
                self._consec_open = 0

            is_yawning = self._consec_open >= self.yawn_consec_frames
            self._is_yawning = is_yawning

        return MouthFeatures(
            mar=float(mar),
            mar_delta=float(delta),
            is_yawning=is_yawning,
            yawn_count=self._yawn_count,
        )
