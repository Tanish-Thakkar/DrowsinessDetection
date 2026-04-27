"""
face_detector.py — Vision Processing Layer (A)
MediaPipe-based face detection with bounding box extraction.
Handles lighting robustness via CLAHE pre-processing.
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)

mp_face_detection = mp.solutions.face_detection


@dataclass
class FaceDetection:
    """Result of a single face detection."""
    bbox: Tuple[int, int, int, int]   # (x, y, w, h) in pixels
    confidence: float
    center: Tuple[float, float]        # (cx, cy) normalised [0,1]


class FaceDetector:
    """
    Lightweight face detector using MediaPipe FaceDetection.
    Used as a fast first-pass; landmark detector runs only on detected faces.
    """

    def __init__(
        self,
        model_selection: int = 0,          # 0=short range, 1=full range
        min_detection_confidence: float = 0.6,
    ):
        self._detector = mp_face_detection.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_detection_confidence,
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        logger.info(
            f"FaceDetector init: model={model_selection}, "
            f"conf={min_detection_confidence}"
        )

    # ──────────────────────────────────────────────────────────────────────
    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Apply CLAHE for low-light robustness, return RGB frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        bgr_enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)

    # ──────────────────────────────────────────────────────────────────────
    def detect(
        self, frame_bgr: np.ndarray
    ) -> Optional[FaceDetection]:
        """
        Run face detection on a BGR frame.
        Returns the highest-confidence detection or None.
        """
        h, w = frame_bgr.shape[:2]
        rgb = self._preprocess(frame_bgr)

        result = self._detector.process(rgb)
        if not result.detections:
            return None

        # Take the first (highest confidence) detection
        det = result.detections[0]
        bbox_rel = det.location_data.relative_bounding_box

        x = max(0, int(bbox_rel.xmin * w))
        y = max(0, int(bbox_rel.ymin * h))
        bw = min(w - x, int(bbox_rel.width * w))
        bh = min(h - y, int(bbox_rel.height * h))
        conf = det.score[0]

        return FaceDetection(
            bbox=(x, y, bw, bh),
            confidence=conf,
            center=(bbox_rel.xmin + bbox_rel.width / 2,
                    bbox_rel.ymin + bbox_rel.height / 2),
        )

    # ──────────────────────────────────────────────────────────────────────
    def close(self) -> None:
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
