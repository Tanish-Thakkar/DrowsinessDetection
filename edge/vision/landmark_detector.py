"""
landmark_detector.py — Vision Processing Layer (B)
MediaPipe FaceMesh: 468 3D landmark extraction.
Provides named landmark accessors for eye, mouth, and nose regions.
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import Optional, List, NamedTuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

mp_face_mesh = mp.solutions.face_mesh


# ─── MediaPipe landmark indices ───────────────────────────────────────────────
# Left eye (from driver's left = camera's right)
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
# Right eye
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]
# Mouth outer
MOUTH_IDX     = [61, 291, 13, 14, 17, 0, 267, 37]
# Mouth corners for MAR
MOUTH_MAR_IDX = [13, 14, 61, 291, 78, 308]
# Nose tip
NOSE_TIP_IDX  = 1
# Chin
CHIN_IDX      = 199
# Left/right temple
LEFT_TEMPLE_IDX  = 234
RIGHT_TEMPLE_IDX = 454


@dataclass
class LandmarkResult:
    """All extracted landmarks from a single frame."""
    raw: list                              # All 468 landmarks
    left_eye: np.ndarray   = field(default_factory=lambda: np.zeros((6, 3)))
    right_eye: np.ndarray  = field(default_factory=lambda: np.zeros((6, 3)))
    mouth: np.ndarray      = field(default_factory=lambda: np.zeros((6, 3)))
    nose_tip: np.ndarray   = field(default_factory=lambda: np.zeros(3))
    chin: np.ndarray       = field(default_factory=lambda: np.zeros(3))
    left_temple: np.ndarray  = field(default_factory=lambda: np.zeros(3))
    right_temple: np.ndarray = field(default_factory=lambda: np.zeros(3))
    frame_h: int = 0
    frame_w: int = 0


class LandmarkDetector:
    """
    Extracts 468 facial landmarks per frame using MediaPipe FaceMesh.
    Returns named keypoint groups used by the feature extractors.
    """

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        refine_landmarks: bool = True,
    ):
        self._mesh = mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info(
            f"LandmarkDetector init: max_faces={max_num_faces}, "
            f"refine={refine_landmarks}"
        )

    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _to_array(
        landmarks, indices: List[int], h: int, w: int
    ) -> np.ndarray:
        """Convert MediaPipe landmark list to (N, 3) pixel array."""
        pts = []
        for i in indices:
            lm = landmarks[i]
            pts.append([lm.x * w, lm.y * h, lm.z * w])   # z in same scale as x
        return np.array(pts, dtype=np.float32)

    @staticmethod
    def _lm_xyz(landmark, h: int, w: int) -> np.ndarray:
        return np.array([landmark.x * w, landmark.y * h, landmark.z * w],
                        dtype=np.float32)

    # ──────────────────────────────────────────────────────────────────────
    def detect(self, frame_bgr: np.ndarray) -> Optional[LandmarkResult]:
        """
        Run landmark detection on a BGR frame.
        Returns LandmarkResult or None if no face detected.
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)

        if not result.multi_face_landmarks:
            return None

        lms = result.multi_face_landmarks[0].landmark   # first face

        res = LandmarkResult(
            raw=lms,
            left_eye   = self._to_array(lms, LEFT_EYE_IDX, h, w),
            right_eye  = self._to_array(lms, RIGHT_EYE_IDX, h, w),
            mouth      = self._to_array(lms, MOUTH_MAR_IDX, h, w),
            nose_tip   = self._lm_xyz(lms[NOSE_TIP_IDX], h, w),
            chin       = self._lm_xyz(lms[CHIN_IDX], h, w),
            left_temple  = self._lm_xyz(lms[LEFT_TEMPLE_IDX], h, w),
            right_temple = self._lm_xyz(lms[RIGHT_TEMPLE_IDX], h, w),
            frame_h=h,
            frame_w=w,
        )
        return res

    # ──────────────────────────────────────────────────────────────────────
    def close(self) -> None:
        self._mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
