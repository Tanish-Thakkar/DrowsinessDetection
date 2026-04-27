"""
head_pose.py — Feature Engineering Layer: Head Pose Estimation
Computes pitch (nodding) and yaw (side rotation) from 3D facial landmarks
using a solvePnP-based approach with a generic 3D face model.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class HeadPoseFeatures:
    pitch: float   # Degrees: + = looking down (nodding)
    yaw: float     # Degrees: + = looking right
    roll: float    # Degrees: + = head tilting right
    is_nodding: bool        # Significant pitch (drowsy head-droop)
    is_looking_away: bool   # Significant yaw (distracted)


# ── Canonical 3D face model (mm scale, right-hand coordinate system) ──────────
# Points correspond to: nose tip, chin, left eye corner, right eye corner,
# left mouth corner, right mouth corner
_MODEL_POINTS_3D = np.array([
    (0.0,    0.0,    0.0),      # Nose tip
    (0.0,   -63.6, -12.5),     # Chin
    (-43.3,  32.7, -26.0),     # Left eye outer corner
    (43.3,   32.7, -26.0),     # Right eye outer corner
    (-28.9, -28.9, -24.1),     # Left mouth corner
    (28.9,  -28.9, -24.1),     # Right mouth corner
], dtype=np.float64)

# Matching MediaPipe 468 indices
_POSE_LM_IDX = [1, 199, 234, 454, 61, 291]


class HeadPoseEstimator:
    """
    Estimates 3D head pose (pitch/yaw/roll) using OpenCV solvePnP.
    Builds a simple pinhole camera model from frame dimensions.
    """

    def __init__(
        self,
        pitch_nod_threshold: float = 15.0,    # degrees — head drooping
        yaw_away_threshold: float  = 20.0,    # degrees — looking sideways
    ):
        self.pitch_nod_threshold = pitch_nod_threshold
        self.yaw_away_threshold  = yaw_away_threshold
        self._cam_matrix  = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # ──────────────────────────────────────────────────────────────────────
    def _build_camera_matrix(self, h: int, w: int) -> np.ndarray:
        """Approximate pinhole camera model (no calibration file required)."""
        focal = w
        cx, cy = w / 2.0, h / 2.0
        return np.array([
            [focal,   0.0, cx],
            [0.0,   focal, cy],
            [0.0,     0.0,  1],
        ], dtype=np.float64)

    # ──────────────────────────────────────────────────────────────────────
    def compute(
        self,
        landmark_result,   # LandmarkResult from landmark_detector.py
    ) -> HeadPoseFeatures:
        """Compute head pose from the landmark result."""
        lms = landmark_result.raw
        h   = landmark_result.frame_h
        w   = landmark_result.frame_w

        # Rebuild camera matrix if frame size changed
        if self._cam_matrix is None or self._cam_matrix[0, 2] * 2 != w:
            self._cam_matrix = self._build_camera_matrix(h, w)

        # Extract 2D image points matching the 6 pose landmarks
        image_pts = np.array([
            [lms[i].x * w, lms[i].y * h]
            for i in _POSE_LM_IDX
        ], dtype=np.float64)

        # solvePnP
        success, rvec, tvec = cv2.solvePnP(
            _MODEL_POINTS_3D,
            image_pts,
            self._cam_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return HeadPoseFeatures(
                pitch=0.0, yaw=0.0, roll=0.0,
                is_nodding=False, is_looking_away=False,
            )

        # Convert rotation vector to matrix, then to Euler angles
        rot_mat, _ = cv2.Rodrigues(rvec)
        angles = self._rotation_matrix_to_euler(rot_mat)

        pitch = float(np.degrees(angles[0]))
        yaw   = float(np.degrees(angles[1]))
        roll  = float(np.degrees(angles[2]))

        return HeadPoseFeatures(
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            is_nodding=abs(pitch) > self.pitch_nod_threshold,
            is_looking_away=abs(yaw) > self.yaw_away_threshold,
        )

    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _rotation_matrix_to_euler(R: np.ndarray) -> np.ndarray:
        """
        Convert 3×3 rotation matrix to Euler angles [pitch, yaw, roll].
        Uses ZYX convention.
        """
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2( R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2( R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0.0

        return np.array([x, y, z])
