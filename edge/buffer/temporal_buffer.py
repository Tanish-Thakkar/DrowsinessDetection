"""
temporal_buffer.py — Temporal Buffer Layer
Maintains a sliding-window buffer of feature vectors.
Provides (SEQUENCE_LENGTH × FEATURE_DIM) tensors for the AI model.
"""

import numpy as np
import collections
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Feature order (must match model training)
FEATURE_NAMES = [
    "ear",            # Eye Aspect Ratio
    "mar",            # Mouth Aspect Ratio
    "pitch",          # Head pitch (degrees)
    "yaw",            # Head yaw (degrees)
    "blink_rate",     # Blinks per minute
    "perclos",        # % closed frames in last 60s
    "eye_closure_ms", # Duration of eye closure (ms)
    "mar_delta",      # Frame-to-frame MAR change
]
FEATURE_DIM = len(FEATURE_NAMES)


class TemporalBuffer:
    """
    Sliding window buffer that converts per-frame feature dicts
    into fixed-length sequences suitable for TCN / BiLSTM inference.

    Example:
        buf = TemporalBuffer(sequence_length=30)
        buf.push(features_dict)
        if buf.is_ready:
            sequence = buf.get_sequence()   # shape (30, 8)
    """

    def __init__(
        self,
        sequence_length: int = 30,
        feature_dim: int = FEATURE_DIM,
    ):
        self.sequence_length = sequence_length
        self.feature_dim     = feature_dim
        self._buffer: collections.deque = collections.deque(
            maxlen=sequence_length
        )
        # Running stats for online normalisation (Welford algorithm)
        self._n      = 0
        self._mean   = np.zeros(feature_dim, dtype=np.float64)
        self._M2     = np.zeros(feature_dim, dtype=np.float64)

        logger.info(
            f"TemporalBuffer: seq_len={sequence_length}, "
            f"feature_dim={feature_dim}"
        )

    # ──────────────────────────────────────────────────────────────────────
    def push(
        self,
        eye_feat,    # EyeFeatures dataclass
        mouth_feat,  # MouthFeatures dataclass
        pose_feat,   # HeadPoseFeatures dataclass
    ) -> None:
        """Extract feature vector and append to the sliding window."""
        vec = np.array([
            eye_feat.ear,
            mouth_feat.mar,
            pose_feat.pitch,
            pose_feat.yaw,
            eye_feat.blink_rate,
            eye_feat.perclos,
            eye_feat.eye_closure_ms / 1000.0,   # normalise to seconds
            mouth_feat.mar_delta,
        ], dtype=np.float32)

        # Update Welford online mean/variance
        self._n += 1
        delta    = vec - self._mean
        self._mean += delta / self._n
        delta2   = vec - self._mean
        self._M2 += delta * delta2

        self._buffer.append(vec)

    # ──────────────────────────────────────────────────────────────────────
    @property
    def is_ready(self) -> bool:
        """True once the buffer has accumulated a full sequence."""
        return len(self._buffer) == self.sequence_length

    # ──────────────────────────────────────────────────────────────────────
    def get_sequence(self, normalise: bool = True) -> np.ndarray:
        """
        Return the current sliding window as a (seq_len, feature_dim) array.
        Optionally apply online z-score normalisation.
        """
        seq = np.array(self._buffer, dtype=np.float32)   # (seq, feat)

        if normalise and self._n > 1:
            std = np.sqrt(self._M2 / (self._n - 1)).astype(np.float32)
            std = np.where(std < 1e-6, 1.0, std)   # avoid divide-by-zero
            seq = (seq - self._mean.astype(np.float32)) / std

        return seq   # (SEQUENCE_LENGTH, FEATURE_DIM)

    # ──────────────────────────────────────────────────────────────────────
    def get_model_input(self) -> Optional[np.ndarray]:
        """
        Returns (1, seq_len, feature_dim) float32 tensor for TFLite,
        or None if buffer not ready.
        """
        if not self.is_ready:
            return None
        return self.get_sequence()[np.newaxis, ...]   # add batch dim

    # ──────────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        """Clear the buffer (use at session start)."""
        self._buffer.clear()

    @property
    def length(self) -> int:
        return len(self._buffer)
