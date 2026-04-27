"""
camera.py — Data Acquisition Layer
Wraps OpenCV VideoCapture for the Raspberry Pi Camera Module or USB webcam.
Exposes a generator-style interface so the main loop stays clean.
"""

import cv2
import time
import logging
from typing import Generator, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class CameraCapture:
    """
    Captures frames from a camera device (Pi Camera or USB webcam).

    Usage:
        cam = CameraCapture(index=0, width=640, height=480, target_fps=30)
        for frame, timestamp in cam.frames():
            process(frame)
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
    ):
        self.index = index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_count = 0
        self._start_time = 0.0

    # ──────────────────────────────────────────────────────────────────────
    def open(self) -> None:
        """Open the camera. Raises RuntimeError if device not found."""
        self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # Reduce buffer to minimize latency on Pi
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            f"Camera opened: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS "
            f"(device index {self.index})"
        )
        self._start_time = time.monotonic()

    # ──────────────────────────────────────────────────────────────────────
    def close(self) -> None:
        """Release the camera resource."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("Camera released.")

    # ──────────────────────────────────────────────────────────────────────
    def frames(self) -> Generator[Tuple[np.ndarray, float], None, None]:
        """
        Yields (frame_bgr, timestamp) until the camera is unavailable.
        Applies frame-rate throttling to stay ≤ target_fps.
        """
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera not opened. Call open() first.")

        interval = 1.0 / self.target_fps
        last = time.monotonic()

        while True:
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Frame capture failed — retrying.")
                time.sleep(0.1)
                continue

            now = time.monotonic()
            elapsed = now - last
            if elapsed < interval:
                time.sleep(interval - elapsed)
            last = time.monotonic()

            self._frame_count += 1
            yield frame, last

    # ──────────────────────────────────────────────────────────────────────
    @property
    def fps(self) -> float:
        """Actual FPS since open() was called."""
        elapsed = time.monotonic() - self._start_time
        return self._frame_count / elapsed if elapsed > 0 else 0.0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    # ──────────────────────────────────────────────────────────────────────
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
