"""
fps_counter.py — Rolling FPS counter using a deque window.
"""

import time
import collections


class FPSCounter:
    """Computes real-time FPS over a rolling window of N frames."""

    def __init__(self, window: int = 30):
        self._times: collections.deque = collections.deque(maxlen=window)

    def tick(self) -> None:
        self._times.append(time.monotonic())

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0
