"""
inference.py — Edge Inference Layer
TensorFlow Lite inference engine optimised for Raspberry Pi 5 (ARM Cortex-A76).
Supports INT8 quantized and float32 models.
Multi-task outputs: drowsiness score, eye closure probability, yawn probability.
"""

import numpy as np
import time
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# TFLite import with fallback for development environments
try:
    import tflite_runtime.interpreter as tflite
    _RUNTIME = "tflite_runtime"
except ImportError:
    try:
        import tensorflow as tf
        tflite = tf.lite
        _RUNTIME = "tensorflow"
    except ImportError:
        tflite = None
        _RUNTIME = "unavailable"
        logger.warning("TFLite runtime not available — inference disabled.")


@dataclass
class ModelOutput:
    """Multi-task inference result."""
    drowsiness_score: float   # [0.0–1.0] overall fatigue
    eye_closure_prob: float   # [0.0–1.0] eye-closed probability
    yawn_prob: float          # [0.0–1.0] yawning probability
    inference_ms: float       # Wall-clock inference time


class TFLiteInferenceEngine:
    """
    Loads a TFLite model and runs inference on (1, seq_len, feature_dim) tensors.

    Model I/O contract:
        Input  shape:  (1, SEQUENCE_LENGTH, FEATURE_DIM) float32
        Output shape:  (1, 3)  — [drowsiness, eye_closure, yawn]
    """

    def __init__(
        self,
        model_path: str,
        num_threads: int = 4,
        use_quantized: bool = True,
    ):
        self.model_path   = model_path
        self.num_threads  = num_threads
        self.use_quantized = use_quantized

        self._interpreter = None
        self._input_idx   = None
        self._output_idx  = None
        self._input_dtype = np.float32
        self._quant_params: Optional[Tuple[float, int]] = None   # (scale, zero_point)

        self._load()

    # ──────────────────────────────────────────────────────────────────────
    def _load(self) -> None:
        """Load and allocate the TFLite model."""
        if tflite is None:
            logger.error("TFLite not installed — cannot load model.")
            return

        try:
            if _RUNTIME == "tflite_runtime":
                interp = tflite.Interpreter(
                    model_path=self.model_path,
                    num_threads=self.num_threads,
                )
            else:
                interp = tflite.Interpreter(
                    model_path=self.model_path,
                    num_threads=self.num_threads,
                )

            interp.allocate_tensors()
            self._interpreter = interp

            in_details  = interp.get_input_details()
            out_details = interp.get_output_details()

            self._input_idx  = in_details[0]["index"]
            self._output_idx = out_details[0]["index"]
            self._input_dtype = in_details[0]["dtype"]

            # Store quantisation params for INT8 inputs
            if self._input_dtype == np.int8:
                qp = in_details[0].get("quantization", (1.0, 0))
                self._quant_params = (qp[0], qp[1])  # (scale, zero_point)

            logger.info(
                f"TFLite model loaded [{_RUNTIME}]: {self.model_path} | "
                f"threads={self.num_threads} | dtype={self._input_dtype}"
            )
        except Exception as e:
            logger.error(f"Failed to load TFLite model: {e}")

    # ──────────────────────────────────────────────────────────────────────
    def predict(self, sequence: np.ndarray) -> Optional[ModelOutput]:
        """
        Run inference on a (1, seq_len, feature_dim) array.
        Returns ModelOutput or None if model not loaded.
        """
        if self._interpreter is None:
            return None

        t0 = time.monotonic()

        # Cast to model dtype
        x = sequence.astype(np.float32)
        if self._input_dtype == np.int8 and self._quant_params:
            scale, zp = self._quant_params
            x = (x / scale + zp).clip(-128, 127).astype(np.int8)

        self._interpreter.set_tensor(self._input_idx, x)
        self._interpreter.invoke()
        raw_out = self._interpreter.get_tensor(self._output_idx)   # (1, 3)

        # Dequantise if INT8 output
        out = raw_out.astype(np.float32)
        out_details = self._interpreter.get_output_details()
        qp_out = out_details[0].get("quantization", (1.0, 0))
        if out_details[0]["dtype"] == np.int8:
            out = (out - qp_out[1]) * qp_out[0]

        # Clip to valid probability range
        out = np.clip(out[0], 0.0, 1.0)

        inference_ms = (time.monotonic() - t0) * 1000.0

        return ModelOutput(
            drowsiness_score = float(out[0]),
            eye_closure_prob = float(out[1]),
            yawn_prob        = float(out[2]),
            inference_ms     = inference_ms,
        )

    # ──────────────────────────────────────────────────────────────────────
    @property
    def is_ready(self) -> bool:
        return self._interpreter is not None

    def close(self) -> None:
        self._interpreter = None
