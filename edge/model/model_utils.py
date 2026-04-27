"""
model_utils.py — Model helper utilities:
  - Placeholder model generation (for development without a real .tflite)
  - Model metadata inspection
  - Benchmarking on Pi hardware
"""

import numpy as np
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def generate_placeholder_tflite(
    sequence_length: int = 30,
    feature_dim: int = 8,
    output_path: str = "model/drowseguard_tcn.tflite",
) -> str:
    """
    Creates a minimal valid TFLite flatbuffer that always returns [0.25, 0.20, 0.10].
    Use only for development/testing when no trained model is available.

    Requires full TensorFlow (not tflite_runtime) to generate.
    """
    try:
        import tensorflow as tf

        inputs = tf.keras.Input(shape=(sequence_length, feature_dim))
        x = tf.keras.layers.GlobalAveragePooling1D()(inputs)
        x = tf.keras.layers.Dense(3, activation="sigmoid")(x)
        model = tf.keras.Model(inputs, x)

        # Freeze weights to produce constant-ish outputs
        for layer in model.layers:
            if hasattr(layer, "kernel"):
                layer.kernel.assign(tf.zeros_like(layer.kernel))
            if hasattr(layer, "bias"):
                layer.bias.assign(tf.constant([0.25, 0.20, 0.10]))

        # Convert
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_bytes = converter.convert()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(tflite_bytes)
        logger.info(f"Placeholder TFLite created → {out} ({len(tflite_bytes)//1024} KB)")
        return str(out)

    except ImportError:
        logger.error("Full TensorFlow required to generate placeholder model.")
        return ""


def benchmark_tflite(
    model_path: str,
    sequence_length: int = 30,
    feature_dim: int = 8,
    n_runs: int = 100,
) -> dict:
    """
    Benchmark inference latency of a TFLite model.
    Returns {mean_ms, std_ms, min_ms, max_ms, throughput_hz}.
    """
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        try:
            import tensorflow as tf
            tflite = tf.lite
        except ImportError:
            logger.error("TFLite not available for benchmark.")
            return {}

    interp = tflite.Interpreter(model_path=model_path, num_threads=4)
    interp.allocate_tensors()
    in_idx = interp.get_input_details()[0]["index"]
    dtype  = interp.get_input_details()[0]["dtype"]

    x = np.random.randn(1, sequence_length, feature_dim).astype(np.float32)
    if dtype == np.int8:
        x = x.clip(-1, 1).astype(np.int8) * 127

    # Warmup
    for _ in range(5):
        interp.set_tensor(in_idx, x)
        interp.invoke()

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        interp.set_tensor(in_idx, x)
        interp.invoke()
        times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    result = {
        "mean_ms":       float(np.mean(times)),
        "std_ms":        float(np.std(times)),
        "min_ms":        float(np.min(times)),
        "max_ms":        float(np.max(times)),
        "throughput_hz": float(1000 / np.mean(times)),
        "n_runs":        n_runs,
    }
    logger.info(
        f"Benchmark [{Path(model_path).name}]: "
        f"mean={result['mean_ms']:.2f}ms ± {result['std_ms']:.2f}ms | "
        f"{result['throughput_hz']:.1f} Hz"
    )
    return result


def inspect_tflite(model_path: str) -> None:
    """Print input/output tensor details for a TFLite model."""
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        import tensorflow as tf
        tflite = tf.lite

    interp = tflite.Interpreter(model_path=model_path)
    interp.allocate_tensors()

    print("\n── Input tensors ──────────────────────────────")
    for d in interp.get_input_details():
        print(f"  [{d['index']}] {d['name']} | shape={d['shape']} | dtype={d['dtype']}")
        if d.get("quantization_parameters"):
            q = d["quantization_parameters"]
            print(f"        quant: scale={q.get('scales')}, zp={q.get('zero_points')}")

    print("\n── Output tensors ─────────────────────────────")
    for d in interp.get_output_details():
        print(f"  [{d['index']}] {d['name']} | shape={d['shape']} | dtype={d['dtype']}")
        if d.get("quantization_parameters"):
            q = d["quantization_parameters"]
            print(f"        quant: scale={q.get('scales')}, zp={q.get('zero_points')}")
    print()


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) > 1:
        inspect_tflite(sys.argv[1])
        benchmark_tflite(sys.argv[1])
    else:
        # Generate a placeholder for development
        generate_placeholder_tflite(output_path="model/drowseguard_tcn.tflite")
