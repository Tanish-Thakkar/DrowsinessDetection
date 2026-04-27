"""
export_tflite.py — Convert trained Keras model → TFLite (INT8 quantized)
Optimised for Raspberry Pi 5 (ARM Cortex-A76, no GPU).

Steps:
    1. Load .keras model
    2. Convert to float32 TFLite baseline
    3. Apply INT8 post-training quantization with representative dataset
    4. Save .tflite file → edge/model/
    5. Validate output matches Keras within tolerance

Usage:
    python export_tflite.py --model_path ./model/drowseguard_tcn_final.keras
                            --output_path ../edge/model/drowseguard_tcn.tflite
                            --quantize
"""

import argparse
import logging
import numpy as np
from pathlib import Path

import tensorflow as tf

from data_prep import make_synthetic_dataset, sliding_window, FEATURE_COLS, LABEL_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("drowseguard.export")


# ─── Representative dataset for calibration ───────────────────────────────────

def get_representative_dataset(n_samples: int = 500, seq_len: int = 30, feat_dim: int = 8):
    """
    Generator of calibration samples for INT8 quantization.
    Uses synthetic data; replace with real data for production.
    """
    from sklearn.preprocessing import StandardScaler

    df   = make_synthetic_dataset(n_sessions=5)
    feat = df[FEATURE_COLS].values.astype(np.float32)
    lbl  = df[LABEL_COLS].values.astype(np.float32)
    X, _ = sliding_window(feat, lbl, seq_len=seq_len)

    scaler = StandardScaler()
    N, S, F = X.shape
    X = scaler.fit_transform(X.reshape(-1, F)).reshape(N, S, F).astype(np.float32)

    indices = np.random.choice(len(X), size=min(n_samples, len(X)), replace=False)

    def gen():
        for i in indices:
            yield [X[i:i+1]]   # (1, seq_len, feat_dim)

    return gen


# ─── Conversion ───────────────────────────────────────────────────────────────

def convert_to_float32_tflite(model: tf.keras.Model) -> bytes:
    """Standard float32 TFLite conversion (no quantization)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    logger.info(f"Float32 TFLite size: {len(tflite_model) / 1024:.1f} KB")
    return tflite_model


def convert_to_int8_tflite(
    model: tf.keras.Model,
    representative_dataset_gen,
    fallback_to_float16: bool = True,
) -> bytes:
    """
    Full INT8 post-training quantization.
    Falls back to float16 for ops that don't support INT8 on ARM.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen

    # INT8 I/O (required for full INT8 inference on Pi)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
    ]
    if fallback_to_float16:
        converter.target_spec.supported_ops.append(
            tf.lite.OpsSet.TFLITE_BUILTINS
        )

    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.int8

    try:
        tflite_model = converter.convert()
        logger.info(f"INT8 TFLite size: {len(tflite_model) / 1024:.1f} KB")
        return tflite_model
    except Exception as e:
        logger.warning(f"INT8 conversion failed: {e} — falling back to float32.")
        return convert_to_float32_tflite(model)


# ─── Validation ───────────────────────────────────────────────────────────────

def validate_tflite(
    tflite_bytes: bytes,
    keras_model: tf.keras.Model,
    n_samples: int = 50,
    seq_len: int = 30,
    feat_dim: int = 8,
    rtol: float = 0.1,
) -> bool:
    """
    Run the same inputs through Keras and TFLite interpreter.
    Checks that outputs agree within relative tolerance.
    """
    X = np.random.randn(n_samples, seq_len, feat_dim).astype(np.float32)

    # Keras reference outputs
    keras_out = keras_model.predict(X, verbose=0)

    # TFLite interpreter
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det  = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    tflite_outs = []
    for i in range(n_samples):
        sample = X[i:i+1]
        # Quantize input if INT8
        if in_det["dtype"] == np.int8:
            scale, zp = in_det["quantization"]
            sample = (sample / scale + zp).clip(-128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], sample)
        interp.invoke()
        raw = interp.get_tensor(out_det["index"]).astype(np.float32)
        if out_det["dtype"] == np.int8:
            scale, zp = out_det["quantization"]
            raw = (raw - zp) * scale
        tflite_outs.append(raw[0])

    tflite_out = np.array(tflite_outs)
    max_diff   = np.max(np.abs(keras_out - tflite_out))
    logger.info(f"Validation max abs diff: {max_diff:.4f}")

    passed = max_diff < rtol
    logger.info(f"Validation {'PASSED ✓' if passed else 'FAILED ✗'} (rtol={rtol})")
    return passed


# ─── Main ─────────────────────────────────────────────────────────────────────

def export(args: argparse.Namespace) -> None:
    logger.info(f"Loading model: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path, compile=False)
    model.summary(print_fn=logger.info)

    seq_len  = model.input_shape[1]
    feat_dim = model.input_shape[2]

    # Quantize
    if args.quantize:
        rep_ds = get_representative_dataset(seq_len=seq_len, feat_dim=feat_dim)
        tflite_bytes = convert_to_int8_tflite(model, rep_ds)
    else:
        tflite_bytes = convert_to_float32_tflite(model)

    # Save
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    logger.info(f"TFLite model saved → {out_path}")

    # Validate (float32 only — INT8 needs adjusted tolerance)
    if not args.skip_validation:
        rtol = 0.15 if args.quantize else 0.01
        validate_tflite(tflite_bytes, model, seq_len=seq_len, feat_dim=feat_dim, rtol=rtol)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Keras model to TFLite")
    p.add_argument("--model_path",   required=True,
                   help="Path to trained .keras model file")
    p.add_argument("--output_path",  default="../edge/model/drowseguard_tcn.tflite")
    p.add_argument("--quantize",     action="store_true",
                   help="Apply INT8 post-training quantization")
    p.add_argument("--skip_validation", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    export(parse_args())
