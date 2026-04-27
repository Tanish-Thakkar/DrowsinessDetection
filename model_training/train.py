"""
train.py — Training Pipeline: Model Training Script
Supports both TCN+Attention and BiLSTM+Attention architectures.
Includes mixed-precision training, LR scheduling, and MLflow logging.

Usage:
    python train.py --model tcn --data_dir ./data/sessions --epochs 60
    python train.py --model bilstm --data_dir ./data/sessions --epochs 80
"""

import argparse
import os
import logging
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf

from data_prep import build_dataset, make_synthetic_dataset, sliding_window, FEATURE_COLS, LABEL_COLS
from tcn_model import build_tcn_attention_model
from bilstm_model import build_bilstm_attention_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("drowseguard.train")


# ─── Custom Metrics ───────────────────────────────────────────────────────────

def drowsiness_mae(y_true, y_pred):
    """MAE on the drowsiness output only (index 0)."""
    return tf.reduce_mean(tf.abs(y_true[:, 0] - y_pred[:, 0]))


def drowsiness_auc():
    return tf.keras.metrics.AUC(name="drowsiness_auc", curve="ROC")


# ─── Loss ─────────────────────────────────────────────────────────────────────

def weighted_bce_loss(y_true, y_pred, pos_weight: float = 3.0):
    """
    Binary cross-entropy with higher weight on drowsy positives.
    Compensates for class imbalance even after oversampling.
    """
    weights = 1.0 + (pos_weight - 1.0) * y_true[:, 0:1]
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(weights[:, 0] * bce)


# ─── Learning Rate Schedule ───────────────────────────────────────────────────

def cosine_warmup_schedule(
    total_steps: int,
    warmup_steps: int = 500,
    min_lr: float = 1e-6,
    max_lr: float = 3e-4,
):
    """
    Linear warmup → cosine decay schedule.
    Returns a tf.keras.callbacks.LearningRateScheduler-compatible function.
    """
    def schedule(step):
        step = float(step)
        if step < warmup_steps:
            return max_lr * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))
    return schedule


# ─── Callbacks ────────────────────────────────────────────────────────────────

def build_callbacks(
    checkpoint_dir: str,
    log_dir: str,
    patience: int = 10,
    total_steps: int = 5000,
) -> list:
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq="epoch",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


# ─── Training ─────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    logger.info(f"GPU devices: {tf.config.list_physical_devices('GPU')}")

    # Optional mixed precision (GPU only)
    if args.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        logger.info("Mixed precision enabled (float16).")

    # ── Dataset ───────────────────────────────────────────────────────────
    if args.synthetic:
        logger.info("Using SYNTHETIC dataset (development mode).")
        from data_prep import make_synthetic_dataset
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        import pandas as pd

        df = make_synthetic_dataset(n_sessions=20)
        feat = df[FEATURE_COLS].values.astype(np.float32)
        lbl  = df[LABEL_COLS].values.astype(np.float32)
        X, y = sliding_window(feat, lbl)

        scaler = StandardScaler()
        N, S, F = X.shape
        X = scaler.fit_transform(X.reshape(-1, F)).reshape(N, S, F).astype(np.float32)

        X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42)
        X_val, X_test, y_val, y_test   = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)
    else:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = build_dataset(
            data_dir=args.data_dir,
            scaler_save_path=os.path.join(args.output_dir, "scaler.pkl"),
        )

    logger.info(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    # ── Model ─────────────────────────────────────────────────────────────
    if args.model == "tcn":
        model = build_tcn_attention_model(
            sequence_length=X_train.shape[1],
            feature_dim=X_train.shape[2],
            dropout_rate=args.dropout,
        )
    else:
        model = build_bilstm_attention_model(
            sequence_length=X_train.shape[1],
            feature_dim=X_train.shape[2],
            dropout_rate=args.dropout,
        )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=args.lr,
            weight_decay=1e-4,
        ),
        loss=weighted_bce_loss,
        metrics=[drowsiness_mae, drowsiness_auc()],
    )
    model.summary(print_fn=logger.info)

    # ── Callbacks ─────────────────────────────────────────────────────────
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_dir = os.path.join(args.output_dir, "checkpoints", run_id)
    log_dir  = os.path.join(args.output_dir, "tb_logs", run_id)
    callbacks = build_callbacks(ckpt_dir, log_dir, patience=args.patience)

    # ── Fit ───────────────────────────────────────────────────────────────
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Save ──────────────────────────────────────────────────────────────
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model_path = os.path.join(args.output_dir, f"drowseguard_{args.model}_final.keras")
    model.save(model_path)
    logger.info(f"Model saved → {model_path}")

    # Save training config
    config_path = os.path.join(args.output_dir, f"train_config_{run_id}.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"Config saved → {config_path}")

    # ── Evaluate on test set ───────────────────────────────────────────────
    results = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"Test results: {dict(zip(model.metrics_names, results))}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DrowseGuard Model Training")
    p.add_argument("--model",       choices=["tcn", "bilstm"], default="tcn")
    p.add_argument("--data_dir",    default="./data/sessions")
    p.add_argument("--output_dir",  default="./model")
    p.add_argument("--epochs",      type=int,   default=60)
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--dropout",     type=float, default=0.3)
    p.add_argument("--patience",    type=int,   default=10)
    p.add_argument("--mixed_precision", action="store_true")
    p.add_argument("--synthetic",   action="store_true",
                   help="Use synthetic data (no real CSV needed)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
