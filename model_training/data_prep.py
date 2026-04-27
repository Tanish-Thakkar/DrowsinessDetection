"""
data_prep.py — Training Pipeline: Dataset Preprocessing
Converts raw driver session CSVs (or Firebase exports) into
normalised (X, y) numpy arrays ready for model training.

Expected input CSV columns:
    timestamp, ear, mar, pitch, yaw, blink_rate, perclos,
    eye_closure_ms, mar_delta, label_drowsy, label_eye_closed, label_yawning

Output:
    X: (N_sequences, SEQUENCE_LENGTH, FEATURE_DIM) float32
    y: (N_sequences, 3) float32  — [drowsy_score, eye_close_prob, yawn_prob]
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import logging

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "ear", "mar", "pitch", "yaw",
    "blink_rate", "perclos", "eye_closure_ms", "mar_delta",
]
LABEL_COLS = ["label_drowsy", "label_eye_closed", "label_yawning"]

SEQUENCE_LENGTH = 30
STRIDE          = 5          # Sliding window step (frames)
RANDOM_SEED     = 42


# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: str) -> pd.DataFrame:
    """Load a session CSV, parse timestamps, sort by time."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill then back-fill missing feature values."""
    df[FEATURE_COLS] = df[FEATURE_COLS].ffill().bfill()
    # Clamp EAR/MAR to valid range
    df["ear"]     = df["ear"].clip(0.0, 0.5)
    df["mar"]     = df["mar"].clip(0.0, 1.0)
    df["perclos"] = df["perclos"].clip(0.0, 1.0)
    return df


def sliding_window(
    features: np.ndarray,
    labels: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH,
    stride: int  = STRIDE,
):
    """
    Slice (N, feature_dim) arrays into overlapping windows.
    Returns X (M, seq_len, feat), y (M, 3).
    Label for each window = mean of labels in the window.
    """
    X, y = [], []
    for start in range(0, len(features) - seq_len + 1, stride):
        end = start + seq_len
        X.append(features[start:end])
        y.append(labels[start:end].mean(axis=0))   # soft label
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def oversample_minority(X: np.ndarray, y: np.ndarray, threshold: float = 0.5):
    """
    Simple oversampling: duplicate windows where drowsy label > threshold.
    Addresses class imbalance (most frames are 'alert').
    """
    drowsy_mask = y[:, 0] > threshold
    n_normal    = (~drowsy_mask).sum()
    n_drowsy    = drowsy_mask.sum()

    if n_drowsy == 0 or n_drowsy >= n_normal:
        return X, y

    ratio   = n_normal // n_drowsy
    X_extra = np.tile(X[drowsy_mask], (ratio - 1, 1, 1))
    y_extra = np.tile(y[drowsy_mask], (ratio - 1, 1))

    X_bal = np.concatenate([X, X_extra], axis=0)
    y_bal = np.concatenate([y, y_extra], axis=0)

    # Shuffle
    perm  = np.random.default_rng(RANDOM_SEED).permutation(len(X_bal))
    return X_bal[perm], y_bal[perm]


def build_dataset(
    data_dir: str,
    scaler_save_path: str = "model/scaler.pkl",
    fit_scaler: bool = True,
    test_size: float = 0.15,
    val_size: float  = 0.15,
):
    """
    Full pipeline: load CSVs → impute → window → scale → split.

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler
    """
    csv_files = list(Path(data_dir).glob("**/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    all_X, all_y = [], []

    for csv_path in csv_files:
        try:
            df = load_csv(str(csv_path))
            df = impute(df)
            feat = df[FEATURE_COLS].values.astype(np.float32)
            lbl  = df[LABEL_COLS].values.astype(np.float32)
            Xi, yi = sliding_window(feat, lbl)
            all_X.append(Xi)
            all_y.append(yi)
        except Exception as e:
            logger.warning(f"Skipping {csv_path}: {e}")

    X = np.concatenate(all_X, axis=0)   # (N, seq_len, feat_dim)
    y = np.concatenate(all_y, axis=0)   # (N, 3)
    logger.info(f"Total windows: {len(X)} | shape: {X.shape}")

    # Feature-wise standard scaling (fit on train split only)
    N, S, F = X.shape
    X_flat  = X.reshape(-1, F)

    scaler = StandardScaler()
    if fit_scaler:
        X_flat = scaler.fit_transform(X_flat)
        Path(scaler_save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_save_path)
        logger.info(f"Scaler saved → {scaler_save_path}")
    else:
        scaler = joblib.load(scaler_save_path)
        X_flat = scaler.transform(X_flat)

    X = X_flat.reshape(N, S, F).astype(np.float32)

    # Oversample drowsy windows
    X, y = oversample_minority(X, y)

    # Train / val / test split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED
    )
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio, random_state=RANDOM_SEED
    )

    logger.info(
        f"Split: train={len(X_train)} val={len(X_val)} test={len(X_test)}"
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler


# ─── Synthetic data for smoke-testing ─────────────────────────────────────────

def make_synthetic_dataset(
    n_sessions: int = 10,
    frames_per_session: int = 1800,   # 60s @ 30 FPS
    seed: int = RANDOM_SEED,
):
    """
    Generate synthetic feature data for development/testing.
    Simulates alternating alert and drowsy episodes.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        for f in range(frames_per_session):
            # Fatigue wave
            t = f / frames_per_session
            fatigue = 0.5 + 0.4 * np.sin(2 * np.pi * t)

            ear        = max(0.12, rng.normal(0.30 - fatigue * 0.12, 0.02))
            mar        = max(0.04, rng.normal(0.12, 0.03))
            pitch      = rng.normal(fatigue * 12, 5)
            yaw        = rng.normal(0, 5 + fatigue * 5)
            blink_rate = rng.normal(15 + fatigue * 10, 3)
            perclos    = np.clip(fatigue * 0.6 + rng.normal(0, 0.05), 0, 1)
            eye_cls_ms = max(80, rng.normal(150 + fatigue * 400, 40))
            mar_delta  = rng.normal(0, 0.01)

            lbl_drowsy     = float(fatigue > 0.65)
            lbl_eye_closed = float(ear < 0.21)
            lbl_yawning    = float(mar > 0.50)

            rows.append([
                ear, mar, pitch, yaw, blink_rate, perclos,
                eye_cls_ms, mar_delta,
                lbl_drowsy, lbl_eye_closed, lbl_yawning,
            ])

    cols = FEATURE_COLS + LABEL_COLS
    df   = pd.DataFrame(rows, columns=cols)
    df.insert(0, "timestamp", pd.date_range("2025-01-01", periods=len(df), freq="33ms"))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = make_synthetic_dataset(n_sessions=5)
    print(df.head())
    print(f"Synthetic dataset: {len(df)} rows")
    X, y = sliding_window(df[FEATURE_COLS].values, df[LABEL_COLS].values)
    print(f"Windows: X={X.shape}, y={y.shape}")
