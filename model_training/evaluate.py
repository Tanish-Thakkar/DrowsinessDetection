"""
evaluate.py — Training Pipeline: Model Evaluation
Generates classification report, confusion matrix, ROC curves,
and per-feature importance analysis.

Usage:
    python evaluate.py --model_path ./model/drowseguard_tcn_final.keras
                       --data_dir ./data/sessions
"""

import argparse
import logging
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
import tensorflow as tf

from data_prep import build_dataset, make_synthetic_dataset, sliding_window, FEATURE_COLS, LABEL_COLS
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("drowseguard.evaluate")

TASK_NAMES = ["Drowsiness", "Eye Closure", "Yawning"]
THRESHOLD  = 0.50   # Binary classification threshold


# ─────────────────────────────────────────────────────────────────────────────

def load_test_data(args):
    if args.synthetic:
        df   = make_synthetic_dataset(n_sessions=10)
        feat = df[FEATURE_COLS].values.astype(np.float32)
        lbl  = df[LABEL_COLS].values.astype(np.float32)
        X, y = sliding_window(feat, lbl)
        scaler = StandardScaler()
        N, S, F = X.shape
        X = scaler.fit_transform(X.reshape(-1, F)).reshape(N, S, F).astype(np.float32)
        return X, y
    else:
        _, _, (X_test, y_test), _ = build_dataset(data_dir=args.data_dir)
        return X_test, y_test


def evaluate(args: argparse.Namespace) -> None:
    # Load model + data
    logger.info(f"Loading model: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path, compile=False)

    X_test, y_test = load_test_data(args)
    logger.info(f"Test set: {X_test.shape}")

    y_pred_prob = model.predict(X_test, batch_size=128, verbose=0)
    y_pred_bin  = (y_pred_prob >= THRESHOLD).astype(int)
    y_true_bin  = (y_test >= THRESHOLD).astype(int)

    # ── Per-task metrics ──────────────────────────────────────────────────
    metrics = {}
    for i, task in enumerate(TASK_NAMES):
        auc = roc_auc_score(y_true_bin[:, i], y_pred_prob[:, i])
        ap  = average_precision_score(y_true_bin[:, i], y_pred_prob[:, i])
        rpt = classification_report(
            y_true_bin[:, i], y_pred_bin[:, i],
            target_names=["Alert", task],
            output_dict=True,
        )
        metrics[task] = {"AUC-ROC": auc, "AP": ap, "report": rpt}
        logger.info(
            f"\n{'='*50}\n{task} — AUC={auc:.4f} | AP={ap:.4f}\n"
            + classification_report(
                y_true_bin[:, i], y_pred_bin[:, i],
                target_names=["Alert", task],
            )
        )

    # ── Save metrics JSON ─────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_safe = {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                        for kk, vv in v.items() if kk != "report"}
                    for k, v in metrics.items()}
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics_safe, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────────
    _plot_roc_curves(y_true_bin, y_pred_prob, out_dir)
    _plot_confusion_matrices(y_true_bin, y_pred_bin, out_dir)
    _plot_score_distribution(y_pred_prob, y_true_bin, out_dir)
    logger.info(f"Evaluation plots saved → {out_dir}")


# ─── Plotting helpers ──────────────────────────────────────────────────────────

def _plot_roc_curves(y_true, y_pred, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#6366f1", "#22c55e", "#f59e0b"]
    for i, (task, color) in enumerate(zip(TASK_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
        auc = roc_auc_score(y_true[:, i], y_pred[:, i])
        ax.plot(fpr, tpr, label=f"{task} (AUC={auc:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves — Multi-task Outputs")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(y_true, y_pred, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, (ax, task) in enumerate(zip(axes, TASK_NAMES)):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        im = ax.imshow(cm, cmap="Blues")
        ax.set(title=task, xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Alert", task[:4]], yticklabels=["Alert", task[:4]])
        for (r, c), val in np.ndenumerate(cm):
            ax.text(c, r, str(val), ha="center", va="center",
                    color="white" if val > cm.max() / 2 else "black")
        plt.colorbar(im, ax=ax)
    fig.suptitle("Confusion Matrices")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def _plot_score_distribution(y_pred, y_true, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = [["#6366f1", "#ef4444"], ["#22c55e", "#f59e0b"], ["#38bdf8", "#f472b6"]]
    for i, (ax, task) in enumerate(zip(axes, TASK_NAMES)):
        for cls, (label, c) in enumerate(zip(["Alert", task], colors[i])):
            mask = y_true[:, i] == cls
            ax.hist(y_pred[mask, i], bins=40, alpha=0.6, color=c, label=label)
        ax.axvline(THRESHOLD, color="white", lw=1, ls="--", label="Threshold")
        ax.set(xlabel="Predicted probability", title=task)
        ax.legend(fontsize=8)
    fig.suptitle("Predicted Score Distributions")
    fig.tight_layout()
    fig.savefig(out_dir / "score_distributions.png", dpi=150)
    plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate DrowseGuard model")
    p.add_argument("--model_path",  required=True)
    p.add_argument("--data_dir",    default="./data/sessions")
    p.add_argument("--output_dir",  default="./eval_results")
    p.add_argument("--synthetic",   action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
