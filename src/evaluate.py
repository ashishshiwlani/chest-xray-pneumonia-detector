"""
Evaluation plots for the pneumonia detection model.

Generates and saves:
  1. ROC curve with AUC annotation
  2. Precision-recall curve with Average Precision annotation
  3. Training history curves (loss, AUC, F1 over epochs)

All plots are saved as PNG files to models/evaluation_plots/.
They are also returned as matplotlib Figure objects so the
Streamlit app can display them inline without reading from disk.

Why these plots matter in interviews:
  - ROC curve shows model behaviour across ALL thresholds, not just 0.5
  - PR curve is more informative than ROC for imbalanced datasets
    (chest X-ray datasets have more PNEUMONIA than NORMAL, ~3:1)
  - Training curves show you understand overfitting / generalisation
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe in Streamlit
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the Receiver Operating Characteristic (ROC) curve.

    Args:
        y_true:    Ground-truth binary labels (0=NORMAL, 1=PNEUMONIA).
        y_prob:    Predicted probabilities for the PNEUMONIA class.
        save_path: Optional path to save the PNG. If None, not saved.

    Returns:
        matplotlib Figure object.

    Example:
        >>> fig = plot_roc_curve(y_test, probs_pneumonia, "models/evaluation_plots/roc.png")
        >>> fig.savefig("roc.png", dpi=150)
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))

    # ROC curve
    ax.plot(
        fpr, tpr,
        color="#e74c3c",
        linewidth=2.5,
        label=f"ROC curve (AUC = {roc_auc:.4f})",
    )

    # Random classifier reference line
    ax.plot([0, 1], [0, 1], color="#aaa", linestyle="--", linewidth=1.5, label="Random (AUC = 0.50)")

    # Clinical operating point at threshold=0.5
    # (the point on the curve corresponding to the default threshold)
    idx_default = np.argmin(np.abs(fpr - 0.1))   # ~10% FPR operating point
    ax.scatter(
        fpr[idx_default], tpr[idx_default],
        s=80, color="#c0392b", zorder=5,
        label=f"Operating point (FPR={fpr[idx_default]:.2f}, TPR={tpr[idx_default]:.2f})",
    )

    ax.set_xlabel("False Positive Rate (1 – Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("ROC Curve — Pneumonia Detection", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Precision-recall curve
# ---------------------------------------------------------------------------

def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the Precision-Recall curve.

    PR curves are more informative than ROC curves when the dataset is
    imbalanced (here: ~3:1 PNEUMONIA:NORMAL).  A random classifier on a
    3:1 dataset has AP ≈ 0.75 on the PR curve, NOT 0.5 as on ROC.

    Args:
        y_true:    Ground-truth binary labels.
        y_prob:    Predicted probabilities for PNEUMONIA class.
        save_path: Optional path to save PNG.

    Returns:
        matplotlib Figure object.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    # Baseline: fraction of positives (random classifier AP)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        recall, precision,
        color="#3498db",
        linewidth=2.5,
        label=f"PR curve (AP = {ap:.4f})",
    )
    ax.axhline(
        y=baseline,
        color="#aaa",
        linestyle="--",
        linewidth=1.5,
        label=f"Random baseline (AP ≈ {baseline:.2f})",
    )

    ax.set_xlabel("Recall (Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision (PPV)", fontsize=11)
    ax.set_title("Precision-Recall Curve — Pneumonia Detection", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Training history curves
# ---------------------------------------------------------------------------

def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot training curves: loss, AUC-ROC, and F1 over epochs.

    Args:
        history:   Dict with keys 'train_loss', 'val_loss', 'val_auc_roc',
                   'val_f1', etc. (as saved by train.py to training_history.json).
        save_path: Optional path to save PNG.

    Returns:
        matplotlib Figure object.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # --- Loss ---
    axes[0].plot(epochs, history["train_loss"], label="Train loss", color="#e74c3c", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val loss",   color="#3498db", linewidth=2)
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # --- AUC-ROC ---
    axes[1].plot(epochs, history["val_auc_roc"], color="#2ecc71", linewidth=2)
    axes[1].set_title("Validation AUC-ROC", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_ylim([0.5, 1.0])
    axes[1].grid(alpha=0.3)

    # --- F1 ---
    axes[2].plot(epochs, history["val_f1"], color="#9b59b6", linewidth=2)
    axes[2].set_title("Validation F1 Score", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("F1")
    axes[2].set_ylim([0.5, 1.0])
    axes[2].grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Convenience: run all plots and save
# ---------------------------------------------------------------------------

def save_evaluation_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    history: Optional[dict] = None,
    output_dir: str = "models/evaluation_plots",
) -> dict:
    """
    Generate and save all evaluation plots.

    Call this at the end of train.py after collecting test-set predictions.

    Args:
        y_true:     Test-set ground-truth labels.
        y_prob:     Test-set PNEUMONIA probabilities.
        history:    Training history dict (optional; from training_history.json).
        output_dir: Directory to save PNGs.

    Returns:
        Dict mapping plot name → file path.

    Example:
        >>> plot_paths = save_evaluation_plots(y_test, probs, history)
        >>> print(plot_paths)
        {'roc': 'models/evaluation_plots/roc_curve.png', ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    fig_roc = plot_roc_curve(y_true, y_prob,
                              save_path=f"{output_dir}/roc_curve.png")
    plt.close(fig_roc)
    paths["roc"] = f"{output_dir}/roc_curve.png"

    fig_pr = plot_precision_recall_curve(y_true, y_prob,
                                          save_path=f"{output_dir}/pr_curve.png")
    plt.close(fig_pr)
    paths["pr"] = f"{output_dir}/pr_curve.png"

    if history:
        fig_hist = plot_training_history(history,
                                          save_path=f"{output_dir}/training_history.png")
        plt.close(fig_hist)
        paths["history"] = f"{output_dir}/training_history.png"

    print(f"✓ Evaluation plots saved to {output_dir}/")
    return paths
