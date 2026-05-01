"""
Evaluation Utilities
====================
Functions for evaluating TRST on held-out test sets, computing ROC curves,
confusion matrices, and generating interpretability visualisations of the
GaussAttn spatial focus.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")                     # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
    return_internals: bool = False,
) -> Dict:
    """
    Run inference on a DataLoader and collect predictions and probabilities.

    Args:
        model            : Trained TRST model (or compatible nn.Module).
        loader           : DataLoader yielding (features, labels) batches.
        device           : Inference device.  Defaults to CPU.
        return_internals : If True, collect GaussAttn (mu, sigma) tensors
                           for spatial focus visualisation.

    Returns:
        Dict containing:
          'labels'   – ground-truth class indices (N,)
          'preds'    – predicted class indices (N,)
          'probs'    – softmax probabilities (N, K)
          'logits'   – raw logits (N, K)
          'auc'      – scalar AUC (macro-OvR for K>2)
          'report'   – sklearn classification_report string
          'internals'– list of dicts (only when return_internals=True)
    """
    if device is None:
        device = torch.device("cpu")
    model.eval()
    model.to(device)

    all_logits, all_labels = [], []
    all_internals = []

    for X, y in loader:
        X, y = X.to(device), y.to(device)

        if return_internals:
            logits, internals = model(X, return_internals=True)
            all_internals.append(internals)
        else:
            logits = model(X)

        all_logits.append(logits.cpu())
        all_labels.append(y.cpu())

    logits_all = torch.cat(all_logits, dim=0)           # (N, K)
    labels_all = torch.cat(all_labels, dim=0)           # (N,)
    probs_all = torch.softmax(logits_all, dim=-1)       # (N, K)
    preds_all = logits_all.argmax(dim=-1)               # (N,)

    labels_np = labels_all.numpy()
    preds_np = preds_all.numpy()
    probs_np = probs_all.numpy()
    num_classes = logits_all.shape[1]

    try:
        if num_classes == 2:
            auc = roc_auc_score(labels_np, probs_np[:, 1])
        else:
            auc = roc_auc_score(labels_np, probs_np, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.0

    report = classification_report(labels_np, preds_np, zero_division=0)

    result = {
        "labels": labels_np,
        "preds": preds_np,
        "probs": probs_np,
        "logits": logits_all.numpy(),
        "auc": auc,
        "report": report,
    }
    if return_internals:
        result["internals"] = all_internals

    return result


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_roc_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "ROC Curve",
) -> plt.Figure:
    """
    Plot binary ROC curve with AUC annotation.

    Args:
        labels    : Ground-truth labels (N,).
        probs     : Positive-class probabilities (N,).
        save_path : If given, save figure to this path.
        title     : Figure title.

    Returns:
        matplotlib Figure.
    """
    fpr, tpr, _ = roc_curve(labels, probs)
    auc_val = roc_auc_score(labels, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#2563EB", label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """
    Plot a normalised confusion matrix heatmap.

    Args:
        labels      : Ground-truth labels.
        preds       : Predicted labels.
        class_names : Optional list of class name strings.
        save_path   : If given, save figure to this path.
        title       : Figure title.

    Returns:
        matplotlib Figure.
    """
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=14)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot train / val loss and AUC curves over epochs.

    Args:
        history   : Dict from Trainer.history.
        save_path : If given, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(history["train_loss"], label="Train", color="#2563EB")
    axes[0].plot(history["val_loss"], label="Val", color="#DC2626")
    axes[0].set_title("Loss", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # AUC
    axes[1].plot(history["train_auc"], label="Train", color="#2563EB")
    axes[1].plot(history["val_auc"], label="Val", color="#DC2626")
    axes[1].set_title("AUC", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.suptitle("Training Curves", fontsize=15)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_gaussian_focus(
    mus: List[torch.Tensor],
    sigmas: List[torch.Tensor],
    save_path: Optional[str] = None,
    sample_idx: int = 0,
) -> plt.Figure:
    """
    Visualise the GaussAttn spatial focus (μ, σ) across recurrent time-steps
    for a single sample.

    Args:
        mus       : List of (B, 2) mu tensors, one per time-step.
        sigmas    : List of (B, 2) sigma tensors, one per time-step.
        save_path : If given, save figure to this path.
        sample_idx: Which sample in the batch to visualise.

    Returns:
        matplotlib Figure.
    """
    T = len(mus)
    fig, axes = plt.subplots(1, T, figsize=(3 * T, 3))

    if T == 1:
        axes = [axes]

    for t, (mu, sigma, ax) in enumerate(zip(mus, sigmas, axes)):
        mu_t = mu[sample_idx].numpy()       # (2,)
        sigma_t = sigma[sample_idx].numpy() # (2,)

        # Draw ellipse representing 1-sigma contour
        theta = np.linspace(0, 2 * np.pi, 200)
        ex = mu_t[0] + sigma_t[0] * np.cos(theta)
        ey = mu_t[1] + sigma_t[1] * np.sin(theta)

        ax.fill(ex, ey, alpha=0.3, color="#2563EB")
        ax.plot(ex, ey, color="#1E40AF", lw=1.5)
        ax.scatter(*mu_t, color="#DC2626", zorder=5, s=40)

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.set_title(f"Step {t+1}", fontsize=11)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.axvline(0, color="gray", lw=0.5, ls="--")

    fig.suptitle(f"GaussAttn Spatial Focus — Sample {sample_idx}", fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
