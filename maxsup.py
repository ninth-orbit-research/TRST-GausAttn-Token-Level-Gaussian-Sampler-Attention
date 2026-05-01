"""
MaxSup Loss
===========
A label-smoothing alternative that penalises the *top-1 logit* rather than
the ground-truth logit.

Motivation (from the paper)
---------------------------
Standard Label Smoothing (LS) decomposes into:
  (i)  A regularisation term that damps overconfidence when predictions are correct.
  (ii) An *error-amplification term* that reinforces incorrect predictions with
       undue certainty under misclassification, collapsing feature representations
       into tight, undifferentiated clusters.

MaxSup replaces (ii) by penalising the maximum logit z_{ŷ} = max_k z_k
uniformly, regardless of prediction correctness:

  L_MaxSup = L_CE + α * max_k z_k
           = -log p_y + α * max_k z_k

This suppresses overconfidence symmetrically and restores intra-class diversity.

Reference: maxsup2025 (cited in the paper).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxSupLoss(nn.Module):
    """
    MaxSup loss:  L = CE(logits, targets) + α * max_k logits_k

    Args:
        alpha           : Scaling coefficient for the top-1 logit penalty.
                          Recommended: 0.1 (from the paper).
        label_smoothing : Optional label-smoothing ε applied to the CE term.
                          Set to 0.0 to use pure CE as the base.
        reduction       : 'mean' | 'sum' | 'none'.
        ignore_index    : Targets with this value are excluded from the loss.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()

        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction}")

        self.alpha = alpha
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits  : Unnormalised class scores, shape (B, K).
            targets : Ground-truth class indices,  shape (B,).

        Returns:
            Scalar loss (or per-sample tensor when reduction='none').
        """
        # ── Base cross-entropy term ─────────────────────────────────────────
        ce = F.cross_entropy(
            logits,
            targets,
            label_smoothing=self.label_smoothing,
            reduction=self.reduction,
            ignore_index=self.ignore_index,
        )

        # ── Top-1 logit penalty ─────────────────────────────────────────────
        # max_k z_k for each sample in the batch
        top1_logit = logits.max(dim=-1).values                         # (B,)

        # Handle ignore_index mask if needed
        if self.ignore_index >= 0:
            valid = targets != self.ignore_index                       # (B,)
            top1_logit = top1_logit * valid.float()

        if self.reduction == "mean":
            penalty = top1_logit.mean()
        elif self.reduction == "sum":
            penalty = top1_logit.sum()
        else:
            penalty = top1_logit                                       # (B,)

        return ce + self.alpha * penalty

    def extra_repr(self) -> str:
        return (
            f"alpha={self.alpha}, "
            f"label_smoothing={self.label_smoothing}, "
            f"reduction='{self.reduction}'"
        )


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------

def maxsup_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.1,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Functional form of MaxSup loss for one-off use without instantiating a module.

    Args:
        logits          : (B, K) unnormalised class scores.
        targets         : (B,)  ground-truth class indices.
        alpha           : Top-1 logit penalty weight.  Default 0.1.
        label_smoothing : ε for the CE base term.      Default 0.0.
        reduction       : 'mean' | 'sum' | 'none'.

    Returns:
        Scalar (or per-sample) loss value.
    """
    ce = F.cross_entropy(logits, targets, label_smoothing=label_smoothing, reduction=reduction)
    top1 = logits.max(dim=-1).values

    if reduction == "mean":
        penalty = top1.mean()
    elif reduction == "sum":
        penalty = top1.sum()
    else:
        penalty = top1

    return ce + alpha * penalty


# ---------------------------------------------------------------------------
# Comparison helpers (for ablations)
# ---------------------------------------------------------------------------

class LabelSmoothingLoss(nn.Module):
    """Standard label smoothing — kept here for ablation comparisons."""

    def __init__(self, epsilon: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits,
            targets,
            label_smoothing=self.epsilon,
            reduction=self.reduction,
        )
