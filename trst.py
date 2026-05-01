"""
Tiny Recursive Spiking Transformer (TRST)
==========================================
A compact, recurrent architecture that combines:
  - GaussAttn  : Token-level Gaussian Sampler Attention (O(N) per token)
  - LIF neurons : Leaky Integrate-and-Fire spiking dynamics
  - MaxSup loss : Top-1 logit suppression (imported separately)

Architecture pipeline
---------------------
  Omics feature vector (D_in,)
        ↓  Linear Projection
  Hidden representation (C,)
        ↓  [Recurrent GaussAttn + LIF]  × T steps
  Accumulated spikes ∑_t s^(t)  (C,)
        ↓  Linear Readout
  Class logits (K,)

Parameter budget: ~0.5 – 1 M, suitable for edge medical devices.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .gauss_attn import GaussAttn, LIFLayer


class TRST(nn.Module):
    """
    Tiny Recursive Spiking Transformer.

    Args:
        input_dim   : Dimensionality of the raw omics feature vector D_in.
        hidden_dim  : Internal representation width C.  Default 128.
        num_classes : Number of output classes K.
        grid_h      : Height of the GaussAttn spatial memory grid.  Default 6.
        grid_w      : Width  of the GaussAttn spatial memory grid.  Default 6.
        steps       : Number of recurrent time-steps T.             Default 6.
        lif_decay   : LIF membrane decay factor λ.                  Default 0.9.
        lif_thresh  : LIF spike threshold ϑ.                        Default 1.0.
        dropout     : Dropout probability applied after projection.  Default 0.1.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 2,
        grid_h: int = 6,
        grid_w: int = 6,
        steps: int = 6,
        lif_decay: float = 0.9,
        lif_thresh: float = 1.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.steps = steps

        # ── Stage 1 : Linear Projection ─────────────────────────────────────
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Stage 2 : Recurrent dynamics ────────────────────────────────────
        # Shared across time-steps (weight tying keeps the model tiny)
        self.recurrent = nn.Linear(hidden_dim, hidden_dim)
        self.gauss_attn = GaussAttn(hidden_dim, grid_h=grid_h, grid_w=grid_w)
        self.lif = LIFLayer(decay=lif_decay, threshold=lif_thresh)

        # Layer norm applied after each recurrent step for training stability
        self.step_norm = nn.LayerNorm(hidden_dim)

        # ── Stage 3 : Linear Readout ─────────────────────────────────────────
        self.readout = nn.Linear(hidden_dim, num_classes)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        # Projection
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Recurrent layer — smaller init to prevent early saturation
        nn.init.orthogonal_(self.recurrent.weight, gain=0.5)
        nn.init.zeros_(self.recurrent.bias)
        # Readout
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        return_internals: bool = False,
    ):
        """
        Args:
            x               : Raw omics feature batch, shape (B, D_in).
            return_internals: If True, return a dict of intermediate tensors
                              (useful for interpretability / visualisation).

        Returns:
            logits     : Class logits, shape (B, K).
            internals  : Dict (only when return_internals=True) containing:
                           'spike_sum'  – accumulated spikes (B, C)
                           'mus'        – list of per-step mu tensors
                           'sigmas'     – list of per-step sigma tensors
                           'spikes'     – list of per-step spike tensors
        """
        B = x.shape[0]

        # ── Stage 1 : Project ───────────────────────────────────────────────
        h = self.projection(x)                    # (B, C)

        # ── Stage 2 : Recurrent GaussAttn + LIF ────────────────────────────
        membrane = torch.zeros_like(h)            # V(0) = 0
        spike_sum = torch.zeros_like(h)           # ∑_t s^(t)

        # For interpretability logging
        mus, sigmas, spikes_per_step = [], [], []

        for _ in range(self.steps):
            # Recurrent hidden update
            h = self.recurrent(h)                 # (B, C)

            # GaussAttn interaction
            if return_internals:
                z, (mu, sigma) = self.gauss_attn(h, return_params=True)
                mus.append(mu.detach())
                sigmas.append(sigma.detach())
            else:
                z = self.gauss_attn(h)            # (B, C)

            # Layer-norm before feeding into LIF
            z = self.step_norm(z)

            # LIF dynamics
            spike, membrane = self.lif(z, membrane)
            spike_sum = spike_sum + spike

            if return_internals:
                spikes_per_step.append(spike.detach())

        # ── Stage 3 : Readout ───────────────────────────────────────────────
        logits = self.readout(spike_sum)          # (B, K)

        if return_internals:
            internals: Dict = {
                "spike_sum": spike_sum.detach(),
                "mus": mus,
                "sigmas": sigmas,
                "spikes": spikes_per_step,
            }
            return logits, internals

        return logits

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"num_classes={self.num_classes}, steps={self.steps}, "
            f"params≈{self.count_parameters() / 1e6:.2f}M"
        )


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_trst_tiny(input_dim: int, num_classes: int = 2) -> TRST:
    """Default TRST-Tiny as used in the LIHC experiments (≈0.5–1M params)."""
    return TRST(
        input_dim=input_dim,
        hidden_dim=128,
        num_classes=num_classes,
        grid_h=6,
        grid_w=6,
        steps=6,
        lif_decay=0.9,
        lif_thresh=1.0,
        dropout=0.1,
    )


def build_trst_small(input_dim: int, num_classes: int = 2) -> TRST:
    """Slightly larger variant for richer feature sets."""
    return TRST(
        input_dim=input_dim,
        hidden_dim=256,
        num_classes=num_classes,
        grid_h=8,
        grid_w=8,
        steps=8,
        lif_decay=0.9,
        lif_thresh=1.0,
        dropout=0.15,
    )
