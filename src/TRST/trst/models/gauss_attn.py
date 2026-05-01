"""
GaussAttn: Token-Level Gaussian Sampler Attention
==================================================
Each token predicts a 2-D Gaussian distribution over a learnable spatial
memory grid. Attention weights are computed as Gaussian densities rather
than dot-product similarities, giving O(N) per-token complexity and direct
geometric interpretability (where + how broadly each token focuses).

Reference:
  GaussAttn – unpublished internal research (Section 2.1 of the paper).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Surrogate gradient for the Heaviside spike function
# ---------------------------------------------------------------------------

class SurrogateSpike(torch.autograd.Function):
    """
    Forward  : Heaviside step  s = 1[V >= threshold]
    Backward : sigmoid surrogate  ds/dV ≈ sigmoid(slope * (V - threshold))

    The surrogate replaces the zero / undefined gradient of the step function,
    enabling standard back-propagation through the spiking dynamics.
    """

    slope: float = 5.0

    @staticmethod
    def forward(ctx, membrane: torch.Tensor, threshold: float) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(membrane)
        ctx.threshold = threshold
        return (membrane >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (membrane,) = ctx.saved_tensors
        threshold = ctx.threshold
        # Sigmoid surrogate evaluated at (V - threshold)
        sg = torch.sigmoid(SurrogateSpike.slope * (membrane - threshold))
        return grad_output * sg * (1.0 - sg) * SurrogateSpike.slope, None


def surrogate_spike(membrane: torch.Tensor, threshold: float = 1.0) -> torch.Tensor:
    """Convenience wrapper around SurrogateSpike."""
    return SurrogateSpike.apply(membrane, threshold)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# LIF neuron layer
# ---------------------------------------------------------------------------

class LIFLayer(nn.Module):
    """
    Leaky Integrate-and-Fire (LIF) neuron layer.

    Dynamics (per time-step t):
      V(t) = decay * V(t-1) + z(t)          # integrate
      s(t) = Θ(V(t) - threshold)            # spike
      V(t) ← V(t) * (1 - s(t))             # reset

    where Θ is the Heaviside step (approximated with SurrogateSpike during
    back-propagation).

    Args:
        decay     : Membrane leak factor λ ∈ (0, 1).  Default 0.9.
        threshold : Spike threshold ϑ.                Default 1.0.
    """

    def __init__(self, decay: float = 0.9, threshold: float = 1.0) -> None:
        super().__init__()
        self.decay = decay
        self.threshold = threshold

    def forward(
        self,
        z: torch.Tensor,
        membrane: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z        : Input current, shape (B, C).
            membrane : Previous membrane potential V(t-1), shape (B, C).

        Returns:
            spike    : Binary spike tensor (via surrogate), shape (B, C).
            membrane : Updated membrane potential after reset, shape (B, C).
        """
        membrane = self.decay * membrane + z
        spike = surrogate_spike(membrane, self.threshold)
        membrane = membrane * (1.0 - spike)
        # Safety guard: prevent NaN / Inf from accumulating over many steps
        membrane = torch.nan_to_num(membrane, nan=0.0, posinf=1.0, neginf=-1.0)
        return spike, membrane

    def extra_repr(self) -> str:
        return f"decay={self.decay}, threshold={self.threshold}"


# ---------------------------------------------------------------------------
# GaussAttn core
# ---------------------------------------------------------------------------

class GaussAttn(nn.Module):
    """
    Token-Level Gaussian Sampler Attention.

    For each token x ∈ R^C the module:
      1. Predicts a 2-D Gaussian (μ, σ) over a learnable spatial memory grid G.
      2. Deforms a base sampling grid using (μ, σ).
      3. Extracts spatial features from G via bilinear grid_sample.
      4. Computes a gated interaction: z = tanh(mean_pool(region) ⊙ x).

    Complexity: O(N_g * C) per token, independent of batch or sequence size.

    Args:
        hidden_dim : Token feature dimension C.
        grid_h     : Height of the spatial memory grid H_g.  Default 6.
        grid_w     : Width  of the spatial memory grid W_g.  Default 6.
    """

    def __init__(
        self,
        hidden_dim: int,
        grid_h: int = 6,
        grid_w: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.grid_h = grid_h
        self.grid_w = grid_w

        # Learnable spatial memory grid: (1, C, H_g, W_g)
        self.memory_grid = nn.Parameter(
            torch.randn(1, hidden_dim, grid_h, grid_w) * 0.05
        )

        # Gaussian parameter heads — lightweight (hidden_dim → 2)
        self.mu_head = nn.Linear(hidden_dim, 2)
        self.log_sigma_head = nn.Linear(hidden_dim, 2)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.mu_head.weight, gain=0.5)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.xavier_uniform_(self.log_sigma_head.weight, gain=0.5)
        nn.init.zeros_(self.log_sigma_head.bias)

    # ------------------------------------------------------------------
    # Gaussian parameter prediction
    # ------------------------------------------------------------------

    def predict_gaussian(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict per-token Gaussian parameters.

        Args:
            x : Token tensor, shape (B, C).

        Returns:
            mu    : Mean ∈ [-1, 1]^2,      shape (B, 2).
            sigma : Std-dev ∈ [0.01, 1.0]^2, shape (B, 2).
        """
        mu = torch.tanh(self.mu_head(x))                       # ∈ [-1, 1]
        sigma = torch.exp(self.log_sigma_head(x)).clamp(0.01, 1.0)
        return mu, sigma

    # ------------------------------------------------------------------
    # Deformed sampling grid
    # ------------------------------------------------------------------

    def build_sampling_grid(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Construct per-sample deformed grid coordinates.

        Base grid points p̄_k ∈ [-1, 1]^2 are scaled and shifted:
          s_k = p̄_k * σ + μ

        Args:
            mu    : (B, 2)
            sigma : (B, 2)

        Returns:
            grid : (B, H_g, W_g, 2) — coordinates for F.grid_sample.
        """
        coords = torch.linspace(-1, 1, self.grid_h, device=mu.device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")          # (H, W)
        base = torch.stack([xx, yy], dim=-1)                            # (H, W, 2)
        base = base.unsqueeze(0)                                        # (1, H, W, 2)

        # Broadcast mu / sigma: (B, 1, 1, 2)
        mu_b = mu.view(-1, 1, 1, 2)
        sigma_b = sigma.view(-1, 1, 1, 2)

        grid = base * sigma_b + mu_b                                    # (B, H, W, 2)
        grid = torch.clamp(grid, -1.0, 1.0)                            # safety clamp
        return grid

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        return_params: bool = False,
    ):
        """
        Args:
            x             : Token batch, shape (B, C).
            return_params : If True, also return (mu, sigma) for visualisation.

        Returns:
            z          : Gated interaction vector, shape (B, C).
            (mu,sigma) : Only returned when return_params=True.
        """
        B = x.shape[0]

        # 1. Predict Gaussian parameters
        mu, sigma = self.predict_gaussian(x)

        # 2. Build deformed sampling grid
        sample_grid = self.build_sampling_grid(mu, sigma)              # (B, H, W, 2)

        # 3. Expand memory grid to batch size
        grid = self.memory_grid.expand(B, -1, -1, -1)                 # (B, C, H, W)

        # 4. Bilinear grid sampling
        region = F.grid_sample(
            grid,
            sample_grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",   # prevents NaN at grid boundaries
        )                                                               # (B, C, H, W)

        # 5. Spatial average pooling
        region_vec = region.mean(dim=[2, 3])                           # (B, C)

        # 6. Gated interaction (core of GaussAttn)
        z = torch.tanh(region_vec * x)                                 # (B, C)

        if return_params:
            return z, (mu, sigma)
        return z

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, "
            f"grid=({self.grid_h}×{self.grid_w})"
        )
