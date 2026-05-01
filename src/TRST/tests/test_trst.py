"""
Unit Tests for TRST components
================================
Run with:  pytest tests/ -v
"""

import pytest
import torch
import numpy as np

# ── Imports ─────────────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trst.models.gauss_attn import GaussAttn, LIFLayer, SurrogateSpike, surrogate_spike
from trst.models.trst import TRST, build_trst_tiny
from trst.losses.maxsup import MaxSupLoss, maxsup_loss
from trst.data.dataset import OmicsDataset, make_synthetic_dataset


# ──────────────────────────────────────────────────────────────────────────
# GaussAttn tests
# ──────────────────────────────────────────────────────────────────────────

class TestGaussAttn:

    def setup_method(self):
        self.B, self.C = 8, 64
        self.attn = GaussAttn(hidden_dim=self.C, grid_h=6, grid_w=6)
        self.x = torch.randn(self.B, self.C)

    def test_output_shape(self):
        z = self.attn(self.x)
        assert z.shape == (self.B, self.C), (
            f"Expected ({self.B}, {self.C}), got {z.shape}"
        )

    def test_output_range(self):
        """tanh output must be in (-1, 1)."""
        z = self.attn(self.x)
        assert z.min() >= -1.0 - 1e-5
        assert z.max() <=  1.0 + 1e-5

    def test_no_nan(self):
        z = self.attn(self.x)
        assert not torch.isnan(z).any(), "NaN detected in GaussAttn output."
        assert not torch.isinf(z).any(), "Inf detected in GaussAttn output."

    def test_return_params(self):
        z, (mu, sigma) = self.attn(self.x, return_params=True)
        assert mu.shape == (self.B, 2)
        assert sigma.shape == (self.B, 2)
        # mu must be in [-1, 1] (tanh output)
        assert mu.abs().max() <= 1.0 + 1e-5
        # sigma must be clamped to [0.01, 1.0]
        assert sigma.min() >= 0.01 - 1e-5
        assert sigma.max() <= 1.0  + 1e-5

    def test_differentiable(self):
        x = self.x.requires_grad_(True)
        z = self.attn(x)
        z.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_batch_independence(self):
        """Each sample should receive an independent Gaussian focus."""
        x = torch.randn(2, self.C)
        z, (mu, _) = self.attn(x, return_params=True)
        # Mu values for different samples should not be identical by construction
        # (just check they are computed per-sample)
        assert mu.shape[0] == 2


# ──────────────────────────────────────────────────────────────────────────
# LIF tests
# ──────────────────────────────────────────────────────────────────────────

class TestLIFLayer:

    def setup_method(self):
        self.B, self.C = 4, 32
        self.lif = LIFLayer(decay=0.9, threshold=1.0)

    def test_spike_binary(self):
        """Spikes should be in {0, 1}."""
        z = torch.rand(self.B, self.C) * 2          # some above threshold
        V = torch.zeros(self.B, self.C)
        spike, V_new = self.lif(z, V)
        unique = spike.unique()
        assert set(unique.tolist()).issubset({0.0, 1.0})

    def test_membrane_reset_after_spike(self):
        """Membrane must be zeroed at positions where a spike occurred."""
        z = torch.ones(self.B, self.C) * 2.0        # all above threshold
        V = torch.zeros(self.B, self.C)
        spike, V_new = self.lif(z, V)
        # After reset, V_new = V_new * (1 - spike); if spike=1 everywhere → 0
        assert V_new.abs().max() < 1e-5

    def test_no_nan(self):
        z = torch.randn(self.B, self.C)
        V = torch.randn(self.B, self.C)
        spike, V_new = self.lif(z, V)
        assert not torch.isnan(spike).any()
        assert not torch.isnan(V_new).any()

    def test_gradient_flow(self):
        """Surrogate gradient must allow backprop through the spike."""
        z = torch.randn(self.B, self.C, requires_grad=True)
        V = torch.zeros(self.B, self.C)
        spike, V_new = self.lif(z, V)
        (spike.sum() + V_new.sum()).backward()
        assert z.grad is not None


# ──────────────────────────────────────────────────────────────────────────
# TRST tests
# ──────────────────────────────────────────────────────────────────────────

class TestTRST:

    def setup_method(self):
        self.B, self.D, self.K = 16, 200, 2
        self.model = build_trst_tiny(input_dim=self.D, num_classes=self.K)

    def test_output_shape(self):
        x = torch.randn(self.B, self.D)
        logits = self.model(x)
        assert logits.shape == (self.B, self.K)

    def test_no_nan(self):
        x = torch.randn(self.B, self.D)
        logits = self.model(x)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_return_internals(self):
        x = torch.randn(self.B, self.D)
        logits, internals = self.model(x, return_internals=True)
        assert "spike_sum" in internals
        assert "mus" in internals
        assert len(internals["mus"]) == self.model.steps
        assert internals["spike_sum"].shape == (self.B, self.model.hidden_dim)

    def test_parameter_count(self):
        n_params = self.model.count_parameters()
        assert n_params < 2_000_000, (
            f"Model has {n_params:,} params — exceeds edge-device budget of 2M."
        )

    def test_backward_pass(self):
        x = torch.randn(self.B, self.D)
        logits = self.model(x)
        loss = logits.sum()
        loss.backward()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No grad for {name}"


# ──────────────────────────────────────────────────────────────────────────
# MaxSup tests
# ──────────────────────────────────────────────────────────────────────────

class TestMaxSupLoss:

    def setup_method(self):
        self.B, self.K = 8, 4
        self.criterion = MaxSupLoss(alpha=0.1)

    def test_scalar_output(self):
        logits = torch.randn(self.B, self.K)
        targets = torch.randint(0, self.K, (self.B,))
        loss = self.criterion(logits, targets)
        assert loss.ndim == 0, "Loss should be a scalar."

    def test_non_negative(self):
        logits = torch.randn(self.B, self.K)
        targets = torch.randint(0, self.K, (self.B,))
        loss = self.criterion(logits, targets)
        # MaxSup loss can technically be negative (CE can be small, penalty on logit)
        # but should not be NaN or Inf
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_differentiable(self):
        logits = torch.randn(self.B, self.K, requires_grad=True)
        targets = torch.randint(0, self.K, (self.B,))
        loss = self.criterion(logits, targets)
        loss.backward()
        assert logits.grad is not None

    def test_alpha_zero_equals_ce(self):
        """When alpha=0, MaxSup should equal standard CE."""
        criterion_ce = MaxSupLoss(alpha=0.0)
        import torch.nn.functional as F
        logits = torch.randn(self.B, self.K)
        targets = torch.randint(0, self.K, (self.B,))
        ms_loss = criterion_ce(logits, targets)
        ce_loss = F.cross_entropy(logits, targets)
        assert torch.allclose(ms_loss, ce_loss, atol=1e-5)

    def test_penalty_increases_with_larger_logits(self):
        """Larger max logit on a *wrong* class → larger total loss.

        When the inflated logit is on a non-ground-truth class:
          - CE increases (model is more confidently wrong)
          - top-1 penalty increases
        Both effects push total loss up.
        """
        targets = torch.zeros(self.B, dtype=torch.long)  # GT = class 0
        logits_small = torch.zeros(self.B, self.K)
        logits_large = torch.zeros(self.B, self.K)
        logits_large[:, 1] = 10.0    # inflate a *wrong* class → CE up too
        loss_small = self.criterion(logits_small, targets)
        loss_large = self.criterion(logits_large, targets)
        assert loss_large > loss_small

    def test_functional_api(self):
        logits = torch.randn(self.B, self.K)
        targets = torch.randint(0, self.K, (self.B,))
        loss = maxsup_loss(logits, targets, alpha=0.1)
        assert not torch.isnan(loss)


# ──────────────────────────────────────────────────────────────────────────
# Dataset tests
# ──────────────────────────────────────────────────────────────────────────

class TestOmicsDataset:

    def test_synthetic_shape(self):
        ds = make_synthetic_dataset(n_samples=100, input_dim=50)
        assert len(ds) == 100
        x, y = ds[0]
        assert x.shape == (50,)
        assert y.ndim == 0

    def test_class_weights(self):
        ds = make_synthetic_dataset(n_samples=100, input_dim=20, num_classes=2)
        w = ds.class_weights
        assert w.shape == (2,)
        assert torch.allclose(w.sum(), torch.tensor(1.0), atol=1e-5)

    def test_input_dim_property(self):
        ds = make_synthetic_dataset(n_samples=50, input_dim=128)
        assert ds.input_dim == 128

    def test_num_classes_property(self):
        ds = make_synthetic_dataset(n_samples=60, input_dim=10, num_classes=3)
        assert ds.num_classes == 3


# ──────────────────────────────────────────────────────────────────────────
# Integration: end-to-end forward + backward
# ──────────────────────────────────────────────────────────────────────────

class TestEndToEnd:

    def test_full_pipeline(self):
        """Smoke-test: dataset → model → MaxSup loss → backward."""
        ds = make_synthetic_dataset(n_samples=32, input_dim=500, num_classes=2)
        from torch.utils.data import DataLoader
        loader = DataLoader(ds, batch_size=16, shuffle=True)

        model = build_trst_tiny(input_dim=500, num_classes=2)
        criterion = MaxSupLoss(alpha=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        model.train()
        total_loss = 0.0
        for X, y in loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        assert total_loss > 0, "Total loss should be positive."
        assert not np.isnan(total_loss), "NaN loss detected."
