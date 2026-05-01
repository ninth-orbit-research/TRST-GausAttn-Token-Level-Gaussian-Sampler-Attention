# trst/__init__.py
"""
TRST — Tiny Recursive Spiking Transformer
==========================================
GaussAttn + LIF neurons for biological feature classification.
"""

from .models.gauss_attn import GaussAttn, LIFLayer
from .models.trst import TRST, build_trst_tiny, build_trst_small
from .losses.maxsup import MaxSupLoss, maxsup_loss

__version__ = "1.0.0"
__all__ = [
    "GaussAttn",
    "LIFLayer",
    "TRST",
    "build_trst_tiny",
    "build_trst_small",
    "MaxSupLoss",
    "maxsup_loss",
]
