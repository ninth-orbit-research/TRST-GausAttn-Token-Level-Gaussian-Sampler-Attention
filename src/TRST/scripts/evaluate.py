#!/usr/bin/env python3
"""
evaluate.py — Load a saved TRST checkpoint and evaluate on a test set.

Usage:
  python scripts/evaluate.py \
    --checkpoint checkpoints/trst_fold1_best.pt \
    --synthetic \
    --figures_dir figures/
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trst.data.dataset import make_synthetic_dataset
from trst.models.trst import TRST
from trst.utils.evaluate import (
    evaluate,
    plot_confusion_matrix,
    plot_gaussian_focus,
    plot_roc_curve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pt checkpoint saved by train.py.")
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic dataset (no GDC data needed).")
    p.add_argument("--figures_dir", type=str, default="figures",
                   help="Output directory for evaluation figures.")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    Path(args.figures_dir).mkdir(parents=True, exist_ok=True)

    # ── Load checkpoint ──────────────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    logger.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    if args.synthetic:
        dataset = make_synthetic_dataset(n_samples=100, input_dim=1000, seed=99)
    else:
        raise ValueError("Provide a real dataset path or use --synthetic.")

    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False)

    # ── Reconstruct model ────────────────────────────────────────────────────
    model = TRST(
        input_dim=dataset.input_dim,
        hidden_dim=128,
        num_classes=dataset.num_classes,
    )
    model.load_state_dict(ckpt["model_state"])
    logger.info("Model loaded successfully.")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    results = evaluate(model, loader, return_internals=True)

    logger.info(f"\nTest AUC: {results['auc']:.4f}")
    logger.info(f"\nClassification Report:\n{results['report']}")

    # ── Figures ───────────────────────────────────────────────────────────────
    if dataset.num_classes == 2:
        plot_roc_curve(
            results["labels"],
            results["probs"][:, 1],
            save_path=f"{args.figures_dir}/roc_curve.png",
        )

    plot_confusion_matrix(
        results["labels"],
        results["preds"],
        save_path=f"{args.figures_dir}/confusion_matrix.png",
    )

    # GaussAttn spatial focus for first batch
    if results.get("internals"):
        first_batch = results["internals"][0]
        if first_batch.get("mus"):
            plot_gaussian_focus(
                first_batch["mus"],
                first_batch["sigmas"],
                save_path=f"{args.figures_dir}/gaussian_focus.png",
                sample_idx=0,
            )

    logger.info(f"Figures saved to {args.figures_dir}/")


if __name__ == "__main__":
    main()
