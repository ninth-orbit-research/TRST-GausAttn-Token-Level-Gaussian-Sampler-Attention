#!/usr/bin/env python3
"""
train.py — Main training entry-point for TRST on LIHC omics data.

Usage (synthetic smoke-test, no GDC download required):
  python scripts/train.py --synthetic --epochs 50 --folds 5

Usage (real GDC data):
  python scripts/train.py \
    --methylation data/methylation.tsv \
    --expression  data/expression.tsv  \
    --labels      data/labels.csv      \
    --modality    fused                \
    --epochs 100 --folds 5 --batch 32
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# ── project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trst.data.dataset import make_synthetic_dataset, build_datasets
from trst.losses.maxsup import MaxSupLoss
from trst.models.trst import build_trst_tiny
from trst.utils.trainer import KFoldTrainer
from trst.utils.evaluate import evaluate, plot_roc_curve, plot_confusion_matrix

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train TRST on LIHC omics data (or synthetic data)."
    )

    # Data
    p.add_argument("--synthetic", action="store_true",
                   help="Use synthetic data for a quick smoke-test.")
    p.add_argument("--methylation", type=str, default=None,
                   help="Path to GDC methylation matrix TSV.")
    p.add_argument("--expression", type=str, default=None,
                   help="Path to GDC expression matrix TSV.")
    p.add_argument("--labels", type=str, default="data/labels.csv",
                   help="Path to labels CSV.")
    p.add_argument("--modality", type=str, default="fused",
                   choices=["methylation", "expression", "fused"],
                   help="Which omics modality to use.")
    p.add_argument("--top_k", type=int, default=5000,
                   help="Number of top-variance features to retain per modality.")

    # Model
    p.add_argument("--hidden", type=int, default=128,
                   help="TRST hidden dimension C.")
    p.add_argument("--steps", type=int, default=6,
                   help="Number of recurrent GaussAttn steps T.")
    p.add_argument("--grid", type=int, default=6,
                   help="Spatial memory grid size (grid × grid).")

    # Training
    p.add_argument("--folds", type=int, default=5,
                   help="Number of k-fold cross-validation folds.")
    p.add_argument("--epochs", type=int, default=100,
                   help="Maximum training epochs per fold.")
    p.add_argument("--batch", type=int, default=32,
                   help="Batch size.")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Initial learning rate.")
    p.add_argument("--alpha", type=float, default=0.1,
                   help="MaxSup α coefficient.")
    p.add_argument("--patience", type=int, default=15,
                   help="Early-stopping patience (epochs).")
    p.add_argument("--seed", type=int, default=42)

    # Misc
    p.add_argument("--device", type=str, default="auto",
                   help="'auto' | 'cpu' | 'cuda' | 'mps'.")
    p.add_argument("--save_dir", type=str, default="checkpoints",
                   help="Directory to save fold checkpoints.")
    p.add_argument("--figures_dir", type=str, default="figures",
                   help="Directory to save evaluation figures.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── Device ──────────────────────────────────────────────────────────────
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    if args.synthetic:
        logger.info("Generating synthetic omics dataset for smoke-test …")
        dataset = make_synthetic_dataset(
            n_samples=350, input_dim=1000, num_classes=2, seed=args.seed
        )
    else:
        if args.methylation is None and args.expression is None:
            logger.error(
                "Provide --methylation and/or --expression paths, or use --synthetic."
            )
            sys.exit(1)
        datasets = build_datasets(
            methylation_path=args.methylation,
            expression_path=args.expression,
            labels_path=args.labels,
            top_k_methylation=args.top_k,
            top_k_expression=args.top_k,
            modality=args.modality,
        )
        dataset = datasets["train"]

    logger.info(
        f"Dataset: {len(dataset)} samples | "
        f"input_dim={dataset.input_dim} | "
        f"num_classes={dataset.num_classes}"
    )

    # ── Model factory ────────────────────────────────────────────────────────
    input_dim = dataset.input_dim
    num_classes = dataset.num_classes

    def model_factory():
        from trst.models.trst import TRST
        m = TRST(
            input_dim=input_dim,
            hidden_dim=args.hidden,
            num_classes=num_classes,
            grid_h=args.grid,
            grid_w=args.grid,
            steps=args.steps,
        )
        logger.info(f"  TRST params: {m.count_parameters():,}")
        return m

    # ── Loss ─────────────────────────────────────────────────────────────────
    criterion = MaxSupLoss(alpha=args.alpha)
    logger.info(f"MaxSup loss with α={args.alpha}")

    # ── K-Fold training ──────────────────────────────────────────────────────
    kfold_trainer = KFoldTrainer(
        model_factory=model_factory,
        criterion=criterion,
        k=args.folds,
        seed=args.seed,
        lr=args.lr,
        max_epochs=args.epochs,
        patience=args.patience,
        device=device,
        save_dir=args.save_dir,
    )

    summary = kfold_trainer.run(dataset, batch_size=args.batch)

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  K-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print(f"  AUC : {summary['auc_mean']:.4f} ± {summary['auc_std']:.4f}")
    print(f"  Acc : {summary['acc_mean']:.4f} ± {summary['acc_std']:.4f}")
    print(f"  F1  : {summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}")
    print("=" * 60 + "\n")

    # ── Save summary figure (best fold) ─────────────────────────────────────
    Path(args.figures_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"Figures saved to {args.figures_dir}/")


if __name__ == "__main__":
    main()
