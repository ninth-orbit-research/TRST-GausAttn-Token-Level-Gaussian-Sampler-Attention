"""
Training Engine
===============
Provides:
  - Trainer          : Single-fold training loop with metrics tracking.
  - KFoldTrainer     : k-Fold cross-validation wrapper.
  - EarlyStopping    : Patience-based early stopping callback.
  - MetricTracker    : Accumulates and logs per-epoch metrics.

All components are framework-agnostic (pure PyTorch + scikit-learn).
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

from ..data.dataset import OmicsDataset
from ..losses.maxsup import MaxSupLoss

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    Monitor a validation metric and stop training when it stops improving.

    Args:
        patience  : Number of epochs with no improvement before stopping.
        min_delta : Minimum change to qualify as an improvement.
        mode      : 'max' (higher is better, e.g. AUC) or
                    'min' (lower is better, e.g. loss).
    """

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-4,
        mode: str = "max",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self._best: float = -np.inf if mode == "max" else np.inf
        self._counter: int = 0
        self.best_epoch: int = 0

    def __call__(self, metric: float, epoch: int) -> bool:
        """
        Returns True if training should stop.
        """
        improved = (
            metric > self._best + self.min_delta
            if self.mode == "max"
            else metric < self._best - self.min_delta
        )
        if improved:
            self._best = metric
            self._counter = 0
            self.best_epoch = epoch
        else:
            self._counter += 1

        return self._counter >= self.patience

    @property
    def best(self) -> float:
        return self._best


# ---------------------------------------------------------------------------
# Metric tracker
# ---------------------------------------------------------------------------

class MetricTracker:
    """Accumulates per-batch predictions/labels for epoch-level metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._logits: List[torch.Tensor] = []
        self._labels: List[torch.Tensor] = []
        self._losses: List[float] = []

    def update(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss: float,
    ) -> None:
        self._logits.append(logits.detach().cpu())
        self._labels.append(labels.detach().cpu())
        self._losses.append(loss)

    def compute(self, num_classes: int = 2) -> Dict[str, float]:
        logits = torch.cat(self._logits, dim=0)           # (N, K)
        labels = torch.cat(self._labels, dim=0)           # (N,)
        preds = logits.argmax(dim=-1)                     # (N,)

        probs = torch.softmax(logits, dim=-1).numpy()
        labels_np = labels.numpy()
        preds_np = preds.numpy()

        metrics: Dict[str, float] = {
            "loss": float(np.mean(self._losses)),
            "accuracy": accuracy_score(labels_np, preds_np),
            "f1": f1_score(labels_np, preds_np, average="macro", zero_division=0),
        }

        try:
            if num_classes == 2:
                metrics["auc"] = roc_auc_score(labels_np, probs[:, 1])
            else:
                metrics["auc"] = roc_auc_score(
                    labels_np, probs, multi_class="ovr", average="macro"
                )
        except ValueError:
            metrics["auc"] = 0.0

        return metrics


# ---------------------------------------------------------------------------
# Single-fold trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Full training loop for a single fold.

    Args:
        model           : TRST (or any nn.Module) to train.
        criterion       : Loss function (default: MaxSupLoss).
        lr              : Initial learning rate.
        weight_decay    : AdamW weight decay.
        max_epochs      : Maximum training epochs.
        patience        : Early-stopping patience (epochs).
        device          : torch.device or string.
        save_dir        : Directory to save best-model checkpoint.
        fold_id         : Used for checkpoint naming in k-fold runs.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: Optional[nn.Module] = None,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 100,
        patience: int = 15,
        device: Optional[torch.device] = None,
        save_dir: str = "checkpoints",
        fold_id: int = 0,
    ) -> None:
        self.model = model
        self.criterion = criterion or MaxSupLoss(alpha=0.1)
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.fold_id = fold_id

        self.model.to(self.device)
        self.criterion.to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=lr * 0.01
        )
        self.early_stop = EarlyStopping(patience=patience, mode="max")

        self.history: Dict[str, List[float]] = {
            k: [] for k in ["train_loss", "val_loss", "train_auc", "val_auc",
                             "train_acc", "val_acc"]
        }

    # ------------------------------------------------------------------
    # Core epoch methods
    # ------------------------------------------------------------------

    def _run_epoch(
        self, loader: DataLoader, training: bool
    ) -> Dict[str, float]:
        self.model.train(training)
        tracker = MetricTracker()
        num_classes = self.model.num_classes if hasattr(self.model, "num_classes") else 2

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for X, y in loader:
                X, y = X.to(self.device), y.to(self.device)

                logits = self.model(X)
                loss = self.criterion(logits, y)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    # Gradient clipping for stability with spiking dynamics
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                tracker.update(logits, y, loss.item())

        return tracker.compute(num_classes=num_classes)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        """
        Train until convergence or max_epochs.

        Returns:
            Best validation metrics dict from the checkpoint epoch.
        """
        best_metrics: Dict[str, float] = {}
        best_state: Optional[Dict] = None

        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()
            train_metrics = self._run_epoch(train_loader, training=True)
            val_metrics = self._run_epoch(val_loader, training=False)
            self.scheduler.step()

            # Log to history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_auc"].append(train_metrics["auc"])
            self.history["val_auc"].append(val_metrics["auc"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_acc"].append(val_metrics["accuracy"])

            elapsed = time.time() - t0
            logger.info(
                f"[Fold {self.fold_id}] Epoch {epoch:03d}/{self.max_epochs} "
                f"| Train AUC {train_metrics['auc']:.4f} Loss {train_metrics['loss']:.4f} "
                f"| Val AUC {val_metrics['auc']:.4f} Loss {val_metrics['loss']:.4f} "
                f"| {elapsed:.1f}s"
            )

            # Save best checkpoint
            if val_metrics["auc"] >= self.early_stop.best:
                best_state = copy.deepcopy(self.model.state_dict())
                best_metrics = val_metrics
                ckpt_path = self.save_dir / f"trst_fold{self.fold_id}_best.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": best_state,
                        "val_metrics": best_metrics,
                        "fold_id": self.fold_id,
                    },
                    ckpt_path,
                )

            # Early stopping
            if self.early_stop(val_metrics["auc"], epoch):
                logger.info(
                    f"[Fold {self.fold_id}] Early stopping at epoch {epoch}. "
                    f"Best epoch: {self.early_stop.best_epoch}."
                )
                break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return best_metrics


# ---------------------------------------------------------------------------
# K-Fold cross-validation
# ---------------------------------------------------------------------------

class KFoldTrainer:
    """
    Stratified K-Fold cross-validation over an OmicsDataset.

    Args:
        model_factory  : Callable that returns a fresh nn.Module each fold.
        criterion      : Loss module (shared across folds).
        k              : Number of folds.  Default 5.
        seed           : Random seed for fold splits.
        trainer_kwargs : Extra keyword arguments forwarded to Trainer.
    """

    def __init__(
        self,
        model_factory: Callable[[], nn.Module],
        criterion: Optional[nn.Module] = None,
        k: int = 5,
        seed: int = 42,
        **trainer_kwargs,
    ) -> None:
        self.model_factory = model_factory
        self.criterion = criterion or MaxSupLoss(alpha=0.1)
        self.k = k
        self.seed = seed
        self.trainer_kwargs = trainer_kwargs

    def run(
        self,
        dataset: OmicsDataset,
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> Dict[str, float]:
        """
        Execute k-fold cross-validation.

        Args:
            dataset     : Full OmicsDataset (train + val pooled).
            batch_size  : DataLoader batch size.
            num_workers : DataLoader worker processes.

        Returns:
            Dict of mean ± std metrics across folds:
              {'auc_mean', 'auc_std', 'acc_mean', 'acc_std', 'f1_mean', 'f1_std'}
        """
        skf = StratifiedKFold(n_splits=self.k, shuffle=True, random_state=self.seed)
        labels_np = dataset.labels.numpy()

        fold_metrics: List[Dict[str, float]] = []

        for fold_id, (train_idx, val_idx) in enumerate(
            skf.split(np.zeros(len(dataset)), labels_np), start=1
        ):
            logger.info(f"\n{'='*60}\n Fold {fold_id}/{self.k}\n{'='*60}")

            train_subset = Subset(dataset, train_idx)
            val_subset = Subset(dataset, val_idx)

            train_loader = DataLoader(
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
            )
            val_loader = DataLoader(
                val_subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

            model = self.model_factory()
            trainer = Trainer(
                model=model,
                criterion=copy.deepcopy(self.criterion),
                fold_id=fold_id,
                **self.trainer_kwargs,
            )
            best = trainer.fit(train_loader, val_loader)
            fold_metrics.append(best)
            logger.info(
                f"Fold {fold_id} best → AUC {best.get('auc', 0):.4f} | "
                f"Acc {best.get('accuracy', 0):.4f}"
            )

        # Aggregate
        auc_vals = [m.get("auc", 0.0) for m in fold_metrics]
        acc_vals = [m.get("accuracy", 0.0) for m in fold_metrics]
        f1_vals = [m.get("f1", 0.0) for m in fold_metrics]

        summary = {
            "auc_mean": float(np.mean(auc_vals)),
            "auc_std": float(np.std(auc_vals)),
            "acc_mean": float(np.mean(acc_vals)),
            "acc_std": float(np.std(acc_vals)),
            "f1_mean": float(np.mean(f1_vals)),
            "f1_std": float(np.std(f1_vals)),
            "per_fold_metrics": fold_metrics,
        }

        logger.info(
            f"\n{'='*60}\n K-Fold Summary ({self.k} folds)\n{'='*60}\n"
            f"  AUC : {summary['auc_mean']:.4f} ± {summary['auc_std']:.4f}\n"
            f"  Acc : {summary['acc_mean']:.4f} ± {summary['acc_std']:.4f}\n"
            f"  F1  : {summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}\n"
        )

        return summary
