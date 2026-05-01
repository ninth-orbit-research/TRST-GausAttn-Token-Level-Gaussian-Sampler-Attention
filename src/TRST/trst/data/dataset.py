"""
LIHC Omics Dataset
==================
Handles liver hepatocellular carcinoma (LIHC) genomic and epigenomic data
from the GDC Data Portal.

Supported modalities
--------------------
  - DNA methylation (beta values, CpG sites)
  - RNA-seq gene expression (TPM / FPKM-UQ)
  - Fused (concatenated) multi-omics

Preprocessing pipeline
-----------------------
  1. Load raw TSV / CSV files from GDC download directory.
  2. Transpose so samples are rows, features are columns.
  3. Drop features with >20 % missing values.
  4. Median-impute remaining missing values.
  5. Variance-filter: retain top-k features by variance.
  6. StandardScaler normalisation (fit on train, transform on val/test).
  7. Return PyTorch Dataset objects ready for DataLoader.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class OmicsDataset(Dataset):
    """
    PyTorch Dataset for a single omics modality (methylation or expression).

    Args:
        features : (N, D) float32 array of feature values.
        labels   : (N,)   int64 array of class labels.
        sample_ids: Optional list of sample identifiers for traceability.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_ids: Optional[List[str]] = None,
    ) -> None:
        assert len(features) == len(labels), (
            f"features ({len(features)}) and labels ({len(labels)}) must have the same length."
        )
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.sample_ids = sample_ids or [str(i) for i in range(len(labels))]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]

    @property
    def input_dim(self) -> int:
        return self.features.shape[1]

    @property
    def num_classes(self) -> int:
        return int(self.labels.max().item()) + 1

    @property
    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights for imbalanced datasets."""
        counts = torch.bincount(self.labels)
        weights = 1.0 / counts.float()
        weights = weights / weights.sum()
        return weights


class FusedOmicsDataset(Dataset):
    """
    Multi-omics dataset that concatenates two modalities (e.g., methylation +
    expression) along the feature axis.  Both datasets must share the same
    sample order.

    Args:
        dataset_a : First OmicsDataset  (e.g., methylation).
        dataset_b : Second OmicsDataset (e.g., expression).
    """

    def __init__(self, dataset_a: OmicsDataset, dataset_b: OmicsDataset) -> None:
        assert len(dataset_a) == len(dataset_b), (
            "Both datasets must have the same number of samples."
        )
        assert torch.equal(dataset_a.labels, dataset_b.labels), (
            "Both datasets must share identical labels (same sample order)."
        )
        self.features = torch.cat(
            [dataset_a.features, dataset_b.features], dim=1
        )
        self.labels = dataset_a.labels
        self.sample_ids = dataset_a.sample_ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]

    @property
    def input_dim(self) -> int:
        return self.features.shape[1]

    @property
    def num_classes(self) -> int:
        return int(self.labels.max().item()) + 1


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

def load_gdc_matrix(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a GDC-formatted feature matrix (TSV).

    GDC methylation / expression files are typically structured as:
      - Rows    : features (CpG probes or gene names)
      - Columns : sample barcodes (TCGA-XX-XXXX-01A-…)

    Returns a DataFrame with shape (samples, features).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GDC matrix not found: {path}")

    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, index_col=0)

    # Transpose: features as columns, samples as rows
    return df.T


def load_labels(path: Union[str, Path], label_col: str = "label") -> pd.Series:
    """
    Load sample labels from a CSV with columns [sample_id, label].

    Expected columns: 'sample_id'  (TCGA barcode) and 'label' (integer stage).
    Returns a Series indexed by sample_id.
    """
    df = pd.read_csv(path, index_col="sample_id")
    return df[label_col]


def preprocess_omics(
    df: pd.DataFrame,
    missing_thresh: float = 0.20,
    top_k_variance: Optional[int] = None,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True,
) -> Tuple[np.ndarray, Optional[StandardScaler]]:
    """
    Full preprocessing pipeline for a raw omics DataFrame.

    Steps
    -----
    1. Drop features with fraction of missing values > missing_thresh.
    2. Median-impute remaining NaNs.
    3. (Optional) Retain top-k features by variance.
    4. StandardScaler normalisation.

    Args:
        df              : (samples, features) DataFrame.
        missing_thresh  : Maximum allowed fraction of missing values per feature.
        top_k_variance  : If set, keep only this many features sorted by variance.
        scaler          : An existing StandardScaler (used for val/test splits).
        fit_scaler      : If True, fit a new scaler on df (used for train splits).

    Returns:
        X      : (N, D) float32 numpy array.
        scaler : Fitted StandardScaler (or None if not used).
    """
    # 1. Drop high-missingness features
    missing_frac = df.isnull().mean(axis=0)
    df = df.loc[:, missing_frac <= missing_thresh]

    # 2. Median imputation
    df = df.fillna(df.median())

    # 3. Variance filter
    if top_k_variance is not None and top_k_variance < df.shape[1]:
        variances = df.var(axis=0)
        top_features = variances.nlargest(top_k_variance).index
        df = df[top_features]

    X = df.values.astype(np.float32)

    # 4. StandardScaler
    if fit_scaler:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    elif scaler is not None:
        X = scaler.transform(X)

    return X, scaler


# ---------------------------------------------------------------------------
# High-level builder
# ---------------------------------------------------------------------------

def build_datasets(
    methylation_path: Optional[Union[str, Path]] = None,
    expression_path: Optional[Union[str, Path]] = None,
    labels_path: Union[str, Path] = "data/labels.csv",
    top_k_methylation: int = 5000,
    top_k_expression: int = 5000,
    modality: str = "fused",          # 'methylation' | 'expression' | 'fused'
    train_indices: Optional[np.ndarray] = None,
    val_indices: Optional[np.ndarray] = None,
) -> Dict[str, Union[OmicsDataset, FusedOmicsDataset]]:
    """
    Convenience builder that loads, preprocesses, and packages omics data
    into train / val PyTorch Datasets.

    Args:
        methylation_path  : Path to GDC methylation matrix TSV.
        expression_path   : Path to GDC expression matrix TSV.
        labels_path       : Path to labels CSV.
        top_k_methylation : Number of top-variance CpG features to retain.
        top_k_expression  : Number of top-variance gene features to retain.
        modality          : Which modality (or fusion) to use.
        train_indices     : Row indices for training split.
        val_indices       : Row indices for validation split.

    Returns:
        Dict with 'train' and 'val' Dataset objects.
    """
    labels_series = load_labels(labels_path)
    label_array = labels_series.values.astype(np.int64)
    sample_ids = list(labels_series.index)

    datasets: Dict = {}

    # ── Load methylation ────────────────────────────────────────────────────
    X_meth: Optional[np.ndarray] = None
    if methylation_path is not None and modality in ("methylation", "fused"):
        df_meth = load_gdc_matrix(methylation_path)
        df_meth = df_meth.loc[sample_ids]                        # align samples
        X_meth_train, scaler_meth = preprocess_omics(
            df_meth.iloc[train_indices] if train_indices is not None else df_meth,
            top_k_variance=top_k_methylation,
        )
        if val_indices is not None:
            X_meth_val, _ = preprocess_omics(
                df_meth.iloc[val_indices],
                top_k_variance=top_k_methylation,
                scaler=scaler_meth,
                fit_scaler=False,
            )

    # ── Load expression ─────────────────────────────────────────────────────
    X_expr: Optional[np.ndarray] = None
    if expression_path is not None and modality in ("expression", "fused"):
        df_expr = load_gdc_matrix(expression_path)
        df_expr = df_expr.loc[sample_ids]
        X_expr_train, scaler_expr = preprocess_omics(
            df_expr.iloc[train_indices] if train_indices is not None else df_expr,
            top_k_variance=top_k_expression,
        )
        if val_indices is not None:
            X_expr_val, _ = preprocess_omics(
                df_expr.iloc[val_indices],
                top_k_variance=top_k_expression,
                scaler=scaler_expr,
                fit_scaler=False,
            )

    # ── Build datasets ───────────────────────────────────────────────────────
    def _make(X_list, idx):
        X = np.concatenate(X_list, axis=1)
        y = label_array[idx] if idx is not None else label_array
        ids = [sample_ids[i] for i in idx] if idx is not None else sample_ids
        return OmicsDataset(X, y, sample_ids=ids)

    # For brevity we build a simple single-modality path here;
    # the fused path follows the same pattern.
    if modality == "methylation":
        datasets["train"] = _make([X_meth_train], train_indices)
        if val_indices is not None:
            datasets["val"] = _make([X_meth_val], val_indices)
    elif modality == "expression":
        datasets["train"] = _make([X_expr_train], train_indices)
        if val_indices is not None:
            datasets["val"] = _make([X_expr_val], val_indices)
    else:  # fused
        datasets["train"] = _make([X_meth_train, X_expr_train], train_indices)
        if val_indices is not None:
            datasets["val"] = _make([X_meth_val, X_expr_val], val_indices)

    return datasets


# ---------------------------------------------------------------------------
# Synthetic data generator (for unit tests / demos without GDC access)
# ---------------------------------------------------------------------------

def make_synthetic_dataset(
    n_samples: int = 350,
    input_dim: int = 1000,
    num_classes: int = 2,
    seed: int = 42,
    class_sep: float = 1.0,
) -> OmicsDataset:
    """
    Generate a synthetic omics-like dataset for smoke-testing the pipeline.

    Each class is drawn from a Gaussian with a shifted mean to control
    class separability via class_sep.

    Args:
        n_samples   : Total number of samples.
        input_dim   : Feature dimensionality (mimicking CpG / gene count).
        num_classes : Number of distinct classes.
        seed        : Random seed for reproducibility.
        class_sep   : Mean shift between class centres (larger = easier).

    Returns:
        OmicsDataset ready for DataLoader.
    """
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []

    per_class = n_samples // num_classes
    for cls in range(num_classes):
        mean = rng.normal(loc=cls * class_sep, scale=0.1, size=input_dim)
        X_cls = rng.normal(loc=mean, scale=1.0, size=(per_class, input_dim))
        X_parts.append(X_cls.astype(np.float32))
        y_parts.append(np.full(per_class, cls, dtype=np.int64))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    # Shuffle
    idx = rng.permutation(len(y))
    return OmicsDataset(X[idx], y[idx])
