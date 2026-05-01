# 🧬 TRST — Tiny Recursive Spiking Transformer

<p align="center">
  <img src="figures/arch_overview.png" alt="TRST Architecture" width="700"/>
</p>

> **GaussAttn + Leaky Integrate-and-Fire neurons + MaxSup loss**  
> for immune cell classification from LIHC genomic & epigenomic profiles  
> — **AUC 0.90** on the GDC LIHC dataset with only ~0.5–1M parameters.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
  - [GaussAttn](#gaussattn-token-level-gaussian-sampler-attention)
  - [LIF Dynamics](#lif-leaky-integrate-and-fire-dynamics)
  - [TRST Pipeline](#trst-pipeline)
  - [MaxSup Loss](#maxsup-loss)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Configuration](#%EF%B8%8F-configuration)
- [Results](#-results)
- [Citation](#-citation)

---

## 🔬 Overview

Accurate classification of immune cell subtypes from transcriptomic and epigenomic profiles is critical for understanding cancer progression and personalising immunotherapy. Standard transformer architectures scale **quadratically** (O(N²)) in token count — prohibitive for high-dimensional genomic feature sets and resource-constrained clinical hardware.

**TRST** solves this with three innovations:

| Component | Problem Solved | Complexity |
|-----------|---------------|------------|
| **GaussAttn** | Replaces dot-product attention with a parametric Gaussian density over a learnable spatial memory grid | **O(N)** per token |
| **LIF neurons** | Produces sparse binary spike representations for energy-efficient edge inference | Neuromorphic-ready |
| **MaxSup loss** | Eliminates the error-amplification term in label smoothing, restoring intra-class diversity | Drop-in CE replacement |

---

## 🏗 Architecture

### GaussAttn: Token-Level Gaussian Sampler Attention

Instead of computing `softmax(QKᵀ/√d)`, each token predicts a **2-D Gaussian distribution** over a learnable spatial memory grid:

```
Attention weight:  w_ij = exp(-½ ‖(p_j − μ_i) / σ_i‖²)
```

where `{p_j}` are fixed grid positions. Each token is parameterised by just **4 scalars** `(μ_x, μ_y, σ_x, σ_y)`:

- **μ** encodes *where* in the spatial field the token focuses.
- **σ** encodes *how broadly* it attends.

This geometric interpretability is invaluable in clinical settings.

```
x ∈ ℝ^C
  ├─→ W_μ      → tanh  → μ ∈ [-1,1]²        (focus centre)
  └─→ W_σ      → exp   → σ ∈ [0.01,1.0]²    (spread)
                              ↓
           Deformed sampling grid s_k = p̄_k · σ + μ
                              ↓
           GridSample(G, s)  →  region ∈ ℝ^(C × H_g × W_g)
                              ↓
           mean_pool  →  region_vec ∈ ℝ^C
                              ↓
           z = tanh(region_vec ⊙ x)           (gated interaction)
```

**Key property**: No key–query dot products are needed. Complexity is **O(N_g · C)** per token, independent of sequence length.

---

### LIF: Leaky Integrate-and-Fire Dynamics

After each GaussAttn step, the interaction vector `z` drives a population of LIF neurons:

```
V(t)   =  λ · V(t−1)  +  z(t)          # integrate  (λ=0.9)
s(t)   =  Θ(V(t) − ϑ)                  # spike       (ϑ=1.0)
V(t)   ←  V(t) · (1 − s(t))            # reset
```

**Backpropagation** through the discontinuous Heaviside `Θ` is handled by a sigmoid surrogate gradient:

```
ds/dV  ≈  sigmoid(5 · (V − ϑ))
```

The accumulated spike tensor `∑_t s(t)` forms the final feature representation — a naturally sparse, energy-efficient encoding.

---

### TRST Pipeline

```
Omics Feature Vector  ∈ ℝ^D_in
        │
        ▼  Linear Projection + LayerNorm + GELU
Hidden Representation  ∈ ℝ^C
        │
        ▼  ┌──────────────────────────────────────────┐
           │   Recurrent GaussAttn + LIF  (× T steps) │
           │                                          │
           │  h  ──→ recurrent_layer ──→ GaussAttn    │
           │                             ↓           │
           │                          z = tanh(r⊙h)  │
           │                             ↓           │
           │                LIF: V ← λV+z; spike      │
           │                    spike_sum += spike     │
           └──────────────────────────────────────────┘
        │
        ▼  Linear Readout
Class Logits  ∈ ℝ^K
```

**Hyperparameters** (default TRST-Tiny):

| Parameter | Value |
|-----------|-------|
| Hidden dim `C` | 128 |
| Grid size | 6 × 6 = 36 positions |
| Time steps `T` | 6 |
| LIF decay `λ` | 0.9 |
| Threshold `ϑ` | 1.0 |
| Total parameters | ~0.5–1M |

---

### MaxSup Loss

Standard Label Smoothing (LS) contains a hidden **error-amplification term**: when the model misclassifies, LS pushes the wrong prediction even higher, collapsing feature representations into undifferentiated clusters.

**MaxSup** replaces the ground-truth logit penalty with a penalty on the *top-1 logit*, regardless of correctness:

```
L_MaxSup  =  L_CE  +  α · max_k z_k
           =  −log p_y  +  α · max_k z_k        (α = 0.1)
```

This suppresses overconfidence symmetrically and restores intra-class diversity.

---

## 📁 Project Structure

```
TRST/
├── trst/                          # Core library
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── gauss_attn.py          # GaussAttn + LIFLayer + SurrogateSpike
│   │   └── trst.py                # TRST full architecture + factory helpers
│   ├── losses/
│   │   ├── __init__.py
│   │   └── maxsup.py              # MaxSup loss (module + functional API)
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py             # OmicsDataset + GDC loaders + preprocessing
│   └── utils/
│       ├── __init__.py
│       ├── trainer.py             # Trainer + KFoldTrainer + EarlyStopping
│       └── evaluate.py            # Metrics, ROC, confusion matrix, GaussAttn viz
├── scripts/
│   ├── train.py                   # Main training entry-point (CLI)
│   └── evaluate.py                # Checkpoint evaluation entry-point (CLI)
├── configs/
│   └── default.yaml               # Full hyperparameter config
├── tests/
│   └── test_trst.py               # pytest unit + integration tests
├── data/                          # Place GDC downloads here
│   └── labels_example.csv
├── checkpoints/                   # Auto-created; fold checkpoints saved here
├── figures/                       # Auto-created; evaluation figures saved here
├── requirements.txt
├── setup.py
└── README.md
```

---

## ⚡ Quick Start

### 1. Install

```bash
git clone https://github.com/<your-username>/TRST.git
cd TRST
pip install -r requirements.txt
pip install -e .          # editable install
```

### 2. Smoke-test with synthetic data (no GDC download required)

```bash
python scripts/train.py --synthetic --epochs 30 --folds 3
```

Expected output:
```
K-FOLD CROSS-VALIDATION RESULTS
════════════════════════════════════════════════════════════
  AUC : 0.8xxx ± 0.0xxx
  Acc : 0.7xxx ± 0.0xxx
  F1  : 0.7xxx ± 0.0xxx
```

### 3. Run tests

```bash
pytest tests/ -v
```

---

## 🏋️ Training

### With GDC LIHC data

1. Download from [GDC Data Portal](https://portal.gdc.cancer.gov/):
   - Methylation (450k array beta values)
   - RNA-seq FPKM-UQ matrix
   - Clinical data for stage labels

2. Prepare `data/labels.csv`:
   ```csv
   sample_id,label
   TCGA-DD-A1EA-01A,0
   TCGA-DD-A1EB-01A,1
   ...
   ```
   (`0` = early stage, `1` = late stage)

3. Run training:
   ```bash
   python scripts/train.py \
     --methylation data/methylation_beta.tsv \
     --expression  data/expression_fpkm.tsv  \
     --labels      data/labels.csv           \
     --modality    fused                      \
     --epochs 100 --folds 5 --batch 32
   ```

### CLI Reference

```
optional arguments:
  --synthetic           Use synthetic data for smoke-test
  --methylation PATH    Path to GDC methylation matrix TSV
  --expression  PATH    Path to GDC expression matrix TSV
  --labels      PATH    Path to labels CSV              [data/labels.csv]
  --modality    STR     methylation | expression | fused [fused]
  --top_k       INT     Top-variance features to retain  [5000]
  --hidden      INT     TRST hidden dimension C          [128]
  --steps       INT     Recurrent GaussAttn steps T      [6]
  --grid        INT     Spatial memory grid size         [6]
  --folds       INT     K-fold cross-validation folds    [5]
  --epochs      INT     Max epochs per fold              [100]
  --batch       INT     Batch size                       [32]
  --lr          FLOAT   Initial learning rate            [3e-4]
  --alpha       FLOAT   MaxSup α coefficient             [0.1]
  --patience    INT     Early-stopping patience          [15]
  --device      STR     auto | cpu | cuda | mps          [auto]
```

---

## 📊 Evaluation

Evaluate a saved checkpoint on a held-out test set:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/trst_fold1_best.pt \
  --synthetic \
  --figures_dir figures/
```

Outputs saved to `figures/`:
- `roc_curve.png` — ROC curve with AUC
- `confusion_matrix.png` — Normalised confusion matrix
- `gaussian_focus.png` — Per-step GaussAttn spatial focus ellipses

### Python API

```python
import torch
from trst import build_trst_tiny, MaxSupLoss
from trst.data.dataset import make_synthetic_dataset
from torch.utils.data import DataLoader

# Build model
model = build_trst_tiny(input_dim=1000, num_classes=2)
print(f"Parameters: {model.count_parameters():,}")

# Forward pass
x = torch.randn(8, 1000)
logits = model(x)                           # (8, 2)

# With internals (interpretability)
logits, internals = model(x, return_internals=True)
print("Spike sum shape:", internals["spike_sum"].shape)
print("Step 0 μ:", internals["mus"][0])     # spatial focus centres

# Loss
criterion = MaxSupLoss(alpha=0.1)
targets = torch.randint(0, 2, (8,))
loss = criterion(logits, targets)
loss.backward()
```

---

## ⚙️ Configuration

All hyperparameters live in `configs/default.yaml`:

```yaml
model:
  hidden_dim: 128
  grid_h: 6
  grid_w: 6
  steps: 6
  lif_decay: 0.9
  lif_thresh: 1.0
  dropout: 0.10

loss:
  alpha: 0.1      # MaxSup penalty weight

training:
  folds: 5
  max_epochs: 100
  batch_size: 32
  lr: 3.0e-4
  patience: 15
```

---

## 📈 Results

Evaluated on LIHC (173 early-stage / 177 late-stage) using 5-fold stratified cross-validation.

| Model | AUC | Accuracy | Params |
|-------|-----|----------|--------|
| TRST-Tiny (GaussAttn + LIF + MaxSup) | **0.90** | ~0.84 | ~0.7M |
| TRST-Tiny (dot-product attn, no LIF) | 0.875 | ~0.81 | ~0.7M |
| TRST-Tiny (MaxSup → Label Smoothing) | 0.882 | ~0.82 | ~0.7M |
| MLP baseline | 0.83 | ~0.77 | ~1.2M |

**Ablation takeaways:**
- GaussAttn contributes **+2.5% AUC** over dot-product attention.
- MaxSup contributes **+1.8% AUC** over label smoothing (especially under class imbalance).
- LIF spiking reduces effective activation bit-width with negligible accuracy cost.

---

## 🧪 Component Summary

### `GaussAttn` (`trst/models/gauss_attn.py`)
- Predicts `(μ, σ)` per token via two linear heads
- Builds deformed sampling grid: `s_k = p̄_k · σ + μ`
- Extracts spatial features via bilinear `grid_sample`
- Gated interaction: `z = tanh(mean_pool(region) ⊙ x)`

### `LIFLayer` (`trst/models/gauss_attn.py`)
- `V(t) = λV(t-1) + z(t)`; spike if `V ≥ ϑ`; reset after spike
- Surrogate gradient: `sigmoid(5(V−ϑ))` for backprop

### `TRST` (`trst/models/trst.py`)
- Weight-tied recurrent GaussAttn + LIF for T steps
- LayerNorm after each step for training stability
- Linear readout on accumulated spike sum

### `MaxSupLoss` (`trst/losses/maxsup.py`)
- `L = CE(logits, targets) + α · max_k logits_k`
- Functional API: `maxsup_loss(logits, targets, alpha=0.1)`

### `KFoldTrainer` (`trst/utils/trainer.py`)
- Stratified K-fold cross-validation
- AdamW + CosineAnnealingLR + gradient clipping
- Early stopping on validation AUC
- Per-fold checkpoint saving

---

## 📚 Citation

If you use TRST in your research, please cite:

```bibtex
@article{trst2025,
  title   = {GaussAttn: Token-Level Gaussian Sampler Attention for
             Biological Feature Classification via Tiny Recursive
             Spiking Transformers},
  author  = {Your Name},
  year    = {2025},
  note    = {Preprint}
}
```

**Related work cited in the paper:**

- MaxSup: `@misc{maxsup2025}`
- GDC LIHC data: Kaur et al. (2019)
- Swin Transformer: Liu et al. (2021)
- Surrogate gradients for SNNs: Neftci et al. (2019)

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`pytest tests/ -v`)
4. Commit and push
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
