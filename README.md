# Deep Learning From First Principles (`dl-from-first-principles`)

A slow, hands-on, CPU-runnable PyTorch series built to make deep learning mechanics **visible and measurable**—no black-box wrappers, no hype. Every architectural choice gets isolated in a controlled ablation with forward/backward hooks, real public data, and honest traditional-ML baselines.

---

## Series Roadmap
* **Part 1 (Done):** *Tabular Neural Networks From Scratch* — Activations, dead neurons, vanishing gradients, LayerNorm, Pre-Norm residual skip connections, entity embeddings, and an honest head-to-head vs. `LightGBM` on `UCI Adult` (`48,842` rows).
* **Part 2 (Next):** *Vision CNNs From Scratch* — `Conv2d` residual blocks, receptive fields, and a PyTorch keypoint-heatmap CNN with soft-argmax trained on crops from `cv-monocular-metrology` vs. our classical OpenCV sub-pixel localizer.
* **Part 3 (Planned):** *Transformers From Scratch* — Coding `MultiHeadSelfAttention` in pure PyTorch, `1/√d_k` scaling collapse, Pre-Norm vs. Post-Norm, and a mini-ViT vs. CNN data-efficiency study.
* **Part 4 (Planned):** *Generative Deep Learning* — Autoencoders, VAEs (reparameterization trick + KL balance), and stabilizing GANs (`DCGAN` vs. `WGAN-GP`).

---

## Part 1 Results — `UCI Adult` (`48,842` rows, leak-free `70/15/15` split, CPU)

All preprocessing (`log1p` on skewed capital-gain/loss, `StandardScaler`, categorical vocabularies with `<UNK>=0`) is fit **strictly on the training split** (`34,189` train / `7,326` val / `7,327` test; positive rate `0.239`).

### 1. Activation Function Shootout (4-Layer Plain MLP + LayerNorm, Width 128)

| Activation | Init | Test ROC-AUC | Log-Loss | Mean Inactive / Saturated % | `g1 / gLast` Ratio |
|---|---|---:|---:|---:|---:|
| `sigmoid` | Xavier | 0.9026 | 0.3263 | 0.8% | 1.914 |
| `tanh` | Xavier | **0.9086** | **0.3152** | 7.7% | 4.995 |
| `relu` | Kaiming | 0.9060 | 0.3216 | **51.7%** | 4.119 |
| `leaky_relu` (`0.1`) | Kaiming | 0.9057 | 0.3217 | 0.4% | 4.081 |
| `gelu` | Kaiming | 0.9073 | 0.3192 | 0.2% | 4.183 |
| `silu` | Kaiming | 0.9070 | 0.3192 | 0.2% | 3.939 |

![Activation Shootout and Dead Neurons](figures/01_activation_shootout_and_dead_neurons.png)

### 2. Depth, Vanishing Gradients & Skip Connections (8 Hidden Linear Layers)

* **`8-Layer Plain MLP (Sigmoid, No Norm)`:** Gradient norm at Layer 1 collapsed to **`0.0001×`** the last layer (**~10,000× vanishing gradient**), dragging Test ROC-AUC down to **`0.8982`** (worse than Logistic Regression!).
* **`8-Layer TabularResNet (4 Pre-Norm SiLU Blocks + Skips)`:** Preserved healthy Layer-1-to-output gradient flow (`g1/gLast = 3.134`) and delivered the best neural performance (**`AUC = 0.9109`**, **`LogLoss = 0.3103`**) in **`23.6s`** on CPU.

![Epoch-1 Gradient Flow and Depth Stress Test](figures/02_depth_vanishing_gradients_and_skips.png)

### 3. Honest Benchmark vs. Logistic Regression & LightGBM (Identical Split)

| Model | ROC-AUC | PR-AUC | Log-Loss | Brier | 10-Bin ECE | Train (s) | Inf ms / 1k rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (One-Hot) | 0.9037 | 0.7642 | 0.3209 | 0.1028 | 0.0084 | 0.4 | 2.2 |
| 8-Layer Plain MLP (ReLU, No Norm) | 0.9066 | 0.7626 | 0.3195 | 0.1020 | 0.0119 | 26.8 | **1.9** |
| 8-Layer TabularResNet (Raw) | 0.9109 | 0.7814 | 0.3103 | 0.0990 | 0.0111 | 23.6 | 2.2 |
| 8-Layer TabularResNet (Temp-Scaled) | 0.9109 | 0.7814 | 0.3098 | 0.0989 | **0.0077** | 23.6 | 2.2 |
| LightGBM (Raw) | **0.9289** | **0.8321** | **0.2749** | **0.0874** | 0.0108 | **0.4** | 3.8 |
| LightGBM (Temp-Scaled) | **0.9289** | **0.8321** | **0.2749** | **0.0874** | 0.0107 | **0.4** | 3.8 |

![TabularResNet vs LightGBM](figures/03_tabular_resnet_vs_lightgbm.png)

*(Exact Log-Loss / Brier / inference latency values are synced directly against `results/part1_tabular_results.json`.)*

---

## Reproducing Locally

```bash
# 1. Create CPU venv and install package + PyTorch CPU
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run offline unit tests (leak-free <UNK> handling, hooks, all 6 activations, TabularResNet)
pytest -v

# 3. Run the full UCI Adult Part 1 benchmark (~4 minutes on CPU)
python scripts/run_part1_tabular_lab.py
```

## Key Source Files
* `src/dl_lab/data.py` — Leak-free OpenML `adult` loader, `TabularDataset`, and offline test bundle
* `src/dl_lab/tabular_net.py` — `get_activation`, `init_linear_for_activation`, `EntityEmbeddingEncoder`, `PlainMLP`, `ResidualTabularBlock`, `TabularResNet`
* `src/dl_lab/diagnostics.py` — Forward/backward PyTorch hooks (`ActivationAndGradientTracker`), calibration metrics, temperature scaling
* `src/dl_lab/trainer.py` — Clean training loop with `AdamW`, cosine LR, gradient clipping, early stopping
