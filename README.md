# Deep Learning From First Principles (`dl-from-first-principles`)

A slow, hands-on, CPU-runnable PyTorch series built to make deep learning mechanics **visible and measurable**—no black-box wrappers, no hype. Every architectural choice gets isolated in a controlled ablation with forward/backward hooks, real public data, and honest traditional-ML baselines.

---

## Series Roadmap
* **Part 1 (Done):** *Tabular Neural Networks From Scratch* — Activations, dead neurons, vanishing gradients, LayerNorm, Pre-Norm residual skip connections, entity embeddings, and an honest head-to-head vs. `LightGBM` on `UCI Adult` (`48,842` rows).
* **Part 2 (Done):** *Vision CNNs From Scratch* — `Conv2d` residual blocks, receptive fields (`5×5` vs. `41×41`), `GlobalAvgPool` vs. 2D `SpatialSoftArgmax2d`, U-Net skip connections, and an honest head-to-head vs. our classical OpenCV sub-pixel localizer on `64×64` tee-box metrology crops.
* **Part 3 (Done):** *Transformers From Scratch* — Pure-PyTorch `MultiHeadSelfAttention`, `1/√d_k` scaling collapse & spiky gradients, Pre-Norm vs. Post-Norm without warmup, positional encodings, Layer-1 attention X-rays, and a Mini-ViT vs. UNet CNN data-efficiency study (`100 → 1,800` crops).
* **Part 4 (Done):** *Generative Deep Learning From Scratch* — `ConvAutoencoder`, `ConvVAE` (explicit reparameterization trick + `β`-KL collapse sweep), vanilla `DCGAN`, and `WGAN-GP` (`InstanceNorm2d` + 1-Lipschitz gradient penalty) on `32×32` tee-box crops.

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

## Part 2 Results — `64×64` Tee-Box Metrology Crops (`cv-monocular-metrology` physics, CPU)

All neural models trained in **`246.1s` total on CPU** (`1,200` train / `250` val crops with 50% clean wood / 50% hard broadcast nuisances + horizontal flip augmentation) and evaluated on disjoint held-out splits of `300` crops each: **Clean Wood** (`natural_wood`), **Hard Nuisance** (`59%` painted white/gray/blue/yellow tees, harsh shadows, blur, JPEG compression), and **OOD Shift** (`cx` shifted strictly outside `[24, 40]` to `[18, 23]` or `[41, 46]`).

| Model | Params | RF (px) | Clean KP (px) | Clean MAE (in) | Hard KP (px) | Hard MAE (in) | OOD Shift KP (px) | CPU ms / crop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical OpenCV Sub-Pixel (`100%` det) | 0 | — | 0.60 | 0.056 | 2.27 | 0.473 | 1.42 | 4.78 |
| `FlattenedMLP` (`12,288 → 128 → 128`) | 1,590,790 | — | 1.40 | 0.313 | 1.90 | 0.322 | 8.13 | **0.49** |
| `DirectCoordCNN` (`ConvRes` + `GlobalAvgPool`) | 26,718 | `41×41` | 0.79 | 0.082 | 1.05 | 0.128 | 6.67 | 2.26 |
| `ShallowHeatmapCNN` (2-Conv + Soft-Argmax) | 851 | `5×5` | 0.73 | 0.077 | 2.63 | 0.339 | 1.97 | 0.80 |
| `EncoderDecoderHeatmapCNN` (No Skips) | 32,899 | `41×41` | **0.10** | **0.014** | 0.21 | 0.039 | **0.16** | 4.45 |
| `UNetHeatmapCNN` (ResBlocks + Skips + Soft-Argmax) | 36,099 | `41×41` | 0.10 | 0.015 | **0.21** | **0.039** | 0.16 | 4.30 |

* **Inductive bias & OOD shift:** `FlattenedMLP` (`1.59M` params) explodes to **`8.13 px`** on unseen horizontal shifts; `DirectCoordCNN` still blows up to **`6.67 px`** because `GlobalAvgPool` collapses spatial coordinates before the linear head. A tiny `851`-param heatmap CNN holds **`1.97 px`** purely from translation equivariance + soft-argmax.
* **Receptive field & painted-tee robustness:** On Clean Wood, Classical OpenCV is sharp (**`0.60 px` / `0.056 in`**). On Hard Nuisances (`59%` non-wood tees where `R - G` contrast vanishes), OpenCV's `tee_base` error jumps to **`5.05 px`** (**`0.473 in` MAE**), while the `41×41` RF `UNetHeatmapCNN` stays at **`0.24 px`** on `tee_base` (**`0.039 in` MAE**) and matches OpenCV CPU latency (`4.30` vs. `4.78 ms/crop`).
* **Honest skip-connection ablation:** At `64×64` with modest `4×` downsampling (`64 → 32 → 16 → 32 → 64`), U-Net skip connections essentially tied the skip-free encoder-decoder (`0.21 px` vs. `0.21 px` hard, `0.16 px` vs. `0.16 px` OOD). Skips matter far more when encoders downsample `16×–32×` on complex high-res scenes.

![Inductive Bias and Translation Equivariance](figures/04_cnn_inductive_bias_and_shift.png)

![UNet Stage-1 Feature Maps and RGB Soft-Argmax Heatmaps](figures/05_cnn_heatmaps_and_feature_maps.png)

![Classical OpenCV vs Learned PyTorch CNNs Clean vs Hard](figures/06_cnn_vs_opencv_clean_vs_hard.png)

*(Exact values are synced directly against `results/part2_vision_cnn_results.json`.)*

---

## Part 3 Results — Pure-PyTorch Transformers & Mini-ViT vs. UNet CNN (CPU)

Zero `nn.MultiheadAttention` or `nn.TransformerEncoder` wrappers, and **zero spatial convolutions** inside the Mini-ViT encoder or decoder (`8×8` non-overlapping patches → `64` tokens → `MultiHeadSelfAttention` → patch-linear `64×64` heatmaps + `SpatialSoftArgmax2d`). Evaluated on the **exact same disjoint `N = 300` test splits** as Part 2 (`405.1s` total CPU runtime).

### 1. Mini-ViT Architecture Ablations (`N_train = 1,200`, `16` epochs)

| Variant | Params | Ep-1 Entropy | Clean KP (px) | Hard KP (px) | Hard MAE (in) | OOD Shift KP (px) | CPU ms / crop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No Pos Emb` | 94,608 | 0.977 | 0.54 | 1.25 | 0.181 | **0.94** | 2.33 |
| `Learned Pos (Ref)` | 97,680 | 0.954 | 0.33 | 0.50 | **0.077** | 1.48 | 2.59 |
| `2D SinCos Pos` | 94,608 | 0.978 | **0.30** | **0.49** | 0.080 | 1.37 | 2.08 |
| `Unscaled QK (d_k=64)` | 162,944 | 0.464 | 0.67 | 1.01 | 0.155 | 1.95 | 2.39 |
| `Scaled QK (d_k=64)` | 162,944 | 0.850 | 0.37 | 0.55 | 0.091 | 1.47 | **2.02** |
| `Pre-Norm (d=6, no warmup)` | 135,600 | 0.911 | 0.33 | 0.53 | 0.077 | 1.59 | 3.15 |
| `Post-Norm (d=6, no warmup)` | 135,504 | 0.928 | 0.52 | 0.77 | 0.105 | 1.66 | 3.24 |

* **Analytical + live `1/√d_k` scaling:** At `d_k = 256`, unscaled `Q Kᵀ` blows score std to **`15.99`**, collapses normalized entropy to **`0.066`**, puts **`89.3%`** of mass on one random token, and zeroes out **`96.1%`** of attention weights while spiking `Q` gradient norms **`~60×`** (`0.0479` vs. `0.0008`). Live at `d_k = 64`, scaling nearly halves Hard error (**`0.55` vs. `1.01 px`**).
* **Pre-Norm vs. Post-Norm (`d=6`, no warmup):** Pre-Norm beat Post-Norm cleanly (**`0.53` vs. `0.77 px`** Hard, **`0.33` vs. `0.52 px`** Clean) with smaller, steadier Epoch-1 gradient norms.
* **The `No Pos Emb` twist:** Dropping positional embeddings hurt in-distribution Hard error (**`1.25` vs. `0.49 px`**) *but actually improved OOD Shift* (**`0.94` vs. `1.48 px`**) because permutation-equivariant attention never memorized `[26, 38]` patch indices.

### 2. Data Efficiency: Mini-ViT (`98K` params) vs. UNet CNN (`36K` params)

| `N_train` | ViT Hard KP (px) | UNet Hard KP (px) | ViT OOD KP (px) | UNet OOD KP (px) | ViT Train (s) | UNet Train (s) |
|---:|---:|---:|---:|---:|---:|---:|
| `100` | 4.10 | **0.83** | 5.96 | **0.73** | **4.1** | 6.0 |
| `300` | 3.27 | **0.54** | 5.24 | **0.43** | **7.3** | 14.7 |
| `900` | 0.84 | **0.29** | 1.58 | **0.22** | **18.8** | 37.3 |
| `1,800` | 0.35 | **0.21** | 1.56 | **0.16** | **33.4** | 72.6 |

![1/sqrt(d_k) Scaling and Pre-Norm vs Post-Norm](figures/07_attention_scaling_and_prenorm.png)

![Mini-ViT Layer-1 and Final-Layer Attention Maps](figures/08_vit_attention_maps_xray.png)

![Mini-ViT vs UNet CNN Data Efficiency](figures/09_vit_vs_cnn_data_efficiency.png)

*(Exact values are synced directly against `results/part3_transformer_results.json`.)*

---

## Part 4 Results — Generative Deep Learning on `32×32` Tee-Box Crops (`latent_dim = 16`, CPU)

All 6 models share the exact same `ConvDecoder32` upsampling generator architecture (`NearestNeighbor Upsample + Conv2d`, avoiding checkerboard artifacts) trained on `1,600` clean-wood `32×32` crops (`50/50` in-dist + off-center shifts) and evaluated on `300` held-out test crops and `200` random prior samples `z ~ N(0, I)` (`489.7s` total CPU runtime).

| Model | Params | PSNR (dB) | KL (nats) | Active Dims | `FD_spatial` (↓) | Sharpness Ratio | Diversity Ratio | Ball Presence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ConvAE (β=0)` | 146,859 | **29.94** | — | 16/16 | 3.40 | 0.01 | 0.09 | 0.0% |
| `ConvVAE (β=0.25)` | 163,259 | 29.27 | 22.6 | 14/16 | 0.71 | 0.15 | 0.62 | 54.5% |
| `ConvVAE (β=1.0)` | 163,259 | 27.13 | 11.9 | 8/16 | 0.41 | 0.23 | 0.75 | 75.5% |
| `ConvVAE (β=25.0)` | 163,259 | 22.19 | 3.0 | 3/16 | 0.21 | 0.10 | 0.74 | 96.5% |
| `DCGAN (BCE)` | 131,460* | — | — | — | 0.25 | **0.72** | 1.09 | 95.0% |
| `WGAN-GP (λ=10)` | 131,572* | — | — | — | **0.08** | 0.55 | **0.98** | **97.5%** |

*\*Generator alone is `61,451` params (exact capacity match with the AE/VAE decoder).*

* **Why Autoencoders can't sample:** `ConvAE` achieved the sharpest reconstructions (**`29.94 dB`**, `16/16` active dims), yet random `z ~ N(0, I)` samples fell straight into unregularized latent holes (**`FD = 3.40`**, **`0.0%` ball presence**, blank green mud).
* **Posterior collapse on `β`-VAE:** Cranking `β` from `0.25 → 1.0 → 25.0` drove active latent dims down **`14/16 → 8/16 → 3/16`**, KL down **`22.6 → 11.9 → 3.0 nats`**, and PSNR down **`29.27 → 27.13 → 22.19 dB`**. Notice the metric trap: `β=25` lowered `FD_spatial` (`0.21`) and raised `ball_presence` (`96.5%`) *only* by collapsing onto blurry average blobs (`sharpness = 0.10`).
* **Why `WGAN-GP` won overall:** While vanilla `DCGAN` suffered discriminator overpowering (`D_last = 0.167`, `G_last = 2.403`, noisy mottled turf artifacts), `WGAN-GP` pinned critic input-gradient norms cleanly near `1.0` (`gnorm_last = 1.100`), achieving **`FD_spatial = 0.08`** (**`3.1×` lower** than DCGAN, **`5.1×` lower** than `VAE β=1.0`), **`0.98` diversity**, and **`97.5%` ball presence**.

![Autoencoder vs beta-VAE Reconstructions and Interpolation](figures/10_ae_vs_vae_beta_and_interp.png)

![DCGAN vs WGAN-GP Training Dynamics and Prior Samples](figures/11_gan_training_and_samples.png)

![Generative Model Tradeoff Benchmark](figures/12_generative_tradeoff_benchmark.png)

*(Exact values are synced directly against `results/part4_generative_results.json`.)*

---

## Reproducing Locally

```bash
# 1. Create CPU venv and install package + PyTorch CPU
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run offline unit tests (all 29 tests across Parts 1–4)
pytest -v

# 3. Run each CPU lab independently (~4–8 minutes each)
python scripts/run_part1_tabular_lab.py
python -u scripts/run_part2_vision_cnn_lab.py
python -u scripts/run_part3_transformer_lab.py
python -u scripts/run_part4_generative_lab.py
```

## Key Source Files
* `src/dl_lab/data.py` — Leak-free OpenML `adult` loader, `TabularDataset`, and offline test bundle
* `src/dl_lab/tabular_net.py` — `get_activation`, `init_linear_for_activation`, `EntityEmbeddingEncoder`, `PlainMLP`, `ResidualTabularBlock`, `TabularResNet`
* `src/dl_lab/diagnostics.py` — Forward/backward PyTorch hooks (`ActivationAndGradientTracker`), calibration metrics, temperature scaling
* `src/dl_lab/trainer.py` — Clean tabular training loop with `AdamW`, cosine LR, gradient clipping, early stopping
* `src/dl_lab/cv_data.py` — Self-contained `64×64` tee-box crop simulator (`cv-monocular-metrology` physics) and `KeypointCropDataset`
* `src/dl_lab/cv_baseline.py` — Adapted classical OpenCV sub-pixel ball-rim + wood-vs-turf localizer
* `src/dl_lab/vision_net.py` — `compute_receptive_field`, `SpatialSoftArgmax2d`, `ConvResBlock`, `FlattenedMLP`, `DirectCoordCNN`, `ShallowHeatmapCNN`, `EncoderDecoderHeatmapCNN`
* `src/dl_lab/cv_trainer.py` — Keypoint + KL-heatmap CPU trainer and single-crop latency evaluator
* `src/dl_lab/transformer_net.py` — Pure-PyTorch `MultiHeadSelfAttention`, `TransformerBlock`, `make_2d_sincos_pos_embed`, `run_scaling_micro_experiment`, `MiniViTHeatmap`
* `src/dl_lab/transformer_trainer.py` — Warmup+cosine trainer with Epoch-1 block gradient norm and attention-entropy hooks
* `src/dl_lab/generative_net.py` — `ConvAutoencoder`, `ConvVAE` (reparameterization + ELBO), `DCGANGenerator`, `DCGANDiscriminator`, `WGANCritic`, `compute_gradient_penalty`
* `src/dl_lab/generative_trainer.py` — `FD_spatial`, sharpness/diversity/ball-presence metrics, and AE/VAE/DCGAN/WGAN-GP trainers
