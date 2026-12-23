"""Run Series 6 Part 3: Transformers & Mini-ViT From Scratch vs. UNet CNN on CPU."""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from dl_lab.cv_data import (  # noqa: E402
    DEFAULT_ELEVATION_DEG,
    CropSample,
    KeypointCropDataset,
    generate_crop_dataset,
)
from dl_lab.cv_trainer import (  # noqa: E402
    VisionTrainConfig,
    count_trainable_params,
    evaluate_vision_model,
    train_vision_model,
)
from dl_lab.transformer_net import (  # noqa: E402
    MiniViTHeatmap,
    run_scaling_micro_experiment,
)
from dl_lab.transformer_trainer import train_transformer_model  # noqa: E402
from dl_lab.vision_net import EncoderDecoderHeatmapCNN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _plot_fig07_scaling_and_prenorm(
    scaling_rows: list[dict],
    ablations: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=160)

    # Panel A: Analytical 1/sqrt(d_k) entropy collapse
    dks = sorted({r["d_k"] for r in scaling_rows})
    ent_u = [next(r["normalized_entropy"] for r in scaling_rows if r["d_k"] == d and not r["scale_qk"]) for d in dks]
    ent_s = [next(r["normalized_entropy"] for r in scaling_rows if r["d_k"] == d and r["scale_qk"]) for d in dks]
    ax0 = axes[0]
    ax0.plot(dks, ent_s, marker="o", linewidth=2.2, color="#15803d", label="Scaled (1 / √d_k)")
    ax0.plot(dks, ent_u, marker="s", linewidth=2.2, color="#dc2626", label="Unscaled (Q Kᵀ)")
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(dks)
    ax0.set_xticklabels([str(d) for d in dks])
    ax0.set_ylim(0.0, 1.05)
    ax0.set_xlabel("Head Dimension d_k (log₂ scale)")
    ax0.set_ylabel("Normalized Attention Entropy [0–1]")
    ax0.set_title("A. Softmax Entropy Collapse\n(Analytical Q, K ~ N(0, 1))", fontsize=10.2, fontweight="bold", pad=10)
    ax0.annotate(
        f"{ent_u[-1]:.3f}\n({100*(1-ent_u[-1]):.0f}% collapsed)",
        xy=(dks[-1], ent_u[-1]),
        xytext=(-14, 24),
        textcoords="offset points",
        ha="right",
        fontsize=7.6,
        fontweight="bold",
        color="#dc2626",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
    )
    ax0.annotate(
        f"{ent_s[-1]:.3f}",
        xy=(dks[-1], ent_s[-1]),
        xytext=(-8, -18),
        textcoords="offset points",
        ha="right",
        fontsize=7.8,
        fontweight="bold",
        color="#15803d",
    )
    ax0.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), frameon=True, fontsize=8.0)

    # Panel B: Live d_k=64 Scaled vs Unscaled validation curve
    ax1 = axes[1]
    sc_row = next(r for r in ablations if r["model_key"] == "Scaled QK (d_k=64)")
    un_row = next(r for r in ablations if r["model_key"] == "Unscaled QK (d_k=64)")
    eps = np.arange(1, len(sc_row["val_kp_errs_px"]) + 1)
    ax1.plot(eps, sc_row["val_kp_errs_px"], marker="o", markersize=3.8, linewidth=2.1, color="#15803d", label=f"Scaled (best {sc_row['best_val_kp_err_px']:.2f} px)")
    ax1.plot(eps, un_row["val_kp_errs_px"], marker="s", markersize=3.8, linewidth=2.1, color="#dc2626", label=f"Unscaled (best {un_row['best_val_kp_err_px']:.2f} px)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Mean KP Error (px)")
    ax1.set_title("B. Live Training: d_k=64, H=1\n(No Warmup, N=1,200)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(max(sc_row["val_kp_errs_px"]), max(un_row["val_kp_errs_px"])) * 1.15)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.9)

    # Panel C: Epoch-1 per-block gradient L2 norms (Pre-Norm vs Post-Norm, Depth=6, No Warmup)
    ax2 = axes[2]
    pre_row = next(r for r in ablations if r["model_key"] == "Pre-Norm (d=6)")
    post_row = next(r for r in ablations if r["model_key"] == "Post-Norm (d=6)")
    blk_idx = np.arange(1, len(pre_row["epoch1_block_grad_norms"]) + 1)
    ax2.plot(blk_idx, pre_row["epoch1_block_grad_norms"], marker="o", linewidth=2.2, color="#0284c7", label=f"Pre-Norm (best {pre_row['best_val_kp_err_px']:.2f} px)")
    ax2.plot(blk_idx, post_row["epoch1_block_grad_norms"], marker="^", linewidth=2.2, color="#d97706", label=f"Post-Norm (best {post_row['best_val_kp_err_px']:.2f} px)")
    ax2.set_xticks(blk_idx)
    ax2.set_xlabel("Transformer Block (1 = Early, 6 = Output)")
    ax2.set_ylabel("Epoch-1 Gradient L2 Norm")
    ax2.set_title("C. Pre-Norm vs. Post-Norm Gradients\n(Depth=6, No Warmup)", fontsize=10.2, fontweight="bold", pad=10)
    ymax = max(max(pre_row["epoch1_block_grad_norms"]), max(post_row["epoch1_block_grad_norms"]))
    ax2.set_ylim(0, ymax * 1.25)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.9)

    fig.suptitle(
        "Why Transformers Work: 1/√d_k Attention Scaling & Pre-Norm Residual Highways",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig08_attention_xray(
    vit_model: MiniViTHeatmap,
    samples: list[CropSample],
    out_path: Path,
) -> None:
    ds = KeypointCropDataset(samples, augment_hflip=False)
    vit_model.eval()
    with torch.no_grad():
        out = vit_model(ds.images)
        coords = out["coords"].cpu().numpy()
        heatmaps = out["heatmaps"].cpu().numpy()  # (N, 3, 64, 64)
        attn_l1 = out["attn_maps"][0].mean(dim=1).cpu().numpy()  # (N, 64, 64) avg across heads
        attn_last = out["attn_maps"][-1].mean(dim=1).cpu().numpy()

    fig, axes = plt.subplots(3, 4, figsize=(13.2, 9.6), dpi=160)
    col_titles = [
        "64×64 Crop + Keypoints\n(GT / Mini-ViT)",
        "Layer-1 Attention\n(from tee_base patch)",
        "Final-Layer Attention\n(from tee_base patch)",
        "Predicted 2D Heatmaps\n(R=Top, G=Bot, B=Base)",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10.0, fontweight="bold", pad=10)

    row_labels = [
        "Clean Wood\n(In-Dist)",
        "Hard: Painted Tee\n+ Shadow",
        "OOD Shift\n(Off-Center)",
    ]
    for row, (label, sample) in enumerate(zip(row_labels, samples)):
        img_rgb = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB)
        gt = sample.keypoints_xy
        pred = coords[row]
        err = float(np.mean(np.linalg.norm(pred - gt, axis=1)))

        # Patch token index (0..63) holding ground-truth tee_base (kp2)
        px_idx = int(np.clip(gt[2, 0] // 8, 0, 7))
        py_idx = int(np.clip(gt[2, 1] // 8, 0, 7))
        tok_idx = py_idx * 8 + px_idx

        # Col 0: Crop + GT/ViT keypoints
        ax0 = axes[row, 0]
        ax0.imshow(img_rgb, interpolation="nearest")
        ax0.scatter(gt[:, 0], gt[:, 1], s=72, facecolors="none", edgecolors="#22c55e", linewidths=1.8, zorder=4)
        ax0.scatter(pred[:, 0], pred[:, 1], s=56, c="#06b6d4", marker="+", linewidths=1.9, zorder=5)
        ax0.text(
            2.0,
            61.5,
            f"ViT {err:.2f}px",
            fontsize=7.6,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#0f172a", "alpha": 0.80, "edgecolor": "none"},
        )
        ax0.set_ylabel(label, fontsize=9.0, fontweight="bold", labelpad=8)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Col 1 & 2: Upsampled 8x8 attention maps from tee_base query patch
        for col, attn_arr in ((1, attn_l1[row, tok_idx]), (2, attn_last[row, tok_idx])):
            ax_a = axes[row, col]
            amap = attn_arr.reshape(8, 8)
            amap_up = cv2.resize(amap.astype(np.float32), (64, 64), interpolation=cv2.INTER_NEAREST)
            ax_a.imshow(img_rgb, interpolation="nearest", alpha=0.42)
            ax_a.imshow(amap_up, cmap="inferno", alpha=0.68, interpolation="nearest")
            rect = plt.Rectangle((px_idx * 8 - 0.5, py_idx * 8 - 0.5), 8, 8, fill=False, edgecolor="#38bdf8", linewidth=1.8)
            ax_a.add_patch(rect)
            ax_a.set_xticks([])
            ax_a.set_yticks([])

        # Col 3: RGB predicted soft-argmax heatmaps
        ax3 = axes[row, 3]
        hm = heatmaps[row]
        hm_rgb = np.zeros((64, 64, 3), dtype=np.float32)
        for k in range(3):
            hm_rgb[:, :, k] = hm[k] / max(1e-8, float(np.max(hm[k])))
        ax3.imshow(np.clip(hm_rgb, 0.0, 1.0), interpolation="nearest")
        ax3.scatter(gt[:, 0], gt[:, 1], s=42, facecolors="none", edgecolors="white", linewidths=1.0, alpha=0.85)
        ax3.set_xticks([])
        ax3.set_yticks([])

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Ground Truth", markerfacecolor="none", markeredgecolor="#22c55e", markeredgewidth=1.8, markersize=7.5),
        Line2D([0], [0], marker="+", color="w", label="Mini-ViT Soft-Argmax", markeredgecolor="#06b6d4", markeredgewidth=1.8, markersize=8.0),
        Line2D([0], [0], marker="s", color="w", label="Query Patch (tee_base)", markerfacecolor="none", markeredgecolor="#38bdf8", markeredgewidth=1.8, markersize=8.0),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Inside the Pure Mini-ViT: Global Patch Self-Attention From Layer 1 (Zero Spatial Convolutions)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.036, 1, 0.955])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig09_data_efficiency(data_eff: dict, pos_ablations: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=160)

    ns = data_eff["n_train_values"]
    vit_hard = [r["vit_hard_kp_px"] for r in data_eff["curve"]]
    cnn_hard = [r["unet_hard_kp_px"] for r in data_eff["curve"]]
    vit_ood = [r["vit_ood_kp_px"] for r in data_eff["curve"]]
    cnn_ood = [r["unet_ood_kp_px"] for r in data_eff["curve"]]

    # Panel A: Hard Nuisance data efficiency
    ax0 = axes[0]
    ax0.plot(ns, cnn_hard, marker="o", linewidth=2.3, color="#15803d", label="UNet CNN (36K params)")
    ax0.plot(ns, vit_hard, marker="s", linewidth=2.3, color="#7c3aed", label="Mini-ViT (98K params)")
    for n, yc, yv in zip(ns, cnn_hard, vit_hard):
        ax0.text(n, yc - 0.14 if yc > 0.35 else yc - 0.18, f"{yc:.2f}", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#15803d")
        ax0.text(n, yv + 0.14, f"{yv:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#7c3aed")
    ax0.set_xscale("log")
    ax0.set_xticks(ns)
    ax0.set_xticklabels([str(n) for n in ns])
    ax0.set_xlabel("Training Crops (log scale)")
    ax0.set_ylabel("Hard Nuisance Mean KP Error (px)")
    ax0.set_title("A. Data Efficiency: Hard Regime", fontsize=10.4, fontweight="bold", pad=10)
    ax0.set_ylim(-0.32, max(max(vit_hard), max(cnn_hard)) * 1.22)
    ax0.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel B: OOD Shift data efficiency
    ax1 = axes[1]
    ax1.plot(ns, cnn_ood, marker="o", linewidth=2.3, color="#15803d", label="UNet CNN (equivariant)")
    ax1.plot(ns, vit_ood, marker="s", linewidth=2.3, color="#dc2626", label="Mini-ViT (learned pos)")
    for n, yc, yv in zip(ns, cnn_ood, vit_ood):
        ax1.text(n, yc + 0.25 if yc < yv else yc - 0.25, f"{yc:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#15803d")
        ax1.text(n, yv + 0.26, f"{yv:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#dc2626")
    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlabel("Training Crops (log scale)")
    ax1.set_ylabel("OOD Shift Mean KP Error (px)")
    ax1.set_title("B. OOD Shift Generalization", fontsize=10.4, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(max(vit_ood), max(cnn_ood)) * 1.24)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel C: Positional Encoding Ablation (Clean vs Hard vs OOD Shift)
    ax2 = axes[2]
    p_labels = ["No Pos\nEmb", "Learned\nPos", "2D SinCos\nPos"]
    x = np.arange(len(p_labels))
    w = 0.26
    vals_clean = [r["metrics_clean"]["mean_kp_err_px"] for r in pos_ablations]
    vals_hard = [r["metrics_hard"]["mean_kp_err_px"] for r in pos_ablations]
    vals_ood = [r["metrics_ood_shift"]["mean_kp_err_px"] for r in pos_ablations]
    b1 = ax2.bar(x - w, vals_clean, width=w, color="#0284c7", label="Clean Wood")
    b2 = ax2.bar(x, vals_hard, width=w, color="#d97706", label="Hard Nuisance")
    b3 = ax2.bar(x + w, vals_ood, width=w, color="#dc2626", label="OOD Shift")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, fontsize=8.4)
    ax2.set_ylabel("Mean KP Error (px)")
    ax2.set_title("C. Positional Encoding Ablation\n(Mini-ViT, N=1,200)", fontsize=10.4, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(max(vals_clean), max(vals_hard), max(vals_ood)) * 1.38)
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.5)

    fig.suptitle(
        "The Inductive-Bias Tax: Mini-ViT vs. UNet CNN Data Efficiency & Positional Encodings (CPU)",
        fontsize=12.1,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Running analytical 1/sqrt(d_k) attention scaling experiment...", flush=True)
    scaling_rows = run_scaling_micro_experiment(d_k_values=(4, 8, 16, 32, 64, 128, 256))
    for d in (16, 64, 128, 256):
        u = next(r for r in scaling_rows if r["d_k"] == d and not r["scale_qk"])
        s = next(r for r in scaling_rows if r["d_k"] == d and r["scale_qk"])
        print(
            f"  d_k={d:3d} | unscaled ent={u['normalized_entropy']:.3f} maxW={u['mean_max_weight']:.3f} active={u['active_attn_frac']:.3f} qGrad={u['q_grad_norm']:.4f} "
            f"| scaled ent={s['normalized_entropy']:.3f} maxW={s['mean_max_weight']:.3f} active={s['active_attn_frac']:.3f} qGrad={s['q_grad_norm']:.4f}",
            flush=True,
        )

    print("2/5 Generating deterministic 64x64 metrology datasets...", flush=True)
    train_pool = generate_crop_dataset(1800, clean_frac=0.5, shift_mode="in_dist", seed=101)
    val_samples = generate_crop_dataset(250, clean_frac=0.5, shift_mode="in_dist", seed=202)
    test_clean = generate_crop_dataset(300, clean_frac=1.0, shift_mode="in_dist", seed=303)
    test_hard = generate_crop_dataset(300, clean_frac=0.0, shift_mode="in_dist", seed=404)
    test_ood = generate_crop_dataset(300, clean_frac=0.5, shift_mode="ood_shift", seed=505)

    train_1200_ds = KeypointCropDataset(train_pool[:1200], augment_hflip=True, seed=42)
    val_ds = KeypointCropDataset(val_samples, augment_hflip=False)

    print("3/5 Running 7 Mini-ViT architecture ablations (N=1,200)...", flush=True)
    ablation_specs = [
        ("No Pos Emb", lambda: MiniViTHeatmap(embed_dim=48, num_heads=4, depth=4, norm_mode="pre", pos_mode="none", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=3.0e-3, seed=42), 2),
        ("Learned Pos (Ref)", lambda: MiniViTHeatmap(embed_dim=48, num_heads=4, depth=4, norm_mode="pre", pos_mode="learned", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=3.0e-3, seed=42), 2),
        ("2D SinCos Pos", lambda: MiniViTHeatmap(embed_dim=48, num_heads=4, depth=4, norm_mode="pre", pos_mode="sin2d", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=3.0e-3, seed=42), 2),
        ("Unscaled QK (d_k=64)", lambda: MiniViTHeatmap(embed_dim=64, num_heads=1, depth=4, norm_mode="pre", pos_mode="learned", scale_qk=False), VisionTrainConfig(epochs=16, batch_size=64, lr=3.0e-3, seed=42), 0),
        ("Scaled QK (d_k=64)", lambda: MiniViTHeatmap(embed_dim=64, num_heads=1, depth=4, norm_mode="pre", pos_mode="learned", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=3.0e-3, seed=42), 0),
        ("Pre-Norm (d=6)", lambda: MiniViTHeatmap(embed_dim=48, num_heads=4, depth=6, norm_mode="pre", pos_mode="learned", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=4.0e-3, seed=42), 0),
        ("Post-Norm (d=6)", lambda: MiniViTHeatmap(embed_dim=48, num_heads=4, depth=6, norm_mode="post", pos_mode="learned", scale_qk=True), VisionTrainConfig(epochs=16, batch_size=64, lr=4.0e-3, seed=42), 0),
    ]

    ablations: list[dict] = []
    ref_vit_model: MiniViTHeatmap | None = None
    for key, factory, cfg, warmup in ablation_specs:
        torch.manual_seed(cfg.seed)
        model = factory()
        n_params = count_trainable_params(model)
        print(f"  Training {key} ({n_params:,} params, ep={cfg.epochs}, warmup={warmup})...", flush=True)
        hist = train_transformer_model(model, train_1200_ds, val_ds, config=cfg, warmup_epochs=warmup)
        m_clean = evaluate_vision_model(model, test_clean)
        m_hard = evaluate_vision_model(model, test_hard)
        m_ood = evaluate_vision_model(model, test_ood)
        print(
            f"    done in {hist['train_seconds']:.1f}s (best ep {hist['best_epoch']}) | "
            f"Clean: {m_clean['mean_kp_err_px']:.2f}px | Hard: {m_hard['mean_kp_err_px']:.2f}px | "
            f"OOD: {m_ood['mean_kp_err_px']:.2f}px | ent1={hist['epoch1_attn_entropy']:.3f}",
            flush=True,
        )
        ablations.append(
            {
                "model_key": key,
                "params": int(n_params),
                "warmup_epochs": int(warmup),
                **hist,
                "metrics_clean": m_clean,
                "metrics_hard": m_hard,
                "metrics_ood_shift": m_ood,
            }
        )
        if key == "Learned Pos (Ref)":
            ref_vit_model = model

    assert ref_vit_model is not None

    print("4/5 Running Mini-ViT vs. UNet CNN data-efficiency sweep (N={100, 300, 900, 1800})...", flush=True)
    n_train_values = [100, 300, 900, 1800]
    curve: list[dict] = []
    for n in n_train_values:
        sub_ds = KeypointCropDataset(train_pool[:n], augment_hflip=True, seed=42)
        print(f"  N={n}...", flush=True)

        # Mini-ViT (Pre-Norm, Learned Pos, D=48, H=4, d=4)
        torch.manual_seed(42)
        vit = MiniViTHeatmap(embed_dim=48, num_heads=4, depth=4, norm_mode="pre", pos_mode="learned", scale_qk=True)
        vit_hist = train_transformer_model(
            vit,
            sub_ds,
            val_ds,
            config=VisionTrainConfig(epochs=16, batch_size=min(64, max(16, n // 4)), lr=3.0e-3, seed=42),
            warmup_epochs=2,
        )
        vm_clean = evaluate_vision_model(vit, test_clean)
        vm_hard = evaluate_vision_model(vit, test_hard)
        vm_ood = evaluate_vision_model(vit, test_ood)

        # UNet CNN (exact Part 2 model, base_ch=8, skips=True)
        torch.manual_seed(42)
        unet = EncoderDecoderHeatmapCNN(base_ch=8, use_skips=True)
        unet_hist = train_vision_model(
            unet,
            sub_ds,
            val_ds,
            config=VisionTrainConfig(epochs=8, batch_size=min(64, max(16, n // 4)), lr=3.5e-3, seed=42),
        )
        um_clean = evaluate_vision_model(unet, test_clean)
        um_hard = evaluate_vision_model(unet, test_hard)
        um_ood = evaluate_vision_model(unet, test_ood)

        print(
            f"    ViT ({vit_hist['train_seconds']:.1f}s): C={vm_clean['mean_kp_err_px']:.2f} H={vm_hard['mean_kp_err_px']:.2f} OOD={vm_ood['mean_kp_err_px']:.2f} | "
            f"UNet ({unet_hist.train_seconds:.1f}s): C={um_clean['mean_kp_err_px']:.2f} H={um_hard['mean_kp_err_px']:.2f} OOD={um_ood['mean_kp_err_px']:.2f}",
            flush=True,
        )
        curve.append(
            {
                "n_train": int(n),
                "vit_train_seconds": float(vit_hist["train_seconds"]),
                "vit_clean_kp_px": float(vm_clean["mean_kp_err_px"]),
                "vit_hard_kp_px": float(vm_hard["mean_kp_err_px"]),
                "vit_hard_mae_in": float(vm_hard["height_mae_in"]),
                "vit_ood_kp_px": float(vm_ood["mean_kp_err_px"]),
                "unet_train_seconds": float(unet_hist.train_seconds),
                "unet_clean_kp_px": float(um_clean["mean_kp_err_px"]),
                "unet_hard_kp_px": float(um_hard["mean_kp_err_px"]),
                "unet_hard_mae_in": float(um_hard["height_mae_in"]),
                "unet_ood_kp_px": float(um_ood["mean_kp_err_px"]),
            }
        )

    print("5/5 Saving JSON, summary markdown, and 3 figures...", flush=True)
    data_eff = {"n_train_values": n_train_values, "curve": curve}
    payload = {
        "dataset": {
            "name": "Synthetic 64x64 Tee-Box Metrology Crops (same splits as Part 2)",
            "elevation_deg": DEFAULT_ELEVATION_DEG,
            "ablation_train_rows": 1200,
            "val_rows": len(val_samples),
            "test_clean_rows": len(test_clean),
            "test_hard_rows": len(test_hard),
            "test_ood_shift_rows": len(test_ood),
        },
        "scaling_experiment": scaling_rows,
        "ablations": ablations,
        "data_efficiency": data_eff,
        "total_runtime_seconds": float(time.perf_counter() - t_total),
    }
    json_path = RESULTS_DIR / "part3_transformer_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Part 3 Transformer & Mini-ViT Lab Summary",
        "",
        f"Total runtime: {payload['total_runtime_seconds']:.1f}s (CPU)",
        "",
        "| Model | Params | Clean KP (px) | Hard KP (px) | Hard MAE (in) | OOD Shift KP (px) | CPU ms/crop |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablations:
        md_lines.append(
            f"| {r['model_key']} | {r['params']:,} | {r['metrics_clean']['mean_kp_err_px']:.2f} "
            f"| {r['metrics_hard']['mean_kp_err_px']:.2f} | {r['metrics_hard']['height_mae_in']:.3f} "
            f"| {r['metrics_ood_shift']['mean_kp_err_px']:.2f} | {r['metrics_hard']['inference_ms_per_crop']:.2f} |"
        )
    (RESULTS_DIR / "part3_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Pick 3 illustrative crops for the attention X-ray
    s_clean = test_clean[0]
    s_hard = next((s for s in test_hard if s.tee_style in {"white_plastic", "light_gray", "sky_blue"}), test_hard[0])
    s_ood = max(test_ood, key=lambda s: abs(float(s.keypoints_xy[0, 0]) - 31.5))

    pos_ablations = [
        next(r for r in ablations if r["model_key"] == "No Pos Emb"),
        next(r for r in ablations if r["model_key"] == "Learned Pos (Ref)"),
        next(r for r in ablations if r["model_key"] == "2D SinCos Pos"),
    ]
    _plot_fig07_scaling_and_prenorm(scaling_rows, ablations, FIGURES_DIR / "07_attention_scaling_and_prenorm.png")
    _plot_fig08_attention_xray(ref_vit_model, [s_clean, s_hard, s_ood], FIGURES_DIR / "08_vit_attention_maps_xray.png")
    _plot_fig09_data_efficiency(data_eff, pos_ablations, FIGURES_DIR / "09_vit_vs_cnn_data_efficiency.png")
    print(f"Completed cleanly in {payload['total_runtime_seconds']:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
