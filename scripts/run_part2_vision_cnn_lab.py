"""Run Series 6 Part 2: Vision CNNs From Scratch vs. Classical OpenCV Sub-Pixel Localizer (CPU)."""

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

from dl_lab.cv_baseline import ClassicalPrediction, evaluate_classical_baseline  # noqa: E402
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
from dl_lab.vision_net import (  # noqa: E402
    DirectCoordCNN,
    EncoderDecoderHeatmapCNN,
    FlattenedMLP,
    ShallowHeatmapCNN,
    compute_receptive_field,
)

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


def _select_xray_samples(
    test_clean: list[CropSample],
    test_hard: list[CropSample],
    test_ood: list[CropSample],
    classical_hard: list[ClassicalPrediction],
) -> list[tuple[str, CropSample]]:
    """Pick 4 diverse, visually instructive crops for the feature-map & heatmap X-ray grid."""
    chosen: list[tuple[str, CropSample]] = []

    # 1. Clean Natural Wood (In-Dist)
    chosen.append(("Clean Wood\n(In-Dist)", test_clean[0]))

    # 2. Hard painted/non-wood tee where classical OpenCV has a large tee_base error
    best_nonwood_idx = None
    best_err = -1.0
    for idx, (s, pred) in enumerate(zip(test_hard, classical_hard)):
        if s.tee_style in {"white_plastic", "light_gray"}:
            err = float(np.linalg.norm(pred.keypoints_xy[2] - s.keypoints_xy[2]))
            if err > best_err:
                best_err = err
                best_nonwood_idx = idx
    if best_nonwood_idx is None:
        best_nonwood_idx = 0
    s2 = test_hard[best_nonwood_idx]
    chosen.append((f"Hard: {s2.tee_style.replace('_', ' ').title()}\n+ Shadow", s2))

    # 3. Hard sky-blue or pale-yellow painted tee (or worst remaining hard sample)
    best_color_idx = None
    best_err = -1.0
    for idx, (s, pred) in enumerate(zip(test_hard, classical_hard)):
        if idx == best_nonwood_idx:
            continue
        if s.tee_style in {"sky_blue", "pale_yellow"}:
            err = float(np.linalg.norm(pred.keypoints_xy[2] - s.keypoints_xy[2]))
            if err > best_err:
                best_err = err
                best_color_idx = idx
    if best_color_idx is None:
        best_color_idx = 1 if len(test_hard) > 1 else 0
    s3 = test_hard[best_color_idx]
    chosen.append((f"Hard: {s3.tee_style.replace('_', ' ').title()}\n+ Blur/Shadow", s3))

    # 4. OOD Shifted crop (clearly off-center horizontally)
    ood_idx = 0
    best_dist = -1.0
    for idx, s in enumerate(test_ood):
        if s.regime == "hard" and s.tee_style == "natural_wood":
            d = abs(float(s.keypoints_xy[0, 0]) - 31.5)
            if d > best_dist:
                best_dist = d
                ood_idx = idx
    if best_dist < 0:
        ood_idx = int(np.argmax([abs(float(s.keypoints_xy[0, 0]) - 31.5) for s in test_ood]))
    s4 = test_ood[ood_idx]
    chosen.append((f"OOD Shift\n(cx={s4.keypoints_xy[0,0]:.1f} px)", s4))
    return chosen


def _plot_fig04_inductive_bias(summary_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)

    labels = [r["short_label"] for r in summary_rows]
    x = np.arange(len(labels))
    w = 0.36
    in_dist_errs = [r["metrics_mixed_indist"]["mean_kp_err_px"] for r in summary_rows]
    ood_errs = [r["metrics_ood_shift"]["mean_kp_err_px"] for r in summary_rows]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, in_dist_errs, width=w, color="#1f4e79", label="In-Dist (cx in [26, 38])")
    b2 = ax.bar(x + w / 2, ood_errs, width=w, color="#c0392b", alpha=0.88, label="OOD Shift (cx in [18,23] or [41,46])")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.14,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#222222",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean Keypoint Error (px, lower is better)")
    ax.set_title("A. Translation Equivariance Test: In-Dist vs. OOD Shift", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylim(0, max(max(ood_errs), max(in_dist_errs)) * 1.24)
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)

    # Panel B: Parameters (log scale) vs. OOD Shift Mean KP Error for neural models
    ax2 = axes[1]
    neural = [r for r in summary_rows if r["params"] > 0]
    palette = ["#c0392b", "#d97706", "#7c3aed", "#0284c7", "#15803d"]
    label_offsets = {
        "FlattenedMLP": (-12, -26, "right"),
        "DirectCoordCNN": (-14, 14, "right"),
        "ShallowHeatmapCNN": (12, 22, "left"),
        "EncDec (No Skips)": (-18, 14, "right"),
        "UNet Heatmap": (16, 16, "left"),
    }
    for idx, r in enumerate(neural):
        px = r["params"]
        py = r["metrics_ood_shift"]["mean_kp_err_px"]
        ax2.scatter(px, py, s=155, color=palette[idx % len(palette)], edgecolor="white", linewidth=1.2, zorder=4)
        short = r["short_label"].replace("\n", " ")
        key = r["model_key"]
        dx, dy, ha = label_offsets.get(key, (10, 8, "left"))
        rf_txt = f"RF={r['receptive_field_px']}px" if r["receptive_field_px"] > 0 else "No Conv"
        p_txt = f"{px:,}" if px < 1000 else f"{px/1e3:.0f}K"
        ax2.annotate(
            f"{short}\n({p_txt}, {rf_txt})",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            ha=ha,
            va="center",
            fontweight="bold",
            color="#222222",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.9, "shrinkA": 2, "shrinkB": 6},
        )
    # Dashed horizontal reference for Classical OpenCV OOD error
    cv_row = next(r for r in summary_rows if r["params"] == 0)
    cv_ood = cv_row["metrics_ood_shift"]["mean_kp_err_px"]
    ax2.axhline(cv_ood, color="#475569", linestyle=":", linewidth=1.5, zorder=2)
    ax2.text(
        2.6e5,
        cv_ood + 0.18,
        f"Classical OpenCV (0 params): {cv_ood:.2f} px",
        fontsize=7.7,
        color="#334155",
        fontstyle="italic",
        ha="left",
        va="bottom",
    )
    ax2.set_xscale("log")
    ax2.set_xlim(350, 4.5e6)
    ax2.set_ylim(-0.55, max(r["metrics_ood_shift"]["mean_kp_err_px"] for r in neural) * 1.24)
    ax2.set_xlabel("Trainable Parameters (log scale)")
    ax2.set_ylabel("OOD Shift Mean Keypoint Error (px)")
    ax2.set_title("B. Parameter Efficiency vs. Spatial Generalization", fontsize=11, fontweight="bold", pad=10)

    fig.suptitle(
        "Inductive Bias Matters: Why Convolutions + Soft-Argmax Beat Flattened MLPs & GlobalAvgPool",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig05_xray(
    unet_model: EncoderDecoderHeatmapCNN,
    xray_items: list[tuple[str, CropSample]],
    out_path: Path,
) -> None:
    from dl_lab.cv_baseline import predict_classical_crop

    ds = KeypointCropDataset([s for _, s in xray_items], augment_hflip=False)
    unet_model.eval()
    with torch.no_grad():
        out = unet_model(ds.images)
        pred_coords = out["coords"].cpu().numpy()
        heatmaps = out["heatmaps"].cpu().numpy()  # (4, 3, 64, 64)
        stage1 = out["stage1_feat"].cpu().numpy()  # (4, C, 64, 64)

    fig, axes = plt.subplots(4, 3, figsize=(10.6, 12.6), dpi=160)
    col_titles = [
        "64×64 Crop + Keypoints\n(GT / OpenCV / UNet)",
        "Stage-1 Learned Feature Map\n(Highest-Variance 3×3 Filter)",
        "Predicted 2D Soft-Argmax Heatmaps\n(R=Top, G=Bottom, B=Tee Base)",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10.2, fontweight="bold", pad=10)

    for row, (row_label, sample) in enumerate(xray_items):
        img_rgb = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB)
        gt = sample.keypoints_xy
        cv_pred = predict_classical_crop(sample.image_bgr)
        cnn_kp = pred_coords[row]

        err_cv = float(np.mean(np.linalg.norm(cv_pred.keypoints_xy - gt, axis=1)))
        err_cnn = float(np.mean(np.linalg.norm(cnn_kp - gt, axis=1)))

        # Col 0: Crop + Overlays
        ax0 = axes[row, 0]
        ax0.imshow(img_rgb, interpolation="nearest")
        ax0.scatter(gt[:, 0], gt[:, 1], s=72, facecolors="none", edgecolors="#22c55e", linewidths=1.8, zorder=4)
        ax0.scatter(cv_pred.keypoints_xy[:, 0], cv_pred.keypoints_xy[:, 1], s=50, c="#f97316", marker="x", linewidths=1.9, zorder=5)
        ax0.scatter(cnn_kp[:, 0], cnn_kp[:, 1], s=56, c="#06b6d4", marker="+", linewidths=1.9, zorder=6)
        ax0.text(
            2.0,
            61.5,
            f"CV {err_cv:.2f}px | CNN {err_cnn:.2f}px",
            fontsize=7.3,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#0f172a", "alpha": 0.80, "edgecolor": "none"},
        )
        ax0.set_ylabel(row_label, fontsize=9.0, fontweight="bold", labelpad=8)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Col 1: Highest-variance Stage-1 feature map
        ax1 = axes[row, 1]
        fmap = stage1[row]
        vars_ch = fmap.reshape(fmap.shape[0], -1).var(axis=1)
        best_ch = int(np.argmax(vars_ch))
        ax1.imshow(fmap[best_ch], cmap="magma", interpolation="nearest")
        ax1.text(
            2.0,
            61.5,
            f"ch #{best_ch}",
            fontsize=7.3,
            color="white",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#0f172a", "alpha": 0.65, "edgecolor": "none"},
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Col 2: RGB 3-channel predicted heatmaps normalized per channel
        ax2 = axes[row, 2]
        hm = heatmaps[row]  # (3, 64, 64)
        hm_rgb = np.zeros((64, 64, 3), dtype=np.float32)
        for k in range(3):
            h_k = hm[k]
            h_max = float(np.max(h_k))
            hm_rgb[:, :, k] = h_k / max(1e-8, h_max)
        ax2.imshow(np.clip(hm_rgb, 0.0, 1.0), interpolation="nearest")
        ax2.scatter(gt[:, 0], gt[:, 1], s=42, facecolors="none", edgecolors="white", linewidths=1.0, alpha=0.85)
        ax2.set_xticks([])
        ax2.set_yticks([])

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Ground Truth", markerfacecolor="none", markeredgecolor="#22c55e", markeredgewidth=1.8, markersize=7.5),
        Line2D([0], [0], marker="x", color="w", label="Classical OpenCV", markeredgecolor="#f97316", markeredgewidth=1.8, markersize=7.5),
        Line2D([0], [0], marker="+", color="w", label="UNet CNN Soft-Argmax", markeredgecolor="#06b6d4", markeredgewidth=1.8, markersize=8.0),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 0.008))
    fig.suptitle(
        "Inside the UNet Keypoint-Heatmap CNN: Learned Edge Filters & Sub-Pixel Probability Maps",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.032, 1, 0.96])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig06_clean_vs_hard(summary_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=160)

    # Focus comparison for Panel A
    focus_keys = ["Classical OpenCV", "DirectCoordCNN", "EncDec (No Skips)", "UNet Heatmap"]
    focus_rows = [next(r for r in summary_rows if r["model_key"] == k) for k in focus_keys]
    f_labels = [r["short_label"] for r in focus_rows]
    x = np.arange(len(f_labels))
    w = 0.36
    clean_mae = [r["metrics_clean"]["height_mae_in"] for r in focus_rows]
    hard_mae = [r["metrics_hard"]["height_mae_in"] for r in focus_rows]

    ax0 = axes[0]
    b1 = ax0.bar(x - w / 2, clean_mae, width=w, color="#0284c7", label="Clean Wood")
    b2 = ax0.bar(x + w / 2, hard_mae, width=w, color="#dc2626", alpha=0.88, label="Hard Nuisance")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, val + 0.007, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(f_labels, fontsize=7.8)
    ax0.set_ylabel("Physical Height MAE (in, lower is better)")
    ax0.set_title("A. Height MAE: Clean vs. Hard Regime", fontsize=10.5, fontweight="bold", pad=10)
    ax0.set_ylim(0, max(max(clean_mae), max(hard_mae)) * 1.25)
    ax0.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel B: Per-keypoint error on Hard Nuisance (Classical OpenCV vs UNet Heatmap)
    ax1 = axes[1]
    cv_row = next(r for r in summary_rows if r["model_key"] == "Classical OpenCV")
    unet_row = next(r for r in summary_rows if r["model_key"] == "UNet Heatmap")
    kps = ["ball_top", "ball_bottom", "tee_base"]
    kp_labels = ["Ball Top", "Ball Bottom", "Tee Base"]
    xk = np.arange(len(kps))
    cv_kp = [cv_row["metrics_hard"]["per_kp_err_px"][k] for k in kps]
    un_kp = [unet_row["metrics_hard"]["per_kp_err_px"][k] for k in kps]
    b_cv = ax1.bar(xk - w / 2, cv_kp, width=w, color="#f97316", label="Classical OpenCV")
    b_un = ax1.bar(xk + w / 2, un_kp, width=w, color="#15803d", label="UNet Heatmap (Skips)")
    for bars in (b_cv, b_un):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xk)
    ax1.set_xticklabels(kp_labels, fontsize=8.8)
    ax1.set_ylabel("Mean Error on Hard Crops (px)")
    ax1.set_title("B. Hard Regime Error by Keypoint", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(max(cv_kp), max(un_kp)) * 1.24)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)

    # Panel C: Single-crop CPU inference latency (all 6 models)
    ax2 = axes[2]
    all_labels = [r["short_label"].replace("\n", " ") for r in summary_rows]
    lats = [r["metrics_hard"]["inference_ms_per_crop"] for r in summary_rows]
    y_pos = np.arange(len(all_labels))
    bar_cols = ["#f97316" if r["params"] == 0 else ("#15803d" if r["model_key"] == "UNet Heatmap" else "#1f4e79") for r in summary_rows]
    bars = ax2.barh(y_pos, lats, color=bar_cols, alpha=0.90)
    for bar, val in zip(bars, lats):
        ax2.text(val + max(lats) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ms", va="center", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(all_labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Single-Crop CPU Latency (ms / crop)")
    ax2.set_title("C. CPU Inference Latency (batch=1)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(lats) * 1.28)

    fig.suptitle(
        "Honest Head-to-Head: Classical OpenCV vs. Learned PyTorch CNNs (Clean Wood vs. Hard Broadcast Nuisances)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _merge_mixed_metrics(m_clean: dict, m_hard: dict) -> dict:
    """Exact 50/50 combination of clean + hard in-dist test splits."""
    return {
        "mean_kp_err_px": 0.5 * (m_clean["mean_kp_err_px"] + m_hard["mean_kp_err_px"]),
        "height_mae_in": 0.5 * (m_clean["height_mae_in"] + m_hard["height_mae_in"]),
    }


def main() -> None:
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Generating deterministic 64x64 metrology datasets...", flush=True)
    train_samples = generate_crop_dataset(1200, clean_frac=0.5, shift_mode="in_dist", seed=101)
    val_samples = generate_crop_dataset(250, clean_frac=0.5, shift_mode="in_dist", seed=202)
    test_clean = generate_crop_dataset(300, clean_frac=1.0, shift_mode="in_dist", seed=303)
    test_hard = generate_crop_dataset(300, clean_frac=0.0, shift_mode="in_dist", seed=404)
    test_ood = generate_crop_dataset(300, clean_frac=0.5, shift_mode="ood_shift", seed=505)

    train_ds = KeypointCropDataset(train_samples, augment_hflip=True, seed=42)
    val_ds = KeypointCropDataset(val_samples, augment_hflip=False)

    print("2/4 Evaluating Classical OpenCV sub-pixel baseline...", flush=True)
    cv_clean, _ = evaluate_classical_baseline(test_clean)
    cv_hard, cv_hard_preds = evaluate_classical_baseline(test_hard)
    cv_ood, _ = evaluate_classical_baseline(test_ood)
    print(
        f"  OpenCV -> Clean: {cv_clean['mean_kp_err_px']:.2f}px / {cv_clean['height_mae_in']:.3f}in (det={cv_clean['detection_rate']:.1%}) | "
        f"Hard: {cv_hard['mean_kp_err_px']:.2f}px / {cv_hard['height_mae_in']:.3f}in (det={cv_hard['detection_rate']:.1%}) | "
        f"OOD: {cv_ood['mean_kp_err_px']:.2f}px",
        flush=True,
    )

    summary_rows: list[dict] = [
        {
            "model_key": "Classical OpenCV",
            "model_name": "Classical OpenCV Sub-Pixel",
            "short_label": "Classical\nOpenCV",
            "params": 0,
            "receptive_field_px": 0,
            "train_seconds": 0.0,
            "best_epoch": 0,
            "best_val_kp_err_px": None,
            "metrics_clean": cv_clean,
            "metrics_hard": cv_hard,
            "metrics_mixed_indist": _merge_mixed_metrics(cv_clean, cv_hard),
            "metrics_ood_shift": cv_ood,
        }
    ]

    model_specs = [
        (
            "FlattenedMLP",
            "FlattenedMLP (12,288 -> 128 -> 128)",
            "Flattened\nMLP",
            lambda: FlattenedMLP(hidden_dim=128),
            VisionTrainConfig(epochs=15, batch_size=64, lr=2.5e-3, seed=42),
        ),
        (
            "DirectCoordCNN",
            "DirectCoordCNN (ConvRes + GlobalAvgPool)",
            "DirectCoord\nCNN (GAP)",
            lambda: DirectCoordCNN(base_ch=8),
            VisionTrainConfig(epochs=15, batch_size=64, lr=3.5e-3, seed=42),
        ),
        (
            "ShallowHeatmapCNN",
            "ShallowHeatmapCNN (2-Conv + Soft-Argmax)",
            "Shallow\nHeatmap",
            lambda: ShallowHeatmapCNN(base_ch=8),
            VisionTrainConfig(epochs=15, batch_size=64, lr=4.0e-3, seed=42),
        ),
        (
            "EncDec (No Skips)",
            "EncoderDecoderHeatmapCNN (No Skips)",
            "Enc-Dec\n(No Skips)",
            lambda: EncoderDecoderHeatmapCNN(base_ch=8, use_skips=False),
            VisionTrainConfig(epochs=15, batch_size=64, lr=3.5e-3, seed=42),
        ),
        (
            "UNet Heatmap",
            "UNetHeatmapCNN (ResBlocks + Skips + Soft-Argmax)",
            "UNet Heatmap\n(Skips)",
            lambda: EncoderDecoderHeatmapCNN(base_ch=8, use_skips=True),
            VisionTrainConfig(epochs=15, batch_size=64, lr=3.5e-3, seed=42),
        ),
    ]

    unet_trained: EncoderDecoderHeatmapCNN | None = None
    print("3/4 Training 5 PyTorch models on CPU...", flush=True)
    for key, name, short, factory, cfg in model_specs:
        torch.manual_seed(cfg.seed)
        model = factory()
        n_params = count_trainable_params(model)
        rf_px = compute_receptive_field(model.encoder_rf_spec) if model.encoder_rf_spec else 0
        print(f"  Training {key} ({n_params:,} params, RF={rf_px}px)...", flush=True)
        tr_res = train_vision_model(model, train_ds, val_ds, config=cfg)

        m_clean = evaluate_vision_model(model, test_clean)
        m_hard = evaluate_vision_model(model, test_hard)
        m_ood = evaluate_vision_model(model, test_ood)

        print(
            f"    done in {tr_res.train_seconds:.1f}s (best ep {tr_res.best_epoch}) | "
            f"Clean: {m_clean['mean_kp_err_px']:.2f}px / {m_clean['height_mae_in']:.3f}in | "
            f"Hard: {m_hard['mean_kp_err_px']:.2f}px / {m_hard['height_mae_in']:.3f}in | "
            f"OOD: {m_ood['mean_kp_err_px']:.2f}px",
            flush=True,
        )
        summary_rows.append(
            {
                "model_key": key,
                "model_name": name,
                "short_label": short,
                "params": int(n_params),
                "receptive_field_px": int(rf_px),
                "train_seconds": float(tr_res.train_seconds),
                "best_epoch": int(tr_res.best_epoch),
                "best_val_kp_err_px": float(tr_res.best_val_kp_err_px),
                "train_losses": [float(v) for v in tr_res.train_losses],
                "val_kp_errs_px": [float(v) for v in tr_res.val_kp_errs_px],
                "metrics_clean": m_clean,
                "metrics_hard": m_hard,
                "metrics_mixed_indist": _merge_mixed_metrics(m_clean, m_hard),
                "metrics_ood_shift": m_ood,
            }
        )
        if key == "UNet Heatmap":
            unet_trained = model

    assert unet_trained is not None

    print("4/4 Saving JSON results, markdown summary, and 3 diagnostic figures...")
    results_payload = {
        "dataset": {
            "name": "Synthetic 64x64 Tee-Box Metrology Crops (cv-monocular-metrology physics)",
            "crop_size": 64,
            "elevation_deg": DEFAULT_ELEVATION_DEG,
            "train_rows": len(train_samples),
            "val_rows": len(val_samples),
            "test_clean_rows": len(test_clean),
            "test_hard_rows": len(test_hard),
            "test_ood_shift_rows": len(test_ood),
            "hard_nonwood_frac": float(
                np.mean([1.0 if s.tee_style != "natural_wood" else 0.0 for s in test_hard])
            ),
        },
        "models": summary_rows,
        "total_runtime_seconds": float(time.perf_counter() - t_total),
    }
    json_path = RESULTS_DIR / "part2_vision_cnn_results.json"
    json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Part 2 Vision CNN Lab Summary",
        "",
        f"Total runtime: {results_payload['total_runtime_seconds']:.1f}s (CPU)",
        "",
        "| Model | Params | RF (px) | Clean KP (px) | Clean H MAE (in) | Hard KP (px) | Hard H MAE (in) | OOD Shift KP (px) | CPU ms/crop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        rf_str = f"{r['receptive_field_px']}" if r["receptive_field_px"] > 0 else "—"
        md_lines.append(
            f"| {r['model_name']} | {r['params']:,} | {rf_str} "
            f"| {r['metrics_clean']['mean_kp_err_px']:.2f} | {r['metrics_clean']['height_mae_in']:.3f} "
            f"| {r['metrics_hard']['mean_kp_err_px']:.2f} | {r['metrics_hard']['height_mae_in']:.3f} "
            f"| {r['metrics_ood_shift']['mean_kp_err_px']:.2f} | {r['metrics_hard']['inference_ms_per_crop']:.2f} |"
        )
    (RESULTS_DIR / "part2_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _plot_fig04_inductive_bias(summary_rows, FIGURES_DIR / "04_cnn_inductive_bias_and_shift.png")
    xray_items = _select_xray_samples(test_clean, test_hard, test_ood, cv_hard_preds)
    _plot_fig05_xray(unet_trained, xray_items, FIGURES_DIR / "05_cnn_heatmaps_and_feature_maps.png")
    _plot_fig06_clean_vs_hard(summary_rows, FIGURES_DIR / "06_cnn_vs_opencv_clean_vs_hard.png")
    print(f"Completed cleanly in {results_payload['total_runtime_seconds']:.1f}s -> {json_path}")


if __name__ == "__main__":
    main()
