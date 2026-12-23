"""Run Part 1 controlled tabular DL ablations on real UCI Adult (48,842 rows, CPU)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dl_lab.data import load_adult_bundle
from dl_lab.diagnostics import compute_binary_metrics, fit_temperature_binary, sigmoid_np
from dl_lab.tabular_net import PlainMLP, TabularResNet
from dl_lab.trainer import TrainConfig, train_tabular_model


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
BLUE = "#2563EB"
RED = "#DC2626"
SLATE = "#64748B"


def _plot_activations(act_rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=200)

    names = [r["activation"] for r in act_rows]
    aucs = [r["roc_auc"] for r in act_rows]
    inact = [r["mean_inactive_pct"] for r in act_rows]
    colors = [RED, AMBER, SLATE, BLUE, TEAL, NAVY]
    x = np.arange(len(names))

    b1 = ax1.bar(x, aucs, color=colors, width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Test ROC-AUC (higher is better)")
    ax1.set_title("Activation Function Shootout (4-Layer Plain MLP)", fontweight="bold")
    lo = max(0.5, min(aucs) - 0.025)
    ax1.set_ylim(lo, max(aucs) + 0.015)
    ax1.grid(axis="y", alpha=0.25)
    for bar, v in zip(b1, aucs):
        ax1.annotate(f"{v:.4f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    b2 = ax2.bar(x, inact, color=colors, width=0.58, alpha=0.90)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Mean Inactive / Saturated Neurons (%)")
    ax2.set_title("Dead / Saturated Units Across Hidden Layers", fontweight="bold")
    ax2.set_ylim(0, max(max(inact) * 1.24, 10.0))
    ax2.grid(axis="y", alpha=0.25)
    for bar, v in zip(b2, inact):
        ax2.annotate(f"{v:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.suptitle("UCI Adult (48,842 Rows): Activation Functions, LayerNorm & Neuron Activity", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_depth_and_grads(depth_rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=200)

    palette = [SLATE, RED, AMBER, TEAL, NAVY]
    markers = ["o", "s", "^", "D", "P"]

    # Panel 1: Per-layer gradient L2 norm at Epoch 1 (log scale!)
    for row, col, mk in zip(depth_rows, palette, markers):
        grads = row["epoch1_grad_norms"]
        # Normalize relative to final hidden layer so shapes compare cleanly across architectures
        ref = max(1e-12, grads[-1])
        rel = [max(1e-7, g / ref) for g in grads]
        xs = np.arange(1, len(rel) + 1)
        ax1.plot(xs, rel, f"{mk}-", color=col, lw=2.0, markersize=5.5, label=row["short_label"])
    ax1.set_yscale("log")
    ax1.set_xlabel("Hidden Linear Layer Index (1 = Input Side → Right = Output Side)")
    ax1.set_ylabel("Gradient Norm Relative to Last Layer (log scale)")
    ax1.set_title("Epoch-1 Gradient Flow (Vanishing vs. Skip Highway)", fontweight="bold")
    ax1.axhline(1.0, color="#94A3B8", ls=":", lw=1.0)
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel 2: Test Log-Loss & ROC-AUC summary
    names = [r["short_label"] for r in depth_rows]
    losses = [r["log_loss"] for r in depth_rows]
    x = np.arange(len(names))
    bars = ax2.bar(x, losses, color=palette, width=0.58)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=16, ha="right", fontsize=8.0)
    ax2.set_ylabel("Test Log-Loss (lower is better)")
    ax2.set_title("Depth Stress Test: Final Out-of-Sample Error", fontweight="bold")
    ax2.set_ylim(0, max(losses) * 1.24)
    ax2.grid(axis="y", alpha=0.25)
    for b, row in zip(bars, depth_rows):
        ax2.annotate(f"{row['log_loss']:.3f}\n(AUC {row['roc_auc']:.3f})",
                     xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    fig.suptitle("Why Deep Plain MLPs Stall — and How Norm + Residual Skip Connections Fix Gradient Flow", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_vs_gbdt(comp_rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=200)

    names = [r["short_label"] for r in comp_rows]
    aucs = [r["roc_auc"] for r in comp_rows]
    eces = [r["ece_10bin"] for r in comp_rows]
    colors = [SLATE, RED, BLUE, NAVY, AMBER, TEAL]
    x = np.arange(len(names))

    b1 = ax1.bar(x, aucs, color=colors, width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=16, ha="right", fontsize=8.2)
    ax1.set_ylabel("Test ROC-AUC (higher is better)")
    ax1.set_title("Discrimination: Tabular DL vs. LogReg vs. LightGBM", fontweight="bold")
    ax1.set_ylim(min(aucs) - 0.025, max(aucs) + 0.015)
    ax1.grid(axis="y", alpha=0.25)
    for bar, v in zip(b1, aucs):
        ax1.annotate(f"{v:.4f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    b2 = ax2.bar(x, eces, color=colors, width=0.58, alpha=0.90)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=16, ha="right", fontsize=8.2)
    ax2.set_ylabel("10-Bin ECE (lower is better)")
    ax2.set_title("Probability Calibration (Raw vs. Temperature-Scaled)", fontweight="bold")
    ax2.set_ylim(0, max(eces) * 1.28)
    ax2.grid(axis="y", alpha=0.25)
    for bar, v in zip(b2, eces):
        ax2.annotate(f"{v:.4f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    fig.suptitle("Honest Tabular Benchmark on UCI Adult (N = 7,327 Test Rows, Identical Split)", fontsize=11.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading UCI Adult (OpenML v2) with leak-free 70/15/15 split...")
    bundle = load_adult_bundle(ROOT / "data", seed=42)
    print(f"   train={len(bundle.train.y_np):,}, val={len(bundle.val.y_np):,}, test={len(bundle.test.y_np):,}, pos_rate={bundle.train.y_np.mean():.3f}")

    # ------------------------------------------------------------------
    # Experiment 1: Activation Function Shootout (4-layer PlainMLP + LayerNorm)
    # ------------------------------------------------------------------
    print("2. Running Activation Shootout (6 activations, 4-layer PlainMLP)...")
    act_rows: list[dict[str, Any]] = []
    for act in ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"]:
        model = PlainMLP(
            num_dim=len(bundle.num_cols),
            cat_cardinalities=bundle.cat_cardinalities,
            hidden_dim=128,
            n_layers=4,
            activation=act,  # type: ignore[arg-type]
            norm="layer",
            dropout=0.10,
        )
        res = train_tabular_model(
            model, bundle, TrainConfig(epochs=14, batch_size=512, lr=2e-3, patience=4, seed=42)
        )
        m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(res.test_logits))
        grad_ratio = float(res.epoch1_grad_norms[0] / max(1e-12, res.epoch1_grad_norms[-1]))
        mean_inact = float(np.mean(res.final_inactive_rates) * 100.0)
        act_rows.append(
            {
                "activation": act,
                **m,
                "mean_inactive_pct": mean_inact,
                "grad_l1_over_last": grad_ratio,
                "best_epoch": res.best_epoch,
                "train_seconds": res.train_seconds,
            }
        )
        print(f"   {act:11s}: AUC={m['roc_auc']:.4f}, LogLoss={m['log_loss']:.4f}, inactive={mean_inact:4.1f}%, g1/gLast={grad_ratio:.3f}")

    # ------------------------------------------------------------------
    # Experiment 2: Depth, Vanishing Gradients & Skip Connections (8 layers)
    # ------------------------------------------------------------------
    print("3. Running 8-Layer Depth & Gradient Flow Stress Test...")
    depth_specs = [
        ("2-Layer Plain MLP (ReLU, No Norm)", "2L ReLU\n(No Norm)",
         PlainMLP(len(bundle.num_cols), bundle.cat_cardinalities, 128, n_layers=2, activation="relu", norm="none", dropout=0.10)),
        ("8-Layer Plain MLP (Sigmoid, No Norm)", "8L Sigmoid\n(No Norm)",
         PlainMLP(len(bundle.num_cols), bundle.cat_cardinalities, 128, n_layers=8, activation="sigmoid", norm="none", dropout=0.10)),
        ("8-Layer Plain MLP (ReLU, No Norm)", "8L ReLU\n(No Norm)",
         PlainMLP(len(bundle.num_cols), bundle.cat_cardinalities, 128, n_layers=8, activation="relu", norm="none", dropout=0.10)),
        ("8-Layer Plain MLP (SiLU + LayerNorm)", "8L SiLU\n(+ LayerNorm)",
         PlainMLP(len(bundle.num_cols), bundle.cat_cardinalities, 128, n_layers=8, activation="silu", norm="layer", dropout=0.10)),
        ("8-Layer TabularResNet (4 Pre-Norm SiLU Blocks)", "8L ResNet\n(Skips + Norm)",
         TabularResNet(len(bundle.num_cols), bundle.cat_cardinalities, 128, n_blocks=4, activation="silu", norm="layer", dropout=0.15)),
    ]

    depth_rows: list[dict[str, Any]] = []
    saved_nn_results: dict[str, Any] = {}
    for full_name, short_label, model in depth_specs:
        res = train_tabular_model(
            model, bundle, TrainConfig(epochs=16, batch_size=512, lr=2e-3, patience=5, seed=42)
        )
        m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(res.test_logits))
        grad_ratio = float(res.epoch1_grad_norms[0] / max(1e-12, res.epoch1_grad_norms[-1]))
        depth_rows.append(
            {
                "model": full_name,
                "short_label": short_label,
                **m,
                "mean_inactive_pct": float(np.mean(res.final_inactive_rates) * 100.0),
                "grad_l1_over_last": grad_ratio,
                "epoch1_grad_norms": res.epoch1_grad_norms,
                "best_epoch": res.best_epoch,
                "train_seconds": res.train_seconds,
                "inference_ms_per_1k": res.inference_ms_per_1k,
            }
        )
        saved_nn_results[short_label] = res
        print(f"   {full_name}: AUC={m['roc_auc']:.4f}, LogLoss={m['log_loss']:.4f}, g1/gLast={grad_ratio:.4f}, {res.train_seconds:.1f}s")

    # ------------------------------------------------------------------
    # Experiment 3: Honest Head-to-Head vs. Logistic Regression & LightGBM
    # ------------------------------------------------------------------
    print("4. Running Apples-to-Apples Baselines (LogReg & LightGBM)...")
    # Logistic Regression baseline
    pre_ohe = ColumnTransformer(
        [
            ("num", StandardScaler(), bundle.num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), bundle.cat_cols),
        ]
    )
    lr_pipe = Pipeline([("pre", pre_ohe), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
    t0 = time.perf_counter()
    lr_pipe.fit(bundle.train.raw_df, bundle.train.y_np)
    lr_train_s = time.perf_counter() - t0
    t_inf = time.perf_counter()
    lr_test_p = lr_pipe.predict_proba(bundle.test.raw_df)[:, 1]
    lr_ms_1k = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / len(bundle.test.y_np))
    lr_metrics = compute_binary_metrics(bundle.test.y_np, lr_test_p)

    # LightGBM baseline (native categorical handling, early stopping on val)
    X_tr_lgb = bundle.train.raw_df.copy()
    X_va_lgb = bundle.val.raw_df.copy()
    X_te_lgb = bundle.test.raw_df.copy()
    for c in bundle.cat_cols:
        tr_s = X_tr_lgb[c].fillna("__MISSING__").astype(str)
        cats = sorted(tr_s.unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats)
        X_tr_lgb[c] = tr_s.astype(dtype)
        X_va_lgb[c] = X_va_lgb[c].fillna("__MISSING__").astype(str).astype(dtype)
        X_te_lgb[c] = X_te_lgb[c].fillna("__MISSING__").astype(str).astype(dtype)

    lgbm = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        verbose=-1,
    )
    t0 = time.perf_counter()
    lgbm.fit(
        X_tr_lgb, bundle.train.y_np,
        eval_set=[(X_va_lgb, bundle.val.y_np)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    lgb_train_s = time.perf_counter() - t0
    t_inf = time.perf_counter()
    lgb_te_logits = lgbm.predict(X_te_lgb, raw_score=True)
    lgb_ms_1k = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / len(bundle.test.y_np))
    lgb_va_logits = lgbm.predict(X_va_lgb, raw_score=True)
    lgb_temp = fit_temperature_binary(lgb_va_logits, bundle.val.y_np)
    lgb_raw_m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(lgb_te_logits))
    lgb_cal_m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(lgb_te_logits / lgb_temp))

    # Calibrated TabularResNet
    res_net = saved_nn_results["8L ResNet\n(Skips + Norm)"]
    rn_temp = fit_temperature_binary(res_net.val_logits, bundle.val.y_np)
    rn_raw_m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(res_net.test_logits))
    rn_cal_m = compute_binary_metrics(bundle.test.y_np, sigmoid_np(res_net.test_logits / rn_temp))
    plain_8l = next(r for r in depth_rows if "8L ReLU" in r["short_label"])

    comp_rows = [
        {"model": "Logistic Regression (One-Hot)", "short_label": "LogReg\n(One-Hot)", **lr_metrics,
         "train_seconds": float(lr_train_s), "inference_ms_per_1k": float(lr_ms_1k)},
        {"model": "8-Layer Plain MLP (ReLU, No Norm)", "short_label": "8L Plain MLP\n(ReLU)",
         **{k: plain_8l[k] for k in ["roc_auc", "pr_auc", "log_loss", "brier", "ece_10bin"]},
         "train_seconds": plain_8l["train_seconds"], "inference_ms_per_1k": plain_8l["inference_ms_per_1k"]},
        {"model": "8-Layer TabularResNet (Raw)", "short_label": "TabularResNet\n(Raw)", **rn_raw_m,
         "train_seconds": res_net.train_seconds, "inference_ms_per_1k": res_net.inference_ms_per_1k},
        {"model": "8-Layer TabularResNet (Temp-Scaled)", "short_label": "TabularResNet\n(Scaled)", **rn_cal_m,
         "train_seconds": res_net.train_seconds, "inference_ms_per_1k": res_net.inference_ms_per_1k},
        {"model": "LightGBM (Raw)", "short_label": "LightGBM\n(Raw)", **lgb_raw_m,
         "train_seconds": float(lgb_train_s), "inference_ms_per_1k": float(lgb_ms_1k)},
        {"model": "LightGBM (Temp-Scaled)", "short_label": "LightGBM\n(Scaled)", **lgb_cal_m,
         "train_seconds": float(lgb_train_s), "inference_ms_per_1k": float(lgb_ms_1k)},
    ]

    for c in comp_rows:
        print(f"   {c['model']:36s}: AUC={c['roc_auc']:.4f}, PR-AUC={c['pr_auc']:.4f}, ECE={c['ece_10bin']:.4f}, train={c['train_seconds']:.1f}s")

    # Generate all 3 charts
    _plot_activations(act_rows, FIGURES_DIR / "01_activation_shootout_and_dead_neurons.png")
    _plot_depth_and_grads(depth_rows, FIGURES_DIR / "02_depth_vanishing_gradients_and_skips.png")
    _plot_vs_gbdt(comp_rows, FIGURES_DIR / "03_tabular_resnet_vs_lightgbm.png")

    payload = {
        "dataset": {
            "name": "UCI Adult Census Income (OpenML v2)",
            "total_rows": int(len(bundle.train.y_np) + len(bundle.val.y_np) + len(bundle.test.y_np)),
            "train_rows": int(len(bundle.train.y_np)),
            "val_rows": int(len(bundle.val.y_np)),
            "test_rows": int(len(bundle.test.y_np)),
            "positive_rate_train": float(bundle.train.y_np.mean()),
            "num_features": bundle.num_cols,
            "cat_features": bundle.cat_cols,
            "cat_cardinalities": bundle.cat_cardinalities,
        },
        "activation_shootout": act_rows,
        "depth_and_gradients": depth_rows,
        "tabular_vs_gbdt": comp_rows,
        "temperatures": {"tabular_resnet": float(rn_temp), "lightgbm": float(lgb_temp)},
    }
    (RESULTS_DIR / "part1_tabular_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Part 1 — Tabular Deep Learning Ablation Summary (UCI Adult, 48,842 Rows)",
        "",
        "| Model | ROC-AUC | PR-AUC | Log-Loss | Brier | 10-Bin ECE | Train (s) | Inf ms/1k |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in comp_rows:
        lines.append(
            f"| {c['model']} | {c['roc_auc']:.4f} | {c['pr_auc']:.4f} | {c['log_loss']:.4f} | "
            f"{c['brier']:.4f} | {c['ece_10bin']:.4f} | {c['train_seconds']:.1f} | {c['inference_ms_per_1k']:.2f} |"
        )
    (RESULTS_DIR / "part1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Done! Saved Part 1 results and 3 figures.")


if __name__ == "__main__":
    main()
