"""Run Series 6 Part 4: Generative DL From Scratch (ConvAE, beta-ConvVAE, DCGAN, WGAN-GP) on CPU."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dl_lab.cv_trainer import count_trainable_params  # noqa: E402
from dl_lab.generative_net import (  # noqa: E402
    ConvAutoencoder,
    ConvVAE,
    DCGANDiscriminator,
    DCGANGenerator,
    WGANCritic,
    make_32x32_crop_tensors,
)
from dl_lab.generative_trainer import (  # noqa: E402
    _tensor_to_uint8_rgb,
    evaluate_generated_samples,
    train_autoencoder,
    train_dcgan,
    train_vae,
    train_wgan_gp,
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


def _tile_rgb_grid(imgs_t: torch.Tensor, nrow: int = 4, ncol: int = 4, pad: int = 2) -> np.ndarray:
    rgb = _tensor_to_uint8_rgb(imgs_t[: nrow * ncol])
    h, w = rgb.shape[1], rgb.shape[2]
    canvas = np.full((nrow * h + (nrow - 1) * pad, ncol * w + (ncol - 1) * pad, 3), 24, dtype=np.uint8)
    for r in range(nrow):
        for c in range(ncol):
            idx = r * ncol + c
            if idx < len(rgb):
                y0 = r * (h + pad)
                x0 = c * (w + pad)
                canvas[y0 : y0 + h, x0 : x0 + w] = rgb[idx]
    return canvas


def _plot_fig10_ae_vae_interp(
    test_imgs: torch.Tensor,
    ae: ConvAutoencoder,
    vaes: list[tuple[str, ConvVAE]],
    out_path: Path,
) -> None:
    ae.eval()
    for _, v in vaes:
        v.eval()

    # Pick 2 visually distinct test crops (left-shifted & right-shifted ball)
    xs_pair = test_imgs[:2]
    show_imgs = test_imgs[:6]

    fig = plt.figure(figsize=(13.6, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.34)

    # Top block: 5 rows (Real + AE + 3 VAEs) x 6 columns
    gs_top = gs[0].subgridspec(5, 6, wspace=0.06, hspace=0.14)
    row_specs: list[tuple[str, torch.Tensor]] = [("Real\n(32×32)", show_imgs)]
    with torch.no_grad():
        row_specs.append(("ConvAE\n(β = 0)", ae(show_imgs)["recon"]))
        for lbl, v in vaes:
            mu, _ = v.encode_params(show_imgs)
            row_specs.append((lbl, v.decode(mu)))

    for r_idx, (r_label, imgs_t) in enumerate(row_specs):
        rgb = _tensor_to_uint8_rgb(imgs_t)
        for c_idx in range(6):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            ax.imshow(rgb[c_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(r_label, fontsize=8.3, fontweight="bold", labelpad=8, rotation=0, ha="right", va="center")

    # Bottom block: 8-step latent interpolation (AE vs VAE beta=1.0 vs VAE beta=15.0)
    # Find two test images with different horizontal ball centers for dramatic interpolation
    with torch.no_grad():
        # Column means of red/bright channel in top half to pick left-most and right-most crop
        bright = test_imgs[:, :, :18, :].mean(dim=1)  # (N, 18, 32)
        xs_grid = torch.arange(32, dtype=torch.float32).view(1, 1, 32)
        w_pos = (bright.clamp_min(0.0) ** 2)
        cx_est = (w_pos * xs_grid).sum(dim=(-2, -1)) / w_pos.sum(dim=(-2, -1)).clamp_min(1e-6)
        idx_a = int(torch.argmin(cx_est).item())
        idx_b = int(torch.argmax(cx_est).item())
        x_a = test_imgs[idx_a : idx_a + 1]
        x_b = test_imgs[idx_b : idx_b + 1]

        alphas = np.linspace(0.0, 1.0, 8)
        interp_rows: list[tuple[str, torch.Tensor]] = []

        za = ae.encode(x_a)
        zb = ae.encode(x_b)
        ae_seq = torch.cat([ae.decode((1.0 - float(a)) * za + float(a) * zb) for a in alphas], dim=0)
        interp_rows.append(("ConvAE\nInterp", ae_seq))

        for lbl, v in (vaes[1], vaes[2]):  # beta=1.0 and high beta
            ma, _ = v.encode_params(x_a)
            mb, _ = v.encode_params(x_b)
            seq = torch.cat([v.decode((1.0 - float(a)) * ma + float(a) * mb) for a in alphas], dim=0)
            interp_rows.append((f"{lbl.splitlines()[0]}\n{lbl.splitlines()[1]} Interp", seq))

    gs_bot = gs[1].subgridspec(3, 8, wspace=0.06, hspace=0.14)
    for r_idx, (r_label, seq_t) in enumerate(interp_rows):
        rgb = _tensor_to_uint8_rgb(seq_t)
        for c_idx in range(8):
            ax = fig.add_subplot(gs_bot[r_idx, c_idx])
            ax.imshow(rgb[c_idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(r_label, fontsize=8.0, fontweight="bold", labelpad=8, rotation=0, ha="right", va="center")
            if r_idx == 0:
                ax.set_title(f"α={alphas[c_idx]:.2f}", fontsize=7.8, pad=4)

    fig.suptitle(
        "Autoencoder vs. β-VAE: Reconstruction Sharpness, Posterior Collapse & Latent Interpolation",
        fontsize=12.6,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.04)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig11_gan_dynamics_and_samples(
    dcgan_hist: dict,
    wgan_hist: dict,
    real_imgs: torch.Tensor,
    sample_banks: list[tuple[str, torch.Tensor]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(14.4, 8.6), dpi=160)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.35], hspace=0.34)

    # Top row: 3 training dynamics plots
    gs_top = gs[0].subgridspec(1, 3, wspace=0.28)

    ax0 = fig.add_subplot(gs_top[0, 0])
    ep_d = np.arange(1, len(dcgan_hist["d_losses"]) + 1)
    ax0.plot(ep_d, dcgan_hist["d_losses"], color="#dc2626", linewidth=2.0, label="D Loss (BCE)")
    ax0.plot(ep_d, dcgan_hist["g_losses"], color="#0284c7", linewidth=2.0, label="G Loss (BCE)")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("BCE Loss")
    ax0.set_title("A. DCGAN Adversarial Tug-of-War", fontsize=10.0, fontweight="bold", pad=8)
    ax0.legend(loc="upper right", frameon=True, fontsize=8.0)

    ax1 = fig.add_subplot(gs_top[0, 1])
    ep_w = np.arange(1, len(wgan_hist["wasserstein_dists"]) + 1)
    ax1.plot(ep_w, wgan_hist["wasserstein_dists"], color="#15803d", linewidth=2.1, label="W-Distance (C(real) - C(fake))")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Wasserstein Estimate")
    ax1.set_title("B. WGAN-GP Meaningful Distance Curve", fontsize=10.0, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    ax2 = fig.add_subplot(gs_top[0, 2])
    ax2.plot(ep_w, wgan_hist["grad_norms"], color="#7c3aed", linewidth=2.1, label="||∇x C(x̂)||₂")
    ax2.axhline(1.0, color="#334155", linestyle="--", linewidth=1.4, label="Target = 1.0 (1-Lipschitz)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Critic Input-Gradient Norm")
    ax2.set_title("C. WGAN-GP 1-Lipschitz Penalty Check", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_ylim(0, max(1.6, max(wgan_hist["grad_norms"]) * 1.2))
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Bottom row: 5 sample grids (Real + 4 prior generators)
    gs_bot = gs[1].subgridspec(1, 5, wspace=0.10)
    all_grids = [("Real Test\n(32×32)", real_imgs)] + sample_banks
    for col, (title, imgs_t) in enumerate(all_grids):
        ax = fig.add_subplot(gs_bot[0, col])
        tile = _tile_rgb_grid(imgs_t, nrow=4, ncol=4, pad=2)
        ax.imshow(tile, interpolation="nearest")
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=7)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "GAN Stability & Prior Samples: Vanilla DCGAN vs. WGAN-GP (16-D Latent z ~ N(0, I))",
        fontsize=12.6,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.04)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_fig12_tradeoffs(rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=160)

    labels = [r["short_label"] for r in rows]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: FD_spatial (lower is better)
    ax0 = axes[0]
    fds = [r["gen_metrics"]["fd_spatial"] for r in rows]
    cols = ["#475569", "#38bdf8", "#0284c7", "#94a3b8", "#d97706", "#15803d"]
    bars = ax0.bar(x, fds, color=cols, alpha=0.92)
    for bar, v in zip(bars, fds):
        ax0.text(bar.get_x() + bar.get_width() / 2, v + max(fds) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.5)
    ax0.set_ylabel("Spatial-Color Fréchet Distance (lower better)")
    ax0.set_title("A. Distribution Match (FD_spatial)", fontsize=10.4, fontweight="bold", pad=10)
    ax0.set_ylim(0, max(fds) * 1.24)

    # Panel B: Sharpness Ratio vs Diversity Ratio
    ax1 = axes[1]
    sharps = [r["gen_metrics"]["sharpness_ratio"] for r in rows]
    divs = [r["gen_metrics"]["diversity_ratio"] for r in rows]
    b1 = ax1.bar(x - w / 2, sharps, width=w, color="#1f4e79", label="Sharpness Ratio")
    b2 = ax1.bar(x + w / 2, divs, width=w, color="#15803d", alpha=0.88, label="Diversity Ratio")
    ax1.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.3, label="Real = 1.0")
    for b_set in (b1, b2):
        for bar in b_set:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Ratio vs. Real Test Crops")
    ax1.set_title("B. Prior Sample Sharpness & Diversity", fontsize=10.4, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(max(sharps), max(divs), 1.05) * 1.28)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Panel C: beta-VAE Rate-Distortion / Active Latent Dims
    ax2 = axes[2]
    vae_rows = [r for r in rows if r["model_key"].startswith("ConvVAE")]
    betas = [r["beta"] for r in vae_rows]
    psnrs = [r["recon_metrics"]["psnr_db"] for r in vae_rows]
    actives = [r["recon_metrics"]["active_latent_dims"] for r in vae_rows]
    ax2_r = ax2.twinx()

    l1 = ax2.plot(betas, psnrs, marker="o", linewidth=2.2, color="#0284c7", label="Recon PSNR (dB)")
    l2 = ax2_r.plot(betas, actives, marker="s", linewidth=2.2, color="#dc2626", linestyle="--", label="Active Latent Dims (/16)")
    p_offsets = {0.25: (-2, -24, "left"), 1.0: (0, 11, "center"), 25.0: (-8, -17, "right")}
    a_offsets = {0.25: (10, 10, "left"), 1.0: (0, -16, "center"), 25.0: (-8, 12, "right")}
    for b, p, a in zip(betas, psnrs, actives):
        pdx, pdy, pha = p_offsets.get(b, (0, 9, "center"))
        adx, ady, aha = a_offsets.get(b, (0, -14, "center"))
        ax2.annotate(f"{p:.1f} dB", (b, p), xytext=(pdx, pdy), textcoords="offset points", ha=pha, fontsize=7.5, fontweight="bold", color="#0284c7")
        ax2_r.annotate(f"{a}/16", (b, a), xytext=(adx, ady), textcoords="offset points", ha=aha, fontsize=7.5, fontweight="bold", color="#dc2626")

    ax2.set_xscale("log")
    ax2.set_xlim(0.16, 42.0)
    ax2.set_xticks(betas)
    ax2.set_xticklabels([str(b) for b in betas])
    ax2.set_xlabel("KL Weight β (log scale)")
    ax2.set_ylabel("Reconstruction PSNR (dB)", color="#0284c7")
    ax2_r.set_ylabel("Active Latent Dims (Var(μ) > 0.05)", color="#dc2626")
    ax2_r.set_ylim(-0.8, 17.5)
    ax2.set_ylim(min(psnrs) - 2.0, max(psnrs) + 2.8)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("C. β-VAE Rate–Distortion & Collapse", fontsize=10.4, fontweight="bold", pad=10)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Quantitative Generative Benchmark: Distribution Fit, Sample Sharpness & KL Collapse (CPU)",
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

    print("1/4 Generating 32x32 clean tee-box crop datasets (train=1,600, test=300)...", flush=True)
    train_imgs = make_32x32_crop_tensors(1600, seed=701)
    test_imgs = make_32x32_crop_tensors(300, seed=802)

    latent_dim = 16
    z_eval_gen = torch.Generator().manual_seed(999)
    z_eval = torch.randn(200, latent_dim, generator=z_eval_gen)

    rows: list[dict] = []

    print("2/4 Training ConvAE and 3 beta-ConvVAE variants (epochs=22)...", flush=True)
    ae = ConvAutoencoder(latent_dim=latent_dim)
    ae_hist = train_autoencoder(ae, train_imgs, test_imgs, epochs=22, batch_size=64, lr=2e-3, seed=42)
    with torch.no_grad():
        ae_fake = ae.decode(z_eval)
    ae_gm = evaluate_generated_samples(test_imgs, ae_fake)
    print(
        f"  ConvAE ({ae_hist['train_seconds']:.1f}s) | PSNR={ae_hist['reconstruction']['psnr_db']:.2f}dB "
        f"active={ae_hist['reconstruction']['active_latent_dims']}/16 | Prior FD={ae_gm['fd_spatial']:.2f} "
        f"sharp={ae_gm['sharpness_ratio']:.2f} div={ae_gm['diversity_ratio']:.2f} ball={ae_gm['ball_presence_rate']:.1%}",
        flush=True,
    )
    rows.append(
        {
            "model_key": "ConvAE (β=0)",
            "short_label": "ConvAE\n(β=0)",
            "beta": 0.0,
            "params": int(count_trainable_params(ae)),
            "train_seconds": ae_hist["train_seconds"],
            "recon_metrics": ae_hist["reconstruction"],
            "gen_metrics": ae_gm,
        }
    )

    vaes: list[tuple[str, ConvVAE]] = []
    vae_fakes: dict[float, torch.Tensor] = {}
    for beta, lbl, short in (
        (0.25, "ConvVAE\n(β = 0.25)", "VAE\n(β=0.25)"),
        (1.0, "ConvVAE\n(β = 1.0)", "VAE\n(β=1.0)"),
        (25.0, "ConvVAE\n(β = 25.0)", "VAE\n(β=25)"),
    ):
        vae = ConvVAE(latent_dim=latent_dim)
        vh = train_vae(vae, train_imgs, test_imgs, beta=beta, epochs=22, batch_size=64, lr=2e-3, seed=42)
        with torch.no_grad():
            vf = vae.decode(z_eval)
        gm = evaluate_generated_samples(test_imgs, vf)
        rec = vh["reconstruction"]
        print(
            f"  ConvVAE β={beta:<4} ({vh['train_seconds']:.1f}s) | PSNR={rec['psnr_db']:.2f}dB "
            f"KL={rec['kl_nats']:.1f} active={rec['active_latent_dims']}/16 | Prior FD={gm['fd_spatial']:.2f} "
            f"sharp={gm['sharpness_ratio']:.2f} div={gm['diversity_ratio']:.2f} ball={gm['ball_presence_rate']:.1%}",
            flush=True,
        )
        rows.append(
            {
                "model_key": f"ConvVAE (β={beta})",
                "short_label": short,
                "beta": float(beta),
                "params": int(count_trainable_params(vae)),
                "train_seconds": vh["train_seconds"],
                "recon_metrics": rec,
                "gen_metrics": gm,
            }
        )
        vaes.append((lbl, vae))
        vae_fakes[beta] = vf

    print("3/4 Training DCGAN (32 ep) and WGAN-GP (32 ep, n_critic=2, λ=10)...", flush=True)
    dc_gen = DCGANGenerator(latent_dim=latent_dim)
    dc_disc = DCGANDiscriminator()
    dc_hist = train_dcgan(dc_gen, dc_disc, train_imgs, epochs=32, batch_size=64, lr=2.5e-4, seed=42)
    dc_gen.eval()
    with torch.no_grad():
        dc_fake = dc_gen(z_eval)
    dc_gm = evaluate_generated_samples(test_imgs, dc_fake)
    print(
        f"  DCGAN ({dc_hist['train_seconds']:.1f}s) | D_last={dc_hist['d_losses'][-1]:.3f} G_last={dc_hist['g_losses'][-1]:.3f} | "
        f"FD={dc_gm['fd_spatial']:.2f} sharp={dc_gm['sharpness_ratio']:.2f} div={dc_gm['diversity_ratio']:.2f} ball={dc_gm['ball_presence_rate']:.1%}",
        flush=True,
    )
    rows.append(
        {
            "model_key": "DCGAN (BCE)",
            "short_label": "DCGAN\n(BCE)",
            "beta": None,
            "params": int(count_trainable_params(dc_gen) + count_trainable_params(dc_disc)),
            "gen_params": int(count_trainable_params(dc_gen)),
            "train_seconds": dc_hist["train_seconds"],
            "recon_metrics": None,
            "gen_metrics": dc_gm,
        }
    )

    wg_gen = DCGANGenerator(latent_dim=latent_dim)
    wg_critic = WGANCritic()
    wg_hist = train_wgan_gp(wg_gen, wg_critic, train_imgs, epochs=32, batch_size=64, lr=2.5e-4, n_critic=2, lambda_gp=10.0, seed=42)
    wg_gen.eval()
    with torch.no_grad():
        wg_fake = wg_gen(z_eval)
    wg_gm = evaluate_generated_samples(test_imgs, wg_fake)
    print(
        f"  WGAN-GP ({wg_hist['train_seconds']:.1f}s) | W_last={wg_hist['wasserstein_dists'][-1]:.3f} gnorm_last={wg_hist['grad_norms'][-1]:.3f} | "
        f"FD={wg_gm['fd_spatial']:.2f} sharp={wg_gm['sharpness_ratio']:.2f} div={wg_gm['diversity_ratio']:.2f} ball={wg_gm['ball_presence_rate']:.1%}",
        flush=True,
    )
    rows.append(
        {
            "model_key": "WGAN-GP (λ=10)",
            "short_label": "WGAN-GP\n(λ=10)",
            "beta": None,
            "params": int(count_trainable_params(wg_gen) + count_trainable_params(wg_critic)),
            "gen_params": int(count_trainable_params(wg_gen)),
            "train_seconds": wg_hist["train_seconds"],
            "recon_metrics": None,
            "gen_metrics": wg_gm,
        }
    )

    print("4/4 Saving JSON results, markdown summary, and 3 figures...", flush=True)
    payload = {
        "dataset": {
            "name": "32x32 Clean-Wood Tee-Box Metrology Crops (50/50 in-dist + OOD shifts)",
            "train_rows": int(len(train_imgs)),
            "test_rows": int(len(test_imgs)),
            "latent_dim": latent_dim,
            "prior_eval_samples": int(len(z_eval)),
        },
        "models": rows,
        "dcgan_history": dc_hist,
        "wgan_gp_history": wg_hist,
        "total_runtime_seconds": float(time.perf_counter() - t_total),
    }
    json_path = RESULTS_DIR / "part4_generative_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Part 4 Generative Deep Learning Summary",
        "",
        f"Total runtime: {payload['total_runtime_seconds']:.1f}s (CPU)",
        "",
        "| Model | PSNR (dB) | KL (nats) | Active Dims | FD_spatial | Sharpness | Diversity | Ball Presence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rm = r["recon_metrics"]
        gm = r["gen_metrics"]
        psnr_s = f"{rm['psnr_db']:.2f}" if rm else "—"
        kl_s = f"{rm['kl_nats']:.1f}" if (rm and rm["kl_nats"] is not None) else "—"
        act_s = f"{rm['active_latent_dims']}/16" if rm else "—"
        md_lines.append(
            f"| {r['model_key']} | {psnr_s} | {kl_s} | {act_s} "
            f"| {gm['fd_spatial']:.2f} | {gm['sharpness_ratio']:.2f} | {gm['diversity_ratio']:.2f} | {gm['ball_presence_rate']:.1%} |"
        )
    (RESULTS_DIR / "part4_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _plot_fig10_ae_vae_interp(test_imgs, ae, vaes, FIGURES_DIR / "10_ae_vs_vae_beta_and_interp.png")
    _plot_fig11_gan_dynamics_and_samples(
        dc_hist,
        wg_hist,
        test_imgs,
        [
            ("ConvAE\n(Prior Samples)", ae_fake),
            ("ConvVAE (β=1.0)\n(Prior Samples)", vae_fakes[1.0]),
            ("DCGAN\n(BCE Samples)", dc_fake),
            ("WGAN-GP\n(λ=10 Samples)", wg_fake),
        ],
        FIGURES_DIR / "11_gan_training_and_samples.png",
    )
    _plot_fig12_tradeoffs(rows, FIGURES_DIR / "12_generative_tradeoff_benchmark.png")
    print(f"Completed cleanly in {payload['total_runtime_seconds']:.1f}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
