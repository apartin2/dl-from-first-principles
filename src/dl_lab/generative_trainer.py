"""Trainers and offline quantitative metrics for Part 4 generative deep learning models."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from scipy import linalg
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dl_lab.generative_net import (
    ConvAutoencoder,
    ConvVAE,
    compute_gradient_penalty,
    vae_elbo_loss,
)


def _tensor_to_uint8_rgb(imgs: torch.Tensor) -> np.ndarray:
    """Convert (N, 3, H, W) tensor in [-1, 1] -> (N, H, W, 3) uint8 RGB."""
    arr = imgs.detach().cpu().clamp(-1.0, 1.0).numpy()
    arr = ((arr + 1.0) * 0.5 * 255.0).round().astype(np.uint8)
    return np.transpose(arr, (0, 2, 3, 1))


def _spatial_color_descriptors(imgs_t: torch.Tensor) -> np.ndarray:
    """
    Deterministic 70-dim image descriptor for offline Fréchet Distance (FD_spatial):
      - 4x4x3 = 48 spatially pooled RGB means (captures layout & ball/tee positions)
      - 3 global RGB means + 3 global RGB stds
      - 4x4 = 16 local grayscale luminance stds (captures edge/contrast distribution)
    """
    x = imgs_t.detach().cpu().clamp(-1.0, 1.0)
    pooled = F.avg_pool2d(x, kernel_size=8, stride=8).flatten(1)  # (N, 48)
    g_mean = x.mean(dim=(-2, -1))  # (N, 3)
    g_std = x.std(dim=(-2, -1))  # (N, 3)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    patches = gray.unfold(2, 8, 8).unfold(3, 8, 8).reshape(x.shape[0], 16, 64)
    local_std = patches.std(dim=-1)  # (N, 16)
    return torch.cat([pooled, g_mean, g_std, local_std], dim=1).numpy().astype(np.float64)


def _frechet_distance(feat_r: np.ndarray, feat_f: np.ndarray) -> float:
    mu_r = np.mean(feat_r, axis=0)
    mu_f = np.mean(feat_f, axis=0)
    cov_r = np.cov(feat_r, rowvar=False) + np.eye(feat_r.shape[1]) * 1e-5
    cov_f = np.cov(feat_f, rowvar=False) + np.eye(feat_f.shape[1]) * 1e-5

    diff = mu_r - mu_f
    covmean = linalg.sqrtm(cov_r @ cov_f)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(cov_r + cov_f - 2.0 * covmean))
    return max(0.0, fd)


def _mean_laplacian_var(rgb_uint8: np.ndarray) -> float:
    vals = [
        float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        for img in rgb_uint8
    ]
    return float(np.mean(vals)) if vals else 0.0


def _ball_presence_rate(rgb_uint8: np.ndarray) -> float:
    """Fraction of 32x32 generated images containing a coherent white golf-ball blob."""
    hits = 0
    for img in rgb_uint8:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 145], np.uint8), np.array([180, 75, 255], np.uint8))
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ok = False
        for c in contours:
            area = cv2.contourArea(c)
            if 18.0 <= area <= 180.0:
                x, y, w, h = cv2.boundingRect(c)
                if y + h / 2.0 <= 24.0 and (min(w, h) / max(1.0, max(w, h))) >= 0.55:
                    ok = True
                    break
        if ok:
            hits += 1
    return float(hits / max(1, len(rgb_uint8)))


def _mean_pairwise_l2(imgs_t: torch.Tensor, n_pairs: int = 150, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = imgs_t.shape[0]
    if n < 2:
        return 0.0
    flat = imgs_t.detach().cpu().reshape(n, -1).numpy()
    i1 = rng.integers(0, n, size=n_pairs)
    i2 = rng.integers(0, n, size=n_pairs)
    mask = i1 != i2
    if not np.any(mask):
        return 0.0
    dists = np.linalg.norm(flat[i1[mask]] - flat[i2[mask]], axis=1)
    return float(np.mean(dists))


def evaluate_generated_samples(real_imgs: torch.Tensor, fake_imgs: torch.Tensor) -> dict:
    """Offline quantitative quality/sharpness/diversity suite for 32x32 generated images."""
    feat_r = _spatial_color_descriptors(real_imgs)
    feat_f = _spatial_color_descriptors(fake_imgs)
    fd = _frechet_distance(feat_r, feat_f)

    real_rgb = _tensor_to_uint8_rgb(real_imgs)
    fake_rgb = _tensor_to_uint8_rgb(fake_imgs)
    real_sharp = max(1e-6, _mean_laplacian_var(real_rgb))
    fake_sharp = _mean_laplacian_var(fake_rgb)

    real_div = max(1e-6, _mean_pairwise_l2(real_imgs, n_pairs=200, seed=11))
    fake_div = _mean_pairwise_l2(fake_imgs, n_pairs=200, seed=13)

    return {
        "fd_spatial": float(fd),
        "sharpness_ratio": float(fake_sharp / real_sharp),
        "diversity_ratio": float(fake_div / real_div),
        "ball_presence_rate": _ball_presence_rate(fake_rgb),
    }


def evaluate_reconstruction(model: nn.Module, test_imgs: torch.Tensor) -> dict:
    """Evaluate AE/VAE reconstruction MSE, PSNR, sharpness ratio, KL nats, and active dims."""
    model.eval()
    with torch.no_grad():
        out = model(test_imgs)
        recon = out["recon"]
        mse = float(F.mse_loss(recon, test_imgs).item())
        psnr = float(10.0 * math.log10(4.0 / max(1e-8, mse)))

        real_rgb = _tensor_to_uint8_rgb(test_imgs)
        rec_rgb = _tensor_to_uint8_rgb(recon)
        sharp_ratio = _mean_laplacian_var(rec_rgb) / max(1e-6, _mean_laplacian_var(real_rgb))

        metrics = {
            "recon_mse": mse,
            "psnr_db": psnr,
            "recon_sharpness_ratio": float(sharp_ratio),
        }
        if "mu" in out and "logvar" in out:
            mu = out["mu"]
            logvar = out["logvar"]
            _, _, kl = vae_elbo_loss(recon, test_imgs, mu, logvar, beta=1.0)
            mu_var = mu.var(dim=0)
            active_dims = int((mu_var > 0.05).sum().item())
            metrics["kl_nats"] = float(kl.item())
            metrics["active_latent_dims"] = active_dims
            metrics["total_latent_dims"] = int(mu.shape[1])
        else:
            z = out["z"]
            metrics["kl_nats"] = None
            metrics["active_latent_dims"] = int((z.var(dim=0) > 0.05).sum().item())
            metrics["total_latent_dims"] = int(z.shape[1])
    return metrics


def train_autoencoder(
    model: ConvAutoencoder,
    train_imgs: torch.Tensor,
    test_imgs: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(train_imgs), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        ep_loss = []
        for (x,) in loader:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = F.mse_loss(out["recon"], x, reduction="sum") / float(x.shape[0])
            loss.backward()
            opt.step()
            ep_loss.append(float(loss.item()))
        losses.append(float(np.mean(ep_loss)))
    train_s = time.perf_counter() - t0
    rec = evaluate_reconstruction(model, test_imgs)
    return {"train_seconds": float(train_s), "losses": losses, "reconstruction": rec}


def train_vae(
    model: ConvVAE,
    train_imgs: torch.Tensor,
    test_imgs: torch.Tensor,
    beta: float = 1.0,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(train_imgs), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    totals: list[float] = []
    recons: list[float] = []
    kls: list[float] = []

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        e_tot, e_rec, e_kl = [], [], []
        for (x,) in loader:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            tot, rec_l, kl_l = vae_elbo_loss(out["recon"], x, out["mu"], out["logvar"], beta=beta)
            tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            e_tot.append(float(tot.item()))
            e_rec.append(float(rec_l.item()))
            e_kl.append(float(kl_l.item()))
        totals.append(float(np.mean(e_tot)))
        recons.append(float(np.mean(e_rec)))
        kls.append(float(np.mean(e_kl)))
    train_s = time.perf_counter() - t0
    rec = evaluate_reconstruction(model, test_imgs)
    return {
        "beta": float(beta),
        "train_seconds": float(train_s),
        "losses": totals,
        "recon_losses": recons,
        "kl_losses": kls,
        "reconstruction": rec,
    }


def train_dcgan(
    gen: nn.Module,
    disc: nn.Module,
    train_imgs: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2e-4,
    seed: int = 42,
) -> dict:
    """Train vanilla DCGAN with BCEWithLogitsLoss and standard Adam betas=(0.5, 0.999)."""
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(train_imgs), batch_size=batch_size, shuffle=True, drop_last=True)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    latent_dim = int(gen.latent_dim)

    d_losses, g_losses, d_real_probs, d_fake_probs = [], [], [], []
    t0 = time.perf_counter()
    for _ in range(epochs):
        gen.train()
        disc.train()
        ed, eg, erp, efp = [], [], [], []
        for (real,) in loader:
            b = real.shape[0]
            ones = torch.ones((b, 1))
            zeros = torch.zeros((b, 1))

            # 1. Update discriminator
            opt_d.zero_grad(set_to_none=True)
            z = torch.randn(b, latent_dim)
            fake = gen(z).detach()
            logits_r = disc(real)
            logits_f = disc(fake)
            loss_d = 0.5 * (
                F.binary_cross_entropy_with_logits(logits_r, ones)
                + F.binary_cross_entropy_with_logits(logits_f, zeros)
            )
            loss_d.backward()
            opt_d.step()

            # 2. Update generator
            opt_g.zero_grad(set_to_none=True)
            z2 = torch.randn(b, latent_dim)
            fake2 = gen(z2)
            loss_g = F.binary_cross_entropy_with_logits(disc(fake2), ones)
            loss_g.backward()
            opt_g.step()

            ed.append(float(loss_d.item()))
            eg.append(float(loss_g.item()))
            erp.append(float(torch.sigmoid(logits_r).mean().item()))
            efp.append(float(torch.sigmoid(logits_f).mean().item()))

        d_losses.append(float(np.mean(ed)))
        g_losses.append(float(np.mean(eg)))
        d_real_probs.append(float(np.mean(erp)))
        d_fake_probs.append(float(np.mean(efp)))

    return {
        "train_seconds": float(time.perf_counter() - t0),
        "d_losses": d_losses,
        "g_losses": g_losses,
        "d_real_probs": d_real_probs,
        "d_fake_probs": d_fake_probs,
    }


def train_wgan_gp(
    gen: nn.Module,
    critic: nn.Module,
    train_imgs: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2e-4,
    n_critic: int = 2,
    lambda_gp: float = 10.0,
    seed: int = 42,
) -> dict:
    """Train WGAN-GP with 1-Lipschitz gradient penalty and Adam betas=(0.0, 0.9)."""
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(train_imgs), batch_size=batch_size, shuffle=True, drop_last=True)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.0, 0.9))
    latent_dim = int(gen.latent_dim)

    c_losses, g_losses, w_dists, g_norms = [], [], [], []
    t0 = time.perf_counter()
    for _ in range(epochs):
        gen.train()
        critic.train()
        ec, eg, ew, egn = [], [], [], []
        step = 0
        for (real,) in loader:
            b = real.shape[0]
            # Critic step
            opt_c.zero_grad(set_to_none=True)
            z = torch.randn(b, latent_dim)
            fake = gen(z).detach()
            c_real = critic(real).mean()
            c_fake = critic(fake).mean()
            gp, gn_val = compute_gradient_penalty(critic, real, fake)
            w_dist = c_real - c_fake
            loss_c = (c_fake - c_real) + lambda_gp * gp
            loss_c.backward()
            opt_c.step()

            ec.append(float(loss_c.item()))
            ew.append(float(w_dist.item()))
            egn.append(float(gn_val))

            step += 1
            if step % n_critic == 0:
                opt_g.zero_grad(set_to_none=True)
                z2 = torch.randn(b, latent_dim)
                loss_g = -critic(gen(z2)).mean()
                loss_g.backward()
                opt_g.step()
                eg.append(float(loss_g.item()))

        c_losses.append(float(np.mean(ec)))
        w_dists.append(float(np.mean(ew)))
        g_norms.append(float(np.mean(egn)))
        g_losses.append(float(np.mean(eg)) if eg else 0.0)

    return {
        "train_seconds": float(time.perf_counter() - t0),
        "critic_losses": c_losses,
        "g_losses": g_losses,
        "wasserstein_dists": w_dists,
        "grad_norms": g_norms,
    }
