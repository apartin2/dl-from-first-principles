"""Offline unit tests for Part 4 generative models (ConvAE, ConvVAE, DCGAN, WGAN-GP)."""

from __future__ import annotations

import numpy as np
import torch

from dl_lab.generative_net import (
    ConvAutoencoder,
    ConvVAE,
    DCGANDiscriminator,
    DCGANGenerator,
    WGANCritic,
    compute_gradient_penalty,
    make_32x32_crop_tensors,
    vae_elbo_loss,
)
from dl_lab.generative_trainer import (
    evaluate_generated_samples,
    train_vae,
    train_wgan_gp,
)


def test_vae_reparameterize_gradients_flow_to_mu_and_logvar() -> None:
    mu = torch.zeros(4, 8, requires_grad=True)
    logvar = torch.zeros(4, 8, requires_grad=True)
    z = ConvVAE.reparameterize(mu, logvar)
    loss = z.pow(2).sum()
    loss.backward()
    assert mu.grad is not None and float(mu.grad.abs().sum().item()) > 0.0
    assert logvar.grad is not None and float(logvar.grad.abs().sum().item()) > 0.0


def test_vae_elbo_loss_exact_kl_zero_and_beta_scaling() -> None:
    x = torch.zeros(2, 3, 32, 32)
    mu0 = torch.zeros(2, 16)
    lv0 = torch.zeros(2, 16)
    tot0, rec0, kl0 = vae_elbo_loss(x, x, mu0, lv0, beta=1.0)
    assert float(tot0.item()) == 0.0
    assert float(rec0.item()) == 0.0
    assert float(kl0.item()) == 0.0

    mu1 = torch.ones(2, 16)
    tot_b1, _, kl1 = vae_elbo_loss(x, x, mu1, lv0, beta=1.0)
    tot_b5, _, kl5 = vae_elbo_loss(x, x, mu1, lv0, beta=5.0)
    assert float(kl1.item()) > 0.0
    assert np.isclose(float(tot_b5.item()), 5.0 * float(tot_b1.item()), atol=1e-5)
    assert np.isclose(float(kl1.item()), float(kl5.item()), atol=1e-5)


def test_generative_models_shapes_and_gradients() -> None:
    x = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
    z = torch.randn(2, 16)

    ae = ConvAutoencoder(latent_dim=16)
    out_ae = ae(x)
    assert out_ae["recon"].shape == (2, 3, 32, 32)
    assert out_ae["z"].shape == (2, 16)
    out_ae["recon"].pow(2).mean().backward()

    vae = ConvVAE(latent_dim=16)
    out_vae = vae(x)
    assert out_vae["recon"].shape == (2, 3, 32, 32)
    tot, _, _ = vae_elbo_loss(out_vae["recon"], x, out_vae["mu"], out_vae["logvar"])
    tot.backward()

    gen = DCGANGenerator(latent_dim=16)
    fake = gen(z)
    assert fake.shape == (2, 3, 32, 32)

    disc = DCGANDiscriminator()
    d_out = disc(fake)
    assert d_out.shape == (2, 1)
    d_out.mean().backward()

    critic = WGANCritic()
    c_out = critic(x)
    assert c_out.shape == (2, 1)
    gp, gnorm = compute_gradient_penalty(critic, x, fake.detach())
    assert torch.isfinite(gp)
    assert np.isfinite(gnorm) and gnorm > 0.0
    gp.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.parameters())
    assert has_grad


def test_generative_metrics_sanity_and_mode_collapse_detection() -> None:
    real = make_32x32_crop_tensors(n_samples=32, seed=11)
    same = evaluate_generated_samples(real, real)
    assert same["fd_spatial"] < 1e-3
    assert 0.90 < same["diversity_ratio"] < 1.10

    collapsed = torch.zeros_like(real)
    bad = evaluate_generated_samples(real, collapsed)
    assert bad["diversity_ratio"] < 0.05
    assert bad["fd_spatial"] > 1.0


def test_mini_vae_and_wgan_gp_smoke() -> None:
    imgs = make_32x32_crop_tensors(n_samples=16, seed=19)
    vae = ConvVAE(latent_dim=16)
    res_v = train_vae(vae, imgs, imgs, beta=1.0, epochs=2, batch_size=8, seed=1)
    assert len(res_v["losses"]) == 2
    assert all(np.isfinite(v) for v in res_v["losses"])

    gen = DCGANGenerator(latent_dim=16)
    critic = WGANCritic()
    res_w = train_wgan_gp(gen, critic, imgs, epochs=2, batch_size=8, n_critic=2, seed=1)
    assert len(res_w["critic_losses"]) == 2
    assert all(np.isfinite(v) for v in res_w["grad_norms"])
