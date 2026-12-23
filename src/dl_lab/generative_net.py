"""Educational PyTorch generative models on 32x32 tee-box crops: ConvAE, ConvVAE, DCGAN & WGAN-GP."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dl_lab.cv_data import generate_crop_dataset


def make_32x32_crop_tensors(n_samples: int, seed: int = 701) -> torch.Tensor:
    """
    Generate clean-wood 32x32 RGB tee-box crops normalized to [-1, 1] float32 (N, 3, 32, 32).

    Mixes in-distribution and off-center horizontal shifts 50/50 so the generative
    models must capture genuine spatial position variety rather than one centered template.
    """
    n_in = n_samples // 2
    n_ood = n_samples - n_in
    s_in = generate_crop_dataset(n_in, clean_frac=1.0, shift_mode="in_dist", seed=seed)
    s_ood = generate_crop_dataset(n_ood, clean_frac=1.0, shift_mode="ood_shift", seed=seed + 1000)
    samples = s_in + s_ood

    rng = np.random.default_rng(seed + 2000)
    order = rng.permutation(len(samples))

    arr = np.empty((len(samples), 3, 32, 32), dtype=np.float32)
    for out_idx, src_idx in enumerate(order):
        bgr = samples[int(src_idx)].image_bgr
        small_bgr = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = rgb * 2.0 - 1.0
        arr[out_idx] = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(arr)


def _init_gen_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvEncoder32(nn.Module):
    """Downsampling encoder: (B, 3, 32, 32) -> (B, 1024)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1, bias=False),  # 16x16
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.out_dim = 64 * 4 * 4
        self.apply(_init_gen_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvDecoder32(nn.Module):
    """
    Upsampling decoder: (B, latent_dim) -> (B, 3, 32, 32) in [-1, 1].

    Uses nearest-neighbor Upsample + 3x3 Conv2d instead of ConvTranspose2d to prevent
    checkerboard artifacts on smooth turf and spherical lighting gradients.
    """

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 64 * 4 * 4)
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),  # 8x8
            nn.Conv2d(64, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 16x16
            nn.Conv2d(48, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 32x32
            nn.Conv2d(24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.apply(_init_gen_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 64, 4, 4)
        return self.net(h)


class ConvAutoencoder(nn.Module):
    """Deterministic convolutional autoencoder (great reconstructions, unregularized latent holes)."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder32()
        self.fc_z = nn.Linear(self.encoder.out_dim, latent_dim)
        self.decoder = ConvDecoder32(latent_dim=latent_dim)
        nn.init.xavier_uniform_(self.fc_z.weight)
        nn.init.zeros_(self.fc_z.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_z(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        return {"recon": self.decode(z), "z": z}


class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder with explicit reparameterization trick:
        z = mu + eps * exp(0.5 * logvar),   eps ~ N(0, I)

    Moving randomness into eps allows backpropagation directly into both mu and logvar.
    """

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder32()
        self.fc_mu = nn.Linear(self.encoder.out_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.encoder.out_dim, latent_dim)
        self.decoder = ConvDecoder32(latent_dim=latent_dim)
        nn.init.xavier_uniform_(self.fc_mu.weight)
        nn.init.zeros_(self.fc_mu.bias)
        nn.init.xavier_uniform_(self.fc_logvar.weight)
        nn.init.zeros_(self.fc_logvar.bias)

    def encode_params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode_params(x)
        z = self.reparameterize(mu, logvar)
        return {"recon": self.decode(z), "mu": mu, "logvar": logvar, "z": z}


def vae_elbo_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-image beta-VAE ELBO loss (reconstruction sum + beta * KL divergence in nats).

    Returns (total_loss, recon_loss_per_img, kl_nats_per_img).
    """
    b = float(x.shape[0])
    recon_loss = F.mse_loss(recon, x, reduction="sum") / b
    kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / b
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


class DCGANGenerator(nn.Module):
    """Wraps ConvDecoder32 directly for exact parameter-matched comparison vs. AE & VAE."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.decoder = ConvDecoder32(latent_dim=latent_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class DCGANDiscriminator(nn.Module):
    """Vanilla DCGAN discriminator outputting raw logits for BCEWithLogitsLoss."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1),  # 16x16 (no BN on layer 1)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(48),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 1),
        )
        self.apply(_init_gen_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WGANCritic(nn.Module):
    """
    WGAN-GP critic outputting unbounded Wasserstein scores.

    Uses InstanceNorm2d instead of BatchNorm2d because gradient penalty penalizes each
    sample's input-gradient norm independently — BatchNorm mixes gradients across the batch.
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.InstanceNorm2d(48, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.InstanceNorm2d(64, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 1),
        )
        self.apply(_init_gen_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_gradient_penalty(
    critic: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """
    1-Lipschitz gradient penalty (Gulrajani et al., 2017):
        GP = E[(||grad_x D(x_hat)||_2 - 1)^2]
    evaluated on random straight-line interpolations x_hat between real and fake images.
    """
    b = real.shape[0]
    alpha = torch.rand(b, 1, 1, 1, device=real.device, dtype=real.dtype)
    interp = (alpha * real + (1.0 - alpha) * fake.detach()).requires_grad_(True)
    d_interp = critic(interp)
    grads = torch.autograd.grad(
        outputs=d_interp.sum(),
        inputs=interp,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norms = grads.reshape(b, -1).norm(2, dim=1)
    gp = ((grad_norms - 1.0) ** 2).mean()
    return gp, float(grad_norms.detach().mean().item())
