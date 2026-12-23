"""CPU-friendly PyTorch training loop and evaluation metrics for keypoint-heatmap CNNs."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dl_lab.cv_data import (
    CropSample,
    DEFAULT_ELEVATION_DEG,
    KeypointCropDataset,
    keypoints_to_height_in,
)
from dl_lab.vision_net import make_gaussian_heatmaps


@dataclass
class VisionTrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    kl_weight: float = 2.0
    heatmap_sigma: float = 2.0
    grad_clip: float = 2.0
    seed: int = 42


@dataclass
class VisionTrainResult:
    best_epoch: int
    best_val_kp_err_px: float
    train_seconds: float
    train_losses: list[float] = field(default_factory=list)
    val_kp_errs_px: list[float] = field(default_factory=list)


def _compute_loss(
    out: dict[str, torch.Tensor],
    true_xy: torch.Tensor,
    kl_weight: float,
    heatmap_sigma: float,
) -> torch.Tensor:
    pred_xy = out["coords"]
    coord_loss = F.smooth_l1_loss(pred_xy, true_xy, beta=0.5)
    if "log_prob" in out:
        target_prob = make_gaussian_heatmaps(
            true_xy,
            height=out["log_prob"].shape[-2],
            width=out["log_prob"].shape[-1],
            sigma=heatmap_sigma,
        )
        kl = F.kl_div(out["log_prob"], target_prob, reduction="batchmean") / float(true_xy.shape[1])
        return coord_loss + kl_weight * kl
    return coord_loss


def train_vision_model(
    model: nn.Module,
    train_ds: KeypointCropDataset,
    val_ds: KeypointCropDataset,
    config: VisionTrainConfig | None = None,
) -> VisionTrainResult:
    """Train a vision localization model on CPU with best-checkpoint restoration."""
    cfg = config or VisionTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    best_err = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    train_losses: list[float] = []
    val_errs: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for imgs, kps, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            loss = _compute_loss(out, kps, cfg.kl_weight, cfg.heatmap_sigma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            batch_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        all_errs: list[np.ndarray] = []
        with torch.no_grad():
            for imgs, kps, _ in val_loader:
                pred_xy = model(imgs)["coords"].cpu().numpy()
                true_xy = kps.cpu().numpy()
                err = np.linalg.norm(pred_xy - true_xy, axis=-1)
                all_errs.append(err)
        mean_val_err = float(np.mean(np.concatenate(all_errs, axis=0)))
        train_losses.append(float(np.mean(batch_losses)))
        val_errs.append(mean_val_err)

        if mean_val_err < best_err:
            best_err = mean_val_err
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return VisionTrainResult(
        best_epoch=best_epoch,
        best_val_kp_err_px=best_err,
        train_seconds=time.perf_counter() - t0,
        train_losses=train_losses,
        val_kp_errs_px=val_errs,
    )


def evaluate_vision_model(
    model: nn.Module,
    samples: list[CropSample],
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
) -> dict:
    """Evaluate a PyTorch model on CropSample items with exact single-crop CPU latency."""
    ds = KeypointCropDataset(samples, augment_hflip=False)
    model.eval()

    pred_kps_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(ds), 64):
            batch_imgs = ds.images[i : i + 64]
            pred_kps_list.append(model(batch_imgs)["coords"].cpu().numpy())
    pred_kps = np.concatenate(pred_kps_list, axis=0)
    true_kps = ds.keypoints.cpu().numpy()

    # Single-crop latency (batch_size=1) for apples-to-apples comparison vs. OpenCV
    n_bench = min(60, len(ds))
    with torch.no_grad():
        _ = model(ds.images[0:1])  # warm-up
        t0 = time.perf_counter()
        for i in range(n_bench):
            _ = model(ds.images[i : i + 1])
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, n_bench)

    kp_errs = np.linalg.norm(pred_kps - true_kps, axis=-1)  # (N, 3)
    h_errs = np.array(
        [
            abs(keypoints_to_height_in(pred_kps[i], elevation_deg=elevation_deg) - samples[i].true_height_in)
            for i in range(len(samples))
        ],
        dtype=np.float64,
    )
    return {
        "detection_rate": 1.0,
        "mean_kp_err_px": float(np.mean(kp_errs)),
        "median_kp_err_px": float(np.median(kp_errs)),
        "p95_kp_err_px": float(np.percentile(kp_errs, 95)),
        "per_kp_err_px": {
            "ball_top": float(np.mean(kp_errs[:, 0])),
            "ball_bottom": float(np.mean(kp_errs[:, 1])),
            "tee_base": float(np.mean(kp_errs[:, 2])),
        },
        "height_mae_in": float(np.mean(h_errs)),
        "height_p95_err_in": float(np.percentile(h_errs, 95)),
        "inference_ms_per_crop": float(latency_ms),
    }


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
