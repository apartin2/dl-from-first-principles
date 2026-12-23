"""Training loop and Epoch-1 gradient/attention-entropy diagnostics for Mini-ViT models."""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dl_lab.cv_data import KeypointCropDataset
from dl_lab.cv_trainer import VisionTrainConfig, _compute_loss
from dl_lab.transformer_net import attention_entropy_normalized


class TransformerGradAndAttnTracker:
    """
    Records per-block backward gradient L2 norms on `model.block_projs` during Epoch 1.

    Detaches automatically after Epoch 1 so subsequent epochs incur zero hook overhead.
    """

    def __init__(self, model: nn.Module) -> None:
        self.block_projs: list[nn.Linear] = list(getattr(model, "block_projs", []))
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._accum: dict[int, list[float]] = {i: [] for i in range(len(self.block_projs))}

    def attach(self) -> None:
        self.detach()
        for idx, proj in enumerate(self.block_projs):
            def _bwd_hook(_m: nn.Module, _gi: tuple, go: tuple, i: int = idx) -> None:
                if go and go[0] is not None:
                    self._accum[i].append(float(go[0].detach().norm(2).item()))

            self._handles.append(proj.register_full_backward_hook(_bwd_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def summarize(self) -> list[float]:
        return [
            float(np.mean(self._accum[i])) if self._accum[i] else 0.0
            for i in range(len(self.block_projs))
        ]


def _make_warmup_cosine_lr(optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, total_epochs)
    warm = max(0, min(warmup_epochs, total - 1))

    def _lr_lambda(epoch_idx: int) -> float:
        if warm > 0 and epoch_idx < warm:
            return float(epoch_idx + 1) / float(warm)
        progress = float(epoch_idx - warm) / float(max(1, total - warm))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def train_transformer_model(
    model: nn.Module,
    train_ds: KeypointCropDataset,
    val_ds: KeypointCropDataset,
    config: VisionTrainConfig | None = None,
    warmup_epochs: int = 0,
) -> dict:
    """
    Train a Mini-ViT on CPU with optional linear LR warmup + cosine decay.

    Returns exact training history plus Epoch-1 per-block gradient norms and attention entropy.
    """
    cfg = config or VisionTrainConfig(epochs=25, batch_size=64, lr=3e-3, seed=42)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _make_warmup_cosine_lr(optimizer, total_epochs=cfg.epochs, warmup_epochs=warmup_epochs)

    tracker = TransformerGradAndAttnTracker(model)
    tracker.attach()
    epoch1_block_grad_norms: list[float] = []
    epoch1_attn_entropies: list[float] = []
    final_attn_entropy = 0.0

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

            if epoch == 1 and "attn_maps" in out:
                ent_vals = [attention_entropy_normalized(a) for a in out["attn_maps"]]
                epoch1_attn_entropies.append(float(np.mean(ent_vals)))
        scheduler.step()

        if epoch == 1:
            epoch1_block_grad_norms = tracker.summarize()
            tracker.detach()

        model.eval()
        all_errs: list[np.ndarray] = []
        val_ents: list[float] = []
        with torch.no_grad():
            for imgs, kps, _ in val_loader:
                out_v = model(imgs)
                pred_xy = out_v["coords"].cpu().numpy()
                true_xy = kps.cpu().numpy()
                all_errs.append(np.linalg.norm(pred_xy - true_xy, axis=-1))
                if "attn_maps" in out_v:
                    val_ents.append(float(np.mean([attention_entropy_normalized(a) for a in out_v["attn_maps"]])))

        mean_val_err = float(np.mean(np.concatenate(all_errs, axis=0)))
        train_losses.append(float(np.mean(batch_losses)))
        val_errs.append(mean_val_err)
        if val_ents:
            final_attn_entropy = float(np.mean(val_ents))

        if mean_val_err < best_err:
            best_err = mean_val_err
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    tracker.detach()
    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_epoch": int(best_epoch),
        "best_val_kp_err_px": float(best_err),
        "train_seconds": float(time.perf_counter() - t0),
        "train_losses": [float(v) for v in train_losses],
        "val_kp_errs_px": [float(v) for v in val_errs],
        "epoch1_block_grad_norms": [float(v) for v in epoch1_block_grad_norms],
        "epoch1_attn_entropy": float(np.mean(epoch1_attn_entropies)) if epoch1_attn_entropies else 0.0,
        "final_attn_entropy": float(final_attn_entropy),
    }
