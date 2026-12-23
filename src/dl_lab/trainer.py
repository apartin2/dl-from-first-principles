"""Clean CPU PyTorch training loop with early stopping, cosine LR, and hook telemetry."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dl_lab.data import TabularDataBundle, TabularDataset, TabularSplit
from dl_lab.diagnostics import ActivationAndGradientTracker


@dataclass
class TrainConfig:
    epochs: int = 16
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    use_cosine_lr: bool = True
    grad_clip: float = 1.0
    patience: int = 5
    seed: int = 42


@dataclass
class TrainResult:
    best_val_loss: float
    best_epoch: int
    train_seconds: float
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    epoch1_grad_norms: list[float] = field(default_factory=list)
    final_grad_norms: list[float] = field(default_factory=list)
    final_inactive_rates: list[float] = field(default_factory=list)
    val_logits: np.ndarray = field(default_factory=lambda: np.array([]))
    test_logits: np.ndarray = field(default_factory=lambda: np.array([]))
    inference_ms_per_1k: float = 0.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_logits(model: nn.Module, split: TabularSplit) -> tuple[np.ndarray, float]:
    model.eval()
    t0 = time.perf_counter()
    logits = model(split.x_num, split.x_cat).cpu().numpy().astype(np.float64)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_1k = dt_ms * (1000.0 / max(1, len(split.y_np)))
    return logits, float(ms_per_1k)


def train_tabular_model(
    model: nn.Module,
    bundle: TabularDataBundle,
    config: TrainConfig | None = None,
) -> TrainResult:
    cfg = config or TrainConfig()
    set_seed(cfg.seed)

    train_loader = DataLoader(
        TabularDataset(bundle.train),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)
        if cfg.use_cosine_lr
        else None
    )

    tracker = ActivationAndGradientTracker(model)
    tracker.attach()

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    train_losses: list[float] = []
    val_losses: list[float] = []
    epoch1_grads: list[float] = []
    last_grads: list[float] = []
    last_dead: list[float] = []

    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tracker.reset_epoch()
        running_loss = 0.0
        n_samples = 0

        for x_num, x_cat, y_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_num, x_cat)
            loss = criterion(logits, y_batch)
            loss.backward()
            if cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += float(loss.item()) * len(y_batch)
            n_samples += len(y_batch)

        if scheduler is not None:
            scheduler.step()

        grad_means, dead_means = tracker.summarize()
        if epoch == 1:
            epoch1_grads = grad_means
        last_grads = grad_means
        last_dead = dead_means

        tr_loss = running_loss / max(1, n_samples)
        train_losses.append(tr_loss)

        # Validation pass (detach tracker during eval so only train stats accumulate)
        tracker.detach()
        model.eval()
        with torch.no_grad():
            val_logits_t = model(bundle.val.x_num, bundle.val.x_cat)
            v_loss = float(criterion(val_logits_t, bundle.val.y).item())
        val_losses.append(v_loss)
        tracker.attach()

        if v_loss < best_val - 1e-5:
            best_val = v_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    train_secs = time.perf_counter() - t_start
    tracker.detach()

    model.load_state_dict(best_state)
    val_logits, _ = predict_logits(model, bundle.val)
    test_logits, ms_per_1k = predict_logits(model, bundle.test)

    return TrainResult(
        best_val_loss=best_val,
        best_epoch=best_epoch,
        train_seconds=float(train_secs),
        train_losses=train_losses,
        val_losses=val_losses,
        epoch1_grad_norms=epoch1_grads,
        final_grad_norms=last_grads,
        final_inactive_rates=last_dead,
        val_logits=val_logits,
        test_logits=test_logits,
        inference_ms_per_1k=ms_per_1k,
    )
