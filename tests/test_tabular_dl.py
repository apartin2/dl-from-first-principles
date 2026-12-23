"""Offline unit tests for leak-free preprocessing, activations, hooks, and TabularResNet."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dl_lab.data import make_synthetic_tabular_bundle
from dl_lab.diagnostics import ActivationAndGradientTracker, compute_binary_metrics, sigmoid_np
from dl_lab.tabular_net import PlainMLP, TabularResNet
from dl_lab.trainer import TrainConfig, train_tabular_model


def test_leak_free_preprocessing_maps_unseen_category_to_unk() -> None:
    bundle = make_synthetic_tabular_bundle(n_rows=600, seed=7)
    # Index 0 in test cat_a was explicitly injected as "brand_new_unseen"
    assert int(bundle.test.x_cat[0, 0].item()) == 0
    # Scaler fit strictly on train split -> train mean ~0.0
    train_means = bundle.train.x_num.mean(dim=0).numpy()
    assert np.allclose(train_means, 0.0, atol=1e-5)


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"])
def test_all_activations_forward_backward_and_hooks(act: str) -> None:
    bundle = make_synthetic_tabular_bundle(n_rows=200, seed=11)
    model = PlainMLP(
        num_dim=len(bundle.num_cols),
        cat_cardinalities=bundle.cat_cardinalities,
        hidden_dim=32,
        n_layers=4,
        activation=act,  # type: ignore[arg-type]
        norm="layer",
    )
    tracker = ActivationAndGradientTracker(model)
    tracker.attach()
    logits = model(bundle.train.x_num[:32], bundle.train.x_cat[:32])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, bundle.train.y[:32])
    loss.backward()
    grads, dead = tracker.summarize()
    tracker.detach()

    assert len(grads) == 4
    assert len(dead) == 4
    assert all(np.isfinite(g) and g >= 0.0 for g in grads)
    assert all(0.0 <= d <= 1.0 for d in dead)


def test_tabular_resnet_trains_and_reduces_val_loss() -> None:
    bundle = make_synthetic_tabular_bundle(n_rows=1000, seed=42)
    model = TabularResNet(
        num_dim=len(bundle.num_cols),
        cat_cardinalities=bundle.cat_cardinalities,
        hidden_dim=64,
        n_blocks=3,
        activation="silu",
        norm="layer",
        dropout=0.1,
    )
    res = train_tabular_model(
        model,
        bundle,
        TrainConfig(epochs=8, batch_size=128, lr=4e-3, patience=4, seed=42),
    )
    metrics = compute_binary_metrics(bundle.test.y_np, sigmoid_np(res.test_logits))
    assert res.best_val_loss < res.val_losses[0] or len(res.val_losses) == 1
    assert metrics["roc_auc"] > 0.78
    assert len(res.epoch1_grad_norms) == 7  # 1 stem + 3 blocks * 2 linear layers
