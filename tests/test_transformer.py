"""Offline unit tests for Part 3 pure-PyTorch MultiHeadSelfAttention and MiniViTHeatmap."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dl_lab.cv_data import KeypointCropDataset, generate_crop_dataset
from dl_lab.cv_trainer import VisionTrainConfig, evaluate_vision_model
from dl_lab.transformer_net import (
    MiniViTHeatmap,
    MultiHeadSelfAttention,
    make_2d_sincos_pos_embed,
    run_scaling_micro_experiment,
)
from dl_lab.transformer_trainer import train_transformer_model


def test_scaling_micro_experiment_saturation_and_gradient_drop() -> None:
    rows = run_scaling_micro_experiment(d_k_values=(4, 32, 128), seq_len=64, batch_size=16, seed=7)
    unscaled_128 = next(r for r in rows if r["d_k"] == 128 and not r["scale_qk"])
    scaled_128 = next(r for r in rows if r["d_k"] == 128 and r["scale_qk"])

    assert 9.5 < unscaled_128["score_std"] < 13.0
    assert 0.8 < scaled_128["score_std"] < 1.2
    assert unscaled_128["normalized_entropy"] < 0.20 < 0.80 < scaled_128["normalized_entropy"]
    assert unscaled_128["mean_max_weight"] > 0.70
    assert scaled_128["mean_max_weight"] < 0.20
    assert unscaled_128["active_attn_frac"] < scaled_128["active_attn_frac"]
    # Without 1/sqrt(d_k) damping, unscaled scores spike the gradient norm on near-tied random logits
    assert unscaled_128["q_grad_norm"] > scaled_128["q_grad_norm"]


def test_mhsa_shapes_probabilities_and_permutation_equivariance() -> None:
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(embed_dim=32, num_heads=4, dropout=0.0, scale_qk=True)
    attn.eval()

    x = torch.randn(2, 16, 32)
    out, weights = attn(x)
    assert out.shape == (2, 16, 32)
    assert weights.shape == (2, 4, 16, 16)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 16), atol=1e-5)

    # Pure self-attention without positional encoding is strictly permutation equivariant
    perm = torch.randperm(16)
    out_perm, _ = attn(x[:, perm, :])
    assert torch.allclose(out_perm, out[:, perm, :], atol=1e-5)


def test_2d_sincos_pos_embed_distinct_and_finite() -> None:
    pe = make_2d_sincos_pos_embed(8, 8, 48)
    assert pe.shape == (1, 64, 48)
    assert torch.isfinite(pe).all()
    # Every spatial patch token should have a distinct positional vector
    diffs = torch.cdist(pe[0], pe[0])
    off_diag = diffs + torch.eye(64) * 10.0
    assert float(off_diag.min().item()) > 1e-3


@pytest.mark.parametrize(
    ("norm_mode", "pos_mode", "scale_qk"),
    [
        ("pre", "learned", True),
        ("pre", "sin2d", True),
        ("pre", "none", True),
        ("post", "learned", True),
        ("pre", "learned", False),
    ],
)
def test_minivit_variants_forward_backward(
    norm_mode: str,
    pos_mode: str,
    scale_qk: bool,
) -> None:
    x = torch.randn(2, 3, 64, 64)
    target = torch.tensor(
        [
            [[30.0, 14.0], [30.0, 32.0], [30.0, 48.0]],
            [[34.0, 12.0], [34.0, 30.0], [34.0, 46.0]],
        ],
        dtype=torch.float32,
    )
    model = MiniViTHeatmap(
        embed_dim=32,
        num_heads=4,
        depth=2,
        norm_mode=norm_mode,  # type: ignore[arg-type]
        pos_mode=pos_mode,  # type: ignore[arg-type]
        scale_qk=scale_qk,
    )
    out = model(x)
    assert out["coords"].shape == (2, 3, 2)
    assert out["heatmaps"].shape == (2, 3, 64, 64)
    assert len(out["attn_maps"]) == 2
    assert out["attn_maps"][0].shape == (2, 4, 64, 64)

    loss = (out["coords"] - target).pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


def test_transformer_trainer_smoke_and_hooks() -> None:
    tr = generate_crop_dataset(n_samples=16, clean_frac=0.5, shift_mode="in_dist", seed=1)
    va = generate_crop_dataset(n_samples=8, clean_frac=0.5, shift_mode="in_dist", seed=2)
    tr_ds = KeypointCropDataset(tr, augment_hflip=True, seed=3)
    va_ds = KeypointCropDataset(va, augment_hflip=False)

    model = MiniViTHeatmap(embed_dim=32, num_heads=4, depth=3, norm_mode="pre", pos_mode="learned")
    res = train_transformer_model(
        model,
        tr_ds,
        va_ds,
        config=VisionTrainConfig(epochs=2, batch_size=8, lr=3e-3, seed=42),
        warmup_epochs=1,
    )
    assert len(res["train_losses"]) == 2
    assert all(np.isfinite(v) for v in res["train_losses"])
    assert len(res["epoch1_block_grad_norms"]) == 3
    assert all(v > 0.0 for v in res["epoch1_block_grad_norms"])
    assert 0.0 < res["epoch1_attn_entropy"] <= 1.0

    ev = evaluate_vision_model(model, va)
    assert np.isfinite(ev["mean_kp_err_px"])
    assert np.isfinite(ev["height_mae_in"])
