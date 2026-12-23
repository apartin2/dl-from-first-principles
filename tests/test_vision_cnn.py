"""Offline unit tests for Part 2 vision CNNs, soft-argmax, crop simulator, and OpenCV baseline."""

from __future__ import annotations

import numpy as np
import torch

from dl_lab.cv_baseline import evaluate_classical_baseline
from dl_lab.cv_data import (
    CROP_SIZE,
    KeypointCropDataset,
    generate_crop_dataset,
    keypoints_to_height_in,
)
from dl_lab.cv_trainer import VisionTrainConfig, evaluate_vision_model, train_vision_model
from dl_lab.vision_net import (
    DirectCoordCNN,
    EncoderDecoderHeatmapCNN,
    FlattenedMLP,
    ShallowHeatmapCNN,
    SpatialSoftArgmax2d,
    compute_receptive_field,
    make_gaussian_heatmaps,
)


def test_spatial_soft_argmax_subpixel_recovery() -> None:
    target = torch.tensor([[[17.35, 42.80], [31.25, 19.60], [45.70, 51.15]]], dtype=torch.float32)
    heat = make_gaussian_heatmaps(target, height=64, width=64, sigma=2.0)
    assert torch.allclose(heat.sum(dim=(-2, -1)), torch.ones((1, 3)), atol=1e-5)

    logits = torch.log(heat.clamp_min(1e-12))
    layer = SpatialSoftArgmax2d(height=64, width=64)
    coords, prob, log_prob = layer(logits)
    assert coords.shape == (1, 3, 2)
    assert prob.shape == (1, 3, 64, 64)
    assert log_prob.shape == (1, 3, 64, 64)
    max_err = float((coords - target).abs().max().item())
    assert max_err < 0.01, f"Expected < 0.01 px soft-argmax error, got {max_err}"


def test_receptive_field_math() -> None:
    shallow = ShallowHeatmapCNN()
    unet = EncoderDecoderHeatmapCNN(use_skips=True)
    assert compute_receptive_field(shallow.encoder_rf_spec) == 5
    assert compute_receptive_field(unet.encoder_rf_spec) >= 35


def test_crop_simulator_bounds_and_physics() -> None:
    in_dist = generate_crop_dataset(n_samples=30, clean_frac=0.5, shift_mode="in_dist", seed=123)
    ood = generate_crop_dataset(n_samples=30, clean_frac=0.5, shift_mode="ood_shift", seed=456)

    for s in in_dist + ood:
        assert s.image_bgr.shape == (CROP_SIZE, CROP_SIZE, 3)
        assert s.keypoints_xy.shape == (3, 2)
        assert np.all(s.keypoints_xy >= 3.0) and np.all(s.keypoints_xy <= 60.0)
        recovered = keypoints_to_height_in(s.keypoints_xy)
        assert abs(recovered - s.true_height_in) < 1e-4

    for s in ood:
        cx = float(s.keypoints_xy[0, 0])
        assert cx < 24.0 or cx > 40.0, f"OOD shift center unexpectedly inside [24, 40]: {cx}"


def test_horizontal_flip_augmentation_exact() -> None:
    samples = generate_crop_dataset(n_samples=8, clean_frac=1.0, shift_mode="in_dist", seed=7)
    ds_raw = KeypointCropDataset(samples, augment_hflip=False)
    ds_flip = KeypointCropDataset(samples, augment_hflip=True, seed=99)

    saw_flip = False
    for i in range(len(samples)):
        img_raw, kp_raw, _ = ds_raw[i]
        img_f, kp_f, _ = ds_flip[i]
        if not torch.allclose(img_raw, img_f):
            saw_flip = True
            assert torch.allclose(img_f, torch.flip(img_raw, dims=[-1]))
            assert torch.allclose(kp_f[:, 0], 63.0 - kp_raw[:, 0], atol=1e-4)
            assert torch.allclose(kp_f[:, 1], kp_raw[:, 1], atol=1e-4)
    assert saw_flip, "Expected at least one horizontally flipped sample across 8 items"


def test_all_vision_models_forward_and_backward() -> None:
    x = torch.randn(2, 3, 64, 64)
    target = torch.tensor(
        [
            [[30.0, 12.0], [30.0, 30.0], [30.0, 48.0]],
            [[34.0, 10.0], [34.0, 28.0], [34.0, 46.0]],
        ],
        dtype=torch.float32,
    )
    models = [
        FlattenedMLP(),
        DirectCoordCNN(),
        ShallowHeatmapCNN(),
        EncoderDecoderHeatmapCNN(use_skips=False),
        EncoderDecoderHeatmapCNN(use_skips=True),
    ]
    for model in models:
        model.zero_grad(set_to_none=True)
        out = model(x)
        assert out["coords"].shape == (2, 3, 2)
        loss = (out["coords"] - target).pow(2).mean()
        if "log_prob" in out:
            gt_h = make_gaussian_heatmaps(target, 64, 64, sigma=2.0)
            loss = loss + torch.nn.functional.kl_div(out["log_prob"], gt_h, reduction="batchmean")
        loss.backward()
        assert torch.isfinite(loss)
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grad, f"{model.__class__.__name__} produced zero gradients"


def test_classical_opencv_baseline_clean_sanity() -> None:
    clean_samples = generate_crop_dataset(n_samples=25, clean_frac=1.0, shift_mode="in_dist", seed=11)
    metrics, preds = evaluate_classical_baseline(clean_samples)
    assert len(preds) == 25
    assert metrics["detection_rate"] >= 0.90
    assert metrics["mean_kp_err_px"] < 2.5, f"Clean classical error too high: {metrics}"
    assert metrics["height_mae_in"] < 0.20, f"Clean classical height MAE too high: {metrics}"


def test_mini_training_loop_smoke() -> None:
    tr = generate_crop_dataset(n_samples=16, clean_frac=0.5, shift_mode="in_dist", seed=1)
    va = generate_crop_dataset(n_samples=8, clean_frac=0.5, shift_mode="in_dist", seed=2)
    tr_ds = KeypointCropDataset(tr, augment_hflip=True, seed=3)
    va_ds = KeypointCropDataset(va, augment_hflip=False)

    model = EncoderDecoderHeatmapCNN(base_ch=8, use_skips=True)
    res = train_vision_model(
        model,
        tr_ds,
        va_ds,
        config=VisionTrainConfig(epochs=2, batch_size=8, lr=3e-3, seed=42),
    )
    assert len(res.train_losses) == 2
    assert all(np.isfinite(v) for v in res.train_losses)
    assert res.best_epoch in (1, 2)
    ev = evaluate_vision_model(model, va)
    assert np.isfinite(ev["mean_kp_err_px"])
    assert np.isfinite(ev["height_mae_in"])
