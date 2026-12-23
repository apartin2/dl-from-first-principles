"""Educational PyTorch CNN architectures, receptive-field math, and 2D Spatial Soft-Argmax."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def compute_receptive_field(layers: list[tuple[int, int]]) -> int:
    """
    Compute exact theoretical receptive field from a sequence of (kernel_size, stride) pairs.

    Formula:
        rf_out   = rf_in + (kernel_size - 1) * jump_in
        jump_out = jump_in * stride
    """
    rf = 1
    jump = 1
    for kernel_size, stride in layers:
        rf += (kernel_size - 1) * jump
        jump *= stride
    return rf


def make_gaussian_heatmaps(
    keypoints_xy: torch.Tensor,
    height: int = 64,
    width: int = 64,
    sigma: float = 2.0,
) -> torch.Tensor:
    """
    Convert sub-pixel keypoints (B, K, 2) into normalized 2D Gaussian distributions (B, K, H, W).

    Each channel sums to 1.0 over (H, W), matching SpatialSoftArgmax2d's probability output.
    """
    device = keypoints_xy.device
    dtype = keypoints_xy.dtype
    ys = torch.arange(height, device=device, dtype=dtype).view(1, 1, height, 1)
    xs = torch.arange(width, device=device, dtype=dtype).view(1, 1, 1, width)

    kp_x = keypoints_xy[:, :, 0].unsqueeze(-1).unsqueeze(-1)
    kp_y = keypoints_xy[:, :, 1].unsqueeze(-1).unsqueeze(-1)

    sq_dist = (xs - kp_x) ** 2 + (ys - kp_y) ** 2
    heat = torch.exp(-0.5 * sq_dist / (sigma * sigma))
    heat = heat / heat.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return heat


class SpatialSoftArgmax2d(nn.Module):
    """
    Differentiable expectation over 2D spatial heatmap probabilities.

    Unlike argmax (piecewise constant, zero gradient) or GlobalAvgPool (destroys spatial
    layout), soft-argmax computes E[(x, y)] directly on the pixel coordinate grid with
    sub-pixel precision and clean gradients back to every convolutional filter.
    """

    def __init__(self, height: int = 64, width: int = 64) -> None:
        super().__init__()
        self.height = height
        self.width = width
        xs = torch.arange(width, dtype=torch.float32).view(1, 1, 1, width).expand(1, 1, height, width)
        ys = torch.arange(height, dtype=torch.float32).view(1, 1, height, 1).expand(1, 1, height, width)
        self.register_buffer("grid_x", xs.clone())
        self.register_buffer("grid_y", ys.clone())

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, h, w = logits.shape
        log_prob = F.log_softmax(logits.flatten(2), dim=-1).view(b, k, h, w)
        prob = log_prob.exp()
        pred_x = (prob * self.grid_x[:, :, :h, :w]).sum(dim=(-2, -1))
        pred_y = (prob * self.grid_y[:, :, :h, :w]).sum(dim=(-2, -1))
        coords = torch.stack([pred_x, pred_y], dim=-1)
        return coords, prob, log_prob


def _init_conv_kaiming(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvResBlock(nn.Module):
    """Residual 3x3 convolutional block with BatchNorm2d and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.SiLU()

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

        self.apply(_init_conv_kaiming)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        h = self.act1(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act2(h + identity)


class FlattenedMLP(nn.Module):
    """
    Baseline showing why flattening pixels into a tabular MLP breaks translation equivariance.

    3 x 64 x 64 = 12,288 inputs -> ~1.59M parameters even for a tiny 2-layer MLP,
    and every shifted horizontal position must be memorized from scratch.
    """

    def __init__(
        self,
        num_keypoints: int = 3,
        image_size: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.image_size = image_size
        self.encoder_rf_spec: list[tuple[int, int]] = []
        in_dim = 3 * image_size * image_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_keypoints * 2),
        )
        self.apply(_init_conv_kaiming)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(x).view(-1, self.num_keypoints, 2)
        coords = torch.sigmoid(raw) * float(self.image_size - 1)
        return {"coords": coords}


class DirectCoordCNN(nn.Module):
    """
    Same ConvResBlock encoder as the U-Net, but collapses spatial maps with AdaptiveAvgPool2d(1).

    Demonstrates the GlobalAvgPool bottleneck: averaging away (x, y) coordinates makes precise
    sub-pixel keypoint regression much harder despite full weight-sharing convolutions.
    """

    def __init__(
        self,
        num_keypoints: int = 3,
        base_ch: int = 16,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.image_size = image_size
        self.encoder_rf_spec = [
            (3, 1),
            (3, 1),
            (3, 1),
            (3, 2),
            (3, 1),
            (3, 2),
            (3, 1),
            (3, 1),
            (3, 1),
        ]
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(),
        )
        self.enc1 = ConvResBlock(base_ch, base_ch, stride=1)
        self.enc2 = ConvResBlock(base_ch, base_ch * 2, stride=2)
        self.enc3 = ConvResBlock(base_ch * 2, base_ch * 3, stride=2)
        self.bottleneck = ConvResBlock(base_ch * 3, base_ch * 3, stride=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 3, 64),
            nn.SiLU(),
            nn.Linear(64, num_keypoints * 2),
        )
        self.apply(_init_conv_kaiming)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.stem(x)
        h = self.enc1(s1)
        h = self.enc2(h)
        h = self.enc3(h)
        h = self.bottleneck(h)
        raw = self.head(self.pool(h)).view(-1, self.num_keypoints, 2)
        coords = torch.sigmoid(raw) * float(self.image_size - 1)
        return {"coords": coords, "stage1_feat": s1}


class ShallowHeatmapCNN(nn.Module):
    """
    Two-layer 3x3 CNN with NO downsampling (theoretical receptive field = 5x5 px!).

    Shows what happens when spatial equivariance and soft-argmax are both present,
    but the network literally cannot see enough surrounding ball/tee context.
    """

    def __init__(
        self,
        num_keypoints: int = 3,
        base_ch: int = 16,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.encoder_rf_spec = [(3, 1), (3, 1)]
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(base_ch, num_keypoints, kernel_size=1)
        self.soft_argmax = SpatialSoftArgmax2d(height=image_size, width=image_size)
        self.apply(_init_conv_kaiming)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.conv1(x)
        h = self.conv2(s1)
        logits = self.head(h)
        coords, prob, log_prob = self.soft_argmax(logits)
        return {
            "coords": coords,
            "heatmaps": prob,
            "log_prob": log_prob,
            "stage1_feat": s1,
        }


class EncoderDecoderHeatmapCNN(nn.Module):
    """
    Compact residual U-Net (or plain encoder-decoder when use_skips=False) + SpatialSoftArgmax2d.

    Encoder path downsamples 64 -> 32 -> 16, giving a 41x41 px theoretical receptive field
    at the bottleneck while skip connections preserve crisp 64x64 edge boundaries for the decoder.
    """

    def __init__(
        self,
        num_keypoints: int = 3,
        base_ch: int = 16,
        use_skips: bool = True,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.use_skips = use_skips
        self.encoder_rf_spec = [
            (3, 1),
            (3, 1),
            (3, 1),
            (3, 2),
            (3, 1),
            (3, 2),
            (3, 1),
            (3, 1),
            (3, 1),
        ]
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
        )
        self.enc1 = ConvResBlock(c1, c1, stride=1)   # 64x64
        self.enc2 = ConvResBlock(c1, c2, stride=2)   # 32x32
        self.enc3 = ConvResBlock(c2, c3, stride=2)   # 16x16
        self.bottleneck = ConvResBlock(c3, c3, stride=1)

        dec2_in = (c3 + c2) if use_skips else c3
        dec1_in = (c2 + c1) if use_skips else c2
        self.dec2 = ConvResBlock(dec2_in, c2, stride=1)  # 32x32
        self.dec1 = ConvResBlock(dec1_in, c1, stride=1)  # 64x64
        self.head = nn.Conv2d(c1, num_keypoints, kernel_size=1)
        self.soft_argmax = SpatialSoftArgmax2d(height=image_size, width=image_size)
        self.apply(_init_conv_kaiming)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s1 = self.stem(x)
        e1 = self.enc1(s1)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        u2 = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1) if self.use_skips else u2)

        u1 = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1) if self.use_skips else u1)

        logits = self.head(d1)
        coords, prob, log_prob = self.soft_argmax(logits)
        return {
            "coords": coords,
            "heatmaps": prob,
            "log_prob": log_prob,
            "stage1_feat": s1,
        }
