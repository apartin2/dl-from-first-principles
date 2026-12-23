"""Pure-PyTorch Transformer & Mini-ViT architectures from scratch (zero nn.MultiheadAttention)."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from dl_lab.vision_net import SpatialSoftArgmax2d

NormMode = Literal["pre", "post"]
PosMode = Literal["learned", "sin2d", "none"]


def make_2d_sincos_pos_embed(grid_h: int, grid_w: int, embed_dim: int) -> torch.Tensor:
    """
    Fixed 2D sinusoidal positional embedding (1, grid_h * grid_w, embed_dim).

    Splits embed_dim in half: first half encodes y-position (sin + cos),
    second half encodes x-position (sin + cos).
    """
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4 for 2D sin-cos embedding, got {embed_dim}.")
    half_dim = embed_dim // 2
    freq_dim = half_dim // 2
    omega = torch.arange(freq_dim, dtype=torch.float32) / float(freq_dim)
    omega = 1.0 / (10000.0**omega)

    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gy = gy.reshape(-1, 1)
    gx = gx.reshape(-1, 1)

    emb_y = torch.cat([torch.sin(gy * omega), torch.cos(gy * omega)], dim=1)
    emb_x = torch.cat([torch.sin(gx * omega), torch.cos(gx * omega)], dim=1)
    return torch.cat([emb_y, emb_x], dim=1).unsqueeze(0)


def attention_entropy_normalized(attn_weights: torch.Tensor) -> float:
    """
    Mean normalized entropy of attention probability distributions in [0, 1].

    1.0 = completely uniform attention; 0.0 = collapsed one-hot (saturated softmax).
    """
    p = attn_weights.detach().clamp_min(1e-12)
    n = p.shape[-1]
    ent = -(p * torch.log(p)).sum(dim=-1)
    norm_ent = ent / math.log(max(2, n))
    return float(norm_ent.mean().item())


def run_scaling_micro_experiment(
    d_k_values: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256),
    seq_len: int = 64,
    batch_size: int = 32,
    seed: int = 42,
) -> list[dict]:
    """
    Analytical 1/sqrt(d_k) experiment using unit-variance Q, K, V ~ N(0, 1).

    Measures attention logit std, normalized entropy, max softmax weight, and the
    backward gradient norm flowing into Q — exposing softmax saturation directly.
    """
    rows: list[dict] = []
    for d_k in d_k_values:
        for scale_qk in (False, True):
            gen = torch.Generator().manual_seed(seed + d_k)
            q = torch.randn(batch_size, seq_len, d_k, generator=gen, requires_grad=True)
            k = torch.randn(batch_size, seq_len, d_k, generator=gen, requires_grad=True)
            v = torch.randn(batch_size, seq_len, d_k, generator=gen, requires_grad=True)
            target = torch.randn(batch_size, seq_len, d_k, generator=gen)

            scores = q @ k.transpose(-2, -1)
            if scale_qk:
                scores = scores / math.sqrt(float(d_k))
            score_std = float(scores.detach().std().item())

            attn = F.softmax(scores, dim=-1)
            ent = attention_entropy_normalized(attn.unsqueeze(1))
            max_w = float(attn.detach().max(dim=-1).values.mean().item())
            active_frac = float((attn.detach() > 1e-3).float().mean().item())

            out = attn @ v
            loss = F.mse_loss(out, target)
            loss.backward()
            q_grad_norm = float(q.grad.detach().norm(2).item()) if q.grad is not None else 0.0

            rows.append(
                {
                    "d_k": int(d_k),
                    "scale_qk": bool(scale_qk),
                    "score_std": score_std,
                    "normalized_entropy": ent,
                    "mean_max_weight": max_w,
                    "active_attn_frac": active_frac,
                    "q_grad_norm": q_grad_norm,
                }
            )
    return rows


class MultiHeadSelfAttention(nn.Module):
    """
    Pure-PyTorch Multi-Head Self-Attention (no nn.MultiheadAttention wrapper).

    Computes:
        Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    and returns both the projected token outputs and raw (B, H, N, N) attention maps.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        scale_qk: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale_qk = scale_qk
        self.scale = (self.head_dim ** -0.5) if scale_qk else 1.0

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)  # each: (B, H, N, d_k)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_used = self.attn_drop(attn_weights)

        out = (attn_used @ v).transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        return out, attn_weights


class TransformerBlock(nn.Module):
    """
    Single Transformer encoder block supporting Pre-Norm and Post-Norm residual placement.

      - Pre-Norm:  x = x + Attn(LN(x));   x = x + MLP(LN(x))
      - Post-Norm: x = LN(x + Attn(x));   x = LN(x + MLP(x))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        norm_mode: NormMode = "pre",
        scale_qk: bool = True,
    ) -> None:
        super().__init__()
        self.norm_mode = norm_mode
        hidden_dim = int(round(embed_dim * mlp_ratio))

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            scale_qk=scale_qk,
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, embed_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.norm_mode == "pre":
            attn_out, attn_w = self.attn(self.ln1(x))
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
        else:
            attn_out, attn_w = self.attn(x)
            x = self.ln1(x + attn_out)
            x = self.ln2(x + self.mlp(x))
        return x, attn_w


class MiniViTHeatmap(nn.Module):
    """
    Pure patch-based Vision Transformer for 2D keypoint heatmap localization.

    Zero spatial convolutions inside the encoder or decoder: a 64x64 image is chopped
    into 8x8 = 64 non-overlapping patch tokens, processed purely by MultiHeadSelfAttention,
    and projected directly back into 3 full-res 64x64 heatmaps for SpatialSoftArgmax2d.
    """

    def __init__(
        self,
        num_keypoints: int = 3,
        image_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 48,
        num_heads: int = 4,
        depth: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        norm_mode: NormMode = "pre",
        pos_mode: PosMode = "learned",
        scale_qk: bool = True,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size}).")
        self.num_keypoints = num_keypoints
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_tokens = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.norm_mode = norm_mode
        self.pos_mode = pos_mode
        self.scale_qk = scale_qk

        # Non-overlapping patchify projection (equivalent to flattening each 8x8x3 patch + Linear)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        if pos_mode == "learned":
            self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, embed_dim) * 0.02)
            self.register_buffer("pos_embed_fixed", None)
        elif pos_mode == "sin2d":
            self.pos_embed = None
            fixed = make_2d_sincos_pos_embed(self.grid_size, self.grid_size, embed_dim)
            self.register_buffer("pos_embed_fixed", fixed)
        else:
            self.pos_embed = None
            self.register_buffer("pos_embed_fixed", None)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    norm_mode=norm_mode,
                    scale_qk=scale_qk,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim) if norm_mode == "pre" else nn.Identity()

        # Pure per-token linear patch un-embedding back to K x 64 x 64 heatmaps
        self.head = nn.Linear(embed_dim, num_keypoints * patch_size * patch_size)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

        self.soft_argmax = SpatialSoftArgmax2d(height=image_size, width=image_size)
        # Expose per-block output projections for clean gradient-norm backward hooks
        self.block_projs = [blk.attn.proj for blk in self.blocks]

    def forward(self, x: torch.Tensor) -> dict:
        b = x.shape[0]
        # (B, 3, 64, 64) -> (B, D, 8, 8) -> (B, 64, D)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        elif self.pos_embed_fixed is not None:
            tokens = tokens + self.pos_embed_fixed

        attn_maps: list[torch.Tensor] = []
        for blk in self.blocks:
            tokens, attn_w = blk(tokens)
            attn_maps.append(attn_w)

        tokens = self.final_norm(tokens)
        # (B, 64, K*p*p) -> (B, gh, gw, K, p, p) -> (B, K, gh, p, gw, p) -> (B, K, 64, 64)
        p = self.patch_size
        g = self.grid_size
        logits = (
            self.head(tokens)
            .view(b, g, g, self.num_keypoints, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(b, self.num_keypoints, self.image_size, self.image_size)
        )
        coords, prob, log_prob = self.soft_argmax(logits)
        return {
            "coords": coords,
            "heatmaps": prob,
            "log_prob": log_prob,
            "attn_maps": attn_maps,
        }
