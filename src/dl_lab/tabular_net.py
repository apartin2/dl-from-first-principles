"""Educational PyTorch tabular architectures: activations, entity embeddings, PlainMLP & TabularResNet."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

ActivationName = Literal["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"]
NormName = Literal["none", "batch", "layer"]


def get_activation(name: ActivationName) -> nn.Module:
    """
    Factory returning a fresh activation module instance.

    Fresh instances matter when attaching forward hooks per layer (reusing a single
    nn.ReLU() object across 8 layers makes per-layer dead-neuron tracking ambiguous).
    """
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1)
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def get_norm(name: NormName, dim: int) -> nn.Module:
    if name == "none":
        return nn.Identity()
    if name == "batch":
        return nn.BatchNorm1d(dim)
    if name == "layer":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported normalization: {name}")


def init_linear_for_activation(linear: nn.Linear, activation: ActivationName) -> None:
    """
    Match weight initialization to activation variance behavior:
      - Sigmoid / Tanh: Xavier/Glorot keeps signal variance ~1 across symmetric nonlinearities.
      - ReLU / LeakyReLU / GELU / SiLU: Kaiming/He accounts for zeroing/suppressing the negative half.
    """
    if activation in {"sigmoid", "tanh"}:
        nn.init.xavier_uniform_(linear.weight)
    elif activation == "leaky_relu":
        nn.init.kaiming_normal_(linear.weight, a=0.1, nonlinearity="leaky_relu")
    else:
        nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class EntityEmbeddingEncoder(nn.Module):
    """Learnable low-dimensional lookup tables for categorical columns."""

    def __init__(self, cardinalities: list[int], max_dim: int = 32) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        self.out_dim = 0
        for card in cardinalities:
            emb_dim = min(max_dim, max(4, int(round(1.6 * (card**0.56)))))
            emb = nn.Embedding(num_embeddings=card, embedding_dim=emb_dim)
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)
            self.embeddings.append(emb)
            self.out_dim += emb_dim

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) == 0:
            return x_cat.new_empty((x_cat.shape[0], 0), dtype=torch.float32)
        pieces = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.cat(pieces, dim=1)


class PlainMLP(nn.Module):
    """
    Sequential feedforward network (no skip connections).

    Exposes `self.hidden_linears` and `self.activations` explicitly so our diagnostic
    hooks can inspect exact per-layer gradient L2 norms and dead-neuron percentages.
    """

    def __init__(
        self,
        num_dim: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 128,
        n_layers: int = 4,
        activation: ActivationName = "relu",
        norm: NormName = "layer",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.cat_encoder = EntityEmbeddingEncoder(cat_cardinalities)
        in_dim = num_dim + self.cat_encoder.out_dim

        self.hidden_linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        cur_dim = in_dim
        for _ in range(n_layers):
            lin = nn.Linear(cur_dim, hidden_dim)
            init_linear_for_activation(lin, activation)
            self.hidden_linears.append(lin)
            self.norms.append(get_norm(norm, hidden_dim))
            self.activations.append(get_activation(activation))
            self.dropouts.append(nn.Dropout(dropout) if dropout > 0.0 else nn.Identity())
            cur_dim = hidden_dim

        self.head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_num, self.cat_encoder(x_cat)], dim=1)
        for lin, norm, act, drop in zip(
            self.hidden_linears, self.norms, self.activations, self.dropouts
        ):
            h = drop(act(norm(lin(h))))
        return self.head(h).squeeze(-1)


class ResidualTabularBlock(nn.Module):
    """
    Pre-Norm Residual Block:  out = x + Dropout(Linear2(Act(Linear1(Norm(x)))))

    The identity skip path (+ x) creates an unobstructed gradient highway during
    backpropagation so early layers receive strong gradients even at depth 8+.
    """

    def __init__(
        self,
        dim: int,
        activation: ActivationName = "silu",
        norm: NormName = "layer",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm = get_norm(norm, dim)
        self.lin1 = nn.Linear(dim, dim)
        self.act = get_activation(activation)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lin2 = nn.Linear(dim, dim)

        init_linear_for_activation(self.lin1, activation)
        # Initialize residual projection small so the block starts close to identity
        nn.init.normal_(self.lin2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.act(self.lin1(h))
        h = self.drop(h)
        h = self.lin2(h)
        return x + h


class TabularResNet(nn.Module):
    """
    Tabular ResNet with entity embeddings and Pre-Norm residual blocks.

    With `n_blocks=4`, the trunk contains 8 hidden linear layers — matching the
    exact depth of an 8-layer PlainMLP for an apples-to-apples skip-connection ablation.
    """

    def __init__(
        self,
        num_dim: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 128,
        n_blocks: int = 4,
        activation: ActivationName = "silu",
        norm: NormName = "layer",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.cat_encoder = EntityEmbeddingEncoder(cat_cardinalities)
        in_dim = num_dim + self.cat_encoder.out_dim

        self.stem = nn.Linear(in_dim, hidden_dim)
        init_linear_for_activation(self.stem, activation)

        self.blocks = nn.ModuleList(
            [
                ResidualTabularBlock(hidden_dim, activation=activation, norm=norm, dropout=dropout)
                for _ in range(n_blocks)
            ]
        )
        self.final_norm = get_norm(norm, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Expose flat lists so diagnostics hooks match PlainMLP identically
        self.hidden_linears = [self.stem]
        self.activations = []
        for blk in self.blocks:
            self.hidden_linears.extend([blk.lin1, blk.lin2])
            self.activations.append(blk.act)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        h = self.stem(torch.cat([x_num, self.cat_encoder(x_cat)], dim=1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.final_norm(h)).squeeze(-1)
