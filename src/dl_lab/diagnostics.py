"""PyTorch forward/backward diagnostic hooks, binary metrics, and temperature scaling."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch
from torch import nn


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_ece_10bin(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error for binary probabilities."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece_10bin": binary_ece_10bin(y, p, n_bins=10),
    }


def fit_temperature_binary(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing binary cross-entropy on validation logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def _nll(temp: float) -> float:
        p = np.clip(sigmoid_np(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


class ActivationAndGradientTracker:
    """
    Records per-layer:
      1. Inactive / dead / saturated neuron fraction via forward hooks on activations:
         - ReLU: frac(act <= 0)
         - LeakyReLU/GELU/SiLU: frac(|act| <= 1e-3)  (near-zero flat output)
         - Sigmoid: frac(act < 0.05 or act > 0.95)   (flat gradient tails)
         - Tanh: frac(|act| > 0.95)                  (flat gradient tails)
      2. Gradient L2 norm via full backward hooks on each hidden nn.Linear layer.
    """

    def __init__(self, model: nn.Module) -> None:
        self.activation_name = getattr(model, "activation_name", "relu")
        self.hidden_linears: list[nn.Linear] = list(getattr(model, "hidden_linears", []))
        self.activations: list[nn.Module] = list(getattr(model, "activations", []))
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._grad_accum: dict[int, list[float]] = {i: [] for i in range(len(self.hidden_linears))}
        self._dead_accum: dict[int, list[float]] = {i: [] for i in range(len(self.activations))}

    def attach(self) -> None:
        self.detach()
        for idx, act_mod in enumerate(self.activations):
            def _fwd_hook(_m: nn.Module, _inp: tuple, out: torch.Tensor, i: int = idx) -> None:
                a = out.detach()
                if self.activation_name == "relu":
                    frac = float((a <= 1e-6).float().mean().item())
                elif self.activation_name == "sigmoid":
                    frac = float(((a < 0.05) | (a > 0.95)).float().mean().item())
                elif self.activation_name == "tanh":
                    frac = float((a.abs() > 0.95).float().mean().item())
                else:
                    frac = float((a.abs() <= 1e-3).float().mean().item())
                self._dead_accum[i].append(frac)

            self._handles.append(act_mod.register_forward_hook(_fwd_hook))

        for idx, lin_mod in enumerate(self.hidden_linears):
            def _bwd_hook(_m: nn.Module, _gi: tuple, go: tuple, i: int = idx) -> None:
                if go and go[0] is not None:
                    norm_val = float(go[0].detach().norm(2).item())
                    self._grad_accum[i].append(norm_val)

            self._handles.append(lin_mod.register_full_backward_hook(_bwd_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def reset_epoch(self) -> None:
        for k in self._grad_accum:
            self._grad_accum[k].clear()
        for k in self._dead_accum:
            self._dead_accum[k].clear()

    def summarize(self) -> tuple[list[float], list[float]]:
        grad_means = [
            float(np.mean(self._grad_accum[i])) if self._grad_accum[i] else 0.0
            for i in range(len(self.hidden_linears))
        ]
        dead_means = [
            float(np.mean(self._dead_accum[i])) if self._dead_accum[i] else 0.0
            for i in range(len(self.activations))
        ]
        return grad_means, dead_means
