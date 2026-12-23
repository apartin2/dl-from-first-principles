"""Deep Learning From First Principles — controlled CPU PyTorch ablations."""

from dl_lab.tabular_net import PlainMLP, ResidualTabularBlock, TabularResNet, get_activation

__all__ = [
    "get_activation",
    "PlainMLP",
    "ResidualTabularBlock",
    "TabularResNet",
]
