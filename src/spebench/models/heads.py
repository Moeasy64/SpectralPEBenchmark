"""Output heads."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from spebench.registry import register


@register("head", "mlp_readout")
class MLPReadout(nn.Module):
    """Halving MLP from SAN/benchmarking-gnns: in -> in/2 -> ... -> in/2^L -> out."""

    def __init__(self, in_dim: int, out_dim: int, layers: int = 2) -> None:
        super().__init__()
        fc = [nn.Linear(in_dim // 2**i, in_dim // 2 ** (i + 1)) for i in range(layers)]
        fc.append(nn.Linear(in_dim // 2**layers, out_dim))
        self.FC_layers = nn.ModuleList(fc)
        self.L = layers

    def forward(self, x: Tensor) -> Tensor:
        for i in range(self.L):
            x = F.relu(self.FC_layers[i](x))
        return self.FC_layers[self.L](x)
