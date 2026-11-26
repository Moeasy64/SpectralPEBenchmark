"""Positional-encoding encoder interface.

A PE encoder reads the spectral fields attached by the spectral stage
(``eigvecs``, ``eigvals``, optionally ``mass``) from a PyG batch and returns one
vector per node. It never sees raw node features and never knows the domain, which is
what lets the same encoder (and the same pretrained weights) be reused across
backbones, datasets, graphs and meshes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch


class PEEncoder(nn.Module, ABC):
    #: fields this encoder needs on the batch
    requires: ClassVar[tuple[str, ...]] = ("eigvecs", "eigvals")

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.out_dim = out_dim

    @abstractmethod
    def forward(self, batch: Batch) -> Tensor:
        """Return node positional encodings of shape [num_nodes, out_dim]."""

    def check_batch(self, batch: Batch) -> None:
        missing = [f for f in self.requires if getattr(batch, f, None) is None]
        if missing:
            raise ValueError(
                f"{type(self).__name__} needs batch fields {missing}; "
                "did you configure a spectral operator?"
            )


def random_sign_flip(eigvecs: Tensor, batch: Tensor | None, num_graphs: int) -> Tensor:
    """Flip the sign of every eigenvector independently, per graph (SAN paper, Sec. 4).

    The public SAN code draws one sign per eigenvector index for the whole batch and
    then never applies it; here each graph gets its own draw.
    """
    signs = torch.randint(0, 2, (num_graphs, eigvecs.size(1)), device=eigvecs.device)
    signs = signs.to(eigvecs.dtype) * 2 - 1
    if batch is None:
        return eigvecs * signs[0]
    return eigvecs * signs[batch]
