"""Positional-encoding encoder interface.

A PE encoder reads the spectral fields attached by the spectral stage
(``eigvecs``, ``eigvals``, optionally ``mass``) from a PyG batch and returns one
vector per node (``level = "node"``) or one per node pair (``level = "edge"``, called
with the pairs ``(src, dst)``; e.g. SAN's edge LPE). It never sees raw node features and never knows the domain, which is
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
    #: "node": forward(batch) -> [N, out_dim]
    #: "edge": forward(batch, src, dst) -> [P, out_dim], one vector per pair src -> dst
    level: ClassVar[str] = "node"

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.out_dim = out_dim

    @abstractmethod
    def forward(self, batch: Batch, *pairs: Tensor) -> Tensor:
        """Node PE [num_nodes, out_dim], or pair PE [num_pairs, out_dim] for edge PEs."""

    def check_batch(self, batch: Batch) -> None:
        missing = [f for f in self.requires if getattr(batch, f, None) is None]
        if missing:
            raise ValueError(
                f"{type(self).__name__} needs batch fields {missing}; "
                "did you configure a spectral operator?"
            )


SIGN_FLIP_MODES = ("none", "graph", "batch")


def sign_flip_mode(value: bool | str | None) -> str:
    """Normalize the ``sign_flip`` option: ``true`` = ``graph``, ``false``/``null`` = ``none``."""
    if value is True:
        return "graph"
    if value is False or value is None:
        return "none"
    if value not in SIGN_FLIP_MODES:
        raise ValueError(f"sign_flip must be a bool or one of {SIGN_FLIP_MODES}, got {value!r}")
    return str(value)


def random_sign_flip(
    eigvecs: Tensor, batch: Tensor | None, num_graphs: int, mode: str = "graph"
) -> Tensor:
    """Flip the sign of every eigenvector at random (SAN paper, Sec. 4).

    ``graph``: an independent sign per graph and eigenvector index (paper).
    ``batch``: one sign per eigenvector index shared by the whole batch, as the public SAN
        code does on MOLHIV and PATTERN/CLUSTER (on ZINC it draws it but never applies it).
    """
    if mode == "none":
        return eigvecs
    rows = 1 if mode == "batch" or batch is None else num_graphs
    signs = torch.randint(0, 2, (rows, eigvecs.size(1)), device=eigvecs.device)
    signs = signs.to(eigvecs.dtype) * 2 - 1
    if rows == 1:
        return eigvecs * signs[0]
    return eigvecs * signs[batch]
