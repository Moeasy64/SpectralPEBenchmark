"""Learned Positional Encoding over nodes (Kreuzer et al. 2021, SAN).

For node j the input is the sequence of m pairs (phi_i[j], lambda_i), i = 1..m.
Each pair is lifted to ``dim`` by a linear layer, a Transformer encoder (no positional
encoding of its own) attends over the m frequencies, padded frequencies (graphs with
fewer than m nodes) are masked, and a sum over frequencies gives the node PE.

Parameter names (``linear_A``, ``PE_Transformer``) and the sequence-first tensor layout
mirror ``nets/ZINC_graph_regression/SAN_NodeLPE.py`` so original weights map 1:1
(see ``spebench.checkpoints.converters.san_dgl``).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from spebench.pe.base import PEEncoder, random_sign_flip, sign_flip_mode
from spebench.registry import register


@register("pe", "lpe_node")
class NodeLPE(PEEncoder):
    """
    Args:
        k: number of eigenpairs m (must match the spectral operator's k).
        dim: LPE output size (``LPE_dim`` in SAN).
        layers, heads: LPE Transformer depth and heads (``LPE_layers``, ``LPE_n_heads``).
        ff_dim, dropout: feed-forward size and dropout of the LPE Transformer. SAN uses
            the PyTorch defaults (2048, 0.1), kept here for fidelity.
        sign_flip: random eigenvector sign flipping during training: ``false``/``none``,
            ``true``/``graph`` (per graph, SAN paper) or ``batch`` (one draw per batch, SAN
            code on MOLHIV and SBMs; the ZINC code never applies it).
    """

    def __init__(
        self,
        k: int,
        dim: int,
        layers: int = 2,
        heads: int = 4,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        sign_flip: bool | str = False,
    ) -> None:
        super().__init__(out_dim=dim)
        self.k = k
        self.sign_flip = sign_flip_mode(sign_flip)
        self.linear_A = nn.Linear(2, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff_dim, dropout=dropout
        )
        self.PE_Transformer = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )

    def forward(self, batch: Batch) -> Tensor:
        self.check_batch(batch)
        eigvecs, eigvals = batch.eigvecs, batch.eigvals  # [N, k] each
        if eigvecs.size(1) != self.k:
            raise ValueError(f"LPE built for k={self.k}, batch has k={eigvecs.size(1)}")
        if self.training and self.sign_flip != "none":
            eigvecs = random_sign_flip(
                eigvecs, getattr(batch, "batch", None), _num_graphs(batch), self.sign_flip
            )

        pad = torch.isnan(eigvecs)  # [N, k]  True = frequency absent for this graph
        return _learned_pe(self, torch.stack((eigvecs, eigvals), dim=-1), pad)


def _learned_pe(m: nn.Module, x: Tensor, pad: Tensor) -> Tensor:
    """Shared SAN LPE core. ``x`` [M, k, c] per-frequency inputs, ``pad`` [M, k] padded
    frequencies. Lift with ``linear_A``, Transformer over the k frequencies
    (sequence-first, as SAN), zero the padded positions, sum over frequencies -> [M, dim]."""
    if x.size(0) == 0:
        return x.new_zeros(0, m.linear_A.out_features)
    x = x.masked_fill(pad.unsqueeze(-1), 0.0)
    x = m.linear_A(x.transpose(0, 1))  # [k, M, dim]
    x = m.PE_Transformer(x, src_key_padding_mask=pad)
    x = x.masked_fill(pad.transpose(0, 1).unsqueeze(-1), 0.0)
    return x.sum(dim=0)


@register("pe", "lpe_edge")
class EdgeLPE(PEEncoder):
    """SAN edge-wise Learned Positional Encoding (``nets/*/SAN_EdgeLPE.py``).

    For the pair j -> i the input is the sequence of m triples
    (|phi_k[j] - phi_k[i]|, phi_k[j] * phi_k[i], lambda_k), k = 1..m: the "diffusion
    distance" and "Green function" terms of the paper. They are computed for every pair
    the backbone attends over: real edges and, with ``full_graph``, all fake pairs.
    The output is concatenated to the edge embedding (which shrinks by ``dim``).

    Both features are invariant to the sign of each eigenvector, so sign flipping has no
    effect; ``sign_flip`` is accepted so that the fidelity presets apply unchanged.

    Memory: the LPE Transformer runs on (pairs x m) tokens with a ``ff_dim``-wide
    feed-forward, i.e. O(sum_g n_g^2 * m * ff_dim) activations per layer, much more
    than the node LPE. This matches the original, which also encodes every pair.

    Args: as ``lpe_node``.
    """

    level = "edge"

    def __init__(
        self,
        k: int,
        dim: int,
        layers: int = 2,
        heads: int = 4,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        sign_flip: bool | str = False,
    ) -> None:
        super().__init__(out_dim=dim)
        self.k = k
        self.sign_flip = sign_flip_mode(sign_flip)  # no effect: features are sign invariant
        self.linear_A = nn.Linear(3, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ff_dim, dropout=dropout
        )
        self.PE_Transformer = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )

    def forward(self, batch: Batch, src: Tensor, dst: Tensor) -> Tensor:
        self.check_batch(batch)
        eigvecs, eigvals = batch.eigvecs, batch.eigvals  # [N, k] each
        if eigvecs.size(1) != self.k:
            raise ValueError(f"LPE built for k={self.k}, batch has k={eigvecs.size(1)}")
        a, b = eigvecs[src], eigvecs[dst]  # [P, k]; same graph, so same padding
        pad = torch.isnan(a)
        x = torch.stack(((a - b).abs(), a * b, eigvals[src]), dim=-1)  # [P, k, 3]
        return _learned_pe(self, x, pad)


@register("pe", "lappe")
class LapPE(PEEncoder):
    """Linear projection of the first k eigenvectors (Dwivedi & Bresson 2021, GraphGPS LapPE).

    Included as the simplest baseline next to the LPE.
    """

    def __init__(self, k: int, dim: int, sign_flip: bool | str = True) -> None:
        super().__init__(out_dim=dim)
        self.k = k
        self.sign_flip = sign_flip_mode(sign_flip)
        self.linear = nn.Linear(k, dim)

    def forward(self, batch: Batch) -> Tensor:
        self.check_batch(batch)
        eigvecs = batch.eigvecs
        if self.training and self.sign_flip != "none":
            eigvecs = random_sign_flip(
                eigvecs, getattr(batch, "batch", None), _num_graphs(batch), self.sign_flip
            )
        return self.linear(torch.nan_to_num(eigvecs, nan=0.0))


def _num_graphs(batch: Batch) -> int:
    return int(getattr(batch, "num_graphs", 1) or 1)
