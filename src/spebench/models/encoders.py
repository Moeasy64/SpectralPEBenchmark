"""Input encoders for node and edge features, chosen from the dataset's ``InputSpec``."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from spebench.dataset.base import InputSpec


class CategoricalEncoder(nn.Module):
    def __init__(self, num_types: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_types, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x.view(-1).long())


class MultiCategoricalEncoder(nn.Module):
    """Sum of one embedding per integer column, as OGB's AtomEncoder / BondEncoder
    (same Xavier-uniform initialization)."""

    def __init__(self, num_types: list[int], dim: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, dim) for n in num_types)
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, x: Tensor) -> Tensor:
        x = x.long().reshape(-1, len(self.embeddings))  # explicit width: works for 0 rows
        out = self.embeddings[0](x[:, 0])
        for c in range(1, x.size(1)):
            out = out + self.embeddings[c](x[:, c])
        return out


class ContinuousEncoder(nn.Module):
    def __init__(self, in_dim: int, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x.float().view(x.size(0), -1))


class EdgeEncoder(nn.Module):
    """Embeds real edges and provides the embedding used for "fake" (non-)edges.

    Categorical edge types follow SAN: type 0 is the fake-edge type, real edges use
    their own type ids. Datasets without edge features get two learned vectors
    (0 = fake, 1 = real). Multi-categorical (OGB) and continuous edge features get a
    separate learned fake vector (SAN MOLHIV: ``embedding_e_fake = nn.Embedding(1, d)``).
    """

    def __init__(self, spec: InputSpec | None, dim: int) -> None:
        super().__init__()
        self.spec = spec
        if spec is None:
            self.embedding = nn.Embedding(2, dim)
        elif spec.kind == "categorical":
            assert isinstance(spec.num_types, int)
            self.embedding = nn.Embedding(spec.num_types, dim)
        elif spec.kind == "multi_categorical":
            assert isinstance(spec.num_types, list)
            self.multi = MultiCategoricalEncoder(spec.num_types, dim)
            self.fake_embedding = nn.Parameter(torch.randn(dim))  # nn.Embedding init
        else:
            assert spec.dim is not None
            self.linear = nn.Linear(spec.dim, dim)
            self.fake_embedding = nn.Parameter(torch.zeros(dim))

    def forward(self, edge_attr: Tensor | None, num_edges: int, device: torch.device) -> Tensor:
        if self.spec is None:
            return self.embedding(torch.ones(num_edges, dtype=torch.long, device=device))
        if self.spec.kind == "categorical":
            assert edge_attr is not None
            return self.embedding(edge_attr.view(-1).long())
        assert edge_attr is not None
        if self.spec.kind == "multi_categorical":
            return self.multi(edge_attr)
        return self.linear(edge_attr.float().reshape(num_edges, self.linear.in_features))

    def fake(self) -> Tensor:
        if self.spec is None or self.spec.kind == "categorical":
            return self.embedding.weight[0]
        return self.fake_embedding


def build_node_encoder(spec: InputSpec, dim: int) -> nn.Module:
    if spec.kind == "categorical":
        assert isinstance(spec.num_types, int)
        return CategoricalEncoder(spec.num_types, dim)
    if spec.kind == "multi_categorical":
        assert isinstance(spec.num_types, list)
        return MultiCategoricalEncoder(spec.num_types, dim)
    assert spec.dim is not None
    return ContinuousEncoder(spec.dim, dim)
