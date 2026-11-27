"""SAN graph Transformer backbone (Kreuzer et al. 2021), ported from DGL to dense PyTorch.

Reference: ``layers/graph_transformer_layer.py`` in github.com/DevinKreuzer/SAN.

Attention is over the *full* graph (every ordered pair i != j), with separate
query/key/edge projections for real edges (Q, K, E) and for fake edges (Q_2, K_2, E_2):

    s_ij      = sum_d  K[j]_d * Q[i]_d * E_ij,d / sqrt(d)          (per head)
    w_ij      = exp(clamp(s_ij, -5, 5)) * (1 / (1+gamma)  if (j->i) is a real edge
                                            gamma/(1+gamma) otherwise)
    h_i       = sum_j w_ij V[j] / (sum_j w_ij + 1e-6)

gamma -> 0 recovers sparse attention on real edges only. The node update is
O_h -> residual -> norm -> FFN(2x) -> residual -> norm; edge features are *not*
updated between layers (``return h, e`` in the reference).

Implementation note: the reference uses DGL message passing on an explicit complete
graph. Two equivalent implementations are available (``attention``):

``sparse`` (default)
    attention over the list of node pairs of each graph, like the DGL complete graph:
    real edges carry their own edge embedding, every other ordered pair i != j of the
    same graph is a fake edge. Memory O(sum_g n_g^2 * hidden).
``dense``
    each batch padded to [B, n_max, n_max]. Memory O(B * n_max^2 * hidden): with
    unequal graph sizes (ogbg-molhiv: 2-222 atoms) the padding dominates and a batch of
    64 needs > 20 GB, where ``sparse`` needs a few hundred MB.

Both are quadratic per graph; large meshes need a different attention (see TODO.md).

Parameter names mirror the reference so original weights map 1:1.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import to_dense_adj, to_dense_batch

from spebench.registry import register

ATTENTION = ("sparse", "dense")


def full_graph_pairs(
    batch: Tensor, num_graphs: int, exclude: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """All ordered pairs (src -> dst), src != dst, of nodes in the same graph.

    ``batch`` must be sorted (PyG batches are). Pairs listed in ``exclude`` ([2, E],
    rows src / dst, e.g. the real edges) are left out; this uses direct indexing, O(P)
    memory (``torch.isin`` on MPS compares all P x E pairs). Returns ``(src, dst)``.
    """
    dev = batch.device
    counts = torch.bincount(batch, minlength=num_graphs)
    ptr = torch.cumsum(counts, 0) - counts                 # first node of each graph
    per_dst = counts[batch]                                # pairs ending at each node
    block = torch.cumsum(per_dst, 0) - per_dst             # first pair of each dst
    total = int(per_dst.sum())
    dst = torch.repeat_interleave(torch.arange(batch.numel(), device=dev), per_dst, output_size=total)
    pos = torch.arange(total, device=dev) - torch.repeat_interleave(block, per_dst, output_size=total)
    src = ptr[batch[dst]] + pos
    keep = src != dst
    if exclude is not None and exclude.numel():
        e_src, e_dst = exclude
        keep[block[e_dst] + e_src - ptr[batch[e_src]]] = False
    return src[keep], dst[keep]


class MultiHeadAttentionLayer(nn.Module):
    def __init__(
        self, gamma: float, in_dim: int, out_dim: int, num_heads: int, full_graph: bool, use_bias: bool
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.gamma = gamma
        self.full_graph = full_graph
        hd = out_dim * num_heads
        self.Q = nn.Linear(in_dim, hd, bias=use_bias)
        self.K = nn.Linear(in_dim, hd, bias=use_bias)
        self.E = nn.Linear(in_dim, hd, bias=use_bias)
        if full_graph:
            self.Q_2 = nn.Linear(in_dim, hd, bias=use_bias)
            self.K_2 = nn.Linear(in_dim, hd, bias=use_bias)
            self.E_2 = nn.Linear(in_dim, hd, bias=use_bias)
        self.V = nn.Linear(in_dim, hd, bias=use_bias)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(*x.shape[:-1], self.num_heads, self.out_dim)

    def forward(self, h: Tensor, e: Tensor, real: Tensor, node_mask: Tensor) -> Tensor:
        """
        Args:
            h:         [B, n, D]     dense node features
            e:         [B, n, n, D]  edge features indexed [b, dst, src] (fake edges filled)
            real:      [B, n, n]     True where src -> dst is a real edge
            node_mask: [B, n]        True for real (non-padding) nodes
        Returns:
            [B, n, H * out_dim]
        """
        n = h.size(1)
        scale = math.sqrt(self.out_dim)
        q, k, v = self._heads(self.Q(h)), self._heads(self.K(h)), self._heads(self.V(h))
        s_real = torch.einsum("bihd,bjhd,bijhd->bijh", q, k, self._heads(self.E(e))) / scale

        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)  # [B, i, j]
        real = real & pair_mask
        w = torch.exp(s_real.clamp(-5, 5)) * real.unsqueeze(-1)
        if self.full_graph:
            q2, k2 = self._heads(self.Q_2(h)), self._heads(self.K_2(h))
            s_fake = torch.einsum("bihd,bjhd,bijhd->bijh", q2, k2, self._heads(self.E_2(e))) / scale
            eye = torch.eye(n, dtype=torch.bool, device=h.device).unsqueeze(0)
            fake = pair_mask & ~real & ~eye  # complete graph without self-loops
            g = self.gamma
            w = w / (g + 1) + (g * torch.exp(s_fake.clamp(-5, 5)) / (g + 1)) * fake.unsqueeze(-1)

        wv = torch.einsum("bijh,bjhd->bihd", w, v)
        z = w.sum(dim=2).unsqueeze(-1)  # [B, i, H, 1]
        out = wv / (z + 1e-6)
        return out.reshape(*out.shape[:2], -1)

    def forward_sparse(
        self,
        h: Tensor,
        edge_index: Tensor,
        e: Tensor,
        e_fake: Tensor,
        fake_src: Tensor | None,
        fake_dst: Tensor | None,
    ) -> Tensor:
        """Same attention on explicit pair lists (the DGL computation).

        Args:
            h:          [N, D]  node features
            edge_index: [2, E]  real edges (src, dst)
            e:          [E, D]  real edge embeddings
            e_fake:     [D]     fake edge embedding (shared by all fake pairs)
            fake_src, fake_dst: [P] fake pairs (ordered pairs i != j of the same graph
                that are not real edges); ``None`` when ``full_graph`` is off.
        Returns:
            [N, H * out_dim]
        """
        scale = math.sqrt(self.out_dim)
        q, k, v = self._heads(self.Q(h)), self._heads(self.K(h)), self._heads(self.V(h))
        src, dst = edge_index
        s = (k[src] * q[dst] * self._heads(self.E(e))).sum(-1) / scale     # [E, H]
        w = torch.exp(s.clamp(-5, 5))
        if self.full_graph:
            w = w / (self.gamma + 1)
        wv = torch.zeros_like(v).index_add_(0, dst, w.unsqueeze(-1) * v[src])
        z = torch.zeros(h.size(0), self.num_heads, device=h.device, dtype=h.dtype)
        z = z.index_add_(0, dst, w)
        if self.full_graph and fake_src is not None and fake_src.numel():
            q2, k2 = self._heads(self.Q_2(h)), self._heads(self.K_2(h))
            e2 = self._heads(self.E_2(e_fake))                              # [H, d]
            s2 = (k2[fake_src] * q2[fake_dst] * e2).sum(-1) / scale         # [P, H]
            w2 = self.gamma * torch.exp(s2.clamp(-5, 5)) / (self.gamma + 1)
            wv = wv.index_add_(0, fake_dst, w2.unsqueeze(-1) * v[fake_src])
            z = z.index_add_(0, fake_dst, w2)
        out = wv / (z.unsqueeze(-1) + 1e-6)
        return out.reshape(h.size(0), -1)


class GraphTransformerLayer(nn.Module):
    def __init__(
        self,
        gamma: float,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        full_graph: bool,
        dropout: float = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = True,
        residual: bool = True,
        use_bias: bool = False,
    ) -> None:
        super().__init__()
        if out_dim % num_heads:
            raise ValueError(f"out_dim {out_dim} not divisible by num_heads {num_heads}")
        self.out_channels = out_dim
        self.dropout = dropout
        self.residual = residual
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.attention = MultiHeadAttentionLayer(
            gamma, in_dim, out_dim // num_heads, num_heads, full_graph, use_bias
        )
        self.O_h = nn.Linear(out_dim, out_dim)
        if layer_norm:
            self.layer_norm1_h = nn.LayerNorm(out_dim)
            self.layer_norm2_h = nn.LayerNorm(out_dim)
        if batch_norm:
            self.batch_norm1_h = nn.BatchNorm1d(out_dim)
            self.batch_norm2_h = nn.BatchNorm1d(out_dim)
        self.FFN_h_layer1 = nn.Linear(out_dim, out_dim * 2)
        self.FFN_h_layer2 = nn.Linear(out_dim * 2, out_dim)

    def _norm(self, h: Tensor, idx: int) -> Tensor:
        if self.layer_norm:
            h = getattr(self, f"layer_norm{idx}_h")(h)
        if self.batch_norm:
            h = getattr(self, f"batch_norm{idx}_h")(h)
        return h

    def forward(self, h: Tensor, batch: Tensor, ctx: dict[str, Tensor | None]) -> Tensor:
        """``h`` is [N, D]; ``ctx`` holds the per-batch structure built once by
        ``SANTransformer`` (dense masks or pair lists, depending on ``attention``)."""
        h_in1 = h
        if "node_mask" in ctx:  # dense
            node_mask = ctx["node_mask"]
            h_dense, _ = to_dense_batch(h, batch, max_num_nodes=node_mask.size(1))
            h = self.attention(h_dense, ctx["e"], ctx["real"], node_mask)[node_mask]
        else:
            h = self.attention.forward_sparse(
                h, ctx["edge_index"], ctx["e"], ctx["e_fake"], ctx["fake_src"], ctx["fake_dst"]
            )
        h = F.dropout(h, self.dropout, training=self.training)
        h = self.O_h(h)
        if self.residual:
            h = h_in1 + h
        h = self._norm(h, 1)

        h_in2 = h
        h = self.FFN_h_layer2(F.dropout(F.relu(self.FFN_h_layer1(h)), self.dropout, self.training))
        if self.residual:
            h = h_in2 + h
        return self._norm(h, 2)


@register("backbone", "san_transformer")
class SANTransformer(nn.Module):
    """Stack of SAN ``GraphTransformerLayer``s.

    Args mirror the ``net_params`` of the reference configs:
        hidden_dim (GT_hidden_dim), out_dim (GT_out_dim), layers (GT_layers),
        heads (GT_n_heads), gamma, full_graph, dropout, layer_norm, batch_norm,
        residual, use_bias.
    ``attention``: ``sparse`` (pair lists, default) or ``dense`` (padded batch); same
    parameters and same result, different memory profile (see module docstring).
    """

    def __init__(
        self,
        hidden_dim: int,
        out_dim: int | None = None,
        layers: int = 10,
        heads: int = 8,
        gamma: float = 1e-5,
        full_graph: bool = True,
        dropout: float = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = True,
        residual: bool = True,
        use_bias: bool = False,
        attention: str = "sparse",
    ) -> None:
        super().__init__()
        if attention not in ATTENTION:
            raise ValueError(f"attention must be one of {ATTENTION}")
        self.attention = attention
        self.full_graph = full_graph
        out_dim = out_dim or hidden_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        common = dict(
            num_heads=heads,
            full_graph=full_graph,
            dropout=dropout,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            residual=residual,
            use_bias=use_bias,
        )
        self.layers = nn.ModuleList(
            [GraphTransformerLayer(gamma, hidden_dim, hidden_dim, **common) for _ in range(layers - 1)]
        )
        self.layers.append(GraphTransformerLayer(gamma, hidden_dim, out_dim, **common))

    def forward(
        self,
        h: Tensor,
        edge_index: Tensor,
        edge_emb: Tensor,
        fake_edge_emb: Tensor,
        batch: Tensor,
    ) -> Tensor:
        ctx = (self._dense_ctx if self.attention == "dense" else self._sparse_ctx)(
            h, edge_index, edge_emb, fake_edge_emb, batch
        )
        for layer in self.layers:
            h = layer(h, batch, ctx)
        return h

    def _dense_ctx(self, h, edge_index, edge_emb, fake_edge_emb, batch):
        _, node_mask = to_dense_batch(h, batch)
        n = node_mask.size(1)
        # to_dense_adj is indexed [b, src, dst]; transpose to [b, dst, src] (= [b, i, j])
        real = to_dense_adj(edge_index, batch, max_num_nodes=n).transpose(1, 2) > 0
        e = to_dense_adj(edge_index, batch, edge_attr=edge_emb, max_num_nodes=n).transpose(1, 2)
        e = torch.where(real.unsqueeze(-1), e, fake_edge_emb.view(1, 1, 1, -1))
        return {"node_mask": node_mask, "real": real, "e": e}

    def _sparse_ctx(self, h, edge_index, edge_emb, fake_edge_emb, batch):
        fake_src = fake_dst = None
        if self.full_graph:
            num_graphs = int(batch.max()) + 1 if batch.numel() else 0
            fake_src, fake_dst = full_graph_pairs(batch, num_graphs, exclude=edge_index)
        return {
            "edge_index": edge_index, "e": edge_emb, "e_fake": fake_edge_emb,
            "fake_src": fake_src, "fake_dst": fake_dst,
        }
