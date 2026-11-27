"""Generic "encoders + PE + backbone + readout + head" model.

Most spectral-PE graph Transformers fit this template; SAN is

    composite(backbone=san_transformer, pe=lpe_node, pe_combine=concat, readout=sum)

The PE's ``level`` decides where it goes: a node PE (``lpe_node``) is combined with the
node embedding; an edge PE (``lpe_edge``) is computed for every pair the backbone
attends over (real edges, plus all fake pairs when ``backbone.full_graph``) and combined
with the edge embeddings, as in SAN_EdgeLPE.

The five children (``node_encoder``, ``edge_encoder``, ``pe``, ``backbone``, ``head``)
are the units saved and loaded by ``spebench.checkpoints``, so a pretrained PE can be
dropped onto a different backbone or dataset.

Models that do not fit the template register their own ``model`` entry with the same
constructor signature ``(info, pe_cfg, level, **cfg)``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from spebench import registry
from spebench.dataset.base import DatasetInfo
from spebench.models.encoders import EdgeEncoder, build_node_encoder
from spebench.models.full_graph import full_graph_pairs

READOUTS = {"sum": global_add_pool, "mean": global_mean_pool, "max": global_max_pool}
COMPONENTS = ("node_encoder", "edge_encoder", "pe", "backbone", "head")


@registry.register("model", "composite")
class CompositeModel(nn.Module):
    """
    Args:
        info: dataset description (input specs, output size).
        pe_cfg: PE config (``None`` or ``name: none`` disables the PE).
        level: ``graph`` (pool then head) or ``node`` (head on every node).
        hidden_dim: model width d.
        pe_combine: ``concat`` (the node, or for an edge PE the edge, embedding has
            d - pe.dim dims: SAN code and paper Sec. 3), ``add`` (PE projected to d and
            summed), ignored without a PE.
        in_feat_dropout: dropout after combining node embedding and PE.
        readout: graph pooling for ``level=graph``.
        backbone, head: registry configs; ``hidden_dim`` is injected into the backbone.
    """

    def __init__(
        self,
        info: DatasetInfo,
        pe_cfg: dict[str, Any] | None,
        level: str,
        hidden_dim: int,
        backbone: dict[str, Any],
        head: dict[str, Any],
        pe_combine: str = "concat",
        in_feat_dropout: float = 0.0,
        readout: str = "sum",
    ) -> None:
        super().__init__()
        if level not in ("graph", "node"):
            raise ValueError("level must be graph or node")
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {list(READOUTS)}")
        self.level = level
        self.readout = readout
        self.pe_combine = pe_combine

        self.pe = None
        if pe_cfg is not None and pe_cfg.get("name", "none") != "none":
            self.pe = registry.build("pe", pe_cfg)

        self.pe_level = getattr(self.pe, "level", "node") if self.pe is not None else None
        if self.pe_level not in (None, "node", "edge"):
            raise ValueError(f"Unknown PE level {self.pe_level!r}")
        node_dim = edge_dim = hidden_dim
        self.pe_proj: nn.Module = nn.Identity()
        if self.pe is not None:
            if pe_combine == "concat":
                if self.pe.out_dim >= hidden_dim:
                    raise ValueError(f"PE dim {self.pe.out_dim} >= hidden_dim {hidden_dim}")
                if self.pe_level == "node":
                    node_dim = hidden_dim - self.pe.out_dim
                else:
                    edge_dim = hidden_dim - self.pe.out_dim
            elif pe_combine == "add":
                if self.pe.out_dim != hidden_dim:
                    self.pe_proj = nn.Linear(self.pe.out_dim, hidden_dim)
            else:
                raise ValueError("pe_combine must be concat or add")

        self.node_encoder = build_node_encoder(info.node_input, node_dim)
        self.edge_encoder = EdgeEncoder(info.edge_input, edge_dim)
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        self.backbone = registry.build("backbone", backbone, hidden_dim=hidden_dim)
        self.head = registry.build("head", head, in_dim=self.backbone.out_dim, out_dim=info.out_dim)

    def _combine(self, emb: Tensor, pe: Tensor) -> Tensor:
        return torch.cat((emb, pe), dim=-1) if self.pe_combine == "concat" else emb + self.pe_proj(pe)

    def forward(self, batch: Batch) -> Tensor:
        h = self.node_encoder(batch.x)
        if self.pe_level == "node":
            h = self._combine(h, self.pe(batch))
        h = self.in_feat_dropout(h)

        edge_index = batch.edge_index
        edge_emb = self.edge_encoder(getattr(batch, "edge_attr", None), edge_index.size(1), h.device)
        fake_emb = self.edge_encoder.fake()
        fake_pairs = None
        if self.pe_level == "edge":
            edge_emb = self._combine(edge_emb, self.pe(batch, edge_index[0], edge_index[1]))
            if getattr(self.backbone, "full_graph", False):
                fake_pairs = full_graph_pairs(batch.batch, int(batch.num_graphs), exclude=edge_index)
                pe_fake = self.pe(batch, *fake_pairs)
                fake_emb = self._combine(fake_emb.expand(pe_fake.size(0), -1), pe_fake)
        h = self.backbone(h, edge_index, edge_emb, fake_emb, batch.batch, fake_pairs=fake_pairs)
        if self.level == "graph":
            h = READOUTS[self.readout](h, batch.batch)
        return self.head(h)

    def components(self) -> dict[str, nn.Module | None]:
        return {name: getattr(self, name) for name in COMPONENTS}


def build_model(
    model_cfg: dict[str, Any], pe_cfg: dict[str, Any] | None, info: DatasetInfo, level: str
) -> nn.Module:
    return registry.build("model", model_cfg, info=info, pe_cfg=pe_cfg, level=level)
