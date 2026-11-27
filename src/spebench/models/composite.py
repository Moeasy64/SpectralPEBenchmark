"""Generic "encoders + PE + backbone + readout + head" model.

Most spectral-PE graph Transformers fit this template; SAN is

    composite(backbone=san_transformer, pe=lpe_node, pe_combine=concat, readout=sum)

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
        pe_combine: ``concat`` (node embedding has d - k dims, SAN code and paper Sec. 3),
            ``add`` (PE projected to d and summed), ignored without a PE.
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

        node_dim = hidden_dim
        self.pe_proj: nn.Module = nn.Identity()
        if self.pe is not None:
            if pe_combine == "concat":
                node_dim = hidden_dim - self.pe.out_dim
                if node_dim <= 0:
                    raise ValueError(f"PE dim {self.pe.out_dim} >= hidden_dim {hidden_dim}")
            elif pe_combine == "add":
                if self.pe.out_dim != hidden_dim:
                    self.pe_proj = nn.Linear(self.pe.out_dim, hidden_dim)
            else:
                raise ValueError("pe_combine must be concat or add")

        self.node_encoder = build_node_encoder(info.node_input, node_dim)
        self.edge_encoder = EdgeEncoder(info.edge_input, hidden_dim)
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        self.backbone = registry.build("backbone", backbone, hidden_dim=hidden_dim)
        self.head = registry.build("head", head, in_dim=self.backbone.out_dim, out_dim=info.out_dim)

    def forward(self, batch: Batch) -> Tensor:
        h = self.node_encoder(batch.x)
        if self.pe is not None:
            pe = self.pe(batch)
            h = torch.cat((h, pe), dim=-1) if self.pe_combine == "concat" else h + self.pe_proj(pe)
        h = self.in_feat_dropout(h)

        edge_emb = self.edge_encoder(
            getattr(batch, "edge_attr", None), batch.edge_index.size(1), h.device
        )
        h = self.backbone(h, batch.edge_index, edge_emb, self.edge_encoder.fake(), batch.batch)
        if self.level == "graph":
            h = READOUTS[self.readout](h, batch.batch)
        return self.head(h)

    def components(self) -> dict[str, nn.Module | None]:
        return {name: getattr(self, name) for name in COMPONENTS}


def build_model(
    model_cfg: dict[str, Any], pe_cfg: dict[str, Any] | None, info: DatasetInfo, level: str
) -> nn.Module:
    return registry.build("model", model_cfg, info=info, pe_cfg=pe_cfg, level=level)
