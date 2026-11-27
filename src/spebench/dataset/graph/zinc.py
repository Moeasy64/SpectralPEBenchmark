"""ZINC molecular graph regression (constrained solubility), Dwivedi et al. benchmark.

``subset=True`` is the 12k-graph split (10k / 1k / 1k) used by SAN, GT and GraphGPS.
Node features: 28 atom types; edge features: bond type in {1, 2, 3}. Bond type 0 is
unused by real edges and is reserved by SAN for the "fake" edges of the full graph.
"""

from __future__ import annotations

from pathlib import Path

from torch_geometric.datasets import ZINC

from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register


class _FlattenZINC:
    """PyG ZINC stores x as [N, 1] and y as [1]; expose x as [N] (categorical ids)."""

    def __init__(self, ds: ZINC) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        data = self.ds[idx]
        data.x = data.x.view(-1).long()
        data.edge_attr = data.edge_attr.view(-1).long()
        data.y = data.y.view(1, 1).float()
        return data


@register("dataset", "zinc")
def build_zinc(root: str, subset: bool = True) -> DatasetBundle:
    root_path = Path(root) / ("zinc_subset" if subset else "zinc_full")
    splits = {s: _FlattenZINC(ZINC(str(root_path), subset=subset, split=s)) for s in ("train", "val", "test")}
    info = DatasetInfo(
        id="zinc_subset" if subset else "zinc_full",
        domain="graph",
        task="graph_regression",
        out_dim=1,
        node_input=InputSpec("categorical", num_types=28),
        edge_input=InputSpec("categorical", num_types=4),
    )
    return DatasetBundle(splits["train"], splits["val"], splits["test"], info)
