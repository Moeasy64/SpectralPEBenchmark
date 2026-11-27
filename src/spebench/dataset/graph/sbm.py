"""PATTERN and CLUSTER: SBM node classification of the benchmarking-gnns suite (Dwivedi
et al. 2020), as used by SAN, GT and GraphGPS. Loaded from PyG's ``GNNBenchmarkDataset``.

PATTERN: 10k / 2k / 2k graphs, 44-188 nodes, 2 classes (is the node part of the planted
    pattern?), node features one of 3 random types.
CLUSTER: 10k / 1k / 1k graphs, 40-190 nodes, 6 classes (cluster id), node features give
    the cluster of one node per cluster (7 types: 0 = unlabelled).

No edge features: as in SAN, real edges use edge type 1 and the fake edges of the full
graph type 0. Evaluated with class-weighted loss and accuracy (``sbm_node_classification``).
"""

from __future__ import annotations

from pathlib import Path

from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register

_SPECS = {"PATTERN": (3, 2), "CLUSTER": (7, 6)}  # node types, classes


class _AsCategorical:
    """PyG stores x as a one-hot float matrix; expose it as categorical ids [N]."""

    def __init__(self, ds) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        data = self.ds[idx]
        data.x = data.x.argmax(dim=-1) if data.x.dim() > 1 else data.x.long()
        data.y = data.y.view(-1).long()
        return data


def build_sbm(root: str, name: str) -> DatasetBundle:
    from torch_geometric.datasets import GNNBenchmarkDataset

    name = name.upper()
    if name not in _SPECS:
        raise ValueError(f"SBM dataset must be one of {list(_SPECS)}")
    path = Path(root) / name.lower()
    splits = {
        s: _AsCategorical(GNNBenchmarkDataset(str(path), name, split=s))
        for s in ("train", "val", "test")
    }
    node_types, classes = _SPECS[name]
    info = DatasetInfo(
        id=f"sbm_{name.lower()}",
        domain="graph",
        task="sbm_node_classification",
        out_dim=classes,
        node_input=InputSpec("categorical", num_types=node_types),
        edge_input=None,
    )
    return DatasetBundle(splits["train"], splits["val"], splits["test"], info)


@register("dataset", "pattern")
def build_pattern(root: str) -> DatasetBundle:
    return build_sbm(root, "PATTERN")


@register("dataset", "cluster")
def build_cluster(root: str) -> DatasetBundle:
    return build_sbm(root, "CLUSTER")
