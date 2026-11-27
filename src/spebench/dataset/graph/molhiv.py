"""ogbg-molhiv: HIV inhibition, binary graph classification, ROC-AUC (OGB, Hu et al. 2020).

41,127 molecules with the official scaffold split (32,901 / 4,113 / 4,113), 2-222 atoms,
3.5% positives. Node features: 9 categorical atom columns; edge features: 3 categorical
bond columns (OGB AtomEncoder / BondEncoder dimensions). Requires the ``ogb`` extra.
"""

from __future__ import annotations

from pathlib import Path

import torch

from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register


class _Split:
    """Index view of the OGB dataset with SAN-style dtypes (x/edge_attr long, y [1, 1] float)."""

    def __init__(self, ds, idx: torch.Tensor) -> None:
        self.ds, self.idx = ds, idx

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        data = self.ds[int(self.idx[i])]
        data.x = data.x.long()
        data.edge_attr = data.edge_attr.long()
        data.y = data.y.view(1, 1).float()
        return data


def _load(root: Path):
    from ogb.graphproppred import PygGraphPropPredDataset
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    # ogb 1.3.6 calls torch.load without weights_only; since PyTorch 2.6 that rejects
    # PyG's Data classes. Allow-list exactly those instead of disabling safe loading.
    with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        return PygGraphPropPredDataset("ogbg-molhiv", root=str(root))


@register("dataset", "molhiv")
def build_molhiv(root: str) -> DatasetBundle:
    try:
        from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
    except ImportError as e:  # pragma: no cover
        raise ImportError("ogbg-molhiv needs the ogb package: uv pip install -e '.[ogb]'") from e

    ds = _load(Path(root) / "molhiv")
    idx = ds.get_idx_split()
    info = DatasetInfo(
        id="ogbg_molhiv",
        domain="graph",
        task="graph_binary_classification",
        out_dim=1,
        node_input=InputSpec("multi_categorical", num_types=list(get_atom_feature_dims())),
        edge_input=InputSpec("multi_categorical", num_types=list(get_bond_feature_dims())),
    )
    return DatasetBundle(
        _Split(ds, idx["train"]), _Split(ds, idx["valid"]), _Split(ds, idx["test"]), info
    )
