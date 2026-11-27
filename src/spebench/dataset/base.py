"""Dataset contract shared by graph and mesh datasets.

A dataset builder is a registered callable returning a ``DatasetBundle``: three
indexable splits of PyG ``Data`` objects plus a ``DatasetInfo`` that tells the model
factory how to size its input encoders and output head. Models never import datasets;
they only read ``DatasetInfo``.

Fields every sample must provide:
    graph:  x, edge_index, y            (edge_attr optional)
    mesh:   pos [N, 3], face [3, F], edge_index (mesh edges), y   (x optional)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from torch_geometric.data import Data

Domain = Literal["graph", "mesh"]


@dataclass
class InputSpec:
    """How a node or edge input is represented.

    ``categorical``: integer ids in ``[0, num_types)`` -> embedding table.
    ``multi_categorical``: ``[*, C]`` integer columns, column c in ``[0, num_types[c])``
        -> one table per column, embeddings summed (OGB AtomEncoder / BondEncoder).
    ``continuous``: float features of size ``dim`` -> linear projection.
    """

    kind: Literal["categorical", "multi_categorical", "continuous"]
    num_types: int | list[int] | None = None
    dim: int | None = None


@dataclass
class DatasetInfo:
    id: str
    domain: Domain
    task: str  # registry name of the task, e.g. "graph_regression"
    out_dim: int
    node_input: InputSpec
    edge_input: InputSpec | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetBundle:
    train: Sequence[Data]
    val: Sequence[Data]
    test: Sequence[Data]
    info: DatasetInfo

    def split(self, name: str) -> Sequence[Data]:
        return {"train": self.train, "val": self.val, "test": self.test}[name]
