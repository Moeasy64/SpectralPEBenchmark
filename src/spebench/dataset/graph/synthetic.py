"""Tiny random-graph regression dataset for smoke tests (no download).

Target: number of edges / number of nodes (a structural quantity a PE can help with).
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register


@register("dataset", "synthetic")
def build_synthetic(
    num_graphs: int = 64, min_nodes: int = 4, max_nodes: int = 16, seed: int = 0
) -> DatasetBundle:
    g = torch.Generator().manual_seed(seed)
    graphs = []
    for _ in range(num_graphs):
        n = int(torch.randint(min_nodes, max_nodes + 1, (1,), generator=g))
        upper = torch.triu(torch.rand(n, n, generator=g) < 0.3, diagonal=1)
        ei = upper.nonzero().t()
        ei, ea = to_undirected(ei, torch.randint(1, 3, (ei.size(1),), generator=g), num_nodes=n)
        graphs.append(
            Data(
                x=torch.randint(0, 4, (n,), generator=g),
                edge_index=ei,
                edge_attr=ea,
                y=torch.tensor([[ei.size(1) / (2.0 * n)]]),
                num_nodes=n,
            )
        )
    a, b = int(0.75 * num_graphs), int(0.875 * num_graphs)
    info = DatasetInfo(
        id=f"synthetic_{num_graphs}_{min_nodes}_{max_nodes}_{seed}",
        domain="graph",
        task="graph_regression",
        out_dim=1,
        node_input=InputSpec("categorical", num_types=4),
        edge_input=InputSpec("categorical", num_types=3),
    )
    return DatasetBundle(graphs[:a], graphs[a:b], graphs[b:], info)
