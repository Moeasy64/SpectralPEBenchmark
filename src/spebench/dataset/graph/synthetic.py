"""Tiny random-graph dataset for smoke tests (no download), one per task type.

``target``:
    ``regression``  edges / nodes per graph (a structural quantity a PE can help with)
    ``binary``      is the graph denser than average? (graph_binary_classification)
    ``node``        is the node's degree above the graph's mean? (sbm_node_classification)
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register

TASKS = {  # target -> (task, out_dim)
    "regression": ("graph_regression", 1),
    "binary": ("graph_binary_classification", 1),
    "node": ("sbm_node_classification", 2),
}


@register("dataset", "synthetic")
def build_synthetic(
    num_graphs: int = 64,
    min_nodes: int = 4,
    max_nodes: int = 16,
    seed: int = 0,
    target: str = "regression",
) -> DatasetBundle:
    if target not in TASKS:
        raise ValueError(f"target must be one of {list(TASKS)}")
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
    if target == "binary":
        median = torch.cat([d.y.view(-1) for d in graphs]).median()
        for d in graphs:
            d.y = (d.y > median).float()
    elif target == "node":
        for d in graphs:
            deg = torch.bincount(d.edge_index[0], minlength=d.num_nodes).float()
            d.y = (deg > deg.mean()).long()
    a, b = int(0.75 * num_graphs), int(0.875 * num_graphs)
    info = DatasetInfo(
        id=f"synthetic_{num_graphs}_{min_nodes}_{max_nodes}_{seed}"
        + ("" if target == "regression" else f"_{target}"),
        domain="graph",
        task=TASKS[target][0],
        out_dim=TASKS[target][1],
        node_input=InputSpec("categorical", num_types=4),
        edge_input=InputSpec("categorical", num_types=3),
    )
    return DatasetBundle(graphs[:a], graphs[a:b], graphs[b:], info)
