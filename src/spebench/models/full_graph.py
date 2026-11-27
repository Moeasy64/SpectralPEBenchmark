"""Fake-edge pairs of the full (complete) graph, shared by the model and the backbones."""

from __future__ import annotations

import torch
from torch import Tensor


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
