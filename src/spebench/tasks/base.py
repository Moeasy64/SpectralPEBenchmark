"""Tasks: prediction level, loss, metrics, and the metric used for model selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torchmetrics import Accuracy, MeanAbsoluteError, MetricCollection

from spebench.registry import register


class Task(ABC):
    level: ClassVar[str]  # "graph" or "node"
    monitor: ClassVar[str] = "val/loss"
    mode: ClassVar[str] = "min"

    def __init__(self, out_dim: int) -> None:
        self.out_dim = out_dim

    def target(self, batch: Batch) -> Tensor:
        return batch.y

    @abstractmethod
    def loss(self, pred: Tensor, target: Tensor) -> Tensor: ...

    @abstractmethod
    def metrics(self, prefix: str) -> MetricCollection: ...

    def metric_inputs(self, pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        return pred, target


@register("task", "graph_regression")
class GraphRegression(Task):
    """L1 loss and MAE, as in ZINC (SAN, GT, GraphGPS)."""

    level = "graph"

    def target(self, batch: Batch) -> Tensor:
        return batch.y.view(-1, self.out_dim).float()

    def loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.l1_loss(pred, target)

    def metrics(self, prefix: str) -> MetricCollection:
        return MetricCollection({"mae": MeanAbsoluteError()}, prefix=prefix)


class _Classification(Task):
    def target(self, batch: Batch) -> Tensor:
        return batch.y.view(-1).long()

    def loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.cross_entropy(pred, target)

    def metrics(self, prefix: str) -> MetricCollection:
        return MetricCollection(
            {"acc": Accuracy(task="multiclass", num_classes=self.out_dim)}, prefix=prefix
        )


@register("task", "graph_classification")
class GraphClassification(_Classification):
    """E.g. mesh/shape classification (SHREC'11, ModelNet)."""

    level = "graph"


@register("task", "node_classification")
class NodeClassification(_Classification):
    """E.g. PATTERN/CLUSTER, or per-vertex mesh segmentation."""

    level = "node"
