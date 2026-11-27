"""Tasks: prediction level, loss, metrics, and the metrics that drive training.

Two monitored quantities, as in SAN / benchmarking-gnns:

``monitor`` / ``mode``
    model selection: the checkpoint tested at the end (and early stopping, if any).
    SAN reports the test metric at the epoch of the best validation *metric*
    (MAE on ZINC, ROC-AUC on MOLHIV, weighted accuracy on PATTERN/CLUSTER).
``scheduler_monitor``
    what ReduceLROnPlateau watches. SAN steps the scheduler on the validation *loss*
    for every dataset (``mode='min'``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torchmetrics import Accuracy, MeanAbsoluteError, Metric, MetricCollection
from torchmetrics.classification import BinaryAUROC

from spebench.registry import register


class Task(ABC):
    level: ClassVar[str]  # "graph" or "node"
    monitor: ClassVar[str] = "val/loss"
    mode: ClassVar[str] = "min"
    scheduler_monitor: ClassVar[str] = "val/loss"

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
    """L1 loss and MAE, as in ZINC (SAN, GT, GraphGPS). Selection on val MAE = val loss."""

    level = "graph"

    def target(self, batch: Batch) -> Tensor:
        return batch.y.view(-1, self.out_dim).float()

    def loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.l1_loss(pred, target)

    def metrics(self, prefix: str) -> MetricCollection:
        return MetricCollection({"mae": MeanAbsoluteError()}, prefix=prefix)


@register("task", "graph_binary_classification")
class GraphBinaryClassification(Task):
    """One logit per graph, BCE loss, ROC-AUC (ogbg-molhiv).

    SAN applies a sigmoid in the model and uses ``BCELoss``; ``BCEWithLogits`` on the
    logit is the same loss, computed stably. ROC-AUC over the whole split equals the OGB
    evaluator for a single-task dataset.
    """

    level = "graph"
    monitor = "val/rocauc"
    mode = "max"

    def target(self, batch: Batch) -> Tensor:
        return batch.y.view(-1, 1).float()

    def loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(pred.view(-1, 1), target)

    def metrics(self, prefix: str) -> MetricCollection:
        return MetricCollection({"rocauc": BinaryAUROC()}, prefix=prefix)

    def metric_inputs(self, pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        return torch.sigmoid(pred.view(-1)), target.view(-1).long()


class _Classification(Task):
    monitor = "val/acc"
    mode = "max"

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
    """Plain cross-entropy and accuracy over all nodes, e.g. per-vertex mesh segmentation."""

    level = "node"


def sbm_class_weights(target: Tensor, num_classes: int) -> Tensor:
    """benchmarking-gnns / SAN SBM loss weights: w_c = (V - |c|) / V, 0 for absent classes."""
    counts = torch.bincount(target, minlength=num_classes).float()
    weight = (target.numel() - counts) / target.numel()
    return weight * (counts > 0).float()


def sbm_batch_accuracy(pred: Tensor, target: Tensor) -> Tensor:
    """``accuracy_SBM`` of benchmarking-gnns, for one batch (in [0, 1], not percent).

    Mean per-class recall over the classes that appear in the confusion matrix (in the
    targets or in the predictions); a predicted class with no target counts as recall 0.
    """
    labels = pred.argmax(dim=-1) if pred.dim() > 1 else pred
    classes = torch.unique(torch.cat((target, labels)))
    recall = torch.zeros(classes.numel(), device=pred.device)
    for i, c in enumerate(classes):
        mask = target == c
        if mask.any():
            recall[i] = (labels[mask] == c).float().mean()
    return recall.mean()


class SBMAccuracy(Metric):
    """Batch-averaged weighted accuracy, as SAN reports on PATTERN / CLUSTER.

    The reference computes ``accuracy_SBM`` per batch and averages over batches, so the
    value depends on the batch size; this metric does the same.
    """

    full_state_update = False

    def __init__(self) -> None:
        super().__init__()
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("batches", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, pred: Tensor, target: Tensor) -> None:
        self.total += sbm_batch_accuracy(pred, target)
        self.batches += 1

    def compute(self) -> Tensor:
        return self.total / self.batches.clamp(min=1)


@register("task", "sbm_node_classification")
class SBMNodeClassification(NodeClassification):
    """PATTERN / CLUSTER protocol (Dwivedi et al., used by SAN, GT, GraphGPS):
    class-weighted cross-entropy per batch and batch-averaged weighted accuracy."""

    def loss(self, pred: Tensor, target: Tensor) -> Tensor:
        return F.cross_entropy(pred, target, weight=sbm_class_weights(target, self.out_dim))

    def metrics(self, prefix: str) -> MetricCollection:
        return MetricCollection({"acc": SBMAccuracy()}, prefix=prefix)
