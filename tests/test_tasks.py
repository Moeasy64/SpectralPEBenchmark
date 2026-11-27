"""Losses and metrics against the reference implementations they reproduce."""

import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn

from spebench.tasks.base import (
    GraphBinaryClassification,
    SBMAccuracy,
    SBMNodeClassification,
    sbm_batch_accuracy,
)


def accuracy_sbm_reference(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """benchmarking-gnns train/metrics.py::accuracy_SBM, verbatim apart from the /100."""
    S = targets.cpu().numpy()
    C = np.argmax(torch.nn.Softmax(dim=1)(scores).cpu().detach().numpy(), axis=1)
    CM = confusion_matrix(S, C).astype(np.float32)
    nb_classes = CM.shape[0]
    targets = targets.cpu().detach().numpy()
    pr_classes = np.zeros(nb_classes)
    for r in range(nb_classes):
        cluster = np.where(targets == r)[0]
        if cluster.shape[0] != 0:
            pr_classes[r] = CM[r, r] / float(cluster.shape[0])
        else:
            pr_classes[r] = 0.0
    return float(np.sum(pr_classes) / float(nb_classes))


def sbm_loss_reference(pred: torch.Tensor, label: torch.Tensor, n_classes: int) -> torch.Tensor:
    """SAN nets/SBMs_node_classification/SAN_NodeLPE.py::loss."""
    V = label.size(0)
    label_count = torch.bincount(label)
    label_count = label_count[label_count.nonzero()].squeeze()
    cluster_sizes = torch.zeros(n_classes).long()
    cluster_sizes[torch.unique(label)] = label_count
    weight = (V - cluster_sizes).float() / V
    weight *= (cluster_sizes > 0).float()
    return nn.CrossEntropyLoss(weight=weight)(pred, label)


@pytest.mark.parametrize("n_classes", [2, 6])
def test_sbm_accuracy_and_loss_match_reference(n_classes):
    g = torch.Generator().manual_seed(n_classes)
    for _ in range(20):
        n = int(torch.randint(5, 60, (1,), generator=g))
        # restrict targets to a subset of classes sometimes, to hit the edge cases
        hi = int(torch.randint(1, n_classes + 1, (1,), generator=g))
        target = torch.randint(0, hi, (n,), generator=g)
        pred = torch.randn(n, n_classes, generator=g)
        assert float(sbm_batch_accuracy(pred, target)) == pytest.approx(
            accuracy_sbm_reference(pred, target), abs=1e-6
        )
        if hi > 1:  # the reference squeeze() breaks on a single present class
            task = SBMNodeClassification(out_dim=n_classes)
            torch.testing.assert_close(task.loss(pred, target), sbm_loss_reference(pred, target, n_classes))


def test_sbm_metric_averages_batches():
    m = SBMAccuracy()
    batches = [(torch.randn(10, 2), torch.randint(0, 2, (10,))) for _ in range(4)]
    for p, t in batches:
        m.update(p, t)
    expected = np.mean([accuracy_sbm_reference(p, t) for p, t in batches])
    assert float(m.compute()) == pytest.approx(expected, abs=1e-6)


def test_binary_task_matches_san_loss_and_ogb_auc():
    task = GraphBinaryClassification(out_dim=1)
    logits = torch.randn(50, 1)
    y = (torch.rand(50, 1) > 0.7).float()
    torch.testing.assert_close(task.loss(logits, y), nn.BCELoss()(torch.sigmoid(logits), y))
    metrics = task.metrics("val/")
    metrics.update(*task.metric_inputs(logits, y))
    # ogb Evaluator("ogbg-molhiv") = sklearn roc_auc_score for the single task
    expected = roc_auc_score(y.numpy().ravel(), torch.sigmoid(logits).numpy().ravel())
    assert float(metrics.compute()["val/rocauc"]) == pytest.approx(expected, abs=1e-6)
    assert task.monitor == "val/rocauc" and task.mode == "max"
    assert task.scheduler_monitor == "val/loss"
