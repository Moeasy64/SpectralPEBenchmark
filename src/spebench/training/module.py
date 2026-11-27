"""LightningModule wrapping any registered model with any task."""

from __future__ import annotations

from typing import Any

import lightning as L
import torch
from torch import nn
from torch_geometric.data import Batch

from spebench.tasks import Task


class BenchmarkModule(L.LightningModule):
    """
    Args:
        model: any ``nn.Module`` mapping a PyG batch to predictions.
        task: loss / metrics / target extraction.
        optim: ``lr``, ``weight_decay``, ``lr_reduce_factor``, ``lr_patience`` (Adam +
            ReduceLROnPlateau on ``task.scheduler_monitor``, the validation loss, as in
            SAN / benchmarking-gnns).
        meta: run metadata stored in the Lightning checkpoint hparams.
    """

    def __init__(
        self, model: nn.Module, task: Task, optim: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        self.model = model
        self.task = task
        self.optim = optim
        self.save_hyperparameters({"optim": optim, "meta": meta or {}})
        self.metrics_train = task.metrics("train/")
        self.metrics_val = task.metrics("val/")
        self.metrics_test = task.metrics("test/")

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.model(batch)

    def _step(self, batch: Batch, split: str) -> torch.Tensor:
        pred = self(batch)
        target = self.task.target(batch)
        loss = self.task.loss(pred, target)
        bs = int(batch.num_graphs)
        self.log(f"{split}/loss", loss, on_step=False, on_epoch=True, batch_size=bs,
                 prog_bar=split != "train")
        metrics = getattr(self, f"metrics_{split}")
        metrics.update(*self.task.metric_inputs(pred.detach(), target))
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=bs, prog_bar=split == "val")
        return loss

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        # All parameters are registered, including frozen ones: they get no gradient while
        # frozen (Adam skips them) and resume training if ComponentFreezer unfreezes them.
        opt = torch.optim.Adam(
            self.parameters(),
            lr=self.optim["lr"],
            weight_decay=self.optim.get("weight_decay", 0.0),
        )
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",  # scheduler_monitor is a loss
            factor=self.optim.get("lr_reduce_factor", 0.5),
            patience=self.optim.get("lr_patience", 25),
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "monitor": self.task.scheduler_monitor, "interval": "epoch"},
        }
