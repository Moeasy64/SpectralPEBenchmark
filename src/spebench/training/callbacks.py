"""Training callbacks."""

from __future__ import annotations

import logging

import lightning as L

log = logging.getLogger(__name__)


class MinLRStopping(L.Callback):
    """Stop when the learning rate decays below ``min_lr`` (SAN / benchmarking-gnns rule)."""

    def __init__(self, min_lr: float) -> None:
        self.min_lr = min_lr

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        if lr < self.min_lr:
            log.info("LR %.2e < min_lr %.2e: stopping", lr, self.min_lr)
            trainer.should_stop = True


class ComponentFreezer(L.Callback):
    """Freeze model components, permanently (``-1``) or for the first N epochs.

    Frozen components are also put in eval mode, so dropout and BatchNorm statistics of
    a pretrained component are not altered while it is frozen.
    """

    def __init__(self, schedule: dict[str, int]) -> None:
        self.schedule = {k: v for k, v in schedule.items() if v != 0}

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        model = pl_module.model  # type: ignore[attr-defined]
        for name, epochs in self.schedule.items():
            module = getattr(model, name, None)
            if module is None:
                continue
            frozen = epochs < 0 or trainer.current_epoch < epochs
            for p in module.parameters():
                p.requires_grad_(not frozen)
            if frozen:
                module.eval()
            if epochs > 0 and trainer.current_epoch == epochs:
                log.info("Unfreezing %s at epoch %d", name, epochs)
