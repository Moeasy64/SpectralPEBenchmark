"""``spebench train``: build everything from the Hydra config, fit, test, export components."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import hydra
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

from spebench import registry
from spebench.checkpoints import export_components, load_component
from spebench.checkpoints.meta import component_meta
from spebench.checkpoints.zoo import resolve
from spebench.dataset.datamodule import SpectralDataModule
from spebench.models import build_model
from spebench.training import BenchmarkModule, ComponentFreezer, MinLRStopping

log = logging.getLogger(__name__)


def build_logger(cfg: dict[str, Any], out_dir: Path):
    name = cfg["logger"]["name"]
    if name == "none":
        return False
    if name == "csv":
        return L.pytorch.loggers.CSVLogger(str(out_dir), name="logs")
    if name == "wandb":
        return L.pytorch.loggers.WandbLogger(
            project=cfg["logger"]["project"], entity=cfg["logger"].get("entity"),
            save_dir=str(out_dir), config=cfg,
        )
    raise ValueError(f"Unknown logger {name!r}")


def component_configs(cfg: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Config nodes that may carry ``pretrained`` / ``freeze`` for each component."""
    return {"pe": cfg.get("pe"), "backbone": cfg["model"].get("backbone"), "head": cfg["model"].get("head")}


def apply_pretrained(model, cfg: dict[str, Any], meta: dict[str, Any]) -> dict[str, int]:
    """Load requested pretrained components; return the freeze schedule (-1 = forever)."""
    schedule: dict[str, int] = {}
    for name, ccfg in component_configs(cfg).items():
        if not ccfg or getattr(model, name, None) is None:
            continue
        source = ccfg.get("pretrained")
        if source:
            path = resolve(str(source), cfg["paths"]["zoo_dir"])
            load_component(model, name, path, meta[name], strict=ccfg.get("pretrained_strict", True))
        freeze = ccfg.get("freeze", False)
        if freeze is True:
            schedule[name] = -1
        elif isinstance(freeze, int) and freeze > 0:
            schedule[name] = int(freeze)
    return schedule


def setup(cfg: dict[str, Any]):
    """Build datamodule, task, model, Lightning module. Shared by train and evaluate."""
    dm = SpectralDataModule(
        dataset_cfg=cfg["dataset"],
        spectral_cfg=cfg.get("spectral"),
        cache_dir=cfg["paths"]["cache_dir"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )
    task_name = cfg.get("task") or dm.info.task
    task = registry.build("task", {"name": task_name}, out_dim=dm.info.out_dim)
    model = build_model(cfg["model"], cfg.get("pe"), dm.info, task.level)
    meta = component_meta(cfg, dm.info.id, task_name)
    module = BenchmarkModule(
        model, task, cfg["train"],
        meta={"config": cfg, "dataset": dm.info.to_dict(), "components": meta},
    )
    return dm, task, model, module, meta


def run(cfg_dc: DictConfig, out_dir: Path) -> dict[str, Any]:
    cfg: dict[str, Any] = OmegaConf.to_container(cfg_dc, resolve=True)  # type: ignore[assignment]
    L.seed_everything(cfg["seed"], workers=True)
    dm, task, model, module, meta = setup(cfg)
    freeze = apply_pretrained(model, cfg, meta)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model: %d parameters | dataset %s | task %s", n_params, dm.info.id, type(task).__name__)

    ckpt = ModelCheckpoint(
        dirpath=out_dir / "checkpoints", filename="best", monitor=task.monitor,
        mode=task.mode, save_last=True,
    )
    callbacks: list[L.Callback] = [ckpt, MinLRStopping(cfg["train"]["min_lr"])]
    if freeze:
        callbacks.append(ComponentFreezer(freeze))
    logger = build_logger(cfg, out_dir)
    if logger:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    trainer = L.Trainer(
        default_root_dir=str(out_dir),
        max_epochs=cfg["train"]["max_epochs"],
        max_time=cfg["train"]["max_time"],
        gradient_clip_val=cfg["train"]["grad_clip"],
        logger=logger,
        callbacks=callbacks,
        **cfg["trainer"],
    )
    trainer.fit(module, datamodule=dm)

    has_best = bool(ckpt.best_model_path)
    test = trainer.test(module, datamodule=dm, ckpt_path="best" if has_best else None)
    results = {
        "test": test[0] if test else {},
        "best_val": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
        "best_checkpoint": ckpt.best_model_path or None,
        "epochs": trainer.current_epoch,
        "num_params": n_params,
        "fidelity": cfg.get("meta", {}).get("fidelity"),
    }
    # After test(ckpt_path="best") the module holds the best weights.
    export_components(
        model, out_dir / "components.pt", meta,
        extra={"dataset": dm.info.id, "results": results, "config": cfg},
    )
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    log.info("Results: %s", json.dumps(results["test"]))
    return results


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> float | None:
    from hydra.core.hydra_config import HydraConfig

    out_dir = Path(HydraConfig.get().runtime.output_dir)
    results = run(cfg, out_dir)
    # returned value is used by Hydra sweepers (e.g. Optuna) as the objective
    test = results["test"]
    return next(iter(test.values()), None) if test else None
