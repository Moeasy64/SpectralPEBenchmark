"""``spebench precompute``: download the dataset and warm the spectral cache."""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from spebench.dataset.datamodule import SpectralDataModule

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg_dc: DictConfig) -> None:
    cfg = OmegaConf.to_container(cfg_dc, resolve=True)
    dm = SpectralDataModule(cfg["dataset"], cfg.get("spectral"), cfg["paths"]["cache_dir"])
    dm.prepare_all()
    for split in ("train", "val", "test"):
        ds = dm.split(split)
        log.info("%s/%s: %d samples, cache=%s", dm.info.id, split, len(ds), getattr(ds, "path", None))
