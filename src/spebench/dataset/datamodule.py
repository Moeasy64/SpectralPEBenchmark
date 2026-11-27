"""LightningDataModule: dataset builder + spectral operator + cache + loaders."""

from __future__ import annotations

from typing import Any

import lightning as L
from torch_geometric.loader import DataLoader

from spebench import registry
from spebench.dataset.base import DatasetBundle, DatasetInfo
from spebench.spectral import SpectralDataset, SpectralOperator


class SpectralDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset_cfg: dict[str, Any],
        spectral_cfg: dict[str, Any] | None,
        cache_dir: str | None,
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.spectral_cfg = spectral_cfg
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

        # Built eagerly: the model factory needs ``info`` before the Trainer starts.
        self.bundle: DatasetBundle = registry.build("dataset", dataset_cfg)
        self.operator: SpectralOperator | None = registry.build("spectral", spectral_cfg)
        if self.operator is not None and self.info.domain not in self.operator.domains:
            raise ValueError(
                f"Spectral operator {self.operator.config()['name']!r} supports "
                f"{self.operator.domains}, but dataset {self.info.id!r} is a {self.info.domain}"
            )
        self._splits: dict[str, Any] = {}

    @property
    def info(self) -> DatasetInfo:
        return self.bundle.info

    def split(self, name: str):
        if name not in self._splits:
            base = self.bundle.split(name)
            self._splits[name] = (
                base
                if self.operator is None
                else SpectralDataset(base, self.operator, self.info.id, name, self.cache_dir)
            )
        return self._splits[name]

    def prepare_all(self) -> None:
        for name in ("train", "val", "test"):
            self.split(name)

    def _loader(self, name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            self.split(name),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False)
