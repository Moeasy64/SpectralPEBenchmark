"""Precompute spectra once per (dataset, split, operator config) and cache them on disk.

Eigendecompositions are by far the most expensive preprocessing step (especially on
meshes), and they are deterministic given the operator config, so they are computed a
single time and reused by every model and every run that asks for the same operator.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from spebench.spectral.base import SpectralData, SpectralOperator, attach

log = logging.getLogger(__name__)

#: bump whenever the on-disk format or the operator post-processing changes
CACHE_VERSION = 1


def cache_key(dataset_id: str, split: str, operator: SpectralOperator) -> str:
    payload = {
        "dataset": dataset_id,
        "split": split,
        "operator": operator.config(),
        "version": CACHE_VERSION,
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    return f"{split}-{digest}"


class SpectralDataset(Dataset):
    """Wraps a dataset of ``Data`` objects and attaches cached spectral fields on access.

    Args:
        base: any indexable sequence of ``Data`` (e.g. a PyG ``InMemoryDataset``).
        operator: the spectral operator to apply.
        dataset_id: stable identifier of ``base`` (part of the cache key).
        split: split name (part of the cache key).
        cache_dir: root folder for cache files; ``None`` disables disk caching.
    """

    def __init__(
        self,
        base: Sequence[Data],
        operator: SpectralOperator,
        dataset_id: str,
        split: str,
        cache_dir: str | Path | None,
    ) -> None:
        self.base = base
        self.operator = operator
        self.k = operator.k
        self.path = (
            Path(cache_dir) / "spectral" / dataset_id / f"{cache_key(dataset_id, split, operator)}.pt"
            if cache_dir is not None
            else None
        )
        self.spectra = self._load_or_compute(dataset_id, split)

    def _load_or_compute(self, dataset_id: str, split: str) -> list[SpectralData]:
        if self.path is not None and self.path.exists():
            blob = torch.load(self.path, weights_only=True)
            if len(blob["eigvals"]) == len(self.base):
                log.info("Loaded cached spectra from %s", self.path)
                return [
                    SpectralData(v, u, m)
                    for v, u, m in zip(blob["eigvals"], blob["eigvecs"], blob["mass"], strict=True)
                ]
            log.warning("Cache %s has wrong length, recomputing", self.path)

        log.info(
            "Computing %s spectra for %s/%s (%d samples)",
            self.operator.config(),
            dataset_id,
            split,
            len(self.base),
        )
        spectra = [self.operator(self.base[i]) for i in range(len(self.base))]
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "eigvals": [s.eigvals for s in spectra],
                    "eigvecs": [s.eigvecs for s in spectra],
                    "mass": [s.mass for s in spectra],
                    "meta": self.metadata(dataset_id, split),
                },
                self.path,
            )
            self.path.with_suffix(".json").write_text(
                json.dumps(self.metadata(dataset_id, split), indent=2)
            )
        return spectra

    def metadata(self, dataset_id: str, split: str) -> dict[str, Any]:
        return {"dataset": dataset_id, "split": split, "operator": self.operator.config()}

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Data:
        data = self.base[idx]
        data = data.clone() if hasattr(data, "clone") else data
        return attach(data, self.spectra[idx], self.k)
