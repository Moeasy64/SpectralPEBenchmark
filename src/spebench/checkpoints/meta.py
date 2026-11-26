"""The single definition of per-component compatibility metadata.

Used both when exporting components after training and when converting external
checkpoints, so the two always agree.
"""

from __future__ import annotations

from typing import Any


def component_meta(cfg: dict[str, Any], dataset_id: str, task: str) -> dict[str, dict[str, Any]]:
    """
    Args:
        cfg: resolved run config with at least ``model``, ``pe`` and ``spectral``.
        dataset_id: ``DatasetInfo.id`` (input encoders and heads are dataset-specific).
        task: task registry name.
    """
    model = cfg["model"]
    return {
        # PE weights depend on what spectrum they were trained on, not on the dataset.
        "pe": {"config": cfg.get("pe"), "spectral": cfg.get("spectral")},
        "backbone": {"config": {**model.get("backbone", {}), "hidden_dim": model.get("hidden_dim")}},
        "head": {
            "config": model.get("head"),
            "readout": model.get("readout"),
            "dataset": dataset_id,
            "task": task,
        },
        "node_encoder": {"dataset": dataset_id, "pe_combine": model.get("pe_combine")},
        "edge_encoder": {"dataset": dataset_id},
    }
