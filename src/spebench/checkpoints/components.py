"""Per-component checkpoints with compatibility metadata.

A *components file* (``components.pt``) holds one ``state_dict`` per model component
(``node_encoder``, ``edge_encoder``, ``pe``, ``backbone``, ``head``) plus, for each
component, the configuration that determines what its weights *mean*: for a PE this
includes the spectral operator (Laplacian type, normalization, k, eigenvector
post-processing), because LPE weights trained on sym-normalized graph spectra are not
meaningful on unnormalized mesh spectra even when the tensor shapes match.

Loading compares that metadata with the current run and refuses on mismatch
(``strict=False`` downgrades it to a warning, for deliberate transfer experiments).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

log = logging.getLogger(__name__)

FORMAT_VERSION = 1

#: config keys that do not change the meaning of trained weights
IGNORED_KEYS = frozenset(
    {
        "label",
        "pretrained",
        "freeze",
        "pretrained_strict",
        "dropout",
        "in_feat_dropout",
        "sign_flip",
        "solver",
        "sparse_threshold",
        "dense_threshold",
        "attention",  # sparse / dense implementation of the same SAN attention
    }
)


class IncompatibleComponent(ValueError):
    pass


def clean(cfg: Any) -> Any:
    """Drop ``IGNORED_KEYS`` recursively, for comparison and storage."""
    if isinstance(cfg, dict):
        return {k: clean(v) for k, v in sorted(cfg.items()) if k not in IGNORED_KEYS}
    if isinstance(cfg, (list, tuple)):
        return [clean(v) for v in cfg]
    return cfg


def diff(stored: Any, current: Any, path: str = "") -> list[str]:
    if isinstance(stored, dict) and isinstance(current, dict):
        out: list[str] = []
        for k in sorted(set(stored) | set(current)):
            p = f"{path}.{k}" if path else k
            if k not in stored:
                out.append(f"{p}: missing in checkpoint, current={current[k]!r}")
            elif k not in current:
                out.append(f"{p}: checkpoint={stored[k]!r}, missing in current run")
            else:
                out += diff(stored[k], current[k], p)
        return out
    return [] if stored == current else [f"{path}: checkpoint={stored!r}, current={current!r}"]


def export_components(
    model: nn.Module,
    path: str | Path,
    meta: dict[str, dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save every non-None component of ``model`` with its metadata.

    Args:
        model: a model exposing ``components() -> {name: module | None}``.
        meta: ``{component_name: metadata}`` from ``spebench.cli.train.component_meta``.
        extra: run-level information (dataset, metrics, git hash...) stored verbatim.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    comps = {n: m for n, m in model.components().items() if m is not None}  # type: ignore[operator]
    blob = {
        "format": FORMAT_VERSION,
        "components": {n: {k: v.cpu() for k, v in m.state_dict().items()} for n, m in comps.items()},
        "meta": {n: clean(meta.get(n, {})) for n in comps},
        "extra": extra or {},
    }
    torch.save(blob, path)
    path.with_suffix(".json").write_text(
        json.dumps({"meta": blob["meta"], "extra": blob["extra"]}, indent=2, default=str)
    )
    return path


def read_components(path: str | Path) -> dict[str, Any]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    if blob.get("format") != FORMAT_VERSION:
        raise IncompatibleComponent(f"{path}: unsupported components format {blob.get('format')}")
    return blob


def load_component(
    model: nn.Module,
    name: str,
    path: str | Path,
    current_meta: dict[str, Any],
    strict: bool = True,
) -> None:
    """Load component ``name`` from a components file into ``model``."""
    blob = read_components(path)
    if name not in blob["components"]:
        raise IncompatibleComponent(
            f"{path} has no component {name!r} (has {sorted(blob['components'])})"
        )
    problems = diff(blob["meta"].get(name, {}), clean(current_meta))
    if problems:
        msg = f"Component {name!r} from {path} is incompatible with this run:\n  " + "\n  ".join(
            problems
        )
        if strict:
            raise IncompatibleComponent(msg + "\n(set pretrained_strict=false to load anyway)")
        log.warning(msg)
    module = getattr(model, name)
    module.load_state_dict(blob["components"][name])
    log.info("Loaded pretrained %s from %s", name, path)
