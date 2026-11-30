"""Name -> class registry for every pluggable component.

Each component kind (model, pe, backbone, dataset, spectral, task, ...) has its own
namespace. Components register themselves with a decorator:

    @register("pe", "lpe_node")
    class NodeLPE(PEEncoder): ...

and are built from a config node whose ``name`` field selects the entry; every other
field is passed to the constructor as a keyword argument:

    build("pe", {"name": "lpe_node", "k": 10, "dim": 8}, **extra_kwargs)

Adding a new model / PE / dataset therefore means writing one module and importing it
in the package ``__init__`` of its kind. Nothing else in the core needs to change.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import Any

KINDS = ("model", "backbone", "pe", "encoder", "head", "dataset", "spectral", "task")

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = defaultdict(dict)

# Config keys consumed by the framework itself, never forwarded to constructors.
# "reference": notes about the original implementation (read by the fidelity presets)
RESERVED_KEYS = {"name", "label", "pretrained", "freeze", "pretrained_strict", "reference"}


def register(kind: str, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    if kind not in KINDS:
        raise ValueError(f"Unknown component kind {kind!r}; expected one of {KINDS}")

    def decorator(obj: Callable[..., Any]) -> Callable[..., Any]:
        if name in _REGISTRY[kind]:
            raise KeyError(f"{kind} {name!r} is already registered by {_REGISTRY[kind][name]}")
        _REGISTRY[kind][name] = obj
        obj._registry_name = name  # type: ignore[attr-defined]
        return obj

    return decorator


def get(kind: str, name: str) -> Callable[..., Any]:
    _ensure_loaded()
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY[kind])) or "<none>"
        raise KeyError(f"No {kind} named {name!r}. Available: {available}") from None


def build(kind: str, cfg: Mapping[str, Any] | None, **extra: Any) -> Any:
    """Instantiate ``cfg.name`` from ``kind`` with the remaining config fields as kwargs.

    ``None`` or ``name: none`` means "component disabled" and returns ``None``.
    """
    if cfg is None:
        return None
    cfg = _to_dict(cfg)
    if "name" not in cfg:
        raise KeyError(f"Config for {kind} has no 'name' field: {cfg}")
    if cfg["name"] == "none":
        return None
    kwargs = {k: v for k, v in cfg.items() if k not in RESERVED_KEYS}
    kwargs.update(extra)
    target = get(kind, cfg["name"])
    _check_kwargs(kind, cfg["name"], target, kwargs)
    return target(**kwargs)


def _check_kwargs(kind: str, name: str, target: Any, kwargs: dict[str, Any]) -> None:
    """Fail with a readable message when a config carries options the component does not
    take, typically left over from a preset written for another component (e.g.
    ``experiment=san_zinc pe=signnet``: the preset sets the LPE-only ``pe.layers``)."""
    import inspect

    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    unknown = sorted(set(kwargs) - set(params))
    if unknown:
        raise TypeError(
            f"{kind} {name!r} does not take the option(s) {unknown}. They probably come from "
            f"an experiment preset written for another {kind} (e.g. the san_* presets set "
            f"LPE options): use a preset made for {name!r} (see `spebench list`), or select "
            f"the groups directly (dataset=... {kind}={name} model=...) without that preset."
        )


def available(kind: str | None = None) -> dict[str, list[str]]:
    _ensure_loaded()
    kinds = [kind] if kind else list(KINDS)
    return {k: sorted(_REGISTRY[k]) for k in kinds}


def _to_dict(cfg: Mapping[str, Any]) -> dict[str, Any]:
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except ImportError:  # pragma: no cover
        pass
    return dict(cfg)


_LOADED = False


def _ensure_loaded() -> None:
    """Import every component package so their ``@register`` decorators run."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import spebench.dataset
    import spebench.models
    import spebench.pe
    import spebench.spectral
    import spebench.tasks  # noqa: F401
