"""Local model zoo: named, checksummed components files.

``<zoo_dir>/zoo.yaml`` lists entries:

    san_zinc_code:
      description: SAN node-LPE trained on ZINC (code fidelity), seed 41
      file: weights/san_zinc_code.pt        # relative to zoo_dir
      url: null                             # optional download location
      sha256: null                          # optional, verified when present
      status: available | todo

A pretrained source in a config is either a path to a components file or ``zoo:<name>``.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import yaml

ZOO_FILE = "zoo.yaml"


class ZooError(RuntimeError):
    pass


def _index_path(zoo_dir: str | Path) -> Path:
    return Path(zoo_dir) / ZOO_FILE


def load_index(zoo_dir: str | Path) -> dict[str, dict[str, Any]]:
    p = _index_path(zoo_dir)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def save_index(zoo_dir: str | Path, index: dict[str, dict[str, Any]]) -> None:
    p = _index_path(zoo_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(index, sort_keys=True))


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(source: str, zoo_dir: str | Path) -> Path:
    """Turn ``zoo:<name>`` or a filesystem path into a local components file."""
    if not source.startswith("zoo:"):
        p = Path(source).expanduser()
        if not p.exists():
            raise ZooError(f"Pretrained file not found: {p}")
        return p

    name = source[len("zoo:"):]
    index = load_index(zoo_dir)
    if name not in index:
        raise ZooError(f"No zoo entry {name!r}. Known: {sorted(index) or '<empty>'}")
    entry = index[name]
    if entry.get("status") == "todo":
        raise ZooError(f"Zoo entry {name!r} is not available yet: {entry.get('description', '')}")
    path = Path(zoo_dir) / entry["file"]
    if not path.exists():
        url = entry.get("url")
        if not url:
            raise ZooError(f"Zoo file {path} missing and entry {name!r} has no url")
        import torch.hub

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), progress=True)
    if entry.get("sha256") and sha256(path) != entry["sha256"]:
        raise ZooError(f"Checksum mismatch for {path}")
    return path


def add(zoo_dir: str | Path, name: str, components_file: str | Path, description: str = "") -> Path:
    """Copy a components file into the zoo and register it."""
    index = load_index(zoo_dir)
    if name in index and index[name].get("status") != "todo":
        raise ZooError(f"Zoo entry {name!r} already exists")
    rel = Path("weights") / f"{name}.pt"
    dst = Path(zoo_dir) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(components_file, dst)
    src_json = Path(components_file).with_suffix(".json")
    if src_json.exists():
        shutil.copy2(src_json, dst.with_suffix(".json"))
    index[name] = {
        "description": description or index.get(name, {}).get("description", ""),
        "file": str(rel),
        "url": index.get(name, {}).get("url"),
        "sha256": sha256(dst),
        "status": "available",
    }
    save_index(zoo_dir, index)
    return dst
