"""Convert an original SAN (DGL) ``SAN_NodeLPE`` / ``SAN_EdgeLPE`` checkpoint into a
components file.

The original training script saves ``model.state_dict()`` as ``epoch_<n>.pkl``
(``main_ZINC_graph_regression.py``) next to the JSON config it was run with
(e.g. ``configs/ZINC/optimized``). Our modules reuse the original parameter names, so
the conversion is a prefix rename:

    embedding_h.*     -> node_encoder.embedding.*
    embedding_e.*     -> edge_encoder.embedding.*
    linear_A.*        -> pe.linear_A.*
    PE_Transformer.*  -> pe.PE_Transformer.*
    layers.*          -> backbone.layers.*
    MLP_layer.*       -> head.*

The two LPE variants use the same names (``linear_A`` is Linear(2, d) for nodes and
Linear(3, d) for edges), so only the PE name in the metadata differs.

STATUS: the mapping is tested against a synthetic state dict with the original key
names (tests/test_checkpoints.py) but not yet against real original weights. See
TODO.md, "Original SAN reference run".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

PREFIXES = {
    "embedding_h.": "node_encoder.embedding.",
    "embedding_e.": "edge_encoder.embedding.",
    "linear_A.": "pe.linear_A.",
    "PE_Transformer.": "pe.PE_Transformer.",
    "layers.": "backbone.layers.",
    "MLP_layer.": "head.",
}


def split_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in sd.items():
        for old, new in PREFIXES.items():
            if key.startswith(old):
                full = new + key[len(old):]
                comp, rest = full.split(".", 1)
                out.setdefault(comp, {})[rest] = value
                break
        else:
            raise KeyError(f"Unexpected key in original SAN checkpoint: {key}")
    return out


def config_to_run(net_params: dict[str, Any]) -> dict[str, Any]:
    """Translate the original ``net_params`` into our config groups (for metadata/review)."""
    lpe = net_params.get("LPE")
    if lpe not in ("node", "edge"):
        raise NotImplementedError(f"LPE={lpe!r}: only SAN_NodeLPE / SAN_EdgeLPE are supported")
    k = net_params["m"]
    return {
        "spectral": {"name": "graph_laplacian", "k": k, "normalization": "sym", "eigvec_norm": "row"},
        "pe": {
            "name": f"lpe_{lpe}",
            "k": k,
            "dim": net_params["LPE_dim"],
            "layers": net_params["LPE_layers"],
            "heads": net_params["LPE_n_heads"],
            "ff_dim": 2048,
        },
        "model": {
            "name": "composite",
            "hidden_dim": net_params["GT_hidden_dim"],
            "pe_combine": "concat",
            "readout": net_params["readout"],
            "backbone": {
                "name": "san_transformer",
                "out_dim": net_params["GT_out_dim"],
                "layers": net_params["GT_layers"],
                "heads": net_params["GT_n_heads"],
                "gamma": net_params["gamma"],
                "full_graph": net_params["full_graph"],
                "layer_norm": net_params["layer_norm"],
                "batch_norm": net_params["batch_norm"],
                "residual": net_params["residual"],
                "use_bias": False,
            },
            "head": {"name": "mlp_readout", "layers": 2},
        },
    }


def convert(original_ckpt: str | Path, original_config: str | Path, out: str | Path) -> Path:
    from spebench.checkpoints.components import FORMAT_VERSION, clean
    from spebench.checkpoints.meta import component_meta

    sd = torch.load(Path(original_ckpt), map_location="cpu", weights_only=True)
    cfg = json.loads(Path(original_config).read_text())
    run = config_to_run(cfg["net_params"])
    components = split_state_dict(sd)
    meta = component_meta(run, dataset_id="zinc_subset", task="graph_regression")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": FORMAT_VERSION,
            "components": components,
            "meta": {k: clean(v) for k, v in meta.items() if k in components},
            "extra": {"source": "DevinKreuzer/SAN (DGL)", "original_config": cfg, "fidelity": "san_code"},
        },
        out,
    )
    return out
