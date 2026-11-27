import json

import pytest
import torch

from spebench.checkpoints import IncompatibleComponent, export_components, load_component, zoo
from spebench.checkpoints.converters import san_dgl
from spebench.checkpoints.meta import component_meta
from spebench.dataset.base import DatasetInfo, InputSpec
from spebench.models import build_model

ZINC = DatasetInfo(
    id="zinc_subset", domain="graph", task="graph_regression", out_dim=1,
    node_input=InputSpec("categorical", num_types=28), edge_input=InputSpec("categorical", num_types=4),
)
NET_PARAMS = {  # configs/ZINC/optimized of the original repo
    "full_graph": True, "gamma": 1e-5, "LPE": "node", "m": 10, "LPE_layers": 2, "LPE_dim": 8,
    "LPE_n_heads": 4, "GT_layers": 10, "GT_hidden_dim": 56, "GT_out_dim": 56, "GT_n_heads": 8,
    "residual": True, "readout": "sum", "in_feat_dropout": 0.0, "dropout": 0.0,
    "layer_norm": False, "batch_norm": True,
}


def run_cfg(k: int = 10, eigvec_norm: str = "row", lpe: str = "node") -> dict:
    run = san_dgl.config_to_run({**NET_PARAMS, "LPE": lpe})
    run["spectral"].update(k=k, eigvec_norm=eigvec_norm)
    run["pe"].update(k=k)
    return run


def make(run: dict):
    return build_model(run["model"], run["pe"], ZINC, level="graph")


def test_export_load_roundtrip(tmp_path):
    run = run_cfg()
    src, dst = make(run), make(run)
    meta = component_meta(run, ZINC.id, "graph_regression")
    path = export_components(src, tmp_path / "c.pt", meta)
    load_component(dst, "pe", path, meta["pe"])
    for a, b in zip(src.pe.state_dict().values(), dst.pe.state_dict().values()):
        torch.testing.assert_close(a, b)
    assert json.loads(path.with_suffix(".json").read_text())["meta"]["pe"]["spectral"]["k"] == 10


def test_incompatible_spectral_operator_is_refused(tmp_path):
    run = run_cfg(eigvec_norm="row")
    meta = component_meta(run, ZINC.id, "graph_regression")
    path = export_components(make(run), tmp_path / "c.pt", meta)

    other = run_cfg(eigvec_norm="none")  # same shapes, different meaning
    other_meta = component_meta(other, ZINC.id, "graph_regression")
    with pytest.raises(IncompatibleComponent, match="eigvec_norm"):
        load_component(make(other), "pe", path, other_meta["pe"])
    load_component(make(other), "pe", path, other_meta["pe"], strict=False)  # warns only


@pytest.mark.parametrize("lpe", ["node", "edge"])
def test_san_dgl_converter(tmp_path, lpe):
    """Original key names -> our components; then loading with strict metadata succeeds."""
    run = run_cfg(lpe=lpe)
    assert run["pe"]["name"] == f"lpe_{lpe}"
    ours = make(run)
    inverse = {v: k for k, v in san_dgl.PREFIXES.items()}
    original = {}
    for comp, module in ours.components().items():
        for key, value in module.state_dict().items():
            full = f"{comp}.{key}"
            prefix = next(p for p in inverse if full.startswith(p))
            original[inverse[prefix] + full[len(prefix):]] = torch.randn_like(value.float()).to(value.dtype)
    assert "layers.0.attention.Q_2.weight" in original and "MLP_layer.FC_layers.2.bias" in original

    torch.save(original, tmp_path / "epoch_1.pkl")
    (tmp_path / "optimized").write_text(json.dumps({"net_params": {**NET_PARAMS, "LPE": lpe}}))
    out = san_dgl.convert(tmp_path / "epoch_1.pkl", tmp_path / "optimized", tmp_path / "c.pt")

    fresh = make(run)
    meta = component_meta(run, ZINC.id, "graph_regression")
    for comp in ("node_encoder", "edge_encoder", "pe", "backbone", "head"):
        load_component(fresh, comp, out, meta[comp])
    torch.testing.assert_close(fresh.pe.linear_A.weight, original["linear_A.weight"])
    torch.testing.assert_close(
        fresh.backbone.layers[3].attention.E_2.weight, original["layers.3.attention.E_2.weight"]
    )


def test_zoo_add_resolve_and_todo(tmp_path):
    run = run_cfg()
    path = export_components(make(run), tmp_path / "c.pt", component_meta(run, ZINC.id, "graph_regression"))
    zoo.save_index(tmp_path / "zoo", {"later": {"description": "x", "file": "weights/later.pt", "status": "todo"}})
    with pytest.raises(zoo.ZooError, match="not available"):
        zoo.resolve("zoo:later", tmp_path / "zoo")
    zoo.add(tmp_path / "zoo", "mine", path, "test entry")
    assert zoo.resolve("zoo:mine", tmp_path / "zoo").exists()
    with pytest.raises(zoo.ZooError):
        zoo.resolve("zoo:missing", tmp_path / "zoo")
