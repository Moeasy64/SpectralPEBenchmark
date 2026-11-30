"""End-to-end: Hydra config -> train -> test -> components -> reload frozen PE."""

import json

import pytest
from hydra import compose, initialize_config_module

from spebench.checkpoints import read_components
from spebench.cli.train import run


def _cfg(tmp_path, *overrides, dataset="synthetic"):
    with initialize_config_module(config_module="spebench.configs", version_base="1.3"):
        return compose(
            config_name="train",
            overrides=[
                f"paths.root={tmp_path}",
                *([f"dataset={dataset}"] if dataset else []),
                "logger=none",
                "train.max_epochs=2",
                "trainer.accelerator=cpu",
                "trainer.enable_progress_bar=false",
                "trainer.enable_model_summary=false",
                *overrides,
            ],
        )


def test_train_export_and_reuse_pe(tmp_path):
    out1 = tmp_path / "run1"
    res = run(_cfg(tmp_path, "fidelity=san_paper"), out1)
    assert "test/mae" in res["test"]
    assert json.loads((out1 / "results.json").read_text())["fidelity"] == "san_paper"
    blob = read_components(out1 / "components.pt")
    assert set(blob["components"]) == {"node_encoder", "edge_encoder", "pe", "backbone", "head"}

    # Same spectral operator -> pretrained PE loads; frozen PE weights must not change.
    out2 = tmp_path / "run2"
    cfg = _cfg(tmp_path, "fidelity=san_paper", f"pe.pretrained={out1 / 'components.pt'}", "pe.freeze=true")
    run(cfg, out2)
    after = read_components(out2 / "components.pt")["components"]["pe"]
    for k, v in blob["components"]["pe"].items():
        assert (after[k] == v).all(), k


def test_experiment_preset_composes(tmp_path):
    cfg = _cfg(tmp_path, "experiment=san_zinc", "dataset=synthetic")
    assert cfg.spectral.eigvec_norm == "row" and cfg.pe.sign_flip is False
    assert cfg.pe.k == cfg.spectral.k == 10
    cfg = _cfg(tmp_path, "experiment=san_zinc", "fidelity=san_paper")
    assert cfg.spectral.eigvec_norm == "none" and cfg.pe.sign_flip is True
    assert cfg.model.backbone.out_dim == 56


def test_new_presets_compose(tmp_path):
    # san_code follows the original per dataset: MOLHIV / PATTERN flip one sign per batch
    for exp, ds in (("san_molhiv", "molhiv"), ("san_pattern", "pattern")):
        cfg = _cfg(tmp_path, f"experiment={exp}", dataset=None)
        assert cfg.dataset.name == ds and cfg.pe.sign_flip == "batch"
        assert cfg.spectral.eigvec_norm == "row" and cfg.pe.dim == 16 and cfg.pe.layers == 3
        cfg = _cfg(tmp_path, f"experiment={exp}", "fidelity=san_paper", dataset=None)
        assert cfg.pe.sign_flip is True and cfg.spectral.eigvec_norm == "none"
    cfg = _cfg(tmp_path, "experiment=san_pattern", dataset=None)
    assert cfg.model.hidden_dim == 80 and cfg.model.backbone.layers == 4
    assert cfg.model.backbone.heads == 10 and cfg.train.batch_size == 16


@pytest.mark.parametrize(
    "target, metric", [("binary", "test/rocauc"), ("node", "test/acc")]
)
def test_train_classification_tasks(tmp_path, target, metric):
    res = run(
        _cfg(tmp_path, f"dataset.target={target}", "fidelity=san_code", "pe.sign_flip=batch"),
        tmp_path / target,
    )
    assert metric in res["test"] and 0.0 <= res["test"][metric] <= 1.0
    assert res["best_checkpoint"] and res["best_checkpoint"].endswith("best.ckpt")


def test_train_edge_lpe(tmp_path):
    res = run(_cfg(tmp_path, "pe=lpe_edge", "fidelity=san_code"), tmp_path / "edge")
    assert "test/mae" in res["test"]
    blob = read_components(tmp_path / "edge" / "components.pt")
    assert blob["meta"]["pe"]["config"]["name"] == "lpe_edge"


@pytest.mark.parametrize("pe", ["signnet", "basisnet"])
@pytest.mark.parametrize("target, metric", [("regression", "test/mae"), ("node", "test/acc")])
def test_train_signnet_basisnet(tmp_path, pe, target, metric):
    res = run(_cfg(tmp_path, f"pe={pe}", "fidelity=none", f"dataset.target={target}"),
              tmp_path / pe)
    assert metric in res["test"]
    blob = read_components(tmp_path / pe / "components.pt")
    assert blob["meta"]["pe"]["config"]["name"] == pe


def test_signnet_basisnet_presets_compose(tmp_path):
    for pe in ("signnet", "basisnet"):
        for ds in ("zinc", "molhiv", "pattern"):
            cfg = _cfg(tmp_path, f"experiment={pe}_{ds}", dataset=None)
            san = _cfg(tmp_path, f"experiment=san_{ds}", dataset=None)
            assert cfg.pe.name == pe and cfg.dataset.name == ds and cfg.pe.k == cfg.spectral.k
            assert cfg.meta.fidelity == "none" and cfg.spectral.eigvec_norm == "none"
            assert cfg.model == san.model and cfg.train == san.train  # only the PE differs
            assert "layers" not in cfg.pe and "heads" not in cfg.pe  # no LPE leftovers


def test_preset_for_another_pe_gives_a_clear_error(tmp_path):
    from omegaconf import OmegaConf

    from spebench.registry import build

    cfg = _cfg(tmp_path, "experiment=san_molhiv", "pe=signnet", dataset=None)
    with pytest.raises(TypeError, match=r"does not take the option\(s\) \['heads', 'layers'\]"):
        build("pe", OmegaConf.to_container(cfg.pe, resolve=True))


def test_cli_multirun_sweep(tmp_path):
    """`spebench train -m ...` goes through Hydra's sweeper (regression: sweep.dir resolution)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    exe = Path(sys.executable).with_name("spebench")
    env = {**os.environ, "SPEBENCH_ROOT": str(tmp_path)}
    proc = subprocess.run(
        [str(exe), "train", "-m", "dataset=synthetic", "seed=1,2", "train.max_epochs=1",
         "logger=none", "trainer.accelerator=cpu", "trainer.enable_progress_bar=false"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    results = sorted((tmp_path / "multirun").glob("*/*/results.json"))
    assert len(results) == 2, list((tmp_path / "multirun").rglob("*"))
