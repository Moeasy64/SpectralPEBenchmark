"""End-to-end: Hydra config -> train -> test -> components -> reload frozen PE."""

import json

from hydra import compose, initialize_config_module

from spebench.checkpoints import read_components
from spebench.cli.train import run


def _cfg(tmp_path, *overrides):
    with initialize_config_module(config_module="spebench.configs", version_base="1.3"):
        return compose(
            config_name="train",
            overrides=[
                f"paths.root={tmp_path}",
                "dataset=synthetic",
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
