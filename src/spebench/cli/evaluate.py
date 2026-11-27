"""``spebench evaluate <run_dir> [--ckpt best|last|path] [--split test]``.

Rebuilds the exact run from ``<run_dir>/.hydra/config.yaml`` and evaluates a checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning as L
import torch
from omegaconf import OmegaConf

from spebench.cli.train import setup


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="spebench evaluate")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--ckpt", default="best", help="best | last | path to a .ckpt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--root", default=".", help="project root holding dataset/ and cache/")
    args = ap.parse_args(argv)

    cfg_path = args.run_dir / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"{cfg_path} not found: is {args.run_dir} a spebench run directory?")
    raw = OmegaConf.load(cfg_path)
    # paths.root interpolates Hydra's runtime cwd, which does not exist outside a Hydra job
    raw.paths.root = str(Path(args.root).resolve())
    cfg = OmegaConf.to_container(raw, resolve=True)

    ckpt = {
        "best": args.run_dir / "checkpoints" / "best.ckpt",
        "last": args.run_dir / "checkpoints" / "last.ckpt",
    }.get(args.ckpt, Path(args.ckpt))
    dm, _, _, module, _ = setup(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    module.load_state_dict(state)
    trainer = L.Trainer(accelerator=args.accelerator, devices=1, logger=False)
    run = trainer.validate if args.split == "val" else trainer.test
    out = run(module, datamodule=dm)
    print(json.dumps(out[0], indent=2))
