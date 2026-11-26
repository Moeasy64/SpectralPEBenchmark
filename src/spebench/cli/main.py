"""``spebench`` entry point.

    spebench train      [hydra overrides...]   train + test + export components
    spebench precompute [hydra overrides...]   download data and cache spectra
    spebench evaluate   <run_dir> [--ckpt best|last|path] [--split val|test]
    spebench list                              registered components and config options
    spebench zoo list | add <name> <components.pt> [-d DESC] | convert-san <ckpt> <cfg.json> <name>
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

# PyG still imports torch.jit.script, deprecated in recent torch; harmless noise.
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*", category=FutureWarning)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
USAGE = __doc__ or ""


def _hydra(module_main, argv: list[str]) -> None:
    sys.argv = [sys.argv[0], *argv]
    module_main()


def cmd_list() -> None:
    from spebench import registry

    print("Registered components")
    for kind, names in registry.available().items():
        if names:
            print(f"  {kind:<9} {', '.join(names)}")
    print("\nConfig options  (spebench train <group>=<option>)")
    for group in sorted(p for p in CONFIG_DIR.iterdir() if p.is_dir()):
        opts = sorted(f.stem for f in group.glob("*.yaml"))
        print(f"  {group.name:<11} {', '.join(opts)}")


def cmd_zoo(argv: list[str]) -> None:
    import argparse
    import os

    from spebench.checkpoints import zoo

    ap = argparse.ArgumentParser(prog="spebench zoo")
    ap.add_argument("--zoo-dir", default=os.environ.get("SPEBENCH_ROOT", ".") + "/zoo")
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("components", type=Path)
    a.add_argument("-d", "--description", default="")
    c = sub.add_parser("convert-san", help="convert an original SAN (DGL) NodeLPE checkpoint")
    c.add_argument("ckpt", type=Path)
    c.add_argument("config", type=Path, help="the JSON config the original run used")
    c.add_argument("name")
    args = ap.parse_args(argv)

    if args.action == "list":
        index = zoo.load_index(args.zoo_dir)
        if not index:
            print(f"(zoo at {args.zoo_dir} is empty)")
        for name, e in sorted(index.items()):
            print(f"  {name:<28} [{e.get('status', '?')}] {e.get('description', '')}")
    elif args.action == "add":
        print(zoo.add(args.zoo_dir, args.name, args.components, args.description))
    elif args.action == "convert-san":
        from spebench.checkpoints.converters.san_dgl import convert

        tmp = Path(args.zoo_dir) / "weights" / f"{args.name}.converted.pt"
        convert(args.ckpt, args.config, tmp)
        print(zoo.add(args.zoo_dir, args.name, tmp, "Original SAN (DGL) weights, converted"))
        tmp.unlink()


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        from spebench.cli import train

        _hydra(train.main, rest)
    elif cmd == "precompute":
        from spebench.cli import precompute

        _hydra(precompute.main, rest)
    elif cmd == "evaluate":
        from spebench.cli import evaluate

        evaluate.main(rest)
    elif cmd == "list":
        cmd_list()
    elif cmd == "zoo":
        cmd_zoo(rest)
    else:
        print(f"Unknown command {cmd!r}\n{USAGE}")
        sys.exit(2)


if __name__ == "__main__":
    main()
