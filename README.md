# spectralPEBenchmark (`spebench`)

A modular PyTorch framework for benchmarking **spectral positional encodings (PEs)** for
graph Transformers, on two families of data:

* **graphs**, the native domain of the architectures in the literature (SAN, SignNet,
  SPE, GraphGPS, ...), where the spectrum comes from the graph Laplacian;
* **3D triangle meshes**, where the combinatorial Laplacian ignores geometry and the
  spectrum must come from a geometry-aware Laplace–Beltrami operator instead.

Every model can be trained on, or run inference on, either domain. Models, PEs,
datasets and spectral operators are plug-ins: new ones are added without touching the
core. The first model implemented is **SAN** (Kreuzer et al., 2021).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Installation](#2-installation)
3. [Architecture](#3-architecture)
   1. [The pipeline](#31-the-pipeline)
   2. [Design principles](#32-design-principles)
   3. [Repository layout](#33-repository-layout)
   4. [Registry](#34-registry)
   5. [Data layer](#35-data-layer)
   6. [Spectral stage](#36-spectral-stage)
   7. [PE encoders](#37-pe-encoders)
   8. [Models](#38-models)
   9. [Tasks](#39-tasks)
   10. [Training](#310-training)
   11. [Checkpoints, metadata and the model zoo](#311-checkpoints-metadata-and-the-model-zoo)
   12. [Configuration (Hydra)](#312-configuration-hydra)
4. [SAN in this framework](#4-san-in-this-framework)
5. [Command reference](#5-command-reference)
6. [Run outputs](#6-run-outputs)
7. [Workflows](#7-workflows)
8. [Extending the framework](#8-extending-the-framework)
9. [Testing](#9-testing)
10. [Status and limitations](#10-status-and-limitations)

---

## 1. Quick start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

pytest                                            # 30 tests, no download
spebench list                                     # what is available
spebench train dataset=synthetic trainer.fast_dev_run=true   # smoke test, no download
spebench train experiment=san_zinc                # SAN on ZINC, reference hyper-parameters
spebench train experiment=san_pattern             # SAN on PATTERN (node classification)
uv pip install -e ".[ogb]" && spebench train experiment=san_molhiv   # SAN on ogbg-molhiv
```

---

## 2. Installation

**Python 3.11–3.13**; the repository pins **3.12** in `.python-version`. Python 3.14 is
not supported because `hydra-core` 1.3 crashes on its stricter `argparse`.

```bash
# with uv (recommended)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# with plain pip
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras (combine with commas, e.g. `".[dev,mesh,wandb]"`):

| Extra | Installs | Needed for |
|---|---|---|
| `dev` | `pytest`, `ruff` | tests and linting |
| `ogb` | `ogb` | `dataset=molhiv` (ogbg-molhiv loader and split) |
| `mesh` | `trimesh`, `robust-laplacian` | `spectral=mesh_robust`, mesh I/O |
| `wandb` | `wandb` | `logger=wandb` |

**GPU.** On Apple Silicon, the MPS backend is used automatically
(`trainer.accelerator=auto`). On a CUDA machine, install the `torch` wheel matching your
CUDA version first (see pytorch.org), then install the package.

Core dependencies: `torch`, `torch_geometric` (data structures, batching, datasets),
`lightning` (training loop), `torchmetrics`, `hydra-core` + `omegaconf` (configuration
and CLI), `numpy`, `scipy` (eigensolvers), `pyyaml`.

---

## 3. Architecture

### 3.1 The pipeline

Every run is one point in a grid of independent axes. Each axis is a **Hydra config
group** backed by a **registry** of Python components:

```
                      ┌──────────────────────────────────────────────┐
   dataset=...        │ Dataset builder → DatasetBundle              │  graph | mesh
                      │   train / val / test splits of PyG Data      │
                      │   + DatasetInfo (domain, task, input specs)  │
                      └──────────────────────┬───────────────────────┘
                                             │ raw samples
                      ┌──────────────────────▼───────────────────────┐
   spectral=...       │ SpectralOperator → SpectralData              │  only stage that
                      │   graph: L = I − D^-½ A D^-½ (sym/rw/comb)   │  knows the domain
                      │   mesh:  cotangent LBO, L φ = λ M φ          │
                      │ cached on disk once per (dataset, split, op) │
                      └──────────────────────┬───────────────────────┘
                                             │ data.eigvecs [N,k], data.eigvals [N,k], data.mass [N]
                      ┌──────────────────────▼───────────────────────┐
   pe=...             │ PE encoder → one vector per node             │  lpe_node, lappe, ...
                      └──────────────────────┬───────────────────────┘
                                             │ concat / add with the node embedding
                      ┌──────────────────────▼───────────────────────┐
   model=...          │ node/edge encoders → backbone → readout      │  composite(san_transformer)
                      │ → head                                       │
                      └──────────────────────┬───────────────────────┘
                                             │ predictions
                      ┌──────────────────────▼───────────────────────┐
   task (from data)   │ Task: loss, metrics, monitored metric        │  graph_regression, ...
                      └──────────────────────┬───────────────────────┘
                      ┌──────────────────────▼───────────────────────┐
   train / trainer    │ Lightning: BenchmarkModule + callbacks       │
                      │ → best checkpoint → test → components.pt     │
                      └──────────────────────────────────────────────┘
```

### 3.2 Design principles

1. **The domain is isolated in the spectral stage.** A graph and a mesh both become the
   same `SpectralData` (eigenvalues, eigenvectors, optional mass). PE encoders and
   backbones never import a dataset or check the domain, so every model works on both.
2. **Meshes get geometry-aware spectra.** The graph Laplacian of a mesh only sees
   connectivity, and its eigenvectors are distorted by sampling density (Lévy 2006). The
   `mesh_lbo` operator uses the cotangent Laplace–Beltrami operator and the lumped mass
   matrix (Vallet & Lévy 2008), solving the generalized problem `L φ = λ M φ`.
3. **The PE is its own axis, separate from the model.** SAN is the LPE encoder (`pe`) on
   a full-graph Transformer (`backbone`), not one monolithic class. This lets the
   benchmark run the grid of PE × backbone × dataset.
4. **Components are saved and loaded independently.** Node encoder, edge encoder, PE,
   backbone and head each have their own `state_dict` and metadata. A pretrained PE can be
   moved to another backbone or dataset, frozen or fine-tuned.
5. **Weights carry their meaning.** Each component's checkpoint records the
   configuration that determines what its weights mean, e.g. the spectral operator a PE
   was trained on. Loading into an incompatible run is refused with an explicit diff.
6. **Expensive, deterministic work is cached.** Eigendecompositions are computed once
   per (dataset, split, operator configuration) and reused by every model and run.
7. **Configuration is the interface.** Everything is selected and overridden from the
   command line. The full resolved configuration is saved with every run, so any result
   can be reproduced or re-evaluated.

### 3.3 Repository layout

```
spectralPEBenchmark/
├── pyproject.toml                 # package, dependencies, `spebench` entry point
├── .python-version                # 3.12
├── README.md                      # this file
├── TODO.md                        # open work, including the original-SAN reference run
├── zoo/
│   ├── zoo.yaml                   # model-zoo index (versioned)
│   └── weights/                   # zoo weight files (git-ignored)
├── src/spebench/
│   ├── registry.py                # @register(kind, name), build(kind, cfg), available()
│   ├── configs/                   # Hydra config groups (the CLI interface)
│   │   ├── train.yaml             #   root config: defaults list, paths, train, trainer
│   │   ├── dataset/               #   zinc, molhiv, pattern, cluster, synthetic
│   │   ├── spectral/              #   graph_sym, graph_comb, mesh_cotan, mesh_robust, none
│   │   ├── pe/                    #   lpe_node, lpe_edge, lappe, signnet, basisnet, none
│   │   ├── model/                 #   san
│   │   ├── fidelity/              #   none, san_code, san_paper
│   │   ├── experiment/            #   {san,signnet,basisnet}_{zinc,molhiv,pattern}
│   │   └── logger/                #   csv, wandb, none
│   ├── dataset/
│   │   ├── base.py                # DatasetBundle, DatasetInfo, InputSpec (the contract)
│   │   ├── datamodule.py          # SpectralDataModule (builder + operator + cache + loaders)
│   │   ├── graph/                 # zinc.py, molhiv.py, sbm.py, synthetic.py
│   │   └── mesh/                  # mesh dataset contract (builders: to do)
│   ├── spectral/
│   │   ├── base.py                # SpectralOperator, SpectralData, attach()
│   │   ├── graph_laplacian.py     # GraphLaplacian: sym / rw / comb, dense / sparse
│   │   ├── mesh_laplacian.py      # MeshLaplaceBeltrami: cotan / robust, mass, area norm.
│   │   └── cache.py               # SpectralDataset: on-disk spectral cache
│   ├── pe/
│   │   ├── base.py                # PEEncoder interface, random_sign_flip()
│   │   ├── lpe.py                 # NodeLPE, EdgeLPE (SAN), LapPE
│   │   └── signnet.py             # SignNet, BasisNet (Lim et al. 2023)
│   ├── models/
│   │   ├── composite.py           # CompositeModel, build_model()
│   │   ├── full_graph.py          # full_graph_pairs(): fake-edge pairs of the complete graph
│   │   ├── encoders.py            # categorical / multi-categorical / continuous, EdgeEncoder
│   │   ├── heads.py               # MLPReadout
│   │   └── backbones/
│   │       └── san_transformer.py # SAN full-graph Transformer (sparse / dense port of the DGL code)
│   ├── tasks/base.py              # regression, binary (ROC-AUC), classification, SBM tasks
│   ├── training/
│   │   ├── module.py              # BenchmarkModule (LightningModule)
│   │   └── callbacks.py           # MinLRStopping, ComponentFreezer
│   ├── checkpoints/
│   │   ├── components.py          # export / read / load components, compatibility diff
│   │   ├── meta.py                # component_meta(): the single metadata definition
│   │   ├── zoo.py                 # zoo index, resolve("zoo:<name>"), add, sha256
│   │   └── converters/san_dgl.py  # original SAN (DGL) checkpoint → components file
│   └── cli/
│       ├── main.py                # `spebench` dispatcher
│       ├── train.py               # setup(), run(), Hydra entry point
│       ├── precompute.py          # download + warm the spectral cache
│       └── evaluate.py            # re-evaluate a finished run
└── tests/                         # spectral, models, checkpoints, end-to-end training
```

Generated at run time (all git-ignored): `dataset/` (downloaded datasets), `cache/`
(spectra), `outputs/` (single runs), `multirun/` (sweeps).

### 3.4 Registry

`spebench/registry.py` maps `(kind, name)` to a class or factory function. The kinds
are `model`, `backbone`, `pe`, `encoder`, `head`, `dataset`, `spectral` and `task`.

```python
from spebench.registry import register, build

@register("pe", "lpe_node")
class NodeLPE(PEEncoder): ...

pe = build("pe", {"name": "lpe_node", "k": 10, "dim": 8})   # → NodeLPE(k=10, dim=8)
```

Rules:

* `build(kind, cfg, **extra)` instantiates `cfg["name"]` and passes every other field as
  a keyword argument, plus `extra`. The framework uses `extra` to inject values that
  come from the data, e.g. `hidden_dim` into the backbone and `in_dim`/`out_dim` into the
  head.
* **Reserved keys** are used by the framework and never passed to constructors: `name`,
  `label`, `pretrained`, `freeze`, `pretrained_strict`.
* `name: none` (or a `None` config) means *component disabled*, and `build` returns `None`.
  This is how `pe=none` and `spectral=none` work.
* Registration happens on import. `registry._ensure_loaded()` imports the packages
  `data`, `models`, `pe`, `spectral` and `tasks`, so each new module must be imported in
  its package `__init__.py`.
* `spebench list` prints the contents of the registry.

### 3.5 Data layer

**The contract** (`dataset/base.py`). A dataset builder is a registered callable that
returns a `DatasetBundle`:

```python
@dataclass
class DatasetBundle:
    train: Sequence[Data]; val: Sequence[Data]; test: Sequence[Data]
    info: DatasetInfo

@dataclass
class DatasetInfo:
    id: str                    # stable identifier, part of cache keys and checkpoint metadata
    domain: "graph" | "mesh"
    task: str                  # default task registry name, e.g. "graph_regression"
    out_dim: int               # regression targets or number of classes
    node_input: InputSpec      # how node features look
    edge_input: InputSpec | None
    extra: dict

@dataclass
class InputSpec:
    kind: "categorical" | "continuous"
    num_types: int | None      # categorical → embedding table
    dim: int | None            # continuous  → linear projection
    # multi_categorical: num_types is a list, one embedding table per column, summed
    # (OGB AtomEncoder / BondEncoder, Xavier init); fake edges get their own vector
```

Models never import datasets. They only read `DatasetInfo` to size their input encoders
and output head.

**Fields each sample must provide:**

| Domain | Required | Optional |
|---|---|---|
| graph | `x`, `edge_index`, `y` | `edge_attr` |
| mesh | `pos [N,3]`, `face [3,F]`, `edge_index` (mesh edges, both directions), `y` | `x` |

**Datasets available now:**

| Name | Builder | Description |
|---|---|---|
| `zinc` | `dataset/graph/zinc.py` | ZINC 12k subset (10k/1k/1k), constrained-solubility regression, MAE. 28 atom types, bond types {1,2,3} (type 0 is reserved for SAN's fake edges). Downloaded by PyG on first use. |
| `molhiv` | `dataset/graph/molhiv.py` | ogbg-molhiv, 41,127 molecules, official scaffold split (32,901/4,113/4,113), 2–222 atoms, 3.5 % positives. Binary graph classification, ROC-AUC. 9 atom and 3 bond columns (`multi_categorical`). Needs the `ogb` extra; about 160 MB on disk. |
| `pattern` | `dataset/graph/sbm.py` | SBM PATTERN (benchmarking-gnns), 10k/2k/2k graphs, 44–188 nodes, 2 classes, 3 node types, no edge features. Node classification, weighted accuracy. PyG `GNNBenchmarkDataset`; 88 MB download, about 2.6 GB on disk after processing. |
| `cluster` | `dataset/graph/sbm.py` | SBM CLUSTER, 10k/1k/1k graphs, 6 classes, 7 node types. Same protocol as PATTERN (builder ready, not yet run). |
| `synthetic` | `dataset/graph/synthetic.py` | Tiny random graphs, seeded, no download. `target=regression` (edges/nodes), `binary` (denser than the median) or `node` (degree above the graph mean), one per task type. Used for smoke tests and debugging. |

**`SpectralDataModule`** (`dataset/datamodule.py`) is the `LightningDataModule` used by every
run. It:

1. builds the `DatasetBundle` **eagerly**, because the model factory needs
   `DatasetInfo` before the Trainer starts;
2. builds the spectral operator and checks that it supports the dataset's domain (e.g.
   `mesh_lbo` on ZINC is rejected);
3. lazily wraps each split in a `SpectralDataset` (cache) when it is first requested;
4. returns PyG `DataLoader`s (train shuffled, val/test not).

### 3.6 Spectral stage

**Interface** (`spectral/base.py`):

```python
class SpectralOperator(ABC):
    domains: tuple[str, ...]                  # e.g. ("graph", "mesh")
    def __init__(self, k: int, eigvec_norm: str = "none", **hparams): ...
    def _compute(self, data) -> (eigvals [k_eff], eigvecs [N, k_eff], mass [N] | None)
    def __call__(self, data) -> SpectralData   # common post-processing
    def config(self) -> dict                   # cache key + checkpoint metadata
```

Common post-processing in `__call__`, applied to every operator:

* eigenvalues are made real and non-negative (`abs`, since solvers can return `-1e-16`
  for the zero eigenvalue) and sorted in ascending order, with eigenvectors reordered to
  match;
* `eigvec_norm="row"` optionally L2-normalizes every **node row** of the eigenvector
  matrix. This reproduces the public SAN code (see §4).

**Layout on the PyG `Data` object** (`attach()`). This is the layout used by SAN, so
batching is plain node concatenation:

| Field | Shape | Content |
|---|---|---|
| `data.eigvecs` | `[N, k]` | column *i* = *i*-th eigenvector; **NaN-padded** when `N < k` |
| `data.eigvals` | `[N, k]` | eigenvalues repeated on every node; NaN-padded |
| `data.mass` | `[N]` | lumped mass, only for operators that have one (meshes) |

NaN marks "this frequency does not exist for this graph". PE encoders turn it into a
mask (the LPE masks it in attention and in the sum pooling).

**Graph Laplacian** (`spectral/graph_laplacian.py`, registry name `graph_laplacian`):

| `normalization` | Operator | Used by |
|---|---|---|
| `sym` | `L = I − D^-½ A D^-½` | SAN, GT, GraphGPS LapPE |
| `rw` | `L = I − D^-1 A`, solved as the symmetric pencil `(D − A, D)` | |
| `comb` | `L = D − A` | |

* The adjacency is built unweighted from `edge_index`, symmetrized, and has its diagonal
  removed. Degrees are clipped at 1 so isolated nodes are safe (same as SAN).
* `solver`: `dense` (exact `eigh`), `sparse` (shift-invert Lanczos, `eigsh` with
  `sigma=-1e-6`), or `auto` (sparse above `sparse_threshold` nodes, default 2000).
* The operator can also run on meshes (`domains = ("graph", "mesh")`), giving the
  connectivity-only baseline for the comparison with the geometric operator.

**Mesh Laplace–Beltrami** (`spectral/mesh_laplacian.py`, registry name `mesh_lbo`):

* `weights=cotan`: `L = D − W` with `W_ij = (cot α_ij + cot β_ij)/2`, plus the
  barycentric lumped mass `M_ii = Σ (area of adjacent triangles)/3`. This needs a manifold
  mesh.
* `weights=robust`: the intrinsic Laplacian of Sharp & Crane (2020), via
  `robust-laplacian`. It works on non-manifold and poorly triangulated meshes.
* Solves the **generalized** problem `L φ = λ M φ`. The eigenvectors are therefore
  **M-orthonormal** (`φᵢᵀ M φⱼ = δᵢⱼ`), not orthonormal, and the mass is exported as
  `data.mass` so downstream code can use the correct inner product.
* `normalize_area=true` (default) rescales the shape to unit total area (`M → M / ΣM`),
  so eigenvalues are comparable across shapes of different size. On a unit-area sphere
  the eigenvalues are `l(l+1)·4π` with multiplicity `2l+1`, which is checked in the tests.
* Uses a dense generalized `eigh` below `dense_threshold` vertices (default 500) and
  shift-invert `eigsh` above it.

**Cache** (`spectral/cache.py`). `SpectralDataset(base, operator, dataset_id, split,
cache_dir)` wraps a split:

* cache key = `sha1(dataset id, split, operator.config(), CACHE_VERSION)`, first 12 hex
  characters;
* files are `cache/spectral/<dataset_id>/<split>-<hash>.pt`, plus a readable `.json`
  sidecar with the operator configuration;
* the spectra are stored compactly (`k_eff` columns) and padded to `k` when a sample is
  read (`__getitem__` clones the sample and attaches the fields);
* any change to the operator configuration (e.g. `eigvec_norm`) produces a different
  file, so stale caches are never reused. Increase `CACHE_VERSION` when the
  post-processing code changes.

### 3.7 PE encoders

**Interface** (`pe/base.py`):

```python
class PEEncoder(nn.Module, ABC):
    requires = ("eigvecs", "eigvals")    # batch fields it needs (checked at run time)
    out_dim: int
    level = "node"                       # or "edge"
    def forward(self, batch) -> Tensor   # node PE: [num_nodes, out_dim]
    # edge PE: forward(batch, src, dst) -> [num_pairs, out_dim], one per pair src -> dst
```

`CompositeModel` reads `level`. A node PE is combined with the node embedding. An edge
PE is combined with the embeddings of the real edges and, with `backbone.full_graph`, of
the fake pairs. These are generated once per batch by `models/full_graph.py` and passed
to the backbone (`fake_pairs=`), so fake edges can carry per-pair embeddings.

A PE encoder reads only the spectral fields and never the raw node features. That is
what makes its weights reusable across backbones, datasets and domains.

`random_sign_flip(eigvecs, batch, num_graphs, mode)` multiplies each eigenvector by a
random ±1, only in training mode. The `sign_flip` option of a PE selects the mode:

| `sign_flip` | Mode | Used by |
|---|---|---|
| `false` / `none` | no flipping | SAN code on ZINC (draws the signs, never applies them) |
| `true` / `graph` | an independent sign per graph and eigenvector | SAN paper, `fidelity=san_paper` |
| `batch` | one sign per eigenvector, shared by the whole batch | SAN code on MOLHIV, PATTERN, CLUSTER |

**`lpe_node`: SAN Learned Positional Encoding** (`pe/lpe.py`, `NodeLPE`):

1. For each node *j*, build the sequence of *k* pairs `(φᵢ[j], λᵢ)`, shape `[N, k, 2]`.
2. Lift each pair to `dim` with `linear_A` (`Linear(2, dim)`).
3. Run a Transformer encoder (`PE_Transformer`, no positional encoding of its own)
   **over the k frequencies**, sequence-first `[k, N, dim]`, with
   `src_key_padding_mask` hiding padded frequencies.
4. Set padded positions to zero and **sum over frequencies**, giving `[N, dim]`.

| Parameter | Default | SAN name |
|---|---|---|
| `k` | `${spectral.k}` | `m` |
| `dim` | 8 | `LPE_dim` |
| `layers` | 2 | `LPE_layers` |
| `heads` | 4 | `LPE_n_heads` |
| `ff_dim` | 2048 | PyTorch default, kept for fidelity |
| `dropout` | 0.1 | PyTorch default, kept for fidelity |
| `sign_flip` | false | set by `fidelity` |

The parameter names (`linear_A`, `PE_Transformer`) and the tensor layout match the
original code, so original weights map one-to-one.

**`lpe_edge`: SAN edge-wise LPE** (`pe/lpe.py`, `EdgeLPE`; `SAN_EdgeLPE` in the
original, SAN paper Appendix A). An **edge-level** PE (`level = "edge"`): it is called
with a list of node pairs and returns one vector per pair.

1. For the pair j → i and each frequency *k*, build the triple
   `(|φ_k[j] − φ_k[i]|, φ_k[j]·φ_k[i], λ_k)` (the "diffusion distance" and "Green
   function" terms), shape `[P, k, 3]`.
2. Apply the same `linear_A` (`Linear(3, dim)`), the Transformer over frequencies with
   padding mask, and the sum, as `lpe_node`.
3. The composite model computes it for **every attended pair**: the real edges, and with
   `backbone.full_graph` every fake pair as well. This matches the original, which builds
   the complete graph before adding the edge features. Each fake pair then carries its
   own embedding `[fake type ‖ PE_ij]` instead of the single shared fake vector.
4. With `pe_combine=concat` the **edge** embedding gets `d − dim` dims and the node
   embedding the full `d`, as in `SAN_EdgeLPE`.

Both features are invariant to the sign of each eigenvector, so sign flipping has no
effect. `sign_flip` is accepted only so that the fidelity presets apply unchanged.
Original `SAN_EdgeLPE` weights convert with the same prefix rename as the node LPE.

**Cost.** The LPE Transformer runs on (pairs × *k*) tokens instead of (nodes × *k*). The
SAN paper notes this "prevent[s] the use of large batch sizes" and reports no edge-LPE
results. Measured on Apple M5 (MPS), ZINC, `experiment=san_zinc pe=lpe_edge`, training
only:

| Setting | Time | Memory |
|---|---|---|
| faithful (`ff_dim` 2048, batch 32) | ~20 s/batch (memory thrashing) | 17.5 GB |
| faithful, `train.batch_size=8` | 443 ms/batch, ~9 min/epoch | 4.2 GB |
| `pe.ff_dim=64` (batch 32) | 220 ms/batch, ~1.1 min/epoch | 1.4 GB |
| `model.backbone.full_graph=false` (PE on real edges only) | 105 ms/batch, ~0.5 min/epoch | 1.1 GB |

With the MOLHIV and PATTERN presets, the faithful setting runs out of memory on a 24 GB
Mac. `ff_dim` 2048 is only PyTorch's default feed-forward width (the original never sets
it), so a smaller `pe.ff_dim` is the natural knob. Record it with your results, because
it changes the parameter count.

```bash
spebench train experiment=san_zinc pe=lpe_edge                       # faithful
spebench train experiment=san_zinc pe=lpe_edge pe.ff_dim=64          # practical
spebench train experiment=san_pattern pe=lpe_edge pe.dim=16 pe.layers=3 pe.ff_dim=64 train.batch_size=8
```

**`lappe`: Laplacian PE** (`LapPE`): a linear projection of the *k* eigenvectors (NaN → 0),
with sign flipping on by default. This is the simplest baseline (GT, GraphGPS).

**`signnet` / `basisnet`: SignNet and BasisNet** (`pe/signnet.py`; Lim et al., ICLR 2023).
Node PEs that are invariant *by construction* to the eigenvector symmetries, instead of
learning them from random sign flips:

```
SignNet   f(v_1..v_k) = rho( [ phi(v_i) + phi(-v_i) ]_i )        invariant to the sign of every v_i
BasisNet  f(V_1..V_l) = rho( [ phi_{d_i}(V_i V_i^T) ]_i )         invariant to any basis of every eigenspace V_i
```

Both produce per-node, per-slot embeddings `[N, k, D]` (a slot is one eigenvector for
SignNet, one eigenspace for BasisNet, in ascending eigenvalue order) and share the same
`rho`. They read only the spectral fields and `edge_index`, so like every PE they combine
with any dataset, backbone and domain.

| | SignNet | BasisNet |
|---|---|---|
| `phi` | GIN on each eigenvector separately (`phi: gin`, paper's ZINC choice), run on v and −v in one pass (`[N, 2k, c]`); `phi: mlp` is elementwise, which makes `phi(v)+phi(−v)` a function of `|v|` (ablation only) | one 2-IGN per eigenspace dimension 1..`max_multiplicity` (larger ones share the last): `ign_layers` 2→2 layers (15 basis ops), one 2→1 layer (5 ops), then a node MLP |
| Eigenspaces | not needed | grouped per graph from the eigenvalues: same space if `|λ_{i+1} − λ_i| ≤ tol·max(1, |λ_i|)` (`tol` 1e-5) |
| Eigenvalues | `use_eigvals: true` feeds λ_i to `phi` next to each entry (paper eq. 6); off by default, as in the paper's ZINC runs | `use_eigvals: true` gives λ_i to the node MLP of `phi_d` |
| Cost | O(N · 2k · width · layers) | O(Σ_g l_g · n_g² · `ign_hidden`) memory: molecules yes, large meshes no |

`rho` (`rho: sum | concat`): `sum` is MLP(Σ_i slot_i), independent of *k* (the paper's
"SignNet All" variant: all eigenvectors, best ZINC results). It does not know the order of
the frequencies unless `use_eigvals`. `concat` is MLP over the `k · phi_out` concatenation
(the paper's fixed-*k* variant). It keeps the order, but its weights are tied to *k*.

Implementation notes:

* **Masking.** Padded frequencies (graphs with fewer than *k* nodes) are zeroed after every
  layer and **excluded from the BatchNorm statistics** (`masked_batch_norm`, tested equal
  to `BatchNorm1d` on the valid entries, running statistics included). Without this, the
  statistics would depend on how much padding a batch has.
* **IGN with means.** The IGN uses means over the *n_g* valid nodes instead of sums, so
  activations do not grow with graph size; it is still exactly permutation equivariant.
* **Size chunking.** BasisNet builds the `n_g × n_g` projectors in chunks of graphs of
  similar size, each padded only to its own largest graph. Padding every projector to the
  batch maximum made MOLHIV (mostly ~25 atoms, up to 222) about 6× slower. This is exact,
  because the IGN layers treat every eigenspace independently (tested).
* **`sign_flip`** is accepted, so the fidelity presets compose, but it has no effect.

Things to know before reading results:

* **SignNet is not basis invariant.** On ZINC, 64.0 % of training graphs have an
  eigenspace of dimension > 1 (up to 9). There, SignNet's output depends on the basis the
  solver returned. This is the paper's motivation for BasisNet.
  `tests/test_signnet.py` checks both claims: BasisNet is unchanged by a random rotation
  of each eigenspace, and SignNet is changed by it.
* **BasisNet is only invariant on complete eigenspaces.** If *k* cuts an eigenspace
  (λ_k = λ_{k+1}), the truncated space is treated as a smaller eigenspace and invariance
  fails on it. This cannot be detected from *k* eigenvalues. On ZINC it happens in 10.1 %
  of training graphs with k = 8 and in 6.1 % with k = 16; with k ≥ 37 (all
  eigenvectors) never. The ZINC presets use k = 37; the MOLHIV and PATTERN presets use
  k = 16 and accept it.
* **The grouping tolerance matters.** On ZINC's full spectra, 13,451 consecutive gaps are
  < 1e-6 (true multiplicities), 12 lie in [1e-6, 1e-4) and 213 in [1e-4, 1e-3). `tol` =
  1e-5 separates the first group cleanly. Near-degenerate eigenvalues are the
  instability that SPE (Huang et al. 2024) addresses: BasisNet's hard grouping jumps when
  a gap crosses `tol`.
* **`fidelity=none`.** The SAN `row` normalization of eigenvectors is not part of
  SignNet/BasisNet. Row normalization keeps sign and basis invariance, but `V_i V_i^T` is
  then no longer a projector. The `signnet_*`/`basisnet_*` presets set `fidelity=none`.
* **Unused IGNs.** In a batch without, e.g., a 4-dimensional eigenspace, `phi_4` gets no
  gradient. That is harmless on one device; multi-GPU DDP would need
  `find_unused_parameters=True`.

Presets: `experiment={signnet,basisnet}_{zinc,molhiv,pattern}` are the `san_*` preset of
the same dataset (backbone, readout, optimizer) with only the PE swapped and
`fidelity=none`. The SAN presets themselves set LPE-only options on MOLHIV and PATTERN
(`pe.layers`, `pe.heads`), so `experiment=san_molhiv pe=signnet` is refused with a message
naming those options. On ZINC, where the preset sets no PE options, it works.

| Preset | k | `rho` | PE params | Total | SAN preset total |
|---|---|---|---|---|---|
| `signnet_zinc` | 37 (all) | sum | 69,936 | 454,097 | 454,697 |
| `basisnet_zinc` | 37 (all) | sum | 61,360 | 445,521 | 454,697 |
| `signnet_molhiv` | 16 | concat | 44,640 | 553,153 | 714,817 |
| `basisnet_molhiv` | 16 | concat | 41,680 | 550,193 | 714,817 |
| `signnet_pattern` | 16 | concat | 44,640 | 358,854 | 520,518 |
| `basisnet_pattern` | 16 | concat | 26,192 | 340,406 | 520,518 |

Training speed (Apple M5, MPS, median train step over 40 to 60 real batches; epoch =
steps × batches per epoch):

| Dataset | SAN | SignNet | BasisNet |
|---|---|---|---|
| ZINC (313 batches) | 117 ms (~0.6 min/epoch) | 338 ms (~1.8 min) | 304 ms (~1.6 min) |
| MOLHIV (515 batches) | 232 ms (~2.0 min) | 288 ms (~2.5 min) | 525 ms (~4.5 min) |
| PATTERN (625 batches) | 377 ms (~3.9 min) | 459 ms (~4.8 min) | 585 ms (~6.1 min) |

SignNet on ZINC is dominated by the 8-layer GIN over 2 × 37 slots per node. GIN
aggregates with a sparse `A @ x`. Gathering `x[src]` instead materializes
`[E, 2k, width]`, which on dense PATTERN graphs grew MPS memory to swapping on a
16 GB Mac.

On MOLHIV and PATTERN the totals are lower than SAN's. 206k of SAN's LPE parameters
are its 2048-wide feed-forward (PyTorch's default, see `lpe_edge`). Matching that
would mean inflating SignNet, so the presets do not.

The only published reference is ZINC, SignNet, 'Sparse Transformer' backbone, all
eigenvectors: 0.102 ± 0.005 MAE (paper Table 1). That backbone is SAN restricted to
real edges:

```bash
spebench train experiment=signnet_zinc model.backbone.full_graph=false model.hidden_dim=64
```

The paper reports no BasisNet result on ZINC, MOLHIV or PATTERN, and no SignNet result on
MOLHIV or PATTERN.

```bash
spebench train experiment=signnet_zinc
spebench train -m experiment=signnet_zinc,basisnet_zinc seed=41,55,13,88
spebench train experiment=basisnet_molhiv
spebench train experiment=signnet_pattern pe.use_eigvals=true      # ablation
spebench train dataset=zinc spectral.k=37 pe=signnet model=san     # by groups, no preset
```

**`none`**: no PE. Use it with `spectral=none` for a structure-only baseline.

### 3.8 Models

**`CompositeModel`** (`models/composite.py`, registry name `composite`) is the generic
"encoders + PE + backbone + readout + head" model. Most spectral-PE graph Transformers
fit this template:

```
x ──node_encoder──► h₀ ─┐
                        ├─ concat / add ─► dropout ─► backbone ─► readout ─► head ─► ŷ
batch ──pe──────► pe ───┘                       ▲
edge_attr ──edge_encoder──► e (+ fake-edge e) ──┘
```

| Option | Values | Meaning |
|---|---|---|
| `hidden_dim` | int | model width *d* |
| `pe_combine` | `concat` | node embedding has `d − pe.dim` dims and the PE is concatenated (SAN code and paper §3) |
| | `add` | PE projected to *d* (if needed) and summed |
| `in_feat_dropout` | float | dropout after combining |
| `readout` | `sum` / `mean` / `max` | graph pooling (only for graph-level tasks) |
| `backbone` | registry config | `hidden_dim` is injected |
| `head` | registry config | `in_dim = backbone.out_dim`, `out_dim = info.out_dim` injected |

The prediction **level** comes from the task: `graph` pools and then applies the head;
`node` applies the head to every node (e.g. mesh segmentation).

`components()` returns the five units that are checkpointed independently:
`node_encoder`, `edge_encoder`, `pe`, `backbone`, `head`.

**Input encoders** (`models/encoders.py`):

* node: `CategoricalEncoder` (an `nn.Embedding`) or `ContinuousEncoder` (an `nn.Linear`),
  chosen from `info.node_input`;
* edge: `EdgeEncoder` embeds real edges and provides `fake()`, the embedding used for
  non-edges in full-graph attention. For categorical edges, type 0 is the fake type, as in
  SAN. Datasets without edge features get two learned vectors (0 = fake, 1 = real).
  Continuous edge features get a linear layer plus a learned fake vector.

**Backbone interface:**

```python
forward(h [N, d], edge_index [2, E], edge_emb [E, d], fake_edge_emb [d], batch [N]) -> [N, out_dim]
# and an `out_dim` attribute
```

**`san_transformer`** (`models/backbones/san_transformer.py`). This is a port of
`layers/graph_transformer_layer.py` from the original repository. Attention covers the
**full graph** (every ordered pair *i ≠ j*), with separate projections for real edges
(`Q, K, E`) and fake edges (`Q_2, K_2, E_2`):

```
s_ij = Σ_d K[j]_d · Q[i]_d · E_ij,d / √d                         (per head)
w_ij = exp(clamp(s_ij, −5, 5)) · { 1/(1+γ)  if j→i is a real edge
                                 { γ/(1+γ)  otherwise
h_i  = Σ_j w_ij V[j] / (Σ_j w_ij + 1e-6)
```

γ → 0 recovers sparse attention on real edges only (`full_graph=false` drops the fake
branch entirely). The layer applies `O_h → residual → norm → FFN(d→2d→d) → residual →
norm`. As in the original, edge features are **not** updated between layers.

*Implementation.* The original uses DGL message passing on an explicit complete graph.
Two equivalent implementations are available, chosen by `model.backbone.attention`:

* **`sparse`** (default): the DGL computation on explicit pair lists. Real edges use
  their own edge embedding. Every other ordered pair i ≠ j of the same graph is a fake
  edge, generated per batch by `full_graph_pairs()` with O(pairs) indexing. Scores are
  gathered per pair and aggregated with `index_add_`. Memory is **O(Σ_g n_g² · d)**.
* **`dense`**: each batch padded to `[B, n_max, n_max, d]` with
  `to_dense_batch`/`to_dense_adj`. Memory is **O(B · n_max² · d)**, and with unequal
  graph sizes the padding dominates.

Both give the same result. Tests check each against an edge-by-edge reimplementation of
the DGL code, and against each other on a full model. `attention` is ignored by the
checkpoint compatibility check, since the weights are identical. In both paths
BatchNorm and the FFN run on the `[N, d]` node tensor, so padding never reaches the norm
statistics. Both are still quadratic per graph, so large meshes need a different
attention (see `TODO.md`).

Measured on Apple M5 (MPS), training only, reference presets:

| Preset | `sparse` | `dense` |
|---|---|---|
| `san_zinc` (batch 32) | 119 ms/batch, ~0.6 min/epoch, 1.1 GB | 209 ms/batch, ~1.1 min/epoch |
| `san_pattern` (batch 16) | 604 ms/batch, ~6.3 min/epoch, 5.2 GB | 1037 ms/batch, ~10.8 min/epoch |
| `san_molhiv` (batch 64, 2–222 atoms) | 373 ms/batch, ~3.2 min/epoch, 3.3 GB | out of memory (> 20 GB) |

| Parameter | Default (ZINC) | SAN name |
|---|---|---|
| `layers` | 10 | `GT_layers` |
| `heads` | 8 | `GT_n_heads` |
| `out_dim` | `${model.hidden_dim}` = 56 | `GT_out_dim` |
| `gamma` | 1e-5 | `gamma` |
| `full_graph` | true | `full_graph` |
| `dropout` | 0.0 | `dropout` |
| `layer_norm` / `batch_norm` | false / true | same |
| `residual` | true | same |
| `use_bias` | false | (fixed in the original) |

**`mlp_readout`** (`models/heads.py`): the halving MLP from SAN/benchmarking-gnns,
`in → in/2 → … → in/2^L → out` with ReLU, default `L = 2`.

**Models that don't fit the template** (e.g. Specformer, which works in the spectral
domain) register their own `model` entry with the constructor signature
`(info, pe_cfg, level, **cfg)` and a `components()` method.

### 3.9 Tasks

`tasks/base.py`. A task defines the prediction level, target extraction, loss, metrics,
and two monitored quantities, as in SAN / benchmarking-gnns:

* `monitor` / `mode`: **model selection**, the checkpoint tested at the end. SAN reports
  the test metric at the epoch of the best *validation metric*;
* `scheduler_monitor`: what ReduceLROnPlateau watches, the **validation loss** for every
  task (SAN steps its scheduler on `val_loss` for all datasets).

| Name | Level | Loss | Metric | Selection | Examples |
|---|---|---|---|---|---|
| `graph_regression` | graph | L1 | MAE | `val/loss` min (= val MAE) | ZINC |
| `graph_binary_classification` | graph | BCE on one logit | ROC-AUC | `val/rocauc` max | ogbg-molhiv |
| `graph_classification` | graph | cross-entropy | accuracy | `val/acc` max | shape classification (SHREC'11, ModelNet) |
| `node_classification` | node | cross-entropy | accuracy | `val/acc` max | mesh segmentation |
| `sbm_node_classification` | node | class-weighted cross-entropy | weighted accuracy | `val/acc` max | PATTERN, CLUSTER |

Notes on fidelity:

* **MOLHIV**: SAN puts a sigmoid in the model and uses `BCELoss`; `BCEWithLogits` on the
  logit is the same loss, computed stably. ROC-AUC over the whole split equals the OGB
  evaluator for this single-task dataset (tested against `sklearn.roc_auc_score`).
* **PATTERN / CLUSTER**: the loss weights each class by `(V − |c|) / V` within the batch,
  and the accuracy is benchmarking-gnns' `accuracy_SBM` (mean per-class recall) computed
  **per batch and averaged over batches**, so it depends on the batch size, as in the
  original. Both are tested against literal copies of the reference code. Values are in
  [0, 1]; the papers report percent.

The task defaults to `DatasetInfo.task` and can be overridden with `task=<name>`.

### 3.10 Training

**`BenchmarkModule`** (`training/module.py`) wraps any model and any task:

* logs `{train,val,test}/loss` and the task metrics per epoch;
* uses **Adam** (`lr`, `weight_decay`) and **ReduceLROnPlateau** on the validation loss
  (`lr_reduce_factor`, `lr_patience`), as in SAN and benchmarking-gnns;
* gives all parameters to the optimizer, including frozen ones (they get no gradient
  while frozen and resume training when unfrozen).

**Callbacks** (`training/callbacks.py`):

* `MinLRStopping`: stops when the learning rate drops below `train.min_lr` (the SAN
  stopping rule);
* `ComponentFreezer`: freezes components permanently (`freeze: true`) or for the first
  *N* epochs (`freeze: N`). Frozen components are also put in **eval mode**, so dropout
  and BatchNorm statistics of a pretrained component are left untouched;
* `ModelCheckpoint` saves `checkpoints/best.ckpt` (by the task's `monitor`: `val/loss`,
  `val/rocauc` or `val/acc`) and `last.ckpt`;
* `LearningRateMonitor` is active whenever a logger is.

**`spebench train`** (`cli/train.py::run`) does the following:

1. resolve the config and seed everything (`seed`);
2. `setup()`: build the datamodule, then the task, then the model, then the component
   metadata, then the module (`setup()` is shared with `evaluate`);
3. load any requested pretrained components and build the freeze schedule;
4. `trainer.fit` (stops at `max_epochs`, `max_time` (24 h default), or `min_lr`);
5. `trainer.test` on the **best validation checkpoint**. This matches SAN, which reports
   the test metric at the epoch of the best validation metric (MAE, ROC-AUC, accuracy);
6. export `components.pt` (with the best weights) and write `results.json`.

### 3.11 Checkpoints, metadata and the model zoo

**Components file** (`components.pt`, written after every run):

```python
{
  "format": 1,
  "components": {"node_encoder": state_dict, "edge_encoder": ..., "pe": ...,
                 "backbone": ..., "head": ...},
  "meta":       {"pe": {...}, "backbone": {...}, ...},   # what the weights mean
  "extra":      {"dataset": ..., "results": ..., "config": ...},
}
```

A `components.json` sidecar holds the readable `meta` and `extra`.

**Metadata** (`checkpoints/meta.py::component_meta`) is defined in one place and used by
both training and the converters, so the two always agree:

| Component | Metadata compared on load |
|---|---|
| `pe` | PE config **and the spectral operator config** (Laplacian, normalization, *k*, `eigvec_norm`) |
| `backbone` | backbone config + `hidden_dim` |
| `head` | head config, readout, dataset id, task |
| `node_encoder` | dataset id, `pe_combine` |
| `edge_encoder` | dataset id |

The PE is tied to the **spectrum** it was trained on, not to the dataset. LPE weights
trained on sym-normalized graph spectra are refused on unnormalized mesh spectra even
when the tensor shapes match, unless you opt in.

Keys that do not change what the weights mean are ignored in the comparison:
`label`, `pretrained`, `freeze`, `pretrained_strict`, `dropout`, `in_feat_dropout`,
`sign_flip`, `solver`, `sparse_threshold`, `dense_threshold`.

**Loading** (`load_component`): it compares the stored and current metadata. If they
differ, it raises `IncompatibleComponent` with a per-key diff, for example:

```
Component 'pe' from .../components.pt is incompatible with this run:
  spectral.eigvec_norm: checkpoint='row', current='none'
(set pretrained_strict=false to load anyway)
```

With `pretrained_strict=false` the mismatch is only logged as a warning. Use this for
deliberate transfer experiments (e.g. graph-trained LPE on mesh spectra).

**Model zoo** (`checkpoints/zoo.py`). `zoo/zoo.yaml` is a versioned index of named
components files; the weights live in `zoo/weights/` (git-ignored).

```yaml
san_zinc_code:
  description: SAN node-LPE on ZINC, san_code fidelity, seed 41
  file: weights/san_zinc_code.pt    # relative to zoo/
  url: null                         # optional: downloaded on first use
  sha256: 3f2a…                     # optional: verified on every use
  status: available                 # or: todo (placeholder, refuses to load)
```

A pretrained source in a config is either a **path** to a components file or
**`zoo:<name>`**. `spebench zoo add` copies a file into the zoo, computes its checksum
and registers it.

**Converters** (`checkpoints/converters/`). `san_dgl.py` converts an original SAN
(DGL) `SAN_NodeLPE` checkpoint, i.e. the `epoch_*.pkl` saved by
`main_ZINC_graph_regression.py` together with its JSON config. Our modules reuse the
original parameter names, so the conversion is a prefix rename:

| Original | Here |
|---|---|
| `embedding_h.*` | `node_encoder.embedding.*` |
| `embedding_e.*` | `edge_encoder.embedding.*` |
| `linear_A.*` | `pe.linear_A.*` |
| `PE_Transformer.*` | `pe.PE_Transformer.*` |
| `layers.*` | `backbone.layers.*` |
| `MLP_layer.*` | `head.*` |

The converter also translates the original `net_params` into our configs, to build the
metadata (`fidelity=san_code`).

### 3.12 Configuration (Hydra)

The configs ship inside the package (`src/spebench/configs/`). The root `train.yaml`:

```yaml
defaults:
  - dataset: zinc
  - spectral: graph_sym
  - pe: lpe_node
  - model: san
  - fidelity: none
  - logger: csv
  - _self_
  - experiment: null      # last: an experiment preset overrides everything above
```

**Config groups:**

| Group | Options | Selects |
|---|---|---|
| `dataset` | `zinc`, `molhiv`, `pattern`, `cluster`, `synthetic` | dataset builder and its arguments |
| `spectral` | `graph_sym`, `graph_comb`, `mesh_cotan`, `mesh_robust`, `none` | spectral operator |
| `pe` | `lpe_node`, `lpe_edge`, `lappe`, `none` | PE encoder |
| `model` | `san` | model, backbone and head |
| `fidelity` | `none`, `san_code`, `san_paper` | presets that change several groups at once (§4) |
| `experiment` | `san_zinc`, `san_molhiv`, `san_pattern` | complete, named setups (reference hyper-parameters) |
| `logger` | `csv`, `wandb`, `none` | experiment logging |

**Top-level keys:**

| Key | Default | Meaning |
|---|---|---|
| `seed` | 41 | global seed (`L.seed_everything`, workers included) |
| `task` | `null` | `null` uses `DatasetInfo.task` |
| `paths.root` | `$SPEBENCH_ROOT` or the current directory | root for everything below |
| `paths.dataset_dir` / `cache_dir` / `zoo_dir` | `<root>/dataset`, `/cache`, `/zoo` | |
| `train.batch_size` | 32 | |
| `train.num_workers` | 0 | DataLoader workers |
| `train.max_epochs` | 1000 | |
| `train.max_time` | `"00:24:00:00"` | wall-clock budget (DD:HH:MM:SS) |
| `train.lr` | 7e-4 | Adam learning rate |
| `train.weight_decay` | 0.0 | |
| `train.lr_reduce_factor` | 0.5 | ReduceLROnPlateau factor |
| `train.lr_patience` | 25 | ReduceLROnPlateau patience (epochs) |
| `train.min_lr` | 1e-6 | stop below this learning rate |
| `train.grad_clip` | `null` | gradient clipping value |
| `trainer.*` | `accelerator: auto`, `devices: 1`, `precision: 32-true`, ... | passed verbatim to `lightning.Trainer` |
| `meta.fidelity` | set by the `fidelity` group | recorded in results and checkpoints |

**Coupled values.** `pe.k` is `${spectral.k}`, so the PE always matches the number of
eigenpairs computed: `spectral.k=16` changes both. `model.backbone.out_dim` is
`${model.hidden_dim}`.

**Presets.** `fidelity/*.yaml` and `experiment/*.yaml` use `# @package _global_` and can
therefore set keys in any group. An experiment can also replace group choices with
`override /group: option`.

**`reference` keys.** A config node may carry a `reference:` block with notes about the
original implementation. It is never passed to the constructor (`RESERVED_KEYS`), but
presets can read it. Example: each dataset states how the SAN code flips eigenvector
signs on it (`dataset.reference.san_sign_flip`), and `fidelity=san_code` uses that value,
so one fidelity preset is correct on every dataset.

**Output directories:**

* single run: `outputs/<dataset>/<model.label>-<pe>/<YYYY-MM-DD_HH-MM-SS>/`
* sweep: `multirun/<timestamp>/<job number>_<overrides>/`

---

## 4. SAN in this framework

`model=san` is the composite model with the `san_transformer` backbone, `pe=lpe_node`,
`pe_combine=concat` and `readout=sum`. Three presets reproduce the `configs/*/optimized`
files of the original repository. `experiment=san_zinc`:

| | Value |
|---|---|
| Laplacian | `sym`, *k* = 10 |
| LPE | dim 8, 2 layers, 4 heads |
| Transformer | 10 layers, d = 56, 8 heads, γ = 1e-5, full graph, BatchNorm, residual, no dropout |
| Optimization | Adam, lr 7e-4, batch 32, ReduceLROnPlateau(0.5, 25), stop at lr < 1e-6, ≤ 1000 epochs, ≤ 24 h |
| Original seeds | 41, 55, 13, 88 |
| Parameters | 454,697, equal to a hand count of the original modules |

`experiment=san_molhiv` and `experiment=san_pattern`:

| | `san_molhiv` (`configs/MOLHIV/optimized`) | `san_pattern` (`configs/PATTERN/optimized`) |
|---|---|---|
| Task | graph binary classification, ROC-AUC | node classification, weighted accuracy |
| Laplacian | `sym`, *k* = 10 | `sym`, *k* = 10 |
| LPE | dim 16, 3 layers, 4 heads | dim 16, 3 layers, 4 heads |
| Transformer | 10 layers, d = 64, 4 heads, γ = 1e-6, dropout 0.01 | 4 layers, d = 80, 10 heads, γ = 1e-2, no dropout |
| Readout | sum | none (node level) |
| Input encoders | OGB atom (9 columns) / bond (3 columns) embeddings summed, separate fake-edge vector | `Embedding(3, d − 16)`; edges type 1, fake edges type 0 |
| Optimization | lr 1e-4, batch 64, ReduceLROnPlateau(0.5, 20), stop at lr < 1e-5 | lr 5e-4, batch 16, ReduceLROnPlateau(0.5, 10), stop at lr < 1e-6 |
| Reported | 77.85 ± 0.247 % ROC-AUC (10 runs, *same* seed 41) | 86.581 ± 0.037 % (seeds 41, 55, 13, 88) |
| Parameters | 714,817 | 520,518 |

The input encoders match the original modules' parameter counts exactly; the PE,
backbone and head are the same modules as on ZINC, whose count matches the original.

**Fidelity.** The public implementation and the paper disagree in ways that matter.
`fidelity` selects which one to follow:

| | `san_code` (default of every `san_*` preset) | `san_paper` |
|---|---|---|
| Eigenvectors | L2-normalized per **node row** (`F.normalize(EigVecs, p=2, dim=1)` in every `data/*.py`) | unit-norm eigenvectors from the solver |
| Random sign flipping | as the code does it on that dataset (`dataset.reference.san_sign_flip`): **off** on ZINC (computed in `train_ZINC_graph_regression.py` but never applied); **one sign per batch** on MOLHIV and PATTERN/CLUSTER | **on**, independently per graph |
| LPE combination | concatenated (`d − k` node embedding) | concatenated (paper §3) |

```bash
spebench train experiment=san_zinc                       # = fidelity=san_code
spebench train experiment=san_zinc fidelity=san_paper
spebench train experiment=san_pattern fidelity=san_paper
```

Because `eigvec_norm` is part of the spectral configuration, the two fidelities use
different cache files and produce PE checkpoints that cannot be swapped by mistake.

The original authors do not publish trained weights. The reference run needed for
weight-level parity is tracked in `TODO.md`.

---

## 5. Command reference

The `spebench` command is installed by `pip install -e .` (entry point
`spebench.cli.main:main`). Run `spebench --help` for a summary.

### `spebench train [overrides...]`

Train, select the best validation checkpoint, test, and export components. Arguments
are Hydra overrides.

```bash
# choose axes
spebench train dataset=zinc spectral=graph_sym pe=lpe_node model=san
spebench train experiment=san_zinc
spebench train experiment=san_zinc fidelity=san_paper
spebench train experiment=san_molhiv                 # needs the ogb extra
spebench train experiment=san_pattern
spebench train experiment=san_pattern dataset=cluster   # PATTERN hyper-parameters on CLUSTER
spebench train dataset=synthetic dataset.target=node    # node-level smoke test

# change values
spebench train experiment=san_zinc spectral.k=16                  # also changes pe.k
spebench train experiment=san_zinc model.backbone.layers=6 model.hidden_dim=64
spebench train experiment=san_zinc pe=lappe                       # swap the PE
spebench train experiment=san_zinc pe=none spectral=none          # no-PE baseline
spebench train experiment=san_zinc spectral=graph_comb            # different Laplacian
spebench train experiment=san_zinc train.lr=1e-3 train.batch_size=64 seed=55
spebench train experiment=san_zinc task=graph_regression

# hardware / Lightning
spebench train experiment=san_zinc trainer.accelerator=cpu
spebench train experiment=san_zinc trainer.accelerator=gpu trainer.devices=1
spebench train experiment=san_zinc trainer.precision=16-mixed
spebench train experiment=san_zinc train.num_workers=4
spebench train experiment=san_zinc trainer.fast_dev_run=true      # 1 batch each; tests the last weights (no best.ckpt)
spebench train experiment=san_zinc train.max_epochs=5 trainer.enable_progress_bar=false
spebench train experiment=san_zinc +trainer.limit_train_batches=0.1   # `+` adds a new key

# logging
spebench train experiment=san_zinc logger=wandb logger.project=my-project
spebench train experiment=san_zinc logger=none

# pretrained components (see §7)
spebench train experiment=san_zinc pe.pretrained=zoo:san_zinc_code pe.freeze=true
spebench train experiment=san_zinc pe.pretrained=path/to/components.pt pe.freeze=20
spebench train experiment=san_zinc model.backbone.pretrained=zoo:san_zinc_code
spebench train ... pe.pretrained=zoo:x pe.pretrained_strict=false

# sweeps (Hydra multirun): the cartesian product of comma-separated values
spebench train -m experiment=san_zinc seed=41,55,13,88
spebench train -m experiment=san_zinc,san_molhiv,san_pattern seed=41,55,13,88   # all three tasks
spebench train -m experiment=san_zinc pe=lpe_node,lappe fidelity=san_code,san_paper
```

Hydra flags that are useful for checking a configuration before running it:

```bash
spebench train experiment=san_zinc --cfg job          # print the composed config, don't run
spebench train experiment=san_zinc --cfg job --resolve  # with interpolations resolved
spebench train --help                                  # groups, options and defaults
```

Environment variable: `SPEBENCH_ROOT=/path` moves `dataset/`, `cache/`, `zoo/`,
`outputs/` and `multirun/` under that directory (useful on a cluster's scratch disk).

### `spebench precompute [overrides...]`

Download the dataset and warm the spectral cache without training. It takes the same
overrides as `train`; only `dataset`, `spectral` and `paths` matter.

```bash
spebench precompute experiment=san_zinc
spebench precompute experiment=san_zinc fidelity=san_paper   # the other eigvec_norm
spebench precompute dataset=zinc spectral=graph_comb spectral.k=32
spebench precompute experiment=san_molhiv
spebench precompute experiment=san_pattern
```

ZINC: about 50 s including the download, about 17 MB of cache. Spectra only (data
already downloaded) on Apple M5: PATTERN 18 s / 71 MB, MOLHIV 16 s / 61 MB.

### `spebench evaluate <run_dir> [options]`

Rebuild a finished run exactly from `<run_dir>/.hydra/config.yaml` and evaluate a
checkpoint.

| Option | Default | Meaning |
|---|---|---|
| `--ckpt` | `best` | `best`, `last`, or a path to a `.ckpt` |
| `--split` | `test` | `val` or `test` |
| `--accelerator` | `auto` | Lightning accelerator |
| `--root` | `.` | project root holding `dataset/` and `cache/` |

```bash
spebench evaluate outputs/zinc/san-lpe_node/2026-11-26_13-14-55
spebench evaluate outputs/zinc/san-lpe_node/2026-11-26_13-14-55 --ckpt last --split val
```

### `spebench list`

Print the registered components (by kind) and the options of every config group.

### `spebench zoo ...`

All subcommands accept `--zoo-dir DIR` (default: `$SPEBENCH_ROOT/zoo` or `./zoo`). Put it
before the subcommand: `spebench zoo --zoo-dir DIR list`.

```bash
spebench zoo list                                         # name, status, description
spebench zoo add <name> <components.pt> [-d "description"]
spebench zoo convert-san <epoch_N.pkl> <original_config.json> <name>
```

* `add` copies the file (and its `.json` sidecar) to `zoo/weights/<name>.pt`, computes
  its SHA-256 and registers it. It refuses to overwrite an existing available entry, but
  it can fill in a `todo` placeholder.
* `convert-san` converts an original SAN checkpoint (§3.11) and registers it.

### Development

```bash
pytest                      # all tests
pytest tests/test_models.py -k attention -q
ruff check src tests        # lint
ruff check --fix src tests
```

---

## 6. Run outputs

```
outputs/zinc/san-lpe_node/2026-11-26_13-14-55/
├── .hydra/
│   ├── config.yaml          # the composed config (used by `evaluate`)
│   ├── hydra.yaml
│   └── overrides.yaml       # exactly what was typed on the command line
├── checkpoints/
│   ├── best.ckpt            # best val/loss (Lightning checkpoint)
│   └── last.ckpt
├── logs/version_0/
│   ├── metrics.csv          # per-epoch train/val/test metrics and learning rate (logger=csv)
│   └── hparams.yaml
├── components.pt            # per-component weights + metadata (best weights)
├── components.json          # readable metadata, results and config
├── results.json             # test metrics, best val, epochs, #params, fidelity
└── train.log                # Python log of the run
```

`spebench precompute` also creates a directory under `outputs/` that contains only
`.hydra/` and `precompute.log`.

---

## 7. Workflows

**Reproduce SAN on ZINC (four seeds).**

```bash
spebench precompute experiment=san_zinc
spebench train -m experiment=san_zinc seed=41,55,13,88
spebench train -m experiment=san_zinc fidelity=san_paper seed=41,55,13,88
```

On an Apple M5 (MPS) a ZINC training epoch takes about 0.6 min (PATTERN ~6 min, MOLHIV
~3 min; see §4). Up to 1000 epochs per run, so full runs belong on a CUDA GPU.

**The three thesis benchmarks (ZINC, ogbg-molhiv, PATTERN), SAN, both fidelities.**
Graph regression, graph binary classification and node classification:

```bash
uv pip install -e ".[ogb]"
spebench precompute experiment=san_molhiv && spebench precompute experiment=san_pattern
spebench train -m experiment=san_zinc,san_molhiv,san_pattern seed=41,55,13,88
spebench train -m experiment=san_zinc,san_molhiv,san_pattern fidelity=san_paper seed=41,55,13,88
```

**Publish a trained model to the zoo and reuse its PE.**

```bash
spebench zoo add san_zinc_code outputs/zinc/san-lpe_node/<ts>/components.pt -d "SAN ZINC seed 41"
spebench train experiment=san_zinc pe.pretrained=zoo:san_zinc_code pe.freeze=true    # frozen
spebench train experiment=san_zinc pe.pretrained=zoo:san_zinc_code pe.freeze=20      # then fine-tune
spebench train experiment=san_zinc pe.pretrained=zoo:san_zinc_code                   # fine-tune from start
```

**Cross-domain transfer (graph-trained LPE on mesh spectra).** Once mesh datasets exist,
the metadata check will refuse this load because the spectral operator differs. Opt in
explicitly:

```bash
spebench train dataset=<mesh_dataset> spectral=mesh_cotan spectral.k=10 \
    pe.pretrained=zoo:san_zinc_code pe.freeze=true pe.pretrained_strict=false
```

**Compare against the original SAN weights** (once produced, see `TODO.md`):

```bash
spebench zoo convert-san epoch_XXX.pkl configs/ZINC/optimized san_zinc_original
```

The converted entry holds the full model (all five components). To evaluate it directly,
load every component in a run with `fidelity=san_code` and zero training epochs. A
dedicated `evaluate --components` option is on the to-do list.

---

## 8. Extending the framework

Every extension follows the same three steps: write a module, register it, add a
config file. Run `spebench list` to check it was picked up.

### A dataset

```python
# src/spebench/dataset/mesh/shrec.py
from spebench.dataset.base import DatasetBundle, DatasetInfo, InputSpec
from spebench.registry import register

@register("dataset", "shrec11")
def build_shrec11(root: str, max_vertices: int = 1000) -> DatasetBundle:
    ...  # load, decimate, center; each Data has pos, face, edge_index, y
    info = DatasetInfo(id=f"shrec11_v{max_vertices}", domain="mesh",
                       task="graph_classification", out_dim=30,
                       node_input=InputSpec("continuous", dim=3), edge_input=None)
    return DatasetBundle(train, val, test, info)
```

Import it in `dataset/mesh/__init__.py`, then add `configs/dataset/shrec11.yaml`
(`name: shrec11`, `root: ${paths.dataset_dir}`, ...). Put every preprocessing option that
changes the samples into `DatasetInfo.id`, because the id is part of the cache key.

### A PE encoder

```python
# src/spebench/pe/signnet.py
from spebench.pe.base import PEEncoder
from spebench.registry import register

@register("pe", "signnet")
class SignNet(PEEncoder):
    requires = ("eigvecs", "eigvals")
    def __init__(self, k: int, dim: int, ...):
        super().__init__(out_dim=dim)
    def forward(self, batch):          # -> [num_nodes, dim]
        ...
```

Import it in `pe/__init__.py` and add `configs/pe/signnet.yaml` with `k: ${spectral.k}`,
`pretrained: null`, `freeze: false`, `pretrained_strict: true`.

### A backbone

Register an `nn.Module` as `"backbone"` with an `out_dim` attribute and
`forward(h, edge_index, edge_emb, fake_edge_emb, batch) -> [N, out_dim]`. The composite
model injects `hidden_dim`. Add a `configs/model/<name>.yaml` that uses it.

### A model that is not "PE + backbone"

Register a `"model"` whose constructor is `(info, pe_cfg, level, **cfg)`, whose
`forward(batch)` returns predictions, and which has a `components()` method returning
`{name: module}` so checkpoints work. Add its fields to `checkpoints/meta.py` if it has
components other than the standard five.

### A spectral operator

Subclass `SpectralOperator`, declare `domains`, pass every option that affects the
output to `super().__init__(k, eigvec_norm, **hparams)` (so it ends up in the cache key
and the metadata), and implement `_compute(data)` returning float64
`(eigvals, eigvecs, mass_or_None)`. Register it as `"spectral"` and add a config.

### A task

Subclass `Task`, set `level`, implement `loss` and `metrics(prefix)` (a
`torchmetrics.MetricCollection`), and override `target`, `monitor` or `mode` if needed.
Register it as `"task"`.

---

## 9. Testing

| File | What it checks |
|---|---|
| `tests/test_spectral.py` | path-graph spectrum in closed form; dense vs. sparse solvers for `sym`/`rw`/`comb`; SAN row normalization; NaN padding layout; cotangent LBO on a unit-area icosphere (λ = l(l+1)·4π, multiplicities 1/3/5, M-orthonormality); dense vs. sparse mesh solver; cache round-trip and key separation |
| `tests/test_models.py` | dense and sparse SAN attention vs. an edge-by-edge reimplementation of the original DGL code; sparse = dense on a full model; edge LPE vs. a transcription of the original `SAN_EdgeLPE.forward` + `add_edge_laplace_feats` (incl. padded frequencies), its sign invariance, layout (full-width nodes, narrower edges), sparse = dense and batch independence with per-pair fake embeddings; `full_graph_pairs` (with excluded edges); predictions independent of batch composition; ZINC parameter count; LPE ignores padded frequencies; sign flipping only in training; `none`/`graph`/`batch` sign-flip modes; multi-categorical encoders (incl. graphs without edges) |
| `tests/test_tasks.py` | SBM weighted loss and `accuracy_SBM` vs. literal copies of the SAN / benchmarking-gnns code; batch-averaged accuracy; MOLHIV BCE = SAN's sigmoid + `BCELoss`, ROC-AUC = `sklearn.roc_auc_score` (the OGB evaluator) |
| `tests/test_checkpoints.py` | export/load round-trip; refusal (and opt-in override) on an `eigvec_norm` mismatch; SAN DGL converter (node and edge LPE) on a state dict with the original key names; zoo `add`/`resolve`/`todo` |
| `tests/test_signnet.py` | eigenspace grouping (C_6); SignNet sign invariance (sum/concat); BasisNet invariance to random rotations of each eigenspace (C_8) and SignNet *not*; permutation equivariance; batch independence and padding; masked BN = `BatchNorm1d` on valid entries (incl. running stats) and padding-independent in training; 2-IGN layers equivariant and padding-safe; size chunking exact |
| `tests/test_train_smoke.py` | full Hydra → train → test → export on `synthetic`, for regression, binary graph classification and SBM node classification; reloading a frozen PE leaves its weights unchanged; all experiment and fidelity presets compose correctly (incl. the per-dataset `san_code` sign flip); CLI multirun |

The tests need no network access and no GPU.

---

## 10. Status and limitations

| Area | Status |
|---|---|
| Graph pipeline, ZINC, SAN node-LPE, LapPE | working, tested |
| Mesh spectral operators (`mesh_lbo` cotan / robust) | working, tested; **no mesh datasets yet** |
| SAN edge LPE | working, tested; no full runs yet |
| Dense attention on large meshes | O(B·n²·d) memory, needs a chunked or sparse variant |
| Original SAN weights | not published; reference run postponed (`TODO.md`) |
| SignNet, BasisNet | working, tested; presets for ZINC / MOLHIV / PATTERN; no full runs yet |
| Other PEs (PEG, SPE, Specformer, MagLap, GPSE, NAPE, RWSE) | to do |
| Results aggregation across seeds, dashboard | to do |

See `TODO.md` for the detailed list.

### References

* Kreuzer et al., *Rethinking Graph Transformers with Spectral Attention*, NeurIPS 2021, and github.com/DevinKreuzer/SAN.
* Dwivedi & Bresson, *A Generalization of Transformer Networks to Graphs*, 2021.
* Lévy, *Laplace–Beltrami Eigenfunctions: Towards an Algorithm that "Understands" Geometry*, SMI 2006.
* Vallet & Lévy, *Spectral Geometry Processing with Manifold Harmonics*, Eurographics 2008.
* Sharp & Crane, *A Laplacian for Nonmanifold Triangle Meshes*, SGP 2020.
* Rampášek et al., *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS), NeurIPS 2022.
