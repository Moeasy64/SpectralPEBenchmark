# TODO

## Original SAN reference run  (postponed)

The authors of SAN (github.com/DevinKreuzer/SAN) do not publish trained weights: the
repository has no releases and no checkpoint files (checked 2026-11-26). To compare our
port against the original:

- [ ] Set up the original environment on a CUDA machine (DGL 0.5.3, see its
      `requirements.txt`); macOS is not a practical target for it.
- [ ] Train `python main_ZINC_graph_regression.py --config configs/ZINC/optimized` for
      seeds 41, 55, 13, 88; keep the `epoch_*.pkl` of each run and the config.
- [ ] Convert: `spebench zoo convert-san <epoch.pkl> configs/ZINC/optimized san_zinc_original`
      (the converter is tested only on synthetic key sets so far).
- [ ] Parity check: same ZINC test MAE when evaluated in `spebench` with
      `fidelity=san_code`; then compare to our own training with the same seeds.
- [ ] Optionally ask the authors whether they still have the paper checkpoints.
- [ ] `spebench evaluate --components <file|zoo:name>`: evaluate a full components file
      (e.g. converted original weights) directly, without a training run.

## SAN port

- [x] Edge LPE (`SAN_EdgeLPE`, `pe=lpe_edge`): relative PE over all attended pairs from
      |φ_i - φ_j|, φ_i·φ_j, λ; tested against the original forward.
- [ ] Edge LPE runs: the SAN paper reports none (too costly). Decide the protocol
      (faithful `ff_dim` 2048 with small batches on the lab GPU, or `pe.ff_dim=64`).
- [ ] Full ZINC reproduction (reported 0.139 ± 0.006 MAE) for both fidelities.
      Our port has 454,697 parameters, equal to a hand count of the original modules.
      Speed (sparse attention, Apple M5 MPS): ~0.6 min/epoch training, so a full run
      (up to 1000 epochs / 24 h) belongs on the lab GPU.
- [x] Model selection matches the original: SAN reports the test MAE at the epoch of best
      validation MAE; we test the best `val/loss` checkpoint (= val MAE with the L1 loss).
- [x] ogbg-molhiv and PATTERN: builders, tasks (ROC-AUC, SBM weighted loss/accuracy),
      `san_molhiv` / `san_pattern` presets, per-dataset `san_code` sign flip.
- [ ] Full runs: MOLHIV (reported 77.85 ± 0.247 % ROC-AUC) and PATTERN (86.581 ±
      0.037 %) for both fidelities, on the lab GPU.
- [ ] CLUSTER: builder and config are in place but never downloaded or run; check that
      PyG's x is the 7-type one-hot assumed in `dataset/graph/sbm.py`, and add the
      `san_cluster` preset from `configs/CLUSTER/optimized`.
- [ ] MOLPCBA (multi-task average precision) if needed later.

## SignNet / BasisNet

- [x] `pe=signnet`, `pe=basisnet` (Lim et al. 2023), presets `{signnet,basisnet}_{zinc,molhiv,pattern}`
      = the SAN preset with only the PE swapped; invariance, equivariance and masking tests.
- [ ] Full runs (4 seeds) on the lab GPU; ZINC reference: SignNet All + Sparse Transformer
      0.102 +- 0.005 (`model.backbone.full_graph=false model.hidden_dim=64`).
- [ ] Ablations: `rho=sum|concat`, `use_eigvals`, k (8 / 16 / all), `phi=mlp` (= |v|),
      BasisNet `ign_layers` 0 vs 2, `max_multiplicity`.
- [ ] MOLHIV / PATTERN with k = 16 cut eigenspaces for BasisNet: measure how often
      (as done for ZINC: 10.1 % at k = 8, 6.1 % at k = 16) and decide whether to raise k.
- [ ] Other backbones from the paper (GatedGCN, PNA, GINE) to compare with Table 1 directly.
- [ ] Meshes: BasisNet's O(n^2) projectors do not scale to thousands of vertices; SignNet
      does (linear in N).
- [ ] Decouple the san_* presets from LPE options (move `pe.dim/layers/heads` into per-dataset
      PE configs) so `experiment=san_molhiv pe=<any>` composes.

## Meshes

- [ ] 3D datasets: probably **ShapeNetPart** and **SURREAL** to start with; the precise
      references (versions, splits, tasks, metrics) will come from the supervisor.
- [ ] Mesh dataset builders in `dataset/mesh/` (loading, decimation to a bounded vertex
      count, centering, `edge_index` from faces).
- [ ] Scalable attention for N ≫ 1000: the `sparse` SAN attention removes batch padding
      but is still O(n²) per graph, which does not fit meshes with thousands of vertices
      (options: sparse-only γ = 0, kNN/radius fake edges, linear attention as in WIRE).
- [ ] Eigenvalue scale: graph `sym` spectra lie in [0, 2], mesh LBO spectra are
      unbounded; define the normalization used for cross-domain PE transfer.
- [ ] Optional descriptors on top of `SpectralData`: HKS / WKS.

## Other PEs (related works)

- [ ] SignNet / BasisNet, PEG, SPE, Specformer, MagLap, GPSE (pretrained weights are
      published), NAPE, RWSE.
- [ ] WIRE (Reid et al. 2025, "Rotary Position Encodings for Graphs"): RoPE rotations of
      queries and keys driven by the m lowest Laplacian eigenvectors (r_i = [u_k[i]], or
      u_k[i]/sqrt(lambda_k)); compatible with linear attention (Performer).
      Design note: WIRE acts *inside* attention, not as a node vector added to the input,
      so it does not fit `PEEncoder`; it needs an attention hook in the backbone that
      rotates q/k from `data.eigvecs` (e.g. a `rotary` option on `san_transformer`, or a
      GPS/Performer backbone as in the paper).
      Reference numbers: GraphGPS benchmarks (MNIST, CIFAR10, PATTERN, CLUSTER, MOLHIV,
      MOLPCBA, ppa, code2, Peptides, PascalVOC-SP, MalNet-Tiny) with Performers; point
      clouds with a kNN-graph (k=20) Laplacian, m=10: ModelNet40 93.4, ShapeNet 93.2.

## Infrastructure

- [ ] Results aggregation script (multirun → mean ± std table).
- [ ] Optional Streamlit dashboard on top of the registry (dropdowns → `spebench train`).
