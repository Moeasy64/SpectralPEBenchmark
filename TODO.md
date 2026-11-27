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

- [ ] Edge LPE (`SAN_EdgeLPE`): relative PE over all node pairs from |φ_i - φ_j|, φ_i·φ_j, λ.
- [ ] Full ZINC reproduction (reported 0.139 ± 0.006 MAE) for both fidelities.
      Our port has 454,697 parameters, equal to a hand count of the original modules.
      Speed: ~70 s/epoch on Apple M5 (MPS), so a full run (up to 1000 epochs / 24 h)
      belongs on the lab GPU.
- [x] Model selection matches the original: SAN reports the test MAE at the epoch of best
      validation MAE; we test the best `val/loss` checkpoint (= val MAE with the L1 loss).
- [ ] PATTERN / CLUSTER (node classification), MOLHIV / MOLPCBA.

## Meshes

- [ ] Choose the 3D task(s) (to be provided): classification (SHREC'11, ModelNet meshes),
      segmentation (HumanSeg, COSEG), correspondence (FAUST).
- [ ] Mesh dataset builders in `dataset/mesh/` (loading, decimation to a bounded vertex
      count, centering, `edge_index` from faces).
- [ ] Scalable attention for N ≫ 100: chunked/sparse `san_transformer` (dense
      [B, N, N, d] does not fit for thousands of vertices).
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
