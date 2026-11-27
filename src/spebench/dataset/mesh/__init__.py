"""Mesh datasets (not implemented yet).

A mesh dataset builder must return a ``DatasetBundle`` whose samples carry
``pos [N, 3]``, ``face [3, F]``, ``edge_index`` (mesh edges, both directions) and ``y``,
with ``DatasetInfo.domain = "mesh"``. Preprocessing such as decimation/remeshing to a
bounded vertex count and centering belongs in the builder, *before* the spectral
operator runs (full attention is O(N^2) in the number of vertices).

See ``TODO.md`` for the candidate datasets (classification, segmentation, correspondence).
"""
