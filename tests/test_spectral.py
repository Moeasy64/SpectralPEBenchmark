import math

import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from spebench.spectral import SpectralDataset, attach
from spebench.spectral.graph_laplacian import GraphLaplacian
from spebench.spectral.mesh_laplacian import MeshLaplaceBeltrami

from .conftest import icosphere


def path_graph(n: int) -> Data:
    ei = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
    return Data(edge_index=to_undirected(ei), num_nodes=n)


def test_sym_laplacian_path_graph_spectrum():
    n = 7
    spec = GraphLaplacian(k=n, normalization="sym")(path_graph(n))
    expected = np.sort(1 - np.cos(np.pi * np.arange(n) / (n - 1)))
    np.testing.assert_allclose(spec.eigvals.numpy(), expected, atol=1e-5)
    gram = spec.eigvecs.T @ spec.eigvecs
    torch.testing.assert_close(gram, torch.eye(n), atol=1e-5, rtol=0)


@pytest.mark.parametrize("normalization", ["sym", "comb", "rw"])
def test_dense_and_sparse_solvers_agree(normalization):
    torch.manual_seed(0)
    n = 60
    ei = to_undirected(torch.randint(0, n, (2, 200)))
    ei = torch.cat([ei, to_undirected(torch.stack([torch.arange(n - 1), torch.arange(1, n)]))], 1)
    data = Data(edge_index=ei, num_nodes=n)
    dense = GraphLaplacian(k=8, normalization=normalization, solver="dense")(data)
    sparse = GraphLaplacian(k=8, normalization=normalization, solver="sparse")(data)
    torch.testing.assert_close(dense.eigvals, sparse.eigvals, atol=1e-4, rtol=1e-4)


def test_row_normalization_matches_san_code():
    spec = GraphLaplacian(k=4, eigvec_norm="row")(path_graph(6))
    torch.testing.assert_close(spec.eigvecs.norm(dim=1), torch.ones(6), atol=1e-5, rtol=0)


def test_attach_pads_small_graphs_with_nan():
    data = attach(path_graph(3), GraphLaplacian(k=10)(path_graph(3)), k=10)
    assert data.eigvecs.shape == (3, 10) and data.eigvals.shape == (3, 10)
    assert torch.isnan(data.eigvecs[:, 3:]).all() and not torch.isnan(data.eigvecs[:, :3]).any()
    assert torch.isnan(data.eigvals[:, 3:]).all()
    assert (data.eigvals[0] == data.eigvals[2]).logical_or(torch.isnan(data.eigvals[0])).all()


def test_cotan_lbo_sphere_harmonics():
    """Unit-area sphere: lambda_l = l(l+1) * 4*pi with multiplicity 2l+1."""
    v, f = icosphere(3)
    data = Data(pos=torch.tensor(v), face=torch.tensor(f.T))
    spec = MeshLaplaceBeltrami(k=9, normalize_area=True)(data)
    lam = spec.eigvals.numpy()
    assert abs(lam[0]) < 1e-3
    np.testing.assert_allclose(lam[1:4], 2 * 4 * math.pi, rtol=0.02)
    np.testing.assert_allclose(lam[4:9], 6 * 4 * math.pi, rtol=0.03)
    # M-orthonormal eigenvectors
    m = spec.mass.double()
    gram = spec.eigvecs.double().T @ (m[:, None] * spec.eigvecs.double())
    torch.testing.assert_close(gram, torch.eye(9, dtype=torch.float64), atol=1e-3, rtol=0)
    assert spec.mass.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_cotan_sparse_matches_dense():
    v, f = icosphere(3)  # 642 vertices
    data = Data(pos=torch.tensor(v), face=torch.tensor(f.T))
    dense = MeshLaplaceBeltrami(k=6, dense_threshold=10_000)(data)
    sparse = MeshLaplaceBeltrami(k=6, dense_threshold=10)(data)
    torch.testing.assert_close(dense.eigvals[1:], sparse.eigvals[1:], rtol=1e-3, atol=1e-3)


def test_cache_roundtrip(tmp_path):
    base = [path_graph(n) for n in (3, 5, 8)]
    op = GraphLaplacian(k=4)
    ds1 = SpectralDataset(base, op, "paths", "train", tmp_path)
    assert ds1.path is not None and ds1.path.exists()
    ds2 = SpectralDataset(base, op, "paths", "train", tmp_path)
    for a, b in zip(ds1, ds2):
        torch.testing.assert_close(a.eigvecs, b.eigvecs, equal_nan=True)
    # different operator config -> different cache file
    ds3 = SpectralDataset(base, GraphLaplacian(k=4, eigvec_norm="row"), "paths", "train", tmp_path)
    assert ds3.path != ds1.path
