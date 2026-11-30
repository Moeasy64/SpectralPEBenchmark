"""SignNet / BasisNet: the symmetries they claim, padding/masking, and the IGN layers."""

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_undirected

from spebench.pe.signnet import BasisNet, Equiv2to1, Equiv2to2, SignNet, eigenspaces
from spebench.spectral import attach
from spebench.spectral.graph_laplacian import GraphLaplacian

SIGN_KW = {"phi_layers": 2, "phi_hidden": 16, "phi_out": 8, "rho_hidden": 16}
BASIS_KW = {"ign_layers": 2, "ign_hidden": 8, "phi_out": 8, "rho_hidden": 16}


def _graph(edge_index: torch.Tensor, n: int, k: int) -> Data:
    data = Data(x=torch.zeros(n, dtype=torch.long), edge_index=edge_index, num_nodes=n)
    return attach(data, GraphLaplacian(k=k, solver="dense")(data), k=k)


def random_graph(n: int, k: int, p: float = 0.5) -> Data:
    upper = torch.triu(torch.rand(n, n) < p, diagonal=1).nonzero().t()
    return _graph(to_undirected(upper, num_nodes=n), n, k)


def cycle(n: int, k: int) -> Data:
    """C_n: every non-extreme eigenvalue has multiplicity 2."""
    src = torch.arange(n)
    return _graph(to_undirected(torch.stack((src, (src + 1) % n)), num_nodes=n), n, k)


def permuted(data: Data, perm: torch.Tensor) -> Data:
    """Relabel node perm[i] -> i (same graph, same eigenvectors with permuted rows)."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    out = data.clone()
    out.edge_index = inv[data.edge_index]
    out.eigvecs, out.eigvals, out.x = data.eigvecs[perm], data.eigvals[perm], data.x[perm]
    return out


def rotate_eigenspaces(data: Data, tol: float = 1e-5) -> Data:
    """Replace the basis of every eigenspace by a random orthonormal one (V_i -> V_i Q_i)."""
    slot, _ = eigenspaces(data.eigvals[:1], tol)
    V = data.eigvecs.clone()
    for s in range(int(slot.max()) + 1):
        cols = (slot[0] == s).nonzero().flatten()
        Q, _ = torch.linalg.qr(torch.randn(cols.numel(), cols.numel()))
        V[:, cols] = V[:, cols] @ Q
    out = data.clone()
    out.eigvecs = V
    return out


def test_eigenspaces_grouping():
    # C_6, L_sym eigenvalues: 0, .5, .5, 1.5, 1.5, 2 ; padded to k = 8
    vals = cycle(6, 8).eigvals[:1]
    slot, mult = eigenspaces(vals, 1e-5)
    assert slot[0].tolist() == [0, 1, 1, 2, 2, 3, -1, -1]
    assert mult[0].tolist() == [1, 2, 2, 1, 0, 0, 0, 0]


@pytest.mark.parametrize("rho", ["sum", "concat"])
def test_signnet_sign_invariant(rho):
    pe = SignNet(k=8, dim=4, rho=rho, use_eigvals=True, **SIGN_KW).eval()
    g = Batch.from_data_list([random_graph(7, 8), random_graph(5, 8)])
    flipped = g.clone()
    flipped.eigvecs = g.eigvecs * (torch.randint(0, 2, (1, 8)) * 2 - 1)
    torch.testing.assert_close(pe(g), pe(flipped))


def test_basisnet_basis_invariant_and_signnet_is_not():
    g = cycle(8, 8)  # complete spectrum, three 2-dim eigenspaces
    assert int(eigenspaces(g.eigvals[:1], 1e-5)[1].max()) == 2
    rot = rotate_eigenspaces(g)
    basis = BasisNet(k=8, dim=4, use_eigvals=True, **BASIS_KW).eval()
    torch.testing.assert_close(
        basis(Batch.from_data_list([g])), basis(Batch.from_data_list([rot])), atol=1e-5, rtol=1e-4
    )
    # the same rotation changes SignNet's output: it is only sign invariant
    sign = SignNet(k=8, dim=4, **SIGN_KW).eval()
    a, b = sign(Batch.from_data_list([g])), sign(Batch.from_data_list([rot]))
    assert not torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("cls, kw", [(SignNet, SIGN_KW), (BasisNet, BASIS_KW)])
def test_permutation_equivariant(cls, kw):
    pe = cls(k=6, dim=4, **kw).eval()
    g = random_graph(6, 6)
    perm = torch.randperm(6)
    out = pe(Batch.from_data_list([g]))
    out_p = pe(Batch.from_data_list([permuted(g, perm)]))
    torch.testing.assert_close(out_p, out[perm], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cls, kw", [(SignNet, SIGN_KW), (BasisNet, BASIS_KW)])
def test_batch_independent_and_finite_with_padding(cls, kw):
    pe = cls(k=10, dim=4, **kw).eval()
    graphs = [random_graph(n, 10) for n in (3, 9, 5, 12)]  # 3 of them padded (n < k)
    together = pe(Batch.from_data_list(graphs))
    alone = torch.cat([pe(Batch.from_data_list([g])) for g in graphs])
    assert torch.isfinite(together).all()
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cls, kw", [(SignNet, SIGN_KW), (BasisNet, BASIS_KW)])
def test_padding_does_not_touch_batchnorm_statistics(cls, kw):
    """With rho=sum the weights do not depend on k: the same weights on the same graphs
    padded to k=6 or k=16 must give the same output, in training mode too (batch stats)."""
    small, big = cls(k=6, dim=4, **kw), cls(k=16, dim=4, **kw)
    big.load_state_dict(small.state_dict())
    graphs = [random_graph(n, 6) for n in (4, 6, 5)]
    padded = [g.clone() for g in graphs]
    for g in padded:
        g.eigvecs = torch.nn.functional.pad(g.eigvecs, (0, 10), value=float("nan"))
        g.eigvals = torch.nn.functional.pad(g.eigvals, (0, 10), value=float("nan"))
    small.train(), big.train()
    torch.testing.assert_close(
        small(Batch.from_data_list(graphs)), big(Batch.from_data_list(padded)), atol=1e-5, rtol=1e-4
    )


def test_ign_layers_equivariant_and_padding_safe():
    torch.manual_seed(1)
    l22, l21 = Equiv2to2(3, 5), Equiv2to1(3, 5)
    n = 6
    x = torch.randn(1, n, n, 3)
    nv = torch.tensor([float(n)])
    perm = torch.randperm(n)
    xp = x[:, perm][:, :, perm]
    torch.testing.assert_close(l22(xp, nv), l22(x, nv)[:, perm][:, :, perm])
    torch.testing.assert_close(l21(xp, nv), l21(x, nv)[:, perm])
    # zero-padding the matrix to 9 x 9 leaves the valid block unchanged
    pad = torch.zeros(1, 9, 9, 3)
    pad[:, :n, :n] = x
    torch.testing.assert_close(l22(pad, nv)[:, :n, :n], l22(x, nv))
    torch.testing.assert_close(l21(pad, nv)[:, :n], l21(x, nv))


def test_sign_flip_option_is_accepted_and_ignored():
    pe = SignNet(k=6, dim=4, sign_flip="batch", **SIGN_KW)
    g = Batch.from_data_list([random_graph(6, 6)])
    pe.train()
    torch.manual_seed(0)
    a = pe(g)
    torch.manual_seed(1)
    torch.testing.assert_close(a, pe(g))


def test_basisnet_size_chunking_is_exact(monkeypatch):
    """Projectors are processed in chunks of similar graph size; the result must equal one
    chunk padded to the largest graph (training mode, so BN statistics are compared too)."""
    pe = BasisNet(k=12, dim=4, use_eigvals=True, **BASIS_KW).train()
    g = Batch.from_data_list([random_graph(n, 12) for n in (3, 30, 5, 17, 9)])
    monkeypatch.setattr(BasisNet, "SIZE_BIN", 1)
    chunked = pe(g)
    monkeypatch.setattr(BasisNet, "SIZE_BIN", 10_000)
    torch.testing.assert_close(chunked, pe(g), atol=1e-5, rtol=1e-4)


def test_masked_batch_norm_matches_batchnorm_on_valid_entries():
    from spebench.pe.signnet import masked_batch_norm

    x = torch.randn(7, 5, 3)
    mask = torch.rand(7, 5) < 0.6
    ref, ours = torch.nn.BatchNorm1d(3), torch.nn.BatchNorm1d(3)
    ours.load_state_dict(ref.state_dict())
    for mode in ("train", "eval"):
        ref.train(mode == "train"), ours.train(mode == "train")
        expected = torch.zeros_like(x)
        expected[mask] = ref(x[mask])
        torch.testing.assert_close(masked_batch_norm(ours, x, mask), expected)
        torch.testing.assert_close(ours.running_mean, ref.running_mean)
        torch.testing.assert_close(ours.running_var, ref.running_var)
