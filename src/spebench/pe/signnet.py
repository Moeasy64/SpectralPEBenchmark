"""SignNet and BasisNet (Lim et al., "Sign and Basis Invariant Networks for Spectral Graph
Representation Learning", ICLR 2023; github.com/cptq/SignNet-BasisNet).

Both are node-level PE encoders of the form

    SignNet   f(v_1..v_k)  = rho( [ phi(v_i) + phi(-v_i) ]_i )                   (paper eq. 5/6)
    BasisNet  f(V_1..V_l)  = rho( [ phi_{d_i}(V_i V_i^T) ]_i )                    (paper eq. 7/8)

and share the same aggregator ``rho`` (:class:`Rho`), which sees a tensor of per-node,
per-slot embeddings ``[N, k, D]`` plus a slot mask. A slot is one eigenvector (SignNet) or
one eigenspace (BasisNet), in ascending eigenvalue order.

* SignNet is invariant to the sign of every eigenvector. It is *not* invariant to a change
  of basis inside an eigenspace of dimension > 1 (64 % of ZINC graphs have one).
* BasisNet is invariant to O(d_1) x ... x O(d_l) (sign invariance is the case d = 1), as
  long as every eigenspace is complete, i.e. ``k`` does not cut one in half: see
  :func:`eigenspaces`.

Both read only the spectral fields and the graph connectivity (``edge_index``, used by
the GIN ``phi`` of SignNet), never node features, so they work on any dataset, either
domain and with any backbone. Padded frequencies (graphs with fewer than k nodes) are
masked everywhere, including in the batch-norm statistics.
"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from spebench.pe.base import PEEncoder, sign_flip_mode
from spebench.registry import register

RHO_MODES = ("sum", "concat")


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


def masked_batch_norm(bn: nn.Module | None, x: Tensor, mask: Tensor) -> Tensor:
    """BatchNorm over the entries where ``mask`` is True only (``x[..., C]``, ``mask`` =
    ``x.shape[:-1]``). Padded slots/nodes stay 0 and do not bias the statistics."""
    if bn is None:
        return x
    # Same result as ``bn(x[mask])`` scattered back (incl. running statistics), computed with
    # masked sums: boolean gather/scatter is slow on MPS (2.5x on a SignNet ZINC step).
    m = mask.unsqueeze(-1).to(x.dtype)
    dims = tuple(range(x.dim() - 1))
    if bn.training:
        cnt = m.sum()
        if cnt < 2:  # BatchNorm cannot normalize a single sample
            return x * m
        mean = (x * m).sum(dims) / cnt
        var = ((x - mean) ** 2 * m).sum(dims) / cnt  # biased, as BatchNorm in training
        if bn.track_running_stats:
            with torch.no_grad():
                bn.num_batches_tracked += 1
                mom = bn.momentum if bn.momentum is not None else 1.0 / float(bn.num_batches_tracked)
                bn.running_mean.mul_(1 - mom).add_(mom * mean)
                bn.running_var.mul_(1 - mom).add_(mom * var * cnt / (cnt - 1))
    else:
        mean, var = bn.running_mean, bn.running_var
    y = (x - mean) * torch.rsqrt(var + bn.eps)
    if bn.affine:
        y = y * bn.weight + bn.bias
    return y * m


class MaskedMLP(nn.Module):
    """Linear -> [BN] -> ReLU -> ... -> Linear on the last dim, BN over valid entries."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int, batch_norm: bool):
        super().__init__()
        if layers < 1:
            raise ValueError("an MLP needs at least one layer")
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(dims))
        self.bns = nn.ModuleList(
            nn.BatchNorm1d(b) if batch_norm else nn.Identity() for b in dims[1:-1]
        )
        self.batch_norm = batch_norm

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                x = masked_batch_norm(self.bns[i] if self.batch_norm else None, x, mask)
                x = F.relu(x)
        return x


class GINPhi(nn.Module):
    """GIN (Xu et al. 2019) run independently on every slot: ``x [N, S, C]``.

    The S slots (2k: each eigenvector and its negation) are an extra batch dimension, so
    one message-passing step aggregates all of them at once. Messages stay inside a graph,
    and a padded slot is padded on every node of its graph, so padding cannot leak into
    valid slots; it is only excluded from the BN statistics and zeroed after each layer.
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int, batch_norm: bool):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        self.mlps = nn.ModuleList(
            MaskedMLP(a, hidden, b, 2, batch_norm) for a, b in pairwise(dims)
        )
        self.bns = nn.ModuleList(
            nn.BatchNorm1d(b) if batch_norm else nn.Identity() for b in dims[1:-1]
        )
        self.batch_norm = batch_norm

    def forward(self, x: Tensor, edge_index: Tensor, mask: Tensor) -> Tensor:
        keep = mask.unsqueeze(-1).to(x.dtype)
        # Sum aggregation as a sparse A[dst, src] @ x: gathering x[src] would materialize
        # [E, 2k, width] (~600 MB per layer on a PATTERN batch: dense graphs, 2k = 32 slots).
        n = x.size(0)
        A = torch.sparse_coo_tensor(
            edge_index.flip(0), torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype),
            (n, n), check_invariants=False,  # indices come from edge_index: always in range
        ).coalesce()
        for i, mlp in enumerate(self.mlps):
            agg = torch.sparse.mm(A, x.reshape(n, -1)).view_as(x)
            x = mlp(x + agg, mask)  # eps = 0 (GIN-0)
            if i < len(self.mlps) - 1:
                x = F.relu(masked_batch_norm(self.bns[i] if self.batch_norm else None, x, mask))
            x = x * keep
        return x


class ElementwisePhi(nn.Module):
    """``phi`` = MLP applied to each node entry alone (no graph). Note: then
    phi(v)+phi(-v) is an even function of each v_j, i.e. a function of |v_j|: this is the
    "abs" baseline of the paper, kept as an ablation and for graphs without edges."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int, batch_norm: bool):
        super().__init__()
        self.mlp = MaskedMLP(in_dim, hidden, out_dim, layers, batch_norm)

    def forward(self, x: Tensor, edge_index: Tensor, mask: Tensor) -> Tensor:
        return self.mlp(x, mask) * mask.unsqueeze(-1).to(x.dtype)


PHIS = {"gin": GINPhi, "mlp": ElementwisePhi}


class Rho(nn.Module):
    """Aggregator over the slots of each node: ``z [N, k, D]`` -> ``[N, out_dim]``.

    ``sum``: MLP(sum of the valid slots). Independent of k and of the number of slots of
        each graph; this is the paper's "SignNet All" variant (all eigenvectors, best ZINC
        results). Without eigenvalues it does not know which frequency a slot came from.
    ``concat``: MLP(concatenation of the k slots, padded slots = 0), the paper's fixed-k
        variant. Keeps the frequency order; ties the weights to k.
    """

    def __init__(
        self, mode: str, slots: int, in_dim: int, hidden: int, out_dim: int, layers: int,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        if mode not in RHO_MODES:
            raise ValueError(f"rho must be one of {RHO_MODES}, got {mode!r}")
        self.mode = mode
        first = slots * in_dim if mode == "concat" else in_dim
        self.mlp = MaskedMLP(first, hidden, out_dim, layers, batch_norm)

    def forward(self, z: Tensor, slot_mask: Tensor) -> Tensor:
        z = z * slot_mask.unsqueeze(-1).to(z.dtype)
        h = z.flatten(1) if self.mode == "concat" else z.sum(1)
        return self.mlp(h, torch.ones(h.size(0), dtype=torch.bool, device=h.device))


# --------------------------------------------------------------------------------------
# Common PE plumbing
# --------------------------------------------------------------------------------------


class _InvariantPE(PEEncoder):
    """Shared input handling. ``sign_flip`` is accepted (so the fidelity presets compose)
    but has no effect: both encoders are sign invariant by construction."""

    def __init__(self, k: int, dim: int, sign_flip: bool | str) -> None:
        super().__init__(out_dim=dim)
        self.k = k
        self.sign_flip = sign_flip_mode(sign_flip)  # ignored

    def _inputs(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
        """-> eigvecs [N, k] (NaN -> 0), eigvals [N, k] (NaN -> 0), valid [N, k]."""
        self.check_batch(batch)
        V, lam = batch.eigvecs, batch.eigvals
        if V.size(1) != self.k:
            raise ValueError(f"{type(self).__name__} built for k={self.k}, batch has k={V.size(1)}")
        valid = ~torch.isnan(V)
        return V.nan_to_num(0.0), lam.nan_to_num(0.0), valid


# --------------------------------------------------------------------------------------
# SignNet
# --------------------------------------------------------------------------------------


@register("pe", "signnet")
class SignNet(_InvariantPE):
    """SignNet node PE: ``rho([phi(v_i, lambda_i) + phi(-v_i, lambda_i)]_i)``.

    Args:
        k: number of eigenvectors (= ``spectral.k``; set it >= the largest graph for "All").
        dim: output size of the PE.
        phi: ``gin`` (paper, ZINC) or ``mlp`` (elementwise; equivalent to an |v| feature).
        phi_layers, phi_hidden, phi_out: depth / width / output size of phi.
        rho: ``sum`` or ``concat`` (see :class:`Rho`); rho_layers, rho_hidden: its MLP.
        use_eigvals: feed lambda_i to phi next to each entry of v_i (paper eq. 6). Off in
            the paper's ZINC experiments.
        batch_norm: BN inside phi and rho (masked).
        sign_flip: ignored (sign invariant).
    """

    def __init__(
        self,
        k: int,
        dim: int,
        phi: str = "gin",
        phi_layers: int = 4,
        phi_hidden: int = 64,
        phi_out: int = 16,
        rho: str = "sum",
        rho_layers: int = 2,
        rho_hidden: int = 64,
        use_eigvals: bool = False,
        batch_norm: bool = True,
        sign_flip: bool | str = False,
    ) -> None:
        super().__init__(k, dim, sign_flip)
        if phi not in PHIS:
            raise ValueError(f"phi must be one of {list(PHIS)}, got {phi!r}")
        self.use_eigvals = use_eigvals
        self.phi = PHIS[phi](1 + int(use_eigvals), phi_hidden, phi_out, phi_layers, batch_norm)
        self.rho = Rho(rho, k, phi_out, rho_hidden, dim, rho_layers, batch_norm)

    def forward(self, batch: Batch) -> Tensor:
        V, lam, valid = self._inputs(batch)
        x = V.unsqueeze(-1)  # [N, k, 1]: each eigenvector is one scalar channel per node
        if self.use_eigvals:
            x = torch.cat((x, lam.unsqueeze(-1)), dim=-1)
        neg = torch.cat((-x[..., :1], x[..., 1:]), dim=-1)  # flip v, keep lambda
        both = torch.cat((x, neg), dim=1)  # [N, 2k, c]: one phi pass for v and -v
        h = self.phi(both, batch.edge_index, torch.cat((valid, valid), dim=1))
        h = h[:, : self.k] + h[:, self.k :]  # phi(v) + phi(-v)
        return self.rho(h, valid)


# --------------------------------------------------------------------------------------
# BasisNet
# --------------------------------------------------------------------------------------


def eigenspaces(eigvals: Tensor, tol: float) -> tuple[Tensor, Tensor]:
    """Group the (ascending) eigenvalues of each graph into eigenspaces.

    Two consecutive eigenvalues are in the same eigenspace when
    ``|lambda_{i+1} - lambda_i| <= tol * max(1, |lambda_i|)`` (relative above 1, so the
    same ``tol`` works for normalized Laplacians in [0, 2] and for mesh spectra).

    Args:
        eigvals: ``[B, k]`` per-graph eigenvalues, NaN-padded at the end.
    Returns:
        slot ``[B, k]``: eigenspace index of each eigenvector within its graph (-1 = pad);
        mult ``[B, k]``: dimension of eigenspace ``j`` of each graph (0 = no such space).

    Caveat: only the first k eigenpairs exist here. If ``lambda_k == lambda_{k+1}`` the last
    eigenspace is incomplete and BasisNet is *not* basis invariant on it (it cannot be
    detected from k eigenvalues). Use k >= the number of nodes, or check with
    ``spebench``'s multiplicity statistics (README).
    """
    valid = ~torch.isnan(eigvals)
    ev = eigvals.nan_to_num(0.0)
    new = torch.ones_like(valid)
    gap = (ev[:, 1:] - ev[:, :-1]).abs()
    new[:, 1:] = gap > tol * ev[:, :-1].abs().clamp(min=1.0)
    slot = (new & valid).long().cumsum(1) - 1
    slot = slot.masked_fill(~valid, -1)
    mult = torch.zeros_like(slot).scatter_add_(1, slot.clamp(min=0), valid.long())
    return slot, mult


class Equiv2to2(nn.Module):
    """Linear permutation-equivariant layer R^{n x n x C} -> R^{n x n x C'} (Maron et al. 2019,
    the 15 basis operations), with means instead of sums so the scale does not grow with n.

    ``x [S, n, n, C]`` is zero outside the ``n_s x n_s`` valid block of each item.
    """

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(15, cin, cout) * math.sqrt(2.0 / (15 * cin)))
        self.bias = nn.Parameter(torch.zeros(cout))
        self.bias_diag = nn.Parameter(torch.zeros(cout))

    def forward(self, x: Tensor, nv: Tensor) -> Tensor:
        W = self.weight
        n = x.size(1)
        nv1 = nv.view(-1, 1, 1)
        diag = x.diagonal(dim1=1, dim2=2).transpose(1, 2)  # [S, n, C]
        rows = x.sum(2) / nv1  # mean over j of x_ij
        cols = x.sum(1) / nv1  # mean over i of x_ij
        sdiag = diag.sum(1) / nv.view(-1, 1)  # [S, C]
        sall = x.sum((1, 2)) / (nv * nv).view(-1, 1)

        out = x @ W[0] + x.transpose(1, 2) @ W[1]
        on_diag = (diag @ W[2] + rows @ W[3] + cols @ W[4]
                   + (sdiag @ W[5] + sall @ W[6] + self.bias_diag).unsqueeze(1))
        by_row = diag @ W[7] + rows @ W[8] + cols @ W[9]  # out_ij depends on i
        by_col = diag @ W[10] + rows @ W[11] + cols @ W[12]  # out_ij depends on j
        glob = sdiag @ W[13] + sall @ W[14] + self.bias
        eye = torch.eye(n, device=x.device, dtype=x.dtype).view(1, n, n, 1)
        return (out + eye * on_diag.unsqueeze(2) + by_row.unsqueeze(2) + by_col.unsqueeze(1)
                + glob.view(-1, 1, 1, glob.size(-1)))


class Equiv2to1(nn.Module):
    """Linear permutation-equivariant layer R^{n x n x C} -> R^{n x C'} (5 basis operations:
    diagonal, row mean, column mean, mean of the diagonal, mean of all entries)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(5, cin, cout) * math.sqrt(2.0 / (5 * cin)))
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x: Tensor, nv: Tensor) -> Tensor:
        W = self.weight
        nv1 = nv.view(-1, 1, 1)
        diag = x.diagonal(dim1=1, dim2=2).transpose(1, 2)
        rows = x.sum(2) / nv1
        cols = x.sum(1) / nv1
        sdiag = diag.sum(1) / nv.view(-1, 1)
        sall = x.sum((1, 2)) / (nv * nv).view(-1, 1)
        glob = sdiag @ W[3] + sall @ W[4] + self.bias
        return diag @ W[0] + rows @ W[1] + cols @ W[2] + glob.unsqueeze(1)


class IGNPhi(nn.Module):
    """phi_d for BasisNet: 2-IGN from a projector ``P = V V^T`` to node features.

    ``ign_layers`` 2->2 layers (ReLU), one 2->1 layer, then a node MLP that optionally also
    sees the eigenvalue of the eigenspace. With ``ign_layers=0`` this is the cheap variant of
    the paper's App. K.3 (no matrix-to-matrix layers); note that it then only sees diag(P),
    the row means of P and global means, which for a 1-dim eigenspace is close to |v|.
    """

    def __init__(
        self, hidden: int, out_dim: int, ign_layers: int, mlp_layers: int, use_eigvals: bool,
        batch_norm: bool,
    ) -> None:
        super().__init__()
        ch = [1] + [hidden] * ign_layers
        self.eq2 = nn.ModuleList(Equiv2to2(a, b) for a, b in pairwise(ch))
        self.to1 = Equiv2to1(ch[-1], hidden)
        self.use_eigvals = use_eigvals
        self.mlp = MaskedMLP(hidden + int(use_eigvals), hidden, out_dim, mlp_layers, batch_norm)

    def ign(self, P: Tensor, mask: Tensor) -> Tensor:
        """IGN part, ``P [S, n, n]`` -> ``[S, n, hidden]``. Items never interact (no BN), so
        it can be run on any split of the eigenspaces with the same result."""
        nv = mask.sum(1).clamp(min=1).to(P.dtype)  # [S] valid nodes of each item
        m2 = (mask.unsqueeze(2) & mask.unsqueeze(1)).unsqueeze(-1).to(P.dtype)
        x = P.unsqueeze(-1)
        for layer in self.eq2:
            x = F.relu(layer(x, nv)) * m2
        return F.relu(self.to1(x, nv)) * mask.unsqueeze(-1).to(P.dtype)

    def node_mlp(self, h: Tensor, mask: Tensor, lam: Tensor) -> Tensor:
        """Node MLP (masked BN over all items at once), ``[S, n, hidden]`` -> ``[S, n, out]``."""
        if self.use_eigvals:
            h = torch.cat((h, lam.view(-1, 1, 1).expand(-1, h.size(1), 1)), dim=-1)
        return self.mlp(h, mask) * mask.unsqueeze(-1).to(h.dtype)

    def forward(self, P: Tensor, mask: Tensor, lam: Tensor) -> Tensor:
        return self.node_mlp(self.ign(P, mask), mask, lam)


@register("pe", "basisnet")
class BasisNet(_InvariantPE):
    """BasisNet node PE: ``rho([phi_{d_i}(V_i V_i^T)]_i)`` over the eigenspaces V_i.

    Eigenspaces are found per graph from the eigenvalues (:func:`eigenspaces`). There is
    one IGN per multiplicity 1..``max_multiplicity``; larger eigenspaces share the last one.
    (Any function of V V^T is basis invariant, so sharing does not break invariance; the
    separate phi_d of the paper only add capacity. The trace input still tells the IGN d.)

    Cost: one dense ``n_g x n_g x ign_hidden`` tensor per eigenspace and IGN layer, i.e.
    O(sum_g l_g n_g^2 ign_hidden) memory: fine on molecules, prohibitive on large meshes.

    Args:
        k, dim, rho, rho_layers, rho_hidden, use_eigvals, batch_norm, sign_flip: as SignNet.
        ign_layers: number of 2->2 IGN layers (0 = only the 2->1 layer).
        ign_hidden: IGN channels; phi_layers, phi_out: node MLP after the IGN.
        max_multiplicity: number of separate phi_d.
        tol: relative eigenvalue tolerance for grouping eigenvectors into eigenspaces.
    """

    #: eigenspaces are processed in chunks of graphs with sizes in the same 8-node bin
    SIZE_BIN = 8

    def __init__(
        self,
        k: int,
        dim: int,
        ign_layers: int = 2,
        ign_hidden: int = 16,
        phi_layers: int = 2,
        phi_out: int = 16,
        max_multiplicity: int = 4,
        tol: float = 1e-5,
        rho: str = "sum",
        rho_layers: int = 2,
        rho_hidden: int = 64,
        use_eigvals: bool = False,
        batch_norm: bool = True,
        sign_flip: bool | str = False,
    ) -> None:
        super().__init__(k, dim, sign_flip)
        if max_multiplicity < 1:
            raise ValueError("max_multiplicity must be >= 1")
        self.tol = tol
        self.max_multiplicity = max_multiplicity
        self.phis = nn.ModuleList(
            IGNPhi(ign_hidden, phi_out, ign_layers, phi_layers, use_eigvals, batch_norm)
            for _ in range(max_multiplicity)
        )
        self.phi_out = phi_out
        self.rho = Rho(rho, k, phi_out, rho_hidden, dim, rho_layers, batch_norm)

    def forward(self, batch: Batch) -> Tensor:
        V, _, _ = self._inputs(batch)
        N, k = V.shape
        node_batch = getattr(batch, "batch", None)
        if node_batch is None:
            node_batch = torch.zeros(N, dtype=torch.long, device=V.device)
        B = int(getattr(batch, "num_graphs", 1) or 1)
        ptr = getattr(batch, "ptr", None)
        first = ptr[:-1] if ptr is not None else torch.zeros(1, dtype=torch.long, device=V.device)
        graph_vals = batch.eigvals[first]  # [B, k], NaN-padded

        slot, mult = eigenspaces(graph_vals, self.tol)
        Vd, node_mask = to_dense_batch(V, node_batch, batch_size=B)  # [B, n, k]
        n = Vd.size(1)

        # one eigenspace per (graph, slot) present in the batch
        b_idx, i_idx = (slot >= 0).nonzero(as_tuple=True)  # every valid eigenvector
        key = b_idx * k + slot[b_idx, i_idx]
        spaces, inv = torch.unique(key, return_inverse=True)  # sorted: graph, then eigenvalue
        S = spaces.numel()
        sb, ss = spaces // k, spaces % k
        lam = torch.zeros(S, device=V.device, dtype=V.dtype).scatter(0, inv, graph_vals[b_idx, i_idx])
        bucket = mult[sb, ss].clamp(max=self.max_multiplicity) - 1
        smask = node_mask[sb]  # [S, n]
        size = smask.sum(1)  # nodes of each eigenspace's graph

        # Projectors P = V_i V_i^T are built and run through the IGN in chunks of similar
        # graph size, each padded only to its own largest graph: padding everything to the
        # batch maximum costs O(S * n_max^2), e.g. 50x more on MOLHIV (25 vs 222 nodes).
        # Exact: the IGN layers treat every eigenspace independently.
        hid = self.phis[0].to1.bias.numel()
        h = torch.zeros(S, n, hid, device=V.device, dtype=V.dtype)
        size_bin = (size + self.SIZE_BIN - 1) // self.SIZE_BIN
        for d in bucket.unique().tolist():
            for sbin in size_bin[bucket == d].unique().tolist():
                sel = ((bucket == d) & (size_bin == sbin)).nonzero(as_tuple=True)[0]
                m = int(size[sel].max())
                local = torch.full((S,), -1, dtype=torch.long, device=V.device)
                local[sel] = torch.arange(sel.numel(), device=V.device)
                e = (local[inv] >= 0).nonzero(as_tuple=True)[0]  # eigenvectors of these spaces
                vecs = Vd[b_idx[e], :m, i_idx[e]]  # [E', m]
                P = torch.zeros(sel.numel(), m, m, device=V.device, dtype=V.dtype)
                P = P.index_add(0, local[inv[e]], vecs.unsqueeze(2) * vecs.unsqueeze(1))
                hc = self.phis[d].ign(P, smask[sel, :m])
                h = h.index_copy(0, sel, F.pad(hc, (0, 0, 0, n - m)))

        out = torch.zeros(S, n, self.phi_out, device=V.device, dtype=V.dtype)
        for d in bucket.unique().tolist():
            sel = (bucket == d).nonzero(as_tuple=True)[0]
            out = out.index_copy(0, sel, self.phis[d].node_mlp(h[sel], smask[sel], lam[sel]))

        # back to nodes: [N, k slots, phi_out], slot j = j-th eigenspace of the node's graph
        Z = torch.zeros(B, k, n, self.phi_out, device=V.device, dtype=V.dtype)
        Z = Z.index_put((sb, ss), out)
        slot_valid = torch.zeros(B, k, dtype=torch.bool, device=V.device)
        slot_valid[sb, ss] = True
        z = Z.transpose(1, 2)[node_mask]  # [N, k, phi_out]
        return self.rho(z, slot_valid[node_batch])
