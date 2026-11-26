"""Graph Laplacians (connectivity only)."""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from torch_geometric.data import Data

from spebench.registry import register
from spebench.spectral.base import SpectralOperator

NORMALIZATIONS = ("sym", "rw", "comb")


@register("spectral", "graph_laplacian")
class GraphLaplacian(SpectralOperator):
    """Eigenpairs of a graph Laplacian built from ``edge_index``.

    Args:
        normalization: ``sym``  L = I - D^-1/2 A D^-1/2  (SAN, GT, GraphGPS LapPE)
                       ``rw``   L = I - D^-1 A, solved as the symmetric pencil (D - A, D)
                       ``comb`` L = D - A
        solver: ``dense`` (numpy/scipy eigh, exact, fine for small graphs), ``sparse``
            (shift-invert Lanczos, for large graphs), or ``auto`` (sparse above
            ``sparse_threshold`` nodes).

    Edges are treated as unweighted and the adjacency is symmetrized. Degrees are clipped
    at 1 so isolated nodes do not divide by zero (same as SAN).
    """

    domains = ("graph", "mesh")

    def __init__(
        self,
        k: int,
        normalization: str = "sym",
        solver: str = "auto",
        sparse_threshold: int = 2000,
        eigvec_norm: str = "none",
    ) -> None:
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if solver not in ("dense", "sparse", "auto"):
            raise ValueError("solver must be dense, sparse or auto")
        super().__init__(
            k,
            eigvec_norm,
            normalization=normalization,
            solver=solver,
            sparse_threshold=sparse_threshold,
        )
        self.normalization = normalization
        self.solver = solver
        self.sparse_threshold = sparse_threshold

    def _compute(self, data: Data):
        n = int(data.num_nodes)
        ei = data.edge_index.cpu().numpy()
        a = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
        a = ((a + a.T) > 0).astype(np.float64)
        a.setdiag(0)
        a.eliminate_zeros()
        deg = np.asarray(a.sum(axis=1)).ravel().clip(min=1.0)

        if self.normalization == "sym":
            d_inv_sqrt = sp.diags(deg**-0.5)
            lap = sp.eye(n) - d_inv_sqrt @ a @ d_inv_sqrt
            mass = None
        else:  # comb and rw share D - A; rw adds D as the mass of the pencil
            lap = sp.diags(deg) - a
            mass = sp.diags(deg) if self.normalization == "rw" else None

        k_eff = min(self.k, n)
        use_sparse = self.solver == "sparse" or (
            self.solver == "auto" and n > self.sparse_threshold
        )
        if use_sparse and k_eff < n - 1:
            vals, vecs = spla.eigsh(lap.tocsc(), k=k_eff, M=mass, sigma=-1e-6, which="LM")
        else:
            lap_d = lap.toarray()
            if mass is None:
                vals, vecs = np.linalg.eigh(lap_d)
            else:
                vals, vecs = sla.eigh(lap_d, mass.toarray())
            vals, vecs = vals[:k_eff], vecs[:, :k_eff]
        # The rw pencil's mass (degrees) is a property of this Laplacian, not a geometric
        # area, so it is not exported as ``data.mass``.
        return vals, vecs, None
