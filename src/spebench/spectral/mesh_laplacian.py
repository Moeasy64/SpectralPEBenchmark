"""Geometry-aware Laplace-Beltrami operators for triangle meshes.

The combinatorial graph Laplacian of a mesh only sees connectivity, so its eigenvectors
are distorted by the sampling density (Levy 2006). The cotangent discretization of the
Laplace-Beltrami operator together with a lumped mass matrix gives the generalized
eigenproblem of Vallet & Levy (2008):

    L phi = lambda M phi,     phi_i^T M phi_j = delta_ij

so eigenvectors are M-orthonormal, not orthonormal; the mass is exported as
``data.mass`` so that downstream code can use the correct inner product.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from torch_geometric.data import Data

from spebench.registry import register
from spebench.spectral.base import SpectralOperator


def cotan_laplacian(verts: np.ndarray, faces: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """Positive semi-definite cotangent Laplacian and barycentric lumped mass.

    Args:
        verts: [N, 3] float vertex positions.
        faces: [F, 3] int triangle indices.
    Returns:
        (L [N, N] sparse, mass [N]) with L = D - W, W_ij = (cot a_ij + cot b_ij) / 2.
    """
    n = verts.shape[0]
    rows, cols, vals = [], [], []
    for c in range(3):  # corner c is opposite edge (i, j)
        i, j, o = faces[:, (c + 1) % 3], faces[:, (c + 2) % 3], faces[:, c]
        e1, e2 = verts[i] - verts[o], verts[j] - verts[o]
        cross = np.linalg.norm(np.cross(e1, e2), axis=1)
        cot = np.einsum("ij,ij->i", e1, e2) / np.maximum(cross, 1e-12)
        rows += [i, j]
        cols += [j, i]
        vals += [0.5 * cot, 0.5 * cot]
    w = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    lap = sp.diags(np.asarray(w.sum(axis=1)).ravel()) - w

    areas = 0.5 * np.linalg.norm(
        np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]),
        axis=1,
    )
    mass = np.zeros(n)
    for c in range(3):
        np.add.at(mass, faces[:, c], areas / 3.0)
    return lap.tocsr(), mass


@register("spectral", "mesh_lbo")
class MeshLaplaceBeltrami(SpectralOperator):
    """Laplace-Beltrami eigenpairs of a triangle mesh (``data.pos``, ``data.face``).

    Args:
        weights: ``cotan`` (classic DEC/FEM discretization, needs a manifold mesh) or
            ``robust`` (Sharp & Crane 2020 intrinsic Laplacian, works on non-manifold
            meshes; requires the ``mesh`` extra: ``pip install -e .[mesh]``).
        normalize_area: rescale the mesh to unit total area before solving, so that
            eigenvalues are comparable across shapes of different size.
        dense_threshold: below this vertex count use a dense generalized eigh.
    """

    domains = ("mesh",)

    def __init__(
        self,
        k: int,
        weights: str = "cotan",
        normalize_area: bool = True,
        dense_threshold: int = 500,
        eigvec_norm: str = "none",
    ) -> None:
        if weights not in ("cotan", "robust"):
            raise ValueError("weights must be cotan or robust")
        super().__init__(
            k,
            eigvec_norm,
            weights=weights,
            normalize_area=normalize_area,
            dense_threshold=dense_threshold,
        )
        self.weights = weights
        self.normalize_area = normalize_area
        self.dense_threshold = dense_threshold

    def _compute(self, data: Data):
        if getattr(data, "pos", None) is None or getattr(data, "face", None) is None:
            raise ValueError("mesh_lbo needs data.pos [N, 3] and data.face [3, F]")
        verts = data.pos.detach().cpu().double().numpy()
        faces = data.face.detach().cpu().long().numpy().T  # PyG stores faces as [3, F]

        if self.weights == "cotan":
            lap, mass = cotan_laplacian(verts, faces)
        else:
            import robust_laplacian

            lap, m = robust_laplacian.mesh_laplacian(verts, faces)
            mass = np.asarray(m.diagonal()).ravel()

        if self.normalize_area:  # area A -> 1:  L is scale-invariant in 2D, M scales by 1/A
            mass = mass / mass.sum()

        n = verts.shape[0]
        k_eff = min(self.k, n)
        if n <= self.dense_threshold or k_eff >= n - 1:
            vals, vecs = sla.eigh(lap.toarray(), np.diag(mass))
            vals, vecs = vals[:k_eff], vecs[:, :k_eff]
        else:
            vals, vecs = spla.eigsh(
                lap.tocsc(), k=k_eff, M=sp.diags(mass).tocsc(), sigma=-1e-8, which="LM"
            )
        return vals, vecs, mass
