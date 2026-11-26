"""Domain-specific spectral operators -> one domain-agnostic ``SpectralData``.

This is the only stage of the pipeline that knows whether a sample is a graph or a
mesh. Every operator returns the same structure, so PE encoders and backbones never
depend on the domain:

    graph:  L = I - D^-1/2 A D^-1/2 (or other normalizations), standard eigenproblem
    mesh:   cotangent Laplace-Beltrami L and lumped mass M,   L phi = lambda M phi

Layout attached to a PyG ``Data`` object (SAN layout, so batching is plain node
concatenation):

    data.eigvecs : [N, k]  float, column i = i-th eigenvector, NaN-padded if N < k
    data.eigvals : [N, k]  float, eigenvalues repeated on every node, NaN-padded
    data.mass    : [N]     float, only for operators with a mass matrix (meshes)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

EIGVEC_NORMS = ("none", "row")


@dataclass
class SpectralData:
    eigvals: Tensor  # [k_eff], ascending
    eigvecs: Tensor  # [N, k_eff]
    mass: Tensor | None = None  # [N]; eigvecs are M-orthonormal when present

    def __post_init__(self) -> None:
        if self.eigvecs.dim() != 2 or self.eigvecs.size(1) != self.eigvals.numel():
            raise ValueError(
                f"eigvecs {tuple(self.eigvecs.shape)} incompatible with eigvals "
                f"{tuple(self.eigvals.shape)}"
            )


class SpectralOperator(ABC):
    """Computes the first ``k`` eigenpairs of a domain-specific Laplacian.

    Args:
        k: number of eigenpairs to keep (smallest eigenvalues first).
        eigvec_norm: post-processing of the eigenvector matrix.
            ``none`` keeps the solver output (unit-norm, or M-orthonormal columns);
            ``row`` L2-normalizes each *node row*, as the public SAN code does
            (``F.normalize(EigVecs, p=2, dim=1)`` in ``data/molecules.py``).
    """

    #: domains this operator can be applied to ("graph", "mesh")
    domains: ClassVar[tuple[str, ...]] = ()

    def __init__(self, k: int, eigvec_norm: str = "none", **hparams: Any) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if eigvec_norm not in EIGVEC_NORMS:
            raise ValueError(f"eigvec_norm must be one of {EIGVEC_NORMS}, got {eigvec_norm!r}")
        self.k = k
        self.eigvec_norm = eigvec_norm
        self.hparams = {"k": k, "eigvec_norm": eigvec_norm, **hparams}

    @abstractmethod
    def _compute(self, data: Data) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return (eigvals [k_eff], eigvecs [N, k_eff], mass [N] or None) as float64."""

    def __call__(self, data: Data) -> SpectralData:
        vals, vecs, mass = self._compute(data)
        vals = np.abs(np.real(vals))  # solvers may return -1e-16 for the zero eigenvalue
        order = np.argsort(vals, kind="stable")
        vals, vecs = vals[order], vecs[:, order]
        vecs_t = torch.from_numpy(np.ascontiguousarray(vecs)).float()
        if self.eigvec_norm == "row":
            vecs_t = torch.nn.functional.normalize(vecs_t, p=2, dim=1, eps=1e-12)
        return SpectralData(
            eigvals=torch.from_numpy(vals).float(),
            eigvecs=vecs_t,
            mass=None if mass is None else torch.from_numpy(mass).float(),
        )

    def config(self) -> dict[str, Any]:
        """Everything that determines the output; used as cache key and checkpoint metadata."""
        return {"name": getattr(type(self), "_registry_name", type(self).__name__), **self.hparams}


def attach(data: Data, spec: SpectralData, k: int) -> Data:
    """Write ``spec`` onto ``data`` in the padded per-node layout described above."""
    n, k_eff = spec.eigvecs.shape
    eigvecs = torch.full((n, k), float("nan"))
    eigvals = torch.full((k,), float("nan"))
    kk = min(k, k_eff)
    eigvecs[:, :kk] = spec.eigvecs[:, :kk]
    eigvals[:kk] = spec.eigvals[:kk]
    data.eigvecs = eigvecs
    data.eigvals = eigvals.unsqueeze(0).expand(n, k).contiguous()
    if spec.mass is not None:
        data.mass = spec.mass
    return data
