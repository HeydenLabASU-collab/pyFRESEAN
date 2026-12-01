"""Block diagonalization of a FRESEAN matrix in a ``C_n`` basis.

The ensemble symmetry ``D(g) C D(g)ᵀ = C`` holds for the converged
correlation matrix, not for a matrix estimated from a finite trajectory.
The matrix that does obey it is the group average

    A[C] = (1/|G|) Σ_g D(g) C D(g)ᵀ,

which is the orthogonal projection of ``C`` onto the matrices that
commute with every ``D(g)``. Schur's lemma puts ``A[C]`` into independent
blocks, one ``m_Γ × m_Γ`` block per irrep, repeated ``d_Γ`` times. The
modes returned here are the eigenvectors of ``A[C(ω)]``, labelled by
irrep. They are not, in general, eigenvectors of the raw ``C(ω)``.

For ``C_n`` those blocks are the diagonal Fourier sectors of the copy
matrix. With the beads regrouped into copies and each copy's Cartesian
components rotated by ``R_pᵀ``,

    c_q = (1/n) Σ_{p,p'} ω^{q(p - p')} C_rot[p, p'],

``q = 0 … n-1``. Sectors ``q`` and ``n - q`` are conjugates, so each
pair is diagonalized once and lifted to two real partners. The cost per
frequency is the Fourier transform of the copy blocks, ``O(n (3N)²)``,
plus one Hermitian eigenproblem of size ``3N/n`` per sector. A dense
``(3N)³`` similarity and a dense ``(3N)³`` eigenproblem are both avoided,
and there is no fallback to a full diagonalization: the blocks are exact
for ``A[C]`` whether or not the sampled matrix is symmetric.

How far the sample is from the symmetry is

    ε(ω) = ‖C - A[C]‖_F / ‖C‖_F = sqrt(1 - ‖A[C]‖_F² / ‖C‖_F²),

with ``‖A[C]‖_F² = Σ_q ‖c_q‖_F²``. ``ε = 0`` means the sample already
commutes with the group. A nonzero ``ε`` mixes sampling noise with any
real symmetry breaking; it is reported next to the modes rather than
used to accept or reject the projection.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from pyfresean.parallel import blas_thread_context, resolve_n_jobs
from pyfresean.symmetry.cyclic import CyclicBasis, sector_plan

__all__ = [
    "SymmetryModes",
    "fourier_sectors",
    "lift_sector",
    "symmetry_adapted_modes",
    "symmetry_epsilon",
]

LABEL_DTYPE = "<U16"


@dataclass(frozen=True)
class SymmetryModes:
    """Modes of ``A[C(ω)]`` for one or more frequency bins.

    ``eigenvectors[k, i]`` is mode ``i`` of bin ``k`` in the selection's
    degree-of-freedom order, the same layout as
    :attr:`FRESEAN.results.eigenvectors`.
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    irreps: np.ndarray
    degenerate: np.ndarray
    multiple: np.ndarray
    epsilon: np.ndarray
    norm_total: np.ndarray

    def mask(self, label: str, degenerate: Optional[int] = None) -> np.ndarray:
        """Boolean ``(n_bins, 3N)`` mask for one irrep, optionally one partner."""
        selected = self.irreps == label
        if degenerate is not None:
            selected = selected & (self.degenerate == degenerate)
        return selected


def _copy_matrix(corr: np.ndarray, basis: CyclicBasis) -> np.ndarray:
    """Regroup ``C`` into copy-major order, shape ``(n, n, 3m, 3m)``."""
    comp = np.arange(3)
    order = (3 * basis.layout[..., None] + comp).reshape(-1)
    permuted = np.asarray(corr, dtype=np.float64)[np.ix_(order, order)]
    n, m = basis.layout.shape
    dim = 3 * m
    return permuted.reshape(n, dim, n, dim).transpose(0, 2, 1, 3)


def _rotate_blocks(blocks: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """``C_rot[p, r] = (I ⊗ R_pᵀ) C[p, r] (I ⊗ R_r)``."""
    n, _, dim, _ = blocks.shape
    m = dim // 3
    view = blocks.reshape(n, n, m, 3, m, 3)
    rotated = np.einsum(
        "pba,prubvd,rdc->pruavc",
        rotations,
        view,
        rotations,
        optimize=True,
    )
    return rotated.reshape(n, n, dim, dim)


def fourier_sectors(corr: np.ndarray, basis: CyclicBasis) -> np.ndarray:
    """Diagonal Fourier blocks ``c_q``, shape ``(n, 3m, 3m)``, complex.

    ``c_q = S_qᴴ C S_q`` is also the irrep block of ``A[C]``. The blocks
    are returned unsymmetrized; callers Hermitize before ``eigh``.
    """
    n = basis.order
    rotated = _rotate_blocks(_copy_matrix(corr, basis), basis.rotations)
    copy = np.arange(n)
    sector = np.arange(n)
    phase = (
        np.exp(
            2j
            * np.pi
            * sector[:, None, None]
            * (copy[None, :, None] - copy[None, None, :])
            / n
        )
        / n
    )
    return np.einsum("qpr,prij->qij", phase, rotated, optimize=True)


def lift_sector(
    vecs: np.ndarray, sector: int, basis: CyclicBasis
) -> np.ndarray:
    """Map sector coordinates to the selection's degree-of-freedom order.

    ``vecs`` has shape ``(3m, n_vec)`` and may be real or complex. Column
    ``k`` is sent to copy ``p`` as ``ω^{-p q} R_p v_k / √n`` and scattered
    with :attr:`CyclicBasis.layout`. Returns shape ``(3N, n_vec)``.
    """
    n, m = basis.layout.shape
    dim = 3 * m
    coeffs = np.asarray(vecs)
    if coeffs.ndim != 2 or coeffs.shape[0] != dim:
        raise ValueError(
            f"sector vectors must have shape ({dim}, n_vec); got {coeffs.shape}"
        )
    n_vec = int(coeffs.shape[1])
    local = coeffs.reshape(m, 3, n_vec)
    out = np.zeros((basis.n_dof, n_vec), dtype=np.complex128)
    scale = 1.0 / np.sqrt(n)
    omega = np.exp(2j * np.pi / n)
    for p in range(n):
        phase = (omega ** (-(p * sector))) * scale
        disp = phase * np.einsum("ab,ubk->uak", basis.rotations[p], local)
        slots = 3 * basis.layout[p, :, None] + np.arange(3)
        out[slots.reshape(-1)] = disp.reshape(dim, n_vec)
    return out


def _as_real_modes(lab: np.ndarray) -> np.ndarray:
    """``(3N, n_vec)`` complex sector image to real rows ``(n_vec, 3N)``."""
    real = np.real(lab).T
    imag = np.max(np.abs(np.imag(lab))) if np.iscomplexobj(lab) else 0.0
    if imag > 1e-8 * max(1.0, float(np.max(np.abs(real)))):
        raise RuntimeError(
            "a real irrep sector lifted to a complex mode; the basis "
            "rotations are inconsistent with the Fourier sector"
        )
    return np.ascontiguousarray(real)


def _as_partner_modes(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real and imaginary partners, each ``(n_vec, 3N)`` and normalized."""
    re = np.real(lab).T
    im = np.imag(lab).T
    re /= np.maximum(np.linalg.norm(re, axis=1, keepdims=True), 1e-15)
    im /= np.maximum(np.linalg.norm(im, axis=1, keepdims=True), 1e-15)
    return np.ascontiguousarray(re), np.ascontiguousarray(im)


def _diagonalize_one(
    corr: np.ndarray, basis: CyclicBasis
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float
]:
    n_dof = basis.n_dof
    sectors = fourier_sectors(corr, basis)
    norm_total = float(np.sum(corr * corr))
    norm_sym = float(np.sum(np.abs(sectors) ** 2))
    epsilon = (
        float(np.sqrt(max(0.0, 1.0 - norm_sym / norm_total)))
        if norm_total > 0.0
        else 0.0
    )

    eigenvalues = np.empty(n_dof, dtype=np.float64)
    eigenvectors = np.empty((n_dof, n_dof), dtype=np.float64)
    irreps = np.empty(n_dof, dtype=LABEL_DTYPE)
    degenerate = np.empty(n_dof, dtype=np.int64)
    multiple = np.empty(n_dof, dtype=np.int64)
    cursor = 0
    for q, label, paired in sector_plan(basis.order):
        block = sectors[q]
        block = 0.5 * (block + block.conj().T)
        if paired:
            vals, vecs = np.linalg.eigh(block)
        else:
            vals, vecs = np.linalg.eigh(0.5 * (block.real + block.real.T))
        order = np.argsort(-np.real(vals), kind="stable")
        vals = np.real(vals)[order]
        vecs = vecs[:, order]
        lab = lift_sector(vecs, q, basis)
        multiplicity = int(vals.shape[0])
        if paired:
            re, im = _as_partner_modes(lab)
            partners = ((re, 0), (im, 1))
        else:
            partners = ((_as_real_modes(lab), 0),)
        for modes, partner in partners:
            sl = slice(cursor, cursor + multiplicity)
            eigenvalues[sl] = vals
            eigenvectors[sl] = modes
            irreps[sl] = label
            degenerate[sl] = partner
            multiple[sl] = np.arange(multiplicity)
            cursor += multiplicity
    if cursor != n_dof:
        raise RuntimeError(
            f"symmetry sectors produced {cursor} modes for {n_dof} DOFs"
        )
    order = np.argsort(-eigenvalues, kind="stable")
    return (
        eigenvalues[order],
        eigenvectors[order],
        irreps[order],
        degenerate[order],
        multiple[order],
        epsilon,
        norm_total,
    )


def symmetry_adapted_modes(
    corr_matrix: np.ndarray,
    basis: CyclicBasis,
    freq_indices: Optional[Sequence[int]] = None,
    *,
    n_jobs: int = 1,
    omp_threads: int = 1,
) -> SymmetryModes:
    """Eigenvectors of ``A[C(ω)]`` in the ``C_n`` irreps.

    Parameters
    ----------
    corr_matrix
        ``(n_freq, 3N, 3N)`` or a single ``(3N, 3N)`` matrix, in the
        selection order the basis was built for.
    basis
        From :func:`pyfresean.symmetry.cyclic_basis`.
    freq_indices
        Bins to diagonalize. Default: every bin.
    n_jobs, omp_threads
        Workers across bins, and BLAS threads inside each worker. Same
        meaning as ``FRESEAN(..., parallel={"eigen": ...})``.
    """
    if not isinstance(basis, CyclicBasis):
        raise TypeError(
            "basis must be a pyfresean.symmetry.CyclicBasis "
            f"(got {type(basis).__name__})"
        )
    corr = np.asarray(corr_matrix, dtype=np.float64)
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    if corr.ndim != 3 or corr.shape[1] != corr.shape[2]:
        raise ValueError(
            "corr_matrix must have shape (n_freq, 3N, 3N) or (3N, 3N)"
        )
    if corr.shape[1] != basis.n_dof:
        raise ValueError(
            f"basis acts on {basis.n_dof} DOFs but corr_matrix has "
            f"{corr.shape[1]}"
        )
    if freq_indices is None:
        freq_indices = np.arange(corr.shape[0], dtype=np.intp)
    freq_indices = np.asarray(freq_indices, dtype=np.intp).reshape(-1)
    n_bins = int(freq_indices.size)
    n_dof = basis.n_dof

    eigenvalues = np.empty((n_bins, n_dof), dtype=np.float64)
    eigenvectors = np.empty((n_bins, n_dof, n_dof), dtype=np.float64)
    irreps = np.empty((n_bins, n_dof), dtype=LABEL_DTYPE)
    degenerate = np.empty((n_bins, n_dof), dtype=np.int64)
    multiple = np.empty((n_bins, n_dof), dtype=np.int64)
    epsilon = np.empty(n_bins, dtype=np.float64)
    norm_total = np.empty(n_bins, dtype=np.float64)

    def fill(out_index: int, freq_index: int) -> None:
        (
            eigenvalues[out_index],
            eigenvectors[out_index],
            irreps[out_index],
            degenerate[out_index],
            multiple[out_index],
            epsilon[out_index],
            norm_total[out_index],
        ) = _diagonalize_one(corr[int(freq_index)], basis)

    with blas_thread_context(omp_threads):
        workers = resolve_n_jobs(n_jobs)
        if workers == 1 or n_bins == 1:
            for out_index, freq_index in enumerate(freq_indices):
                fill(out_index, int(freq_index))
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                list(
                    executor.map(
                        lambda pair: fill(pair[0], int(pair[1])),
                        enumerate(freq_indices),
                    )
                )
    return SymmetryModes(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        irreps=irreps,
        degenerate=degenerate,
        multiple=multiple,
        epsilon=epsilon,
        norm_total=norm_total,
    )


def symmetry_epsilon(corr_matrix: np.ndarray, basis: CyclicBasis) -> np.ndarray:
    """``ε(ω)`` without the eigenproblem.

    Shape ``(n_freq,)``, or a 0-d array for a single matrix.
    """
    corr = np.asarray(corr_matrix, dtype=np.float64)
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    out = np.empty(corr.shape[0], dtype=np.float64)
    for k in range(corr.shape[0]):
        total = float(np.sum(corr[k] * corr[k]))
        if total <= 0.0:
            out[k] = 0.0
            continue
        sectors = fourier_sectors(corr[k], basis)
        sym = float(np.sum(np.abs(sectors) ** 2))
        out[k] = np.sqrt(max(0.0, 1.0 - sym / total))
    return out[0] if single else out
