"""Symmetry-adapted diagonalization of FRESEAN correlation matrices.

Given the frequency-resolved, mass-weighted velocity correlation matrix
``C̃(ω)`` (real symmetric, ``3N × 3N``) and a :class:`SymmetryBasis`
``S``, the group-averaged matrix

    A[C̃] = (1/|G|) Σ_g D(g) C̃ D(g)ᵀ

is block diagonal in the columns of ``S``: ``Sᴴ A[C̃] S = ⊕_Γ (I_{d_Γ} ⊗
c̄_Γ)`` with one ``m_Γ × m_Γ`` Hermitian block ``c̄_Γ`` per irrep ``Γ``
(Schur's lemma). This module never forms ``D(g)``; it computes the blocks
directly from ``S``:

    c̄_Γ = (1/d_Γ) Σ_μ S_{Γμ}ᴴ C̃ S_{Γμ}

where ``S_{Γμ}`` holds the ``m_Γ`` columns of degenerate partner ``μ``. For
a complex 1-D irrep ``q`` of a cyclic group, ``c_q = S_qᴴ C̃ S_q`` and the
``-q`` sector is its complex conjugate; the real ``E_q`` pair is formed
from the real and imaginary parts of the complex eigenvectors.

The eigenvectors returned are therefore the modes of ``A[C̃(ω)]``, the
exactly symmetric part of ``C̃(ω)``; the discarded part is measured by

    ε(ω)² = 1 - ‖A[C̃]‖_F² / ‖C̃‖_F²

which is ``0`` for an exactly symmetric matrix and grows with sampling
noise and with genuine symmetry breaking. ``‖A[C̃]‖_F²`` is
``Σ_Γ d_Γ ‖c̄_Γ‖_F²`` (a complex pair counts ``d_Γ = 2``), so ε costs no
more than the block projection itself. Because ε is the square root of
a difference of two nearly equal norms, values below about ``1e-8`` are
numerical zero.

Symbols: ``N`` particles, ``3N`` DOFs, ``Γ`` irrep, ``d_Γ`` its dimension
(number of degenerate partners), ``m_Γ`` its multiplicity, ``μ`` a
degenerate partner index, ``c`` a multiple index.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from pyfresean.parallel import blas_thread_context, resolve_n_jobs
from pyfresean.symmetry.basis import IrrepBlock, SymmetryBasis

__all__ = [
    "SymmetryModes",
    "group_average",
    "symmetry_adapted_modes",
    "symmetry_epsilon",
    "symmetry_spectrum",
    "LABEL_DTYPE",
]

LABEL_DTYPE = "<U16"


@dataclass(frozen=True)
class SymmetryModes:
    """Output of :func:`symmetry_adapted_modes` for a set of frequency bins.

    Attributes
    ----------
    eigenvalues : (n_bins, 3N)
        One list per bin, sorted descending across all irreps. Partners
        that share a value stay adjacent. ``irrep_rank`` is the rank
        inside one irrep, not this overall order.
    eigenvectors : (n_bins, 3N, 3N)
        Real, orthonormal, **row** ``k`` is mode ``k`` in the DOF basis —
        the same layout as :attr:`FRESEAN.results.eigenvectors`.
    irreps : (n_bins, 3N) str
        Irrep label of each mode.
    degenerate : (n_bins, 3N) int
        Partner index ``μ`` of each mode inside its irrep (``0`` for a
        non-degenerate irrep; ``0``/``1`` = ``Re``/``Im`` for a complex
        pair).
    irrep_rank : (n_bins, 3N) int
        Rank of the mode's eigenvalue inside its irrep (``0`` = the
        largest eigenvalue of that irrep at that frequency). Both
        partners of one degenerate eigenvalue share a rank.
    epsilon : (n_bins,)
        ``ε(ω)`` as defined in the module docstring.
    norm_total : (n_bins,)
        ``‖C̃(ω)‖_F²`` (so ``‖A[C̃]‖_F² = (1 - ε²) norm_total``).
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    irreps: np.ndarray
    degenerate: np.ndarray
    irrep_rank: np.ndarray
    epsilon: np.ndarray
    norm_total: np.ndarray

    def mask(self, label: str, degenerate: Optional[int] = None) -> np.ndarray:
        """Boolean ``(n_bins, 3N)`` mask selecting modes of one irrep."""
        m = self.irreps == label
        if degenerate is not None:
            m &= self.degenerate == degenerate
        return m


def _block_projection(
    corr: np.ndarray, S: np.ndarray, block: IrrepBlock
) -> np.ndarray:
    """``c̄_Γ`` for one irrep: the partner-averaged ``m_Γ × m_Γ`` block."""
    if block.complex_pair:
        cols = block.complex_sector(S)
        c = cols.conj().T @ corr @ cols
    else:
        c = None
        for mu_cols in block.partners:
            cols = S[:, mu_cols]
            part = cols.conj().T @ corr @ cols
            c = part if c is None else c + part
        c = c / len(block.partners)
    # exact Hermiticity for eigh
    return 0.5 * (c + c.conj().T)


def _lift_block_modes(
    S: np.ndarray, block: IrrepBlock, vecs: np.ndarray
) -> list[tuple[np.ndarray, int]]:
    """Map block eigenvectors (columns of ``vecs``) to real DOF-space modes.

    Returns a list of ``(modes, μ)`` where ``modes`` has shape
    ``(m_Γ, 3N)`` (one row per block eigenvector) for degenerate partner
    ``μ``.
    """
    out: list[tuple[np.ndarray, int]] = []
    if block.complex_pair:
        u = (block.complex_sector(S) @ vecs).T  # (m, 3N) complex
        re = np.ascontiguousarray(u.real)
        im = np.ascontiguousarray(u.imag)
        # |Re u| = |Im u| = 1/sqrt(2) when C commutes with the group.
        re /= np.linalg.norm(re, axis=1, keepdims=True)
        im /= np.linalg.norm(im, axis=1, keepdims=True)
        out.append((re, 0))
        out.append((im, 1))
    else:
        for mu, mu_cols in enumerate(block.partners):
            u = (S[:, mu_cols] @ vecs).T
            u = np.ascontiguousarray(u.real) if np.iscomplexobj(u) else u
            out.append((u, mu))
    return out


def _diagonalize_one(
    corr: np.ndarray, basis: SymmetryBasis
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float
]:
    """Symmetry-adapted modes of one ``3N × 3N`` matrix.

    Returns ``(eigenvalues, eigenvectors, irreps, degenerate, irrep_rank,
    epsilon, norm_total)`` with modes sorted by descending eigenvalue
    across every irrep.
    """
    n = basis.n_dof
    S = basis.S
    vals_all = np.empty(n, dtype=np.float64)
    vecs_all = np.empty((n, n), dtype=np.float64)
    irrep_all = np.empty(n, dtype=LABEL_DTYPE)
    deg_all = np.empty(n, dtype=np.int64)
    mul_all = np.empty(n, dtype=np.int64)

    norm_total = float(np.sum(corr * corr))
    norm_sym = 0.0
    cursor = 0
    for block in basis.blocks:
        c = _block_projection(corr, S, block)
        norm_sym += block.degeneracy * float(np.sum(np.abs(c) ** 2))
        vals, vecs = np.linalg.eigh(c)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        m = block.multiplicity
        for modes, mu in _lift_block_modes(S, block, vecs):
            sl = slice(cursor, cursor + m)
            vals_all[sl] = vals
            vecs_all[sl] = modes
            irrep_all[sl] = block.label
            deg_all[sl] = mu
            mul_all[sl] = np.arange(m)
            cursor += m
    assert cursor == n

    order = np.argsort(-vals_all, kind="stable")
    epsilon = (
        float(np.sqrt(max(0.0, 1.0 - norm_sym / norm_total)))
        if norm_total > 0.0
        else 0.0
    )
    return (
        vals_all[order],
        vecs_all[order],
        irrep_all[order],
        deg_all[order],
        mul_all[order],
        epsilon,
        norm_total,
    )


def symmetry_adapted_modes(
    corr_matrix: np.ndarray,
    basis: SymmetryBasis,
    freq_indices: Optional[Sequence[int]] = None,
    *,
    n_jobs: int = 1,
    omp_threads: int = 1,
) -> SymmetryModes:
    """Block-diagonalize ``C̃(ω)`` in the symmetry-adapted basis.

    Parameters
    ----------
    corr_matrix : ndarray (n_freq, 3N, 3N) or (3N, 3N)
        FRESEAN correlation matrix per frequency bin
        (:attr:`FRESEAN.results.corr_matrix`), or a single matrix.
    basis : SymmetryBasis
        Must have ``n_dof == 3N``.
    freq_indices : sequence of int, optional
        Bins to diagonalize (default: all).
    n_jobs, omp_threads : int
        Thread-pool workers across bins and BLAS threads per worker, as
        in :class:`FRESEAN`'s ``parallel["eigen"]``.

    Returns
    -------
    SymmetryModes
    """
    corr = np.asarray(corr_matrix, dtype=np.float64)
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    if corr.ndim != 3 or corr.shape[1] != corr.shape[2]:
        raise ValueError(
            "corr_matrix must have shape (n_freq, 3N, 3N) or (3N, 3N)"
        )
    n = corr.shape[1]
    if basis.n_dof != n:
        raise ValueError(
            f"basis acts on {basis.n_dof} DOFs but corr_matrix has {n}"
        )
    if freq_indices is None:
        freq_indices = np.arange(corr.shape[0], dtype=np.intp)
    freq_indices = np.asarray(freq_indices, dtype=np.intp).reshape(-1)
    n_bins = int(freq_indices.size)

    eigenvalues = np.empty((n_bins, n), dtype=np.float64)
    eigenvectors = np.empty((n_bins, n, n), dtype=np.float64)
    irreps = np.empty((n_bins, n), dtype=LABEL_DTYPE)
    degenerate = np.empty((n_bins, n), dtype=np.int64)
    irrep_rank = np.empty((n_bins, n), dtype=np.int64)
    epsilon = np.empty(n_bins, dtype=np.float64)
    norm_total = np.empty(n_bins, dtype=np.float64)

    def fill(out_index: int, freq_index: int) -> None:
        (
            eigenvalues[out_index],
            eigenvectors[out_index],
            irreps[out_index],
            degenerate[out_index],
            irrep_rank[out_index],
            epsilon[out_index],
            norm_total[out_index],
        ) = _diagonalize_one(corr[freq_index], basis)

    with blas_thread_context(omp_threads):
        max_workers = resolve_n_jobs(n_jobs)
        if max_workers == 1 or n_bins == 1:
            for out_index, freq_index in enumerate(freq_indices):
                fill(out_index, int(freq_index))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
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
        irrep_rank=irrep_rank,
        epsilon=epsilon,
        norm_total=norm_total,
    )


def _as_frequency_stack(
    corr_matrix: np.ndarray,
) -> tuple[np.ndarray, bool]:
    corr = np.asarray(corr_matrix, dtype=np.float64)
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    if corr.ndim != 3 or corr.shape[1] != corr.shape[2]:
        raise ValueError(
            "corr_matrix must have shape (n_freq, 3N, 3N) or (3N, 3N)"
        )
    return corr, single


def _frequency_symmetry(
    corr: np.ndarray, basis: SymmetryBasis
) -> tuple[float, np.ndarray]:
    """``ε`` and ``d_Γ tr(c̄_Γ)`` for one matrix.

    The irrep traces sum to ``tr(C)``: they are the trace of ``A[C]``
    split by irrep, and the group average preserves the trace.
    """
    traces = np.empty(len(basis.blocks), dtype=np.float64)
    total = float(np.sum(corr * corr))
    sym = 0.0
    for i, block in enumerate(basis.blocks):
        c = _block_projection(corr, basis.S, block)
        sym += block.degeneracy * float(np.sum(np.abs(c) ** 2))
        traces[i] = block.degeneracy * float(np.real(np.trace(c)))
    epsilon = (
        float(np.sqrt(max(0.0, 1.0 - sym / total))) if total > 0.0 else 0.0
    )
    return epsilon, traces


def symmetry_spectrum(
    corr_matrix: np.ndarray, basis: SymmetryBasis
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ε(ω)`` and the irrep traces of ``A[C̃]``, without the eigensolve.

    Parameters
    ----------
    corr_matrix : ndarray (n_freq, 3N, 3N) or (3N, 3N)
    basis : SymmetryBasis

    Returns
    -------
    epsilon : (n_freq,) or 0-d
        ``ε(ω)`` from :func:`symmetry_epsilon`.
    labels : (n_irrep,) str
        Irrep label of each column of ``irrep_trace``, in basis order.
    irrep_trace : (n_freq, n_irrep) or (n_irrep,)
        ``d_Γ tr(c̄_Γ)`` at each frequency. Summing over irreps recovers
        ``tr(C̃)``, which is the total VDoS of a normalized FRESEAN
        matrix.
    """
    corr, single = _as_frequency_stack(corr_matrix)
    if basis.n_dof != corr.shape[1]:
        raise ValueError(
            f"basis acts on {basis.n_dof} DOFs but corr_matrix has "
            f"{corr.shape[1]}"
        )
    labels = np.array(
        [block.label for block in basis.blocks], dtype=LABEL_DTYPE
    )
    epsilon = np.empty(corr.shape[0], dtype=np.float64)
    irrep_trace = np.empty((corr.shape[0], len(basis.blocks)), dtype=np.float64)
    for k in range(corr.shape[0]):
        epsilon[k], irrep_trace[k] = _frequency_symmetry(corr[k], basis)
    if single:
        return epsilon[0], labels, irrep_trace[0]
    return epsilon, labels, irrep_trace


def symmetry_epsilon(
    corr_matrix: np.ndarray, basis: SymmetryBasis
) -> np.ndarray:
    """``ε(ω)`` only, without the eigensolve.

    Returns an array of shape ``(n_freq,)`` (or a 0-d array for a single
    matrix).
    """
    epsilon, _, _ = symmetry_spectrum(corr_matrix, basis)
    return epsilon


def group_average(corr_matrix: np.ndarray, basis: SymmetryBasis) -> np.ndarray:
    """The group-averaged matrix ``A[C̃]`` rebuilt in the DOF basis.

    ``A[C̃] = Σ_Γ Σ_μ S_{Γμ} c̄_Γ S_{Γμ}ᴴ`` (plus the conjugate sector for
    complex pairs). Useful as a reference for tests and for inspecting
    what the symmetry-adapted diagonalization actually diagonalizes.
    Shape follows the input (``(n_freq, 3N, 3N)`` or ``(3N, 3N)``).
    """
    corr = np.asarray(corr_matrix, dtype=np.float64)
    single = corr.ndim == 2
    if single:
        corr = corr[np.newaxis]
    out = np.zeros_like(corr)
    S = basis.S
    for k in range(corr.shape[0]):
        acc = np.zeros(corr.shape[1:], dtype=np.complex128)
        for block in basis.blocks:
            c = _block_projection(corr[k], S, block)
            if block.complex_pair:
                cols = block.complex_sector(S)
                term = cols @ c @ cols.conj().T
                acc += term + term.conj()
            else:
                for mu_cols in block.partners:
                    cols = S[:, mu_cols]
                    acc += cols @ c @ cols.conj().T
        out[k] = acc.real
    return out[0] if single else out
