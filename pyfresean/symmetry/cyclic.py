"""Symmetry-adapted basis for the cyclic groups ``C_n``.

For a ``C_n``-symmetric assembly of ``N = n m`` particles — ``n`` copies
of an ``m``-particle asymmetric unit, copy ``p`` obtained from copy ``0``
by the rotation ``R_p = R(n̂, 2πp/n)`` about the symmetry axis ``n̂`` — the
symmetry-adapted basis is

    S = 𝓡 (T_n ⊗ I_{3m}),      𝓡 = ⊕_p (I_m ⊗ R_p),

where ``T_n`` is the unitary discrete Fourier matrix over the copy index,
``(T_n)_{pq} = ω^{-pq} / √n`` with ``ω = exp(2πi/n)``, and ``𝓡`` rotates
the ``3m`` DOFs of copy ``p`` by ``R_p``. The rotation attaches to the
**row** (the copy that the operation carried the reference unit to); this
is the construction of the C₃ pipeline and the ``F ⊗ I₃`` free-orbit case
of the point-group backend.

The sector ``q = 0`` is the totally symmetric irrep ``A`` (real); for even
``n`` the sector ``q = n/2`` is the alternating irrep ``B`` (real); every
other sector ``q`` pairs with ``n - q`` into a complex-conjugate pair whose
real form is the two-dimensional irrep ``E_q``. Only the ``+q`` member is
listed in the :class:`SymmetryBasis`; see :mod:`pyfresean.symmetry.basis`.

General point groups (``D_n``, ``T``, ``O``, ``I``, …) are **not** built
here: use the point-group backend (:mod:`pyfresean.symmetry.pointgroup`).

Symbols: ``n`` group order (number of copies), ``m`` particles per copy,
``p`` copy index, ``u`` particle index within a copy, ``q`` Fourier
sector, ``a``/``b`` Cartesian components.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Optional, Sequence, Union

import numpy as np

from pyfresean.exceptions import pyFRESEANWarning
from pyfresean.symmetry.basis import IrrepBlock, SymmetryBasis
from pyfresean.symmetry.elements import symmetry_elements

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup

__all__ = [
    "SymmetryGeometryWarning",
    "copy_layout",
    "cyclic_axis",
    "cyclic_basis",
    "rotation_matrix",
    "cyclic_geometry_residual",
]

CopyInput = Union["AtomGroup", Sequence[int], np.ndarray]


class SymmetryGeometryWarning(pyFRESEANWarning):
    """The reference structure does not match the requested symmetry well."""


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation by ``angle`` (radians) about unit vector ``axis``.

    ``R = cos θ I + sin θ [n̂]ₓ + (1 - cos θ) n̂ n̂ᵀ`` with ``[n̂]ₓ`` the
    cross-product matrix of ``n̂``.
    """
    n = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("axis must be a non-zero vector")
    n = n / norm
    k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    c, s = np.cos(angle), np.sin(angle)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(n, n)


def _copy_indices(copy: CopyInput) -> np.ndarray:
    if hasattr(copy, "ix"):
        return np.asarray(copy.ix, dtype=np.intp).reshape(-1)
    if hasattr(copy, "indices"):
        return np.asarray(copy.indices, dtype=np.intp).reshape(-1)
    return np.asarray(copy, dtype=np.intp).reshape(-1)


def copy_layout(
    atomgroup: "AtomGroup", copies: Sequence[CopyInput]
) -> np.ndarray:
    """Positions of each ``(copy p, unit particle u)`` inside ``atomgroup``.

    Parameters
    ----------
    atomgroup : AtomGroup
        The FRESEAN selection (its atom order defines the DOF order).
    copies : sequence of AtomGroup or index arrays
        ``n`` groups of equal size. ``copies[p][u]`` must be the image of
        ``copies[0][u]`` under the ``p``-th power of the rotation: the
        order *within* each copy carries the correspondence.

    Returns
    -------
    layout : ndarray (n, m) int
        ``layout[p, u]`` is the row index of that particle in
        ``atomgroup`` (``0 … N-1``).
    """
    if len(copies) < 2:
        raise ValueError("C_n needs at least two copies")
    ix_lists = [_copy_indices(c) for c in copies]
    m = ix_lists[0].size
    if m == 0 or any(ix.size != m for ix in ix_lists):
        raise ValueError(
            "all copies must have the same, non-zero number of particles; "
            f"got sizes {[int(ix.size) for ix in ix_lists]}"
        )
    ag_ix = np.asarray(atomgroup.ix, dtype=np.intp)
    if ag_ix.size != m * len(copies):
        raise ValueError(
            f"copies cover {m * len(copies)} particles but the selection "
            f"has {ag_ix.size}; the copies must partition the selection"
        )
    pos = {int(ix): i for i, ix in enumerate(ag_ix)}
    layout = np.empty((len(copies), m), dtype=np.intp)
    for p, ix in enumerate(ix_lists):
        for u, atom_ix in enumerate(ix):
            try:
                layout[p, u] = pos[int(atom_ix)]
            except KeyError as exc:
                raise ValueError(
                    f"copy {p} contains atom index {int(atom_ix)} which is "
                    "not in the selection"
                ) from exc
    if np.unique(layout).size != layout.size:
        raise ValueError("a particle appears in more than one copy")
    return layout


def cyclic_axis(
    positions: np.ndarray, layout: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fit the ``C_n`` axis from a reference structure.

    Every orbit ``{x_{pu}}_p`` (the ``n`` images of unit particle ``u``)
    lies in a plane perpendicular to the axis through the orbit centroid
    ``c_u``. The axis ``n̂`` is therefore the direction that minimizes
    ``Σ_{p,u} |(x_{pu} - c_u) · n̂|²``: the eigenvector of the smallest
    eigenvalue of ``M = Σ_{p,u} (x_{pu} - c_u)(x_{pu} - c_u)ᵀ``. The sign
    of ``n̂`` is chosen so that copy ``0`` goes to copy ``1`` by a
    *positive* rotation about ``n̂``.

    Returns
    -------
    axis : ndarray (3,)
        Unit vector.
    angle : float
        Fitted copy-0 → copy-1 rotation angle in radians, in ``(0, π]``
        (ideally ``2π/n``). Orbits are weighted by their radius squared.
    """
    x = np.asarray(positions, dtype=np.float64)
    pts = x[layout]  # (n, m, 3)
    centroids = pts.mean(axis=0)  # (m, 3)
    d = pts - centroids[np.newaxis]
    mat = np.einsum("pua,pub->ab", d, d)
    vals, vecs = np.linalg.eigh(mat)
    axis = vecs[:, int(np.argmin(vals))]
    axis = axis / np.linalg.norm(axis)

    d0 = d[0]
    d1 = d[1]
    sin_w = float(np.sum(np.cross(d0, d1) @ axis))
    cos_w = float(np.sum(d0 * d1))
    angle = float(np.arctan2(sin_w, cos_w))
    if angle < 0.0:
        axis = -axis
        angle = -angle
    if angle == 0.0:
        angle = float(np.pi) if cos_w < 0.0 else 0.0
    return axis, angle


def cyclic_geometry_residual(
    positions: np.ndarray,
    layout: np.ndarray,
    axis: np.ndarray,
) -> float:
    """RMS of ``|R_p x_{0u} - x_{pu}|`` over all copies and particles (Å).

    Rotations are about the assembly centroid. Zero for an exactly
    ``C_n``-symmetric reference.
    """
    x = np.asarray(positions, dtype=np.float64)
    n = layout.shape[0]
    centre = x[layout.reshape(-1)].mean(axis=0)
    x0 = x[layout[0]] - centre
    err = 0.0
    for p in range(1, n):
        r = rotation_matrix(axis, 2.0 * np.pi * p / n)
        xp = x[layout[p]] - centre
        err += float(np.sum((x0 @ r.T - xp) ** 2))
    return float(np.sqrt(err / max(1, (n - 1) * layout.shape[1])))


def _sector_labels(n: int) -> dict[int, str]:
    """Irrep label for each listed Fourier sector ``q``."""
    labels = {0: "A"}
    if n % 2 == 0:
        labels[n // 2] = "B"
    pairs = [q for q in range(1, n) if q < n - q]
    for q in pairs:
        labels[q] = "E" if len(pairs) == 1 else f"E{q}"
    return labels


def cyclic_basis(
    atomgroup: "AtomGroup",
    copies: Sequence[CopyInput],
    *,
    axis: Optional[np.ndarray] = None,
    reference_positions: Optional[np.ndarray] = None,
    angle_tolerance: float = np.deg2rad(5.0),
    verbose: bool = True,
) -> SymmetryBasis:
    """Build the ``C_n`` symmetry-adapted basis for a FRESEAN selection.

    Parameters
    ----------
    atomgroup : AtomGroup
        The selection passed to :class:`FRESEAN` (``N`` particles).
    copies : sequence of ``n`` AtomGroups (or index arrays)
        The ``n`` symmetry-related copies of the asymmetric unit, each
        listed in the same internal order (see :func:`copy_layout`).
    axis : array (3,), optional
        Symmetry axis ``n̂``. Fitted from ``reference_positions`` by
        :func:`cyclic_axis` when omitted. Its sign matters: copy ``p``
        must be copy ``0`` rotated by ``+2πp/n`` about ``n̂``.
    reference_positions : ndarray (N, 3), optional
        Positions in the frame in which the correlation matrix is
        computed (the aligned frame). Defaults to ``atomgroup.positions``.
        Used to fit the axis and to report the geometry residual.
    angle_tolerance : float
        Warn when the fitted copy-0 → copy-1 rotation angle differs from
        ``2π/n`` by more than this (radians).
    verbose : bool
        Print :meth:`SymmetryBasis.summary` — the axis found (or given),
        the fitted rotation angle and the geometry residual — so the
        symmetry elements read off the structure are always reported.

    Returns
    -------
    SymmetryBasis
        ``meta`` holds ``axis``, ``order``, ``layout``,
        ``fitted_angle`` and ``geometry_rmsd``.
    """
    layout = copy_layout(atomgroup, copies)
    n, m = layout.shape
    n_dof = 3 * n * m
    masses = np.asarray(getattr(atomgroup, "masses", []), dtype=np.float64)
    if masses.shape == (n * m,):
        reference_mass = masses[layout[0]]
        mismatched = any(
            not np.allclose(masses[layout[p]], reference_mass)
            for p in range(1, n)
        )
        if mismatched:
            warnings.warn(
                "symmetry copies do not have matching masses; the "
                "mass-weighted correlation transforms as D(g) = T(g) ⊗ R(g) "
                "only when symmetry-related beads have equal mass",
                SymmetryGeometryWarning,
                stacklevel=2,
            )
    if reference_positions is None:
        reference_positions = np.asarray(atomgroup.positions, dtype=np.float64)
    positions = np.asarray(reference_positions, dtype=np.float64)
    if positions.shape != (n * m, 3):
        raise ValueError(
            f"reference_positions must have shape ({n * m}, 3); got "
            f"{positions.shape}"
        )

    fitted_axis, fitted_angle = cyclic_axis(positions, layout)
    if axis is None:
        axis_vec = fitted_axis
    else:
        axis_vec = np.asarray(axis, dtype=np.float64).reshape(3)
        axis_vec = axis_vec / np.linalg.norm(axis_vec)
    expected = 2.0 * np.pi / n
    if abs(fitted_angle - expected) > angle_tolerance:
        warnings.warn(
            f"copy 0 → copy 1 rotation fitted as {np.rad2deg(fitted_angle):.1f}°"
            f" but C{n} expects {np.rad2deg(expected):.1f}°; check the copy "
            "ordering and the reference frame",
            SymmetryGeometryWarning,
            stacklevel=2,
        )
    rmsd = cyclic_geometry_residual(positions, layout, axis_vec)

    omega = np.exp(2j * np.pi / n)
    rotations = [
        rotation_matrix(axis_vec, 2.0 * np.pi * p / n) for p in range(n)
    ]
    S = np.zeros((n_dof, n_dof), dtype=np.complex128)
    # column (q, u, a) -> index; row (p, u, b) -> 3*layout[p, u] + b
    for q in range(n):
        for p in range(n):
            phase = omega ** (-(p * q)) / np.sqrt(n)
            rp = rotations[p]
            for u in range(m):
                col0 = 3 * (q * m + u)
                row0 = 3 * layout[p, u]
                S[row0 : row0 + 3, col0 : col0 + 3] = phase * rp

    labels = _sector_labels(n)
    blocks: list[IrrepBlock] = []
    for q, label in labels.items():
        cols = np.arange(3 * q * m, 3 * (q + 1) * m, dtype=np.intp)
        blocks.append(
            IrrepBlock(
                label=label,
                partners=(cols,),
                complex_pair=label not in ("A", "B"),
            )
        )
    real_only = all(not b.complex_pair for b in blocks)
    if real_only:
        S = np.ascontiguousarray(S.real)

    basis = SymmetryBasis(
        S=S,
        blocks=tuple(blocks),
        group=f"C{n}",
        meta={
            "order": n,
            "axis": axis_vec,
            "axis_source": "given" if axis is not None else "fitted",
            "layout": layout,
            "fitted_axis": fitted_axis,
            "fitted_angle": fitted_angle,
            "geometry_rmsd": rmsd,
            "elements": symmetry_elements(rotations),
        },
    )
    if verbose:
        print(basis.summary())
    return basis
