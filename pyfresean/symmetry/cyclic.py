"""Symmetry-adapted basis for a cyclic assembly ``C_n``.

A homo-oligomer in ``C_n`` is ``n`` copies of an asymmetric unit. Copy
``p`` is copy ``0`` rotated by ``R_p = R(n̂, 2πp/n)`` about the symmetry
axis. On the ``3N`` mass-weighted velocity degrees of freedom the
operation acts as

    D(R_p) = T(R_p) ⊗ R_p

where ``T`` permutes whole beads and ``R_p`` rotates each bead's
three Cartesian components. The rotation belongs on the bead (the row
of the basis), not on the symmetry pattern (the column). Leaving the
Cartesian axes fixed — a pure permutation of ``(x, y, z)`` — is a
different representation and does not block-diagonalize ``C(ω)``.

The symmetry-adapted basis is the Fourier transform over copies after
that rotation,

    S = Πᵀ 𝓡 (T_n ⊗ I_{3m}),

with ``(T_n)_{pq} = ω^{-pq}/√n``, ``ω = exp(2πi/n)``, ``𝓡 = ⊕_p R_p``
and ``Π`` the scatter from copy order into the selection's atom order.
Sector ``q = 0`` is the real irrep ``A``. For even ``n``, ``q = n/2``
is the real irrep ``B``. Every other ``q`` is paired with ``n - q``;
the two real modes ``√2 Re(S_q v)`` and ``√2 Im(S_q v)`` are the
degenerate partners of one two-dimensional irrep ``E_q``.

Building ``S`` explicitly is unnecessary for the diagonalization. The
blocks of the group average are a discrete Fourier transform of the
``n × n`` copy blocks of ``C`` after the rotations, and only those
blocks are diagonalized. See :mod:`pyfresean.symmetry.adapt`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence, Union

import numpy as np

from pyfresean.exceptions import SymmetryGeometryWarning

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup

__all__ = [
    "CyclicBasis",
    "copy_layout",
    "cyclic_axis",
    "cyclic_basis",
    "cyclic_dense_matrix",
    "cyclic_geometry_residual",
    "rotation_matrix",
    "sector_plan",
]

CopyInput = Union["AtomGroup", Sequence[int], np.ndarray]


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation by ``angle`` radians about ``axis``."""
    n = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        raise ValueError("axis must be a non-zero vector")
    n = n / norm
    cross = np.array(
        [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]],
        dtype=np.float64,
    )
    c, s = np.cos(angle), np.sin(angle)
    return c * np.eye(3) + s * cross + (1.0 - c) * np.outer(n, n)


def _copy_indices(copy: CopyInput) -> np.ndarray:
    if hasattr(copy, "ix"):
        return np.asarray(copy.ix, dtype=np.intp).reshape(-1)
    return np.asarray(copy, dtype=np.intp).reshape(-1)


def copy_layout(
    atomgroup: "AtomGroup", copies: Sequence[CopyInput]
) -> np.ndarray:
    """Row of each ``(copy p, unit bead u)`` inside ``atomgroup``.

    ``copies[p][u]`` must be the image of ``copies[0][u]`` under rotation
    by ``+2πp/n``. The order within a copy is the bead correspondence.
    ``layout[p, u]`` is the row of that bead in ``atomgroup`` (``0 … N-1``),
    which is the order of the FRESEAN correlation matrix.
    """
    if len(copies) < 2:
        raise ValueError("C_n needs at least two copies")
    ix_lists = [_copy_indices(c) for c in copies]
    m = int(ix_lists[0].size)
    if m == 0 or any(ix.size != m for ix in ix_lists):
        raise ValueError(
            "all copies must have the same, non-zero number of beads; "
            f"got sizes {[int(ix.size) for ix in ix_lists]}"
        )
    ag_ix = np.asarray(atomgroup.ix, dtype=np.intp)
    if ag_ix.size != m * len(copies):
        raise ValueError(
            f"copies cover {m * len(copies)} beads but the selection has "
            f"{ag_ix.size}; the copies must partition the selection"
        )
    pos = {int(ix): i for i, ix in enumerate(ag_ix)}
    layout = np.empty((len(copies), m), dtype=np.intp)
    for p, ix in enumerate(ix_lists):
        for u, atom_ix in enumerate(ix):
            try:
                layout[p, u] = pos[int(atom_ix)]
            except KeyError as exc:
                raise ValueError(
                    f"copy {p} contains atom index {int(atom_ix)}, which is "
                    "not in the selection"
                ) from exc
    if np.unique(layout).size != layout.size:
        raise ValueError("a bead appears in more than one copy")
    return layout


def cyclic_axis(
    positions: np.ndarray, layout: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fit the ``C_n`` axis from a reference structure.

    Each orbit lies in a plane perpendicular to the axis through its
    centroid, so ``n̂`` is the smallest eigenvector of
    ``Σ_{p,u} (x_{pu} - c_u)(x_{pu} - c_u)ᵀ``. Its sign is chosen so that
    copy ``0`` goes to copy ``1`` by a positive rotation.

    Returns ``(axis, angle)`` with ``angle`` the fitted copy-0 → copy-1
    rotation in radians.
    """
    pts = np.asarray(positions, dtype=np.float64)[layout]
    delta = pts - pts.mean(axis=0, keepdims=True)
    moment = np.einsum("pua,pub->ab", delta, delta)
    _vals, vecs = np.linalg.eigh(moment)
    axis = vecs[:, int(np.argmin(_vals))]
    axis = axis / np.linalg.norm(axis)
    sin_w = float(np.sum(np.cross(delta[0], delta[1]) @ axis))
    cos_w = float(np.sum(delta[0] * delta[1]))
    angle = float(np.arctan2(sin_w, cos_w))
    if angle < 0.0:
        axis = -axis
        angle = -angle
    return axis, angle


def cyclic_geometry_residual(
    positions: np.ndarray, layout: np.ndarray, axis: np.ndarray
) -> float:
    """RMS of ``|R_p x_{0u} - x_{pu}|`` over copies and beads.

    Rotations are about the centroid of the beads in ``layout``. Zero
    for an exactly ``C_n``-symmetric reference.
    """
    x = np.asarray(positions, dtype=np.float64)
    n = layout.shape[0]
    centre = x[layout.reshape(-1)].mean(axis=0)
    x0 = x[layout[0]] - centre
    err = 0.0
    for p in range(1, n):
        rotated = x0 @ rotation_matrix(axis, 2.0 * np.pi * p / n).T
        err += float(np.sum((rotated - (x[layout[p]] - centre)) ** 2))
    return float(np.sqrt(err / max(1, (n - 1) * layout.shape[1])))


def sector_plan(order: int) -> tuple[tuple[int, str, bool], ...]:
    """``(q, label, complex_pair)`` for every sector that is diagonalized.

    Conjugate sectors ``n - q`` are omitted: their eigenvalues repeat
    those of ``q``, and their eigenvectors are the complex conjugates.
    """
    if order < 2:
        raise ValueError(f"C_n order must be >= 2, got {order}")
    plan: list[tuple[int, str, bool]] = [(0, "A", False)]
    if order % 2 == 0:
        plan.append((order // 2, "B", False))
    pairs = [q for q in range(1, order) if q < order - q]
    for q in pairs:
        label = "E" if len(pairs) == 1 else f"E{q}"
        plan.append((q, label, True))
    return tuple(plan)


@dataclass(frozen=True)
class CyclicBasis:
    """``C_n`` basis stored as a copy layout and per-copy rotations.

    The dense matrix ``S`` is not stored. Columns are applied by rotating
    each copy and scattering into the selection order; see
    :func:`cyclic_dense_matrix` when the matrix itself is needed.
    """

    order: int
    layout: np.ndarray
    axis: np.ndarray
    rotations: np.ndarray
    fitted_angle: float
    geometry_rmsd: float

    def __post_init__(self) -> None:
        layout = np.asarray(self.layout, dtype=np.intp)
        if layout.ndim != 2 or layout.shape[0] != self.order:
            raise ValueError(
                f"layout must have shape ({self.order}, m); got {layout.shape}"
            )
        if self.order < 2:
            raise ValueError(f"C_n order must be >= 2, got {self.order}")
        rotations = np.asarray(self.rotations, dtype=np.float64)
        if rotations.shape != (self.order, 3, 3):
            raise ValueError(
                "rotations must have shape "
                f"({self.order}, 3, 3); got {rotations.shape}"
            )
        axis = np.asarray(self.axis, dtype=np.float64).reshape(3)
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "axis", axis / np.linalg.norm(axis))

    @property
    def group(self) -> str:
        return f"C{self.order}"

    @property
    def n_particles(self) -> int:
        return int(self.layout.size)

    @property
    def n_dof(self) -> int:
        return 3 * self.n_particles

    @property
    def copy_size(self) -> int:
        """Beads in one copy, ``m``, with ``N = n m``."""
        return int(self.layout.shape[1])

    def summary(self) -> str:
        """One line per sector that is diagonalized."""
        dim = 3 * self.copy_size
        lines = [
            f"{self.group}: {self.n_dof} DOFs, {self.copy_size} beads/copy, "
            f"geometry RMSD {self.geometry_rmsd:.3e}"
        ]
        for _q, label, paired in sector_plan(self.order):
            deg = 2 if paired else 1
            kind = "complex pair" if paired else "real"
            lines.append(
                f"  {label:>4s}  d={deg}  m={dim:4d}  "
                f"modes={deg * dim:4d}  ({kind})"
            )
        return "\n".join(lines)


def cyclic_basis(
    atomgroup: "AtomGroup",
    copies: Sequence[CopyInput],
    *,
    axis: Optional[np.ndarray] = None,
    reference_positions: Optional[np.ndarray] = None,
    angle_tolerance: float = np.deg2rad(5.0),
) -> CyclicBasis:
    """Build the ``C_n`` basis for a FRESEAN selection.

    Parameters
    ----------
    atomgroup
        The selection passed to :class:`~pyfresean.analysis.FRESEAN`.
        Its atom order is the degree-of-freedom order of ``C(ω)``.
    copies
        ``n`` groups, one per symmetry copy, each in the same internal
        order. ``copies[p][u]`` is ``copies[0][u]`` rotated by ``+2πp/n``.
    axis
        Unit symmetry axis. Fitted from ``reference_positions`` when
        omitted. The sign is part of the basis: it must send copy ``0``
        to copy ``1`` by a positive rotation.
    reference_positions
        Positions in the frame the correlation matrix is computed in
        (the structure the trajectory was aligned to). Defaults to
        ``atomgroup.positions``. A thermal reference is only
        approximately symmetric; it is not symmetrized, because that
        would move the matrix into a different frame.
    angle_tolerance
        Warn when the fitted copy-0 → copy-1 angle differs from ``2π/n``
        by more than this many radians, and when a supplied axis points
        opposite the fitted one.
    """
    layout = copy_layout(atomgroup, copies)
    n, m = (int(s) for s in layout.shape)
    if reference_positions is None:
        reference_positions = np.asarray(atomgroup.positions, dtype=np.float64)
    positions = np.asarray(reference_positions, dtype=np.float64)
    if positions.shape != (n * m, 3):
        raise ValueError(
            f"reference_positions must have shape ({n * m}, 3); "
            f"got {positions.shape}"
        )

    fitted_axis, fitted_angle = cyclic_axis(positions, layout)
    if axis is None:
        axis_vec = fitted_axis
    else:
        axis_vec = np.asarray(axis, dtype=np.float64).reshape(3)
        axis_vec = axis_vec / np.linalg.norm(axis_vec)
        if float(np.dot(axis_vec, fitted_axis)) < 0.0:
            warnings.warn(
                "supplied axis points opposite the copy-0 → copy-1 "
                "rotation; the degenerate partners of E will not match "
                "the assembly",
                SymmetryGeometryWarning,
                stacklevel=2,
            )
    expected = 2.0 * np.pi / n
    if abs(fitted_angle - expected) > float(angle_tolerance):
        warnings.warn(
            "copy 0 → copy 1 rotation fitted as "
            f"{np.rad2deg(fitted_angle):.1f}° but {n}-fold symmetry expects "
            f"{np.rad2deg(expected):.1f}°; check the copy order and the "
            "reference frame",
            SymmetryGeometryWarning,
            stacklevel=2,
        )
    rotations = np.stack(
        [rotation_matrix(axis_vec, 2.0 * np.pi * p / n) for p in range(n)]
    )
    return CyclicBasis(
        order=n,
        layout=layout,
        axis=axis_vec,
        rotations=rotations,
        fitted_angle=fitted_angle,
        geometry_rmsd=cyclic_geometry_residual(positions, layout, axis_vec),
    )


def cyclic_dense_matrix(basis: CyclicBasis) -> np.ndarray:
    """Dense ``S`` with columns ordered by Fourier sector, then bead.

    Included so the basis can be checked (``Sᴴ S = I``) and compared
    with a basis assembled another way. The diagonalization does not
    call this.
    """
    from pyfresean.symmetry.adapt import lift_sector

    n, m = basis.layout.shape
    dim = 3 * m
    eye = np.eye(dim, dtype=np.complex128)
    columns = [lift_sector(eye, q, basis) for q in range(n)]
    return np.concatenate(columns, axis=1)
