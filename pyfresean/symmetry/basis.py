"""The symmetry-adapted basis: the contract for symmetry-adapted FRESEAN.

A :class:`SymmetryBasis` is a unitary change of basis ``S`` on the ``3N``
mass-weighted velocity degrees of freedom (DOFs) of a FRESEAN selection,
together with the bookkeeping that says which columns of ``S`` belong to
which irreducible representation (irrep) of the point group and, inside a
degenerate irrep, to which of its ``d_Γ`` degenerate partners.

Nothing in this module knows how ``S`` was built. The cyclic groups are
built in :mod:`pyfresean.symmetry.cyclic`; every other point group comes
from the point-group backend through :mod:`pyfresean.symmetry.pointgroup`.
Everything that consumes a basis (block diagonalization, ε, PLUMED
output) depends only on the two classes defined here.

Notation
--------
``N``
    number of particles (atoms or coarse-grained beads) in the selection.
``S``
    ``(3N, 3N)`` unitary matrix; column ``c`` is one symmetry-adapted
    direction in DOF space. ``S`` is real for groups whose irreps are all
    real (``D_n``, ``T``, ``O``, ``I`` and their extensions) and complex
    for ``C_n``, ``n >= 3``, where the ``±q`` sectors are complex
    conjugates of each other.
``Γ``
    an irrep label (``"A"``, ``"B"``, ``"E1"``, ``"T2"``, …).
``d_Γ``
    the dimension of ``Γ``: the number of degenerate partners
    ("degenerates") that share every eigenvalue.
``m_Γ``
    the multiplicity of ``Γ`` in the ``3N``-dimensional DOF
    representation: how many times ``Γ`` occurs ("multiples").
``μ``
    index of a degenerate partner inside ``Γ``, ``0 … d_Γ - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

__all__ = ["IrrepBlock", "SymmetryBasis"]


@dataclass(frozen=True)
class IrrepBlock:
    """Columns of ``S`` that carry one irrep ``Γ``.

    Parameters
    ----------
    label : str
        Irrep label, unique within a basis (``"A"``, ``"E1"``, ``"T2"``).
    partners : tuple of integer arrays
        One index array per degenerate partner ``μ``. ``partners[μ]`` lists
        the ``m_Γ`` columns of ``S`` on which partner ``μ`` lives, in the
        same multiple order for every ``μ`` (column ``partners[μ][c]`` and
        column ``partners[ν][c]`` belong to the same multiple ``c``). The
        number of arrays is ``d_Γ`` for a real irrep.
    complex_pair : bool
        ``True`` for a complex-conjugate pair of 1-D irreps ``(q, -q)``
        (the real two-dimensional ``E_q`` of a cyclic or ``C_nh``-type
        group). Two column layouts are accepted:

        * one partner array — the complex ``+q`` sector of a complex
          ``S``; the ``-q`` sector is implicit (its conjugate);
        * two partner arrays — the *realified* pair of a real ``S``:
          ``partners[0]`` holds ``√2 Re S_q`` and ``partners[1]`` holds
          ``√2 Im S_q`` (the point-group backend's layout), from which ``S_q`` is
          rebuilt as ``(S[:, p0] + i S[:, p1]) / √2``.

        Either way the two real modes ``Re u`` and ``Im u`` of each
        complex eigenvector ``u = S_q v`` form the real pair, and the
        block contributes ``2 m_Γ`` real modes.
    """

    label: str
    partners: tuple[np.ndarray, ...]
    complex_pair: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("IrrepBlock.label must be a non-empty string")
        parts = tuple(
            np.asarray(p, dtype=np.intp).reshape(-1) for p in self.partners
        )
        if not parts:
            raise ValueError(f"irrep {self.label!r} has no columns")
        m = parts[0].size
        if m == 0:
            raise ValueError(f"irrep {self.label!r} has empty partner arrays")
        if any(p.size != m for p in parts):
            raise ValueError(
                f"irrep {self.label!r}: every degenerate partner must list "
                f"the same number of columns (m_Γ); got "
                f"{[int(p.size) for p in parts]}"
            )
        if self.complex_pair and len(parts) not in (1, 2):
            raise ValueError(
                f"irrep {self.label!r}: a complex_pair block lists one "
                "partner array (the complex +q sector) or two (the "
                "realified √2 Re / √2 Im columns)"
            )
        object.__setattr__(self, "partners", parts)

    @property
    def degeneracy(self) -> int:
        """``d_Γ``: number of real modes per eigenvalue of this block."""
        return 2 if self.complex_pair else len(self.partners)

    @property
    def realified(self) -> bool:
        """A complex pair stored as real ``√2 Re`` / ``√2 Im`` columns."""
        return self.complex_pair and len(self.partners) == 2

    def complex_sector(self, S: np.ndarray) -> np.ndarray:
        """The ``(3N, m_Γ)`` complex ``+q`` sector columns of this pair."""
        if not self.complex_pair:
            raise ValueError(f"irrep {self.label!r} is not a complex pair")
        if self.realified:
            return (
                S[:, self.partners[0]] + 1j * S[:, self.partners[1]]
            ) / np.sqrt(2.0)
        return S[:, self.partners[0]]

    @property
    def multiplicity(self) -> int:
        """``m_Γ``: number of distinct eigenvalues this block yields."""
        return int(self.partners[0].size)

    @property
    def n_modes(self) -> int:
        """Real modes contributed: ``d_Γ * m_Γ``."""
        return self.degeneracy * self.multiplicity

    @property
    def columns(self) -> np.ndarray:
        """All columns of this block, partner-major."""
        return np.concatenate(self.partners)


@dataclass(frozen=True)
class SymmetryBasis:
    """Unitary symmetry-adapted basis ``S`` with its irrep bookkeeping.

    Parameters
    ----------
    S : ndarray, shape (3N, 3N)
        Unitary matrix whose columns are symmetry-adapted DOF directions.
        Rows follow the DOF order of the FRESEAN selection
        (``3 * particle + component``).
    blocks : sequence of IrrepBlock
        One block per irrep present. Together the blocks must list every
        column of ``S`` exactly once.
    group : str
        Point-group label (``"C3"``, ``"D3"``, ``"I"``, …) for reports.
    meta : mapping
        Free-form provenance (axis, copy ordering, backend version).
        Stored but never interpreted here.
    """

    S: np.ndarray
    blocks: tuple[IrrepBlock, ...]
    group: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        S = np.asarray(self.S)
        if S.ndim != 2 or S.shape[0] != S.shape[1]:
            raise ValueError(f"S must be square; got shape {S.shape}")
        if S.shape[0] % 3 != 0:
            raise ValueError(f"S must act on 3N DOFs; got {S.shape[0]} rows")
        if np.iscomplexobj(S):
            S = S.astype(np.complex128, copy=False)
        else:
            S = S.astype(np.float64, copy=False)
        object.__setattr__(self, "S", S)
        blocks = tuple(self.blocks)
        if not blocks:
            raise ValueError("blocks must not be empty")
        labels = [b.label for b in blocks]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate irrep labels: {labels}")
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "meta", dict(self.meta))
        self._check_partition()

    # -- structure -------------------------------------------------------

    @property
    def n_dof(self) -> int:
        """``3N``."""
        return int(self.S.shape[0])

    @property
    def n_particles(self) -> int:
        """``N``."""
        return self.n_dof // 3

    @property
    def labels(self) -> tuple[str, ...]:
        """Irrep labels in block order."""
        return tuple(b.label for b in self.blocks)

    @property
    def is_complex(self) -> bool:
        return bool(np.iscomplexobj(self.S))

    def block(self, label: str) -> IrrepBlock:
        for b in self.blocks:
            if b.label == label:
                return b
        raise KeyError(f"no irrep {label!r} in basis; have {self.labels}")

    def isotypic_projector(self, label: str) -> np.ndarray:
        """Orthogonal projector onto the isotypic subspace of one irrep.

        ``P_Γ = S_Γ S_Γᴴ``, returned as a real ``(3N, 3N)`` matrix. For a
        complex pair both the ``+q`` and ``-q`` sectors are included, so
        ``P_E`` is the projector onto the real two-dimensional irrep.
        ``P_Γ`` is independent of the arbitrary unitary choice inside the
        block, ``P_Γ² = P_Γ``, and the projectors of every irrep sum to
        the identity.
        """
        block = self.block(label)
        if block.complex_pair:
            cols = block.complex_sector(self.S)
            proj = cols @ cols.conj().T
            proj = proj + proj.conj()
        else:
            cols = self.S[:, block.columns]
            proj = cols @ cols.conj().T
        return np.real(proj)

    def _check_partition(self) -> None:
        """Every column of ``S`` must be claimed exactly once.

        A one-partner ``complex_pair`` block claims its ``+q`` columns
        explicitly and its ``-q`` columns implicitly; the ``-q`` columns
        are therefore allowed to be missing from the listing. A realified
        pair lists both of its column sets. We only check that the
        explicitly listed columns are unique, in range, and that the total
        number of real modes equals ``3N``.
        """
        n = self.n_dof
        listed = np.concatenate([b.columns for b in self.blocks])
        if listed.min() < 0 or listed.max() >= n:
            raise ValueError("block columns out of range for S")
        if np.unique(listed).size != listed.size:
            raise ValueError("a column of S is claimed by more than one irrep")
        n_modes = sum(b.n_modes for b in self.blocks)
        if n_modes != n:
            raise ValueError(
                f"blocks yield {n_modes} real modes but S has {n} DOFs; "
                "every column must be claimed (complex pairs count twice)"
            )

    # -- numerical checks -------------------------------------------------

    def unitarity_error(self) -> float:
        """``max |SᴴS - I|``."""
        g = self.S.conj().T @ self.S
        return float(np.max(np.abs(g - np.eye(self.n_dof))))

    def validate(self, tol: float = 1e-8) -> None:
        """Raise if ``S`` is not unitary to ``tol`` or a complex block is
        not truly complex (its ``-q`` sector would then be missing)."""
        err = self.unitarity_error()
        if err > tol:
            raise ValueError(f"S is not unitary: max |SᴴS - I| = {err:.3e}")
        for b in self.blocks:
            if b.complex_pair and not b.realified:
                cols = self.S[:, b.partners[0]]
                if not np.iscomplexobj(cols) or np.max(np.abs(cols.imag)) < tol:
                    raise ValueError(
                        f"irrep {b.label!r} is marked complex_pair but its "
                        "columns are real; list it as a real irrep instead"
                    )

    # -- exchange format --------------------------------------------------

    def to_npz(self, path: str) -> None:
        """Write ``S`` and the block table to a NumPy ``.npz`` file.

        Layout (all keys are plain arrays so any language can read it):

        * ``S`` — the matrix.
        * ``group`` — 0-d string.
        * ``column_irrep`` — ``(3N,)`` string array: irrep label of each
          listed column (``""`` for columns that are implicit ``-q``
          sectors).
        * ``column_degenerate`` — ``(3N,)`` int: partner index ``μ`` of
          each listed column (``-1`` if unlisted).
        * ``column_multiple`` — ``(3N,)`` int: multiple index ``c`` of
          each listed column (``-1`` if unlisted).
        * ``complex_pair_labels`` — string array of labels whose blocks
          are complex pairs.
        """
        n = self.n_dof
        col_irrep = np.full(n, "", dtype=object)
        col_deg = np.full(n, -1, dtype=np.int64)
        col_mul = np.full(n, -1, dtype=np.int64)
        for b in self.blocks:
            for mu, cols in enumerate(b.partners):
                col_irrep[cols] = b.label
                col_deg[cols] = mu
                col_mul[cols] = np.arange(cols.size)
        np.savez(
            path,
            S=self.S,
            group=np.array(self.group),
            column_irrep=col_irrep.astype(str),
            column_degenerate=col_deg,
            column_multiple=col_mul,
            complex_pair_labels=np.array(
                [b.label for b in self.blocks if b.complex_pair], dtype=str
            ),
        )

    @classmethod
    def from_npz(cls, path: str) -> "SymmetryBasis":
        """Read a basis written by :meth:`to_npz` (or by the point-group backend)."""
        with np.load(path, allow_pickle=False) as data:
            S = np.asarray(data["S"])
            group = str(data["group"]) if "group" in data else ""
            col_irrep = np.asarray(data["column_irrep"]).astype(str)
            col_deg = np.asarray(data["column_degenerate"], dtype=np.intp)
            col_mul = (
                np.asarray(data["column_multiple"], dtype=np.intp)
                if "column_multiple" in data
                else None
            )
            pairs = (
                set(np.asarray(data["complex_pair_labels"]).astype(str))
                if "complex_pair_labels" in data
                else set()
            )
        return cls.from_column_labels(
            S,
            col_irrep,
            col_deg,
            column_multiple=col_mul,
            complex_pair_labels=pairs,
            group=group,
        )

    @classmethod
    def from_column_labels(
        cls,
        S: np.ndarray,
        column_irrep: Sequence[str],
        column_degenerate: Sequence[int],
        *,
        column_multiple: Optional[Sequence[int]] = None,
        complex_pair_labels: Iterable[str] = (),
        group: str = "",
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "SymmetryBasis":
        """Build a basis from per-column labels.

        This is the generic handoff from any basis constructor: give the
        matrix and, for each column, the irrep it carries and which
        degenerate partner ``μ`` it is. Columns with an empty label are
        treated as implicit ``-q`` sectors of a complex pair and ignored.

        Parameters
        ----------
        S : ndarray (3N, 3N)
        column_irrep : sequence of str, length 3N
        column_degenerate : sequence of int, length 3N
            Partner index ``μ`` per column. All partners of one irrep must
            list their multiples in the same order; if
            ``column_multiple`` is not given, the order of appearance
            within each partner is used.
        column_multiple : sequence of int, optional
            Multiple index ``c`` per column; aligns partners explicitly.
        complex_pair_labels : iterable of str
            Labels whose columns are the ``+q`` sector of a complex pair.
        """
        S = np.asarray(S)
        n = S.shape[0]
        irrep = np.asarray(list(column_irrep)).astype(str)
        deg = np.asarray(column_degenerate, dtype=np.intp)
        if irrep.shape != (n,) or deg.shape != (n,):
            raise ValueError(
                "column_irrep and column_degenerate must have length 3N"
            )
        mul = (
            None
            if column_multiple is None
            else np.asarray(column_multiple, dtype=np.intp)
        )
        pairs = set(complex_pair_labels)
        blocks: list[IrrepBlock] = []
        seen: list[str] = []
        for label in irrep:
            if label and label not in seen:
                seen.append(str(label))
        for label in seen:
            mask = irrep == label
            degs = np.unique(deg[mask])
            if degs.min() != 0 or not np.array_equal(
                degs, np.arange(degs.size)
            ):
                raise ValueError(
                    f"irrep {label!r}: degenerate indices must be "
                    f"0 … d_Γ-1, got {degs.tolist()}"
                )
            partners = []
            for mu in degs:
                cols = np.flatnonzero(mask & (deg == mu))
                if mul is not None:
                    cols = cols[np.argsort(mul[cols], kind="stable")]
                partners.append(cols)
            blocks.append(
                IrrepBlock(
                    label=label,
                    partners=tuple(partners),
                    complex_pair=label in pairs,
                )
            )
        return cls(S=S, blocks=tuple(blocks), group=group, meta=meta or {})

    # -- convenience ------------------------------------------------------

    def summary(self) -> str:
        """Human-readable report: irreps, and the symmetry elements found.

        The symmetry elements (rotation axes, mirror normals, inversion)
        come from ``meta["elements"]`` (see
        :mod:`pyfresean.symmetry.elements`) and are reported in the
        reference frame of the analysis; ``meta`` entries written by the
        constructors (fitted angle, geometry residual, frame rotation)
        are listed after them.
        """
        # imported here to keep basis.py free of constructor-side modules
        from pyfresean.symmetry.elements import (  # pylint: disable=import-outside-toplevel
            format_symmetry_elements,
        )

        lines = [
            f"group {self.group or '?'}: {self.n_particles} particles, "
            f"{self.n_dof} DOFs"
        ]
        for b in self.blocks:
            kind = "complex pair" if b.complex_pair else "real"
            lines.append(
                f"  {b.label:>4s}  d={b.degeneracy}  m={b.multiplicity:4d}  "
                f"modes={b.n_modes:4d}  ({kind})"
            )
        elements = self.meta.get("elements")
        if elements is not None:
            lines.append("symmetry elements in the reference frame:")
            lines.append(format_symmetry_elements(elements))
        if "fitted_angle" in self.meta:
            lines.append(
                "copy 0 -> copy 1 rotation fitted from the structure: "
                f"{np.rad2deg(float(self.meta['fitted_angle'])):.2f} deg "
                f"(ideal {360.0 / float(self.meta.get('order', 1)):.2f} deg)"
            )
        if "geometry_rmsd" in self.meta:
            lines.append(
                "RMS deviation of the reference from exact symmetry: "
                f"{float(self.meta['geometry_rmsd']):.3f} (structure units)"
            )
        if "frame_rotation_deg" in self.meta:
            lines.append(
                "frame rotation from the group's standard setting: "
                f"{float(self.meta['frame_rotation_deg']):.2f} deg"
            )
        return "\n".join(lines)
