"""Bridge to the point-group backend.

The external package (``HeydenLabASU-collab/PoGroSym``; import name
``pogrosym`` or ``pogropro``, living in ``05-PoGroSym/`` until that
repository is renamed) assembles the symmetry-adapted basis ``S`` of a
FRESEAN matrix for any finite three-dimensional point group from its
point-group library, the stored per-group tables: irrep matrices
``B_Γ(g)``, slices ``S_OΓ`` per orbit type and irrep, bead orbits
and stabilizers, and the frame rotation
``K`` from the group's standard setting onto the user's reference
structure. pyFRESEAN does not reimplement any of that; it consumes the
backend's ``AssembledBasis``:

* ``S`` — ``(3N, 3N)`` real orthogonal, rows in bead order
  (``3 * bead + component``), columns irrep-outer;
* per irrep block ``b``: ``slices[b]`` (its columns), ``block_dim[b]``
  (``d_Γ``, or ``2`` for a realified complex pair), ``mult[b]``
  (``m_Γ``) and ``block_kind[b]`` (``"real"`` or ``"complex"``);
* inside a block the columns are degenerate-outer: the ``m_Γ`` columns
  of partner ``μ = 0``, then those of ``μ = 1``, …; for a complex pair
  the two column sets are ``√2 Re S_q`` and ``√2 Im S_q``.

:func:`from_assembled` turns that into a :class:`SymmetryBasis`;
:func:`build_basis` runs the whole backend route (tables → frame fit →
bead permutations → assembly) on a FRESEAN selection; and
:func:`load_basis` accepts an ``AssembledBasis``, a mapping or object
with per-column labels, or an ``.npz`` written by
:meth:`SymmetryBasis.to_npz`, so a basis built on a cluster can be
loaded without importing the backend at analysis time.

Finding the package: :func:`import_pointgroup_backend` imports
``pogropro`` or ``pogrosym``; if neither is installed it also tries the
clone named by ``SYMMETRY_LIBRARY_PATH`` (or the ``path`` argument)
and its ``05-PoGroSym/`` subdirectory, since the repository is not yet
pip-installable. That variable is the backend clone, not the table
directory; the point-group library itself is ``library_dir``
(typically ``<clone>/05-PoGroSym/library``).
"""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

from pyfresean.symmetry.basis import IrrepBlock, SymmetryBasis
from pyfresean.symmetry.elements import symmetry_elements

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup

__all__ = [
    "POINTGROUP_MODULES",
    "build_basis",
    "from_assembled",
    "import_pointgroup_backend",
    "load_basis",
]

POINTGROUP_MODULES = ("pogropro", "pogrosym")
SYMMETRY_LIBRARY_PATH_ENV = "SYMMETRY_LIBRARY_PATH"

_INSTALL_HINT = (
    "The point-group backend is not importable. Clone "
    "https://github.com/HeydenLabASU-collab/PoGroSym and either install "
    "it, set SYMMETRY_LIBRARY_PATH=<clone> (the 05-PoGroSym directory is "
    "found automatically), or pass path=<clone> to "
    "import_pointgroup_backend(). Alternatively build the basis elsewhere "
    "and load it with load_basis('<file>.npz')."
)


def _candidate_dirs(path: Optional[str]) -> list[str]:
    roots = [path, os.environ.get(SYMMETRY_LIBRARY_PATH_ENV)]
    out: list[str] = []
    for root in roots:
        if not root:
            continue
        root = os.path.expanduser(root)
        for sub in ("", "05-PoGroSym", "05-PoGroPro"):
            candidate = os.path.join(root, sub) if sub else root
            if os.path.isdir(candidate) and candidate not in out:
                out.append(candidate)
    return out


def import_pointgroup_backend(path: Optional[str] = None) -> ModuleType:
    """Import the point-group backend under either package name.

    Tries ``pogropro`` then ``pogrosym`` on ``sys.path``; then, with
    ``path`` or ``$SYMMETRY_LIBRARY_PATH`` pointing at a clone of the
    point-group backend, the same names with the clone (and its
    ``05-PoGroSym/``) added to ``sys.path``. That path is the clone,
    not the point-group library of stored tables (``library_dir``).
    Raises :class:`ImportError` with an installation hint otherwise.
    """
    last: Optional[Exception] = None
    for name in POINTGROUP_MODULES:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            last = exc
    for directory in _candidate_dirs(path):
        if directory not in sys.path:
            sys.path.insert(0, directory)
        for name in POINTGROUP_MODULES:
            try:
                return importlib.import_module(name)
            except ImportError as exc:  # pragma: no cover - env dependent
                last = exc
    raise ImportError(_INSTALL_HINT) from last


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_assembled(obj: Any) -> bool:
    return all(
        hasattr(obj, attr)
        for attr in ("S", "blocks", "slices", "block_dim", "block_kind", "mult")
    )


def from_assembled(
    asm: Any, *, group: Optional[str] = None, validate: bool = True
) -> SymmetryBasis:
    """Convert a backend ``AssembledBasis`` into a :class:`SymmetryBasis`.

    Each block ``b`` becomes one :class:`IrrepBlock` with ``d_Γ`` partner
    arrays of ``m_Γ`` columns taken consecutively from ``slices[b]``;
    ``block_kind == "complex"`` marks a realified pair (two partners,
    ``complex_pair=True``). ``K``, ``perms`` and ``orbits`` are kept in
    ``meta`` when present.
    """
    S = np.asarray(asm.S)
    blocks: list[IrrepBlock] = []
    for label in asm.blocks:
        label = str(label)
        sl = asm.slices[label]
        cols = np.arange(S.shape[1], dtype=np.intp)[sl]
        d = int(asm.block_dim[label])
        m = int(asm.mult[label])
        if cols.size != d * m:
            raise ValueError(
                f"point-group block {label!r}: slice has {cols.size} columns "
                f"but d * m = {d} * {m}"
            )
        partners = tuple(cols[mu * m : (mu + 1) * m] for mu in range(d))
        kind = str(asm.block_kind[label])
        if kind == "complex":
            if d != 2:
                raise ValueError(
                    f"point-group block {label!r} is complex but has d = {d}"
                )
            blocks.append(IrrepBlock(label, partners, complex_pair=True))
        elif kind == "real":
            blocks.append(IrrepBlock(label, partners))
        else:
            raise ValueError(f"unknown point-group block kind {kind!r}")
    meta: dict[str, Any] = {"source": "pointgroup.AssembledBasis"}
    for key in ("K", "perms", "orbits"):
        value = getattr(asm, key, None)
        if value is not None:
            meta[key] = value
    rotations = getattr(asm, "Rsys", None)
    if rotations is not None:
        meta["elements"] = symmetry_elements(list(rotations))
    frame = getattr(asm, "K", None)
    if frame is not None:
        frame = np.asarray(frame, dtype=np.float64)
        cos_t = np.clip((np.trace(frame) - 1.0) / 2.0, -1.0, 1.0)
        meta["frame_rotation_deg"] = float(np.degrees(np.arccos(cos_t)))
    if group is None:
        group = str(getattr(getattr(asm, "pg", None), "name", "") or "")
    basis = SymmetryBasis(S=S, blocks=tuple(blocks), group=group, meta=meta)
    if validate:
        basis.validate()
    return basis


def _apply_operation(
    cols: np.ndarray, perm: np.ndarray, rotation: np.ndarray
) -> np.ndarray:
    """``D(g) @ cols`` for ``D(g) = T(g) ⊗ R(g)``: bead ``i`` goes to
    ``perm[i]`` and its 3-vector is rotated by ``R(g)``."""
    n = perm.size
    blocks = cols.reshape(n, 3, -1)
    out = np.empty_like(blocks)
    out[perm] = np.einsum("ab,ibk->iak", rotation, blocks)
    return out.reshape(cols.shape)


def _two_dim_block_is_complex_type(
    S: np.ndarray,
    cols: np.ndarray,
    m: int,
    perms: np.ndarray,
    rotations: Sequence[np.ndarray],
    tol: float = 1e-6,
) -> bool:
    """Is a 2-D block a realified complex pair or a real-type irrep?

    The block's ``2 × 2`` representation matrices ``B(g)`` are read off
    ``S_bᴴ D(g) S_b`` (traces of the ``m × m`` partner sub-blocks). A
    realified complex pair has commuting ``B(g)`` (all plane rotations);
    a real-type two-dimensional irrep has non-commuting ones.
    """
    sb = S[:, cols]
    mats = []
    for perm, rot in zip(perms, rotations):
        t = sb.T @ _apply_operation(sb, np.asarray(perm, dtype=np.intp), rot)
        b = (
            np.array(
                [
                    [np.trace(t[:m, :m]), np.trace(t[:m, m:])],
                    [np.trace(t[m:, :m]), np.trace(t[m:, m:])],
                ]
            )
            / m
        )
        mats.append(b)
    for i, bi in enumerate(mats):
        for bj in mats[i + 1 :]:
            if np.max(np.abs(bi @ bj - bj @ bi)) > tol:
                return False
    return True


def _from_pipeline_npz(path: str) -> SymmetryBasis:
    """Read the ``basis.npz`` written by the backend's run script."""
    with np.load(path, allow_pickle=False) as data:
        S = np.asarray(data["S"], dtype=np.float64)
        labels = [str(x) for x in np.asarray(data["irreps"]).reshape(-1)]
        starts = np.asarray(data["starts"], dtype=np.intp).reshape(-1)
        stops = np.asarray(data["stops"], dtype=np.intp).reshape(-1)
        mult = np.asarray(data["mult"], dtype=np.intp).reshape(-1)
        dims = np.asarray(data["dims"], dtype=np.intp).reshape(-1)
        perms = (
            np.asarray(data["perms"], dtype=np.intp)
            if "perms" in data.files
            else None
        )
        rotations = (
            [np.asarray(r, dtype=np.float64) for r in np.asarray(data["R_sys"])]
            if "R_sys" in data.files
            else None
        )
        frame = (
            np.asarray(data["K"], dtype=np.float64)
            if "K" in data.files
            else None
        )
    blocks: list[IrrepBlock] = []
    for label, start, stop, m, d in zip(labels, starts, stops, mult, dims):
        cols = np.arange(start, stop, dtype=np.intp)
        if cols.size != d * m:
            raise ValueError(
                f"block {label!r}: {cols.size} columns but d * m = {d} * {m}"
            )
        partners = tuple(cols[mu * m : (mu + 1) * m] for mu in range(d))
        complex_pair = False
        if d == 2:
            if perms is None or rotations is None:
                raise ValueError(
                    "basis.npz lacks perms/R_sys; cannot tell whether the "
                    f"2-D block {label!r} is a realified complex pair"
                )
            complex_pair = _two_dim_block_is_complex_type(
                S, cols, int(m), perms, rotations
            )
        blocks.append(IrrepBlock(label, partners, complex_pair=complex_pair))
    meta: dict[str, Any] = {"source": f"pipeline basis.npz: {path}"}
    if perms is not None:
        meta["perms"] = perms
    if rotations is not None:
        meta["elements"] = symmetry_elements(rotations)
    if frame is not None:
        meta["K"] = frame
        cos_t = np.clip((np.trace(frame) - 1.0) / 2.0, -1.0, 1.0)
        meta["frame_rotation_deg"] = float(np.degrees(np.arccos(cos_t)))
    return SymmetryBasis(S=S, blocks=tuple(blocks), group="", meta=meta)


def load_basis(
    source: Union[str, Mapping[str, Any], Any],
    *,
    group: Optional[str] = None,
) -> SymmetryBasis:
    """Turn point-group backend output into a :class:`SymmetryBasis`.

    Parameters
    ----------
    source : str, AssembledBasis, mapping, or object
        A path to an ``.npz`` in the :meth:`SymmetryBasis.to_npz`
        layout or in the layout the backend's run script writes
        (``basis.npz`` with ``S, irreps, starts, stops, mult, dims,
        R_sys, perms, K``); a backend ``AssembledBasis`` (see
        :func:`from_assembled`);
        or a mapping / object exposing ``S``, ``column_irrep``,
        ``column_degenerate`` (optionally ``column_multiple``,
        ``complex_pair_labels``, ``group``).
    group : str, optional
        Overrides the stored group label.

    Returns
    -------
    SymmetryBasis
        Validated for unitarity (``tol = 1e-8``).
    """
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with np.load(str(source), allow_pickle=False) as data:
            pipeline_layout = "starts" in data.files and "irreps" in data.files
        if pipeline_layout:
            basis = _from_pipeline_npz(str(source))
        else:
            basis = SymmetryBasis.from_npz(str(source))
        if group is not None:
            basis = SymmetryBasis(
                S=basis.S, blocks=basis.blocks, group=group, meta=basis.meta
            )
        basis.validate()
        return basis

    if _is_assembled(source):
        return from_assembled(source, group=group)

    S = _get(source, "S")
    irrep = _get(source, "column_irrep")
    deg = _get(source, "column_degenerate")
    if S is None or irrep is None or deg is None:
        raise TypeError(
            "load_basis needs an AssembledBasis, a .npz path, or "
            "S, column_irrep and column_degenerate (as keys or attributes)"
        )
    pairs = _get(source, "complex_pair_labels", ())
    pairs = [str(p) for p in np.asarray(list(pairs)).reshape(-1)]
    label = group if group is not None else str(_get(source, "group", "") or "")
    basis = SymmetryBasis.from_column_labels(
        np.asarray(S),
        np.asarray(irrep).astype(str),
        np.asarray(deg, dtype=np.intp),
        column_multiple=_get(source, "column_multiple"),
        complex_pair_labels=pairs,
        group=label,
        meta={"source": type(source).__name__},
    )
    basis.validate()
    return basis


def _frame_from_axis(axis: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal frame ``K`` whose third column is ``axis``
    (the backend's standard setting puts the principal axis along z)."""
    z = np.asarray(axis, dtype=np.float64)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0.0, 0.0])
    if abs(z @ helper) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    x = helper - (helper @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _cyclic_frame_and_perms(
    atomgroup: "AtomGroup", copies: Sequence[Any], X: np.ndarray, pg: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Frame ``K`` and bead permutations of every element of a cyclic
    group from the copy layout (no nearest-neighbour matching).

    The axis is fitted through the copies with the convention that copy
    ``0 → 1`` is a positive rotation; each element ``R_sys(g) = K R(g) Kᵀ``
    is classified as ``C_n^k`` about ``±axis`` and maps copy ``c`` to
    ``c ± k``.
    """
    from pyfresean.symmetry.cyclic import (  # pylint: disable=import-outside-toplevel
        copy_layout,
        cyclic_axis,
    )
    from pyfresean.symmetry.elements import (  # pylint: disable=import-outside-toplevel
        classify_operation,
    )

    layout = copy_layout(atomgroup, copies)
    n, _ = layout.shape
    if int(pg.order) != n:
        raise ValueError(
            f"group {pg.name} has order {pg.order} but {n} copies were given; "
            "`copies` is only for cyclic groups C_n with n copies"
        )
    axis, _ = cyclic_axis(X, layout)
    K = _frame_from_axis(axis)
    perms = np.empty((n, layout.size), dtype=int)
    for g, R in enumerate(pg.elements):
        el = classify_operation(K @ np.asarray(R, dtype=np.float64) @ K.T)
        if el.kind == "E":
            shift = 0
        elif el.kind == "C":
            sign = 1 if float(el.axis @ axis) > 0 else -1
            shift = (sign * el.power * (n // el.order)) % n
        else:
            raise ValueError(
                f"group {pg.name} contains an improper operation; "
                "`copies` is only for cyclic groups C_n"
            )
        for c in range(n):
            perms[g, layout[c]] = layout[(c + shift) % n]
    return K, perms


def build_basis(
    atomgroup: "AtomGroup",
    group: str,
    *,
    reference_positions: Optional[np.ndarray] = None,
    library_dir: Optional[str] = None,
    frame: Optional[np.ndarray] = None,
    perms: Optional[Sequence[Sequence[int]]] = None,
    copies: Optional[Sequence[Any]] = None,
    match_tol: float = 0.0,
    fit_samples: int = 4000,
    fit_seed: int = 0,
    library_path: Optional[str] = None,
    log=None,
    verbose: bool = True,
) -> SymmetryBasis:
    """Build a symmetry-adapted basis from the point-group backend.

    Runs the backend route: load (or build and cache) the group tables,
    fit the frame rotation ``K`` from the group's standard setting onto
    the reference structure, find the bead permutation of every group
    element by nearest-neighbour matching, and assemble ``S`` from the
    stored slices. Requires the point-group backend to be importable
    (see :func:`import_pointgroup_backend`).

    Parameters
    ----------
    atomgroup : AtomGroup
        The selection passed to :class:`FRESEAN`. Its atom order is the
        bead order of ``S``.
    group : str
        Point-group name in the backend's spelling (``"C3"``, ``"D3"``,
        ``"T"``, ``"O"``, ``"I"``, ``"Ih"``, ``"C4v"``, …).
    reference_positions : ndarray (N, 3), optional
        Positions in the frame the correlation matrix is computed in
        (the aligned frame); defaults to ``atomgroup.positions``. They
        are centred on the mass-weighted centroid before the fit.
    library_dir : str, optional
        Directory of the point-group library: the stored ``<group>.npz``
        tables. When omitted the tables are built in memory (seconds
        for small groups).
    frame : ndarray (3, 3), optional
        ``K`` if already known (e.g. ``np.eye(3)`` when the reference is
        in the group's standard setting); otherwise fitted.
    perms : sequence of int sequences, optional
        ``(|G|, N)`` bead permutations in the backend's element order,
        when the correspondence is known; skips the nearest-neighbour
        matching.
    copies : sequence of AtomGroups, optional
        For a cyclic group ``C_n`` only: the ``n`` symmetry-related copies
        of the asymmetric unit in matching internal order (as for
        :func:`pyfresean.symmetry.cyclic_basis`). The frame is then taken
        from the axis fitted through the copies and the bead permutations
        follow from the copy layout, so no nearest-neighbour matching is
        done. Use this for proteins, whose reference structures deviate
        from exact symmetry by more than the matching tolerance allows
        (a few Å for PCNA); ``frame`` and ``perms`` are then ignored.
    match_tol : float
        Bead-matching tolerance in the units of ``reference_positions``
        (``0`` → 25 % of the shortest bead-bead distance).
    fit_samples, fit_seed : int
        Random-rotation search size and seed of the backend's frame fit.
    library_path : str, optional
        Clone of the point-group backend, if it is not installed and
        ``$SYMMETRY_LIBRARY_PATH`` is unset. Not the table directory;
        that is ``library_dir``.
    log : callable, optional
        The backend's progress printer; silent by default.
    verbose : bool
        Print :meth:`SymmetryBasis.summary`: the irreps, every symmetry
        element (rotation axes, mirror normals, inversion) in the
        reference frame as read off the fitted frame ``K``, and the
        rotation from the group's standard setting.

    Returns
    -------
    SymmetryBasis
        With ``meta["K"]``, ``meta["perms"]``, ``meta["orbits"]`` and
        ``meta["library"]`` (which point-group library was used: group,
        order, block names, and ``library_dir``).
    """
    backend = import_pointgroup_backend(library_path)
    libgen = importlib.import_module(f"{backend.__name__}.libgen")
    adapt = importlib.import_module(f"{backend.__name__}.adapt")
    quiet = log if log is not None else (lambda *_args, **_kw: None)

    if reference_positions is None:
        reference_positions = np.asarray(atomgroup.positions, dtype=np.float64)
    X = np.asarray(reference_positions, dtype=np.float64)
    if X.shape != (atomgroup.n_atoms, 3):
        raise ValueError(
            f"reference_positions must have shape ({atomgroup.n_atoms}, 3); "
            f"got {X.shape}"
        )
    masses = np.asarray(atomgroup.masses, dtype=np.float64)
    if masses.sum() > 0:
        X = X - (masses @ X) / masses.sum()
    else:
        X = X - X.mean(axis=0)

    lib = libgen.load_or_build(group, library_dir, log=quiet)
    if copies is not None:
        K, perms = _cyclic_frame_and_perms(atomgroup, copies, X, lib.pg)
        frame = K
    if frame is None:
        K = adapt.fit_frame(
            X, lib.pg, n_random=int(fit_samples), seed=int(fit_seed), log=quiet
        )
    else:
        K = np.asarray(frame, dtype=np.float64).reshape(3, 3)
    asm = libgen.assemble_basis(
        X,
        lib,
        K=K,
        tol=float(match_tol),
        log=quiet,
        perms=None if perms is None else np.asarray(perms, dtype=int),
    )
    basis = from_assembled(asm, group=str(lib.pg.name))
    basis.meta["library"] = {
        "group": str(lib.pg.name),
        "order": int(lib.pg.order),
        "blocks": [str(b) for b in lib.blocks],
        "library_dir": library_dir,
    }
    if verbose:
        print(basis.summary())
    return basis
