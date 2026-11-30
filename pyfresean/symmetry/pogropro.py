"""Bridge to PoGroPro, the general point-group basis library.

PoGroPro (``HeydenLabASU-collab/PoGroSym``; Python package ``pogrosym``
in its ``05-PoGroSym/`` directory until the rename) assembles the
symmetry-adapted basis ``S`` of a FRESEAN matrix for any finite
three-dimensional point group from stored per-group tables: irrep
matrices ``B_Γ(g)``, slices ``S_OΓ`` per orbit type and irrep, bead
orbits and stabilizers, and the frame rotation ``K`` from the group's
standard setting onto the user's reference structure. pyFRESEAN does
not reimplement any of that; it consumes PoGroPro's ``AssembledBasis``:

* ``S`` — ``(3N, 3N)`` real orthogonal, rows in bead order
  (``3 * bead + component``), columns irrep-outer;
* per irrep block ``b``: ``slices[b]`` (its columns), ``block_dim[b]``
  (``d_Γ``, or ``2`` for a realified complex pair), ``mult[b]``
  (``m_Γ``) and ``block_kind[b]`` (``"real"`` or ``"complex"``);
* inside a block the columns are degenerate-outer: the ``m_Γ`` columns
  of partner ``μ = 0``, then those of ``μ = 1``, …; for a complex pair
  the two column sets are ``√2 Re S_q`` and ``√2 Im S_q``.

:func:`from_assembled` turns that into a :class:`SymmetryBasis`;
:func:`build_basis` runs the whole PoGroPro route (library → frame fit →
bead permutations → assembly) on a FRESEAN selection; and
:func:`basis_from_pogropro` accepts an ``AssembledBasis``, a mapping or
object with per-column labels, or an ``.npz`` written by
:meth:`SymmetryBasis.to_npz`, so a basis built on a cluster can be
loaded without importing PoGroPro at analysis time.

Finding the package: :func:`import_pogropro` imports ``pogropro`` or
``pogrosym``; if neither is installed it also tries the directory named
by the ``POGROPRO_PATH`` environment variable (or the ``path`` argument)
and its ``05-PoGroSym/`` subdirectory, since the repository is not yet
pip-installable.
"""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

from pyfresean.symmetry.basis import IrrepBlock, SymmetryBasis

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup

__all__ = [
    "POGROPRO_MODULES",
    "basis_from_pogropro",
    "build_basis",
    "from_assembled",
    "import_pogropro",
]

POGROPRO_MODULES = ("pogropro", "pogrosym")
POGROPRO_PATH_ENV = "POGROPRO_PATH"

_INSTALL_HINT = (
    "PoGroPro is not importable. Clone "
    "https://github.com/HeydenLabASU-collab/PoGroSym and either install "
    "it, set POGROPRO_PATH=<clone> (the 05-PoGroSym directory is found "
    "automatically), or pass path=<clone> to import_pogropro(). "
    "Alternatively build the basis elsewhere and load it with "
    "basis_from_pogropro('<file>.npz')."
)


def _candidate_dirs(path: Optional[str]) -> list[str]:
    roots = [path, os.environ.get(POGROPRO_PATH_ENV)]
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


def import_pogropro(path: Optional[str] = None) -> ModuleType:
    """Import PoGroPro under whichever package name is available.

    Tries ``pogropro`` then ``pogrosym`` on ``sys.path``; then, with
    ``path`` or ``$POGROPRO_PATH`` pointing at a clone, the same names
    with the clone (and its ``05-PoGroSym/``) added to ``sys.path``.
    Raises :class:`ImportError` with an installation hint otherwise.
    """
    last: Optional[Exception] = None
    for name in POGROPRO_MODULES:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            last = exc
    for directory in _candidate_dirs(path):
        if directory not in sys.path:
            sys.path.insert(0, directory)
        for name in POGROPRO_MODULES:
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
    """Convert a PoGroPro ``AssembledBasis`` into a :class:`SymmetryBasis`.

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
                f"PoGroPro block {label!r}: slice has {cols.size} columns "
                f"but d * m = {d} * {m}"
            )
        partners = tuple(cols[mu * m : (mu + 1) * m] for mu in range(d))
        kind = str(asm.block_kind[label])
        if kind == "complex":
            if d != 2:
                raise ValueError(
                    f"PoGroPro block {label!r} is complex but has d = {d}"
                )
            blocks.append(IrrepBlock(label, partners, complex_pair=True))
        elif kind == "real":
            blocks.append(IrrepBlock(label, partners))
        else:
            raise ValueError(f"unknown PoGroPro block kind {kind!r}")
    meta: dict[str, Any] = {"source": "pogropro.AssembledBasis"}
    for key in ("K", "perms", "orbits"):
        value = getattr(asm, key, None)
        if value is not None:
            meta[key] = value
    if group is None:
        group = str(getattr(getattr(asm, "pg", None), "name", "") or "")
    basis = SymmetryBasis(S=S, blocks=tuple(blocks), group=group, meta=meta)
    if validate:
        basis.validate()
    return basis


def basis_from_pogropro(
    source: Union[str, Mapping[str, Any], Any],
    *,
    group: Optional[str] = None,
) -> SymmetryBasis:
    """Turn PoGroPro output into a :class:`SymmetryBasis`.

    Parameters
    ----------
    source : str, AssembledBasis, mapping, or object
        A path to an ``.npz`` in the :meth:`SymmetryBasis.to_npz`
        layout; a PoGroPro ``AssembledBasis`` (see :func:`from_assembled`);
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
            "basis_from_pogropro needs an AssembledBasis, a .npz path, or "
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


def build_basis(
    atomgroup: "AtomGroup",
    group: str,
    *,
    reference_positions: Optional[np.ndarray] = None,
    library_dir: Optional[str] = None,
    frame: Optional[np.ndarray] = None,
    perms: Optional[Sequence[Sequence[int]]] = None,
    match_tol: float = 0.0,
    fit_samples: int = 4000,
    fit_seed: int = 0,
    pogropro_path: Optional[str] = None,
    log=None,
) -> SymmetryBasis:
    """Build a symmetry-adapted basis with PoGroPro for a FRESEAN selection.

    Runs PoGroPro's library route: load (or build and cache) the group
    library, fit the frame rotation ``K`` from the group's standard
    setting onto the reference structure, find the bead permutation of
    every group element by nearest-neighbour matching, and assemble
    ``S`` from the stored slices. Requires PoGroPro to be importable
    (see :func:`import_pogropro`).

    Parameters
    ----------
    atomgroup : AtomGroup
        The selection passed to :class:`FRESEAN`. Its atom order is the
        bead order of ``S``.
    group : str
        Point-group name in PoGroPro's spelling (``"C3"``, ``"D3"``,
        ``"T"``, ``"O"``, ``"I"``, ``"Ih"``, ``"C4v"``, …).
    reference_positions : ndarray (N, 3), optional
        Positions in the frame the correlation matrix is computed in
        (the aligned frame); defaults to ``atomgroup.positions``. They
        are centred on the mass-weighted centroid before the fit.
    library_dir : str, optional
        Directory of PoGroPro's stored ``<group>.npz`` tables. When
        omitted the library is built in memory (seconds for small
        groups).
    frame : ndarray (3, 3), optional
        ``K`` if already known (e.g. ``np.eye(3)`` when the reference is
        in the group's standard setting); otherwise fitted.
    perms : sequence of int sequences, optional
        ``(|G|, N)`` bead permutations in the library's element order,
        when the correspondence is known; skips the nearest-neighbour
        matching.
    match_tol : float
        Bead-matching tolerance in the units of ``reference_positions``
        (``0`` → 25 % of the shortest bead-bead distance).
    fit_samples, fit_seed : int
        Random-rotation search size and seed of PoGroPro's frame fit.
    pogropro_path : str, optional
        Clone directory, if PoGroPro is not installed and
        ``$POGROPRO_PATH`` is unset.
    log : callable, optional
        PoGroPro's progress printer; silent by default.

    Returns
    -------
    SymmetryBasis
        With ``meta["K"]``, ``meta["perms"]``, ``meta["orbits"]`` and
        ``meta["library"]``.
    """
    pogro = import_pogropro(pogropro_path)
    libgen = importlib.import_module(f"{pogro.__name__}.libgen")
    adapt = importlib.import_module(f"{pogro.__name__}.adapt")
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
    return basis
