"""Regenerate the symmetry-adaptation regression references.

Writes ``pyfresean/tests/data/symmetry_ref/*.npz``, read by
``pyfresean/tests/symmetry/test_symmetry_regression.py``. The inputs are
fully deterministic (seeded NumPy generators, fixed sizes), so the
references change only when the symmetry-adaptation code changes its
numerical behaviour — which is exactly what the regression tests are
meant to catch.

Three references are produced:

``c3_trajectory_ref.npz``
    End-to-end :class:`FRESEAN` run with ``symmetry=cyclic_basis(...)`` on
    a synthetic ``C_3`` assembly (3 copies × 4 beads, 96 frames, 8
    frequency bins): eigenvalues, ``ε(ω)``, irrep labels, VDoS, and the
    projector onto the top-3 modes of every irrep at ``ω = 0``.

``d3_library_ref.npz``
    A ``D_3`` basis assembled by the point-group backend (stored in the
    ``SymmetryBasis.to_npz`` layout inside the same file under the
    ``basis/`` prefix) applied to a seeded random SPD matrix and to its
    group average: eigenvalues, ``ε``, labels, top-mode projectors. This
    exercises a real two-dimensional irrep and realified complex pairs
    *without* needing the backend at test time.

``c3_library_ref.npz``
    The backend's ``C_3`` basis for the same toy assembly as the
    trajectory reference, stored so the built-in ``cyclic_basis`` can be
    checked against it (isotypic projectors) without the backend.

Usage::

    SYMMETRY_LIBRARY_PATH=<clone> python devtools/scripts/generate_symmetry_ref.py

The backend is required for the two ``*_library_ref`` files; without it
only the trajectory reference is regenerated (``--trajectory-only``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pyfresean import FRESEAN
from pyfresean.symmetry import (
    build_basis,
    cyclic_basis,
    symmetry_adapted_modes,
)
from pyfresean.tests.symmetry.regression_setup import (
    AXIS,
    C3_M,
    C3_N,
    C3_NCORR,
    C3_SEED_VELOCITY,
    D3_SEED_GEOMETRY,
    D3_SEED_MATRIX,
    TOP_K,
    c3_universe,
    top_projectors,
)
from pyfresean.tests.symmetry.toys import group_averaged_matrix

OUT_DIR = (
    Path(__file__).resolve().parents[2]
    / "pyfresean"
    / "tests"
    / "data"
    / "symmetry_ref"
)


def write_c3_trajectory_ref(path: Path) -> None:
    u, copies, _ = c3_universe()
    basis = cyclic_basis(u.atoms, copies, axis=AXIS, verbose=False)
    analysis = FRESEAN(u, n_corr=C3_NCORR, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run()
    res = analysis.results
    modes = symmetry_adapted_modes(res.corr_matrix, basis)
    proj = top_projectors(modes, 0, TOP_K)
    np.savez(
        path,
        freqs=res.freqs,
        eigenvalues=res.eigenvalues,
        epsilon=res.symmetry_epsilon,
        irreps=res.mode_irreps.astype(str),
        degenerate=res.mode_degenerate,
        irrep_rank=res.mode_irrep_rank,
        vdos_total=res.vdos_total,
        avg_temperature=np.float64(res.avg_temperature),
        **{f"projector/{k}": v for k, v in proj.items()},
    )


def d3_structure():
    """Two free orbits of ``D_3``: 12 beads."""
    from pyfresean.symmetry.pointgroup import import_pointgroup_backend

    backend = import_pointgroup_backend()
    lib = backend.libgen.load_or_build("D3", None, log=lambda *a, **k: None)
    rng = np.random.default_rng(D3_SEED_GEOMETRY)
    x0 = rng.normal(size=(2, 3)) * 5.0
    return np.concatenate([x0 @ R.T for R in lib.pg.elements]), lib


def _basis_arrays(basis, tmp: Path) -> dict[str, np.ndarray]:
    basis.to_npz(str(tmp))
    with np.load(tmp, allow_pickle=False) as data:
        return {f"basis/{k}": np.asarray(data[k]) for k in data.files}


def write_d3_library_ref(path: Path) -> None:
    from pyfresean.tests.utils import make_Universe

    X, _ = d3_structure()
    u = make_Universe(extras=("masses",), size=(X.shape[0], 1, 1), n_frames=1)
    u.atoms.masses = np.ones(X.shape[0])
    basis = build_basis(
        u.atoms, "D3", reference_positions=X, frame=np.eye(3), verbose=False
    )
    rng = np.random.default_rng(D3_SEED_MATRIX)
    a = rng.normal(size=(basis.n_dof, basis.n_dof))
    a = a @ a.T
    raw = symmetry_adapted_modes(a, basis)
    proj = top_projectors(raw, 0, TOP_K)
    tmp = path.with_suffix(".basis.tmp.npz")
    arrays = _basis_arrays(basis, tmp)
    tmp.unlink()
    np.savez(
        path,
        matrix=a,
        eigenvalues=raw.eigenvalues[0],
        epsilon=np.float64(raw.epsilon[0]),
        irreps=raw.irreps[0].astype(str),
        degenerate=raw.degenerate[0],
        irrep_rank=raw.irrep_rank[0],
        **{f"projector/{k}": v for k, v in proj.items()},
        **arrays,
    )


def write_c3_library_ref(path: Path) -> None:
    u, _, pos = c3_universe()
    basis = build_basis(u.atoms, "C3", reference_positions=pos, verbose=False)
    _, avg = group_averaged_matrix(C3_N, C3_M, AXIS, seed=C3_SEED_VELOCITY)
    modes = symmetry_adapted_modes(avg, basis)
    tmp = path.with_suffix(".basis.tmp.npz")
    arrays = _basis_arrays(basis, tmp)
    tmp.unlink()
    np.savez(
        path,
        eigenvalues=modes.eigenvalues[0],
        irreps=modes.irreps[0].astype(str),
        **arrays,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--trajectory-only",
        action="store_true",
        help="skip the two references that need the point-group backend",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_c3_trajectory_ref(args.out_dir / "c3_trajectory_ref.npz")
    print(f"wrote {args.out_dir / 'c3_trajectory_ref.npz'}")
    if args.trajectory_only:
        return
    write_d3_library_ref(args.out_dir / "d3_library_ref.npz")
    print(f"wrote {args.out_dir / 'd3_library_ref.npz'}")
    write_c3_library_ref(args.out_dir / "c3_library_ref.npz")
    print(f"wrote {args.out_dir / 'c3_library_ref.npz'}")


if __name__ == "__main__":
    main()
