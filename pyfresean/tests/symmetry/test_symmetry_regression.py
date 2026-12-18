"""Regression tests for symmetry adaptation against stored references.

The references in ``pyfresean/tests/data/symmetry_ref/`` were produced
by ``devtools/scripts/generate_symmetry_ref.py`` from fully deterministic
inputs (see :mod:`pyfresean.tests.symmetry.regression_setup`). A failure
here means the numerical behaviour of the symmetry-adaptation code
changed — eigenvalues, ``ε(ω)``, irrep assignment, or the mode subspaces.
If the change is intended, regenerate the references with that script
and say so in the CHANGELOG.

Unlike the other symmetry tests, which check mathematical identities,
these pin the actual numbers. Tolerances: eigenvalues ``rtol = 1e-7``,
``ε`` ``atol = 1e-7``, projectors ``atol = 1e-6`` (LAPACK/BLAS variation
across platforms is ~1e-12 relative); labels are compared exactly.
"""

from pathlib import Path

import numpy as np
import pytest

from pyfresean import FRESEAN
from pyfresean.symmetry import (
    SymmetryBasis,
    cyclic_basis,
    symmetry_adapted_modes,
    symmetry_epsilon,
)
from pyfresean.tests.symmetry.regression_setup import (
    AXIS,
    C3_M,
    C3_N,
    C3_NCORR,
    C3_SEED_VELOCITY,
    TOP_K,
    c3_universe,
    top_projectors,
)
from pyfresean.tests.symmetry.toys import group_averaged_matrix

REF_DIR = Path(__file__).resolve().parents[1] / "data" / "symmetry_ref"

RTOL_EIG = 1e-7
ATOL_EPS = 1e-7
ATOL_PROJ = 1e-6


def _load(name: str):
    path = REF_DIR / name
    if not path.exists():
        pytest.skip(f"missing reference {path}; run generate_symmetry_ref.py")
    return np.load(path, allow_pickle=False)


def _basis_from_ref(data) -> SymmetryBasis:
    return SymmetryBasis.from_column_labels(
        data["basis/S"],
        data["basis/column_irrep"].astype(str),
        data["basis/column_degenerate"],
        column_multiple=data["basis/column_multiple"],
        complex_pair_labels=set(data["basis/complex_pair_labels"].astype(str)),
        group=str(data["basis/group"]),
    )


def _check_projectors(data, modes, bin_index=0):
    proj = top_projectors(modes, bin_index, TOP_K)
    for label, p in proj.items():
        assert np.allclose(
            p, data[f"projector/{label}"], atol=ATOL_PROJ
        ), f"top-{TOP_K} {label} subspace changed"


def test_c3_trajectory_end_to_end():
    data = _load("c3_trajectory_ref.npz")
    u, copies, _ = c3_universe()
    basis = cyclic_basis(u.atoms, copies, axis=AXIS, verbose=False)
    analysis = FRESEAN(u, n_corr=C3_NCORR, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run()
    res = analysis.results
    assert np.allclose(res.freqs, data["freqs"])
    assert np.allclose(res.eigenvalues, data["eigenvalues"], rtol=RTOL_EIG)
    assert np.allclose(res.symmetry_epsilon, data["epsilon"], atol=ATOL_EPS)
    assert np.array_equal(res.mode_irreps.astype(str), data["irreps"])
    assert np.array_equal(res.mode_degenerate, data["degenerate"])
    assert np.array_equal(res.mode_irrep_rank, data["irrep_rank"])
    assert np.allclose(res.vdos_total, data["vdos_total"], rtol=1e-7)
    assert np.isclose(res.avg_temperature, float(data["avg_temperature"]))
    modes = symmetry_adapted_modes(res.corr_matrix, basis)
    _check_projectors(data, modes)


def test_d3_library_basis_on_random_matrix():
    data = _load("d3_library_ref.npz")
    basis = _basis_from_ref(data)
    basis.validate()
    assert basis.group == "D3"
    assert (
        basis.block("E").degeneracy == 2 and not basis.block("E").complex_pair
    )
    modes = symmetry_adapted_modes(data["matrix"], basis)
    assert np.allclose(modes.eigenvalues[0], data["eigenvalues"], rtol=RTOL_EIG)
    assert np.isclose(modes.epsilon[0], float(data["epsilon"]), atol=ATOL_EPS)
    assert np.isclose(
        symmetry_epsilon(data["matrix"], basis),
        float(data["epsilon"]),
        atol=ATOL_EPS,
    )
    assert np.array_equal(modes.irreps[0].astype(str), data["irreps"])
    assert np.array_equal(modes.degenerate[0], data["degenerate"])
    assert np.array_equal(modes.irrep_rank[0], data["irrep_rank"])
    _check_projectors(data, modes)


def test_c3_library_basis_matches_cyclic_basis():
    """The built-in C_n constructor must keep agreeing with the stored
    library basis: same isotypic subspaces, same eigenvalues."""
    data = _load("c3_library_ref.npz")
    library = _basis_from_ref(data)
    library.validate()
    assert library.block("E").realified
    u, copies, _ = c3_universe()
    ours = cyclic_basis(u.atoms, copies, axis=AXIS, verbose=False)
    for label in ("A", "E"):
        b_lib, b_our = library.block(label), ours.block(label)
        if b_lib.complex_pair:
            c_lib = b_lib.complex_sector(library.S)
            c_our = b_our.complex_sector(ours.S)
            p_lib = np.real(c_lib @ c_lib.conj().T) * 2.0
            p_our = np.real(c_our @ c_our.conj().T) * 2.0
        else:
            p_lib = np.real(
                library.S[:, b_lib.columns]
                @ library.S[:, b_lib.columns].conj().T
            )
            p_our = np.real(
                ours.S[:, b_our.columns] @ ours.S[:, b_our.columns].conj().T
            )
        assert np.allclose(p_lib, p_our, atol=1e-6), f"{label} subspace differs"
    _, avg = group_averaged_matrix(C3_N, C3_M, AXIS, seed=C3_SEED_VELOCITY)
    ref = symmetry_adapted_modes(avg, library)
    mine = symmetry_adapted_modes(avg, ours)
    assert np.allclose(ref.eigenvalues[0], data["eigenvalues"], rtol=RTOL_EIG)
    assert np.allclose(mine.eigenvalues[0], data["eigenvalues"], rtol=1e-6)
    assert np.array_equal(ref.irreps[0].astype(str), data["irreps"])
    assert np.array_equal(mine.irreps[0].astype(str), data["irreps"])
