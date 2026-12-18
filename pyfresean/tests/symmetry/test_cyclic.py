import numpy as np
import pytest

from pyfresean.symmetry import (
    SymmetryGeometryWarning,
    copy_layout,
    cyclic_axis,
    cyclic_basis,
    cyclic_geometry_residual,
    rotation_matrix,
)
from pyfresean.tests.symmetry.toys import cyclic_assembly, representation

AXIS = np.array([0.3, -0.2, 1.0])


def test_rotation_matrix_is_proper_rotation():
    r = rotation_matrix(AXIS, 0.7)
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.isclose(np.linalg.det(r), 1.0)
    axis = AXIS / np.linalg.norm(AXIS)
    assert np.allclose(r @ axis, axis)


def test_rotation_matrix_rejects_zero_axis():
    with pytest.raises(ValueError):
        rotation_matrix(np.zeros(3), 1.0)


@pytest.mark.parametrize("n, m", [(2, 3), (3, 2), (4, 2), (6, 1)])
def test_axis_fit_and_geometry(n, m):
    u, copies, pos = cyclic_assembly(n, m, AXIS, seed=n)
    layout = copy_layout(u.atoms, copies)
    assert layout.shape == (n, m)
    axis, angle = cyclic_axis(pos, layout)
    expected = AXIS / np.linalg.norm(AXIS)
    if n == 2:
        assert np.isclose(abs(axis @ expected), 1.0, atol=1e-6)
    else:
        assert np.allclose(axis, expected, atol=1e-6)
    assert np.isclose(angle, 2 * np.pi / n, atol=1e-6)
    assert cyclic_geometry_residual(pos, layout, axis) < 1e-5


@pytest.mark.parametrize("n, m", [(2, 2), (3, 2), (4, 2), (5, 1), (6, 1)])
def test_basis_is_unitary_and_block_diagonalizes_D(n, m):
    u, copies, _ = cyclic_assembly(n, m, AXIS, seed=10 + n)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    assert basis.group == f"C{n}"
    assert basis.n_dof == 3 * n * m
    assert basis.unitarity_error() < 1e-12
    basis.validate()
    assert sum(b.n_modes for b in basis.blocks) == 3 * n * m
    # Sᴴ D(g) S must be diagonal in the listed sectors with the DFT phases
    S = basis.S
    for p in range(n):
        d = representation(n, m, AXIS, p)
        t = S.conj().T @ d @ S
        for q in range(n):
            cols = np.arange(3 * q * m, 3 * (q + 1) * m)
            block = t[np.ix_(cols, cols)]
            phase = np.exp(2j * np.pi * p * q / n)
            assert np.allclose(block, phase * np.eye(cols.size), atol=1e-10)
            off = t[cols].copy()
            off[:, cols] = 0.0
            assert np.max(np.abs(off)) < 1e-10


def test_labels_c3_c4_c6():
    for n, labels in [
        (3, ("A", "E")),
        (4, ("A", "B", "E")),
        (6, ("A", "B", "E1", "E2")),
    ]:
        u, copies, _ = cyclic_assembly(n, 1, AXIS, seed=n)
        basis = cyclic_basis(u.atoms, copies, axis=AXIS)
        assert basis.labels == labels
        for b in basis.blocks:
            assert b.complex_pair == b.label.startswith("E")
            assert b.multiplicity == 3


def test_c2_basis_is_real():
    u, copies, _ = cyclic_assembly(2, 2, AXIS, seed=4)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    assert not basis.is_complex
    assert basis.labels == ("A", "B")


def test_fitted_axis_matches_explicit_axis():
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=5)
    fitted = cyclic_basis(u.atoms, copies)
    explicit = cyclic_basis(u.atoms, copies, axis=AXIS)
    # float32 positions limit the fit to ~1e-6
    assert np.max(np.abs(fitted.S - explicit.S)) < 1e-5
    assert fitted.meta["geometry_rmsd"] < 1e-4


def test_reversed_copy_order_is_a_valid_relabeling():
    """[0, 2, 1] is C3 about -n̂: no warning, and the same ε."""
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=6)
    reversed_copies = [copies[0], copies[2], copies[1]]
    basis = cyclic_basis(u.atoms, reversed_copies)
    assert np.allclose(
        basis.meta["axis"], -AXIS / np.linalg.norm(AXIS), atol=1e-5
    )
    assert basis.meta["geometry_rmsd"] < 1e-4


def test_mismatched_copy_masses_warn():
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=6)
    masses = np.array(u.atoms.masses)
    masses[copies[1].indices] = 2.0
    u.atoms.masses = masses
    with pytest.warns(SymmetryGeometryWarning, match="mass"):
        cyclic_basis(u.atoms, copies, axis=AXIS, verbose=False)


def test_scrambled_unit_order_warns():
    """Swapping the two beads inside copy 1 breaks the correspondence."""
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=6)
    bad = [copies[0], copies[1][::-1], copies[2]]
    with pytest.warns(SymmetryGeometryWarning):
        basis = cyclic_basis(u.atoms, bad, axis=AXIS)
    assert basis.meta["geometry_rmsd"] > 1.0


def test_copy_layout_validation():
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=7)
    with pytest.raises(ValueError, match="same"):
        copy_layout(u.atoms, [copies[0], copies[1][:1], copies[2]])
    with pytest.raises(ValueError, match="partition"):
        copy_layout(u.atoms[:4], copies)
    with pytest.raises(ValueError, match="more than one"):
        copy_layout(u.atoms, [copies[0], copies[0], copies[1]])
    with pytest.raises(ValueError, match="at least two"):
        copy_layout(u.atoms, [copies[0]])


def test_symmetry_elements_reported(capsys):
    from pyfresean.symmetry.elements import (
        classify_operation,
        format_symmetry_elements,
        symmetry_elements,
    )

    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=8)
    basis = cyclic_basis(u.atoms, copies, verbose=True)
    out = capsys.readouterr().out
    assert "C3 axis along" in out and "120.00 deg" in out
    elements = basis.meta["elements"]
    c3 = [e for e in elements if e.kind == "C"]
    assert len(c3) == 1 and c3[0].order == 3 and c3[0].count == 2
    assert np.allclose(np.abs(c3[0].axis @ (AXIS / np.linalg.norm(AXIS))), 1.0)
    assert "C3 axis" in format_symmetry_elements(elements)

    # improper operations
    sigma = classify_operation(np.diag([1.0, 1.0, -1.0]))
    assert sigma.kind == "sigma" and np.allclose(np.abs(sigma.axis), [0, 0, 1])
    assert classify_operation(-np.eye(3)).kind == "i"
    s4 = classify_operation(-rotation_matrix([0, 0, 1], 3 * np.pi / 2))
    assert s4.kind == "S" and s4.order == 4 and s4.power == 1
    c2 = classify_operation(rotation_matrix([1, 0, 0], np.pi))
    assert c2.kind == "C" and c2.order == 2
    # merging: C3 and C3^2 share one axis; the identity is kept
    ops = [np.eye(3)] + [
        rotation_matrix(AXIS, 2 * np.pi * p / 3) for p in (1, 2)
    ]
    merged = symmetry_elements(ops)
    assert [e.kind for e in merged] == ["C", "E"]
    assert merged[0].count == 2
    silent = cyclic_basis(u.atoms, copies, verbose=False)
    assert capsys.readouterr().out == ""
    assert silent.meta["axis_source"] == "fitted"
