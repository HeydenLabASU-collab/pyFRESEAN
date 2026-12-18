import numpy as np
import pytest

from pyfresean.symmetry import (
    IrrepBlock,
    SymmetryBasis,
    cyclic_basis,
    group_average,
    symmetry_adapted_modes,
    symmetry_epsilon,
    symmetry_spectrum,
)
from pyfresean.tests.symmetry.toys import cyclic_assembly, group_averaged_matrix

AXIS = np.array([0.3, -0.2, 1.0])


@pytest.fixture(
    params=[(2, 2), (3, 2), (4, 2), (6, 1)], ids=lambda p: f"C{p[0]}m{p[1]}"
)
def toy(request):
    n, m = request.param
    u, copies, _ = cyclic_assembly(n, m, AXIS, seed=20 + n)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    raw, avg = group_averaged_matrix(n, m, AXIS, seed=30 + n)
    return n, m, basis, raw, avg


def _is_eigen(c, vals, vecs, atol=1e-8):
    return np.allclose(vecs @ c, (vecs.T * vals).T, atol=atol)


def test_symmetric_matrix_exact(toy):
    n, m, basis, _, avg = toy
    res = symmetry_adapted_modes(avg, basis)
    vals, vecs = res.eigenvalues[0], res.eigenvectors[0]
    # same spectrum as a plain eigh
    assert np.allclose(vals, np.linalg.eigvalsh(avg)[::-1])
    assert np.all(np.diff(vals) <= 1e-12)
    # real, orthonormal eigenvectors of the matrix itself
    assert vecs.dtype == np.float64
    assert np.allclose(vecs @ vecs.T, np.eye(3 * n * m), atol=1e-10)
    assert _is_eigen(avg, vals, vecs)
    assert res.epsilon[0] < 1e-6  # ε is sqrt(1 - ratio): ~1e-8 floor
    # mode count per irrep = d_Γ m_Γ
    for b in basis.blocks:
        assert int(np.sum(res.irreps[0] == b.label)) == b.n_modes
        for mu in range(b.degeneracy):
            assert int(np.sum(res.mask(b.label, mu)[0])) == b.multiplicity


def test_degenerate_partners_share_eigenvalues(toy):
    _, _, basis, _, avg = toy
    res = symmetry_adapted_modes(avg, basis)
    for b in basis.blocks:
        if b.degeneracy == 1:
            continue
        v0 = res.eigenvalues[0][res.mask(b.label, 0)[0]]
        v1 = res.eigenvalues[0][res.mask(b.label, 1)[0]]
        assert np.allclose(np.sort(v0), np.sort(v1))
        # partners of one eigenvalue share an irrep rank
        mult0 = res.irrep_rank[0][res.mask(b.label, 0)[0]]
        mult1 = res.irrep_rank[0][res.mask(b.label, 1)[0]]
        assert np.array_equal(np.sort(mult0), np.sort(mult1))


def test_nonsymmetric_matrix_diagonalizes_group_average(toy):
    n, m, basis, raw, avg = toy
    assert np.allclose(group_average(raw, basis), avg, atol=1e-9)
    res = symmetry_adapted_modes(raw, basis)
    vals, vecs = res.eigenvalues[0], res.eigenvectors[0]
    assert np.allclose(vals, np.linalg.eigvalsh(avg)[::-1])
    assert np.allclose(vecs @ vecs.T, np.eye(3 * n * m), atol=1e-10)
    assert _is_eigen(avg, vals, vecs)
    # ε from the identity ‖C - A[C]‖² = ‖C‖² - ‖A[C]‖²
    eps_direct = np.linalg.norm(raw - avg) / np.linalg.norm(raw)
    assert np.isclose(res.epsilon[0], eps_direct, atol=1e-10)
    assert np.isclose(symmetry_epsilon(raw, basis), eps_direct, atol=1e-10)
    assert res.epsilon[0] > 0.1
    # the trace is preserved by the group average
    assert np.isclose(vals.sum(), np.trace(raw))
    _, labels, irrep_trace = symmetry_spectrum(raw, basis)
    assert list(labels) == [block.label for block in basis.blocks]
    assert np.isclose(irrep_trace.sum(), np.trace(raw))


def test_wrong_axis_sign_leaks():
    n, m = 3, 2
    u, copies, _ = cyclic_assembly(n, m, AXIS, seed=41)
    _, avg = group_averaged_matrix(n, m, AXIS, seed=42)
    good = cyclic_basis(u.atoms, copies, axis=AXIS)
    bad = cyclic_basis(u.atoms, copies, axis=-AXIS)
    assert symmetry_epsilon(avg, good) < 1e-6
    assert symmetry_epsilon(avg, bad) > 0.1


def test_multi_bin_and_threads():
    n, m = 3, 2
    u, copies, _ = cyclic_assembly(n, m, AXIS, seed=51)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    stack = np.stack(
        [group_averaged_matrix(n, m, AXIS, seed=60 + k)[1] for k in range(5)]
    )
    serial = symmetry_adapted_modes(stack, basis)
    threaded = symmetry_adapted_modes(stack, basis, n_jobs=2)
    subset = symmetry_adapted_modes(stack, basis, freq_indices=[4, 1])
    assert serial.eigenvalues.shape == (5, 18)
    assert np.allclose(serial.eigenvalues, threaded.eigenvalues)
    assert np.allclose(serial.eigenvectors, threaded.eigenvectors)
    assert np.allclose(subset.eigenvalues[0], serial.eigenvalues[4])
    assert np.allclose(subset.eigenvalues[1], serial.eigenvalues[1])
    assert np.array_equal(subset.irreps[0], serial.irreps[4])


def test_shape_mismatch_raises():
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=70)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    with pytest.raises(ValueError, match="DOFs"):
        symmetry_adapted_modes(np.eye(12), basis)
    with pytest.raises(ValueError, match="shape"):
        symmetry_adapted_modes(np.ones(18), basis)


def test_real_degenerate_irrep_partner_lifting():
    """A hand-built real 2-D irrep: both partners listed, I_2 ⊗ c structure."""
    rng = np.random.default_rng(5)
    m = 2
    c = rng.normal(size=(m, m))
    c = c @ c.T
    # 3N = 6: one "E"-like real irrep with d=2, m=2, plus one A with m=2
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    blocks = (
        IrrepBlock("A", (np.array([0, 1]),)),
        IrrepBlock("E", (np.array([2, 3]), np.array([4, 5]))),
    )
    basis = SymmetryBasis(S=q, blocks=blocks, group="toy")
    a_block = rng.normal(size=(m, m))
    a_block = a_block @ a_block.T
    inner = np.zeros((6, 6))
    inner[:2, :2] = a_block
    inner[2:4, 2:4] = c
    inner[4:6, 4:6] = c
    corr = q @ inner @ q.T
    res = symmetry_adapted_modes(corr, basis)
    assert res.epsilon[0] < 1e-12
    assert np.allclose(res.eigenvalues[0], np.linalg.eigvalsh(corr)[::-1])
    assert _is_eigen(corr, res.eigenvalues[0], res.eigenvectors[0])
    e0 = res.eigenvectors[0][res.mask("E", 0)[0]]
    e1 = res.eigenvectors[0][res.mask("E", 1)[0]]
    # partner 0 lives in span(q[:, 2:4]), partner 1 in span(q[:, 4:6])
    assert np.allclose(np.abs(e0 @ q[:, 4:6]), 0.0, atol=1e-10)
    assert np.allclose(np.abs(e1 @ q[:, 2:4]), 0.0, atol=1e-10)
