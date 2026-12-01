"""C_n symmetry adaptation against an explicit D(g) = T(g) ⊗ R(g) oracle."""

import numpy as np
import pytest

from pyfresean.analysis.fresean import FRESEAN
from pyfresean.exceptions import SymmetryGeometryWarning
from pyfresean.symmetry import (
    CyclicBasis,
    cyclic_basis,
    cyclic_dense_matrix,
    rotation_matrix,
    symmetry_adapted_modes,
    symmetry_epsilon,
)
from pyfresean.tests.utils import make_Universe

AXIS = np.array([0.3, -0.2, 1.0])


def _assembly(n, m, axis, seed=0):
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x0 = rng.normal(size=(m, 3)) * 5.0
    pos = np.concatenate(
        [x0 @ rotation_matrix(axis, 2.0 * np.pi * p / n).T for p in range(n)]
    )
    u = make_Universe(
        extras=("masses",),
        size=(n * m, 1, 1),
        n_frames=4,
        velocities=True,
    )
    u.atoms.masses = np.ones(n * m)
    for ts in u.trajectory:
        ts.positions = pos
        ts.velocities = rng.normal(size=(n * m, 3))
    u.trajectory.rewind()
    copies = [u.atoms[p * m : (p + 1) * m] for p in range(n)]
    return u, copies, pos


def _representation(n, m, axis, power):
    """D(C_n^power) in copy-major atom order."""
    r = rotation_matrix(axis, 2.0 * np.pi * power / n)
    d = np.zeros((3 * n * m, 3 * n * m))
    for src in range(n):
        dst = (src + power) % n
        for bead in range(m):
            i0 = 3 * (src * m + bead)
            j0 = 3 * (dst * m + bead)
            d[j0 : j0 + 3, i0 : i0 + 3] = r
    return d


def _averaged(n, m, axis, seed):
    rng = np.random.default_rng(seed)
    dim = 3 * n * m
    raw = rng.normal(size=(dim, dim))
    raw = raw @ raw.T
    avg = (
        sum(
            _representation(n, m, axis, p)
            @ raw
            @ _representation(n, m, axis, p).T
            for p in range(n)
        )
        / n
    )
    return raw, 0.5 * (avg + avg.T)


def _is_eigen(matrix, vals, vecs, atol=1e-7):
    return np.allclose(vecs @ matrix, (vecs.T * vals).T, atol=atol)


@pytest.mark.parametrize("n,m", [(2, 3), (3, 2), (4, 2), (6, 2)])
def test_dense_basis_is_unitary(n, m):
    u, copies, _ = _assembly(n, m, AXIS, seed=n)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    s = cyclic_dense_matrix(basis)
    assert s.shape == (3 * n * m, 3 * n * m)
    assert np.allclose(s.conj().T @ s, np.eye(s.shape[0]), atol=1e-10)
    assert basis.geometry_rmsd < 1e-5


@pytest.mark.parametrize("n,m", [(2, 3), (3, 2), (4, 2), (6, 2)])
def test_modes_of_group_average(n, m):
    u, copies, _ = _assembly(n, m, AXIS, seed=10 + n)
    basis = cyclic_basis(u.atoms, copies)
    raw, avg = _averaged(n, m, AXIS, seed=20 + n)
    res = symmetry_adapted_modes(avg, basis)
    vals, vecs = res.eigenvalues[0], res.eigenvectors[0]
    assert np.allclose(vals, np.linalg.eigvalsh(avg)[::-1], atol=1e-8)
    assert np.allclose(vecs @ vecs.T, np.eye(3 * n * m), atol=1e-8)
    assert _is_eigen(avg, vals, vecs)
    assert res.epsilon[0] < 1e-6
    for label in set(res.irreps[0]):
        count = int(np.sum(res.irreps[0] == label))
        assert count % (2 if str(label).startswith("E") else 1) == 0
    for label in res.irreps[0]:
        if not str(label).startswith("E"):
            continue
        v0 = res.eigenvalues[0][res.mask(str(label), 0)[0]]
        v1 = res.eigenvalues[0][res.mask(str(label), 1)[0]]
        assert np.allclose(np.sort(v0), np.sort(v1), atol=1e-8)


@pytest.mark.parametrize("n", [3, 6])
def test_raw_matrix_diagonalizes_the_average(n):
    m = 2
    u, copies, _ = _assembly(n, m, AXIS, seed=30 + n)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    raw, avg = _averaged(n, m, AXIS, seed=40 + n)
    res = symmetry_adapted_modes(raw, basis)
    direct = np.linalg.norm(raw - avg) / np.linalg.norm(raw)
    assert np.allclose(res.eigenvalues[0], np.linalg.eigvalsh(avg)[::-1])
    assert _is_eigen(avg, res.eigenvalues[0], res.eigenvectors[0])
    assert not _is_eigen(
        raw, res.eigenvalues[0], res.eigenvectors[0], atol=1e-4
    )
    assert np.isclose(res.epsilon[0], direct, atol=1e-8)
    assert np.isclose(symmetry_epsilon(raw, basis), direct, atol=1e-8)
    assert np.isclose(res.eigenvalues[0].sum(), np.trace(raw))


def test_permutation_only_basis_does_not_block_diagonalize():
    """The previous generator cycled copies and left (x, y, z) fixed."""
    n, m = 3, 2
    u, copies, _ = _assembly(n, m, AXIS, seed=7)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    _, avg = _averaged(n, m, AXIS, seed=8)
    bare = CyclicBasis(
        order=basis.order,
        layout=basis.layout,
        axis=basis.axis,
        rotations=np.repeat(np.eye(3)[None], n, axis=0),
        fitted_angle=basis.fitted_angle,
        geometry_rmsd=basis.geometry_rmsd,
    )
    assert symmetry_epsilon(avg, basis) < 1e-6
    assert symmetry_epsilon(avg, bare) > 0.2


def test_shuffled_atom_order():
    n, m = 3, 2
    u, copies, pos = _assembly(n, m, AXIS, seed=11)
    perm = np.array([3, 0, 5, 1, 4, 2])
    pos_s = pos[perm]
    u.atoms.positions = pos_s
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    shuffled = [u.atoms[inv[p * m : (p + 1) * m]] for p in range(n)]
    basis = cyclic_basis(
        u.atoms, shuffled, reference_positions=pos_s, axis=AXIS
    )
    raw, avg = _averaged(n, m, AXIS, seed=12)
    dof = (3 * perm[:, None] + np.arange(3)).ravel()
    avg_s = avg[np.ix_(dof, dof)]
    res = symmetry_adapted_modes(avg_s, basis)
    assert np.allclose(res.eigenvalues[0], np.linalg.eigvalsh(avg_s)[::-1])
    assert _is_eigen(avg_s, res.eigenvalues[0], res.eigenvectors[0])
    assert res.epsilon[0] < 1e-6


def test_wrong_axis_sign_is_not_the_symmetry():
    n, m = 3, 2
    u, copies, _ = _assembly(n, m, AXIS, seed=13)
    _, avg = _averaged(n, m, AXIS, seed=14)
    with pytest.warns(SymmetryGeometryWarning, match="opposite"):
        bad = cyclic_basis(u.atoms, copies, axis=-AXIS)
    good = cyclic_basis(u.atoms, copies, axis=AXIS)
    assert symmetry_epsilon(avg, good) < 1e-6
    assert symmetry_epsilon(avg, bad) > 0.1


def test_bad_copy_partition_raises():
    u, copies, _ = _assembly(3, 2, AXIS, seed=15)
    with pytest.raises(ValueError, match="partition"):
        cyclic_basis(u.atoms[:5], copies)
    with pytest.raises(ValueError, match="not in the selection"):
        cyclic_basis(u.atoms, (copies[0], copies[1], [99, 100]))


def test_threads_and_frequency_subset():
    n, m = 3, 2
    u, copies, _ = _assembly(n, m, AXIS, seed=16)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    stack = np.stack([_averaged(n, m, AXIS, seed=50 + k)[1] for k in range(4)])
    serial = symmetry_adapted_modes(stack, basis)
    threaded = symmetry_adapted_modes(stack, basis, n_jobs=2)
    subset = symmetry_adapted_modes(stack, basis, freq_indices=[3, 1])
    assert np.allclose(serial.eigenvalues, threaded.eigenvalues)
    assert np.allclose(serial.eigenvectors, threaded.eigenvectors)
    assert np.allclose(subset.eigenvalues[0], serial.eigenvalues[3])
    assert np.array_equal(subset.irreps[1], serial.irreps[1])


def test_fresean_uses_the_same_modes():
    u, copies, _ = _assembly(3, 2, AXIS, seed=17)
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    analysis = FRESEAN(
        u, select="all", n_corr=4, n_constraints=0, symmetry=basis
    )
    analysis.run()
    direct = symmetry_adapted_modes(analysis.results.corr_matrix, basis)
    assert np.allclose(analysis.results.eigenvalues, direct.eigenvalues)
    assert np.array_equal(analysis.results.mode_irreps, direct.irreps)
    assert analysis.results.symmetry_epsilon.shape == (4,)
    assert analysis.results.eigenvectors.shape[0] == 4


def test_fresean_rejects_a_label_string():
    u, _, _ = _assembly(3, 2, AXIS, seed=18)
    with pytest.raises(TypeError, match="CyclicBasis"):
        FRESEAN(u, select="all", n_corr=4, symmetry="C3")
