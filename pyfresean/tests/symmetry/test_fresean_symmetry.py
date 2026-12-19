import numpy as np
import pytest

from pyfresean import FRESEAN, cyclic_basis
from pyfresean.postprocess import (
    plumed_irrep_cvs,
    write_plumed_irrep_projection_input,
    write_plumed_metad_input,
    write_plumed_mode_input,
)
from pyfresean.symmetry import group_average, symmetry_adapted_modes
from pyfresean.tests.symmetry.toys import cyclic_assembly, representation

AXIS = np.array([0.0, 0.0, 1.0])
N, M, N_FRAMES = 3, 2, 48


@pytest.fixture
def universe():
    u, copies, _ = cyclic_assembly(N, M, AXIS, seed=90, n_frames=N_FRAMES)
    rng = np.random.default_rng(91)
    for i, ts in enumerate(u.trajectory):
        ts.velocities = rng.normal(size=(N * M, 3)) + np.sin(
            0.3 * i + np.arange(N * M * 3).reshape(N * M, 3)
        )
    u.trajectory.rewind()
    return u, copies


@pytest.fixture
def symmetric_universe():
    """Velocities symmetrized over the group so C̃(ω) commutes with D(g)."""
    rng = np.random.default_rng(93)
    d = [representation(N, M, AXIS, p) for p in range(N)]
    n_frames = N_FRAMES
    base = rng.normal(size=(n_frames, 3 * N * M))
    # symmetric trajectory: concatenate the n images of every frame
    frames = [base @ dp.T for dp in d]
    stacked = np.concatenate(frames)  # (n * n_frames, 3NM)
    u2, copies2, _ = cyclic_assembly(
        N, M, AXIS, seed=92, n_frames=stacked.shape[0]
    )
    for i, ts in enumerate(u2.trajectory):
        ts.velocities = stacked[i].reshape(N * M, 3)
    u2.trajectory.rewind()
    return u2, copies2


def test_symmetry_results_fields(universe):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    analysis = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run()
    res = analysis.results
    assert res.eigenvalues.shape == (4, 18)
    assert res.eigenvectors.shape == (4, 18, 18)
    assert res.mode_irreps.shape == (4, 18)
    assert res.mode_degenerate.shape == (4, 18)
    assert res.mode_irrep_rank.shape == (4, 18)
    assert res.symmetry_epsilon.shape == (4,)
    assert set(np.unique(res.mode_irreps)) == {"A", "E"}
    assert np.all(res.symmetry_epsilon >= 0.0)
    assert np.array_equal(res.irrep_labels.astype(str), ["A", "E"])
    assert res.vdos_irreps.shape == (4, 2)
    traces = np.trace(res.corr_matrix, axis1=1, axis2=2)
    assert np.allclose(res.vdos_irreps.sum(axis=1), traces)
    # eigenvalues sum to the trace (group average preserves the trace)
    assert np.allclose(res.eigenvalues.sum(axis=1), traces)
    # agrees with the standalone function on the stored matrix
    direct = symmetry_adapted_modes(res.corr_matrix, basis)
    assert np.allclose(res.symmetry_epsilon, direct.epsilon)
    assert np.allclose(direct.eigenvalues, res.eigenvalues)
    assert np.allclose(direct.eigenvectors, res.eigenvectors)
    # and the modes are eigenvectors of the group average
    avg = group_average(res.corr_matrix, basis)
    for k in range(4):
        v = res.eigenvectors[k]
        assert np.allclose(v @ avg[k], (v.T * res.eigenvalues[k]).T, atol=1e-8)


def test_symmetry_leaves_corr_matrix_and_vdos_unchanged(universe):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    plain = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0)
    plain.run()
    sym = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0, symmetry=basis)
    sym.run()
    assert np.allclose(plain.results.corr_matrix, sym.results.corr_matrix)
    assert np.allclose(plain.results.vdos_total, sym.results.vdos_total)
    assert not hasattr(plain.results, "mode_irreps")
    assert not hasattr(plain.results, "symmetry_epsilon")
    assert not hasattr(plain.results, "vdos_irreps")


def test_exactly_symmetric_trajectory_has_zero_epsilon(symmetric_universe):
    u, copies = symmetric_universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    plain = FRESEAN(u, n_corr=3, dt=0.004, sigma=10.0)
    plain.run()
    sym = FRESEAN(u, n_corr=3, dt=0.004, sigma=10.0, symmetry=basis)
    sym.run()
    assert np.all(sym.results.symmetry_epsilon < 1e-5)
    assert np.allclose(
        sym.results.eigenvalues, plain.results.eigenvalues, atol=1e-8
    )


def test_mode_frequency_subset(universe):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    analysis = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run(compute_modes=[0.0])
    assert analysis.results.eigenvalues.shape == (1, 18)
    assert analysis.results.symmetry_epsilon.shape == (analysis.n_corr,)
    assert analysis.results.vdos_irreps.shape == (analysis.n_corr, 2)
    mode_bin = int(
        np.argmin(
            np.abs(analysis.results.corr_freqs - analysis.results.mode_freqs[0])
        )
    )
    direct = symmetry_adapted_modes(
        analysis.results.corr_matrix, basis, freq_indices=[mode_bin]
    )
    assert np.isclose(
        analysis.results.symmetry_epsilon[mode_bin], direct.epsilon[0]
    )


def test_no_modes_sets_symmetry_fields_none(universe):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    analysis = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run(compute_modes=False)
    assert analysis.results.mode_irreps is None
    assert analysis.results.symmetry_epsilon.shape == (analysis.n_corr,)
    assert analysis.results.vdos_irreps.shape[0] == analysis.n_corr
    traces = np.trace(analysis.results.corr_matrix, axis1=1, axis2=2)
    assert np.allclose(analysis.results.vdos_irreps.sum(axis=1), traces)


def test_symmetry_argument_validation(universe):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    with pytest.raises(ValueError, match="DOFs"):
        FRESEAN(u, select="index 0:2", n_corr=4, symmetry=basis)
    with pytest.raises(ValueError, match="copies"):
        FRESEAN(u, n_corr=4, symmetry="C3")
    with pytest.raises(ValueError, match="copies"):
        FRESEAN(u, n_corr=4, copies=copies)
    with pytest.raises(ValueError, match="symmetry_axis"):
        FRESEAN(u, n_corr=4, symmetry_axis=AXIS)
    with pytest.raises(ValueError, match="symmetry_axis"):
        FRESEAN(u, n_corr=4, symmetry=basis, symmetry_axis=AXIS)
    with pytest.raises(ValueError, match="3 copies"):
        FRESEAN(u, n_corr=4, symmetry="C3", copies=copies[:2])
    with pytest.raises(ValueError, match="cyclic group name"):
        FRESEAN(u, n_corr=4, symmetry="D3", copies=copies)


def test_cyclic_name_builds_the_same_basis(universe):
    u, copies = universe
    u.trajectory[0]
    reference = u.atoms.positions.copy()
    basis = cyclic_basis(u.atoms, copies, reference_positions=reference)
    analysis = FRESEAN(
        u,
        n_corr=4,
        dt=0.004,
        sigma=10.0,
        symmetry="C3",
        copies=copies,
        reference_positions=reference,
    )
    assert analysis.symmetry is not None
    assert analysis.symmetry.meta["order"] == 3
    assert analysis.symmetry.meta["axis_source"] == "fitted"
    assert np.allclose(analysis.symmetry.S, basis.S)
    given = FRESEAN(
        u,
        n_corr=4,
        dt=0.004,
        sigma=10.0,
        symmetry="C3",
        copies=copies,
        reference_positions=reference,
        symmetry_axis=AXIS,
    )
    explicit = cyclic_basis(
        u.atoms, copies, axis=AXIS, reference_positions=reference
    )
    assert given.symmetry is not None
    assert given.symmetry.meta["axis_source"] == "given"
    assert np.allclose(given.symmetry.S, explicit.S)
    analysis.run(compute_modes=[0.0])
    assert analysis.results.mode_irreps is not None


def test_plumed_irrep_outputs(universe, tmp_path):
    u, copies = universe
    basis = cyclic_basis(u.atoms, copies, axis=AXIS)
    analysis = FRESEAN(u, n_corr=4, dt=0.004, sigma=10.0, symmetry=basis)
    analysis.run(compute_modes=[0.0])
    res = analysis.results
    irreps, deg, mult = (
        res.mode_irreps[0],
        res.mode_degenerate[0],
        res.mode_irrep_rank[0],
    )
    # top A mode and the top E pair
    a_top = int(np.flatnonzero(irreps == "A")[0])
    e_pair = [
        int(i)
        for i in np.flatnonzero(
            (irreps == "E") & (mult == mult[irreps == "E"][0])
        )
    ]
    assert len(e_pair) == 2
    selected = [a_top] + e_pair
    modes = [res.eigenvectors[0][i].reshape(-1, 3) for i in selected]
    write_plumed_mode_input(u.atoms, modes, str(tmp_path / "modes.pdb"))
    args, extra_lines = write_plumed_irrep_projection_input(
        str(tmp_path / "proj.dat"), irreps, deg, mult, selected
    )
    assert args == ["pca.eig-1", "zE_1"]
    text = (tmp_path / "proj.dat").read_text()
    assert (
        "zE_1: CUSTOM ARG=pca.eig-2,pca.eig-3 FUNC=sqrt(x*x+y*y) PERIODIC=NO"
        in text
    )
    assert "PRINT ARG=pca.eig-1,pca.eig-2,pca.eig-3,zE_1" in text
    write_plumed_metad_input(
        str(tmp_path / "metad.dat"),
        [0.1, 0.2],
        args=args,
        extra_lines=extra_lines,
    )
    metad = (tmp_path / "metad.dat").read_text()
    assert "ARG=pca.eig-1,zE_1\n" in metad
    assert "SIGMA=0.1,0.2" in metad
    assert extra_lines[0] in metad
    with pytest.raises(ValueError, match="missing"):
        plumed_irrep_cvs(irreps, deg, mult, [a_top, e_pair[0]])
    with pytest.raises(ValueError, match="sigmas"):
        write_plumed_metad_input(
            str(tmp_path / "bad.dat"),
            [0.1],
            args=args,
            extra_lines=extra_lines,
        )
