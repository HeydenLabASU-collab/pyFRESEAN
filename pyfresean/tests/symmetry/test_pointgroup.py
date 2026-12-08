"""Cross-checks against a live point-group backend (``pogrosym``).

Skipped when the backend is not importable. Point
``SYMMETRY_LIBRARY_PATH`` at a clone of
``HeydenLabASU-collab/PoGroSym`` to run them.
"""

import numpy as np
import pytest

from pyfresean.symmetry import (
    SymmetryBasis,
    load_basis,
    build_basis,
    cyclic_basis,
    group_average,
    symmetry_adapted_modes,
    symmetry_epsilon,
)
from pyfresean.symmetry.pointgroup import (
    from_assembled,
    import_pointgroup_backend,
)
from pyfresean.tests.symmetry.toys import cyclic_assembly, group_averaged_matrix

try:
    backend = import_pointgroup_backend()
except ImportError:
    pytest.skip(
        "point-group backend is not importable", allow_module_level=True
    )

AXIS = np.array([0.0, 0.0, 1.0])  # the backend's standard C_n axis is z


def _isotypic_projector(basis: SymmetryBasis, label: str) -> np.ndarray:
    """``P_Γ = Σ_sectors S_Γ S_Γᴴ`` as a real matrix (complex pairs: both sectors)."""
    b = basis.block(label)
    if b.complex_pair:
        cols = b.complex_sector(basis.S)
        p = cols @ cols.conj().T
        return np.real(p + p.conj())
    cols = basis.S[:, b.columns]
    return np.real(cols @ cols.conj().T)


@pytest.mark.parametrize("n, m", [(3, 2), (4, 2), (6, 2)])
def test_cn_matches_cyclic_basis(n, m):
    u, copies, pos = cyclic_assembly(n, m, AXIS, seed=100 + n)
    ours = cyclic_basis(u.atoms, copies, axis=AXIS)
    theirs = build_basis(
        u.atoms, f"C{n}", reference_positions=pos, frame=np.eye(3)
    )
    assert theirs.group == f"C{n}"
    assert theirs.n_dof == ours.n_dof
    assert {b.label for b in theirs.blocks} == {b.label for b in ours.blocks}
    for b in ours.blocks:
        assert b.multiplicity == theirs.block(b.label).multiplicity
        assert b.degeneracy == theirs.block(b.label).degeneracy
        p_ours = _isotypic_projector(ours, b.label)
        p_theirs = _isotypic_projector(theirs, b.label)
        assert np.allclose(p_ours, p_theirs, atol=1e-8)
    raw, avg = group_averaged_matrix(n, m, AXIS, seed=110 + n)
    r_ours = symmetry_adapted_modes(raw, ours)
    r_theirs = symmetry_adapted_modes(raw, theirs)
    assert np.allclose(r_ours.eigenvalues, r_theirs.eigenvalues)
    assert np.isclose(r_ours.epsilon[0], r_theirs.epsilon[0])
    assert np.allclose(group_average(raw, theirs), avg, atol=1e-9)
    assert symmetry_epsilon(avg, theirs) < 1e-6
    # the labels agree mode by mode (eigenvalues are distinct for a random matrix)
    assert np.array_equal(r_ours.irreps, r_theirs.irreps)


def test_d3_real_two_dimensional_irrep():
    """A D3 assembly: real E irrep with aligned partners from the backend."""
    libgen = backend.libgen
    lib = libgen.load_or_build("D3", None, log=lambda *a, **k: None)
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=(2, 3)) * 5.0
    # free orbits: |G| = 6 images of each of two seed beads
    X = np.concatenate([x0 @ R.T for R in lib.pg.elements])
    N = X.shape[0]
    asm = libgen.assemble_basis(X, lib, K=np.eye(3), log=lambda *a, **k: None)
    basis = from_assembled(asm, group="D3")
    assert basis.group == "D3"
    kinds = {b.label: (b.degeneracy, b.complex_pair) for b in basis.blocks}
    assert kinds["E"] == (2, False)

    # explicit D(g) from the backend's permutations and rotations
    def rep(g):
        d = np.zeros((3 * N, 3 * N))
        perm = asm.perms[g]
        R = asm.Rsys[g]
        for i in range(N):
            j = int(perm[i])
            d[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = R
        return d

    a = rng.normal(size=(3 * N, 3 * N))
    a = a @ a.T
    avg = sum(rep(g) @ a @ rep(g).T for g in range(lib.pg.order)) / lib.pg.order
    assert np.allclose(group_average(a, basis), avg, atol=1e-8)
    res = symmetry_adapted_modes(avg, basis)
    assert res.epsilon[0] < 1e-6
    assert np.allclose(res.eigenvalues[0], np.linalg.eigvalsh(avg)[::-1])
    vecs = res.eigenvectors[0]
    assert np.allclose(vecs @ avg, (vecs.T * res.eigenvalues[0]).T, atol=1e-8)
    e0 = res.eigenvalues[0][res.mask("E", 0)[0]]
    e1 = res.eigenvalues[0][res.mask("E", 1)[0]]
    assert np.allclose(np.sort(e0), np.sort(e1))


def test_assembled_round_trips_through_npz(tmp_path):
    u, _, pos = cyclic_assembly(3, 2, AXIS, seed=120)
    theirs = build_basis(
        u.atoms, "C3", reference_positions=pos, frame=np.eye(3)
    )
    path = tmp_path / "c3_basis.npz"
    theirs.to_npz(str(path))
    loaded = load_basis(str(path))
    assert loaded.block("E").realified
    raw, _ = group_averaged_matrix(3, 2, AXIS, seed=121)
    r1 = symmetry_adapted_modes(raw, theirs)
    r2 = symmetry_adapted_modes(raw, loaded)
    assert np.allclose(r1.eigenvalues, r2.eigenvalues)
    assert np.allclose(r1.eigenvectors, r2.eigenvectors)


def test_build_basis_fits_frame_for_rotated_assembly():
    rng = np.random.default_rng(3)
    tilted = rng.normal(size=3)
    u, _, pos = cyclic_assembly(3, 3, tilted, seed=130)
    fitted = build_basis(u.atoms, "C3", reference_positions=pos)
    assert "K" in fitted.meta
    raw, avg = group_averaged_matrix(3, 3, tilted, seed=131)
    assert symmetry_epsilon(avg, fitted) < 1e-5
    assert np.allclose(group_average(raw, fitted), avg, atol=1e-6)


def test_import_pointgroup_backend_returns_module():
    assert import_pointgroup_backend().__name__ in ("pogropro", "pogrosym")


def _write_pipeline_npz(path, asm, lib):
    """Mimic what the backend's run script writes to ``basis.npz``."""
    basis = backend.libgen.as_adapted_basis(asm, lib)
    np.savez(
        path,
        S=basis.S,
        irreps=np.array(basis.irreps),
        starts=np.array([basis.slices[l].start for l in basis.irreps]),
        stops=np.array([basis.slices[l].stop for l in basis.irreps]),
        mult=np.array([basis.mult[l] for l in basis.irreps]),
        dims=np.array([basis.pg.dims[l] for l in basis.irreps]),
        R_sys=np.array(asm.Rsys),
        perms=asm.perms,
        K=asm.K,
    )


@pytest.mark.parametrize("group", ["C3", "D3", "C4"])
def test_load_basis_reads_pipeline_layout(group, tmp_path):
    libgen = backend.libgen
    lib = libgen.load_or_build(group, None, log=lambda *a, **k: None)
    rng = np.random.default_rng(len(group) + 5)
    x0 = rng.normal(size=(2, 3)) * 5.0
    X = np.concatenate([x0 @ R.T for R in lib.pg.elements])
    asm = libgen.assemble_basis(X, lib, K=np.eye(3), log=lambda *a, **k: None)
    path = tmp_path / "basis.npz"
    _write_pipeline_npz(path, asm, lib)
    loaded = load_basis(str(path), group=group)
    direct = from_assembled(asm, group=group)
    assert loaded.labels == direct.labels
    for b in direct.blocks:
        lb = loaded.block(b.label)
        assert lb.complex_pair == b.complex_pair, b.label
        assert (
            lb.degeneracy == b.degeneracy and lb.multiplicity == b.multiplicity
        )
    assert "elements" in loaded.meta
    a = rng.normal(size=(loaded.n_dof, loaded.n_dof))
    a = a @ a.T
    r1 = symmetry_adapted_modes(a, loaded)
    r2 = symmetry_adapted_modes(a, direct)
    assert np.allclose(r1.eigenvalues, r2.eigenvalues)
    assert np.isclose(r1.epsilon[0], r2.epsilon[0])


def test_build_basis_copies_route_matches_cyclic_basis():
    """A reference that deviates from exact symmetry (protein-like): the
    nearest-neighbour matching fails, the copy layout route does not."""
    rng = np.random.default_rng(77)
    tilted = rng.normal(size=3)
    u, copies, pos = cyclic_assembly(3, 4, tilted, seed=78)
    noisy = pos + rng.normal(scale=0.8, size=pos.shape)
    with pytest.raises(ValueError, match="does not map"):
        build_basis(u.atoms, "C3", reference_positions=noisy, verbose=False)
    lib = build_basis(
        u.atoms, "C3", reference_positions=noisy, copies=copies, verbose=False
    )
    cyc = cyclic_basis(
        u.atoms, copies, reference_positions=noisy, verbose=False
    )
    for label in ("A", "E"):
        assert np.allclose(
            _isotypic_projector(lib, label),
            _isotypic_projector(cyc, label),
            atol=1e-10,
        )
    assert np.allclose(
        np.abs(lib.meta["elements"][0].axis @ cyc.meta["axis"]), 1.0
    )
    with pytest.raises(ValueError, match="only for cyclic"):
        build_basis(
            u.atoms,
            "D3",
            reference_positions=noisy,
            copies=copies,
            verbose=False,
        )
