import numpy as np
import pytest
import MDAnalysis as mda

from pyfresean.coarsegrain import (
    CoarseGrain,
    SUPPORTED_CG_METHODS,
    AATemperature,
)
from pyfresean.coarsegrain.aa_temperature import GAS_CONSTANT_CODE_UNITS
from pyfresean.exceptions import MissingBeadMassWarning, TopologyFormatWarning
from pyfresean.postprocess.spectral import cartesian_displacements


def _make_protein_universe(n_frames: int = 2):
    """Two residues: ALA (backbone + sidechain) and GLY (backbone only)."""
    names = ["N", "CA", "C", "O", "CB", "N", "CA", "C", "O"]
    masses = [14.0, 12.0, 12.0, 16.0, 12.0, 14.0, 12.0, 12.0, 16.0]

    u = mda.Universe.empty(
        n_atoms=len(names),
        n_residues=2,
        n_segments=1,
        atom_resindex=np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
        residue_segindex=np.array([0, 0], dtype=np.int32),
        trajectory=n_frames > 0,
        velocities=n_frames > 0,
    )
    u.add_TopologyAttr("names")
    u.add_TopologyAttr("resnames")
    u.add_TopologyAttr("resids")
    u.add_TopologyAttr("masses")
    u.atoms.names = names
    u.atoms.masses = masses
    u.residues.resnames = ["ALA", "GLY"]
    u.residues.resids = [1, 2]

    if n_frames > 0:
        positions = np.array(
            [[[i, 0.0, 0.0] for i in range(len(names))]] * n_frames,
            dtype=np.float32,
        )
        for frame in range(n_frames):
            positions[frame, :, 0] += frame * 10.0
        velocities = positions + 1.0
        from MDAnalysis.coordinates.memory import MemoryReader

        u.trajectory = MemoryReader(positions, velocities=velocities)
    return u


def test_cg_universe_requires_input():
    with pytest.raises(TypeError):
        CoarseGrain.cg_universe()  # pylint: disable=no-value-for-parameter


def test_resolve_universe_accepts_universe_path_and_tuple(tmp_path):
    u = _make_protein_universe(n_frames=2)
    top = tmp_path / "aa.gro"
    traj = tmp_path / "aa.trr"
    u.atoms.write(str(top))
    with mda.Writer(str(traj), n_atoms=u.atoms.n_atoms) as writer:
        for _ts in u.trajectory:
            writer.write(u.atoms)

    assert CoarseGrain._resolve_universe(u) is u
    assert (
        CoarseGrain._resolve_universe(str(top)).atoms.n_atoms == u.atoms.n_atoms
    )
    assert len(CoarseGrain._resolve_universe((top, traj)).trajectory) == 2


def test_cg_universe_from_aa_universe():
    u = _make_protein_universe(n_frames=2)
    cg, u_cg = CoarseGrain.cg_universe(aa=u, select="all")
    assert cg.mapping.n_beads == 3
    assert len(u_cg.trajectory) == 2


def test_mapping_built_on_first_access():
    u = _make_protein_universe()
    cg = CoarseGrain(u.atoms)
    assert cg._mapping is None
    assert cg.method == "backbone-sidechain"
    assert cg.mapping.n_beads == 3
    assert cg._mapping is not None


def test_backbone_sidechain_method_alias():
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms, method="backbone_sidechain")
    assert cg.method == "backbone-sidechain"
    assert cg.mapping.n_beads == 3


def test_invalid_cg_method_raises():
    u = _make_protein_universe()
    with pytest.raises(ValueError, match="unsupported coarse-graining method"):
        CoarseGrain.from_atomgroup(u.atoms, method="united-atom")


def test_martini_method_not_implemented_yet():
    u = _make_protein_universe()
    with pytest.raises(NotImplementedError, match="Martini coarse-graining"):
        CoarseGrain.from_atomgroup(u.atoms, method="martini")


def test_supported_cg_methods_constant():
    assert SUPPORTED_CG_METHODS == ["backbone-sidechain", "martini"]
    assert CoarseGrain.CG_METHODS == SUPPORTED_CG_METHODS


def test_reference_frame_for_mapping(tmp_path):
    u = _make_protein_universe(n_frames=3)
    cg = CoarseGrain.from_atomgroup(u.atoms, reference=2)
    assert cg.reference_frame == 2
    assert cg.mapping.reference_frame == 2


def test_save_and_load_cg_map(tmp_path):
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms, reference=0)
    map_path = tmp_path / "cg_map.npz"
    cg.save_mapping(map_path)

    loaded_mapping, method = CoarseGrain.load_mapping(map_path)
    assert method == "backbone-sidechain"
    assert loaded_mapping.n_beads == cg.mapping.n_beads
    assert loaded_mapping.atom_indices[0].tolist() == (
        cg.mapping.atom_indices[0].tolist()
    )

    cg_reload = CoarseGrain.from_cg_map(u.atoms, map_path)
    assert cg_reload.mapping.n_beads == cg.mapping.n_beads


def test_from_atomgroup_builds_mapping_eagerly():
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms)
    assert cg._mapping is not None
    assert cg.mapping.n_beads == 3


def test_cg_universe_stores_aa_temperature():
    u = _make_protein_universe(n_frames=2)
    cg, _u_cg = CoarseGrain.cg_universe(aa=u, select="all", n_constraints=3.0)
    series = cg.aa_temperature
    assert series is not None
    assert series.n_atoms == 9
    assert series.n_constraints == 3.0
    np.testing.assert_array_equal(series.frame_ids, [0, 1])

    masses = np.asarray(u.atoms.masses, dtype=np.float64)
    n_dof = 3 * 9 - 3.0
    expected = []
    for _ts in u.trajectory:
        velocities = np.asarray(u.atoms.velocities, dtype=np.float64)
        mv2 = np.sum(masses[:, None] * velocities**2)
        expected.append(mv2 / (n_dof * GAS_CONSTANT_CODE_UNITS))
    np.testing.assert_allclose(series.temperatures, expected, rtol=1e-6)


def test_aa_temperature_saved_and_reloaded(tmp_path):
    u = _make_protein_universe(n_frames=2)
    path = tmp_path / "aa_temperature.npz"
    cg, _u_cg = CoarseGrain.cg_universe(
        aa=u,
        select="all",
        n_constraints=3.0,
        output_aa_temperature=str(path),
    )
    loaded = AATemperature.load(path)
    np.testing.assert_allclose(
        loaded.temperatures, cg.aa_temperature.temperatures
    )
    np.testing.assert_array_equal(loaded.frame_ids, cg.aa_temperature.frame_ids)
    assert loaded.n_atoms == 9
    assert loaded.n_constraints == 3.0


def test_cg_map_has_no_aa_temperature_keys(tmp_path):
    u = _make_protein_universe(n_frames=2)
    map_path = tmp_path / "cg_map.npz"
    CoarseGrain.cg_universe(
        aa=u,
        select="all",
        n_constraints=3.0,
        output_cg_map=str(map_path),
    )
    with np.load(map_path) as archive:
        assert "temperatures" not in archive.files
        assert "frame_ids" not in archive.files
    reloaded = CoarseGrain.from_cg_map(u.atoms, map_path)
    assert reloaded.aa_temperature is None


def test_aa_temperature_absent_without_source_velocities():
    from MDAnalysis.coordinates.memory import MemoryReader

    u = _make_protein_universe(n_frames=2)
    positions = np.array(u.trajectory.coordinate_array, dtype=np.float32)
    u.trajectory = MemoryReader(positions)
    cg, _u_cg = CoarseGrain.cg_universe(aa=u, select="all")
    assert cg.aa_temperature is None


def test_output_aa_temperature_needs_source_velocities(tmp_path):
    from MDAnalysis.coordinates.memory import MemoryReader

    u = _make_protein_universe(n_frames=2)
    positions = np.array(u.trajectory.coordinate_array, dtype=np.float32)
    u.trajectory = MemoryReader(positions)
    with pytest.raises(ValueError, match="needs source velocities"):
        CoarseGrain.cg_universe(
            aa=u,
            select="all",
            output_aa_temperature=str(tmp_path / "aa_temperature.npz"),
        )


def test_build_canonical_mapping_bead_counts():
    u = _make_protein_universe()
    mapping = CoarseGrain.from_atomgroup(u.atoms).mapping
    assert mapping.n_beads == 3
    assert mapping.bead_types == ["BACK", "SIDE", "BACK"]
    assert mapping.bead_masses[0] == pytest.approx(54.0)
    assert mapping.bead_masses[1] == pytest.approx(12.0)


def test_map_positions_matches_hand_com():
    u = _make_protein_universe()
    u.atoms.positions = np.arange(
        u.atoms.n_atoms * 3, dtype=np.float32
    ).reshape(-1, 3)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    bead_pos = cg.map_positions(u.atoms.positions)

    back_atoms = u.select_atoms("index 0 1 2 3")
    expected_back = np.average(
        back_atoms.positions, axis=0, weights=back_atoms.masses
    )
    np.testing.assert_allclose(bead_pos[0], expected_back)


def test_backmap_guesses_missing_masses_from_atom_names():
    u = _make_protein_universe()
    u.atoms.masses = np.zeros(u.atoms.n_atoms, dtype=np.float32)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    masses = cg._atom_masses()
    assert masses[0] == pytest.approx(14.007)  # N
    assert masses[1] == pytest.approx(12.011)  # CA

    cg_vectors = np.ones((cg.mapping.n_beads, 3), dtype=np.float64)
    aa_vectors = cg.backmap_modes(cg_vectors)
    assert aa_vectors.shape == (u.atoms.n_atoms, 3)
    assert np.all(np.isfinite(aa_vectors))


def test_backmap_mass_weighted_formula():
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms)
    masses = u.atoms.masses.astype(np.float64)
    cg_vectors = np.arange(cg.mapping.n_beads * 3, dtype=np.float64).reshape(
        -1, 3
    )
    aa_vectors = cg.backmap_modes(cg_vectors)

    for bead_idx, indices in enumerate(cg.mapping.atom_indices):
        bead_mass = cg.mapping.bead_masses[bead_idx]
        expected = (
            cg_vectors[bead_idx]
            * np.sqrt(masses[indices] / bead_mass)[:, np.newaxis]
        )
        np.testing.assert_allclose(aa_vectors[indices], expected)

        physical = aa_vectors[indices] / np.sqrt(masses[indices])[:, np.newaxis]
        np.testing.assert_allclose(
            physical,
            np.broadcast_to(
                cg_vectors[bead_idx] / np.sqrt(bead_mass),
                physical.shape,
            ),
        )

    aa_cartesian = cartesian_displacements(aa_vectors, masses)
    cg_cartesian = cartesian_displacements(cg_vectors, cg.mapping.bead_masses)
    for bead_idx, indices in enumerate(cg.mapping.atom_indices):
        np.testing.assert_allclose(
            aa_cartesian[indices],
            np.broadcast_to(cg_cartesian[bead_idx], (len(indices), 3)),
        )


def test_cg_universe_from_files(tmp_path):
    u = _make_protein_universe(n_frames=3)
    aa_top = tmp_path / "aa.gro"
    aa_traj = tmp_path / "aa.trr"
    u.atoms.write(str(aa_top))
    with mda.Writer(str(aa_traj), n_atoms=u.atoms.n_atoms) as writer:
        for _ts in u.trajectory:
            writer.write(u.atoms)

    cg_top = tmp_path / "cg.top"
    cg_traj = tmp_path / "cg.trr"
    cg, u_cg = CoarseGrain.cg_universe(
        aa=(aa_top, aa_traj),
        select="all",
        output_cg_topology=str(cg_top),
        output_cg_trajectory=str(cg_traj),
    )

    assert cg.mapping.n_beads == 3
    assert len(u_cg.trajectory) == 3
    np.testing.assert_allclose(u_cg.atoms.masses, cg.mapping.bead_masses)


def test_build_universe_benchmark_records_phase_timings():
    u = _make_protein_universe(n_frames=3)
    cg, u_cg = CoarseGrain.cg_universe(u, benchmark=True)

    assert len(u_cg.trajectory) == 3
    from pyfresean.benchmark_keys import (
        BENCH_T_ASSEMBLE_UNIVERSE,
        BENCH_T_FRAME_PROCESSING,
        BENCH_T_MAPPING,
        BENCH_T_CG_TOTAL,
        BENCH_T_WRITE_OUTPUTS,
    )

    timings = cg.benchmark
    assert set(timings) == {
        BENCH_T_MAPPING,
        BENCH_T_FRAME_PROCESSING,
        BENCH_T_WRITE_OUTPUTS,
        BENCH_T_ASSEMBLE_UNIVERSE,
        BENCH_T_CG_TOTAL,
    }
    for key in timings:
        assert timings[key] >= 0.0
    assert timings[BENCH_T_MAPPING] > 0.0
    assert timings[BENCH_T_FRAME_PROCESSING] > 0.0
    assert timings[BENCH_T_CG_TOTAL] == pytest.approx(
        timings[BENCH_T_MAPPING]
        + timings[BENCH_T_FRAME_PROCESSING]
        + timings[BENCH_T_WRITE_OUTPUTS]
        + timings[BENCH_T_ASSEMBLE_UNIVERSE]
    )


def test_cg_universe_shapes():
    u = _make_protein_universe(n_frames=3)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()

    assert len(u_cg.trajectory) == 3
    assert u_cg.atoms.n_atoms == 3
    assert u_cg.trajectory.ts.has_velocities

    u.trajectory[0]
    cg_bead_pos = cg.map_positions(u.atoms.positions)
    np.testing.assert_allclose(u_cg.trajectory[0].positions, cg_bead_pos)


def test_cg_universe_keeps_source_resids():
    u = _make_protein_universe(n_frames=1)
    u.residues.resids = [3, 4]
    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()

    assert u_cg.residues.n_residues == 2
    assert u_cg.residues.resnames.tolist() == ["ALA", "GLY"]
    assert u_cg.residues.resids.tolist() == [3, 4]
    assert cg.mapping.resids.tolist() == [3, 3, 4]


def test_cg_of_later_residue_does_not_invent_leading_residues():
    u = _make_protein_universe(n_frames=1)
    u.residues.resids = [1, 3]
    cg = CoarseGrain.from_atomgroup(u.residues[1].atoms)
    u_cg = cg.build_universe()

    assert u_cg.residues.n_residues == 1
    assert u_cg.residues.resnames.tolist() == ["GLY"]
    assert int(u_cg.residues.resids[0]) == 3


def test_cg_keeps_chain_and_writes_source_resid(tmp_path):
    from MDAnalysis.coordinates.memory import MemoryReader

    names = ["N", "CA", "C", "O", "N", "CA", "C", "O", "CB"]
    masses = [14.0, 12.0, 12.0, 16.0, 14.0, 12.0, 12.0, 16.0, 12.0]
    u = mda.Universe.empty(
        n_atoms=len(names),
        n_residues=2,
        n_segments=2,
        atom_resindex=np.array([0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32),
        residue_segindex=np.array([0, 1], dtype=np.int32),
        trajectory=True,
        velocities=True,
    )
    u.add_TopologyAttr("names")
    u.add_TopologyAttr("resnames")
    u.add_TopologyAttr("resids")
    u.add_TopologyAttr("masses")
    u.add_TopologyAttr("segids")
    u.add_TopologyAttr("chainIDs")
    u.atoms.names = names
    u.atoms.masses = masses
    u.residues.resnames = ["GLY", "ALA"]
    u.residues.resids = [3, 3]
    u.segments.segids = ["A", "B"]
    u.atoms.chainIDs = ["A", "A", "A", "A", "B", "B", "B", "B", "B"]
    u.trajectory = MemoryReader(
        np.zeros((1, len(names), 3), dtype=np.float32),
        velocities=np.zeros((1, len(names), 3), dtype=np.float32),
    )

    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()
    assert u_cg.residues.resids.tolist() == [3, 3]
    assert u_cg.residues.resnames.tolist() == ["GLY", "ALA"]
    assert [str(segid) for segid in u_cg.segments.segids] == ["A", "B"]
    assert [str(chain) for chain in u_cg.atoms.chainIDs] == ["A", "B", "B"]

    top_path = tmp_path / "cg.top"
    cg._write_top_file(u_cg, str(top_path))
    atom_lines = [
        line
        for line in top_path.read_text().splitlines()
        if " BACK " in line or " SIDE " in line
    ]
    assert [line.split()[2] for line in atom_lines] == ["3", "3", "3"]

    pdb_path = tmp_path / "cg.pdb"
    u_cg.atoms.write(str(pdb_path))
    loaded = mda.Universe(str(pdb_path))
    assert loaded.residues.resids.tolist() == [3, 3]
    assert [str(chain) for chain in loaded.atoms.chainIDs] == ["A", "B", "B"]


def test_cg_keeps_mdanalysis_system_segid():
    u = _make_protein_universe(n_frames=1)
    u.add_TopologyAttr("segids")
    u.add_TopologyAttr("chainIDs")
    u.segments.segids = ["SYSTEM"]
    u.atoms.chainIDs = ["A"] * u.atoms.n_atoms

    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()
    assert cg.mapping.segids == ["SYSTEM", "SYSTEM", "SYSTEM"]
    assert [str(segid) for segid in u_cg.segments.segids] == ["SYSTEM"]
    assert [str(chain) for chain in u_cg.atoms.chainIDs] == ["A", "A", "A"]


def test_cg_leaves_missing_segid_blank():
    u = _make_protein_universe(n_frames=1)
    u.add_TopologyAttr("chainIDs")
    u.atoms.chainIDs = ["A"] * u.atoms.n_atoms

    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()
    assert cg.mapping.segids == ["", "", ""]
    with pytest.raises(mda.exceptions.NoDataError):
        _ = u_cg.segments.segids
    assert [str(chain) for chain in u_cg.atoms.chainIDs] == ["A", "A", "A"]


def test_old_cg_map_without_residue_identity_uses_resindex(tmp_path):
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms)
    path = tmp_path / "cg_map.npz"
    cg.save_mapping(path)
    with np.load(path, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
    for key in ("resids", "segids", "chain_ids"):
        del data[key]
    old_path = tmp_path / "old_cg_map.npz"
    np.savez_compressed(old_path, **data)

    loaded, method = CoarseGrain.load_mapping(old_path)
    assert method == "backbone-sidechain"
    np.testing.assert_array_equal(loaded.resids, loaded.resindices + 1)
    assert loaded.segids == [""] * loaded.n_beads
    assert loaded.chain_ids == [""] * loaded.n_beads


def test_cg_universe_writes_standard_files(tmp_path):
    u = _make_protein_universe(n_frames=2)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    top_path = tmp_path / "cg.pdb"
    traj_path = tmp_path / "cg.trr"

    u_cg = cg.build_universe(
        output_cg_topology=str(top_path), output_cg_trajectory=str(traj_path)
    )

    assert top_path.is_file()
    assert traj_path.is_file()
    assert u_cg.atoms.n_atoms == 3

    u_top = mda.Universe(str(top_path))
    u_traj = mda.Universe(str(top_path), str(traj_path))
    assert u_top.atoms.n_atoms == 3
    assert len(u_traj.trajectory) == 2
    assert u_traj.trajectory.ts.has_velocities


def test_cg_universe_writes_top_file(tmp_path):
    u = _make_protein_universe(n_frames=2)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    top_path = tmp_path / "cg.top"
    gro_path = tmp_path / "cg.gro"
    traj_path = tmp_path / "cg.trr"

    u_cg = cg.build_universe(
        output_cg_topology=str(top_path),
        output_cg_trajectory=str(traj_path),
        in_memory=False,
    )

    assert top_path.is_file()
    assert gro_path.is_file()
    np.testing.assert_allclose(u_cg.atoms.masses, cg.mapping.bead_masses)

    u_reload = mda.Universe(
        str(top_path),
        str(traj_path),
        topology_format="ITP",
    )
    cg._restore_bead_masses(u_reload)
    np.testing.assert_allclose(u_reload.atoms.masses, cg.mapping.bead_masses)
    assert len(u_reload.trajectory) == len(u_cg.trajectory)


def test_pdb_reload_warns_when_masses_restored(tmp_path):
    u = _make_protein_universe(n_frames=2)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    pdb_path = tmp_path / "cg.pdb"
    traj_path = tmp_path / "cg.trr"

    with pytest.warns((TopologyFormatWarning, MissingBeadMassWarning)):
        cg.build_universe(
            output_cg_topology=str(pdb_path),
            output_cg_trajectory=str(traj_path),
            in_memory=False,
        )

    u_reload = mda.Universe(str(pdb_path), str(traj_path))
    assert not cg._bead_masses_trusted(u_reload)
    with pytest.warns(MissingBeadMassWarning):
        cg._restore_bead_masses(u_reload)
    np.testing.assert_allclose(u_reload.atoms.masses, cg.mapping.bead_masses)


def test_cg_universe_file_backed_without_memory_reader(tmp_path):
    from MDAnalysis.coordinates.memory import MemoryReader

    u = _make_protein_universe(n_frames=3)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    top_path = tmp_path / "cg.pdb"
    traj_path = tmp_path / "cg.trr"

    with pytest.warns((TopologyFormatWarning, MissingBeadMassWarning)):
        u_cg = cg.build_universe(
            output_cg_topology=str(top_path),
            output_cg_trajectory=str(traj_path),
            in_memory=False,
        )

    assert not isinstance(u_cg.trajectory, MemoryReader)
    assert len(u_cg.trajectory) == 3
    assert u_cg.trajectory.ts.has_velocities
    np.testing.assert_allclose(u_cg.atoms.masses, cg.mapping.bead_masses)

    u.trajectory[0]
    expected = cg.map_positions(u.atoms.positions)
    np.testing.assert_allclose(
        u_cg.trajectory[0].positions, expected, rtol=1e-4
    )


def test_cg_universe_in_memory_false_requires_output_paths():
    u = _make_protein_universe(n_frames=2)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    with pytest.raises(
        ValueError, match="output_cg_trajectory and output_cg_topology"
    ):
        cg.build_universe(in_memory=False)


def test_empty_cg_universe_reuses_cached_shells():
    u = _make_protein_universe()
    cg = CoarseGrain.from_atomgroup(u.atoms)

    top_a = cg.empty_cg_universe(n_frames=0)
    top_b = cg.empty_cg_universe(n_frames=0)
    assert top_a is top_b

    scratch_a = cg.empty_cg_universe(n_frames=1)
    scratch_b = cg.empty_cg_universe(n_frames=1)
    assert scratch_a is scratch_b

    mem_a = cg.empty_cg_universe(n_frames=4)
    mem_b = cg.empty_cg_universe(n_frames=4)
    assert mem_a is mem_b

    mem_c = cg.empty_cg_universe(n_frames=2)
    assert mem_c is not mem_a


def test_fresean_runs_on_cg_trajectory():
    from pyfresean import FRESEAN

    u = _make_protein_universe(n_frames=4)
    cg = CoarseGrain.from_atomgroup(u.atoms)
    u_cg = cg.build_universe()

    analysis = FRESEAN(
        u_cg,
        select="all",
        n_constraints=cg.mapping.n_constraints,
        n_corr=4,
        dt=0.02,
        sigma=10.0,
    )
    analysis.run()
    assert analysis.results.vdos_total.shape[0] == 4


def _assert_same_trajectory(left, right, atol=1e-4):
    assert len(left.trajectory) == len(right.trajectory)
    for frame in range(len(left.trajectory)):
        left.trajectory[frame]
        right.trajectory[frame]
        np.testing.assert_allclose(
            left.atoms.positions,
            right.atoms.positions,
            atol=atol,
            rtol=1e-5,
        )
        if (
            left.trajectory.ts.has_velocities
            or right.trajectory.ts.has_velocities
        ):
            np.testing.assert_allclose(
                left.atoms.velocities,
                right.atoms.velocities,
                atol=atol,
                rtol=1e-5,
            )


def _write_aa_trajectory(universe, tmp_path):
    topology = tmp_path / "aa.gro"
    trajectory = tmp_path / "aa.trr"
    universe.atoms.write(str(topology))
    with mda.Writer(str(trajectory), n_atoms=universe.atoms.n_atoms) as writer:
        for _ts in universe.trajectory:
            writer.write(universe.atoms)
    return topology, trajectory


def test_resolve_cg_workers_and_frame_selection():
    from pyfresean.coarsegrain.parallel import (
        frame_mapping_chunk,
        iter_selected_frames,
        resolve_cg_workers,
    )

    assert resolve_cg_workers(1) == 1
    assert resolve_cg_workers(-1) >= 1
    assert resolve_cg_workers(4) == 4
    with pytest.raises(ValueError, match="n_workers"):
        resolve_cg_workers(0)
    with pytest.raises(ValueError, match="n_workers"):
        resolve_cg_workers(-2)

    class _Stream:
        def __iter__(self):
            for i in range(6):
                yield i

        def __len__(self):
            raise AssertionError("trajectory length was requested")

    assert list(iter_selected_frames(_Stream(), None, None, None)) == list(
        range(6)
    )
    assert list(iter_selected_frames(_Stream(), 1, 5, 2)) == [1, 3]
    with pytest.raises(ValueError, match="start"):
        list(iter_selected_frames(_Stream(), -1, None, None))
    assert frame_mapping_chunk(None) == 512
    assert frame_mapping_chunk({"frame_mapping": {"chunk": 32}}) == 32
    with pytest.raises(ValueError, match="chunk"):
        frame_mapping_chunk({"frame_mapping": {"chunk": 0}})


def _frame_mapping(n_workers):
    return {"frame_mapping": {"n_workers": n_workers}}


def test_frame_mapping_workers_accepts_parallel_dict():
    from pyfresean.coarsegrain.parallel import frame_mapping_workers

    assert frame_mapping_workers(None) == 1
    assert frame_mapping_workers(_frame_mapping(2)) == 2
    assert frame_mapping_workers(_frame_mapping(1)) == 1
    with pytest.raises(ValueError, match="unknown parallel phase"):
        frame_mapping_workers({"eigen": {"n_workers": 2}})
    with pytest.raises(ValueError, match="accepts 'n_workers'"):
        frame_mapping_workers({"frame_mapping": {"n_jobs": 2}})


def test_n_workers_rejects_bad_values():
    universe = _make_protein_universe(n_frames=2)
    with pytest.raises(ValueError, match="n_workers"):
        CoarseGrain.cg_universe(universe, parallel=_frame_mapping(0))
    with pytest.raises(ValueError, match="n_workers"):
        CoarseGrain.cg_universe(universe, parallel=_frame_mapping(-2))


def test_parallel_in_memory_matches_serial():
    universe = _make_protein_universe(n_frames=8)
    frames = [0, 2, 4, 1, 3, 5, 6, 7]
    _, serial = CoarseGrain.cg_universe(universe, frames=frames)
    _, parallel = CoarseGrain.cg_universe(
        universe,
        frames=frames,
        select="resid 1",
        parallel=_frame_mapping(2),
    )
    _, serial_sel = CoarseGrain.cg_universe(
        universe, frames=frames, select="resid 1"
    )
    _, parallel_all = CoarseGrain.cg_universe(
        universe, frames=frames, parallel=_frame_mapping(4)
    )
    _assert_same_trajectory(serial, parallel_all)
    _assert_same_trajectory(serial_sel, parallel)


def test_chunked_workers_match_serial_without_length():
    universe = _make_protein_universe(n_frames=5)
    _, serial = CoarseGrain.cg_universe(universe, stop=3)
    _, parallel = CoarseGrain.cg_universe(
        universe,
        stop=3,
        parallel={"frame_mapping": {"n_workers": 2, "chunk": 2}},
    )
    assert len(serial.trajectory) == 3
    _assert_same_trajectory(serial, parallel)


@pytest.mark.parametrize("n_workers", [1, 2, 4])
@pytest.mark.parametrize("chunk", [16, 64, 512])
def test_worker_chunk_grid_matches_serial(n_workers, chunk):
    universe = _make_protein_universe(n_frames=65)
    _, serial = CoarseGrain.cg_universe(universe)
    _, mapped = CoarseGrain.cg_universe(
        universe,
        parallel={"frame_mapping": {"n_workers": n_workers, "chunk": chunk}},
    )
    assert len(mapped.trajectory) == 65
    _assert_same_trajectory(serial, mapped)


def test_parallel_memory_transform_matches_serial():
    from pyfresean.transformations import RemoveRigidVelocity

    universe = _make_protein_universe(n_frames=4)
    universe.trajectory.add_transformations(RemoveRigidVelocity(universe.atoms))
    _, serial = CoarseGrain.cg_universe(universe)
    _, parallel = CoarseGrain.cg_universe(universe, parallel=_frame_mapping(2))
    _assert_same_trajectory(serial, parallel)
    plain = _make_protein_universe(n_frames=4)
    _, untransformed = CoarseGrain.cg_universe(plain)
    parallel.trajectory[0]
    untransformed.trajectory[0]
    assert not np.allclose(
        parallel.atoms.velocities,
        untransformed.atoms.velocities,
        atol=1e-5,
    )


def test_parallel_file_matches_serial(tmp_path):
    universe = _make_protein_universe(n_frames=6)
    topology, trajectory = _write_aa_trajectory(universe, tmp_path)
    _, serial = CoarseGrain.cg_universe((topology, trajectory))
    _, parallel = CoarseGrain.cg_universe(
        (topology, trajectory), parallel=_frame_mapping(3)
    )
    _assert_same_trajectory(serial, parallel)


def test_parallel_file_replays_align(tmp_path):
    from pyfresean.transformations import Align

    universe = _make_protein_universe(n_frames=4)
    topology, trajectory = _write_aa_trajectory(universe, tmp_path)
    loaded = mda.Universe(str(topology), str(trajectory))
    reference = np.array(loaded.atoms.positions, dtype=np.float64, copy=True)
    reference[:, 0] += 5.0
    loaded.trajectory.add_transformations(
        Align(
            loaded.atoms,
            reference_positions=reference,
            center_com=True,
            rotate=False,
            place_com_in_box=False,
        )
    )
    _, serial = CoarseGrain.cg_universe(loaded)
    _, parallel = CoarseGrain.cg_universe(loaded, parallel=_frame_mapping(2))
    _assert_same_trajectory(serial, parallel)
    original = reference.copy()
    original[:, 0] -= 5.0
    parallel.trajectory[0]
    mapped = CoarseGrain.from_atomgroup(loaded.atoms).map_positions(original)
    assert not np.allclose(
        parallel.atoms.positions,
        mapped,
        atol=1e-3,
    )


def test_unwrap_without_file_bonds_reads_in_parent(tmp_path):
    from pyfresean.transformations import Unwrap

    universe = _make_protein_universe(n_frames=2)
    topology, trajectory = _write_aa_trajectory(universe, tmp_path)
    loaded = mda.Universe(str(topology), str(trajectory))
    loaded.add_bonds([(0, 1)])
    loaded.trajectory.add_transformations(Unwrap(loaded.atoms))
    _, serial = CoarseGrain.cg_universe(loaded)
    _, parallel = CoarseGrain.cg_universe(loaded, parallel=_frame_mapping(2))
    _assert_same_trajectory(serial, parallel)


def test_unknown_file_transform_runs_in_parent(tmp_path):
    from MDAnalysis.transformations.base import TransformationBase

    class Boom(TransformationBase):
        def __init__(self, atomgroup):
            super().__init__(max_threads=1, parallelizable=True)
            self.atomgroup = atomgroup

        def __call__(self, ts):
            return ts

    universe = _make_protein_universe(n_frames=3)
    topology, trajectory = _write_aa_trajectory(universe, tmp_path)
    loaded = mda.Universe(str(topology), str(trajectory))
    loaded.trajectory.add_transformations(Boom(loaded.atoms))
    _, serial = CoarseGrain.cg_universe(loaded)
    _, parallel = CoarseGrain.cg_universe(loaded, parallel=_frame_mapping(2))
    assert len(serial.trajectory) == 3
    _assert_same_trajectory(serial, parallel)


def test_parallel_disk_matches_serial(tmp_path):
    universe = _make_protein_universe(n_frames=6)

    def _run(tag, n_workers):
        with pytest.warns((TopologyFormatWarning, MissingBeadMassWarning)):
            return CoarseGrain.cg_universe(
                universe,
                output_cg_topology=str(tmp_path / f"{tag}.gro"),
                output_cg_trajectory=str(tmp_path / f"{tag}.trr"),
                in_memory=False,
                parallel=None if n_workers == 1 else _frame_mapping(n_workers),
            )

    _, serial = _run("serial", 1)
    _, parallel = _run("parallel", 2)
    _assert_same_trajectory(serial, parallel)


def test_parallel_file_disk_matches_serial(tmp_path):
    universe = _make_protein_universe(n_frames=4)
    aa_dir = tmp_path / "aa"
    aa_dir.mkdir()
    topology, trajectory = _write_aa_trajectory(universe, aa_dir)

    def _run(tag, n_workers):
        with pytest.warns((TopologyFormatWarning, MissingBeadMassWarning)):
            return CoarseGrain.cg_universe(
                (topology, trajectory),
                output_cg_topology=str(tmp_path / f"{tag}.gro"),
                output_cg_trajectory=str(tmp_path / f"{tag}.trr"),
                in_memory=False,
                parallel=None if n_workers == 1 else _frame_mapping(n_workers),
            )

    _, serial = _run("serial", 1)
    _, parallel = _run("parallel", 2)
    _assert_same_trajectory(serial, parallel)


def test_parallel_benchmark_records_frame_processing():
    from pyfresean.benchmark_keys import (
        BENCH_T_ASSEMBLE_UNIVERSE,
        BENCH_T_CG_TOTAL,
        BENCH_T_FRAME_PROCESSING,
        BENCH_T_MAPPING,
        BENCH_T_WRITE_OUTPUTS,
    )

    universe = _make_protein_universe(n_frames=4)
    cg, coarse = CoarseGrain.cg_universe(
        universe, parallel=_frame_mapping(2), benchmark=True
    )
    assert len(coarse.trajectory) == 4
    timings = cg.benchmark
    assert timings[BENCH_T_FRAME_PROCESSING] > 0.0
    assert timings[BENCH_T_CG_TOTAL] == pytest.approx(
        timings[BENCH_T_MAPPING]
        + timings[BENCH_T_FRAME_PROCESSING]
        + timings[BENCH_T_WRITE_OUTPUTS]
        + timings[BENCH_T_ASSEMBLE_UNIVERSE]
    )
