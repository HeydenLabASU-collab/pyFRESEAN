import warnings

import numpy as np
import pytest
from MDAnalysis.analysis.align import rotation_matrix

from pyfresean.exceptions import MissingBoxWarning, MissingVelocityWarning
from pyfresean.transformations import (
    Align,
    AssembleComplex,
    RemoveRigidVelocity,
    Unwrap,
)
from pyfresean.transformations.assemble import AssembleComplexWarning
from pyfresean.tests.utils import make_Universe


def test_align_warns_and_uses_dummy_box_when_wrapping():
    u = make_Universe(extras=("masses",), n_frames=1)
    u.atoms.masses = np.ones(u.atoms.n_atoms)
    u.dimensions = None
    align = Align(u.atoms, place_com_in_box=True)

    with pytest.warns(MissingBoxWarning, match="dummy box"):
        align._ensure_box()

    assert u.dimensions is not None


def test_align_no_warning_without_wrapping():
    u = make_Universe(extras=("masses",), n_frames=1)
    u.atoms.masses = np.ones(u.atoms.n_atoms)
    u.dimensions = None
    align = Align(u.atoms, place_com_in_box=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        align(u.trajectory[0])

    assert not any(issubclass(w.category, MissingBoxWarning) for w in caught)
    assert u.dimensions is None


def test_unwrap_warns_and_skips_without_box():
    u = make_Universe(n_frames=1)
    u.dimensions = None
    unwrap = Unwrap(u.atoms)

    with pytest.warns(MissingBoxWarning, match="skipping unwrap"):
        ts = unwrap(u.trajectory[0])

    assert ts is u.trajectory[0]


@pytest.mark.parametrize("center_com", [True, False])
def test_align_rotates_velocities_and_forces_once(center_com):
    """Kabsch fit rotates velocities and forces once, via MDAnalysis."""
    positions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    # +90 degrees about z: (x, y, z) -> (-y, x, z), applied once.
    reference = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.5, -0.5, 0.25],
        ]
    )
    shift = np.array([10.0, 20.0, 30.0])
    mobile = positions + shift
    target = reference + shift
    weights = np.ones(4)
    rot, _ = rotation_matrix(
        mobile - mobile.mean(axis=0),
        target - target.mean(axis=0),
        weights=weights,
    )
    # One application of the Kabsch matrix. A second pass is rot.T @ rot.T.
    expected_vectors = vectors @ rot.T
    universe = make_Universe(
        extras=("masses",),
        size=(4, 1, 1),
        n_frames=1,
        velocities=True,
        forces=True,
    )
    universe.atoms.masses = np.ones(4)
    universe.atoms.positions = positions + shift
    universe.atoms.velocities = vectors.copy()
    universe.atoms.forces = vectors.copy()

    Align(
        universe.atoms,
        reference_positions=reference + shift,
        place_com_in_box=False,
        center_com=center_com,
    )(universe.trajectory[0])

    np.testing.assert_allclose(
        universe.atoms.positions, reference + shift, atol=1e-6
    )
    np.testing.assert_allclose(
        universe.atoms.velocities, expected_vectors, atol=1e-6
    )
    np.testing.assert_allclose(
        universe.atoms.forces, expected_vectors, atol=1e-6
    )


def test_align_superimposes_translated_copy():
    u = make_Universe(extras=("masses",), n_frames=1)
    u.atoms.masses = np.ones(u.atoms.n_atoms)
    ref = u.atoms.positions.copy() + np.array([10.0, 0.0, 0.0])
    align = Align(u.atoms, reference_positions=ref, place_com_in_box=False)
    align(u.trajectory[0])
    rmsd = np.sqrt(np.mean(np.sum((u.atoms.positions - ref) ** 2, axis=1)))
    assert rmsd < 1e-6


def test_subtract_com_velocity():
    u = make_Universe(extras=("masses",), n_frames=1, velocities=True)
    u.atoms.masses = np.ones(u.atoms.n_atoms)
    u.atoms.velocities = np.random.default_rng(0).standard_normal(
        (u.atoms.n_atoms, 3)
    )
    align = Align(u.atoms, place_com_in_box=False, subtract_com_velocity=True)
    align(u.trajectory[0])
    sel = u.atoms
    com_vel = np.average(sel.velocities, axis=0, weights=sel.masses)
    np.testing.assert_allclose(com_vel, 0, atol=1e-6)


def _square_atoms():
    universe = make_Universe(
        extras=("masses",),
        size=(4, 1, 1),
        n_frames=1,
        velocities=True,
    )
    universe.atoms.masses = np.ones(4)
    universe.atoms.positions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    return universe


def test_remove_rigid_velocity_keeps_internal_motion():
    universe = _square_atoms()
    internal = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    omega = np.array([0.2, -0.4, 0.1])
    v_com = np.array([0.3, 0.1, -0.2])
    positions = universe.atoms.positions.copy()
    universe.atoms.velocities = internal + v_com + np.cross(omega, positions)

    RemoveRigidVelocity(universe.atoms)(universe.trajectory[0])

    np.testing.assert_allclose(universe.atoms.positions, positions)
    np.testing.assert_allclose(universe.atoms.velocities, internal, atol=1e-5)


def test_remove_rigid_velocity_warns_without_velocities():
    universe = make_Universe(extras=("masses",), size=(4, 1, 1), n_frames=1)
    universe.atoms.masses = np.ones(4)
    transform = RemoveRigidVelocity(universe.atoms)

    with pytest.warns(MissingVelocityWarning, match="no velocities"):
        transform(universe.trajectory[0])


def _trimer_universe(shift_copy=None, n_frames=1):
    """Three 4-atom copies in contact, optionally with one copy a box away."""
    n_copies, n_per = 3, 4
    n_atoms = n_copies * n_per
    u = make_Universe(size=(n_atoms, n_copies, n_copies), n_frames=n_frames)
    box = np.array([40.0, 40.0, 40.0, 90.0, 90.0, 90.0], dtype=np.float32)
    base = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        dtype=np.float32,
    )
    offsets = np.array([[10.0, 10.0, 10.0], [14.0, 10.0, 10.0], [12.0, 14.0, 10.0]])
    for frame in range(n_frames):
        u.trajectory[frame]
        pos = np.vstack([base + offsets[k] for k in range(n_copies)])
        if shift_copy is not None:
            start = shift_copy * n_per
            pos[start:start + n_per, 0] += box[0]
        u.atoms.positions = pos
        u.trajectory.ts.dimensions = box
    u.dimensions = box
    u.trajectory[0]
    return u


def test_assemble_complex_joins_a_copy_from_another_image():
    u = _trimer_universe(shift_copy=2)
    before = u.atoms.positions.copy()
    assemble = AssembleComplex(u.atoms, n_copies=3)
    assemble(u.trajectory[0])

    assert assemble.parallelizable is False
    assert assemble.moved_at_start == 1
    joined = u.atoms.positions
    assert np.allclose(joined[:8], before[:8])
    assert np.allclose(joined[8:], before[8:] - np.array([40.0, 0.0, 0.0]))
    centres = joined.reshape(3, 4, 3).mean(axis=1)
    assert np.max(np.linalg.norm(centres - centres[0], axis=1)) < 8.0


def test_assemble_complex_corrects_a_later_box_jump():
    u = _trimer_universe(n_frames=2)
    assemble = AssembleComplex(u.atoms, n_copies=3)
    u.trajectory.add_transformations(assemble)
    first = u.trajectory[0].positions.copy()

    u.trajectory[1]
    jumped = u.atoms.positions.copy()
    jumped[8:, 0] += 40.0
    u.atoms.positions = jumped
    assemble(u.trajectory.ts)

    assert assemble.jumps == 1
    assert np.allclose(u.atoms.positions[8:], first[8:])


def test_assemble_complex_requires_equal_copies():
    u = make_Universe(size=(10, 2, 2), n_frames=1)
    with pytest.raises(ValueError, match="equal copies"):
        AssembleComplex(u.atoms, n_copies=3)


def test_assemble_complex_requires_a_box():
    u = _trimer_universe()
    u.trajectory.ts.dimensions = None
    assemble = AssembleComplex(u.atoms, n_copies=3)
    with pytest.raises(ValueError, match="box dimensions"):
        assemble(u.trajectory.ts)


def test_assemble_complex_warns_when_copies_never_touch():
    u = _trimer_universe()
    pos = u.atoms.positions.copy()
    pos[4:8] += np.array([0.0, 20.0, 0.0])
    pos[8:] += np.array([0.0, 0.0, 20.0])
    u.atoms.positions = pos
    assemble = AssembleComplex(u.atoms, n_copies=3, contact_cutoff=3.0)
    with pytest.warns(AssembleComplexWarning, match="touches no other copy"):
        assemble(u.trajectory[0])


def test_add_transformations():
    u = make_Universe(extras=("masses",), n_frames=2, velocities=True)
    u.dimensions = np.array([50.0, 50.0, 50.0, 90.0, 90.0, 90.0])
    u.atoms.masses = np.ones(u.atoms.n_atoms)

    u.trajectory.add_transformations(
        Unwrap(u.atoms),
        Align(u.atoms, place_com_in_box=False),
    )
    assert len(u.trajectory.transformations) == 2
