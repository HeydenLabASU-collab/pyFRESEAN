import numpy as np
import pytest

from pyfresean.coarsegrain.aa_temperature import (
    GAS_CONSTANT_CODE_UNITS,
    AATemperature,
    temperature_from_mv2,
)


def _series(temps=(300.0, 300.0, 300.0), n_atoms=4, n_constraints=3.0):
    temps = np.asarray(temps, dtype=np.float64)
    return AATemperature(
        temperatures=temps,
        frame_ids=np.arange(temps.shape[0]),
        n_atoms=n_atoms,
        n_constraints=n_constraints,
    )


def test_temperature_from_mv2_matches_definition():
    n_dof = 12.0
    temps = np.array([300.0, 310.0])
    mv2 = n_dof * GAS_CONSTANT_CODE_UNITS * temps
    np.testing.assert_allclose(temperature_from_mv2(mv2, n_dof), temps)


def test_temperature_from_mv2_rejects_nonpositive_dof():
    with pytest.raises(ValueError, match="n_dof must be positive"):
        temperature_from_mv2(np.ones(2), 0.0)


def test_n_dof_and_n_frames():
    series = _series(n_atoms=4, n_constraints=3.0)
    assert series.n_dof == pytest.approx(9.0)
    assert series.n_frames == 3


def test_average_over_all_frames_and_selection():
    series = _series(temps=(290.0, 300.0, 310.0, 320.0), n_atoms=2)
    assert series.average() == pytest.approx(305.0)
    assert series.average(np.array([1, 2])) == pytest.approx(305.0)
    assert series.average([0]) == pytest.approx(290.0)


def test_average_empty_selection_raises():
    series = _series()
    with pytest.raises(ValueError, match="no frames selected"):
        series.average(np.array([], dtype=np.intp))


def test_nonpositive_average_raises():
    series = _series(temps=(0.0, 0.0))
    with pytest.raises(ValueError, match="not positive"):
        series.average()


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        AATemperature(
            temperatures=np.ones(3), frame_ids=np.arange(2), n_atoms=2
        )


def test_nonfinite_temperature_raises():
    with pytest.raises(ValueError, match="finite"):
        _series(temps=(300.0, np.nan))


def test_nonpositive_n_dof_raises():
    with pytest.raises(ValueError, match="must be positive"):
        _series(n_atoms=2, n_constraints=6.0)


def test_save_and_load_round_trip(tmp_path):
    series = AATemperature(
        temperatures=np.array([300.0, 301.5]),
        frame_ids=np.array([0, 2]),
        n_atoms=5,
        n_constraints=4.0,
    )
    path = tmp_path / "aa_temperature.npz"
    series.save(path)
    loaded = AATemperature.load(path)
    np.testing.assert_array_equal(loaded.temperatures, series.temperatures)
    np.testing.assert_array_equal(loaded.frame_ids, series.frame_ids)
    assert loaded.n_atoms == 5
    assert loaded.n_constraints == 4.0


def test_load_rejects_file_without_temperature_keys(tmp_path):
    path = tmp_path / "plain.npz"
    np.savez(path, n_constraints=np.array(0.0))
    with pytest.raises(ValueError, match="not an all-atom temperature file"):
        AATemperature.load(path)
