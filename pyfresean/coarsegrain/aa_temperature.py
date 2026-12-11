"""Per-frame all-atom temperature of the source selection.

For every coarse-grained frame, :class:`~pyfresean.coarsegrain.CoarseGrain`
records the temperature of the source all-atom selection,

    T_i = sum_k m_k |v_k|**2 / ((3N - n_c) * R),

with ``R = 8.3145 * 0.1`` in the trajectory units (masses in g/mol,
velocities in Angstrom/ps, temperatures in K). ``N`` is the number of
source atoms and ``n_c`` the source constraint count. The velocities are
the ones read during the coarse-graining pass, after any transforms on
the source trajectory.

The values are stored on :attr:`CoarseGrain.aa_temperature` and, when
asked, in their own ``.npz`` file, separate from the coarse-grained
mapping. :class:`~pyfresean.analysis.fresean.FRESEAN` takes that file,
or the object, as ``source_temperature``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

# Gas constant in the trajectory units above, as used throughout pyFRESEAN.
GAS_CONSTANT_CODE_UNITS = 8.3145 * 0.1

# Keys written by :meth:`AATemperature.save`.
NPZ_TEMPERATURES = "temperatures"
NPZ_FRAME_IDS = "frame_ids"
NPZ_N_ATOMS = "n_atoms"
NPZ_N_CONSTRAINTS = "n_constraints"
_REQUIRED_KEYS = (
    NPZ_TEMPERATURES,
    NPZ_FRAME_IDS,
    NPZ_N_ATOMS,
    NPZ_N_CONSTRAINTS,
)


def temperature_from_mv2(mv2: np.ndarray, n_dof: float) -> np.ndarray:
    """Temperatures in K from per-frame ``sum m v**2`` and ``n_dof``.

    ``T = sum m v**2 / (n_dof * R)``. The sum is twice the kinetic energy,
    so there is no factor of 1/2.
    """
    if n_dof <= 0:
        raise ValueError(f"n_dof must be positive; got {n_dof}")
    return np.asarray(mv2, dtype=np.float64) / (n_dof * GAS_CONSTANT_CODE_UNITS)


@dataclass
class AATemperature:
    """Per-frame all-atom temperature of the source selection.

    Attributes
    ----------
    temperatures
        Shape ``(n_frames,)``. Temperature in K of each coarse-grained
        frame, from the source velocities.
    frame_ids
        Shape ``(n_frames,)``. Trajectory frame index of each value, the
        same index :meth:`CoarseGrain.cg_universe` reads (``start``,
        ``stop``, ``step``, or an explicit frame list). This is not the
        trajectory time and not the ``step`` stride.
    n_atoms
        Number of source atoms ``N``.
    n_constraints
        Constraint count ``n_c`` of the source system, as given to
        :class:`~pyfresean.coarsegrain.CoarseGrain`.
    """

    temperatures: np.ndarray
    frame_ids: np.ndarray
    n_atoms: int
    n_constraints: float = 0.0

    def __post_init__(self) -> None:
        self.temperatures = np.asarray(
            self.temperatures, dtype=np.float64
        ).reshape(-1)
        self.frame_ids = np.asarray(self.frame_ids, dtype=np.int64).reshape(-1)
        self.n_atoms = int(self.n_atoms)
        self.n_constraints = float(self.n_constraints)
        if self.temperatures.shape != self.frame_ids.shape:
            raise ValueError(
                "temperatures and frame_ids must have the same length; "
                f"got {self.temperatures.shape[0]} and "
                f"{self.frame_ids.shape[0]}"
            )
        if not np.all(np.isfinite(self.temperatures)):
            raise ValueError("temperatures must be finite")
        if self.n_atoms <= 0:
            raise ValueError(f"n_atoms must be positive; got {self.n_atoms}")
        if self.n_dof <= 0:
            raise ValueError(
                "3 * n_atoms - n_constraints must be positive; "
                f"got {self.n_dof}"
            )

    @property
    def n_frames(self) -> int:
        """Number of coarse-grained frames."""
        return int(self.temperatures.shape[0])

    @property
    def n_dof(self) -> float:
        """Source degrees of freedom ``3 * N - n_c``."""
        return 3.0 * self.n_atoms - self.n_constraints

    def average(self, selection: Optional[np.ndarray] = None) -> float:
        """Mean temperature ``T_AA`` in K over the selected frames.

        ``selection`` is an array of indices into this object. ``None``
        uses every frame.
        """
        if selection is None:
            values = self.temperatures
        else:
            values = self.temperatures[np.asarray(selection, dtype=np.intp)]
        if values.size == 0:
            raise ValueError("no frames selected from the source temperature")
        average = float(np.mean(values))
        if not average > 0.0:
            raise ValueError(
                "source temperature is not positive; check that the source "
                "trajectory has velocities"
            )
        return average

    def save(self, path: Union[str, Path]) -> None:
        """Write the arrays and source metadata to an ``.npz`` file."""
        np.savez_compressed(
            str(path),
            **{
                NPZ_TEMPERATURES: self.temperatures,
                NPZ_FRAME_IDS: self.frame_ids,
                NPZ_N_ATOMS: np.array(self.n_atoms),
                NPZ_N_CONSTRAINTS: np.array(self.n_constraints),
            },
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AATemperature":
        """Read a file written by :meth:`save`."""
        with np.load(str(path), allow_pickle=False) as archive:
            missing = [
                key for key in _REQUIRED_KEYS if key not in archive.files
            ]
            if missing:
                raise ValueError(
                    f"{path} is not an all-atom temperature file; "
                    f"missing keys {missing}"
                )
            return cls(
                temperatures=archive[NPZ_TEMPERATURES],
                frame_ids=archive[NPZ_FRAME_IDS],
                n_atoms=int(archive[NPZ_N_ATOMS]),
                n_constraints=float(archive[NPZ_N_CONSTRAINTS]),
            )
