"""Symmetry-adapted FRESEAN: block diagonalization by point-group irreps.

* :mod:`pyfresean.symmetry.basis` — :class:`SymmetryBasis`, the contract.
* :mod:`pyfresean.symmetry.adapt` — block diagonalization and ``ε(ω)``.
* :mod:`pyfresean.symmetry.cyclic` — built-in ``C_n`` basis constructor.
* :mod:`pyfresean.symmetry.pointgroup` — bridge to the point-group
  backend for every group (``build_basis`` runs it live, ``load_basis``
  loads its output).
"""

from pyfresean.symmetry.adapt import (
    SymmetryModes,
    group_average,
    symmetry_adapted_modes,
    symmetry_epsilon,
)
from pyfresean.symmetry.basis import IrrepBlock, SymmetryBasis
from pyfresean.symmetry.cyclic import (
    SymmetryGeometryWarning,
    copy_layout,
    cyclic_axis,
    cyclic_basis,
    cyclic_geometry_residual,
    rotation_matrix,
)
from pyfresean.symmetry.pointgroup import (
    build_basis,
    from_assembled,
    import_pointgroup_backend,
    load_basis,
)

__all__ = [
    "IrrepBlock",
    "SymmetryBasis",
    "SymmetryModes",
    "SymmetryGeometryWarning",
    "build_basis",
    "copy_layout",
    "cyclic_axis",
    "cyclic_basis",
    "cyclic_geometry_residual",
    "from_assembled",
    "group_average",
    "import_pointgroup_backend",
    "load_basis",
    "rotation_matrix",
    "symmetry_adapted_modes",
    "symmetry_epsilon",
]
