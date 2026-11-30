"""Symmetry-adapted FRESEAN: block diagonalization by point-group irreps.

* :mod:`pyfresean.symmetry.basis` — :class:`SymmetryBasis`, the contract.
* :mod:`pyfresean.symmetry.adapt` — block diagonalization and ``ε(ω)``.
* :mod:`pyfresean.symmetry.cyclic` — built-in ``C_n`` basis constructor.
* :mod:`pyfresean.symmetry.pogropro` — bridge to PoGroPro for all groups
  (``build_basis`` runs it live, ``basis_from_pogropro`` loads its output).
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
from pyfresean.symmetry.pogropro import (
    basis_from_pogropro,
    build_basis,
    from_assembled,
    import_pogropro,
)

__all__ = [
    "IrrepBlock",
    "SymmetryBasis",
    "SymmetryModes",
    "SymmetryGeometryWarning",
    "basis_from_pogropro",
    "build_basis",
    "copy_layout",
    "cyclic_axis",
    "cyclic_basis",
    "cyclic_geometry_residual",
    "from_assembled",
    "group_average",
    "import_pogropro",
    "rotation_matrix",
    "symmetry_adapted_modes",
    "symmetry_epsilon",
]
