"""Symmetry-adapted FRESEAN: block diagonalization by point-group irreps.

* :mod:`pyfresean.symmetry.basis` — :class:`SymmetryBasis`, the contract.
* :mod:`pyfresean.symmetry.adapt` — block diagonalization and ``ε(ω)``.
* :mod:`pyfresean.symmetry.cyclic` — built-in ``C_n`` basis constructor.
* :mod:`pyfresean.symmetry.elements` — symmetry elements (axes, mirror
  planes) read off the operations, reported by ``summary()``.
* :mod:`pyfresean.symmetry.pointgroup` — bridge to the point-group
  backend for every group (``build_basis`` runs it live, ``load_basis``
  loads its output).
"""

from pyfresean.symmetry.adapt import (
    SymmetryModes,
    group_average,
    symmetry_adapted_modes,
    symmetry_epsilon,
    symmetry_spectrum,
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
from pyfresean.symmetry.elements import (
    SymmetryElement,
    classify_operation,
    format_symmetry_elements,
    symmetry_elements,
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
    "SymmetryElement",
    "SymmetryModes",
    "SymmetryGeometryWarning",
    "build_basis",
    "classify_operation",
    "copy_layout",
    "cyclic_axis",
    "cyclic_basis",
    "cyclic_geometry_residual",
    "format_symmetry_elements",
    "from_assembled",
    "group_average",
    "import_pointgroup_backend",
    "load_basis",
    "rotation_matrix",
    "symmetry_adapted_modes",
    "symmetry_elements",
    "symmetry_epsilon",
    "symmetry_spectrum",
]
