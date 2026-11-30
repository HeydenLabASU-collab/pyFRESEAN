"""
pyFRESEAN
A Python package for FRESEAN based analysis
"""

# Add imports here
from importlib.metadata import version

from pyfresean.analysis import FRESEAN
from pyfresean.coarsegrain import (
    CoarseGrain,
    CoarseGrainMap,
    SUPPORTED_CG_METHODS,
)
from pyfresean.symmetry import (
    SymmetryBasis,
    basis_from_pogropro,
    cyclic_basis,
    symmetry_adapted_modes,
)
from pyfresean.transformations import Align, RemoveRigidVelocity, Unwrap

__all__ = [
    "FRESEAN",
    "Align",
    "RemoveRigidVelocity",
    "Unwrap",
    "CoarseGrain",
    "CoarseGrainMap",
    "SUPPORTED_CG_METHODS",
    "SymmetryBasis",
    "basis_from_pogropro",
    "cyclic_basis",
    "symmetry_adapted_modes",
    "__version__",
]
__version__ = version("pyfresean")
