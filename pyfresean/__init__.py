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
    cyclic_basis,
    load_basis,
    symmetry_adapted_modes,
)
from pyfresean.transformations import (
    Align,
    AssembleComplex,
    RemoveRigidVelocity,
    Unwrap,
)

__all__ = [
    "FRESEAN",
    "Align",
    "AssembleComplex",
    "RemoveRigidVelocity",
    "Unwrap",
    "CoarseGrain",
    "CoarseGrainMap",
    "SUPPORTED_CG_METHODS",
    "SymmetryBasis",
    "load_basis",
    "cyclic_basis",
    "symmetry_adapted_modes",
    "__version__",
]
__version__ = version("pyfresean")
