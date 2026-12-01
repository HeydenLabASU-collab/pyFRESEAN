class pyFRESEANWarning(UserWarning):
    """Recoverable issue during pyFRESEAN analysis or transformations."""


class MissingBoxWarning(pyFRESEANWarning):
    """Trajectory frame has no periodic box dimensions."""


class MissingBeadMassWarning(pyFRESEANWarning):
    """CG bead masses were restored from the coarse-grain mapping."""


class TopologyFormatWarning(pyFRESEANWarning):
    """Topology file format may not preserve bead masses on reload."""


class SymmetryGeometryWarning(pyFRESEANWarning):
    """The reference structure does not match the requested symmetry."""
