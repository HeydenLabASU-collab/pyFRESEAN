"""Deterministic inputs shared by the symmetry regression references.

Used by ``devtools/scripts/generate_symmetry_ref.py`` (writes the
references) and ``test_symmetry_regression.py`` (checks them). Changing
anything here invalidates the stored references.
"""

from __future__ import annotations

import numpy as np

from pyfresean.tests.symmetry.toys import cyclic_assembly

AXIS = np.array([0.3, -0.2, 1.0])
C3_N, C3_M, C3_FRAMES, C3_NCORR = 3, 4, 96, 8
C3_SEED_GEOMETRY, C3_SEED_VELOCITY = 2024, 2025
TOP_K = 3
D3_SEED_GEOMETRY, D3_SEED_MATRIX = 31, 32


def c3_universe():
    """The synthetic ``C_3`` trajectory used by the trajectory reference."""
    u, copies, pos = cyclic_assembly(
        C3_N, C3_M, AXIS, seed=C3_SEED_GEOMETRY, n_frames=C3_FRAMES
    )
    rng = np.random.default_rng(C3_SEED_VELOCITY)
    n_atoms = C3_N * C3_M
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_atoms, 3))
    for i, ts in enumerate(u.trajectory):
        ts.velocities = (
            rng.normal(size=(n_atoms, 3)) + np.cos(0.25 * i + phases)
        ).astype(np.float32)
    u.trajectory.rewind()
    return u, copies, pos


def top_projectors(modes, bin_index: int, k: int) -> dict[str, np.ndarray]:
    """Projector onto the top-``k`` eigenvalues of each irrep at one bin.

    All degenerate partners of one eigenvalue are included, so the subspace
    does not depend on the arbitrary phase/rotation LAPACK picks inside a
    degenerate pair.
    """
    out = {}
    for label in np.unique(modes.irreps[bin_index]):
        rows = np.flatnonzero(
            (modes.irreps[bin_index] == label)
            & (modes.irrep_rank[bin_index] < k)
        )
        v = modes.eigenvectors[bin_index][rows]
        out[str(label)] = v.T @ v
    return out
