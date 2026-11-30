"""C_n toy assemblies and explicit D(g) matrices for the symmetry tests.

``D(g) = T(g) ⊗ R(g)`` is built here independently of the basis
construction so the tests have an oracle: a matrix averaged with these
``D(g)`` must block-diagonalize exactly in the basis under test.
"""

from __future__ import annotations

import numpy as np

from pyfresean.symmetry.cyclic import rotation_matrix
from pyfresean.tests.utils import make_Universe


def cyclic_assembly(
    n: int, m: int, axis: np.ndarray, seed: int = 0, n_frames: int = 1
):
    """Universe of ``n`` copies of ``m`` random beads related by ``C_n``.

    Copy ``p`` occupies atoms ``p*m … (p+1)*m-1`` and is copy ``0``
    rotated by ``2πp/n`` about ``axis`` (through the origin). Returns
    ``(universe, copies, positions)``.
    """
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x0 = rng.normal(size=(m, 3)) * 5.0
    pos = np.concatenate(
        [x0 @ rotation_matrix(axis, 2.0 * np.pi * p / n).T for p in range(n)]
    )
    u = make_Universe(
        extras=("masses", "names", "resnames", "resids"),
        size=(n * m, 1, 1),
        n_frames=n_frames,
        velocities=True,
    )
    u.atoms.masses = np.ones(n * m)
    u.atoms.names = ["CA"] * (n * m)
    u.residues.resnames = ["BEA"]
    u.residues.resids = [1]
    for ts in u.trajectory:
        ts.positions = pos
    u.trajectory.rewind()
    copies = [u.atoms[p * m : (p + 1) * m] for p in range(n)]
    return u, copies, pos


def representation(n: int, m: int, axis: np.ndarray, p: int) -> np.ndarray:
    """``D(C_n^p)`` on ``3nm`` DOFs in the layout of :func:`cyclic_assembly`."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    r = rotation_matrix(axis, 2.0 * np.pi * p / n)
    d = np.zeros((3 * n * m, 3 * n * m))
    for src_copy in range(n):
        dst_copy = (src_copy + p) % n
        for u in range(m):
            src = 3 * (src_copy * m + u)
            dst = 3 * (dst_copy * m + u)
            d[dst : dst + 3, src : src + 3] = r
    return d


def group_averaged_matrix(n: int, m: int, axis: np.ndarray, seed: int = 1):
    """A random SPD ``3nm`` matrix and its explicit group average."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3 * n * m, 3 * n * m))
    a = a @ a.T
    avg = (
        sum(
            representation(n, m, axis, p) @ a @ representation(n, m, axis, p).T
            for p in range(n)
        )
        / n
    )
    return a, avg
