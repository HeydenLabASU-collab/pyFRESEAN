"""Keep the molecules of a complex together in one periodic image."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from MDAnalysis.lib.mdamath import triclinic_vectors
from MDAnalysis.transformations.base import TransformationBase
from scipy.spatial import cKDTree

from pyfresean.exceptions import pyFRESEANWarning

if TYPE_CHECKING:
    from MDAnalysis.core.groups import AtomGroup


class AssembleComplexWarning(pyFRESEANWarning):
    """A copy of the complex touches no other copy in any periodic image."""


class AssembleComplex(TransformationBase):
    """Keep the copies of a complex together in one periodic image.

    ``Unwrap`` (and GROMACS ``-pbc mol``) makes every molecule whole, but
    each copy of a multimer is its own molecule, so copies can sit in
    different periodic images: from the first frame on if the starting
    structure was written that way, or later when one copy crosses the
    box boundary. Velocities are unaffected, but the positions then do
    not describe one complex, and alignment, rigid-body removal and a
    symmetry axis all depend on them.

    The copies are the ``n_copies`` equal, consecutive blocks of
    ``atomgroup``. On the first frame every copy is moved to the
    periodic image in which it has the most contacts with the copies
    already placed; afterwards a copy whose centre jumps by a box
    vector between frames is moved back.

    This transformation is history-dependent, so ``parallelizable`` is
    ``False``.
    """

    def __init__(
        self,
        atomgroup: AtomGroup,
        n_copies: int,
        contact_cutoff: float = 8.0,
        max_threads: int = 1,
        parallelizable: bool = False,
    ):
        super().__init__(max_threads=max_threads, parallelizable=parallelizable)
        size, extra = divmod(atomgroup.n_atoms, n_copies)
        if extra:
            raise ValueError(
                f"{atomgroup.n_atoms} atoms do not split into {n_copies} equal copies"
            )
        if n_copies < 1:
            raise ValueError(f"n_copies must be at least 1, got {n_copies}")
        self.atomgroup = atomgroup
        self.n_copies = n_copies
        self.blocks = [slice(k * size, (k + 1) * size) for k in range(n_copies)]
        self.cutoff = contact_cutoff
        self.shift = None
        self.previous = None
        self.moved_at_start = 0
        self.jumps = 0
        self._done = None

    def _initial_shift(self, x, box):
        offsets = np.array(
            [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        )
        shift = np.zeros((len(self.blocks), 3))
        placed, waiting = [0], list(range(1, len(self.blocks)))
        while waiting:
            tree = cKDTree(
                np.concatenate(
                    [x[self.blocks[k]] - shift[k] @ box for k in placed]
                )
            )
            best = None
            for k in waiting:
                copy = x[self.blocks[k]][::4]
                for off in offsets:
                    moved = copy - off @ box
                    contacts = sum(
                        len(hit) for hit in tree.query_ball_point(moved, self.cutoff)
                    )
                    nearest = tree.query(moved, k=1)[0].min()
                    score = (contacts, -nearest)
                    if best is None or score > best[0]:
                        best = (score, k, off)
            (contacts, _), k, off = best
            if contacts == 0:
                warnings.warn(
                    f"AssembleComplex: copy {k + 1} touches no other copy "
                    "in any periodic image; is this one complex?",
                    AssembleComplexWarning,
                    stacklevel=3,
                )
            shift[k] = off
            placed.append(k)
            waiting.remove(k)
        return shift

    def _transform(self, ts):
        if ts.dimensions is None:
            raise ValueError(
                "AssembleComplex needs box dimensions "
                "(for a stream, set IMD-box = Yes)"
            )
        box = triclinic_vectors(ts.dimensions).astype(np.float64)
        firsts = [block.start for block in self.blocks]
        if (
            self._done is not None
            and self._done[0] == ts.frame
            and np.array_equal(self.atomgroup.positions[firsts], self._done[1])
        ):
            return ts
        if self._done is not None and ts.frame < self._done[0]:
            self.shift = self.previous = None
        x = self.atomgroup.positions.astype(np.float64)
        if self.shift is None:
            self.shift = self._initial_shift(x, box)
            if self._done is None:
                self.moved_at_start = int(np.any(self.shift != 0, axis=1).sum())
        for k, block in enumerate(self.blocks):
            x[block] -= self.shift[k] @ box
        centres = np.array([x[block].mean(axis=0) for block in self.blocks])
        if self.previous is not None:
            jump = np.rint((centres - self.previous) @ np.linalg.inv(box))
            for k in np.flatnonzero(np.any(jump != 0, axis=1)):
                x[self.blocks[k]] -= jump[k] @ box
                centres[k] -= jump[k] @ box
                self.shift[k] += jump[k]
                self.jumps += 1
        self.previous = centres
        self.atomgroup.positions = x.astype(np.float32)
        self._done = (ts.frame, self.atomgroup.positions[firsts].copy())
        return ts
