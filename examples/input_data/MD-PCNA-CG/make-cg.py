"""Coarse-grain all-atom PCNA into the three files notebook 05 reads.

The all-atom frames normally come from a *running* simulation through IMDv3
streaming (``--traj imd://host:port``), so no all-atom trajectory is ever
written to disk; ``run-slurm.sh`` starts the simulation and this script
together. A protein-only trajectory file works too (``--traj file.trr``).

Writes, in ``--out``:

* ``ref-cg.gro``     first coarse-grained frame (the reference structure)
* ``traj-cg.trr``    coarse-grained positions and velocities, one frame per
                     streamed frame
* ``topol-cg.mtop``  bead masses in the FRESEAN ``.mtop`` layout
* ``cg-map.npz``     the atom-to-bead map (for back-mapping modes to atoms)

The chains are kept together in one periodic image while streaming (see
``AssembleChains``): the simulation engine makes each chain whole but treats
the chains as separate molecules.

Beads come out in the order of the topology, i.e. chain-major when the chains
are consecutive molecules; the script checks that they form ``--chains``
identical blocks.

Usage::

    python make-cg.py --top output/topol_prot.tpr --traj imd://localhost:8888 \
        [--expect-frames N] [--out .]

``--top`` must hold exactly the streamed atoms (the ``IMD-group``), in the
same order. A stream can be read only once: if this script stops, the
simulation has to be started again.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.memory import MemoryReader
from MDAnalysis.lib.mdamath import triclinic_vectors
from scipy.spatial import cKDTree

from pyfresean import CoarseGrain
from pyfresean.exceptions import MissingBeadMassWarning, TopologyFormatWarning

KB = 0.0083144626  # kJ/mol/K


class AssembleChains:
    """Keep the chains of a complex together in one periodic image.

    ``IMD-unwrap`` makes every molecule whole, but each chain is its own
    molecule, so chains can sit in different periodic images: from the first
    frame on if the starting structure was written that way, or later when
    one chain crosses the box boundary. Velocities are unaffected, but the
    positions then do not describe a rigid complex, and alignment, rigid-body
    removal and the symmetry axis all depend on them.

    The chains are the ``n_chains`` equal, consecutive blocks of ``atoms``.
    On the first frame every chain is moved to the periodic image in which it
    has the most contacts with the chains already placed; afterwards a chain
    whose centre jumps by a box vector between frames is moved back.
    """

    def __init__(self, atoms, n_chains, contact_cutoff=8.0):
        size, extra = divmod(atoms.n_atoms, n_chains)
        if extra:
            raise ValueError(f"{atoms.n_atoms} atoms do not split into {n_chains} equal chains")
        self.atoms = atoms
        self.blocks = [slice(k * size, (k + 1) * size) for k in range(n_chains)]
        self.cutoff = contact_cutoff
        self.shift = None      # integer box-vector offsets per chain
        self.previous = None   # chain centres of the previous frame
        self.moved_at_start = 0
        self.jumps = 0
        self._done = None      # (frame, first atom of every chain) of the last output

    def _initial_shift(self, x, box):
        offsets = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
        shift = np.zeros((len(self.blocks), 3))
        placed, waiting = [0], list(range(1, len(self.blocks)))
        while waiting:
            tree = cKDTree(np.concatenate([x[self.blocks[k]] - shift[k] @ box for k in placed]))
            best = None
            for k in waiting:
                chain = x[self.blocks[k]][::4]          # a quarter of the atoms is plenty
                for off in offsets:
                    moved = chain - off @ box
                    contacts = sum(len(hit) for hit in tree.query_ball_point(moved, self.cutoff))
                    nearest = tree.query(moved, k=1)[0].min()
                    score = (contacts, -nearest)
                    if best is None or score > best[0]:
                        best = (score, k, off)
            (contacts, _), k, off = best
            if contacts == 0:
                print(f"WARNING: chain {k + 1} touches no other chain in any periodic image; "
                      "is this one complex?")
            shift[k] = off
            placed.append(k)
            waiting.remove(k)
        return shift

    def __call__(self, ts):
        if ts.dimensions is None:
            raise ValueError("no box in the source (for a stream, set IMD-box = Yes)")
        box = triclinic_vectors(ts.dimensions).astype(np.float64)   # rows are the box vectors
        firsts = [block.start for block in self.blocks]
        if (self._done is not None and self._done[0] == ts.frame
                and np.array_equal(self.atoms.positions[firsts], self._done[1])):
            return ts          # a reader may hand over the same, already assembled frame twice
        if self._done is not None and ts.frame < self._done[0]:
            self.shift = self.previous = None   # a file reader rewound: start over
        x = self.atoms.positions.astype(np.float64)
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
        self.atoms.positions = x.astype(np.float32)
        self._done = (ts.frame, self.atoms.positions[firsts].copy())
        return ts


def build_cg(atoms, top, select, method, out):
    """Return a CoarseGrain bound to ``atoms`` without touching their trajectory.

    The bead map depends only on the topology, but ``CoarseGrain`` jumps to
    frame 0 while it builds the map, and a stream cannot be indexed. So the
    map is built on a one-frame stand-in with the same atoms, saved, and
    attached to ``atoms`` with ``from_cg_map``.
    """
    stand_in = mda.Universe(str(top))
    stand_in.load_new(
        np.zeros((1, stand_in.atoms.n_atoms, 3), dtype=np.float32),
        format=MemoryReader,
    )
    ref_atoms = stand_in.select_atoms(select)
    if ref_atoms.n_atoms != atoms.n_atoms:
        raise ValueError("stand-in and trajectory selections differ in size")
    map_path = out / "cg-map.npz"
    CoarseGrain.from_atomgroup(ref_atoms, method=method).save_mapping(map_path)
    return CoarseGrain.from_cg_map(atoms, map_path)


def sanity_check(u_cg, masses, n_check, n_chains):
    """Cheap checks on the coarse-grained trajectory just written."""

    def gyration(x):
        com = np.average(x, axis=0, weights=masses)
        return np.sqrt(np.average(((x - com) ** 2).sum(axis=1), weights=masses))

    # consecutive frames at the start: temperature and frame-to-frame continuity
    kinetic, jump, prev = [], 0.0, None
    for ts in u_cg.trajectory[:n_check]:
        x = ts.positions.astype(np.float64)
        if prev is not None:
            jump = max(jump, float(np.abs(x - prev).max()))
        prev = x
        v = ts.velocities.astype(np.float64)  # A/ps
        kinetic.append(0.5 * (masses[:, None] * v**2).sum() * 0.01)  # kJ/mol
    t_kin = 2.0 * np.mean(kinetic) / (3 * masses.size * KB)

    # frames spread over the whole trajectory: does the complex stay in one piece?
    n_frames = len(u_cg.trajectory)
    picks = np.unique(np.linspace(0, n_frames - 1, min(n_frames, 200)).astype(int))
    rg = np.array([gyration(u_cg.trajectory[i].positions.astype(np.float64)) for i in picks])

    print(f"check: bead kinetic T = {t_kin:.1f} K ({len(kinetic)} frames); "
          f"largest one-frame bead move {jump:.2f} A; "
          f"radius of gyration {rg.min():.2f}-{rg.max():.2f} A over the whole run")
    bad = False
    if jump > 3.0:
        bad = True
        print("WARNING: a bead moved by more than 3 A in one frame: a chain was shifted "
              "by a box vector.")
    if rg.max() > 1.15 * rg.min():
        bad = True
        print("WARNING: the radius of gyration changes by more than 15 %: the complex "
              "does not stay in one piece.")
    if n_chains > 1:
        x = u_cg.trajectory[0].positions.astype(np.float64)
        size = masses.size // n_chains
        for k in range(n_chains):
            mine = np.zeros(masses.size, dtype=bool)
            mine[k * size:(k + 1) * size] = True
            nearest = cKDTree(x[~mine]).query(x[mine], k=1)[0].min()
            if nearest > 10.0:
                bad = True
                print(f"WARNING: chain {k + 1} is {nearest:.0f} A from every other chain in the "
                      "reference frame: the chains are not in one periodic image.")
        if not bad:
            print(f"check: all {n_chains} chains are in contact in the reference frame")
    if bad:
        print("Do not use this trajectory: alignment, rigid-body removal and the symmetry "
              "axis all need an intact complex.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--top", required=True,
                    help="topology of exactly the atoms in --traj (protein-only .tpr)")
    ap.add_argument("--traj", required=True,
                    help="imd://host:port for a running simulation, or a trajectory file")
    ap.add_argument("--select", default="all",
                    help="atoms to coarse-grain (default: everything in --top)")
    ap.add_argument("--method", default="backbone-sidechain")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--no-assemble", action="store_true",
                    help="do not move chains into one periodic image (see AssembleChains)")
    ap.add_argument("--chains", type=int, default=3,
                    help="number of identical chains; the beads must split into this many "
                         "consecutive blocks with the same residue and bead sequence")
    ap.add_argument("--expect-frames", type=int, default=None,
                    help="fail if the number of frames written differs by more than one")
    ap.add_argument("--chunk", type=int, default=512, help="frames mapped together")
    ap.add_argument("--workers", type=int, default=1, help="bead-mapping processes")
    ap.add_argument("--buffer-mb", type=int, default=512,
                    help="stream receive buffer; when full the simulation waits")
    ap.add_argument("--check-frames", type=int, default=5000,
                    help="frames used for the closing sanity check (0 = skip)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    ref_gro = args.out / "ref-cg.gro"
    traj_trr = args.out / "traj-cg.trr"
    if traj_trr.exists():
        sys.exit(f"{traj_trr} already exists; move it aside before writing a new one.")

    streaming = args.traj.startswith("imd://")
    kwargs = {"buffer_size": args.buffer_mb * 1024 * 1024} if streaming else {}
    u = mda.Universe(args.top, args.traj, **kwargs)
    atoms = u.select_atoms(args.select)
    print(f"source: {args.traj}  atoms: {atoms.n_atoms} in {atoms.n_residues} residues",
          flush=True)
    if atoms.n_atoms == 0:
        sys.exit(f"selection {args.select!r} matched no atoms")
    if not u.trajectory.ts.has_velocities:
        sys.exit("the source has no velocities (for a stream, set IMD-vels = Yes)")

    cg = build_cg(atoms, args.top, args.select, args.method, args.out)
    masses = np.asarray(cg.mapping.bead_masses, dtype=np.float64)
    print(f"beads: {masses.size}", flush=True)

    # The notebook takes the beads as --chains consecutive, identical blocks
    # (chain-major order). A protein-only .tpr from convert-tpr holds the whole
    # protein as one molecule, so chain labels cannot be relied on; compare the
    # residue and bead sequence of the blocks instead.
    labels = [f"{r}:{b}" for r, b in zip(cg.mapping.resnames, cg.mapping.bead_names)]
    block, extra = divmod(len(labels), args.chains)
    identical = extra == 0 and all(
        labels[i * block:(i + 1) * block] == labels[:block] for i in range(args.chains)
    )
    if identical:
        print(f"chains: {args.chains} x {block} beads, identical residue and bead "
              "sequence (chain-major)")
    else:
        print(f"WARNING: the {len(labels)} beads are not {args.chains} identical consecutive "
              "blocks. The notebook needs identical chains in chain-major order; check "
              "the topology and --chains.")
    sys.stdout.flush()

    # identical chains have equal atom counts, so the same blocks define them at atom level
    assemble = None
    if args.chains > 1 and identical and not args.no_assemble:
        assemble = AssembleChains(atoms, args.chains)
        u.trajectory.add_transformations(assemble)


    t0 = time.perf_counter()
    with warnings.catch_warnings():
        # the .gro reference carries no masses; they go to topol-cg.mtop below
        warnings.simplefilter("ignore", TopologyFormatWarning)
        warnings.simplefilter("ignore", MissingBeadMassWarning)
        u_cg = cg.build_universe(
            start=args.start,
            stop=args.stop,
            step=args.step,
            output_cg_topology=str(ref_gro),
            output_cg_trajectory=str(traj_trr),
            in_memory=False,
            parallel={"frame_mapping": {"n_workers": args.workers, "chunk": args.chunk}},
        )
    wall = time.perf_counter() - t0
    n_frames = len(u_cg.trajectory)
    if n_frames == 0:
        sys.exit("no frames were received")

    # the FRESEAN .mtop layout: one molecule, one [atoms] block
    with open(args.out / "topol-cg.mtop", "w", encoding="utf-8") as fh:
        fh.write("[molecule] 1\nmolName PCNA\n")
        fh.write(f"[atoms] {masses.size}\n")
        for name, mass in zip(u_cg.atoms.names, masses):
            fh.write(f"{name} {mass:.4f} 0.0\n")

    print(f"frames: {n_frames} in {wall:.0f} s ({n_frames / wall:.1f} frames/s); "
          f"{traj_trr.name} is {traj_trr.stat().st_size / 1e9:.2f} GB")
    if assemble is not None:
        print(f"periodic images: {assemble.moved_at_start} of {args.chains} chains moved to join "
              f"the others at the first frame; boundary crossings corrected later: {assemble.jumps}")
    if args.check_frames > 0:
        sanity_check(u_cg, masses, args.check_frames, args.chains if identical else 1)
    print(f"wrote {ref_gro}, {traj_trr}, {args.out / 'topol-cg.mtop'}, {args.out / 'cg-map.npz'}")
    print("note: frame times are not stored in traj-cg.trr; the frame spacing is "
          "IMD-nst x dt (set DT in the notebook accordingly)")

    if args.expect_frames is not None and abs(n_frames - args.expect_frames) > 1:
        sys.exit(f"received {n_frames} frames, expected {args.expect_frames}: "
                 "the stream ended early")


if __name__ == "__main__":
    main()
