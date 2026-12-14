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

Beads come out in the order of the topology, i.e. chain-major when the chains
are consecutive molecules.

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

from pyfresean import CoarseGrain
from pyfresean.exceptions import TopologyFormatWarning

KB = 0.0083144626  # kJ/mol/K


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


def sanity_check(u_cg, masses, n_check):
    """Cheap checks on the first ``n_check`` coarse-grained frames."""
    kinetic, rg, jump, prev = [], [], 0.0, None
    for ts in u_cg.trajectory[:n_check]:
        x = ts.positions.astype(np.float64)
        com = np.average(x, axis=0, weights=masses)
        rg.append(np.sqrt(np.average(((x - com) ** 2).sum(axis=1), weights=masses)))
        if prev is not None:
            jump = max(jump, float(np.abs(x - prev).max()))
        prev = x
        v = ts.velocities.astype(np.float64)  # A/ps
        kinetic.append(0.5 * (masses[:, None] * v**2).sum() * 0.01)  # kJ/mol
    t_kin = 2.0 * np.mean(kinetic) / (3 * masses.size * KB)
    rg = np.asarray(rg)
    print(f"check ({len(rg)} frames): bead kinetic T = {t_kin:.1f} K; "
          f"radius of gyration {rg.min():.2f}-{rg.max():.2f} A; "
          f"largest one-frame bead move {jump:.2f} A")
    if jump > 3.0:
        print("WARNING: a bead moved by more than 3 A in one frame. A chain was "
              "probably shifted by a box vector, so the trimer is not being kept "
              "together across the periodic boundary. Do not use this trajectory.")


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

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        # the .gro reference carries no masses; they go to topol-cg.mtop below
        warnings.simplefilter("ignore", TopologyFormatWarning)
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
    # chain of every bead, from the source topology (the .gro reference has none)
    bead_segids = [str(s) for s in cg.mapping.segids]
    chains = list(dict.fromkeys(bead_segids))
    counts = {c: bead_segids.count(c) for c in chains}
    runs = 1 + sum(a != b for a, b in zip(bead_segids, bead_segids[1:]))
    print(f"beads per chain: {counts}")
    if runs != len(chains):
        print("WARNING: beads are not chain-major (a chain's beads are not contiguous); "
              "set COPIES_BY in the notebook accordingly.")
    elif len(set(counts.values())) > 1:
        print("WARNING: chains have different bead counts; the notebook needs identical chains.")
    if args.check_frames > 0:
        sanity_check(u_cg, masses, args.check_frames)
    print(f"wrote {ref_gro}, {traj_trr}, {args.out / 'topol-cg.mtop'}, {args.out / 'cg-map.npz'}")
    print("note: frame times are not stored in traj-cg.trr; the frame spacing is "
          "IMD-nst x dt (set DT in the notebook accordingly)")

    if args.expect_frames is not None and abs(n_frames - args.expect_frames) > 1:
        sys.exit(f"received {n_frames} frames, expected {args.expect_frames}: "
                 "the stream ended early")


if __name__ == "__main__":
    main()
