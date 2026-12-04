"""Route A, step 3: coarse-grain the protein-only PCNA trajectory with pyFRESEAN.

Writes ``ref-cg.gro`` (frame 0), ``traj-cg.trr`` (positions + velocities) and
``topol-cg.mtop`` (bead masses) in chain-major bead order, ready for
``examples/05_CG-pcna-symmetry-adapted.ipynb``.

Usage::

    python make-cg.py --top output/topol_prot.tpr --traj output/sample-NPT_prot_pbc.trr \
        [--stop N] [--step K] [--out .]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pyfresean import CoarseGrain


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--top", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--select", default="protein")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()

    cg, u_cg = CoarseGrain.cg_universe(
        (args.top, args.traj),
        select=args.select,
        start=args.start,
        stop=args.stop,
        step=args.step,
        output_cg_topology=None,
        output_cg_trajectory=str(args.out / "traj-cg.trr"),
        in_memory=False,
    )
    masses = np.asarray(cg.mapping.bead_masses, dtype=np.float64)
    u_cg.trajectory[0]
    u_cg.atoms.write(str(args.out / "ref-cg.gro"))
    # the FRESEAN .mtop layout: one molecule, one [atoms] block
    with open(args.out / "topol-cg.mtop", "w", encoding="utf-8") as fh:
        fh.write("[molecule] 1\nmolName PCNA\n")
        fh.write(f"[atoms] {masses.size}\n")
        for name, mass in zip(u_cg.atoms.names, masses):
            fh.write(f"{name} {mass:.4f} 0.0\n")
    segids = list(dict.fromkeys(u_cg.atoms.segids))
    counts = [int(np.sum(u_cg.atoms.segids == s)) for s in segids]
    print(f"CG beads: {masses.size}; per chain {dict(zip(segids, counts))}")
    print("bead order is chain-major when the segids above are contiguous")
    print(
        f"wrote {args.out / 'ref-cg.gro'}, {args.out / 'traj-cg.trr'}, {args.out / 'topol-cg.mtop'}"
    )


if __name__ == "__main__":
    main()
