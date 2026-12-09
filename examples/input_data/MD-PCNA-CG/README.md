# PCNA coarse-grained input for notebook 05

[`../../05_CG-pcna-symmetry-adapted.ipynb`](../../05_CG-pcna-symmetry-adapted.ipynb)
expects three files in this directory (or in the directory named by the
environment variable `PCNA_DATA`):

| File | Contents |
|------|----------|
| `ref-cg.gro` | CG reference structure, **chain-major bead order** (all beads of chain A, then B, then C, same internal order per chain). This frame is the frame of the analysis: the C₃ axis is fitted to it and every trajectory frame is aligned onto it. |
| `traj-cg.trr` | CG trajectory **with velocities**, same bead order, frames every `DT` ps |
| `topol-cg.mtop` | bead masses (FRESEAN `.mtop`); a `.npy` array or a `.tpr` with masses also works (set `MASSES` in the notebook) |

Optional, for the cross-check in section 8:

| File | Contents |
|------|----------|
| `matrix_cg.mmat` | FRESEAN C-code correlation matrix of the same CG trajectory |
| `pointgroup/basis.npz` | `basis.npz` written by the point-group backend's run script for the same system |

None of these are in the repository (`*.trr`, `*.tpr`, `*.mmat`, `*.npz` and
`*.gro` here are gitignored). Two ways to get them:

## Route A — generate your own from the crystal structure

1. **All-atom MD.** Start from PDB 1AXC (human PCNA, three chains). Prepare the
   solvated, neutralized system with `prepare-pcna.sh` (pdb2gmx → editconf →
   solvate → genion; CHARMM36m or your lab's force field), then run
   `run-slurm.sh` (`input.mdp` is the HEWL production input from
   `../MD-HEWL-303K/input/` with velocities written every 10 steps). Expect
   ~100 k atoms; a few hundred ns gives usable statistics for $\varepsilon$, a
   100 ps test run is enough to execute the notebook.
2. **Protein-only trajectory.** `postprocess-prot.sh` makes the protein whole
   across periodic boundaries and extracts it (`topol_prot.tpr`,
   `sample-NPT_prot_pbc.trr`).
3. **Coarse-grain with pyFRESEAN.** `make-cg.py` maps residues to backbone and
   side-chain beads with `CoarseGrain.cg_universe`, writes `ref-cg.gro`,
   `traj-cg.trr` and `topol-cg.mtop` in chain-major order, and prints the
   bead count per chain. With this route the CG map is also available for
   backmapping the symmetry-adapted modes to atoms (`cg.backmap_modes`), see
   notebook 02.

## Route B — an existing CG trajectory

If you already have a CG PCNA trajectory (for example from the FRESEAN C-code
tool chain), symlink or copy it under the names above and set `DT`,
`REMOVE_RIGID` (`True` unless rigid-body translation and rotation were removed
already) and `COPIES_BY` in the notebook's first cell. The bead order must be
chain-major or carry per-chain `segid`s.

## Executing the notebook unattended

`run-notebook-slurm.sh` runs the notebook with `jupyter nbconvert --execute`
on a cluster node and writes it back in place with all outputs. Memory: the
correlation matrix takes $n_\mathrm{corr} \times (3N)^2 \times 8$ bytes (16.5 GB
for PCNA at 100 bins) and the velocities plus their spectra
$2 \times 3N \times n_\mathrm{frames} \times 8$ bytes (72 GB for 1 000 000 frames,
freed after the FFT); the script asks for 192 GB. Time is dominated by the
correlation build, roughly 40 min per 50 000 frames on 8 threads and
~4–5 h for the full trajectory on 32. `PCNA_STOP` limits the frames
(`all` by default), `PCNA_THREADS` sets the threads (the Slurm allocation
by default), `PCNA_DT` the frame spacing, `PCNA_REMOVE_RIGID=1` turns on
rigid-body removal.
