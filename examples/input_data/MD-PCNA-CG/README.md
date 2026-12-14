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
`*.gro` here are gitignored, as is `output/`). Two ways to get them:

## Route A — generate your own from the crystal structure, by streaming

FRESEAN needs velocities every ~0.02 ps. Written to a `.trr`, that is about
2.4 MB per frame for a 100 k atom system: 120 GB per nanosecond. This route
never writes it. The running simulation streams the protein's positions and
velocities through a local port (IMDv3), and pyFRESEAN coarse-grains every
frame as it arrives; only the bead trajectory reaches the disk (about 36 kB
per frame for PCNA, 36 GB for the default 20 ns).

Requirements:

- **A GROMACS build with IMDv3 streaming.** Stock releases do not have it yet;
  use the `imd-v3` branch of
  <https://gitlab.com/heydenlabasu/streaming-md/gromacs> (a normal CMake
  build). `run-slurm.sh` stops at `grompp` if the binary does not recognise
  the IMDv3 options.
- **Python with `pyfresean`, `MDAnalysis` and `imdclient`**
  (`pip install imdclient` or `mamba install -c conda-forge imdclient`).

Steps:

1. **System.** Start from PDB 1AXC (human PCNA; `prepare-pcna.sh` keeps the
   three PCNA chains A, C, E and drops the p21 peptides B, D, F). Prepare the
   solvated, neutralized system with `prepare-pcna.sh` (pdb2gmx → editconf →
   solvate → genion; CHARMM36m or your lab's force field), then minimize and
   equilibrate. Expect ~100 k atoms. `input/start.gro` must hold velocities
   and an intact trimer (the three chains in the same periodic image).
2. **Streaming production.** Fill in the environment block at the top of
   `run-slurm.sh` and submit it from this directory. It runs `grompp`, builds
   a protein-only topology for the client, starts `mdrun` with `-imdwait`, and
   runs `make-cg.py` against `imd://localhost:<port>` on the same node.
   `make-cg.py` maps residues to backbone and side-chain beads and writes
   `ref-cg.gro`, `traj-cg.trr`, `topol-cg.mtop` (chain-major order) and
   `cg-map.npz` (the atom-to-bead map, for `cg.backmap_modes`, see notebook 02).
   `input.mdp` streams every 10 steps (0.02 ps) for 20 ns, which gives the
   1 000 001 frames the notebook's memory and time estimates assume; set
   `nsteps = 50000` (100 ps) for a test that is enough to execute the notebook.
3. **Check the log.** `make-cg.py` ends with the frame count, the beads per
   chain, and a sanity check on the first 5 000 frames: the bead kinetic
   temperature should be close to the thermostat's, and the largest one-frame
   bead move well under 1 Å. A jump of several Å means a chain crossed the
   periodic boundary separately from the others; such a trajectory cannot be
   aligned and must not be used.

Things to know:

- **A stream can be read once.** If the job stops, the simulation starts
  again from the beginning; size `--time` from a short test run.
- **Rigid-body motion is still in the beads.** Leave `REMOVE_RIGID` on in the
  notebook (the default).
- **Frame times are not stored** in `traj-cg.trr`. The spacing is
  `IMD-nst × dt` from `input.mdp`; the notebook takes it as `DT`.
- **`TOPO_GMX`.** If MDAnalysis cannot read `.tpr` files written by the IMDv3
  build (unsupported tpx version), point `TOPO_GMX` at a GROMACS release; it
  is used only to write the client's protein topology.
- **An all-atom trajectory you already have** can be coarse-grained with the
  same script: `python make-cg.py --top topol_prot.tpr --traj prot.trr`.

## Route B — an existing CG trajectory

If you already have a CG PCNA trajectory (for example from the FRESEAN C-code
tool chain), symlink or copy it under the names above and set `DT`,
`REMOVE_RIGID` (`False`, or `PCNA_REMOVE_RIGID=0`, if rigid-body translation
and rotation were removed already) and `COPIES_BY` in the notebook's first
cell. The bead order must be chain-major or carry per-chain `segid`s.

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
by default), `PCNA_DT` the frame spacing, `PCNA_REMOVE_RIGID=0` turns off
rigid-body removal (for a trajectory that already has it removed).
