# PCNA coarse-grained input for notebook 05

[`../../05_CG-pcna-symmetry-adapted.ipynb`](../../05_CG-pcna-symmetry-adapted.ipynb)
expects these files in this directory (or in the directory named by the
environment variable `PCNA_DATA`):

| File | Contents |
|------|----------|
| `ref-cg.gro` | First CG frame, **chain-major bead order** (all beads of chain A, then B, then C, same internal order per chain). `make-cg.py` writes it as the companion of `topol-cg.top` and renames `topol-cg.gro` to this name. This frame is the frame of the analysis: the C₃ axis is fitted to it and every trajectory frame is aligned onto it. |
| `traj-cg.trr` | CG trajectory **with velocities**, same bead order, frames every `DT` ps |
| `topol-cg.top` | GROMACS topology written by pyFRESEAN. The `[ atoms ]` mass column is what the notebook loads. `cg-map.npz` holds the same bead masses. |
| `cg-map.npz` | Atom-to-bead map written by `make-cg.py`. The notebook uses it to backmap CG modes onto the protein. |
| `output/topol_prot.tpr` | Protein-only all-atom topology passed to `make-cg.py`. The notebook reads the atom masses from it. |
| `output/imdgroup.gro` | First protein frame written by `grompp`, with the box. The notebook assembles the chains and uses this frame as the PLUMED and visualization reference. |

None of these are in the repository (`*.trr`, `*.tpr`, `*.top`, `*.npz`
and `*.gro` here are gitignored, as is `output/`). Ways to get them:

## Route A — stream it from the supplied system

FRESEAN needs velocities every ~0.02 ps. Written to a `.trr`, that is about
1.9 MB per frame for this 80 k atom system: 95 GB per nanosecond. This route
never writes it. The running simulation streams the protein's positions and
velocities through a local port (IMDv3), and pyFRESEAN coarse-grains every
frame as it arrives; only the bead trajectory reaches the disk (about 36 kB
per frame for PCNA, 36 GB for the default 20 ns).

`input/` holds the equilibrated all-atom system the notebook's results were
generated from: the human PCNA trimer (three chains of 258 residues) in TIP3P
water with Na⁺/Cl⁻, 79 586 atoms, amber99sb-ildn (read from the GROMACS share
directory), with velocities in `start.gro`, the production MDP `input.mdp`,
and the index groups `SOLU` (protein) and `SOLV` (water and ions).

Requirements:

- **A GROMACS build with IMDv3 streaming.** Stock releases do not have it yet;
  use the `imd-v3` branch of
  <https://gitlab.com/heydenlabasu/streaming-md/gromacs> (a normal CMake
  build). `run-slurm.sh` stops at `grompp` if the binary does not recognise
  the IMDv3 options.
- **Python with `pyfresean`, `MDAnalysis` and `imdclient`**
  (`pip install imdclient` or `mamba install -c conda-forge imdclient`).

Steps:

1. **Streaming production.** Fill in the environment block at the top of
   `run-slurm.sh` and submit it from this directory. It runs `grompp`, builds
   a protein-only topology for the client, starts `mdrun` with `-imdwait`, and
   runs `make-cg.py` against `imd://localhost:<port>` on the same node.
   `make-cg.py` maps residues to backbone and side-chain beads and writes
   `ref-cg.gro`, `traj-cg.trr`, `topol-cg.top` (chain-major order) and
   `cg-map.npz` (the atom-to-bead map, for `cg.backmap_modes`, see notebook 02).
   `input/input.mdp` streams every 10 steps (0.02 ps) for 20 ns, which gives the
   1 000 001 frames the notebook's memory and time estimates assume (about
   2 h on one A100); set `nsteps = 50000` (100 ps) for a test that is enough
   to execute the notebook.
2. **Check the log.** `make-cg.py` reports the frame count, that the beads form
   three identical chains, how many chains it moved between periodic images,
   and a closing check: the bead kinetic temperature should be close to the
   thermostat's, the largest one-frame bead move well under 1 Å, the radius of
   gyration steady over the whole run, and all chains in contact. Any
   `WARNING` there means the trajectory must not be used.

Things to know:

- **Periodic images.** GROMACS makes each chain whole (`IMD-unwrap`) but the
  three chains are separate molecules and may sit in different periodic
  images; in the supplied `start.gro` one of them does. Velocities do not
  care, but alignment, rigid-body removal and the C₃ axis need the ring in one
  piece, so `make-cg.py` runs `AssembleComplex` to move the chains into one
  image on the first frame and to correct later boundary crossings.
- **A stream can be read once.** If the job stops, the simulation starts
  again from the beginning; size `--time` from a short test run.
- **Rigid-body motion is still in the beads.** Leave `REMOVE_RIGID` on in the
  notebook (the default).
- **Frame times are not stored** in `traj-cg.trr`. The spacing is
  `IMD-nst × dt` from `input/input.mdp`; the notebook takes it as `DT`.
- **`TOPO_GMX`.** If MDAnalysis cannot read `.tpr` files written by the IMDv3
  build (unsupported tpx version), point `TOPO_GMX` at a GROMACS release; it
  is used only to write the client's protein topology.
- **An all-atom trajectory you already have** can be coarse-grained with the
  same script: `python make-cg.py --top topol_prot.tpr --traj prot.trr`.

### Without streaming (not recommended)

If no IMDv3 build of GROMACS is available, the same files can be produced the
conventional way, with any GROMACS:

```bash
STREAM=0 sbatch run-slurm.sh
```

This runs the same simulation, writes every atom's position and velocity
every 10 steps to `output/run.trr`, extracts the protein with whole molecules
(`trjconv -pbc mol`) to `output/prot.trr`, and coarse-grains that with the
same `make-cg.py`. If `output/run.tpr` and `output/run.trr` already exist,
`postprocess-prot.sh` writes the same protein-only `topol_prot.tpr` and
`prot.trr`. **The default 20 ns needs about 2.2 TB of scratch space**
(1.9 TB for `run.trr`, 0.3 TB for `prot.trr`), against 36 GB for the streamed
route. The script prints the sizes for the chosen run length and stops before
the simulation if the disk cannot hold them; delete both files once the
coarse-grained trajectory has been checked. For a test, set `nsteps = 50000`
(100 ps, about 11 GB).

## Route B — an existing CG trajectory

If you already have a CG PCNA trajectory (for example from the FRESEAN C-code
tool chain), symlink or copy it under the names above and set `DT`,
`REMOVE_RIGID` (`False`, or `PCNA_REMOVE_RIGID=0`, if rigid-body translation
and rotation were removed already) and `COPIES_BY` in the notebook's first
cell. The bead order must be chain-major or carry per-chain `segid`s.
Backmapping, PLUMED output and the protein pictures also need `cg-map.npz`,
`output/topol_prot.tpr` and `output/imdgroup.gro` from the same all-atom
system.

## Route C — build your own all-atom system (optional)

`prepare-pcna.sh` builds a solvated, neutralized trimer from PDB 1AXC into
`input-1axc/` (it keeps the PCNA chains A, C, E and drops the p21 peptides
B, D, F). It is a starting point, not a tested pipeline: minimize and
equilibrate it yourself, make sure the three chains have identical residues,
then run `INPUT_DIR=input-1axc sbatch run-slurm.sh`. The bead count will
differ from the supplied system.

## Executing the notebook unattended

`run-notebook-slurm.sh` runs the notebook with `jupyter nbconvert --execute`
on a cluster node and writes it back in place with all outputs. Memory: the
correlation matrix takes $n_\mathrm{corr} \times (3N)^2 \times 8$ bytes (16.5 GB
for PCNA at 100 bins) and the velocities plus their spectra
$2 \times 3N \times n_\mathrm{frames} \times 8$ bytes (72 GB for 1 000 000 frames,
freed after the FFT); the script asks for 192 GB. Time is dominated by the
correlation build, roughly 40 min per 50 000 frames on 8 threads and
about 13 h for 1 000 000 frames on 32; the script asks for 36 h. The notebook
trims the end of the trajectory slightly to get an FFT-friendly length: the 1 000 001 frames
of a streamed run would take about five times longer than 1 000 000. `PCNA_STOP` limits the frames
(`all` by default), `PCNA_THREADS` sets the threads (the Slurm allocation
by default), `PCNA_DT` the frame spacing, `PCNA_REMOVE_RIGID=0` turns off
rigid-body removal (for a trajectory that already has it removed).
