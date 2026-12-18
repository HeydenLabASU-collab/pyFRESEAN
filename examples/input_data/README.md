# Input data

Trajectory and reference files for the example notebooks.

| Path | Contents |
|------|----------|
| `MD-alanine-dipeptide-300K/` | Gas-phase ala dipeptide `topol.tpr` / `traj.trr` / `min.xyz` (notebook 01; downloaded by the notebook if missing) |
| `MD-HEWL-303K/` | HEWL solution MD inputs and scripts (`run-slurm.sh`, `postprocess-prot.sh`, `1hel.pdb`, `input/`) |
| `MD-PCNA-CG/` | PCNA trimer: scripts to build a CG trajectory from PDB 1AXC (`prepare-pcna.sh`, `run-slurm.sh`, `postprocess-prot.sh`, `make-cg.py`) or to use an existing one, `input/` with the equilibrated system, and `run-notebook-slurm.sh` for notebook 05 |
| `MD-propeller/` | C₃ and C₆ propeller toy systems for notebook 06: committed 1 ns trajectories (`C3/`, `C6/`), `input/` MDP files, the generator `build_ring.py` and `run.sh` to regenerate them with plain GROMACS |

## Trajectory files

Trajectory files are not in the git repository (`*.trr` and `*.tpr` are gitignored), with one exception: the two small propeller trajectories for notebook 06. Only small reference structures (e.g. `1hel.pdb`, `min.xyz` when committed) live here.

### Alanine dipeptide (notebook 01)

Run the notebook — it downloads missing `topol.tpr` / `traj.trr` from Dropbox URLs in the first code cell.

### HEWL (notebooks 02–04)

1. Run [`MD-HEWL-303K/run-slurm.sh`](MD-HEWL-303K/run-slurm.sh) to produce `MD-HEWL-303K/output/run.tpr` and `run.trr`.
2. **Notebook 02 / 03** also need protein-only, PBC-corrected files from [`MD-HEWL-303K/postprocess-prot.sh`](MD-HEWL-303K/postprocess-prot.sh) (`topol_prot.tpr`, `sample-NPT_prot_pbc.trr`).
3. **Notebook 04 (streaming)** uses only the raw `run.tpr` / `run.trr`; MDAnalysis `Unwrap` replaces the GROMACS postprocess step, then CG is materialized in memory for FRESEAN (no AA FRESEAN pass).

### PCNA (notebook 05)

See [`MD-PCNA-CG/README.md`](MD-PCNA-CG/README.md): `ref-cg.gro`, `traj-cg.trr` and `topol-cg.top` in chain-major bead order, either generated with the scripts there or copied from an existing CG run; none of them is committed.

### Propellers (notebook 06)

`MD-propeller/C3/` and `MD-propeller/C6/` are committed (13 and 20 MB), so the notebook runs as cloned. [`MD-propeller/run.sh`](MD-propeller/run.sh) regenerates them with plain GROMACS in about a minute each; see [`MD-propeller/README.md`](MD-propeller/README.md).
