# Input data

Trajectory and reference files for the example notebooks.

| Path | Contents |
|------|----------|
| `MD-alanine-dipeptide-solution-300K/` | Alanine dipeptide in water MD inputs and scripts (`run-slurm.sh`, `postprocess-solute.sh`, `ala-dipeptide.pdb`, `input/`) |
| `MD-alanine-dipeptide-300K/` | Gas-phase ala dipeptide `topol.tpr` / `traj.trr` / `min.xyz` (kept for tests and older workflows) |
| `MD-HEWL-303K/` | HEWL solution MD inputs and scripts (`run-slurm.sh`, `postprocess-prot.sh`, `1hel.pdb`, `input/`) |

## Trajectory files

Trajectory files are not in the git repository (`*.trr` and `*.tpr` are gitignored). Only small reference structures (e.g. `1hel.pdb`, `ala-dipeptide.pdb`, `start.gro`) live here.

### Alanine dipeptide in solution (notebook 01)

1. Run [`MD-alanine-dipeptide-solution-300K/run-slurm.sh`](MD-alanine-dipeptide-solution-300K/run-slurm.sh) to produce `MD-alanine-dipeptide-solution-300K/output/run.tpr` and `run.trr`.
2. Notebook 01 also needs solute-only, PBC-corrected files from [`MD-alanine-dipeptide-solution-300K/postprocess-solute.sh`](MD-alanine-dipeptide-solution-300K/postprocess-solute.sh) (`topol_solute.tpr`, `sample-NPT_solute_pbc.trr`).

### HEWL (notebooks 02–04)

1. Run [`MD-HEWL-303K/run-slurm.sh`](MD-HEWL-303K/run-slurm.sh) to produce `MD-HEWL-303K/output/run.tpr` and `run.trr`.
2. **Notebook 02 / 03** also need protein-only, PBC-corrected files from [`MD-HEWL-303K/postprocess-prot.sh`](MD-HEWL-303K/postprocess-prot.sh) (`topol_prot.tpr`, `sample-NPT_prot_pbc.trr`).
3. **Notebook 04 (streaming)** uses only the raw `run.tpr` / `run.trr`; MDAnalysis `Unwrap` replaces the GROMACS postprocess step, then CG is materialized in memory for FRESEAN (no AA FRESEAN pass).
