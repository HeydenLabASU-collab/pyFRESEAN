# pyFRESEAN examples

Example notebooks for FRESEAN analysis with the `pyfresean` package.

| Notebook | System | What it covers |
|---|---|---|
| `01_AA-alanine-dipeptide-gas-300K.ipynb` | Alanine dipeptide, all-atom, gas, 300 K | Align, FRESEAN, total VDoS, per-mode VDoS (modes 1 & 2), py3Dmol arrows and vibration |
| `02_AA_CG-hewl-solution-300K.ipynb` | HEWL, all-atom + coarse-grained, solution, 300 K | CG mapping, FRESEAN on AA and CG, total VDoS overlay, per-mode VDoS (modes 1 & 2), protein cartoon with bead arrows; uses protein-only postprocessed TRR |
| `03_CG-hewl-fresean-parallel-benchmark.ipynb` | HEWL, CG only, solution, 300 K | CPU detection, serial vs per-phase `parallel=` settings, `benchmark=True` timings, and summary table |
| `04_CG-hewl-solution-streaming.ipynb` | HEWL, CG only, solution, 300 K | Stream raw solvated `run.tpr`/`run.trr` with MDAnalysis `Unwrap`, build in-memory CG, FRESEAN on CG (no postprocess / no AA FRESEAN) |
| `05_CG-pcna-symmetry-adapted.ipynb` | PCNA trimer, CG, solution, C₃ | Symmetry-adapted FRESEAN: `cyclic_basis` with the fitted C₃ axis reported, `FRESEAN(symmetry=...)`, ε(ω), modes by irrep (A / E), per-mode spectra, PLUMED input with the rotation-invariant \|z\| of the E pair, cross-check against the C-code matrix and the point-group backend |
| `06_propeller-symmetry-adapted.ipynb` | C₃ and C₆ propellers, 6 and 12 beads, vacuum, 300 K | Symmetry-adapted FRESEAN checked against an analytic answer: harmonic toy molecules whose normal modes and irreps are known, density of states by irrep against the analytic frequencies, exact degeneracy of the E pairs, ε(ω) of an exactly symmetric system as the sampling-noise floor; data ships with the repository, runs in seconds |

Run notebooks from the `examples/` directory so `input_data/` and `output_data/` resolve correctly.

- **Inputs:** `input_data/` — see `input_data/README.md` for trajectory files.
- **Outputs:** `output_data/` — generated files; gitignored except the README.

[`01_AA-alanine-dipeptide-gas-300K.ipynb`](01_AA-alanine-dipeptide-gas-300K.ipynb) downloads missing alanine dipeptide trajectories automatically.
[`02_AA_CG-hewl-solution-300K.ipynb`](02_AA_CG-hewl-solution-300K.ipynb) expects HEWL **protein-only** files from GROMACS MD + [`postprocess-prot.sh`](input_data/MD-HEWL-303K/postprocess-prot.sh) (see the notebook and [`input_data/README.md`](input_data/README.md)).
[`03_CG-hewl-fresean-parallel-benchmark.ipynb`](03_CG-hewl-fresean-parallel-benchmark.ipynb) expects the same HEWL protein trajectory files as notebook 02.
[`04_CG-hewl-solution-streaming.ipynb`](04_CG-hewl-solution-streaming.ipynb) expects only the raw solvated outputs from [`run-slurm.sh`](input_data/MD-HEWL-303K/run-slurm.sh) (`output/run.tpr`, `output/run.trr`); PBC unwrap is done in MDAnalysis, and FRESEAN runs on the in-memory CG universe only.
[`05_CG-pcna-symmetry-adapted.ipynb`](05_CG-pcna-symmetry-adapted.ipynb) needs a coarse-grained PCNA trajectory with velocities; [`input_data/MD-PCNA-CG/README.md`](input_data/MD-PCNA-CG/README.md) gives the equilibrated all-atom system and the scripts to generate one by IMDv3 streaming (the simulation is coarse-grained on the fly, no all-atom trajectory is written), or to use an existing one, and [`run-notebook-slurm.sh`](input_data/MD-PCNA-CG/run-notebook-slurm.sh) executes the notebook on a cluster node.
[`06_propeller-symmetry-adapted.ipynb`](06_propeller-symmetry-adapted.ipynb) runs as cloned: the two trajectories (13 and 20 MB) are in [`input_data/MD-propeller/`](input_data/MD-propeller/README.md), with the script that regenerates them with plain GROMACS. Set `PROPELLER=C6` for the six-fold system.
