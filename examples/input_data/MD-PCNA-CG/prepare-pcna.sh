#!/usr/bin/env bash
# Route A, step 1: solvated, neutralized all-atom PCNA from PDB 1AXC.
# Adapt the force field / water model to your lab's conventions before running.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
module load gromacs   # or activate your own GROMACS build

mkdir -p input
PDB=${PDB:-1axc.pdb}
if [ ! -f "$PDB" ]; then
  echo "Download the PCNA structure first, e.g.:"
  echo "  curl -o 1axc.pdb https://files.rcsb.org/download/1AXC.pdb"
  exit 1
fi

# protein only, no DNA/ligands/waters from the crystal
grep -E '^ATOM' "$PDB" > input/protein.pdb

cd input
# 1. topology (interactive force-field choice; pass -ff/-water to script it)
gmx pdb2gmx -f protein.pdb -o protein.gro -p topol.top -i posre.itp -ignh \
  ${FF:+-ff $FF} ${WATER:+-water $WATER}
# 2. box, solvent, ions
gmx editconf -f protein.gro -o box.gro -c -d 1.2 -bt dodecahedron
gmx solvate -cp box.gro -o solv.gro -p topol.top
gmx grompp -f ../ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1
echo SOL | gmx genion -s ions.tpr -o start.gro -p topol.top -neutral -conc 0.15
# 3. index groups SOLU (protein) / SOLV (everything else) used by input.mdp
gmx select -s start.gro -on index.ndx \
  -select '"SOLU" group Protein' '"SOLV" not group Protein'
echo "Prepared input/start.gro, input/topol.top, input/index.ndx."
echo "Minimize and equilibrate (em/NVT/NPT) before run-slurm.sh; the production"
echo "input.mdp assumes an equilibrated start.gro with velocities."
