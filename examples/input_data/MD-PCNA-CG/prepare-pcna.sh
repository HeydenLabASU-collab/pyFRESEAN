#!/usr/bin/env bash
# Optional (Route C): build your own solvated, neutralized all-atom PCNA from PDB 1AXC.
# The example ships an equilibrated system in input/; this script writes to a
# separate directory so that it cannot overwrite it. Not needed for the default route.
# Adapt the force field / water model to your lab's conventions before running.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
module load gromacs   # or activate your own GROMACS build

OUT=${OUT:-input-1axc}
mkdir -p "$OUT"
PDB=${PDB:-1axc.pdb}
if [ ! -f "$PDB" ]; then
  echo "Download the PCNA structure first, e.g.:"
  echo "  curl -o 1axc.pdb https://files.rcsb.org/download/1AXC.pdb"
  exit 1
fi

# PCNA only. 1AXC also holds three copies of a 22-residue p21 peptide (chains
# B, D, F) and crystal waters; keep the three PCNA chains (A, C, E).
PCNA_CHAINS=${PCNA_CHAINS:-ACE}
awk -v keep="$PCNA_CHAINS" '$1 == "ATOM" && index(keep, substr($0, 22, 1))' "$PDB" > "$OUT"/protein.pdb
# The symmetry analysis needs three identical chains: same residues in each.
awk '{c = substr($0, 22, 1); r = substr($0, 23, 5); if (!((c, r) in seen)) {seen[c, r] = 1; n[c]++}}
     END {for (c in n) {printf "chain %s: %d residues\n", c, n[c]; if (first == "") first = n[c]; if (n[c] != first) bad = 1}
          if (bad) {print "The chains have different residue counts (missing residues in the crystal)."
                    print "Model the missing residues or trim all chains to the common set first."; exit 1}}' "$OUT"/protein.pdb

cd "$OUT"
# 1. topology (interactive force-field choice; pass -ff/-water to script it)
gmx pdb2gmx -f protein.pdb -o protein.gro -p topol.top -i posre.itp -ignh \
  ${FF:+-ff $FF} ${WATER:+-water $WATER}
# 2. box, solvent, ions
gmx editconf -f protein.gro -o box.gro -c -d 1.2 -bt dodecahedron
gmx solvate -cp box.gro -o solv.gro -p topol.top
gmx grompp -f ../input/ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1
echo SOL | gmx genion -s ions.tpr -o start.gro -p topol.top -neutral -conc 0.15
# 3. index groups SOLU (protein) / SOLV (everything else) used by input/input.mdp
gmx select -s start.gro -on index.ndx \
  -select '"SOLU" group Protein' '"SOLV" not group Protein'
echo "Prepared $OUT/start.gro, $OUT/topol.top, $OUT/index.ndx."
echo "Minimize and equilibrate (em/NVT/NPT) first; input/input.mdp assumes an equilibrated"
echo "start.gro with velocities. Then: INPUT_DIR=$OUT sbatch run-slurm.sh"
