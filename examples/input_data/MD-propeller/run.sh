#!/usr/bin/env bash
# Generate one propeller test system and its trajectory with plain GROMACS.
#
#   ./run.sh 3        # C3 propeller ->  C3/ref.gro  C3/topol.top  C3/traj.trr  C3/reference_modes.txt
#   ./run.sh 6        # C6 propeller ->  C6/...
#
# The systems have 6 and 12 beads, so the whole trajectory (positions and
# velocities every 20 fs for 1 ns) is 13 and 20 MB and is simply written to a
# .trr: no streaming. Takes about a minute on one core. The files this script
# writes are the ones committed in C3/ and C6/; rerun it to regenerate them
# (the trajectory is a new random realisation each time).
#
# Needs GROMACS (any recent version; set GMX if the binary is not "gmx") and
# Python with numpy.
set -euo pipefail

N="${1:-3}"
GMX="${GMX:-gmx}"
PYTHON="${PYTHON:-python3}"
case "$N" in (3|4|5|6|7|8) ;; (*) echo "usage: $0 <n>   (number of subunits, e.g. 3 or 6)"; exit 1 ;; esac
command -v "$GMX" >/dev/null || { echo "$GMX not found in PATH (set GMX)"; exit 1; }

cd "$(dirname "${BASH_SOURCE[0]}")"
HERE="$(pwd)"
OUT="$HERE/C$N"
WORK="$OUT/work"
mkdir -p "$WORK"
cd "$WORK"
MDRUN=("$GMX" mdrun -ntmpi 1 -ntomp 1 -nb cpu)   # a handful of beads: one core, no GPU

# 1. Geometry, topology, restraint file and the analytic harmonic spectrum.
#    build.log holds the checks: commutator ~ 0, exactly 6 zero modes, chirality.
"$PYTHON" "$HERE/build_ring.py" --n "$N" --out ring > build.log
cat build.log

# 2. Minimise and equilibrate (100 ps) with position restraints to the ideal geometry.
"$GMX" grompp -f "$HERE/input/em.mdp" -c ring.gro -r ring.gro -p ring.top -o em.tpr -po em_out.mdp >& em_grompp.log \
  || { tail -20 em_grompp.log; exit 1; }
"${MDRUN[@]}" -deffnm em >& em_mdrun.log || { tail -20 em_mdrun.log; exit 1; }
"$GMX" grompp -f "$HERE/input/equi.mdp" -c em.gro -r ring.gro -p ring.top -o equi.tpr -po equi_out.mdp >& equi_grompp.log \
  || { tail -20 equi_grompp.log; exit 1; }
"${MDRUN[@]}" -deffnm equi >& equi_mdrun.log || { tail -20 equi_mdrun.log; exit 1; }

# 3. Unrestrained production run; positions and velocities every 10 steps.
"$GMX" grompp -f "$HERE/input/sample.mdp" -c equi.gro -p ring.top -o sample.tpr -po sample_out.mdp >& sample_grompp.log \
  || { tail -20 sample_grompp.log; exit 1; }
"${MDRUN[@]}" -deffnm sample >& sample_mdrun.log || { tail -20 sample_mdrun.log; exit 1; }

# 4. Keep the molecule whole across the periodic boundary and collect the files.
echo 0 | "$GMX" trjconv -s sample.tpr -f sample.trr -o "$OUT/traj.trr" -pbc mol >& trjconv.log \
  || { tail -20 trjconv.log; exit 1; }
cp ring.gro "$OUT/ref.gro"                       # ideal, exactly symmetric geometry = alignment reference
cp ring.top "$OUT/topol.top"
cp posre_ring.itp "$OUT/posre_ring.itp"          # referenced by topol.top under #ifdef POSRES
cp ring_reference_modes.txt "$OUT/reference_modes.txt"

echo "wrote $OUT/{ref.gro,topol.top,posre_ring.itp,reference_modes.txt,traj.trr}"
ls -l "$OUT/traj.trr"
echo "intermediate files are in $WORK (safe to delete)"
