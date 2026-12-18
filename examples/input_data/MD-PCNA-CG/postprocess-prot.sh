#!/usr/bin/env bash
# Post-process output/run.{tpr,trr} -> protein-only files for make-cg.py.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
GMX="${GMX:-gmx}"
PROTEIN_GRP="${PROTEIN_GRP:-SOLU}"

echo "convert-tpr -> output/topol_prot.tpr"
echo "${PROTEIN_GRP}" | "$GMX" convert-tpr -s output/run.tpr -n input/index.ndx \
  -o output/topol_prot.tpr >& output/convert_tpr.log

echo "trjconv -> output/prot.trr"
echo "${PROTEIN_GRP}" | "$GMX" trjconv -s output/run.tpr -f output/run.trr \
  -n input/index.ndx -o output/prot.trr -pbc mol \
  >& output/trjconv.log

echo "Done:"
ls -lah output/topol_prot.tpr output/prot.trr
