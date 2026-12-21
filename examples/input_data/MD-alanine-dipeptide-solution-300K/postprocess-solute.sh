#!/usr/bin/env bash
# Post-process output/run.{tpr,trr} -> solute-only files for FRESEAN / pyfresean.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
module load gromacs

SOLUTE_GRP=1

echo "convert-tpr -> output/topol_solute.tpr"
echo "${SOLUTE_GRP}" | gmx convert-tpr -s output/run.tpr -o output/topol_solute.tpr \
  >& output/convert_tpr.log

echo "trjconv -> output/sample-NPT_solute_pbc.trr"
echo "${SOLUTE_GRP}" | gmx trjconv -s output/run.tpr -f output/run.trr \
  -o output/sample-NPT_solute_pbc.trr -pbc mol -ur compact \
  >& output/trjconv.log

echo "Done:"
ls -lah output/topol_solute.tpr output/sample-NPT_solute_pbc.trr
