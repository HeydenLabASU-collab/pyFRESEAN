#!/usr/bin/env bash
#SBATCH --job-name=pcna_symmetry_nb
#SBATCH --partition=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=36:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

# Execute examples/05_CG-pcna-symmetry-adapted.ipynb in place, with outputs.
# Activate your own environment with pyfresean, jupyter and (optionally)
# py3Dmol installed before submitting, e.g.
#   source activate <env>        # <-- supply your own
set -euo pipefail

# Under sbatch the script runs from Slurm's spool copy, so locate the examples/
# directory from the submission directory (fall back to the script's own
# location when run directly with bash).
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR/../.."
else
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
fi
[ -f 05_CG-pcna-symmetry-adapted.ipynb ] || { echo "run this from examples/input_data/MD-PCNA-CG/"; exit 1; }
echo "working in $(pwd)"

export PCNA_DATA="${PCNA_DATA:-input_data/MD-PCNA-CG}"
export PCNA_STOP="${PCNA_STOP:-all}"        # frames to use, or "all"; see the notebook for memory/time
export PCNA_THREADS="${PCNA_THREADS:-$SLURM_CPUS_PER_TASK}"
export PCNA_DT="${PCNA_DT:-0.02}"           # ps between frames in traj-cg.trr
export PCNA_REMOVE_RIGID="${PCNA_REMOVE_RIGID:-1}"   # 0 if rigid-body motion was removed already
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# the point-group library check in section 2 (optional):
# export SYMMETRY_LIBRARY_PATH=/path/to/PoGroSym
# export SYMMETRY_LIBRARY_DIR=$SYMMETRY_LIBRARY_PATH/05-PoGroSym/library

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  05_CG-pcna-symmetry-adapted.ipynb
echo "done: 05_CG-pcna-symmetry-adapted.ipynb now holds the outputs"
