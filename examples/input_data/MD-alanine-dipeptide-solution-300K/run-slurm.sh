#!/usr/bin/env bash
#SBATCH --job-name=ala_sol_300K_0.1ns
#SBATCH --partition=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

# Alanine dipeptide in water, 300 K — 0.1 ns NPT production (TRR with velocities)

set -euo pipefail

mkdir -p output

module load gromacs

if ! command -v gmx &>/dev/null; then
  echo "gmx not found in PATH."
  exit 1
fi

NTOMP="${NTOMP:-8}"

echo "[$(date -Iseconds)] Job on $(hostname), gmx=$(command -v gmx)"
gmx --version | head -3

echo "grompp..."
gmx grompp -f input/input.mdp \
  -c input/start.gro \
  -p input/topol.top \
  -n input/index.ndx \
  -o output/run.tpr \
  -maxwarn 1 >& output/grompp.log

echo "mdrun (0.1 ns)..."
gmx mdrun -deffnm output/run -v \
  -ntmpi 1 -ntomp "${NTOMP}" \
  >& output/mdrun.log

echo "[$(date -Iseconds)] Done. Trajectory: output/run.trr"
