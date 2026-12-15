#!/usr/bin/env bash
#SBATCH --job-name=pcna_303K_imd
#SBATCH --partition=public
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

# All-atom PCNA production with IMDv3 streaming, coarse-grained on the fly.
#
# One job runs two processes on one node: gmx mdrun streams the protein every
# IMD-nst steps through a local port, and make-cg.py receives the frames, maps
# them to beads with pyFRESEAN, and writes ref-cg.gro, traj-cg.trr and
# topol-cg.mtop here. No all-atom trajectory is written.
#
# Ref: https://github.com/amruthesht/imd-workshop-2025/tree/main/workshop/sample_simulation/GROMACS/input

set -uo pipefail

# ---------------------------------------------------------------------------
# Supply your own environment here:
#   1. a GROMACS build with IMDv3 streaming (see README.md), e.g.
#        module load <compiler> <cuda>
#        source /path/to/gromacs-imdv3/bin/GMXRC
#   2. Python with pyfresean, MDAnalysis and imdclient, e.g.
#        source activate <env>
# ---------------------------------------------------------------------------
GMX="${GMX:-gmx}"            # the IMDv3-enabled binary (gmx, gmx_mpi, gmx_imd, ...)
PYTHON="${PYTHON:-python}"   # give the full path if activation is unreliable in batch jobs
# Optional: a GROMACS release used only to write the client's topology, if
# MDAnalysis cannot read .tpr files from the IMDv3 build (unsupported tpx version).
TOPO_GMX="${TOPO_GMX:-$GMX}"
IMD_GROUP="${IMD_GROUP:-SOLU}"
N_CHAINS="${N_CHAINS:-3}"      # identical chains in the streamed group
INPUT_DIR="${INPUT_DIR:-input}"   # start.gro, topol.top, index.ndx
NTOMP="${NTOMP:-$(( ${SLURM_CPUS_PER_TASK:-12} - 2 ))}"   # two cores are left for make-cg.py

# Under sbatch the script runs from Slurm's spool copy; work in the submission directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}" || exit 1
HERE="$(pwd)"
[ -f input.mdp ] && [ -f make-cg.py ] || { echo "run this from examples/input_data/MD-PCNA-CG/"; exit 1; }
INPUT_DIR="$(cd "$INPUT_DIR" && pwd)" || { echo "input directory not found"; exit 1; }
for f in start.gro topol.top index.ndx; do [ -f "$INPUT_DIR/$f" ] || { echo "missing $INPUT_DIR/$f"; exit 1; }; done
command -v "$GMX" >/dev/null || { echo "$GMX not found in PATH (set GMX, see the environment block)"; exit 1; }
[ -e traj-cg.trr ] && { echo "traj-cg.trr already exists; move it aside first"; exit 1; }

mkdir -p output
cd output   # grompp writes imdgroup.gro into the current directory
echo "[$(date -Iseconds)] Job on $(hostname), gmx=$(command -v "$GMX")"

echo "grompp..."
"$GMX" grompp -f ../input.mdp \
  -c "$INPUT_DIR"/start.gro \
  -p "$INPUT_DIR"/topol.top \
  -n "$INPUT_DIR"/index.ndx \
  -o run.tpr -po mdout.mdp \
  -maxwarn 1 >& grompp.log || { tail -25 grompp.log; echo "grompp failed"; exit 1; }
if grep -i "unknown left-hand" grompp.log | grep -qi imd; then
  grep -i "unknown left-hand" grompp.log
  echo "This GROMACS does not know the IMDv3 options. Without them the run would"
  echo "stream nothing, so it is stopped here. Use an IMDv3-enabled build (README.md)."
  exit 1
fi

# Topology holding exactly the streamed atoms, in stream order, for make-cg.py.
echo "client topology..."
if [ "$TOPO_GMX" = "$GMX" ]; then
  echo "$IMD_GROUP" | "$GMX" convert-tpr -s run.tpr -n "$INPUT_DIR"/index.ndx \
    -o topol_prot.tpr >& convert_tpr.log || { tail -15 convert_tpr.log; exit 1; }
else
  grep -v -i '^[[:space:]]*IMD' ../input.mdp > topo.mdp   # that binary need not know IMDv3
  "$TOPO_GMX" grompp -f topo.mdp -c "$INPUT_DIR"/start.gro -p "$INPUT_DIR"/topol.top \
    -n "$INPUT_DIR"/index.ndx -o topo_full.tpr -po topo_mdout.mdp -maxwarn 1 >& topo_grompp.log \
    || { tail -25 topo_grompp.log; exit 1; }
  echo "$IMD_GROUP" | "$TOPO_GMX" convert-tpr -s topo_full.tpr -n "$INPUT_DIR"/index.ndx \
    -o topol_prot.tpr >& convert_tpr.log || { tail -15 convert_tpr.log; exit 1; }
fi

# Frames to expect: one at step 0, then one every IMD-nst steps.
mdp_value() { awk -F= -v k="$1" 'tolower($1) ~ "^[[:space:]]*"k"[[:space:]]*$" {sub(/;.*/, "", $2); gsub(/[[:space:]]/, "", $2); v=$2} END {print v}' ../input.mdp; }
NSTEPS="$(mdp_value nsteps)"; IMD_NST="$(mdp_value imd-nst)"
NFRAMES=$(( NSTEPS / IMD_NST + 1 ))
PORT="${IMD_PORT:-$(( 20000 + ${SLURM_JOB_ID:-8888} % 20000 ))}"   # unique per job on a shared node
echo "streaming on port $PORT, expecting $NFRAMES frames"

# Logs left by an earlier run in output/ would satisfy the "is it listening yet"
# test below before this mdrun has opened its port, so set them aside first.
STAMP="$(date +%Y%m%d-%H%M%S)"
for old in mdrun.log run.log; do
  [ -e "$old" ] && mv "$old" "$old.$STAMP"
done

echo "mdrun..."
"$GMX" mdrun -s run.tpr -deffnm run -v \
  -imdwait -imdport "$PORT" \
  -ntmpi 1 -ntomp "$NTOMP" >& mdrun.log &
MD_PID=$!

# -imdwait holds the simulation until the client connects; wait until it listens.
until grep -qs "IMD_GO" mdrun.log run.log; do
  if ! kill -0 "$MD_PID" 2>/dev/null; then
    echo "mdrun exited before it started listening:"; tail -30 mdrun.log; exit 1
  fi
  sleep 2
done

echo "make-cg.py..."
OMP_NUM_THREADS=2 "$PYTHON" "$HERE/make-cg.py" \
  --top topol_prot.tpr --traj "imd://localhost:$PORT" \
  --out "$HERE" --expect-frames "$NFRAMES" --chains "$N_CHAINS"
CG_RC=$?

if [ "$CG_RC" -ne 0 ]; then
  echo "make-cg.py failed (exit $CG_RC); stopping the simulation"
  kill "$MD_PID" 2>/dev/null
fi
wait "$MD_PID"; MD_RC=$?
grep -s "Performance:" run.log
echo "[$(date -Iseconds)] mdrun exit $MD_RC, make-cg.py exit $CG_RC"
[ "$CG_RC" -eq 0 ] && [ "$MD_RC" -eq 0 ] || exit 1
echo "Done. Coarse-grained files: $HERE/{ref-cg.gro,traj-cg.trr,topol-cg.mtop}"
