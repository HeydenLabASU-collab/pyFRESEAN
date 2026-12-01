#!/usr/bin/env bash
# Submit HEWL coarse-grain worker sweeps.
#
# Usage:
#   bash bench/hewl_cg/submit.sh           # C coarse once + py worker sweep
#   bash bench/hewl_cg/submit.sh py        # py worker sweep
#   bash bench/hewl_cg/submit.sh c         # FRESEAN COARSE once
set -euo pipefail

PHASE="${1:-all}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYFRESEAN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS="${SCRIPT_DIR}/results"
WORKERS=(1 2 4 8 16 32 48)
CHUNKS=(64 512)
STAGGER_SEC=5

_submit() {
  local name="$1"
  local cpus="$2"
  local out_dir="$3"
  local cmd="$4"
  mkdir -p "${out_dir}/logs"
  sbatch \
    --chdir="${PYFRESEAN_ROOT}" \
    --partition=public \
    --time=02:00:00 \
    --job-name="${name}" \
    --cpus-per-task="${cpus}" \
    --export=ALL,PYFRESEAN_ROOT="${PYFRESEAN_ROOT}" \
    --output="${out_dir}/logs/slurm_%x_%j.out" \
    --error="${out_dir}/logs/slurm_%x_%j.err" \
    --wrap="${cmd}"
}

_submit_py() {
  local chunk n out
  for chunk in "${CHUNKS[@]}"; do
    out="${RESULTS}/py/chunk_${chunk}"
    for n in "${WORKERS[@]}"; do
      _submit "hewl-cg-c${chunk}-n${n}" "${n}" "${out}" \
        "cd ${PYFRESEAN_ROOT} && python3 bench/hewl_cg/benchmark.py --n-workers ${n} --chunk ${chunk} --output-dir bench/hewl_cg/results/py/chunk_${chunk}"
      sleep "${STAGGER_SEC}"
    done
  done
}

_submit_c() {
  local out="${RESULTS}/c_cg"
  _submit "hewl-cg-c" 1 "${out}" \
    "cd ${PYFRESEAN_ROOT} && python3 bench/hewl_cg/benchmark.py --mode c --output-dir bench/hewl_cg/results/c_cg"
}

case "${PHASE}" in
  all)
    _submit_c
    sleep "${STAGGER_SEC}"
    _submit_py
    ;;
  py) _submit_py ;;
  c) _submit_c ;;
  *)
    echo "usage: submit.sh [all|py|c]" >&2
    exit 2
    ;;
esac

echo "Submitted phase=${PHASE}."
echo "After jobs finish: python bench/hewl_cg/collect_results.py --plot"
