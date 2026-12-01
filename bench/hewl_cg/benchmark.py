#!/usr/bin/env python3
"""Time HEWL coarse-graining for one worker count, and the C coarse step.

pyfresean copies the trajectory to local scratch before the timer. The C
run uses the protein trajectory that is already written, so it does not
call ``gmx trjconv`` (GROMACS 2023 cannot read the 2025 tpr).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from pyfresean.benchmark_keys import BENCH_T_C_COARSE, BENCH_T_CG_TOTAL
from pyfresean.coarsegrain.coarse import CoarseGrain
from pyfresean.parallel import set_blas_threads
from pyfresean.tests.c_ref.hewl_solution_303K import (
    DT_PS,
    N_FRAMES_DEFAULT,
    resolve_hewl_solution_303K_paths,
)

BENCH_DIR = Path(__file__).resolve().parent


def _tmp_root() -> Path:
    root = Path(
        os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp"))
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def _localize_aa_trajectory(paths) -> tuple[Path, Path]:
    local_dir = _tmp_root() / f"hewl_cg_{os.getpid()}"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_tpr = local_dir / paths.aa_topol.name
    local_trj = local_dir / paths.aa_traj.name
    if not local_tpr.exists():
        shutil.copy2(paths.aa_topol, local_tpr)
    if not local_trj.exists():
        shutil.copy2(paths.aa_traj, local_trj)
    return local_tpr, local_trj


def run_py_cg(
    n_workers: int,
    n_frames: int,
    *,
    chunk: int,
    in_memory: bool,
    output_dir: Path,
) -> dict:
    set_blas_threads(1)
    paths = resolve_hewl_solution_303K_paths()
    for path in (paths.aa_topol, paths.aa_traj):
        if not path.is_file():
            raise FileNotFoundError(f"missing HEWL input: {path}")
    local_tpr, local_trj = _localize_aa_trajectory(paths)

    kwargs = {
        "select": "all",
        "stop": n_frames,
        "benchmark": True,
        "in_memory": in_memory,
        "parallel": {
            "frame_mapping": {"n_workers": n_workers, "chunk": chunk}
        },
    }
    if not in_memory:
        output_dir.mkdir(parents=True, exist_ok=True)
        kwargs["output_cg_topology"] = str(output_dir / "topol-cg.gro")
        kwargs["output_cg_trajectory"] = str(output_dir / "traj-cg.trr")

    t0 = time.perf_counter()
    cg, _u_cg = CoarseGrain.cg_universe((local_tpr, local_trj), **kwargs)
    wall = time.perf_counter() - t0
    phases = dict(cg.benchmark or {})
    return {
        "mode": "py_cg",
        "n_workers": n_workers,
        "chunk": chunk,
        "n_frames": n_frames,
        "dt_ps": DT_PS,
        "in_memory": in_memory,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bench_t_wall": wall,
        "bench_t_cg_total": float(phases.get(BENCH_T_CG_TOTAL, wall)),
        "phases": phases,
    }


def run_c_coarse(n_frames: int) -> dict:
    """Time ``fresean mtop`` and ``fresean coarse`` on the protein trr.

    The protein trajectory is already extracted, so this skips ``gmx
    trjconv``. GROMACS 2023 cannot read the 2025 tpr used to write it.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    paths = resolve_hewl_solution_303K_paths()
    fresean = os.environ.get("FRESEAN_BIN", "fresean")
    for path in (
        paths.aa_traj,
        paths.topol_prot,
        paths.script_dir / "static.job",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"missing HEWL input: {path}")
    work = _tmp_root() / f"hewl_cg_c_{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy2(paths.script_dir / "static.job", work / "static.job")
    shutil.copy2(paths.aa_traj, work / "aa.trr")
    (work / "coarse.inp").write_text(
        f"""#fnTop
topol-aa.mtop
#fnCrd
aa.trr
#fnVel
#fnJob
static.job
#grp
0
#nRead
{n_frames}
#nSample
1
#fnOutTraj
tmptraj.gro
#fnOutTopol
topol-cg.mtop
"""
    )
    t_mtop = time.perf_counter()
    subprocess.run(
        [fresean, "mtop", "-p", str(paths.topol_prot)],
        cwd=work,
        input=f"{paths.topol_prot}\n{paths.topol_prot}\ntopol-aa.mtop\n",
        text=True,
        check=True,
    )
    mtop = time.perf_counter() - t_mtop
    t_coarse = time.perf_counter()
    subprocess.run(
        [fresean, "coarse", "-f", "coarse.inp"],
        cwd=work,
        check=True,
    )
    coarse = time.perf_counter() - t_coarse
    shutil.rmtree(work, ignore_errors=True)
    phases = {"bench_t_mtop": mtop, "bench_t_coarse": coarse}
    return {
        "mode": "c_cg",
        "n_frames": n_frames,
        "dt_ps": DT_PS,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        BENCH_T_C_COARSE: coarse,
        "c_coarse": phases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("py", "c"), default="py")
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--n-frames", type=int, default=N_FRAMES_DEFAULT)
    parser.add_argument(
        "--on-disk",
        action="store_true",
        help="write each CG chunk as it finishes (in_memory=False)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_DIR / "results" / "py",
    )
    args = parser.parse_args(argv)
    if args.mode == "c":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = run_c_coarse(args.n_frames)
        path = args.output_dir / "result.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"bench_t_coarse={result[BENCH_T_C_COARSE]:.2f} s")
        print(f"Wrote {path}")
        return 0
    if args.n_workers == 0 or args.n_workers < -1:
        print("n-workers must be 1, -1, or >= 2", flush=True)
        return 2
    if args.chunk < 1:
        print("chunk must be an integer >= 1", flush=True)
        return 2

    run_dir = args.output_dir / f"nworkers_{args.n_workers}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_py_cg(
        args.n_workers,
        args.n_frames,
        chunk=args.chunk,
        in_memory=not args.on_disk,
        output_dir=run_dir,
    )
    path = run_dir / "result.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"n_workers={args.n_workers} chunk={args.chunk} "
        f"bench_t_cg_total={result['bench_t_cg_total']:.2f} s"
    )
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
