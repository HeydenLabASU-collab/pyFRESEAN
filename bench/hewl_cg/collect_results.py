#!/usr/bin/env python3
"""Plot HEWL coarse-grain wall time against worker count and chunk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyfresean.benchmark_keys import (
    BENCH_T_C_COARSE,
    BENCH_T_FRAME_PROCESSING,
)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS = BENCH_DIR / "results"
PY_DIR = RESULTS / "py"
C_DIR = RESULTS / "c_cg"
PLOTS = RESULTS / "plots"


def _load_py() -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for chunk_dir in sorted(PY_DIR.glob("chunk_*")):
        chunk = int(chunk_dir.name.split("_", 1)[1])
        rows = [
            json.loads(path.read_text())
            for path in sorted(chunk_dir.glob("nworkers_*/result.json"))
        ]
        rows.sort(key=lambda row: int(row["n_workers"]))
        if rows:
            grouped[chunk] = rows
    return grouped


def _load_c() -> dict | None:
    path = C_DIR / "result.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _c_coarse_seconds(row: dict | None) -> float | None:
    if not row:
        return None
    phases = row.get("c_coarse") or {}
    if "bench_t_coarse" in phases:
        return float(phases["bench_t_coarse"])
    if row.get(BENCH_T_C_COARSE):
        return float(row[BENCH_T_C_COARSE])
    return None


def _print_table(
    grouped: dict[int, list[dict]], c_seconds: float | None
) -> None:
    header = f"{'chunk':>8} {'workers':>8} {'py_s':>10} {'speedup':>8} {'vs_C':>8}"
    print(header)
    for chunk, rows in grouped.items():
        baseline = float(rows[0]["bench_t_cg_total"])
        for row in rows:
            total = float(row["bench_t_cg_total"])
            speedup = baseline / total if baseline else float("nan")
            vs_c = (c_seconds / total) if c_seconds else float("nan")
            print(
                f"{chunk:8d} {int(row['n_workers']):8d} "
                f"{total:10.2f} {speedup:8.2f} {vs_c:8.2f}"
            )
    if c_seconds is not None:
        print(f"{'C coarse':>8} {c_seconds:10.2f}")


def _c_line(ax, c_seconds: float | None) -> None:
    if c_seconds is None:
        return
    ax.axhline(
        c_seconds,
        color="C1",
        linestyle="--",
        linewidth=1.8,
        label="FRESEAN COARSE",
    )


def _plot(grouped: dict[int, list[dict]], c_seconds: float | None) -> None:
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for chunk, rows in grouped.items():
        workers = [int(row["n_workers"]) for row in rows]
        totals = [float(row["bench_t_cg_total"]) for row in rows]
        ax.plot(workers, totals, marker="o", label=f"chunk {chunk}")
    _c_line(ax, c_seconds)
    ax.set_xlabel("n_workers")
    ax.set_ylabel("wall time (s)")
    ax.set_title("HEWL coarse-grain time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "wall_vs_workers.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for chunk, rows in grouped.items():
        workers = [int(row["n_workers"]) for row in rows]
        totals = [float(row["bench_t_cg_total"]) for row in rows]
        baseline = totals[0]
        ax.plot(
            workers,
            [baseline / total for total in totals],
            marker="o",
            label=f"chunk {chunk}",
        )
    ax.axhline(1.0, color="0.5", linestyle=":")
    ax.set_xlabel("n_workers")
    ax.set_ylabel("speedup vs 1 worker")
    ax.set_title("HEWL coarse-grain speedup")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "speedup.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for chunk, rows in grouped.items():
        workers = [int(row["n_workers"]) for row in rows]
        heights = [
            float((row.get("phases") or {}).get(BENCH_T_FRAME_PROCESSING, 0.0))
            for row in rows
        ]
        ax.plot(workers, heights, marker="o", label=f"chunk {chunk}")
    ax.set_xlabel("n_workers")
    ax.set_ylabel("frame processing (s)")
    ax.set_title("HEWL coarse-grain frame processing")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "breakdown.png", dpi=150)
    plt.close(fig)
    print(f"Wrote plots under {PLOTS}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    grouped = _load_py()
    if not grouped:
        print(f"no py results under {PY_DIR}/chunk_*")
        return 1
    c_seconds = _c_coarse_seconds(_load_c())
    _print_table(grouped, c_seconds)
    if args.plot:
        _plot(grouped, c_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
