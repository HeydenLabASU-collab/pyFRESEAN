"""Process-pool frame mapping for :class:`~pyfresean.coarsegrain.CoarseGrain`.

This is not an MDAnalysis :class:`~MDAnalysis.analysis.base.AnalysisBase`
backend. ``parallel`` on coarse-graining has one phase, ``frame_mapping``,
whose ``n_workers`` is this pool and whose ``chunk`` is how many
frames are mapped at once. That dict is separate from FRESEAN's
``parallel=`` phases. The parent reads the trajectory in order and
hands each chunk to the pool. Results stay in frame order.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)
from multiprocessing import get_context
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from pyfresean.benchmark_keys import (
    BENCH_T_FRAME_PROCESSING,
    BENCH_T_WRITE_OUTPUTS,
)

CG_PARALLEL_PHASES = ("frame_mapping",)
DEFAULT_MAP_CHUNK = 512
_FRAME_MAPPING_KEYS = ("n_workers", "chunk")


def frame_mapping_workers(
    parallel: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> int:
    """Resolve ``parallel['frame_mapping']['n_workers']``.

    Missing ``parallel`` or a missing ``n_workers`` uses one process.
    """
    phase = _frame_mapping_phase(parallel)
    if phase is None or "n_workers" not in phase:
        return resolve_cg_workers(1)
    value = phase["n_workers"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            "parallel['frame_mapping']['n_workers'] must be an int; "
            f"got {value!r}"
        )
    return resolve_cg_workers(value)


def frame_mapping_chunk(
    parallel: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> int:
    """Resolve ``parallel['frame_mapping']['chunk']``.

    ``chunk`` is how many frames are read and mapped together. Missing
    ``parallel`` or a missing ``chunk`` uses :data:`DEFAULT_MAP_CHUNK`.
    """
    phase = _frame_mapping_phase(parallel)
    if phase is None or "chunk" not in phase:
        return DEFAULT_MAP_CHUNK
    value = phase["chunk"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            "parallel['frame_mapping']['chunk'] must be an integer >= 1; "
            f"got {value!r}"
        )
    return value


def _frame_mapping_phase(
    parallel: Optional[Mapping[str, Mapping[str, int]]],
) -> Optional[Mapping]:
    if parallel is None:
        return None
    if isinstance(parallel, (str, bytes)) or not isinstance(parallel, Mapping):
        raise TypeError(
            "parallel must be a dict of phase names; "
            f"got {type(parallel).__name__}"
        )
    unknown = [phase for phase in parallel if phase not in CG_PARALLEL_PHASES]
    if unknown:
        names = ", ".join(CG_PARALLEL_PHASES)
        raise ValueError(
            f"unknown parallel phase {unknown[0]!r}; choose from: {names}"
        )
    phase = parallel.get("frame_mapping")
    if phase is None:
        return None
    if isinstance(phase, (str, bytes)) or not isinstance(phase, Mapping):
        raise TypeError(
            "parallel['frame_mapping'] must be a dict with "
            "'n_workers' and 'chunk'"
        )
    unknown_keys = [key for key in phase if key not in _FRAME_MAPPING_KEYS]
    if unknown_keys:
        raise ValueError(
            "parallel['frame_mapping'] accepts 'n_workers' and 'chunk'; "
            f"got {unknown_keys[0]!r}"
        )
    return phase


def resolve_cg_workers(n_workers: int) -> int:
    """Resolve ``1`` (serial), ``-1`` (all CPUs), or an explicit count."""
    if n_workers == 1:
        return 1
    if n_workers == -1:
        return max(1, os.cpu_count() or 1)
    if n_workers >= 2:
        return n_workers
    raise ValueError(
        "n_workers must be 1, -1, or an integer >= 2; " f"got {n_workers!r}"
    )


def iter_selected_frames(trajectory, start, stop, step):
    """Walk ``trajectory`` forward and stop on each selected frame.

    Iteration is ``for ts in trajectory``. This does not call ``len``.
    ``start`` and ``stop`` count from the first frame and must be
    ``None`` or ``>= 0``. ``step`` must be ``None`` or ``>= 1``.
    """
    if start is not None and start < 0:
        raise ValueError(
            "start must be None or >= 0; " f"got {start!r}"
        )
    if stop is not None and stop < 0:
        raise ValueError(
            "stop must be None or >= 0; " f"got {stop!r}"
        )
    if step is not None and step < 1:
        raise ValueError(
            "step must be None or >= 1; " f"got {step!r}"
        )
    start_i = 0 if start is None else int(start)
    stop_i = None if stop is None else int(stop)
    step_i = 1 if step is None else int(step)
    index = 0
    for _ts in trajectory:
        if stop_i is not None and index >= stop_i:
            break
        if index >= start_i and (index - start_i) % step_i == 0:
            yield index
        index += 1


def _bead_weight_table(
    bead_indices: Sequence[np.ndarray],
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad variable-length beads into one index and weight table."""
    n_beads = len(bead_indices)
    if n_beads == 0:
        raise ValueError("bead mass must be positive")
    lengths = [int(np.asarray(indices).size) for indices in bead_indices]
    width = max(lengths)
    if width == 0:
        raise ValueError("bead mass must be positive")
    index = np.zeros((n_beads, width), dtype=np.int64)
    weight = np.zeros((n_beads, width), dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    for bead, indices in enumerate(bead_indices):
        idx = np.asarray(indices, dtype=np.int64)
        n_atoms = idx.size
        if n_atoms == 0:
            continue
        index[bead, :n_atoms] = idx
        weight[bead, :n_atoms] = masses[idx]
    totals = weight.sum(axis=1)
    if np.any(totals <= 0.0):
        raise ValueError("bead mass must be positive")
    return index, weight, totals


def _weighted_stack(
    coords: np.ndarray,
    index: np.ndarray,
    weight: np.ndarray,
    totals: np.ndarray,
) -> np.ndarray:
    """Mass-weighted mean of every bead over every frame."""
    gathered = np.take(coords, index, axis=1)
    summed = np.einsum("bw,fbwc->fbc", weight, gathered, optimize=True)
    return summed / totals[None, :, None]


def map_bead_frames(
    positions: np.ndarray,
    velocities: Optional[np.ndarray],
    bead_indices: Sequence[np.ndarray],
    masses: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Map a stack of atom frames to bead positions and velocities.

    ``positions`` has shape ``(n_frames, n_atoms, 3)``. Every bead is
    reduced in one mass-weighted sum. Results are ``float32``. The
    velocity array is ``None`` when ``velocities`` is ``None``.
    """
    coords = np.asarray(positions, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(
            "expected positions shape (n_frames, n_atoms, 3), "
            f"got {coords.shape}"
        )
    index, weight, totals = _bead_weight_table(bead_indices, masses)
    bead_pos = _weighted_stack(coords, index, weight, totals).astype(
        np.float32, copy=False
    )
    if velocities is None:
        return bead_pos, None
    atom_vel = np.asarray(velocities, dtype=np.float64)
    if atom_vel.shape != coords.shape:
        raise ValueError(
            "expected velocities shape "
            f"{coords.shape}, got {atom_vel.shape}"
        )
    bead_vel = _weighted_stack(atom_vel, index, weight, totals).astype(
        np.float32, copy=False
    )
    return bead_pos, bead_vel


def map_cg_slice(task: dict) -> tuple:
    """Map one chunk of frames. Must stay importable for spawn workers."""
    bead_pos, bead_vel = map_bead_frames(
        task["positions"],
        task["velocities"],
        task["bead_indices"],
        task["masses"],
    )
    return bead_pos, bead_vel, task["dimensions"]


def _add_timing(
    timings: Optional[dict[str, float]],
    key: str,
    started: float,
) -> None:
    if timings is None:
        return
    timings[key] = timings.get(key, 0.0) + time.perf_counter() - started


def _consume_timed(result, consume, consume_is_write, timings) -> None:
    started = time.perf_counter()
    consume(result)
    key = (
        BENCH_T_WRITE_OUTPUTS
        if consume_is_write
        else BENCH_T_FRAME_PROCESSING
    )
    _add_timing(timings, key, started)


def run_chunks(
    tasks,
    n_workers: int,
    consume: Callable[[tuple], None],
    *,
    consume_is_write: bool,
    timings: Optional[dict[str, float]] = None,
) -> None:
    """Map chunks from ``tasks`` and consume them in submission order.

    The iterator is pulled only when a worker slot is free, so the
    caller can read a trajectory forward without knowing its length.
    One worker maps in this process. More workers keep at most
    ``n_workers`` chunks in flight.
    """
    incoming = iter(tasks)
    if n_workers <= 1:
        while True:
            started = time.perf_counter()
            try:
                task = next(incoming)
            except StopIteration:
                break
            result = map_cg_slice(task)
            _add_timing(timings, BENCH_T_FRAME_PROCESSING, started)
            _consume_timed(result, consume, consume_is_write, timings)
        return

    context = get_context("spawn")
    exhausted = False
    inflight: dict = {}
    ready: dict[int, tuple] = {}
    next_submit = 0
    next_consume = 0

    def pull():
        nonlocal exhausted
        if exhausted:
            return None
        started = time.perf_counter()
        try:
            task = next(incoming)
        except StopIteration:
            exhausted = True
            task = None
        _add_timing(timings, BENCH_T_FRAME_PROCESSING, started)
        return task

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=context,
    ) as executor:

        def submit_more() -> None:
            nonlocal next_submit
            while not exhausted and len(inflight) < n_workers:
                task = pull()
                if task is None:
                    return
                future = executor.submit(map_cg_slice, task)
                inflight[future] = next_submit
                next_submit += 1

        submit_more()
        while inflight:
            started = time.perf_counter()
            done, _pending = wait(
                list(inflight),
                return_when=FIRST_COMPLETED,
            )
            _add_timing(timings, BENCH_T_FRAME_PROCESSING, started)
            for future in done:
                index = inflight.pop(future)
                ready[index] = future.result()
            while next_consume in ready:
                _consume_timed(
                    ready.pop(next_consume),
                    consume,
                    consume_is_write,
                    timings,
                )
                next_consume += 1
            submit_more()
