"""Process-pool frame mapping for :class:`~pyfresean.coarsegrain.CoarseGrain`.

This is not an MDAnalysis :class:`~MDAnalysis.analysis.base.AnalysisBase`
backend. ``parallel`` on coarse-graining has one phase, ``frame_mapping``,
whose ``n_workers`` is this pool. That dict is separate from FRESEAN's
``parallel=`` phases. Workers map contiguous frame slices. The parent
keeps trajectory writes in order.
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
from MDAnalysis.exceptions import NoDataError

from pyfresean.benchmark_keys import (
    BENCH_T_FRAME_PROCESSING,
    BENCH_T_WRITE_OUTPUTS,
)

CG_PARALLEL_PHASES = ("frame_mapping",)


def frame_mapping_workers(
    parallel: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> int:
    """Resolve ``parallel['frame_mapping']['n_workers']``.

    Missing ``parallel`` uses one process and keeps the serial loop.
    """
    chosen = _frame_mapping_n_workers(parallel)
    if chosen is None:
        chosen = 1
    return resolve_cg_workers(chosen)


def _frame_mapping_n_workers(
    parallel: Optional[Mapping[str, Mapping[str, int]]],
) -> Optional[int]:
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
            "parallel['frame_mapping'] must be a dict with 'n_workers'"
        )
    unknown_keys = [key for key in phase if key != "n_workers"]
    if unknown_keys:
        raise ValueError(
            "parallel['frame_mapping'] accepts 'n_workers'; "
            f"got {unknown_keys[0]!r}"
        )
    if "n_workers" not in phase:
        return None
    value = phase["n_workers"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            "parallel['frame_mapping']['n_workers'] must be an int; "
            f"got {value!r}"
        )
    return value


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


def iter_frame_slices(
    frame_list: Sequence[int],
    n_workers: int,
    *,
    in_memory: bool,
) -> list[list[int]]:
    """Split frames into contiguous slices.

    In-memory runs use one slice per worker. Disk runs use five slices
    of work per worker, so the parent can write an earlier slice while
    later ones are still mapping. At most ``n_workers`` slices are in
    flight.
    """
    frames = [int(frame) for frame in frame_list]
    n_frames = len(frames)
    if n_frames == 0 or n_workers <= 1:
        return [frames] if frames else []
    if in_memory:
        n_slices = min(n_frames, n_workers)
    else:
        n_slices = min(n_frames, max(n_workers, n_workers * 5))
    chunks = np.array_split(np.asarray(frames, dtype=np.int64), n_slices)
    return [chunk.tolist() for chunk in chunks if len(chunk)]


def transform_specs(transformations) -> list[dict]:
    """Describe pyFRESEAN transforms so a worker can rebuild them.

    Unknown transforms raise. Callers that cannot reopen the trajectory
    should read frames in the parent instead of calling this.
    """
    from pyfresean.transformations import Align, RemoveRigidVelocity, Unwrap

    specs = []
    for transform in transformations or []:
        atomgroup = getattr(transform, "atomgroup", None)
        if atomgroup is None:
            raise ValueError(
                "frame_mapping n_workers > 1 cannot replay trajectory "
                f"transform {type(transform).__name__} on a reopened file; "
                "that transform has no atom group. Use n_workers=1"
            )
        spec = {
            "ix": np.asarray(atomgroup.ix, dtype=np.int64),
            "max_threads": getattr(transform, "max_threads", 1) or 1,
            "parallelizable": bool(getattr(transform, "parallelizable", True)),
        }
        if isinstance(transform, Unwrap):
            spec["kind"] = "unwrap"
        elif isinstance(transform, RemoveRigidVelocity):
            spec["kind"] = "rigid"
        elif isinstance(transform, Align):
            spec["kind"] = "align"
            reference = transform.reference_positions
            spec["reference_positions"] = (
                None
                if reference is None
                else np.asarray(reference, dtype=np.float64).copy()
            )
            spec["align"] = bool(transform.align)
            spec["center_com"] = bool(transform.center_com)
            spec["subtract_com_velocity"] = bool(
                transform.subtract_com_velocity
            )
            spec["place_com_in_box"] = bool(transform.place_com_in_box)
            spec["rotate"] = bool(transform.rotate)
        else:
            raise ValueError(
                "frame_mapping n_workers > 1 cannot replay trajectory "
                f"transform {type(transform).__name__} on a reopened file. "
                "Use n_workers=1"
            )
        specs.append(spec)
    return specs


def bond_count(universe) -> int:
    try:
        return int(len(universe.bonds))
    except NoDataError:
        return 0


def bead_coordinates(
    positions: np.ndarray,
    velocities: Optional[np.ndarray],
    bead_indices: Sequence[np.ndarray],
    masses: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Mass-weighted bead coordinates for a stack of frames.

    ``positions`` has shape ``(n_frames, n_atoms, 3)``. Results are
    ``float32``, matching :meth:`CoarseGrain._weighted_com`.
    """
    coords = np.asarray(positions, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(
            "expected positions shape (n_frames, n_atoms, 3), "
            f"got {coords.shape}"
        )
    n_frames = coords.shape[0]
    n_beads = len(bead_indices)
    bead_pos = np.empty((n_frames, n_beads, 3), dtype=np.float32)
    speeds = None
    if velocities is not None:
        speeds_in = np.asarray(velocities, dtype=np.float64)
        speeds = np.empty_like(bead_pos)
    else:
        speeds_in = None
    weights_all = np.asarray(masses, dtype=np.float64)
    for bead, indices in enumerate(bead_indices):
        idx = np.asarray(indices, dtype=np.int64)
        weights = weights_all[idx]
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("bead mass must be positive")
        bead_pos[:, bead, :] = (
            np.einsum("a,fac->fc", weights, coords[:, idx, :]) / total
        )
        if speeds is not None and speeds_in is not None:
            speeds[:, bead, :] = (
                np.einsum("a,fac->fc", weights, speeds_in[:, idx, :]) / total
            )
    return bead_pos, speeds


def map_cg_slice(task: dict) -> tuple:
    """Map one frame slice. Must stay importable for spawn workers."""
    if task["kind"] == "memory":
        positions = task["positions"]
        velocities = task["velocities"]
        dimensions = task["dimensions"]
    else:
        positions, velocities, dimensions = _read_file_slice(task)
    bead_pos, bead_vel = bead_coordinates(
        positions,
        velocities,
        task["bead_indices"],
        task["masses"],
    )
    return bead_pos, bead_vel, dimensions


def run_ordered(
    n_tasks: int,
    n_workers: int,
    make_task: Callable[[int], dict],
    consume: Callable[[tuple], None],
    *,
    consume_is_write: bool,
    timings: Optional[dict[str, float]] = None,
) -> None:
    """Run slices with at most ``n_workers`` in flight, consume in order."""
    if n_tasks <= 0:
        return
    context = get_context("spawn")
    inflight: dict = {}
    ready: dict[int, tuple] = {}
    next_submit = 0
    next_consume = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=context,
    ) as executor:

        def submit_more() -> None:
            nonlocal next_submit
            while next_submit < n_tasks and len(inflight) < n_workers:
                if timings is not None:
                    t_make = time.perf_counter()
                task = make_task(next_submit)
                if timings is not None:
                    timings[BENCH_T_FRAME_PROCESSING] = (
                        timings.get(BENCH_T_FRAME_PROCESSING, 0.0)
                        + time.perf_counter()
                        - t_make
                    )
                future = executor.submit(map_cg_slice, task)
                inflight[future] = next_submit
                next_submit += 1

        submit_more()
        while next_consume < n_tasks:
            if inflight:
                if timings is not None:
                    t_wait = time.perf_counter()
                done, _ = wait(
                    list(inflight),
                    return_when=FIRST_COMPLETED,
                )
                if timings is not None:
                    timings[BENCH_T_FRAME_PROCESSING] = (
                        timings.get(BENCH_T_FRAME_PROCESSING, 0.0)
                        + time.perf_counter()
                        - t_wait
                    )
                for future in done:
                    index = inflight.pop(future)
                    ready[index] = future.result()
            while next_consume in ready:
                if timings is not None:
                    t_consume = time.perf_counter()
                consume(ready.pop(next_consume))
                if timings is not None:
                    key = (
                        BENCH_T_WRITE_OUTPUTS
                        if consume_is_write
                        else BENCH_T_FRAME_PROCESSING
                    )
                    timings[key] = (
                        timings.get(key, 0.0) + time.perf_counter() - t_consume
                    )
                next_consume += 1
                submit_more()


def _read_file_slice(task: dict) -> tuple:
    import MDAnalysis as mda

    universe = mda.Universe(task["topology"], task["trajectory"])
    if task["transforms"]:
        _install_transforms(universe, task["transforms"])
    atoms = universe.atoms[task["atom_ix"]]
    positions = []
    velocities = []
    dimensions = []
    has_velocities = None
    for frame in task["frames"]:
        universe.trajectory[int(frame)]
        positions.append(np.asarray(atoms.positions, dtype=np.float64).copy())
        if has_velocities is None:
            has_velocities = bool(universe.trajectory.ts.has_velocities)
        if has_velocities:
            velocities.append(
                np.asarray(atoms.velocities, dtype=np.float64).copy()
            )
        dims = universe.trajectory.ts.dimensions
        dimensions.append(
            None if dims is None else np.asarray(dims, dtype=np.float32).copy()
        )
    pos = np.asarray(positions, dtype=np.float64)
    vel = np.asarray(velocities, dtype=np.float64) if has_velocities else None
    return pos, vel, dimensions


def _install_transforms(universe, specs: list[dict]) -> None:
    from pyfresean.transformations import Align, RemoveRigidVelocity, Unwrap

    built = []
    for spec in specs:
        atoms = universe.atoms[spec["ix"]]
        kwargs = {
            "max_threads": spec["max_threads"],
            "parallelizable": spec["parallelizable"],
        }
        kind = spec["kind"]
        if kind == "unwrap":
            built.append(Unwrap(atoms, **kwargs))
        elif kind == "rigid":
            built.append(RemoveRigidVelocity(atoms, **kwargs))
        elif kind == "align":
            built.append(
                Align(
                    atoms,
                    reference_positions=spec["reference_positions"],
                    align=spec["align"],
                    center_com=spec["center_com"],
                    subtract_com_velocity=spec["subtract_com_velocity"],
                    place_com_in_box=spec["place_com_in_box"],
                    rotate=spec["rotate"],
                    **kwargs,
                )
            )
        else:
            raise ValueError(f"unknown transform spec {kind!r}")
    if built:
        universe.trajectory.add_transformations(*built)
