#!/usr/bin/env python3
"""Compare HEWL metadynamics sigmas with PLUMED driver projections.

Modes 1 and 2 are the coarse-grained zero-frequency modes used for
well-tempered metadynamics. ``projection_standard_deviations`` is the
standard deviation of each PLUMED projection, and the Gaussian width is
half of that value.

This script computes those projections on the aligned protein, then runs
``plumed driver`` with the same mode PDB and ``PCAVARS TYPE=OPTIMAL``.
The plot compares the two time series. Their standard deviations are the
widths that would be passed to metadynamics. Stored output is the plot
only. This is a reference script, not a pytest test.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
from pyfresean import Align, CoarseGrain, FRESEAN, RemoveRigidVelocity
from pyfresean.postprocess.plumed import (
    plumed_directions,
    projection_standard_deviations,
    write_plumed_mode_input,
    write_plumed_projection_input,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TOPOLOGY = (
    REPO
    / "examples"
    / "input_data"
    / "MD-HEWL-303K"
    / "output"
    / "topol_prot.tpr"
)
TRAJECTORY = (
    REPO
    / "examples"
    / "input_data"
    / "MD-HEWL-303K"
    / "output"
    / "sample-NPT_prot_pbc.trr"
)
OUTPUT = HERE / "output" / "projection_vs_plumed.png"

N_FRAMES = 1000
N_CORR = 100
SIGMA = 10.0
MODE_NUMBERS = (1, 2)
ANGSTROM_TO_NM = 0.1


def cpu_count():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def frame_spacing_ps(universe):
    universe.trajectory[0]
    t0 = float(universe.trajectory.time)
    universe.trajectory[1]
    spacing = float(universe.trajectory.time) - t0
    if spacing <= 0.0:
        raise RuntimeError(f"non-positive trajectory spacing: {spacing}")
    return spacing


def python_projections(frames, modes, masses, reference):
    """Same projection as ``projection_standard_deviations``, per frame."""
    directions = np.stack(
        [
            plumed_directions(mode, masses, scale=100.0, n_atoms=len(masses))
            for mode in modes
        ]
    )
    lengths = np.linalg.norm(directions, axis=(1, 2))
    return np.einsum(
        "mai,fai->fm",
        directions / lengths[:, None, None],
        (frames - reference) * ANGSTROM_TO_NM,
    ) / len(masses)


def read_plumed_columns(path, n_modes):
    columns = np.loadtxt(path, comments="#")
    if columns.ndim == 1:
        columns = columns.reshape(1, -1)
    # Column 0 is time. pca.eig-1 ... follow it.
    if columns.shape[1] < n_modes + 1:
        raise RuntimeError(
            f"PLUMED output {path} has {columns.shape[1]} columns, "
            f"expected at least {n_modes + 1}"
        )
    return columns[:, 1 : n_modes + 1]


def run_plumed_driver(workdir, timestep):
    command = [
        "plumed",
        "driver",
        "--plumed",
        "plumed-mode-projection.dat",
        "--ixtc",
        "protein.xtc",
        "--timestep",
        f"{timestep:.8g}",
    ]
    completed = subprocess.run(
        command,
        cwd=workdir,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "plumed driver failed\n" f"{completed.stdout}\n{completed.stderr}"
        )
    return workdir / "plumed-mode-projection.out"


def save_plot(path, python_series, plumed_series, dt):
    time = np.arange(python_series.shape[0]) * dt
    python_std = np.std(python_series, axis=0)
    plumed_std = np.std(plumed_series, axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.8))
    colors = ("#1b4f72", "#b9770e")
    for index, number in enumerate(MODE_NUMBERS):
        series = axes[0, index]
        series.plot(
            time,
            python_series[:, index],
            color=colors[0],
            lw=1.0,
            label="pyfresean",
        )
        series.plot(
            time,
            plumed_series[:, index],
            color=colors[1],
            lw=1.0,
            alpha=0.8,
            label="plumed driver",
        )
        delta_std = plumed_std[index] - python_std[index]
        series.set_title(
            f"mode {number}\n"
            f"std {python_std[index]:.8e} vs {plumed_std[index]:.8e} nm\n"
            f"Δstd {delta_std:+.3e} nm\n"
            f"sigma {0.5 * python_std[index]:.8e} vs "
            f"{0.5 * plumed_std[index]:.8e} nm",
            fontsize=8.5,
        )
        series.set_xlabel("time (ps)")
        series.set_ylabel("projection (nm)")
        series.legend(frameon=False, fontsize=8)

        scatter = axes[1, index]
        scatter.plot(
            python_series[:, index],
            plumed_series[:, index],
            ",",
            color="#1b4f72",
        )
        limits = np.concatenate(
            [python_series[:, index], plumed_series[:, index]]
        )
        low, high = float(limits.min()), float(limits.max())
        pad = 0.05 * (high - low if high > low else 1.0)
        scatter.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            color="#922b21",
            lw=1.0,
        )
        scatter.set_xlim(low - pad, high + pad)
        scatter.set_ylim(low - pad, high + pad)
        scatter.set_aspect("equal", adjustable="box")
        scatter.set_xlabel("pyfresean projection (nm)")
        scatter.set_ylabel("plumed driver projection (nm)")
        correlation = np.corrcoef(
            python_series[:, index], plumed_series[:, index]
        )[0, 1]
        rms = float(
            np.sqrt(
                np.mean(
                    (python_series[:, index] - plumed_series[:, index]) ** 2
                )
            )
        )
        scatter.set_title(
            f"mode {number}: corr {correlation:.4f}, rms {rms:.4f} nm"
        )
    fig.suptitle(
        "HEWL modes 1 and 2: projection std used for metadynamics sigma"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return python_std, plumed_std


def main():
    for path in (TOPOLOGY, TRAJECTORY):
        if not path.is_file():
            raise FileNotFoundError(path)
    n_cpus = cpu_count()
    universe = mda.Universe(str(TOPOLOGY), str(TRAJECTORY))
    if len(universe.trajectory) < N_FRAMES:
        raise RuntimeError(
            f"trajectory has {len(universe.trajectory)} frames, need {N_FRAMES}"
        )
    dt = frame_spacing_ps(universe)
    protein = universe.select_atoms("protein")
    print(
        f"{protein.n_atoms} protein atoms, first {N_FRAMES} frames, "
        f"dt={dt:g} ps, {n_cpus} CPUs"
    )

    with tempfile.TemporaryDirectory(prefix="metad-sigma-") as tmp:
        workdir = Path(tmp)
        xtc = workdir / "protein.xtc"
        with mda.Writer(str(xtc), protein.n_atoms) as writer:
            for index in range(N_FRAMES):
                universe.trajectory[index]
                writer.write(protein)

        universe.trajectory[0]
        reference = protein.positions.copy()
        universe.trajectory.add_transformations(
            Align(
                protein,
                reference_positions=reference,
                place_com_in_box=False,
            )
        )
        aligned = np.empty((N_FRAMES, protein.n_atoms, 3), dtype=np.float64)
        for index in range(N_FRAMES):
            universe.trajectory[index]
            aligned[index] = protein.positions

        cg, universe_cg = CoarseGrain.cg_universe(
            (str(TOPOLOGY), str(TRAJECTORY)),
            select="protein",
            start=0,
            stop=N_FRAMES,
            step=1,
            output_cg_topology=None,
            output_cg_trajectory=None,
            in_memory=True,
            parallel={
                "frame_mapping": {"n_workers": min(n_cpus, 4), "chunk": 512}
            },
        )
        universe_cg.trajectory[0]
        reference_cg = universe_cg.atoms.positions.copy()
        universe_cg.trajectory.add_transformations(
            Align(
                universe_cg.atoms,
                reference_positions=reference_cg,
                place_com_in_box=False,
            ),
            RemoveRigidVelocity(universe_cg.atoms),
        )
        analysis = FRESEAN(
            universe_cg,
            select="all",
            n_constraints=int(cg.mapping.n_constraints),
            n_corr=N_CORR,
            dt=dt,
            sigma=SIGMA,
            parallel={
                "velocity_fft": {"n_jobs": 1, "omp_threads": n_cpus},
                "corr_matrix": {"n_jobs": n_cpus, "omp_threads": 1},
                "eigen": {"n_jobs": 1, "omp_threads": n_cpus},
            },
        )
        analysis.run(compute_modes=[0.0], verbose=True)
        n_beads = cg.mapping.n_beads
        cg_modes = [
            analysis.results.eigenvectors[0, number - 1].reshape(n_beads, 3)
            for number in MODE_NUMBERS
        ]
        aa_modes = [cg.backmap_modes(mode) for mode in cg_modes]

        universe.trajectory[0]
        write_plumed_mode_input(
            protein,
            aa_modes,
            str(workdir / "plumed-mode-input.pdb"),
            scale=100.0,
        )
        write_plumed_projection_input(
            str(workdir / "plumed-mode-projection.dat"),
            len(aa_modes),
            reference="plumed-mode-input.pdb",
            output="plumed-mode-projection.out",
            stride=1,
        )
        driver_output = run_plumed_driver(workdir, dt)
        plumed_series = read_plumed_columns(driver_output, len(MODE_NUMBERS))

    python_series = python_projections(
        aligned,
        aa_modes,
        np.asarray(protein.masses, dtype=np.float64),
        reference,
    )
    official = projection_standard_deviations(
        aligned,
        aa_modes,
        np.asarray(protein.masses, dtype=np.float64),
        reference,
        scale=100.0,
    )
    n_common = min(len(python_series), len(plumed_series))
    if len(python_series) != len(plumed_series):
        print(
            f"Frame count differs: pyfresean {len(python_series)}, "
            f"plumed {len(plumed_series)}. Comparing the first {n_common}."
        )
    python_std, plumed_std = save_plot(
        OUTPUT,
        python_series[:n_common],
        plumed_series[:n_common],
        dt,
    )
    print("projection_standard_deviations (nm):", official)
    print("std of the plotted pyfresean series (nm):", python_std)
    print("std of the plumed driver series (nm):", plumed_std)
    print("metadynamics sigma, half of each std (nm):")
    print("  pyfresean", 0.5 * official)
    print("  plumed  ", 0.5 * plumed_std)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
