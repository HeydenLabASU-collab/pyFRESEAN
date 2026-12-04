#!/usr/bin/env python3
"""HEWL check of rigid-velocity removal.

Coarse-grains the solution HEWL trajectory, aligns each frame to the
first frame, and compares the zero-frequency FRESEAN modes with pure
translations and rotations. ``--remove-rigid`` subtracts rigid
translation and rotation before the analysis.

Plots are written under ``output/kept`` or ``output/removed`` next to
this file. The copies stored there are the full 0.1 ns trajectory
(10,001 frames). This is a reference script, not a pytest test.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
from pyfresean import Align, CoarseGrain, FRESEAN, RemoveRigidVelocity
from pyfresean.postprocess import mode_spectra
from pyfresean.transformations.rigid import _rigid_body_velocity

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_TOPOLOGY = (
    REPO
    / "examples"
    / "input_data"
    / "MD-HEWL-303K"
    / "output"
    / "topol_prot.tpr"
)
DEFAULT_TRAJECTORY = (
    REPO
    / "examples"
    / "input_data"
    / "MD-HEWL-303K"
    / "output"
    / "sample-NPT_prot_pbc.trr"
)
DEFAULT_OUTPUT = HERE / "output"

RIGID_LABELS = ("Tx", "Ty", "Tz", "Rx", "Ry", "Rz")
DETAIL_MODES = (1, 2, 7, 8)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--topology", type=Path, default=DEFAULT_TOPOLOGY)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Default: output/kept or output/removed next to this file.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--stop",
        type=int,
        default=None,
        help="Last frame, exclusive. Default: end of the trajectory.",
    )
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--n-corr", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Frame spacing in ps. Default: spacing read from the trajectory.",
    )
    parser.add_argument("--cpus", type=int, default=None)
    parser.add_argument(
        "--remove-rigid",
        action="store_true",
        help="Subtract rigid translation and rotation from the velocities before FRESEAN.",
    )
    return parser.parse_args()


def cpu_count(requested):
    if requested is not None:
        return requested
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def frame_spacing_ps(universe, step):
    universe.trajectory[0]
    t0 = float(universe.trajectory.time)
    universe.trajectory[step]
    t1 = float(universe.trajectory.time)
    spacing = (t1 - t0) / step
    if spacing <= 0:
        raise RuntimeError(f"non-positive trajectory spacing: {spacing}")
    return spacing


def pure_rigid_vectors(positions, masses):
    """Unit mass-weighted translations and Cartesian rotations about the COM."""
    weights = np.asarray(masses, dtype=np.float64)
    coords = np.asarray(positions, dtype=np.float64)
    sqrt_m = np.sqrt(weights)
    relative = coords - np.average(coords, axis=0, weights=weights)
    vectors = []
    for axis in range(3):
        velocity = np.zeros_like(coords)
        velocity[:, axis] = 1.0
        weighted = (sqrt_m[:, None] * velocity).ravel()
        vectors.append(weighted / np.linalg.norm(weighted))
    for axis in range(3):
        omega = np.zeros(3, dtype=np.float64)
        omega[axis] = 1.0
        velocity = np.cross(omega, relative)
        weighted = (sqrt_m[:, None] * velocity).ravel()
        norm = np.linalg.norm(weighted)
        if norm == 0:
            raise RuntimeError(f"rotation about axis {axis} has no extent")
        vectors.append(weighted / norm)
    return np.vstack(vectors)


def rigid_fraction(mode, positions, masses):
    """Fraction of one mass-weighted mode removed by ``_rigid_body_velocity``."""
    sqrt_m = np.sqrt(np.asarray(masses, dtype=np.float64))
    velocity = mode.reshape(-1, 3) / sqrt_m[:, None]
    rigid = _rigid_body_velocity(positions, velocity, masses)
    weighted = (sqrt_m[:, None] * rigid).ravel()
    # ``rigid`` is the mass-weighted projection, so its squared norm is the
    # fraction of this unit mode that RemoveRigidVelocity would subtract.
    return float(np.dot(weighted, weighted))


def save_figure(
    path, freqs, spectra, mode_numbers, overlap, rigid_fraction, title
):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    colors = ("#1b4f72", "#148f77", "#b9770e", "#922b21")
    for spectrum, number, color in zip(spectra, mode_numbers, colors):
        axes[0].plot(freqs, spectrum, color=color, label=f"mode {number}")
    axes[0].set_xlim(0, 200)
    axes[0].set_xlabel(r"frequency (cm$^{-1}$)")
    axes[0].set_ylabel("mode VDoS")
    axes[0].set_title(title)
    axes[0].legend(frameon=False)

    shown = np.abs(overlap)
    image = axes[1].imshow(shown, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axes[1].set_xticks(np.arange(shown.shape[1]))
    axes[1].set_xticklabels([str(i) for i in range(1, shown.shape[1] + 1)])
    axes[1].set_yticks(np.arange(len(RIGID_LABELS)))
    axes[1].set_yticklabels(RIGID_LABELS)
    axes[1].set_xlabel("eigenmode")
    axes[1].set_title(r"$|\langle$pure motion $|$ mode$\rangle|$")
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            axes[1].text(
                j,
                i,
                f"{shown[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if shown[i, j] > 0.55 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

    # Companion bar chart of how much of each mode is rigid motion.
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    indices = np.arange(1, len(rigid_fraction) + 1)
    colors = ["#1b4f72" if n <= 6 else "#922b21" for n in indices]
    ax.bar(indices, rigid_fraction, color=colors)
    ax.set_xlabel("eigenmode")
    ax.set_ylabel("rigid-body fraction")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(indices)
    ax.set_title("Mass-weighted rigid content (blue: modes 1-6)")
    fig.tight_layout()
    fig.savefig(path.with_name("rigid_fraction.png"), dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    if args.output is None:
        args.output = DEFAULT_OUTPUT / (
            "removed" if args.remove_rigid else "kept"
        )
    for path in (args.topology, args.trajectory):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    n_cpus = cpu_count(args.cpus)

    universe = mda.Universe(str(args.topology), str(args.trajectory))
    dt = (
        args.dt
        if args.dt is not None
        else frame_spacing_ps(universe, args.step)
    )
    n_frames = len(
        range(
            *slice(args.start, args.stop, args.step).indices(
                len(universe.trajectory)
            )
        )
    )
    print(
        f"Protein frames {args.start}:{args.stop}:{args.step} "
        f"({n_frames} frames, dt={dt:g} ps), {n_cpus} CPUs"
    )

    cg, universe_cg = CoarseGrain.cg_universe(
        universe,
        select="protein",
        start=args.start,
        stop=args.stop,
        step=args.step,
        output_cg_topology=None,
        output_cg_trajectory=None,
        in_memory=True,
        parallel={"frame_mapping": {"n_workers": min(n_cpus, 4), "chunk": 512}},
    )
    universe_cg.trajectory[0]
    reference = universe_cg.atoms.positions.copy()
    masses = universe_cg.atoms.masses.copy()
    transforms = [
        Align(
            universe_cg.atoms,
            reference_positions=reference,
            place_com_in_box=False,
        )
    ]
    if args.remove_rigid:
        transforms.append(RemoveRigidVelocity(universe_cg.atoms))
    universe_cg.trajectory.add_transformations(*transforms)

    analysis = FRESEAN(
        universe_cg,
        select="all",
        n_constraints=int(cg.mapping.n_constraints),
        n_corr=args.n_corr,
        dt=dt * args.step,
        sigma=args.sigma,
        parallel={
            "velocity_fft": {"n_jobs": 1, "omp_threads": n_cpus},
            "corr_matrix": {"n_jobs": n_cpus, "omp_threads": 1},
            "eigen": {"n_jobs": 1, "omp_threads": n_cpus},
        },
    )
    # One diagonalization, at 0 cm^-1. The correlation matrix is still
    # built at every frequency so the mode spectra can be compared.
    analysis.run(compute_modes=[0.0], verbose=True, benchmark=True)
    print("FRESEAN timings (s):", analysis.benchmark)

    modes = analysis.results.eigenvectors[0]
    generators = pure_rigid_vectors(reference, masses)
    n_show = 8
    overlap = generators @ modes[:n_show].T
    fractions = np.array(
        [rigid_fraction(modes[i], reference, masses) for i in range(n_show)]
    )
    detail_index = [number - 1 for number in DETAIL_MODES]
    spectra = mode_spectra(analysis.results.corr_matrix, modes[detail_index])

    figure = args.output / "modes_1_2_vs_7_8.png"
    kept = "removed" if args.remove_rigid else "kept"
    save_figure(
        figure,
        analysis.results.freqs,
        spectra,
        DETAIL_MODES,
        overlap,
        fractions,
        title=f"Zero-frequency modes, rigid velocity {kept}",
    )
    print(f"Wrote {figure}")
    print(f"Wrote {figure.with_name('rigid_fraction.png')}")


if __name__ == "__main__":
    main()
