"""Write ``examples/05_CG-pcna-symmetry-adapted.ipynb`` from source cells.

Kept as a script so the notebook text lives in version control in a
diff-friendly form; run it after editing the cells below, then execute
the notebook on the PCNA data (see ``examples/input_data/MD-PCNA-CG/``)
and commit the executed notebook.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "05_CG-pcna-symmetry-adapted.ipynb"
)

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Symmetry-adapted FRESEAN of the PCNA trimer (coarse-grained, C$_3$)

PCNA is a homotrimeric DNA sliding clamp with three-fold rotational symmetry (point group
**C$_3$**). This notebook runs FRESEAN on a coarse-grained (CG) PCNA trajectory **with
symmetry adaptation**: every mode gets an irrep label, the $E$ pairs come out exactly
degenerate, and $\varepsilon(\omega)$ reports how far the sampled dynamics are from
three-fold symmetry.

**The method in five lines.** FRESEAN diagonalizes the frequency-resolved, mass-weighted
velocity correlation matrix $\tilde{\mathbf C}(\omega)$ ($3N \times 3N$, $N$ beads). A group
operation $g$ acts on the $3N$ velocity components as
$\mathbf D(g) = \mathbf T(g) \otimes \mathbf R(g)$: a permutation of the beads times the
spatial rotation. If the ensemble is symmetric, $\tilde{\mathbf C}$ commutes with every
$\mathbf D(g)$ and one geometry-only basis $\mathbf S$ block-diagonalizes it at every
frequency:

$$
\mathbf S^{\dagger}\, \mathcal A[\tilde{\mathbf C}(\omega)]\, \mathbf S
  = \bigoplus_\Gamma \big( \mathbf I_{d_\Gamma} \otimes \bar{\mathbf c}_\Gamma(\omega) \big),
\qquad
\mathcal A[\tilde{\mathbf C}] = \frac{1}{|G|} \sum_{g \in G} \mathbf D(g)\, \tilde{\mathbf C}\, \mathbf D(g)^{\mathsf T},
\qquad
\varepsilon^2 = 1 - \frac{\lVert \mathcal A[\tilde{\mathbf C}] \rVert_F^2}{\lVert \tilde{\mathbf C} \rVert_F^2}.
$$

$\Gamma$ runs over the irreps ($A$, and the two-dimensional $E$ for C$_3$), $d_\Gamma$ is the
number of degenerate partners, $\mathcal A$ is the group average (the exactly symmetric
part of $\tilde{\mathbf C}$), and $\varepsilon$ is the fraction of $\tilde{\mathbf C}$ that
$\mathcal A$ discards. The symmetry-adapted modes are the eigenvectors of
$\mathcal A[\tilde{\mathbf C}(\omega)]$, found block by block. For PCNA the ring-opening
motions live in $E$; its two partners $(a, b)$ are biased through the rotation-invariant
$|z| = \sqrt{a^2 + b^2}$ so the three equivalent open states are treated alike.

**Data.** The notebook reads a coarse-grained trajectory; it never needs an all-atom one.
FRESEAN wants velocities every ~0.02 ps, which as an all-atom `.trr` would be about 95 GB
per nanosecond for PCNA in water. `input_data/MD-PCNA-CG/run-slurm.sh` avoids that file:
the running simulation streams the protein through IMDv3 and `make-cg.py` coarse-grains
each frame as it arrives, so only the bead trajectory (36 GB for 20 ns) is written. The
stream can be read only once, which is why it is turned into bead files first and analysed
here afterwards. The CG files are not in the repository; `input_data/MD-PCNA-CG/README.md`
says how to generate or link them. `PCNA_DATA` and the other environment variables in the
next cell let `run-notebook-slurm.sh` execute the notebook unattended.
""")

# --------------------------------------------------------------------------- #
md(r"""
## Setup — paths and analysis parameters

**Takeaway:** the correlation matrix alone needs $n_\mathrm{corr}(3N)^2 \times 8$ bytes (16.5 GB for PCNA at 100 bins) — size the job from the estimate printed below, not from the frame count.

- **`DATA`** — directory with the CG reference structure, the CG trajectory (with
  velocities) and a mass table. Override with `PCNA_DATA=/path/to/dir`.
- **`N_CHAINS`** — 3 for PCNA. Beads must be *chain-major* (all beads of chain A, then
  chain B, then chain C) with the same internal order in each chain, or carry a per-chain
  `segid`; `COPIES_BY` selects which.
- **`START` / `STOP` / `STEP`** — frame window (`PCNA_STOP=all` uses every frame). The
  window is trimmed slightly at its end (well under 1 %) to a length with only small prime factors,
  because the Fourier transforms are several times slower otherwise (see the next cell). The
  memory footprint is printed below: $3N \times n_\mathrm{frames} \times 8$ bytes for the
  velocities, the same again for their spectra, and $n_\mathrm{corr} \times (3N)^2 \times 8$
  bytes for the correlation matrix. With 1 512 beads and `N_CORR = 100` that is 16.5 GB for
  the matrix plus 72 GB for 1 000 000 frames (the velocities are freed after the FFT).
  Run time is dominated by the correlation build, $\propto (3N)^2\, n_\mathrm{frames} \log
  n_\mathrm{frames}$: about 40 min per 50 000 frames on 8 threads for PCNA, and about 13 h
  for 1 000 000 frames on 32 (`PCNA_THREADS`, default = the Slurm allocation).
- **`N_CORR`, `DT`, `SIGMA`** — FRESEAN spectral parameters (match the lab's C-code run so
  that the comparison at the end is like for like). `DT` is the time between frames; the
  streamed bead trajectory does not store frame times, so it must equal `IMD-nst × dt` of
  the simulation (10 × 0.002 ps = 0.02 ps with the supplied `input.mdp`).
- **`MODE_FREQS`** — wavenumbers (cm$^{-1}$) at which modes are diagonalized; $\varepsilon$
  is computed at every bin regardless.
- **`REMOVE_RIGID`** — `True` (default) to subtract centre-of-mass translation and rotation
  per frame in pyFRESEAN, as needed for beads streamed from a simulation; `False`
  (`PCNA_REMOVE_RIGID=0`) if the trajectory already has them removed.
""")
code(r"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np

from pyfresean import Align, FRESEAN, RemoveRigidVelocity
from pyfresean.symmetry import (
    cyclic_basis,
    load_basis,
    symmetry_adapted_modes,
    symmetry_epsilon,
)
from pyfresean.postprocess import (
    irrep_cv_lines,
    mode_spectra,
    plot_spectra,
    projection_standard_deviations,
    write_plumed_irrep_projection_input,
    write_plumed_metad_input,
    write_plumed_mode_input,
)

DATA = Path(os.environ.get("PCNA_DATA", "input_data/MD-PCNA-CG"))
OUTPUT_DATA = Path(os.environ.get("PCNA_OUTPUT", "output_data/MD-PCNA-CG"))
OUTPUT_DATA.mkdir(parents=True, exist_ok=True)

REFERENCE = DATA / "ref-cg.gro"       # CG reference structure (the frame of the analysis)
TRAJECTORY = DATA / "traj-cg.trr"     # CG trajectory with velocities
MASSES = DATA / "topol-cg.mtop"       # bead masses: FRESEAN .mtop, or a .npy array, or a .tpr
N_CHAINS = 3
COPIES_BY = "chain-major"             # "chain-major" or "segid"

START = 0
_stop = os.environ.get("PCNA_STOP", "all")          # frame count, or "all"
STOP = None if _stop.lower() in ("all", "0", "") else int(_stop)
STEP = 1
# threads for the correlation build / FFT / eigen (the Slurm allocation by default)
N_THREADS = int(os.environ.get("PCNA_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "8")))

N_CORR = 100       # frequency bins (the lab's C-code matrix for PCNA uses 100)
DT = float(os.environ.get("PCNA_DT", 0.02))   # ps between consecutive frames
SIGMA = 10.0       # cm^-1 Gaussian broadening
N_CONSTRAINTS = 0  # solution-phase CG beads

MODE_FREQS = [0.0, 10.0, 25.0, 50.0]   # cm^-1 at which to diagonalize
REMOVE_RIGID = bool(int(os.environ.get("PCNA_REMOVE_RIGID", "1")))
MAX_FREQ_PLOT = 150.0

# optional, for the cross-check at the end against the lab's existing analysis
C_MATRIX = DATA / "matrix_cg.mmat"               # FRESEAN C-code correlation matrix
BACKEND_BASIS = DATA / "pointgroup" / "basis.npz" # basis.npz written by the point-group backend

for path in (REFERENCE, TRAJECTORY):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. See input_data/MD-PCNA-CG/README.md for how to generate "
            "the CG PCNA files or point PCNA_DATA at an existing set."
        )
print(f"data directory: {DATA.resolve()}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 1. Load the coarse-grained trajectory, masses and chains

**Takeaway:** FRESEAN is mass-weighted, so bead masses must be supplied explicitly; the split into three chains is the only symmetry input the user makes.

The CG files are written by `make-cg.py` from the simulation's IMDv3 stream (or come from
the lab's FRESEAN C-code tool chain, see the README). The `.gro` reference carries no
masses, so the bead masses are supplied explicitly.
The small reader below handles the FRESEAN `.mtop` format; a `.npy` array or a `.tpr`
with masses also works.
""")
code(r"""
def read_mtop(path):
    '''FRESEAN .mtop -> masses (one per bead, in bead order).'''
    masses, nrep = [], 1
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        f = lines[i].split()
        if f and f[0] == "[molecule]":
            nrep = int(f[1])
        elif f and f[0] == "[atoms]":
            nat = int(f[1])
            block = [float(lines[i + j].split()[1]) for j in range(1, nat + 1)]
            masses.extend(block * nrep)
            i += nat
        i += 1
    return np.asarray(masses, dtype=np.float64)


u = mda.Universe(str(REFERENCE), str(TRAJECTORY))
beads = u.atoms
N = beads.n_atoms

if MASSES.suffix == ".mtop":
    beads.masses = read_mtop(MASSES)
elif MASSES.suffix == ".npy":
    beads.masses = np.load(MASSES)
elif MASSES.suffix == ".tpr":
    beads.masses = mda.Universe(str(MASSES)).atoms.masses
else:
    raise ValueError(f"unsupported mass source {MASSES}")
if beads.masses.size != N or np.any(beads.masses <= 0):
    raise ValueError("masses must be positive and one per bead")

def fft_friendly(n):
    '''Largest length <= n whose only prime factors are 2, 3 and 5.'''
    while n > 1:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            break
        n -= 1
    return n


# FRESEAN Fourier-transforms series of n_frames points once per pair of degrees of
# freedom, and the cost of that depends strongly on the prime factors of n_frames.
# A streamed run has one frame more than a round number (the frame at step 0):
# 1 000 001 = 101 x 9901 makes the correlation build about 5x slower than 1 000 000.
# So the window is trimmed at its end to the nearest FFT-friendly length.
n_frames_total = len(u.trajectory)
n_window = len(range(n_frames_total)[START:STOP:STEP])
n_use = fft_friendly(n_window)
STOP_USED = START + n_use * STEP
dof = 3 * N
mem_gb = (2 * dof * n_use * 8 + N_CORR * dof * dof * 8) / 1e9
print(f"beads: {N}  (3N = {dof});  total mass {beads.masses.sum():.1f} u")
print(f"frames: {n_frames_total} in file, window [{START}:{STOP}:{STEP}] -> {n_window}, using {n_use}")
if n_use != n_window:
    print(f"  ({n_window - n_use} trailing frame(s) dropped for an FFT-friendly length)")
print(f"estimated peak memory for FRESEAN: ~{mem_gb:.1f} GB")

if COPIES_BY == "segid":
    segids = list(dict.fromkeys(beads.segids))
    copies = [beads.select_atoms(f"segid {s}") for s in segids]
else:
    if N % N_CHAINS:
        raise ValueError(f"{N} beads do not split into {N_CHAINS} equal chains")
    nb = N // N_CHAINS
    copies = [beads[c * nb:(c + 1) * nb] for c in range(N_CHAINS)]
print("beads per chain:", [c.n_atoms for c in copies])
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. The C$_3$ symmetry-adapted basis

**Takeaway:** the axis and the chain correspondence are read off the reference structure and reported; a fitted angle far from 120° or a large RMS deviation means the chains or the frame are wrong — fix that before analysing any dynamics.

`cyclic_basis` builds $\mathbf S = \boldsymbol{\mathcal R}\,(\mathbf T_3 \otimes \mathbf I_3)$:
the unitary discrete Fourier matrix $\mathbf T_3$ over the chain index, with the rotation
$\mathbf R_p = \mathbf R(\hat{\mathbf n}, 2\pi p/3)$ attached to chain $p$. The axis
$\hat{\mathbf n}$ is **fitted from the reference structure**: the three images of every bead
lie in a plane perpendicular to the axis, so $\hat{\mathbf n}$ is the direction that
minimizes $\sum_{p,u} |(\mathbf x_{pu} - \mathbf c_u)\cdot\hat{\mathbf n}|^2$ over all orbits
(with $\mathbf c_u$ the orbit centroid). The summary printed by the call reports the axis,
the fitted chain-0 → chain-1 rotation angle (ideally 120°) and the RMS deviation of the
reference from exact symmetry; both numbers tell you whether the chain assignment and
the frame are right **before** any dynamics are analysed.

The basis must be built in the frame in which the correlation matrix is computed, so the
reference positions used here are also the `Align` target in the next section.
""")
code(r"""
u.trajectory[0]
ref_positions = beads.positions.copy()

basis = cyclic_basis(beads, copies, reference_positions=ref_positions)

axis = basis.meta["axis"]
print()
print("C3 axis used for S (reference frame):", np.array2string(axis, precision=4),
      f"[{basis.meta['axis_source']}]")
print(f"RMS deviation of the reference from exact C3 symmetry: {basis.meta['geometry_rmsd']:.3f} Å")
""")

# --------------------------------------------------------------------------- #
md(r"""
### The same basis from the general point-group library

`cyclic_basis` is the closed-form C$_n$ construction. For every other point group
($D_n$, $T$, $O$, $I$, …) pyFRESEAN hands the construction to the point-group backend:
`build_basis` loads the stored irrep slices for the group, places the group on the
reference (frame rotation $K$ plus the bead permutation of every operation) and assembles
$\mathbf S$ orbit by orbit. For an ideal structure the placement is found by
nearest-neighbour matching; a protein reference deviates from exact symmetry by Ångströms
(PCNA: 0.9 Å RMS, up to 7 Å for single beads), so here the placement is taken from the
chain layout instead (`copies=`), exactly as the lab's pipeline does with chain-major
beads. For C$_3$ both routes must span the same $A$ and $E$ subspaces; the cell checks that
through the isotypic projectors $\mathbf P_\Gamma = \mathbf S_\Gamma \mathbf S_\Gamma^{\dagger}$,
which do not depend on the arbitrary choices inside each block. Skipped when the backend
is not importable (`SYMMETRY_LIBRARY_PATH=<clone>`).
""")
code(r"""
from pyfresean.symmetry import build_basis
from pyfresean.symmetry.pointgroup import import_pointgroup_backend


def isotypic_projector(b, label):
    blk = b.block(label)
    if blk.complex_pair:
        cols = blk.complex_sector(b.S)
        p = cols @ cols.conj().T
        return np.real(p + p.conj())
    cols = b.S[:, blk.columns]
    return np.real(cols @ cols.conj().T)


LIBRARY_DIR = os.environ.get("SYMMETRY_LIBRARY_DIR")   # e.g. <clone>/05-PoGroSym/library
try:
    import_pointgroup_backend()
except ImportError as exc:
    print("point-group backend not importable; skipping:", exc)
    library_basis = None
else:
    library_basis = build_basis(
        beads, "C3", copies=copies, reference_positions=ref_positions,
        library_dir=LIBRARY_DIR, verbose=True,
    )
    for label in ("A", "E"):
        p_cyc, p_lib = isotypic_projector(basis, label), isotypic_projector(library_basis, label)
        print(f"{label}: |P_cyclic - P_library|_F / |P|_F = "
              f"{np.linalg.norm(p_cyc - p_lib) / np.linalg.norm(p_cyc):.2e}")
    lib_axis = library_basis.meta["elements"][0].axis
    print(f"angle between the cyclic-basis axis and the library frame's C3 axis: "
          f"{np.degrees(np.arccos(np.clip(abs(axis @ lib_axis), -1, 1))):.3f} deg")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. Run FRESEAN with symmetry adaptation

**Takeaway:** `symmetry=` changes only the eigen step; the correlation matrix and the VDoS are exactly those of a plain run.

`Align` superimposes every frame on the reference (the frame of $\mathbf S$);
`RemoveRigidVelocity` optionally subtracts rigid-body translation and rotation. The
`symmetry=` argument changes only the eigen step: the velocity FFT, the correlation matrix
and the VDoS are exactly those of a plain FRESEAN run.

Modes are diagonalized at `MODE_FREQS`; the full correlation matrix is kept so that
$\varepsilon(\omega)$ and per-mode spectra can be computed at every bin afterwards.
""")
code(r"""
transforms = [Align(beads, reference_positions=ref_positions, place_com_in_box=False)]
if REMOVE_RIGID:
    transforms.append(RemoveRigidVelocity(beads))
u.trajectory.add_transformations(*transforms)

analysis = FRESEAN(
    u,
    select="all",
    n_constraints=N_CONSTRAINTS,
    n_corr=N_CORR,
    dt=DT,
    sigma=SIGMA,
    symmetry=basis,
    parallel={
        "velocity_fft": {"n_jobs": 1, "omp_threads": N_THREADS},
        "corr_matrix": {"n_jobs": N_THREADS, "omp_threads": 1},   # tile pool: scales ~linearly
        "eigen": {"n_jobs": 1, "omp_threads": N_THREADS},
    },
)
analysis.run(start=START, stop=STOP_USED, step=STEP, compute_modes=MODE_FREQS, benchmark=True)

res = analysis.results
print(f"T = {res.avg_temperature:.1f} K")
print("mode bins (cm^-1):", np.round(res.mode_freqs, 2))
print("eigenvalues shape:", res.eigenvalues.shape, " irreps:", np.unique(res.mode_irreps))
print({k: round(v, 1) for k, v in analysis.benchmark.items()})
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Symmetry deviation $\varepsilon(\omega)$

**Takeaway:** one number per frequency for how non-symmetric the sampled matrix is; small at low $\omega$ (well-sampled collective motion), growing with $\omega$ and shrinking with trajectory length.

$\varepsilon$ at every frequency bin, from the stored correlation matrix. Expect it to be
smallest at low frequency (where the slow, collective motions are sampled many times
over) and to rise with $\omega$. For reference, the lab's point-group pipeline on the
C-code matrix of the full 1 000 000-frame trajectory gives $\varepsilon(0) = 0.17$, rising to
$\approx 0.28$ at the top of the window; a shorter window gives larger values.
""")
code(r"""
eps = symmetry_epsilon(res.corr_matrix, basis)
np.save(OUTPUT_DATA / "epsilon_vs_freq.npy", np.column_stack([res.corr_freqs, eps]))

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(res.corr_freqs, eps, "-o", ms=3)
ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
ax.set_ylabel(r"$\varepsilon(\omega)$")
ax.set_xlim(0, MAX_FREQ_PLOT)
ax.set_ylim(0, 1)
ax.set_title("Symmetry deviation of the PCNA correlation matrix")
plt.tight_layout()
plt.show()
print("epsilon at the mode bins:", {float(f): round(float(e), 4) for f, e in zip(res.mode_freqs, res.symmetry_epsilon)})
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5. Modes by irrep at $\omega = 0$

**Takeaway:** every mode is labelled; $E$ eigenvalues come in exactly degenerate pairs; the leading $A$ mode and $E$ pair are the biasing candidates.

`results.eigenvalues` are sorted over *all* modes at each bin; `results.mode_irreps`,
`mode_degenerate` and `mode_multiple` say which irrep, which partner ($\mu$), and which
rank inside the irrep each mode is. $E$ eigenvalues appear twice (the pair $(a, b)$), and
`mode_multiple` pairs them up. The zero-frequency bin is the configurational channel —
its leading eigenvalues are the diffusive growth rates used for biasing.
""")
code(r"""
k0 = int(np.argmin(np.abs(res.mode_freqs - 0.0)))
irr, deg, mult, vals = (res.mode_irreps[k0], res.mode_degenerate[k0],
                        res.mode_multiple[k0], res.eigenvalues[k0])

print(f"bin {k0}: {res.mode_freqs[k0]:.2f} cm^-1,  epsilon = {res.symmetry_epsilon[k0]:.4f}")
print(f"{'rank':>4} {'irrep':>5} {'mu':>2} {'eigenvalue':>14}")
for i in range(12):
    print(f"{i + 1:4d} {irr[i]:>5} {deg[i]:2d} {vals[i]:14.4f}")

n_top = 8
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for label, color in (("A", "tab:blue"), ("E", "tab:red")):
    sel = (irr == label) & (mult < n_top) & (deg == 0)
    ax.plot(mult[sel] + 1, vals[sel], "o-", color=color, label=f"{label} (d = {basis.block(label).degeneracy})")
ax.set_xlabel("rank within irrep")
ax.set_ylabel(r"eigenvalue of $\mathcal{A}[\tilde{C}(0)]$")
ax.set_title(r"Leading symmetry-adapted eigenvalues at $\omega = 0$")
ax.legend()
plt.tight_layout()
plt.show()

a_top = int(np.flatnonzero(irr == "A")[0])
e_pair = [int(i) for i in np.flatnonzero((irr == "E") & (mult == 0))]
assert len(e_pair) == 2, e_pair
print("top A mode index:", a_top, " top E pair indices:", e_pair,
      " E partners degenerate:", np.isclose(vals[e_pair[0]], vals[e_pair[1]]))
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5b. What symmetry adaptation changed: plain vs symmetry-adapted modes

**Takeaway:** plain FRESEAN modes are unlabelled mixtures of irreps and the would-be
$E$ pairs come out split and arbitrarily rotated; symmetry adaptation re-partitions the
*same* total (the trace is preserved) into labelled, exactly degenerate modes.

The plain eigenvectors $\mathbf v_k$ of $\tilde{\mathbf C}(0)$ are projected onto the
isotypic subspaces, $p_A(k) = \lVert \mathbf P_A \mathbf v_k \rVert^2$ and $p_E = 1 - p_A$:
how pure each plain mode is. The two plain eigenvalues closest to the $E_1$ pair show the
$O(\varepsilon)$ splitting that symmetry adaptation removes, and the overlap matrix
$|\mathbf v_k \cdot \mathbf w_l|$ between the leading plain and symmetry-adapted modes shows
which plain mode corresponds to which labelled mode.
""")
code(r"""
k_corr = int(np.argmin(np.abs(res.corr_freqs - res.mode_freqs[k0])))
c0 = res.corr_matrix[k_corr]
plain_vals, plain_vecs = np.linalg.eigh(c0)
order = np.argsort(plain_vals)[::-1]
plain_vals, plain_vecs = plain_vals[order], plain_vecs[:, order].T   # rows = modes

print(f"trace check: plain {plain_vals.sum():.6g}  symmetry-adapted {vals.sum():.6g}")

n_show = 20
p_a = isotypic_projector(basis, "A")
purity_a = np.einsum("ki,ij,kj->k", plain_vecs[:n_show], p_a, plain_vecs[:n_show])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.bar(np.arange(1, n_show + 1), purity_a, color="tab:blue", label="A content")
ax.bar(np.arange(1, n_show + 1), 1 - purity_a, bottom=purity_a, color="tab:red", label="E content")
ax.set_xlabel("plain FRESEAN mode (rank)")
ax.set_ylabel("irrep content")
ax.set_ylim(0, 1)
ax.set_title(r"Irrep purity of plain modes at $\omega = 0$")
ax.legend(loc="lower right")

ax = axes[1]
w = res.eigenvectors[k0][:n_show]
overlap = np.abs(plain_vecs[:n_show] @ w.T)
im = ax.imshow(overlap, cmap="Greys", vmin=0, vmax=1, origin="lower")
ax.set_xlabel("symmetry-adapted mode (rank)")
ax.set_ylabel("plain mode (rank)")
ax.set_xticks(range(n_show)); ax.set_xticklabels([f"{l}{m + 1}" for l, m in zip(irr[:n_show], mult[:n_show])], rotation=90, fontsize=7)
ax.set_yticks(range(0, n_show, 2)); ax.set_yticklabels(range(1, n_show + 1, 2))
ax.set_title(r"$|v_k \cdot w_l|$")
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

# the E1 pair: the two plain modes that overlap it most are split in eigenvalue
# and rotated inside the pair; their span should still be (mostly) the E1 span
e1_val = vals[e_pair[0]]
w_pair = res.eigenvectors[k0][e_pair]
overlap_pair = np.sum((plain_vecs @ w_pair.T) ** 2, axis=1)   # per plain mode
near = np.argsort(overlap_pair)[::-1][:2]
span = overlap_pair[near].sum() / 2.0
print(f"E1 symmetry-adapted eigenvalue: {e1_val:.6g} (x2, exactly degenerate)")
print(f"plain modes overlapping E1 most: ranks {near[0] + 1} and {near[1] + 1}, eigenvalues "
      f"{plain_vals[near[0]]:.6g}, {plain_vals[near[1]]:.6g} "
      f"(split {abs(plain_vals[near[0]] - plain_vals[near[1]]) / e1_val:.1%})")
print(f"fraction of those two plain modes lying in the E1 pair: {span:.3f}")
purity = np.maximum(purity_a, 1.0 - purity_a)
print(f"irrep purity of the top {n_show} plain modes: {np.mean(purity > 0.9):.0%} above 0.9, "
      f"least pure = rank {int(np.argmin(purity)) + 1} at {purity.min():.2f}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 6. Per-mode spectra of the leading $A$ mode and $E$ pair

**Takeaway:** where each motion lives in frequency; the two $E$ partners must agree to within $\varepsilon$, a free convergence check.

Projecting the full correlation matrix onto a fixed mode,
$g_k(\omega) = \mathbf v_k^{\mathsf T} \tilde{\mathbf C}(\omega) \mathbf v_k$, shows how much
of that motion lives at each frequency without re-running FRESEAN. The two $E$ partners
have identical spectra to within $\varepsilon$ — a free convergence check.
""")
code(r"""
modes_sel = [a_top] + e_pair
labels = [f"A1", f"E1 (a)", f"E1 (b)"]
spectra = mode_spectra(res.corr_matrix, res.eigenvectors[k0][modes_sel])

fig, ax = plt.subplots(figsize=(6.5, 3.8))
plot_spectra(res.corr_freqs, list(spectra), ax=ax, labels=labels,
             colors=["tab:blue", "tab:red", "tab:orange"], linestyles=["-", "-", "--"],
             xlim=(0, MAX_FREQ_PLOT), title="Per-mode spectra of the leading modes")
plt.tight_layout()
plt.show()
print("E partner spectra relative difference:",
      f"{np.linalg.norm(spectra[1] - spectra[2]) / np.linalg.norm(spectra[1]):.3f}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 7. PLUMED input: $A_1$ and the rotation-invariant $|z|$ of $E_1$

**Takeaway:** a ready-to-run two-dimensional metadynamics input on (symmetric, asymmetric) ring opening.

The three CG modes are written as `DIRECTION` records for `PCAVARS` (on the CG beads;
for an all-atom bias, backmap the CG modes to atoms first — `CoarseGrain.backmap_modes`
when the CG map was built with pyFRESEAN). `irrep_cv_lines` combines the two $E$
partners into $|z| = \sqrt{a^2 + b^2}$ with a `CUSTOM` action, and the metadynamics script
biases $(A_1, |z|)$ — the two-dimensional landscape that distinguishes a symmetric from
an asymmetric ring opening.
""")
code(r"""
cg_modes = [res.eigenvectors[k0][i].reshape(N, 3) for i in modes_sel]
mode_pdb = OUTPUT_DATA / "plumed-mode-input.pdb"
u.trajectory[0]
write_plumed_mode_input(beads, cg_modes, str(mode_pdb), scale=100.0)

projection_dat = OUTPUT_DATA / "plumed-irrep-projection.dat"
cv_names = write_plumed_irrep_projection_input(
    str(projection_dat), irr, deg, mult, modes_sel, reference=mode_pdb.name
)
lines, _ = irrep_cv_lines(irr, deg, mult, modes_sel)
print("collective variables:", cv_names)
print("\n".join(lines))

# Gaussian widths from the projection fluctuations over a subsample of frames
n_sample = min(2000, n_use)
sample_frames = np.linspace(START, START + (n_use - 1) * STEP, n_sample).astype(int)
positions = np.stack([beads.positions.copy() for _ in u.trajectory[sample_frames]])
fluct = projection_standard_deviations(positions, cg_modes, beads.masses, ref_positions, scale=100.0)
sigma_a = 0.5 * fluct[0]
sigma_z = 0.5 * np.sqrt(fluct[1] ** 2 + fluct[2] ** 2)
print("projection std (nm):", np.round(fluct, 4), " -> SIGMA:", (round(sigma_a, 4), round(sigma_z, 4)))

metad_dat = OUTPUT_DATA / "plumed-irrep-metadyn.dat"
write_plumed_metad_input(
    str(metad_dat), [sigma_a, sigma_z], timestep=0.002, reference=mode_pdb.name,
    args=cv_names, extra_lines=lines,
)
print(f"wrote {mode_pdb.name}, {projection_dat.name}, {metad_dat.name}")
print(metad_dat.read_text())
""")

# --------------------------------------------------------------------------- #
md(r"""
## 8. Cross-check against the lab's C-code matrix (optional)

**Takeaway:** the same block diagonalization on the C-code matrix with the backend's basis must reproduce the pipeline's numbers exactly; with `cyclic_basis` it shows how much two independent axis fits differ.

If the FRESEAN C-code matrix `matrix_cg.mmat` and the point-group backend's `basis.npz`
for the same system are available, the same block diagonalization can be run on slab 0
of that matrix. With the backend basis this reproduces the pipeline's report numbers
exactly (for the full-trajectory PCNA matrix: $\varepsilon(0) = 0.1695$, top $A$ eigenvalue
65 288.6, top $E$ eigenvalue 73 415.1 before normalization); with the `cyclic_basis` built
above it shows how much the two frame fits differ. The cell is skipped when the files are
absent.
""")
code(r"""
def read_mmat_slab(path, k):
    '''Slab k of a FRESEAN .mmat (Fortran unformatted records) as a (D, D) array.'''
    hdr = np.fromfile(path, dtype=np.int32, count=5)
    n_freq, d = int(hdr[1]), int(hdr[2])
    if k >= n_freq:
        raise IndexError(f"slab {k} of {n_freq}")
    off = 20 + k * (d * d * 8 + 8) + 4
    c = np.array(np.memmap(path, dtype=np.float64, mode="r", offset=off, shape=(d, d)))
    return 0.5 * (c + c.T)


if C_MATRIX.exists():
    c0 = read_mmat_slab(C_MATRIX, 0)
    print("C-code matrix slab 0:", c0.shape)
    own = symmetry_adapted_modes(c0, basis)
    print(f"cyclic_basis   : eps = {own.epsilon[0]:.4f}; top A {own.eigenvalues[0][own.irreps[0] == 'A'][0]:.1f}, "
          f"top E {own.eigenvalues[0][own.irreps[0] == 'E'][0]:.1f}")
    if BACKEND_BASIS.exists():
        backend_basis = load_basis(str(BACKEND_BASIS), group="C3")
        print(backend_basis.summary())
        theirs = symmetry_adapted_modes(c0, backend_basis)
        print(f"backend basis  : eps = {theirs.epsilon[0]:.4f}; top A {theirs.eigenvalues[0][theirs.irreps[0] == 'A'][0]:.1f}, "
              f"top E {theirs.eigenvalues[0][theirs.irreps[0] == 'E'][0]:.1f}")
        ang = np.degrees(np.arccos(np.clip(abs(axis @ backend_basis.meta['elements'][0].axis), -1, 1)))
        print(f"angle between the two fitted C3 axes: {ang:.3f} deg")
else:
    print("C-code matrix not available; skipping the cross-check.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 9. The leading modes on the beads

**Takeaway:** $A_1$ should look three-fold symmetric, the $E$ pair like two asymmetric deformations related by a 90° phase.

Arrows at every bead along the Cartesian displacement of the mode
(`cartesian_displacements` undoes the mass weighting). Requires `py3Dmol`
(`pip install "pyfresean[visualization]"`).
""")
code(r"""
try:
    from IPython.display import display
    from pyfresean.postprocess import cartesian_displacements, visualize_mode_displacement

    u.trajectory[0]
    for name, mode in zip(labels, cg_modes):
        disp = cartesian_displacements(mode, beads.masses)
        print(name)
        display(visualize_mode_displacement(beads, disp, animate=True, style="stick", max_length=4.0))
except ImportError as exc:
    print("visualization skipped:", exc)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT}")
