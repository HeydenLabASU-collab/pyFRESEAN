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

PCNA (proliferating cell nuclear antigen) is a homotrimeric DNA sliding clamp with
three-fold rotational symmetry, point group **C$_3$**. This notebook runs FRESEAN on a
coarse-grained (CG) PCNA trajectory **with symmetry adaptation**: the correlation
matrix is block-diagonalized by the irreducible representations (irreps) of C$_3$, every
mode gets an irrep label, and the symmetry-deviation $\varepsilon(\omega)$ tells how far
the sampled dynamics are from exact three-fold symmetry.

**What symmetry adaptation does.** FRESEAN builds the frequency-resolved, mass-weighted
velocity correlation matrix $\tilde{\mathbf C}(\omega)$ ($3N \times 3N$ for $N$ beads) and
diagonalizes it per frequency. A point-group operation $g$ acts on the $3N$ velocity
degrees of freedom as $\mathbf D(g) = \mathbf T(g) \otimes \mathbf R(g)$ — a permutation
$\mathbf T(g)$ of the beads times the spatial rotation $\mathbf R(g)$. If the ensemble is
invariant under the group, $\tilde{\mathbf C}(\omega)$ commutes with every $\mathbf D(g)$,
and a change of basis $\mathbf S$ (built from the geometry alone, the same at every
$\omega$) block-diagonalizes it:

$$
\mathbf S^{\dagger}\, \mathcal A[\tilde{\mathbf C}(\omega)]\, \mathbf S
  = \bigoplus_\Gamma \big( \mathbf I_{d_\Gamma} \otimes \bar{\mathbf c}_\Gamma(\omega) \big),
\qquad
\mathcal A[\tilde{\mathbf C}] = \frac{1}{|G|} \sum_{g \in G} \mathbf D(g)\, \tilde{\mathbf C}\, \mathbf D(g)^{\mathsf T},
$$

where $\Gamma$ runs over the irreps ($A$ and the two-dimensional $E$ for C$_3$),
$d_\Gamma$ is the dimension of $\Gamma$ (the number of degenerate partners that share every
eigenvalue) and $\mathcal A$ is the group average, the exactly symmetric part of
$\tilde{\mathbf C}$. The symmetry-adapted modes are the eigenvectors of
$\mathcal A[\tilde{\mathbf C}(\omega)]$, found block by block; what the group average
discards is measured by

$$
\varepsilon(\omega)^2 = 1 - \frac{\lVert \mathcal A[\tilde{\mathbf C}(\omega)] \rVert_F^2}{\lVert \tilde{\mathbf C}(\omega) \rVert_F^2},
$$

zero for an exactly symmetric matrix and growing with sampling noise and genuine symmetry
breaking. For PCNA the physically interesting ring-opening motions live in the $E$ irrep;
its two partners $(a, b)$ are combined into the rotation-invariant collective variable
$|z| = \sqrt{a^2 + b^2}$ for biasing, so that the three symmetry-equivalent open states are
biased equally.

**Data.** The CG trajectory and reference files are *not* in the repository (they are
gigabytes). `input_data/MD-PCNA-CG/README.md` explains how to produce your own from the
PCNA crystal structure (all-atom GROMACS MD → protein-only trajectory → pyFRESEAN
coarse-graining) or how to point this notebook at an existing CG trajectory. All paths and
sizes are set in the next cell; the environment variable `PCNA_DATA` overrides the data
directory so the notebook can be executed unattended (see `run-notebook-slurm.sh`).
""")

# --------------------------------------------------------------------------- #
md(r"""
## Setup — paths and analysis parameters

- **`DATA`** — directory with the CG reference structure, the CG trajectory (with
  velocities) and a mass table. Override with `PCNA_DATA=/path/to/dir`.
- **`N_CHAINS`** — 3 for PCNA. Beads must be *chain-major* (all beads of chain A, then
  chain B, then chain C) with the same internal order in each chain, or carry a per-chain
  `segid`; `COPIES_BY` selects which.
- **`START` / `STOP` / `STEP`** — frame window. The memory footprint is printed below:
  $3N \times n_\mathrm{frames} \times 8$ bytes for the velocities, the same again for their
  spectra, and $n_\mathrm{corr} \times (3N)^2 \times 8$ bytes for the correlation matrix.
  With 1 512 beads, `N_CORR = 100` and 200 000 frames this is about 30 GB.
- **`N_CORR`, `DT`, `SIGMA`** — FRESEAN spectral parameters (match the lab's C-code run so
  that the comparison at the end is like for like).
- **`MODE_FREQS`** — wavenumbers (cm$^{-1}$) at which modes are diagonalized; $\varepsilon$
  is computed at every bin regardless.
- **`REMOVE_RIGID`** — `True` to subtract centre-of-mass translation and rotation per frame
  in pyFRESEAN; `False` if the trajectory already has them removed.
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
STOP = int(os.environ.get("PCNA_STOP", 200_000))   # None = all frames
STEP = 1

N_CORR = 100       # frequency bins (the lab's C-code matrix for PCNA uses 100)
DT = float(os.environ.get("PCNA_DT", 0.02))   # ps between consecutive frames
SIGMA = 10.0       # cm^-1 Gaussian broadening
N_CONSTRAINTS = 0  # solution-phase CG beads

MODE_FREQS = [0.0, 10.0, 25.0, 50.0]   # cm^-1 at which to diagonalize
REMOVE_RIGID = bool(int(os.environ.get("PCNA_REMOVE_RIGID", "0")))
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

The CG files come from outside pyFRESEAN (the lab's FRESEAN C-code tool chain or
`CoarseGrain.cg_universe`, see the README), so the bead masses are supplied explicitly.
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

n_frames_total = len(u.trajectory)
n_use = ((n_frames_total if STOP is None else min(STOP, n_frames_total)) - START) // STEP
dof = 3 * N
mem_gb = (2 * dof * n_use * 8 + N_CORR * dof * dof * 8) / 1e9
print(f"beads: {N}  (3N = {dof});  total mass {beads.masses.sum():.1f} u")
print(f"frames: {n_frames_total} in file, using [{START}:{STOP}:{STEP}] -> {n_use}")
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
## 3. Run FRESEAN with symmetry adaptation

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
        "velocity_fft": {"n_jobs": 1, "omp_threads": 8},
        "corr_matrix": {"n_jobs": 8, "omp_threads": 1},
        "eigen": {"n_jobs": 1, "omp_threads": 8},
    },
)
analysis.run(start=START, stop=STOP, step=STEP, compute_modes=MODE_FREQS, benchmark=True)

res = analysis.results
print(f"T = {res.avg_temperature:.1f} K")
print("mode bins (cm^-1):", np.round(res.mode_freqs, 2))
print("eigenvalues shape:", res.eigenvalues.shape, " irreps:", np.unique(res.mode_irreps))
print({k: round(v, 1) for k, v in analysis.benchmark.items()})
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Symmetry deviation $\varepsilon(\omega)$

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
## 6. Per-mode spectra of the leading $A$ mode and $E$ pair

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
