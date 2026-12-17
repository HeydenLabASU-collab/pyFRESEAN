"""Write ``examples/06_propeller-symmetry-adapted.ipynb`` from source cells.

Kept as a script so the notebook text lives in version control in a
diff-friendly form; run it after editing the cells below, then execute
the notebook (it takes well under a minute) and commit the executed
notebook.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "06_propeller-symmetry-adapted.ipynb"
)

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Symmetry-adapted FRESEAN on a system with a known answer: the C$_n$ propellers

Notebook 05 applies symmetry adaptation to PCNA, where the right answer is not known in
advance. This notebook runs the same analysis on two toy molecules for which it is: a
**C$_3$ propeller** (6 beads) and a **C$_6$ propeller** (12 beads). Each is a ring of $n$
identical two-bead subunits joined by harmonic springs. They are

- **exactly symmetric and chiral**, so the point group is C$_n$ and nothing larger;
- **harmonic with no pre-stress**, so the normal modes and their irrep labels can be
  written down analytically (`reference_modes.txt`, produced by the generator script);
- **small**, so the whole trajectory is a 13 or 20 MB file that ships with the repository
  and the notebook runs in well under a minute.

The molecule translates and tumbles freely in the simulation, as a protein in solution
does. The check at the end is direct: the vibrational density of states, split by irrep,
must peak at the analytic frequencies of that irrep and nowhere else.

**Data.** `input_data/MD-propeller/C3/` and `C6/` hold the reference structure, topology,
analytic spectrum and a 1 ns trajectory (50 000 frames, 20 fs apart).
`input_data/MD-propeller/run.sh` regenerates them with plain GROMACS; no streaming is
involved, because a few beads write a small file. Set `PROPELLER=C6` (or edit `SYSTEM`
below) for the six-fold system.
""")

# --------------------------------------------------------------------------- #
md(r"""
## Setup — system and analysis parameters

- **`SYSTEM`** — `"C3"` or `"C6"`.
- **`N_CORR`, `DT`, `SIGMA`** — FRESEAN spectral parameters. `DT` is the time between
  frames (10 steps of 2 fs); with `N_CORR = 200` the correlation window is 4 ps and the
  frequency bins are 4.2 cm$^{-1}$ apart.
- **`REMOVE_RIGID`** — subtract rigid-body translation and rotation from the velocities of
  every frame, leaving the $3N - 6$ vibrations.
""")
code(r"""
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np

from pyfresean import Align, FRESEAN, RemoveRigidVelocity
from pyfresean.symmetry import cyclic_basis, symmetry_epsilon

SYSTEM = os.environ.get("PROPELLER", "C3")          # "C3" or "C6"
N_SUBUNITS = int(SYSTEM[1:])
DATA = Path(os.environ.get("PROPELLER_DATA", "input_data/MD-propeller")) / SYSTEM
OUTPUT_DATA = Path("output_data/MD-propeller") / SYSTEM
OUTPUT_DATA.mkdir(parents=True, exist_ok=True)

REFERENCE = DATA / "ref.gro"                # ideal, exactly symmetric geometry
TRAJECTORY = DATA / "traj.trr"              # positions and velocities, one frame per DT
TOPOLOGY = DATA / "topol.top"               # bead masses
ANALYTIC = DATA / "reference_modes.txt"     # harmonic normal modes with irrep weights

N_CORR = 200       # frequency bins
DT = 0.02          # ps between consecutive frames
SIGMA = 5.0        # cm^-1 Gaussian broadening
REMOVE_RIGID = True
MAX_FREQ_PLOT = 450.0

for path in (REFERENCE, TRAJECTORY, TOPOLOGY, ANALYTIC):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run input_data/MD-propeller/run.sh {N_SUBUNITS} to generate it."
        )
print(f"system: {SYSTEM}   data directory: {DATA.resolve()}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 1. Load the trajectory, masses and subunits

**Takeaway:** the only symmetry input is which beads form each subunit; here that is the
residue number.

The `.gro` reference carries no masses, so they are read from the topology. Each subunit
is one residue (an inner and an outer bead), and the subunits are listed in order around
the ring.
""")
code(r"""
u = mda.Universe(str(REFERENCE), str(TRAJECTORY))
beads = u.atoms
beads.masses = mda.Universe(str(TOPOLOGY), topology_format="ITP").atoms.masses
N = beads.n_atoms
copies = [beads.select_atoms(f"resid {j + 1}") for j in range(N_SUBUNITS)]
ref_positions = mda.Universe(str(REFERENCE)).atoms.positions.copy()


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


# the Fourier transforms are several times slower for a frame count with large prime
# factors, so trim the end of the trajectory to a friendly length (see notebook 05)
n_frames = len(u.trajectory)
n_use = fft_friendly(n_frames)
print(f"beads: {N} (3N = {3 * N}), mass {beads.masses[0]:.3f} u each")
print(f"subunits: {N_SUBUNITS} x {copies[0].n_atoms} beads")
print(f"frames: {n_frames} in file, using {n_use}  ({n_use * DT / 1000:.2f} ns)")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. The analytic answer

**Takeaway:** $3N - 6$ vibrations, each with a frequency and an irrep known before any
dynamics are analysed.

`build_ring.py` diagonalizes the mass-weighted Hessian of the ideal geometry and projects
every normal mode onto the irreps of C$_n$. The six zero-frequency modes are the rigid
translations and rotations; the rest are listed below. For C$_n$ the irreps are $A$
(invariant under the rotation), $B$ (sign change under the rotation, even $n$ only) and
the two-dimensional $E_k$, whose modes come in exactly degenerate pairs.
""")
code(r"""
header = [line for line in ANALYTIC.read_text().splitlines() if line.startswith("# mode")][0]
analytic_labels = header.split()[3:-2]                 # e.g. ['A', 'E1'] or ['A', 'E1', 'E2', 'B']
table = np.loadtxt(ANALYTIC)
vib = table[table[:, 1] > 1.0]                         # drop the six zero modes
analytic_freq = vib[:, 1]
analytic_irrep = np.array([analytic_labels[i] for i in np.argmax(vib[:, 2:], axis=1)])
assert np.allclose(np.max(vib[:, 2:], axis=1), 1.0, atol=1e-3), "every mode belongs to one irrep"

print(f"{len(analytic_freq)} vibrational modes (3N - 6 = {3 * N - 6})")
print(f"{'omega (cm^-1)':>14}  irrep  degeneracy")
for f in np.unique(np.round(analytic_freq, 3)):
    sel = np.isclose(analytic_freq, f, atol=2e-3)
    print(f"{f:14.2f}  {analytic_irrep[sel][0]:>5}  {int(sel.sum()):>5}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. The symmetry-adapted basis

**Takeaway:** the rotation axis and angle are read off the reference structure; for an
ideal structure the fitted angle is $360°/n$ and the deviation from exact symmetry is at
the rounding level of the `.gro` file.

`cyclic_basis` builds the unitary matrix $\mathbf S$ that block-diagonalizes any matrix
commuting with the C$_n$ operations, one block per irrep. It is built in the frame of the
reference structure, which is also the frame every trajectory frame is aligned to below.
""")
code(r"""
basis = cyclic_basis(beads, copies, reference_positions=ref_positions)
labels = [block.label for block in basis.blocks]
print()
print("irreps of the basis:", labels)
print(f"deviation of the reference from exact symmetry: {basis.meta['geometry_rmsd']:.4f} Å")

# the generator calls the single E irrep of C3 'E1'; the basis calls it 'E'
to_basis_label = {a: (a if a in labels else "E") for a in analytic_labels}
assert set(to_basis_label.values()) == set(labels), (to_basis_label, labels)
analytic_irrep = np.array([to_basis_label[a] for a in analytic_irrep])
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Run FRESEAN with symmetry adaptation

**Takeaway:** `symmetry=` changes only the eigen step; the correlation matrix is that of a
plain FRESEAN run.

`Align` rotates every frame onto the reference, `RemoveRigidVelocity` subtracts the
rigid-body part of the velocities, and FRESEAN builds the frequency-resolved,
mass-weighted velocity correlation matrix $\tilde{\mathbf C}(\omega)$. Modes are
diagonalized at $\omega = 0$ and at every analytic frequency.

The temperature printed at the end is inferred from the kinetic energy in the degrees of
freedom that remain: $3N - 6$ after rigid-body removal, $3N - 3$ otherwise (the
simulation removes centre-of-mass translation). It should be close to the 300 K of the
Langevin thermostat.
""")
code(r"""
transforms = [Align(beads, reference_positions=ref_positions, place_com_in_box=False)]
if REMOVE_RIGID:
    transforms.append(RemoveRigidVelocity(beads))
u.trajectory.add_transformations(*transforms)

mode_freqs = [0.0] + [float(f) for f in np.unique(np.round(analytic_freq, 3))]
analysis = FRESEAN(
    u,
    select="all",
    n_constraints=6 if REMOVE_RIGID else 3,
    n_corr=N_CORR,
    dt=DT,
    sigma=SIGMA,
    symmetry=basis,
)
analysis.run(stop=n_use, compute_modes=mode_freqs)

res = analysis.results
print(f"T = {res.avg_temperature:.1f} K")
print(f"correlation matrix: {res.corr_matrix.shape}  (bins x 3N x 3N), "
      f"bin spacing {res.corr_freqs[1] - res.corr_freqs[0]:.2f} cm^-1")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5. Symmetry deviation $\varepsilon(\omega)$

**Takeaway:** the molecule is exactly symmetric, so $\varepsilon$ here is pure sampling
noise. It is the floor against which a real system's $\varepsilon$ should be read.

$\varepsilon(\omega)$ is the fraction of $\tilde{\mathbf C}(\omega)$ that the group average
discards (0 for an exactly symmetric matrix, towards 1 for no symmetry at all). With an
exactly symmetric Hamiltonian the true value is zero at every frequency; what is left
comes from the finite length of the trajectory and shrinks as it gets longer.
""")
code(r"""
eps = symmetry_epsilon(res.corr_matrix, basis)
np.save(OUTPUT_DATA / "epsilon_vs_freq.npy", np.column_stack([res.corr_freqs, eps]))

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(res.corr_freqs, eps, "-o", ms=3)
ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
ax.set_ylabel(r"$\varepsilon(\omega)$")
ax.set_xlim(0, MAX_FREQ_PLOT)
ax.set_ylim(0, 1)
ax.set_title(f"Symmetry deviation of the {SYSTEM} propeller ({n_use * DT / 1000:.0f} ns)")
plt.tight_layout()
plt.show()
in_band = res.corr_freqs <= MAX_FREQ_PLOT
print(f"epsilon below {MAX_FREQ_PLOT:.0f} cm^-1: median {np.median(eps[in_band]):.3f}, "
      f"max {eps[in_band].max():.3f}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 6. The check: density of states by irrep against the analytic modes

**Takeaway:** each irrep's spectrum has its peaks at the analytic frequencies of that
irrep, and each irrep holds the share of the kinetic energy that its number of modes
predicts.

The isotypic projector $\mathbf P_\Gamma = \mathbf S_\Gamma \mathbf S_\Gamma^{\dagger}$ picks
the part of the motion that transforms as irrep $\Gamma$, so
$g_\Gamma(\omega) = \operatorname{tr}\,[\mathbf P_\Gamma\, \tilde{\mathbf C}(\omega)]$ is the
vibrational density of states of that irrep alone, and $\sum_\Gamma g_\Gamma$ is the total.
Solid vertical lines mark the analytic modes of the panel's irrep; faint dotted lines mark
those of the other irreps.

Two things limit how closely a peak can sit on its line. The frequency bins are
4.2 cm$^{-1}$ apart and the thermostat broadens every line, so modes of one irrep that lie
within a few cm$^{-1}$ of each other merge into one peak. And the analytic values are for
infinitesimal displacements: the springs are harmonic in the bond lengths, not in the
Cartesian displacements, so at 300 K the softest modes come out a few cm$^{-1}$ below
them.
""")
code(r"""
def isotypic_projector(b, label):
    blk = b.block(label)
    if blk.complex_pair:
        cols = blk.complex_sector(b.S)
        p = cols @ cols.conj().T
        return np.real(p + p.conj())
    cols = b.S[:, blk.columns]
    return np.real(cols @ cols.conj().T)


freqs = res.corr_freqs
spectra = {label: np.einsum("kij,ji->k", res.corr_matrix, isotypic_projector(basis, label))
           for label in labels}
total = np.einsum("kii->k", res.corr_matrix)
assert np.allclose(sum(spectra.values()), total), "the irreps partition the total"

fig, axes = plt.subplots(len(labels), 1, figsize=(7.5, 1.9 * len(labels) + 0.6), sharex=True)
for ax, label in zip(np.atleast_1d(axes), labels):
    for f, irrep in zip(analytic_freq, analytic_irrep):
        own = irrep == label
        ax.axvline(f, color="tab:red" if own else "0.75", ls="-" if own else ":",
                   lw=1.2 if own else 0.8, zorder=1)
    ax.plot(freqs, spectra[label] / total.max(), color="k", lw=1.4, zorder=2)
    ax.set_ylabel(rf"$g_{{{label}}}(\omega)$")
    ax.set_xlim(0, MAX_FREQ_PLOT)
    ax.set_ylim(bottom=0)
np.atleast_1d(axes)[-1].set_xlabel(r"$\omega$ (cm$^{-1}$)")
np.atleast_1d(axes)[0].set_title(f"{SYSTEM} propeller: density of states by irrep "
                                 "(red: analytic modes of that irrep)")
plt.tight_layout()
plt.show()
""")
md(r"""
The same comparison in numbers. With equipartition every vibrational mode carries the same
kinetic energy, so the integral of $g_\Gamma$ over the total must equal the fraction of
modes that belong to $\Gamma$. The peak list is every local maximum of $g_\Gamma$ above
8 % of its highest peak.
""")
code(r"""
print(f"{'irrep':>5}  {'share of g':>10}  {'share of modes':>14}")
for label in labels:
    print(f"{label:>5}  {spectra[label].sum() / total.sum():10.3f}  "
          f"{np.mean(analytic_irrep == label):14.3f}")

print(f"\nfrequency bins are {freqs[1] - freqs[0]:.1f} cm^-1 apart")
for label in labels:
    g = spectra[label]
    peaks = [k for k in range(1, len(g) - 1)
             if g[k] > g[k - 1] and g[k] >= g[k + 1] and g[k] > 0.08 * g.max()]
    expected = np.unique(np.round(analytic_freq[analytic_irrep == label], 1))
    print(f"\n{label}")
    print("  analytic (cm^-1):", "  ".join(f"{x:6.1f}" for x in expected))
    print("  peaks    (cm^-1):", "  ".join(f"{x:6.1f}" for x in freqs[peaks]))
""")

# --------------------------------------------------------------------------- #
md(r"""
## 7. Labelled modes and exact degeneracy

**Takeaway:** at an $E$ frequency the two leading modes carry the $E$ label and the same
eigenvalue to machine precision; plain FRESEAN finds the same pair split by sampling
noise and with no label.

`results.mode_irreps` labels every mode. Below, the leading modes at the lowest
two-dimensional mode's frequency, next to the leading eigenvalues of the plain (not
symmetry-adapted) correlation matrix at the same bin.
""")
code(r"""
is_pair = np.array([basis.block(label).degeneracy == 2 for label in analytic_irrep])
f_pair = float(np.min(analytic_freq[is_pair]))
k_mode = int(np.argmin(np.abs(res.mode_freqs - f_pair)))
irr, vals = res.mode_irreps[k_mode], res.eigenvalues[k_mode]

k_corr = int(np.argmin(np.abs(freqs - res.mode_freqs[k_mode])))
plain = np.sort(np.linalg.eigvalsh(res.corr_matrix[k_corr]))[::-1]

print(f"bin at {res.mode_freqs[k_mode]:.1f} cm^-1 (analytic {analytic_irrep[is_pair][np.argmin(analytic_freq[is_pair])]} "
      f"pair at {f_pair:.1f} cm^-1)")
print(f"{'rank':>4}  {'irrep':>5}  {'symmetry-adapted':>17}  {'plain':>10}")
for i in range(4):
    print(f"{i + 1:4d}  {irr[i]:>5}  {vals[i]:17.6f}  {plain[i]:10.6f}")
pair = [i for i in range(4) if basis.block(irr[i]).degeneracy == 2][:2]
print(f"\nsymmetry-adapted pair: relative splitting {abs(vals[pair[0]] - vals[pair[1]]) / vals[pair[0]]:.1e}")
print(f"plain pair:            relative splitting {abs(plain[0] - plain[1]) / plain[0]:.1e}")
print(f"trace preserved: {np.isclose(vals.sum(), plain.sum())}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## Where to go from here

- `PROPELLER=C6` reruns everything for the six-fold system, which adds the real $B$ irrep
  and a second pair $E_2$.
- `input_data/MD-propeller/run.sh 3` (or `6`) regenerates the data with GROMACS in about
  a minute; a longer run (`nsteps` in `sample.mdp`) lowers $\varepsilon$ and sharpens the
  peaks.
- Notebook 05 applies the same steps to the PCNA trimer, where the structure is only
  approximately symmetric and $\varepsilon$ measures how far the sampled dynamics are from
  three-fold symmetry.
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
