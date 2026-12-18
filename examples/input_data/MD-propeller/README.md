# C3 and C6 propellers: toy systems with a known answer

Two small test molecules for symmetry-adapted FRESEAN, used by
[`06_propeller-symmetry-adapted.ipynb`](../../06_propeller-symmetry-adapted.ipynb).
Each is a ring of *n* identical two-bead subunits joined by harmonic
springs: 6 beads for C3, 12 beads for C6. The ring is chiral, so the
point group is exactly C_n, and the springs carry no pre-stress, so the
normal modes and their irreps are known analytically.

The trajectories are small enough to ship with the repository, so the
notebook runs as cloned. Nothing here uses streaming: a dozen beads
write a 13 to 20 MB file.

## Files

Per system, in `C3/` and `C6/`:

| File | Content |
|---|---|
| `ref.gro` | Ideal, exactly symmetric geometry (one residue per subunit) |
| `topol.top`, `posre_ring.itp` | GROMACS topology: bead masses, harmonic bonds |
| `reference_modes.txt` | Analytic normal modes: frequency and irrep weights of every mode |
| `traj.trr` | 1 ns of Langevin dynamics at 300 K, positions and velocities every 20 fs (50,000 frames) |

In this directory:

| File | Role |
|---|---|
| `build_ring.py` | Builds the geometry, topology and analytic spectrum (numpy only) |
| `input/em.mdp`, `input/equi.mdp`, `input/sample.mdp` | Minimization, 100 ps equilibration, 1 ns sampling |
| `run.sh` | Runs all of the above for one system |

## Regenerating the data

Any GROMACS build works (no GPU, no MPI, no streaming); each system
takes about a minute on one core.

```bash
./run.sh 3        # writes C3/
./run.sh 6        # writes C6/
GMX=gmx_mpi PYTHON=python3 ./run.sh 3     # other binaries
```

Intermediate files go to `C3/work/` and `C6/work/`, which git ignores.
For a longer trajectory raise `nsteps` in `input/sample.mdp`; the file grows
by 264 bytes per frame for C3 and 408 bytes per frame for C6.

## The model

- Subunit *j* has an inner bead at radius 3 Å and an outer bead at
  radius 5 Å, the outer one lifted 2 Å out of the plane and turned
  about the ring axis by 0.4 × 180°/n (24° for C3, 12° for C6). The
  turn makes the ring chiral, so there are no mirror planes or two-fold
  axes: the group is C_n and not C_nv or D_n.
- Every bead has mass 12.011 u. Bonds are harmonic with force constant
  10,000 kJ mol⁻¹ nm⁻² and rest lengths equal to the distances in
  `ref.gro`, so the reference is the energy minimum and the Hessian
  commutes with the C_n rotation (checked in the header of
  `reference_modes.txt`).
- The bond network is rigid: exactly six zero-frequency modes
  (translation and rotation), and 3N − 6 vibrations between 70 and
  385 cm⁻¹.
- Dynamics: `integrator = sd` (Langevin, τ = 1 ps, 300 K) in a 5 nm
  vacuum box with centre-of-mass motion removed. The molecule tumbles
  freely; the notebook aligns every frame onto `ref.gro`.

The analytic frequencies are for infinitesimal displacements. At 300 K
the softest modes come out a few cm⁻¹ lower, because springs that are
harmonic in the bond length are not harmonic in the Cartesian
displacements; the notebook shows this.
