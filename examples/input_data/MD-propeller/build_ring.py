#!/usr/bin/env python3
"""
build_ring.py -- C_n "propeller" bead-spring test system for symmetry-adapted FRESEAN.

Geometry (nm), n subunits, subunit j at theta_j = 2*pi*j/n:
    inner bead  I_j = (R1 cos theta_j,           R1 sin theta_j,           0)
    outer bead  O_j = (R2 cos(theta_j + alpha),  R2 sin(theta_j + alpha),  h)
Atom order is subunit-major: I_0 O_0 I_1 O_1 ...  (residue j = subunit j).

Bonds (all harmonic, b0 = equilibrium distance, so no pre-stress):
    inner ring  I_j - I_{j+1}
    outer ring  O_j - O_{j+1}
    arm         I_j - O_j
    brace+      O_j - I_{j+1}
    brace-      O_j - I_{j-1}
    2nd-nbr     I_j - I_{j+2},  O_j - O_{j+2}   (rigidity for n > 3; duplicates removed)
Connectivity is identical for the chiral (alpha != 0, pi/n) and achiral
(alpha = 0) variants, so chirality is purely geometric.  Point group: C_n for the
chiral variant, C_nv for alpha = 0.

Position restraints: posre_<out>.itp (isotropic, to the equilibrium geometry, under
#ifdef POSRES) is used only for minimisation and equilibration (01-em+equi); the
production run is unrestrained.  (Because every bead has the same mass m, restraints
of stiffness k shift every harmonic eigenvalue by exactly k/m and leave every
eigenvector unchanged, so a restrained run would still be a valid control; it is not
part of the default workflow.)

Outputs (prefix given by --out):
    <out>.gro, <out>.top, posre_<out>.itp
    <out>_reference_modes.txt   harmonic reference spectrum with C_n irrep weights
Requires numpy only.
"""

import argparse
import numpy as np

CM1 = 5.30884  # sqrt(kJ mol^-1 nm^-2 amu^-1) -> cm^-1


def build_geometry(n, R1, R2, h, alpha):
    th = 2 * np.pi * np.arange(n) / n
    I = np.stack([R1 * np.cos(th), R1 * np.sin(th), np.zeros(n)], axis=1)
    O = np.stack(
        [R2 * np.cos(th + alpha), R2 * np.sin(th + alpha), np.full(n, h)],
        axis=1,
    )
    X = np.empty((2 * n, 3))
    X[0::2] = I
    X[1::2] = O
    return X  # index of I_j = 2j, O_j = 2j+1


def build_bonds(n):
    Ii = lambda j: 2 * (j % n)
    Oi = lambda j: 2 * (j % n) + 1
    bonds = set()
    for j in range(n):
        for a, b in [
            (Ii(j), Ii(j + 1)),
            (Oi(j), Oi(j + 1)),
            (Ii(j), Oi(j)),
            (Oi(j), Ii(j + 1)),
            (Oi(j), Ii(j - 1)),
            (Ii(j), Ii(j + 2)),
            (Oi(j), Oi(j + 2)),
        ]:  # 2nd-neighbour ring bonds: rigidity for n>3
            if a != b:
                bonds.add((min(a, b), max(a, b)))
    return sorted(bonds)


def hessian(X, bonds, k_bond, k_tether):
    N = len(X)
    K = np.zeros((3 * N, 3 * N))
    for a, b in bonds:
        u = X[b] - X[a]
        u /= np.linalg.norm(u)
        g = np.zeros(3 * N)
        g[3 * a : 3 * a + 3] = -u
        g[3 * b : 3 * b + 3] = u
        K += k_bond * np.outer(g, g)
    K += k_tether * np.eye(3 * N)
    return K


def cn_operator(n, N):
    """D(C_n): permutation (subunit j -> j+1) x rotation R_z(2 pi / n)."""
    c, s = np.cos(2 * np.pi / n), np.sin(2 * np.pi / n)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    D = np.zeros((3 * N, 3 * N))
    for j in range(n):
        for off in (0, 1):
            a = 2 * j + off
            b = 2 * ((j + 1) % n) + off
            D[3 * b : 3 * b + 3, 3 * a : 3 * a + 3] = R
    return D


def is_chiral(X, n, tol=1e-6):
    """Mirror through the xz-plane (a candidate sigma_v); chiral iff the mirrored
    point set is not a permutation of the original."""
    Xm = X * np.array([1, -1, 1])
    for p in Xm:
        if np.min(np.linalg.norm(X - p, axis=1)) > tol:
            return True
    return False


def irrep_weights(n, D, V):
    """Weight of each column of V on the C_n irreps k = 0..n-1 (complex DFT projectors)."""
    N3 = D.shape[0]
    powers = [np.eye(N3)]
    for _ in range(n - 1):
        powers.append(powers[-1] @ D)
    w = np.zeros((V.shape[1], n))
    for k in range(n):
        P = (
            sum(np.exp(-2j * np.pi * g * k / n) * powers[g] for g in range(n))
            / n
        )
        w[:, k] = np.linalg.norm(P @ V, axis=0) ** 2
    return w


def irrep_label(n, k):
    if k == 0:
        return "A"
    if n % 2 == 0 and k == n // 2:
        return "B"
    return f"E{min(k, n - k)}"


def write_gro(fn, X, n, title, box):
    N = len(X)
    with open(fn, "w") as f:
        f.write(f"{title}\n{N}\n")
        for i in range(N):
            resnr = i // 2 + 1
            name = "IN" if i % 2 == 0 else "OUT"
            x, y, z = X[i] + box / 2
            f.write(
                f"{resnr:5d}{'SUB':<5s}{name:>5s}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
            )
        f.write(f"{box:10.5f}{box:10.5f}{box:10.5f}\n")


def write_top(fn, posre_fn, X, bonds, mass, k_bond, title):
    N = len(X)
    with open(fn, "w") as f:
        f.write("; " + title + "\n")
        f.write(
            "; Bead-spring system, no non-bonded interactions, no charges.\n\n"
        )
        f.write(
            "[ defaults ]\n; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ\n1 2 no 1.0 1.0\n\n"
        )
        f.write("[ atomtypes ]\n; name mass charge ptype sigma epsilon\n")
        f.write(f"BD {mass:.4f} 0.0000 A 0.0 0.0\n\n")
        f.write("[ moleculetype ]\n; name nrexcl\nRING 3\n\n")
        f.write("[ atoms ]\n; nr type resnr residue atom cgnr charge mass\n")
        for i in range(N):
            name = "IN" if i % 2 == 0 else "OUT"
            f.write(
                f"{i + 1:5d} BD {i // 2 + 1:4d} SUB {name:>4s} {i + 1:4d} 0.0000 {mass:.4f}\n"
            )
        f.write("\n[ bonds ]\n; i j funct b0(nm) kb(kJ/mol/nm^2)\n")
        for a, b in bonds:
            b0 = np.linalg.norm(X[b] - X[a])
            f.write(f"{a + 1:5d}{b + 1:5d} 1 {b0:.6f} {k_bond:.3f}\n")
        f.write('\n#ifdef POSRES\n#include "' + posre_fn + '"\n#endif\n\n')
        f.write(f"[ system ]\n{title}\n\n[ molecules ]\nRING 1\n")


def write_posre(fn, N, k_tether):
    with open(fn, "w") as f:
        f.write(
            "[ position_restraints ]\n; i funct fcx fcy fcz  (kJ/mol/nm^2)\n"
        )
        for i in range(N):
            f.write(
                f"{i + 1:5d} 1 {k_tether:.3f} {k_tether:.3f} {k_tether:.3f}\n"
            )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--n", type=int, required=True, help="number of subunits (C_n)"
    )
    ap.add_argument("--out", default="ring", help="output file prefix")
    ap.add_argument(
        "--alpha-deg",
        type=float,
        default=None,
        help="outer-bead angular offset (deg); default 0.4*180/n (chiral)",
    )
    ap.add_argument(
        "--achiral", action="store_true", help="alpha = 0 (C_nv control)"
    )
    ap.add_argument("--R1", type=float, default=0.30)
    ap.add_argument("--R2", type=float, default=0.50)
    ap.add_argument("--h", type=float, default=0.20)
    ap.add_argument("--k-bond", type=float, default=10000.0, help="kJ/mol/nm^2")
    ap.add_argument(
        "--k-restraint",
        dest="k_tether",
        metavar="K",
        type=float,
        default=2000.0,
        help="position-restraint stiffness for minimisation/equilibration, kJ/mol/nm^2 (POSRES)",
    )
    ap.add_argument(
        "--mass", type=float, default=12.011, help="bead mass (amu)"
    )
    ap.add_argument(
        "--mass-scale",
        type=float,
        default=1.0,
        help="multiply mass AND all force constants: spectrum unchanged, "
        "moment of inertia (tumbling time) scales with it",
    )
    ap.add_argument(
        "--box", type=float, default=5.0, help="cubic box edge (nm)"
    )
    args = ap.parse_args()

    n = args.n
    if n < 3:
        raise SystemExit("need n >= 3")
    if args.achiral:
        alpha = 0.0
    elif args.alpha_deg is None:
        alpha = 0.4 * np.pi / n
    else:
        alpha = np.deg2rad(args.alpha_deg)
    mass = args.mass * args.mass_scale
    k_bond = args.k_bond * args.mass_scale
    k_tether = args.k_tether * args.mass_scale

    X = build_geometry(n, args.R1, args.R2, args.h, alpha)
    N = len(X)
    bonds = build_bonds(n)
    chiral = is_chiral(X, n)
    title = f"C{n} propeller, alpha={np.rad2deg(alpha):.2f} deg, {'chiral (C_n)' if chiral else 'achiral (C_nv)'}"

    posre_fn = f"posre_{args.out}.itp"
    write_gro(f"{args.out}.gro", X, n, title, args.box)
    write_top(f"{args.out}.top", posre_fn, X, bonds, mass, k_bond, title)
    write_posre(posre_fn, N, k_tether)

    # ---------------- reference harmonic spectrum ----------------
    K = hessian(X, bonds, k_bond, 0.0) / mass  # mass-weighted, free
    D = cn_operator(n, N)
    comm = np.linalg.norm(D @ K - K @ D) / np.linalg.norm(K)
    lam, V = np.linalg.eigh(K)
    lam = np.clip(lam, 0, None)
    nzero = int(np.sum(lam < 1e-8 * lam.max()))
    w = irrep_weights(n, D, V)
    labels = [irrep_label(n, k) for k in range(n)]
    uniq = []
    for l in labels:
        if l not in uniq:
            uniq.append(l)

    with open(f"{args.out}_reference_modes.txt", "w") as f:
        f.write(f"# {title}\n")
        f.write(
            f"# N={N} beads, D={3 * N} DOF, mass={mass:.4f} amu, k_bond={k_bond:.1f}\n"
        )
        f.write(
            f"# ||[D(C_n),K]||/||K|| = {comm:.2e}   (must be ~0: structure is C_n symmetric)\n"
        )
        f.write(f"# chiral: {chiral}\n")
        f.write(
            f"# zero modes = {nzero}   (must be exactly 6: T+R only, structure is rigid)\n"
        )
        f.write(
            "# Multiplicities expected from the regular representation: "
            + ", ".join(
                f"{l}:{(2 if l.startswith('E') else 1) * (3 * N // n)}"
                for l in uniq
            )
            + "   (E counted as 2 DOF per pair)\n"
        )
        f.write(
            "#\n# mode  omega(cm^-1)  "
            + "  ".join(f"{l:>6s}" for l in uniq)
            + "   (irrep weights)\n"
        )
        for i in range(3 * N):
            wl = {l: 0.0 for l in uniq}
            for k in range(n):
                wl[labels[k]] += w[i, k]
            f.write(
                f"{i + 1:5d}  {CM1 * np.sqrt(lam[i]):11.3f}  "
                + "  ".join(f"{wl[l]:6.3f}" for l in uniq)
                + "\n"
            )

    print(title)
    print(
        f"  wrote {args.out}.gro {args.out}.top {posre_fn} {args.out}_reference_modes.txt"
    )
    print(
        f"  commutator check {comm:.1e}, zero modes {nzero} (want 6), chiral={chiral}"
    )
    print(
        f"  spectrum: {CM1 * np.sqrt(lam[nzero]):.1f} .. {CM1 * np.sqrt(lam[-1]):.1f} cm^-1 "
        f"(+ 6 zero modes); equilibration restraints k={k_tether:.0f} kJ/mol/nm^2"
    )
    for l in uniq:
        tot = sum(w[:, k].sum() for k in range(n) if labels[k] == l)
        print(f"  total DOF in {l}: {tot:.3f}")


if __name__ == "__main__":
    main()
