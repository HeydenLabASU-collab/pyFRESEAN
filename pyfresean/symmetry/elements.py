"""Symmetry elements (axes, mirror planes, inversion) read off the operations.

A symmetry-adapted basis is built from the spatial operations ``R(g)`` of
the point group in the *reference frame* of the analysis — the axis of
a ``C_n`` fitted from the structure, or the frame rotation ``K`` fitted
by the point-group backend. The user should see what was found, so every
basis constructor records the symmetry elements in ``meta["elements"]``
and :meth:`SymmetryBasis.summary` prints them.

An orthogonal ``3 × 3`` matrix ``O`` is classified as

* identity ``E``;
* proper rotation ``C_n`` (``det = +1``): angle ``θ`` from ``tr O = 1 +
  2 cos θ``, axis from the antisymmetric part (or the ``+1`` eigenvector
  when ``θ = π``), order ``n = 2π / θ`` reduced to lowest terms;
* inversion ``i`` (``O = −I``);
* reflection ``σ`` (``det = −1``, ``−O`` a rotation by ``0``): the mirror
  normal is the axis of ``−O``;
* rotoreflection ``S_n`` (``det = −1``, ``−O`` a rotation by ``φ ≠ 0``):
  a rotation by ``π + φ`` about the axis of ``−O`` followed by reflection
  in the plane perpendicular to it.

Axes are reported as unit vectors with the sign that makes the listed
rotation positive (right-handed) about them.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "SymmetryElement",
    "classify_operation",
    "symmetry_elements",
    "format_symmetry_elements",
]


@dataclass(frozen=True)
class SymmetryElement:
    """One symmetry element.

    Attributes
    ----------
    kind : str
        ``"E"``, ``"C"`` (proper rotation axis), ``"i"`` (inversion),
        ``"sigma"`` (mirror plane) or ``"S"`` (rotoreflection axis).
    axis : ndarray (3,) or None
        Unit rotation axis / mirror-plane normal; ``None`` for ``E``, ``i``.
    order : int or None
        ``n`` of ``C_n`` / ``S_n`` (``None`` for ``E``, ``i``, ``sigma``).
    power : int or None
        ``k`` of ``C_n^k``: the operation is a rotation by ``2πk/n`` with
        ``gcd(k, n) = 1``.
    count : int
        How many group operations share this element (``C_3`` and
        ``C_3^2`` share one axis, so a three-fold axis has ``count = 2``).
    """

    kind: str
    axis: Optional[np.ndarray]
    order: Optional[int]
    power: Optional[int]
    count: int = 1

    @property
    def label(self) -> str:
        if self.kind == "C":
            return f"C{self.order}"
        if self.kind == "S":
            return f"S{self.order}"
        if self.kind == "sigma":
            return "σ"
        return self.kind


def _axis_angle(r: np.ndarray, tol: float) -> tuple[np.ndarray, float]:
    cos_t = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_t))
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.linalg.norm(w) > tol:
        axis = w / np.linalg.norm(w)
    else:
        vals, vecs = np.linalg.eigh(0.5 * (r + r.T))
        axis = vecs[:, int(np.argmax(vals))]
        axis = axis / np.linalg.norm(axis)
        if angle < np.pi / 2:  # identity
            axis = np.zeros(3)
    return axis, angle


def _rational_turn(angle: float, max_order: int, tol: float) -> tuple[int, int]:
    """``angle ≈ 2πk/n`` with the smallest ``n ≤ max_order``; ``(k, n)``."""
    turn = angle / (2.0 * np.pi)
    for n in range(1, max_order + 1):
        k = int(round(turn * n))
        if abs(turn * n - k) < tol * n:
            g = gcd(k, n) or 1
            return k // g, n // g
    return 0, 0


def _positive_turn(
    axis: np.ndarray, k: int, n: int
) -> tuple[np.ndarray, int, int]:
    """Orient ``axis`` so the turn ``k/n`` is in ``(0, 1/2]``: ``(axis, n, k)``."""
    if n and 2 * k > n:
        return -axis, n, n - k
    return axis, n, k


def classify_operation(
    operation: np.ndarray, *, max_order: int = 60, tol: float = 1e-6
) -> SymmetryElement:
    """Classify one orthogonal ``3 × 3`` matrix (see the module docstring)."""
    o = np.asarray(operation, dtype=np.float64).reshape(3, 3)
    if np.max(np.abs(o.T @ o - np.eye(3))) > 1e-6:
        raise ValueError("operation must be an orthogonal 3 x 3 matrix")
    det = float(np.linalg.det(o))
    if det > 0:
        axis, angle = _axis_angle(o, tol)
        if angle < tol:
            return SymmetryElement("E", None, None, None)
        k, n = _rational_turn(angle, max_order, tol)
        return SymmetryElement("C", *_positive_turn(axis, k, n))
    # improper: -O is proper
    if np.max(np.abs(o + np.eye(3))) < tol:
        return SymmetryElement("i", None, None, None)
    # O = -R(axis, angle) = σ_h(axis) R(axis, angle + π): a rotoreflection
    # by angle + π about `axis`; a plain reflection when that is 0 (mod 2π)
    axis, angle = _axis_angle(-o, tol)
    rot = (angle + np.pi) % (2.0 * np.pi)
    if rot < tol or abs(rot - 2.0 * np.pi) < tol:
        return SymmetryElement("sigma", axis, None, None)
    k, n = _rational_turn(rot, max_order, tol)
    return SymmetryElement("S", *_positive_turn(axis, k, n))


def _same_axis(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    return abs(abs(float(a @ b)) - 1.0) < tol


def symmetry_elements(
    operations: Iterable[np.ndarray], *, tol: float = 1e-6
) -> list[SymmetryElement]:
    """Distinct symmetry elements of a set of operations, with multiplicity.

    Operations sharing an axis and a kind are merged: a ``C_n`` axis is
    listed once with ``order`` = the largest order found on it and
    ``count`` = the number of non-identity rotations about it; mirror
    planes are merged by normal. The identity is kept (``count`` = number
    of identity operations) so the list accounts for every operation.
    """
    merged: list[SymmetryElement] = []
    for op in operations:
        el = classify_operation(op, tol=tol)
        hit = None
        for i, m in enumerate(merged):
            if m.kind != el.kind:
                continue
            if el.axis is None or _same_axis(m.axis, el.axis, tol):
                hit = i
                break
        if hit is None:
            # orient a rotation axis so that the *listed* power is positive
            axis = el.axis
            if el.kind in ("C", "S") and el.power is not None and el.power < 0:
                axis = -axis
            merged.append(SymmetryElement(el.kind, axis, el.order, el.power, 1))
            continue
        m = merged[hit]
        order = m.order
        power = m.power
        if el.order is not None and (order is None or el.order > order):
            order, power = el.order, el.power
        merged[hit] = SymmetryElement(m.kind, m.axis, order, power, m.count + 1)
    rank = {"C": 0, "S": 1, "sigma": 2, "i": 3, "E": 4}
    merged.sort(key=lambda e: (rank[e.kind], -(e.order or 0)))
    return merged


def format_symmetry_elements(
    elements: Sequence[SymmetryElement], *, precision: int = 4
) -> str:
    """Multi-line, human-readable listing of the elements."""
    lines: list[str] = []

    def fmt(v):
        return np.array2string(
            np.asarray(v, dtype=np.float64),
            precision=precision,
            suppress_small=True,
        )

    for el in elements:
        if el.kind == "E":
            continue
        if el.kind == "C":
            lines.append(
                f"  {el.label} axis along {fmt(el.axis)}  "
                f"({el.count} rotation{'s' if el.count != 1 else ''})"
            )
        elif el.kind == "S":
            lines.append(
                f"  {el.label} axis along {fmt(el.axis)}  ({el.count})"
            )
        elif el.kind == "sigma":
            lines.append(f"  mirror plane with normal {fmt(el.axis)}")
        elif el.kind == "i":
            lines.append("  inversion centre")
    if not lines:
        return "  no symmetry operations (C1)"
    return "\n".join(lines)
