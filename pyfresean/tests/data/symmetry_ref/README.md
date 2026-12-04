# Symmetry-adaptation regression references

Stored outputs of the symmetry-adapted FRESEAN code on deterministic
inputs, checked by `pyfresean/tests/symmetry/test_symmetry_regression.py`
(part of the default `pytest` run).

| File | What it pins |
|------|--------------|
| `c3_trajectory_ref.npz` | `FRESEAN(symmetry=cyclic_basis(...))` on a synthetic C₃ assembly (3 × 4 beads, 96 frames, 8 bins): eigenvalues, ε(ω), irrep labels, VDoS, top-mode subspaces |
| `d3_library_ref.npz` | A D₃ basis from the point-group backend (stored inside, `basis/*` keys) on a seeded random matrix: eigenvalues, ε, labels, subspaces — a real 2-D irrep without needing the backend at test time |
| `c3_library_ref.npz` | The backend's C₃ basis for the same toy, so `cyclic_basis` is checked against it |

Regenerate (the backend is needed for the two `*_library_ref` files):

```bash
SYMMETRY_LIBRARY_PATH=<clone of the point-group backend> \
python devtools/scripts/generate_symmetry_ref.py
```

Only regenerate when a numerical change is intended, and note it in
`CHANGELOG.md`.
