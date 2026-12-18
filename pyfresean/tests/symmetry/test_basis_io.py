import numpy as np
import pytest

from pyfresean.symmetry import (
    IrrepBlock,
    SymmetryBasis,
    load_basis,
    cyclic_basis,
    symmetry_adapted_modes,
)
from pyfresean.symmetry.pointgroup import import_pointgroup_backend
from pyfresean.tests.symmetry.toys import cyclic_assembly, group_averaged_matrix

AXIS = np.array([0.0, 0.0, 1.0])


def _c3_basis():
    u, copies, _ = cyclic_assembly(3, 2, AXIS, seed=80)
    return cyclic_basis(u.atoms, copies, axis=AXIS)


def _same_modes(b1, b2):
    _, avg = group_averaged_matrix(3, 2, AXIS, seed=81)
    r1 = symmetry_adapted_modes(avg, b1)
    r2 = symmetry_adapted_modes(avg, b2)
    assert np.allclose(r1.eigenvalues, r2.eigenvalues)
    assert np.array_equal(r1.irreps, r2.irreps)
    assert np.array_equal(r1.degenerate, r2.degenerate)
    assert r1.epsilon[0] < 1e-6 and r2.epsilon[0] < 1e-6


def test_isotypic_projectors_partition_the_identity():
    basis = _c3_basis()
    projectors = [basis.isotypic_projector(label) for label in basis.labels]
    total = np.zeros((basis.n_dof, basis.n_dof))
    for label, proj in zip(basis.labels, projectors):
        assert proj.shape == (basis.n_dof, basis.n_dof)
        assert np.allclose(proj, proj.T, atol=1e-10)
        assert np.allclose(proj @ proj, proj, atol=1e-10)
        assert np.isclose(np.trace(proj), basis.block(label).n_modes)
        total += proj
    assert np.allclose(total, np.eye(basis.n_dof), atol=1e-10)
    assert np.allclose(projectors[0] @ projectors[1], 0.0, atol=1e-10)
    with pytest.raises(KeyError, match="no irrep"):
        basis.isotypic_projector("T")


def test_npz_round_trip(tmp_path):
    basis = _c3_basis()
    path = tmp_path / "c3.npz"
    basis.to_npz(str(path))
    loaded = SymmetryBasis.from_npz(str(path))
    assert loaded.group == "C3"
    assert loaded.labels == basis.labels
    assert np.allclose(loaded.S, basis.S)
    for b1, b2 in zip(basis.blocks, loaded.blocks):
        assert b1.complex_pair == b2.complex_pair
        for p1, p2 in zip(b1.partners, b2.partners):
            assert np.array_equal(p1, p2)
    _same_modes(basis, loaded)


def test_load_basis_path_mapping_and_object(tmp_path):
    basis = _c3_basis()
    path = tmp_path / "basis.npz"
    basis.to_npz(str(path))
    from_path = load_basis(str(path))
    _same_modes(basis, from_path)

    n = basis.n_dof
    irrep = np.full(n, "", dtype=object)
    deg = np.full(n, -1)
    for b in basis.blocks:
        for mu, cols in enumerate(b.partners):
            irrep[cols] = b.label
            deg[cols] = mu
    payload = {
        "S": basis.S,
        "column_irrep": irrep.astype(str),
        "column_degenerate": deg,
        "complex_pair_labels": ["E"],
        "group": "C3",
    }
    from_map = load_basis(payload)
    _same_modes(basis, from_map)

    class Obj:
        pass

    obj = Obj()
    for key, value in payload.items():
        setattr(obj, key, value)
    from_obj = load_basis(obj, group="C3-renamed")
    assert from_obj.group == "C3-renamed"
    _same_modes(basis, from_obj)


def test_load_basis_rejects_incomplete():
    with pytest.raises(TypeError):
        load_basis({"S": np.eye(3)})


def test_column_multiple_aligns_partners():
    """Scrambled partner column order is realigned by column_multiple."""
    rng = np.random.default_rng(9)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    irrep = ["A", "A", "E", "E", "E", "E"]
    deg = [0, 0, 0, 0, 1, 1]
    mult = [0, 1, 1, 0, 0, 1]
    basis = SymmetryBasis.from_column_labels(
        q, irrep, deg, column_multiple=mult
    )
    e = basis.block("E")
    assert np.array_equal(e.partners[0], [3, 2])
    assert np.array_equal(e.partners[1], [4, 5])


def test_validation_errors():
    q = np.eye(6)
    with pytest.raises(ValueError, match="claimed"):
        SymmetryBasis(
            S=q,
            blocks=(
                IrrepBlock("A", (np.arange(6),)),
                IrrepBlock("B", (np.array([0]),)),
            ),
        )
    with pytest.raises(ValueError, match="real modes"):
        SymmetryBasis(S=q, blocks=(IrrepBlock("A", (np.arange(4),)),))
    with pytest.raises(ValueError, match="duplicate"):
        SymmetryBasis(
            S=q,
            blocks=(
                IrrepBlock("A", (np.arange(3),)),
                IrrepBlock("A", (np.arange(3, 6),)),
            ),
        )
    with pytest.raises(ValueError, match="same number"):
        IrrepBlock("E", (np.array([0, 1]), np.array([2])))
    with pytest.raises(ValueError, match="one partner array"):
        IrrepBlock(
            "T",
            (np.array([0]), np.array([1]), np.array([2])),
            complex_pair=True,
        )
    realified = IrrepBlock(
        "E", (np.array([0]), np.array([1])), complex_pair=True
    )
    assert realified.realified and realified.degeneracy == 2
    bad = SymmetryBasis(S=2 * q, blocks=(IrrepBlock("A", (np.arange(6),)),))
    with pytest.raises(ValueError, match="unitary"):
        bad.validate()
    not_complex = SymmetryBasis(
        S=q,
        blocks=(
            IrrepBlock("A", (np.arange(2),)),
            IrrepBlock("E", (np.arange(2, 4),), complex_pair=True),
        ),
    )
    with pytest.raises(ValueError, match="complex_pair"):
        not_complex.validate()


def test_summary_mentions_every_irrep():
    text = _c3_basis().summary()
    assert "C3" in text and " A " in text and " E " in text


def test_import_pointgroup_backend_message():
    try:
        import_pointgroup_backend()
    except ImportError as exc:
        assert "PoGroSym" in str(exc)
