r"""A sum of named quantities follows a later reassignment (UNFILED 127).

``L1 + L2`` with both holding quantities was folded into a new quantity when it
was built, so reassigning ``L1`` afterwards changed nothing: ``W = L1 + L2`` kept
the old value, in ``unwrap`` and in every later solve. A difference, ``L1 - L2``,
already stayed a sum of the two named expressions. Now a sum does too, while its
operands have units of one dimension and are not temperatures. A temperature sum
is still folded (the offset-temperature rules refuse a point plus a point), and
quantities of different dimensions are still refused by pint. Without reference
quantities each term counts at its SI value (UNFILED 103), so a sum in mixed
units of one dimension is right: 1 km + 500 m is 1500 m.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(autouse=True)
def fresh_model():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _expr(name, value):
    return uw.expression(name, value, name)


def _reduce(e):
    return float(uw.unwrap(e, keep_constants=False))


@pytest.mark.parametrize("make", [lambda A, B: A + B, lambda A, B: B + A],
                         ids=["named+named", "named+named-reversed"])
def test_a_sum_follows_a_reassignment(make):
    A, B = _expr("A_lazy", q(1, "1/s")), _expr("B_lazy", q(2, "1/s"))
    S = make(A, B)
    assert _reduce(S) == pytest.approx(3.0)
    A.sym = q(5, "1/s")
    assert _reduce(S) == pytest.approx(7.0)
    B.sym = q(4, "1/s")
    assert _reduce(S) == pytest.approx(9.0)
    units = uw.get_units(S)
    assert units is not None and (1 * units).dimensionality == q(1, "1/s")._pint_qty.dimensionality


@pytest.mark.parametrize("make", [lambda A: A + q(2, "1/s"), lambda A: q(2, "1/s") + A],
                         ids=["named+quantity", "quantity+named"])
def test_a_named_quantity_plus_a_quantity_follows_a_reassignment(make):
    A = _expr("A_lazy_q", q(1, "1/s"))
    S = make(A)
    assert _reduce(S) == pytest.approx(3.0)
    A.sym = q(5, "1/s")
    assert _reduce(S) == pytest.approx(7.0)
    units = uw.get_units(S)
    assert units is not None and (1 * units).dimensionality == q(1, "1/s")._pint_qty.dimensionality


@pytest.mark.parametrize("make, units, before, after", [
    (lambda A, B: (A + B) * q(1, "s"), "dimensionless", 3.0, 7.0),
    (lambda A, B: q(1, "s") * (A + B), "dimensionless", 3.0, 7.0),
    (lambda A, B: (A + B) / q(1, "1/s"), "dimensionless", 3.0, 7.0),
    (lambda A, B: (A + B) ** 2, "1/s**2", 9.0, 49.0),
    (lambda A, B: (A + B) * (A - B), "1/s**2", -3.0, 21.0),
], ids=["times-a-quantity", "a-quantity-times", "over-a-quantity", "squared",
        "times-a-difference"])
def test_a_lazy_sum_in_a_product_keeps_units_and_follows(make, units, before, after):
    """As a difference does: the units of the product, and its value after a
    reassignment. A sum held in its own named expression came back with the
    sum's units (second for (A + B) * 1 s) or was refused (over a quantity)."""
    A, B = _expr("A_p", q(1, "1/s")), _expr("B_p", q(2, "1/s"))
    e = make(A, B)
    got = uw.get_units(e)
    want = q(1, units)._pint_qty
    assert (1 * got).dimensionality == want.dimensionality if got is not None \
        else want.dimensionless
    assert _reduce(e) == pytest.approx(before)
    A.sym = q(5, "1/s")
    assert _reduce(e) == pytest.approx(after)


@pytest.mark.parametrize("route", ["graph", "expanded"])
def test_a_reassignment_reaches_the_next_solve(route):
    """A source c*(A + B)/(1 1/s): A reassigned between two solves changes the second."""
    uw.use_jit_route(route)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        u = uw.discretisation.MeshVariable(f"u_lazy_{route}", mesh, 1, degree=1)
        A, B = _expr(f"A_s_{route}", q(1, "1/s")), _expr(f"B_s_{route}", q(2, "1/s"))
        c = _expr(f"c_s_{route}", 1.0)
        s = uw.systems.Poisson(mesh, u_Field=u)
        s.constitutive_model = uw.constitutive_models.DiffusionModel
        s.f = c * (A + B) / q(1, "1/s")
        s.add_dirichlet_bc(0.0, "Left")
        s.add_dirichlet_bc(0.0, "Right")
        s.solve()
        first = float(np.asarray(u.data).max())
        A.sym = q(5, "1/s")
        s.solve()
        assert float(np.asarray(u.data).max()) == pytest.approx(first * 7.0 / 3.0, rel=1e-9)
    finally:
        uw.use_jit_route(None)


def test_a_temperature_sum_is_still_folded():
    """The offset-temperature rules work on the folded quantity."""
    dT1, dT2 = _expr("dT1_lazy", q(5, "delta_degC")), _expr("dT2_lazy", q(3, "delta_degC"))
    S = dT1 + dT2
    assert isinstance(S, uw.function.expressions.UWexpression)
    assert isinstance(S._sym, uw.function.quantities.UWQuantity)


def test_quantities_of_different_dimensions_are_still_refused():
    A, L = _expr("A_dim", q(1, "1/s")), _expr("L_dim", q(1, "m"))
    with pytest.raises(Exception, match="(?i)dimension|cannot convert"):
        A + L


# --- a term added to a lazy sum is checked for dimension, as a folded sum was -----

_REFUSED = "(?i)cannot convert from"          # pint's message, as on development


@pytest.mark.parametrize("make", [
    lambda W, U, T: W + U,
    lambda W, U, T: U + W,
    lambda W, U, T: W - U,
    lambda W, U, T: U - W,
    lambda W, U, T: W + q(1, "s"),
    lambda W, U, T: q(1, "s") + W,
    lambda W, U, T: W - q(1, "s"),
    lambda W, U, T: W + T,
    lambda W, U, T: T + W,
], ids=["sum+velocity", "velocity+sum", "sum-velocity", "velocity-sum", "sum+seconds",
        "seconds+sum", "sum-seconds", "sum+sum-of-rates", "sum-of-rates+sum"])
def test_a_term_of_another_dimension_added_to_a_lazy_sum_is_refused(make):
    """(L1 + L2) is a lazy sum of lengths; adding a velocity, a time, or a sum
    of rates to it was refused when the sum was folded, and still is."""
    L1, L2 = _expr("L1_chk", q(1, "km")), _expr("L2_chk", q(1, "m"))
    U1 = _expr("U1_chk", q(1, "mm/yr"))
    A, B = _expr("A_chk", q(1, "1/s")), _expr("B_chk", q(2, "1/s"))
    with pytest.raises(Exception, match=_REFUSED):
        make(L1 + L2, U1, A + B)


@pytest.mark.parametrize("make", [
    lambda W, U: 2 * W + U,
    lambda W, U: W * 2 + U,
    lambda W, U: W / 2 + U,
    lambda W, U: -W + U,
    lambda W, U: U + 2 * W,
    lambda W, U: U - W / 2,
    lambda W, U: sympy.Integer(3) * W + U,
    lambda W, U: W.subs(W.args[1], W.args[1]) + U,
    lambda W, U: W.xreplace({}) + U,
    lambda W, U: W / np.int64(2) + U,
    lambda W, U: W * np.int64(2) + U,
    lambda W, U: np.int64(2) * W + U,
    lambda W, U: W * np.float32(0.5) + U,
    lambda W, U: W / np.float32(2) + U,
    lambda W, U: W * sympy.Rational(1, 2) + U,
    lambda W, U: W / sympy.Rational(3, 2) + U,
], ids=["2*sum+velocity", "sum*2+velocity", "sum/2+velocity", "-sum+velocity",
        "velocity+2*sum", "velocity-sum/2", "Integer*sum+velocity", "subs+velocity",
        "xreplace+velocity", "sum/int64+velocity", "sum*int64+velocity",
        "int64*sum+velocity", "sum*float32+velocity", "sum/float32+velocity",
        "sum*Rational+velocity", "sum/Rational+velocity"])
def test_a_scaled_lazy_sum_still_refuses_another_dimension(make):
    """A number times, over or negating a lazy sum is a lazy sum: SymPy
    distributed it into a plain Add, which took a velocity silently."""
    L1, L2 = _expr("L1_sc", q(1, "km")), _expr("L2_sc", q(1, "m"))
    U1 = _expr("U1_sc", q(1, "mm/yr"))
    with pytest.raises(Exception, match=_REFUSED):
        make(L1 + L2, U1)


@pytest.mark.parametrize("make, value", [
    (lambda W: 2 * W, 2002.0),
    (lambda W: W / 2, 500.5),
    (lambda W: -W, -1001.0),
], ids=["2*sum", "sum/2", "-sum"])
def test_a_scaled_lazy_sum_follows_a_reassignment(make, value):
    L1, L2 = _expr("L1_scv", q(1, "km")), _expr("L2_scv", q(1, "m"))
    S = make(L1 + L2)
    assert _reduce(S) == pytest.approx(value)
    L1.sym = q(2, "km")
    assert _reduce(S) == pytest.approx(value * 2001.0 / 1001.0)


@pytest.mark.parametrize("make", [
    lambda M, W: M + W, lambda M, W: W + M, lambda M, W: M - W, lambda M, W: W - M,
], ids=["Matrix+sum", "sum+Matrix", "Matrix-sum", "sum-Matrix"])
def test_a_matrix_plus_a_lazy_sum_is_a_type_error(make):
    """As on development: a scalar sum and a Matrix do not add."""
    L1, L2 = _expr("L1_mx", q(1, "km")), _expr("L2_mx", q(1, "m"))
    with pytest.raises(TypeError):
        make(sympy.Matrix([[1]]), L1 + L2)


@pytest.mark.xfail(strict=True, reason="a substitution that makes the terms equal "
                   "collapses the sum to a product (2*L1), which is not a sum, so a term "
                   "added afterwards is not checked when it is built; the evaluate-time "
                   "check of UNFILED 139 refuses it, and flips this")
def test_a_collapsed_lazy_sum_plus_another_dimension_is_refused_when_evaluated():
    uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    L1, L2 = _expr("L1_coll", q(1, "km")), _expr("L2_coll", q(1, "m"))
    U1 = _expr("U1_coll", q(1, "mm/yr"))
    S = (L1 + L2).subs(L2, L1) + U1
    with pytest.raises(ValueError, match="(?i)dimension"):
        uw.function.evaluate(S, np.array([[0.5, 0.5]]))


@pytest.mark.xfail(strict=True, reason="simplify rebuilds the sum as a plain Add, so "
                   "a term added afterwards is not checked when it is built; the "
                   "evaluate-time check of UNFILED 139 refuses it, and flips this")
def test_a_simplified_lazy_sum_plus_another_dimension_is_refused_when_evaluated():
    uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    L1, L2 = _expr("L1_simp", q(1, "km")), _expr("L2_simp", q(1, "m"))
    U1 = _expr("U1_simp", q(1, "mm/yr"))
    S = sympy.simplify(L1 + L2) + U1
    with pytest.raises(ValueError, match="(?i)dimension"):
        uw.function.evaluate(S, np.array([[0.5, 0.5]]))


@pytest.mark.parametrize("make, value", [
    (lambda W, L3: W + L3, 1001.5),
    (lambda W, L3: L3 + W, 1001.5),
    (lambda W, L3: W + q(500, "mm"), 1001.5),
    (lambda W, L3: q(500, "mm") + W, 1001.5),
    (lambda W, L3: W - L3, 1000.5),
], ids=["sum+length", "length+sum", "sum+quantity", "quantity+sum", "sum-length"])
def test_a_term_of_one_dimension_extends_a_lazy_sum(make, value):
    """A length added to a lazy sum of lengths is taken, and stays lazy: a later
    reassignment of any term is seen."""
    L1, L2 = _expr("L1_ext", q(1, "km")), _expr("L2_ext", q(1, "m"))
    L3 = _expr("L3_ext", q(500, "mm"))
    S = make(L1 + L2, L3)
    assert _reduce(S) == pytest.approx(value)
    L1.sym = q(2, "km")
    assert _reduce(S) == pytest.approx(value + 1000.0)


@pytest.mark.xfail(strict=True, reason="a term reassigned to another dimension after "
                   "the sum is built is refused when the sum is evaluated; that is the "
                   "evaluate-time check of UNFILED 139, which flips this")
def test_a_term_reassigned_to_another_dimension_is_refused_when_evaluated():
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    L1, L2 = _expr("L1_re", q(1, "km")), _expr("L2_re", q(1, "m"))
    W = L1 + L2
    L2.sym = q(1, "s")
    with pytest.raises(ValueError, match="(?i)dimension"):
        uw.function.evaluate(W, np.array([[0.5, 0.5]]))


@pytest.mark.parametrize("make, value, dimension", [
    (lambda: _expr("L1_mx", q(1, "km")) + _expr("L2_mx", q(500, "m")), 1500.0, "m"),
    (lambda: _expr("L1_md", q(1, "km")) - _expr("L2_md", q(500, "m")), 500.0, "m"),
    (lambda: _expr("R1_mx", q(1, "1/s")) + _expr("R2_mx", q(1, "1/ms")), 1001.0, "1/s"),
    (lambda: _expr("R2_md", q(1, "1/ms")) - _expr("R1_md", q(1, "1/s")), 999.0, "1/s"),
], ids=["km-plus-m", "km-less-m", "per-s-plus-per-ms", "per-ms-less-per-s"])
def test_mixed_units_of_one_dimension_without_reference_quantities(make, value, dimension):
    """Each term at its SI value (UNFILED 103): 1 km + 500 m is 1500 m, not 501."""
    e = make()
    assert _reduce(e) == pytest.approx(value)
    assert (1 * uw.get_units(e)).dimensionality == q(1, dimension)._pint_qty.dimensionality


@pytest.mark.parametrize("route", ["graph", "expanded"])
def test_a_source_in_mixed_units_solves_at_its_si_value(route):
    """1/s + 1/ms is 1001/s (it solved as 2/s, adding raw magnitudes)."""
    uw.use_jit_route(route)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        values = []
        for name, source in (("mixed", _expr(f"R1_sv_{route}", q(1, "1/s")) + _expr(f"R2_sv_{route}", q(1, "1/ms"))),
                             ("si", _expr(f"R3_sv_{route}", q(1001, "1/s")))):
            u = uw.discretisation.MeshVariable(f"u_{name}_{route}", mesh, 1, degree=1)
            s = uw.systems.Poisson(mesh, u_Field=u)
            s.constitutive_model = uw.constitutive_models.DiffusionModel
            s.f = source / q(1, "1/s")
            s.add_dirichlet_bc(0.0, "Left")
            s.add_dirichlet_bc(0.0, "Right")
            s.solve()
            values.append(float(np.asarray(u.data).max()))
        assert values[0] == pytest.approx(values[1], rel=1e-9)
    finally:
        uw.use_jit_route(None)
