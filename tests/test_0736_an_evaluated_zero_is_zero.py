r"""Evaluating an expression adds nothing to it.

``uw.function.evaluate`` added a zero that varies with x to every expression,
so that each entry of an evaluated Matrix is an array. That zero was the
coordinate system's ``independent_of_N``, 1e-18*x*y: a real addition, 2.5e-19
at (0.5, 0.5). A field at zero evaluated to 2.5e-19, and a non-dimensional
result of 1e-14 was read with a 1e-5 error: ``uw.quantity(0.5, "s") * T`` at
1500 K gave 750.0079 K s with a one-million-year time scale, and
``uw.quantity(0.5, "kg") * T`` gave 250000750 K kg with a 1e24 kg mass scale.
The zero is now exact.

The tests use ``global_evaluate``, which evaluates each point on the rank that
holds it through the same evaluator, so they hold at any number of ranks.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture
def plain_field():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    T = uw.discretisation.MeshVariable("T_z", mesh, 1, degree=1)
    yield mesh, T
    uw.reset_default_model()


_POINTS = np.array([[0.5, 0.5], [0.3, 0.7]])


@pytest.mark.parametrize("make", [lambda T: T.sym[0], lambda T: 1.0e-30 * T.sym[0],
                                  lambda T: 2 * T.sym[0]], ids=["T", "1e-30*T", "2*T"])
def test_a_field_at_zero_evaluates_to_zero(plain_field, make):
    _mesh, T = plain_field
    T.data[:] = 0.0
    assert np.all(np.asarray(uw.function.global_evaluate(make(T), _POINTS)) == 0.0)


def test_a_small_value_is_exact(plain_field):
    _mesh, T = plain_field
    T.data[:] = 1.5
    got = np.asarray(uw.function.global_evaluate(1.0e-25 * T.sym[0], _POINTS)).ravel()
    assert got == pytest.approx([1.5e-25, 1.5e-25], rel=1e-13, abs=0)


def test_a_matrix_of_a_constant_and_a_field(plain_field):
    _mesh, T = plain_field
    T.data[:] = 3.0
    got = np.asarray(uw.function.global_evaluate(sympy.Matrix([[2, T.sym[0]]]), _POINTS)).reshape(2, 2)
    assert got[:, 0].tolist() == [2.0, 2.0]                  # a constant: exact
    assert got[:, 1] == pytest.approx([3.0, 3.0], rel=1e-13, abs=0)   # interpolated


@pytest.fixture
def units_field():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
        temperature=q(1000, "K"))
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
                                        maxCoords=(q(1000, "km"), q(1000, "km")))
    T = uw.discretisation.MeshVariable("T_zu", mesh, 1, degree=1, units="K")
    T.array[...] = q(1500, "K")
    yield T, q(np.array([[500.0, 500.0]]), "km")
    uw.reset_default_model()


@pytest.mark.parametrize("units", ["s", "kg", "m", "K"])
def test_a_quantity_times_a_field_is_exact_at_any_scale(units_field, units):
    T, point = units_field
    result = uw.function.global_evaluate(q(0.5, units) * T.sym[0], point)
    assert float(np.asarray(result).ravel()[0]) == pytest.approx(750.0, rel=1e-13, abs=0)


def test_an_order_one_value_is_unchanged(units_field):
    T, point = units_field
    result = uw.function.global_evaluate(T.sym[0], point)
    # interpolated: round-off of an ulp depends on the partition
    assert float(np.asarray(result).ravel()[0]) == pytest.approx(1500.0, rel=1e-13, abs=0)


def test_a_small_value_without_references_is_exact():
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        T = uw.discretisation.MeshVariable("T_zn", mesh, 1, degree=1, units="K")
        T.data[:] = 1500.0
        result = uw.function.global_evaluate(q(1.0e-24, "1/s") * T.sym[0], np.array([[0.5, 0.5]]))
        assert float(np.asarray(result).ravel()[0]) == pytest.approx(1.5e-21, rel=1e-13, abs=0)
    finally:
        uw.use_strict_units(strict)
        uw.reset_default_model()
