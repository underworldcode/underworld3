r"""A variable with units in a model without reference quantities reads and writes
in its units (#1330).

With strict units off, a variable may have units with no reference quantities;
it works in SI (its numbers are SI values, as solvers and ``evaluate`` read them).
But ``.array`` came back a plain array labelled with the declared unit, so
``.array.to(...)`` said the variable had no units, and a km variable read its SI
numbers as km. Assigning a quantity stored its declared magnitude (1 km as 1, so
1 m). ``.array`` now shows the SI numbers in the declared unit, ``.to()`` works,
and an assigned quantity is stored as its SI value; ``evaluate`` and
``uw.get_units`` agree with it (#1325).

``w.array[...] = v.array`` stored the numbers ``v`` displays as SI numbers (2 km
copied as 2 m); the view is now converted by its units, a read-out in degC of a
field in K included (fields are declared in K, not degC). A plain
number written to ``.array`` is in the declared unit, what you see is what you
write: 3 written to a km variable reads back 3 km.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(autouse=True)
def lax_units_without_references():
    uw.reset_default_model()
    uw.use_strict_units(False)
    yield
    uw.use_strict_units(True)
    uw.reset_default_model()


def _mesh():
    """4x4 elements, so every rank holds cells and nodes at up to 4 ranks: the
    checks read each rank's own values (a 2x2 box leaves two of four empty)."""
    return uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))


def test_a_kelvin_variable_converts():
    T = uw.discretisation.MeshVariable("T_K104", _mesh(), 1, degree=1, units="K")
    T.data[:] = 300.0
    assert np.asarray(T.array.to("degC")).ravel()[0] == pytest.approx(26.85)


def test_a_km_variable_reads_its_si_numbers_in_km():
    L = uw.discretisation.MeshVariable("L_km104", _mesh(), 1, degree=1, units="km")
    L.data[:] = 2000.0                                # SI: 2000 m
    assert np.asarray(L.array).ravel()[0] == pytest.approx(2.0)
    assert np.asarray(L.array.to("m")).ravel()[0] == pytest.approx(2000.0)


def test_an_assigned_quantity_is_stored_as_its_si_value_and_evaluates_alike():
    mesh = _mesh()
    L = uw.discretisation.MeshVariable("L_set104", mesh, 1, degree=1, units="km")
    L.array[...] = q(1, "km")
    assert L.data.ravel()[0] == pytest.approx(1000.0)
    assert np.asarray(L.array).ravel()[0] == pytest.approx(1.0)
    # evaluate is rank-local: ask it at a point inside this rank's own cells
    result = uw.function.evaluate(L.sym[0], np.asarray(mesh._centroids)[:1])
    joined = q(float(np.asarray(result).ravel()[0]), str(result.units))
    assert joined.to("km")._pint_qty.magnitude == pytest.approx(1.0)


def test_a_vector_variable_with_units():
    V = uw.discretisation.MeshVariable("V_km104", _mesh(), 2, degree=1, units="km")
    V.data[:] = 3000.0
    assert np.asarray(V.array).ravel()[0] == pytest.approx(3.0)
    V.array[...] = q(2, "km")
    assert V.data.ravel()[0] == pytest.approx(2000.0)


def test_a_degC_read_out_copied_into_a_kelvin_variable_keeps_its_value():
    mesh = _mesh()
    v = uw.discretisation.MeshVariable("T_C104", mesh, 1, degree=1, units="K")
    w = uw.discretisation.MeshVariable("T_C104w", mesh, 1, degree=1, units="K")
    v.data[:] = 293.15                                 # SI: 293.15 K
    shown = v.array.to("degC")
    assert np.asarray(shown).ravel()[0] == pytest.approx(20.0)
    w.array[...] = shown
    assert w.data.ravel()[0] == pytest.approx(293.15)


# w.array[...] = v.array: the view is its numbers as displayed, in its units
@pytest.mark.parametrize("src_units, src_si, dst_units, dst_si", [
    ("km", 2000.0, "km", 2000.0),
    ("km", 2000.0, "m", 2000.0),
    ("K", 293.15, "K", 293.15),
    ("K", 293.15, "mK", 293.15),
], ids=["km-km", "km-m", "K-K", "K-mK"])
def test_an_array_copied_between_variables_keeps_its_value(src_units, src_si,
                                                           dst_units, dst_si):
    mesh = _mesh()
    v = uw.discretisation.MeshVariable("v_cp104", mesh, 1, degree=1, units=src_units)
    w = uw.discretisation.MeshVariable("w_cp104", mesh, 1, degree=1, units=dst_units)
    v.data[:] = src_si
    w.array[...] = v.array
    assert w.data.ravel()[0] == pytest.approx(dst_si)


def test_a_vector_array_copied_between_variables_keeps_its_value():
    mesh = _mesh()
    v = uw.discretisation.MeshVariable("V_cp104", mesh, 2, degree=1, units="km")
    w = uw.discretisation.MeshVariable("W_cp104", mesh, 2, degree=1, units="m")
    v.data[:] = 2000.0
    w.array[...] = v.array
    assert w.data.ravel()[0] == pytest.approx(2000.0)


# what you see is what you write: a plain number is in the declared unit
@pytest.mark.parametrize("units, written, si", [
    ("km", 3.0, 3000.0), ("mK", 300.0, 0.3), ("K", 300.0, 300.0)])
def test_a_plain_number_is_in_the_declared_unit(units, written, si):
    T = uw.discretisation.MeshVariable("T_pl104", _mesh(), 1, degree=1, units=units)
    T.array[...] = written
    assert T.data.ravel()[0] == pytest.approx(si)
    assert np.asarray(T.array).ravel()[0] == pytest.approx(written)


def test_a_plain_number_on_a_vector_is_in_the_declared_unit():
    V = uw.discretisation.MeshVariable("V_pl104", _mesh(), 2, degree=1, units="km")
    V.array[...] = 3.0
    assert V.data.ravel()[0] == pytest.approx(3000.0)


# a copy of another dimension is refused, as it is with reference quantities
@pytest.mark.parametrize("src_units, src_si, dst_units", [
    ("km", 2000.0, "K"), ("K", 293.15, "m"), ("km", 2000.0, "m/s")],
    ids=["km-into-K", "K-into-m", "km-into-m/s"])
def test_an_array_of_another_dimension_is_refused(src_units, src_si, dst_units):
    mesh = _mesh()
    v = uw.discretisation.MeshVariable("v_dm104", mesh, 1, degree=1, units=src_units)
    w = uw.discretisation.MeshVariable("w_dm104", mesh, 1, degree=1, units=dst_units)
    v.data[:] = src_si
    w.data[:] = 7.0
    with pytest.raises((ValueError, TypeError)):
        w.array[...] = v.array
    assert w.data.ravel()[0] == 7.0


def test_a_quantity_of_another_dimension_is_refused():
    T = uw.discretisation.MeshVariable("T_dq104", _mesh(), 1, degree=1, units="K")
    with pytest.raises((ValueError, TypeError)):
        T.array[...] = q(2, "km")


def test_an_array_with_units_is_refused_by_a_variable_without_units():
    mesh = _mesh()
    v = uw.discretisation.MeshVariable("v_nu104", mesh, 1, degree=1, units="km")
    w = uw.discretisation.MeshVariable("w_nu104", mesh, 1, degree=1)
    v.data[:] = 2000.0
    with pytest.raises(ValueError, match="no units"):
        w.array[...] = v.array
