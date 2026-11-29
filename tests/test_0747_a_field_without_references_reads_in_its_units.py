r"""A variable with units in a model without reference quantities reads and writes
in its units (UNFILED 104).

With strict units off, a variable may have units with no reference quantities;
it works in SI (its numbers are SI values, as solvers and ``evaluate`` read them).
But ``.array`` came back a plain array labelled with the declared unit, so
``.array.to(...)`` said the variable had no units, and a km variable read its SI
numbers as km. Assigning a quantity stored its declared magnitude (1 km as 1, so
1 m). ``.array`` now shows the SI numbers in the declared unit, ``.to()`` works,
and an assigned quantity is stored as its SI value; ``evaluate`` and
``uw.get_units`` agree with it (UNFILED 103).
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
    return uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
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
    result = uw.function.evaluate(L.sym[0], np.array([[0.5, 0.5]]))
    joined = q(float(np.asarray(result).ravel()[0]), str(result.units))
    assert joined.to("km")._pint_qty.magnitude == pytest.approx(1.0)


def test_a_vector_variable_with_units():
    V = uw.discretisation.MeshVariable("V_km104", _mesh(), 2, degree=1, units="km")
    V.data[:] = 3000.0
    assert np.asarray(V.array).ravel()[0] == pytest.approx(3.0)
    V.array[...] = q(2, "km")
    assert V.data.ravel()[0] == pytest.approx(2000.0)


def test_a_degC_variable_reads_its_kelvin_numbers_in_degC():
    T = uw.discretisation.MeshVariable("T_C104", _mesh(), 1, degree=1, units="degC")
    T.data[:] = 300.0                                 # SI: 300 K
    assert np.asarray(T.array.to("K")).ravel()[0] == pytest.approx(300.0)
