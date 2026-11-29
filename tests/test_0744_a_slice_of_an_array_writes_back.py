r"""A slice of a variable's ``.array`` writes back (UNFILED 106).

With units and scaling on, ``T.array[:2]`` is a converted copy of the stored
numbers, not a view of them, so ``v = T.array[:2]; v[...] = uw.quantity(800,
"K")`` changed the copy and the write was lost with no error. A slice now
writes back through the variable when it is modified, converted and scaled as
``T.array[:2] = ...`` is. ``T.array[:, 0, 0] *= 2`` works as before.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture
def units_model():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"), temperature=q(1000, "K"))
    yield uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
                                       maxCoords=(q(1000, "km"), q(1000, "km")))
    uw.reset_default_model()


def test_a_slice_assigned_writes_back(units_model):
    T = uw.discretisation.MeshVariable("T_sl", units_model, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    v = T.array[:2]
    v[...] = q(800, "K")
    got = np.asarray(T.array).ravel()
    assert got[:2] == pytest.approx([800.0, 800.0])
    assert got[2] == pytest.approx(500.0)
    assert T.data.ravel()[0] == pytest.approx(0.8)          # stored non-dimensional


def test_a_slice_modified_in_place_writes_back(units_model):
    T = uw.discretisation.MeshVariable("T_sl2", units_model, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    v = T.array[:2]
    v *= 2
    assert np.asarray(T.array).ravel()[:3] == pytest.approx([1000.0, 1000.0, 500.0])


def test_the_augmented_assignment_idiom_still_works(units_model):
    T = uw.discretisation.MeshVariable("T_sl3", units_model, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    T.array[:, 0, 0] *= 2
    assert np.asarray(T.array).ravel()[0] == pytest.approx(1000.0)


def test_a_slice_of_a_vector_variable_writes_back(units_model):
    V = uw.discretisation.MeshVariable("V_sl", units_model, 2, degree=1, units="m/s")
    V.array[...] = q(1, "m/s")
    v = V.array[:1]
    v[...] = q(3, "m/s")
    got = np.asarray(V.array)
    assert got[0].ravel() == pytest.approx([3.0, 3.0])
    assert got[1].ravel() == pytest.approx([1.0, 1.0])


def test_a_variable_without_units_is_unchanged():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    T = uw.discretisation.MeshVariable("T_sl4", mesh, 1, degree=1)
    T.data[:] = 1.0
    v = T.array[:2]
    v[...] = 5.0
    assert T.data.ravel()[:3] == pytest.approx([5.0, 5.0, 1.0])


def test_a_view_of_a_slice_writes_back(units_model):
    T = uw.discretisation.MeshVariable("T_sl5", units_model, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    s = T.array[:3]
    t = s[1:]
    t[...] = q(100, "K")
    assert np.asarray(T.array).ravel()[:4] == pytest.approx([500.0, 100.0, 100.0, 500.0])


@pytest.mark.parametrize("derive", [lambda s: s.copy(), lambda s: s * 2],
                         ids=["copy", "product"])
def test_an_array_derived_from_a_slice_does_not_write_back(units_model, derive):
    T = uw.discretisation.MeshVariable("T_sl6", units_model, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    w = derive(T.array[:2])
    w[...] = q(0, "K")
    assert np.asarray(T.array).ravel()[:3] == pytest.approx([500.0, 500.0, 500.0])
