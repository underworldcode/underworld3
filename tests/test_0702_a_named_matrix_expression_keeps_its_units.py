r"""evaluate of a named matrix-valued expression keeps its units (#1408).

``uw.expression(r"\mathbf{w}", 2*v.sym)`` evaluated to non-dimensional numbers
with no units, while ``evaluate(v.sym)`` returned dimensional values with
units; a scalar named expression kept its units. A named vector or tensor now
evaluates as its value does: ``evaluate(w)`` is ``2*evaluate(v.sym)`` with the
same units, through ``evaluate`` and ``global_evaluate``.

Two units models: one whose reference quantities the scaling keeps as given
(1 km, 1 mm/s, 1 kPa), and one with geophysical references that the scaling
rounds (2900 km, 5 cm/yr, 1e21 Pa s).
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_POINTS = np.array([[0.5, 0.5], [0.25, 0.75]])


@pytest.fixture(params=["exact", "default"])
def mesh(request):
    uw.reset_default_model()
    model = uw.get_default_model()
    if request.param == "exact":
        model.set_reference_quantities(length=q(1, "km"), velocity=q(1, "mm/s"),
                                       viscosity=q(1, "MPa*s"))
    else:
        model.set_reference_quantities(length=q(2900, "km"), velocity=q(5, "cm/yr"),
                                       viscosity=q(1e21, "Pa*s"))
    yield uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                            cellSize=0.25)
    uw.reset_default_model()


def _velocity(mesh):
    v = uw.discretisation.MeshVariable("v_nm", mesh, mesh.dim, degree=2, units="m/s")
    v.array[:, 0, 0] = q(1e-3, "m/s")
    v.array[:, 0, 1] = q(2e-3, "m/s")
    return v


def _stress(mesh):
    s = uw.discretisation.MeshVariable("s_nm", mesh, (2, 2), degree=1,
                                       vtype=uw.VarType.TENSOR, units="Pa")
    s.array[...] = q(3.0e3, "Pa")
    return s


def _same(named, plain, factor):
    assert getattr(named, "units", None) is not None, "the named expression lost its units"
    assert named.units == plain.units
    assert np.allclose(np.asarray(named), factor * np.asarray(plain), rtol=1e-10)


@pytest.mark.parametrize("evaluate", ["evaluate", "global_evaluate"])
def test_a_named_vector_keeps_its_units(mesh, evaluate):
    v = _velocity(mesh)
    w = uw.expression(r"\mathbf{w}", 2 * v.sym, "twice v")
    ev = getattr(uw.function, evaluate)
    _same(ev(w, _POINTS), ev(v.sym, _POINTS), 2.0)


@pytest.mark.parametrize("evaluate", ["evaluate", "global_evaluate"])
def test_a_named_tensor_keeps_its_units(mesh, evaluate):
    s = _stress(mesh)
    t = uw.expression(r"\boldsymbol{\tau}", 3 * s.sym, "three times s")
    ev = getattr(uw.function, evaluate)
    _same(ev(t, _POINTS), ev(s.sym, _POINTS), 3.0)


def test_a_named_scalar_keeps_its_units_as_before(mesh):
    v = _velocity(mesh)
    c = uw.expression(r"w_x", 2 * v.sym[0], "twice v_x")
    _same(uw.function.evaluate(c, _POINTS), uw.function.evaluate(v.sym[0], _POINTS), 2.0)
