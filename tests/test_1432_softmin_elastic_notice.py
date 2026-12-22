"""#1432: an elastic yielding model on the default smooth yield law is told, once,
that it loses stress at every step.

The default yield law (``yield_mode = "softmin"``, δ = 0.1) gives up a little of
the stress below yield. A viscous model gives it up once; an elastic one gives it
up again at every step, because the stress history keeps the lowered stress
(measured: 11 % of a stress held at 0.8 of yield over 16 steps). The law is not
changed here; the run is told, once, and pointed at ``"min"`` and a smaller δ.
"""
import warnings

import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _sheared_box(yield_stress=1.0, elastic=True):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    if elastic:
        stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            stokes.Unknowns, order=1)
        stokes.constitutive_model.Parameters.shear_modulus = 1.0
    else:
        stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel(
            stokes.Unknowns)
    params = stokes.constitutive_model.Parameters
    params.shear_viscosity_0 = 1.0
    params.yield_stress = yield_stress
    stokes.petsc_use_pressure_nullspace = True
    x, y = mesh.X
    for side in ("Top", "Bottom", "Left", "Right"):
        stokes.add_dirichlet_bc((y - 0.5, 0.0), side)
    return stokes


def _notices(stokes, steps=2):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(steps):
            stokes.solve(timestep=0.1)
    return [w for w in caught if "#1432" in str(w.message)]


def test_an_elastic_yielding_model_on_the_default_law_is_told_once():
    notices = _notices(_sheared_box())
    assert len(notices) == 1
    text = str(notices[0].message)
    assert "yield_mode" in text and "'min'" in text


# a viscous model gives up the stress once, as a change of law, not at every step
@pytest.mark.parametrize("setting", ["min", "delta_zero", "no_yield", "viscous"])
def test_a_model_that_does_not_lose_stress_this_way_is_not_told(setting):
    if setting == "no_yield":
        stokes = _sheared_box(yield_stress=sympy.oo)
    elif setting == "viscous":
        stokes = _sheared_box(elastic=False)
    else:
        stokes = _sheared_box()
    cm = stokes.constitutive_model
    if setting == "min":
        cm.yield_mode = "min"
    elif setting == "delta_zero":
        cm.yield_softness = 0.0
    assert not _notices(stokes)
