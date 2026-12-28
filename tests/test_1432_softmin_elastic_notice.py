"""#1432: an elastic yielding model on the smooth yield law is told, once per
model, that the law is paid for again at every step.

The default yield law (``yield_mode = "softmin"``, δ = 0.1, sqrt smoother,
``"onset"`` anchor) gives up a little of the stress short of yield. A viscous
model gives it up once; an elastic one gives it up again at every step, because
the stress history keeps the lowered stress (measured: 11 % of a stress held near
0.8 of yield over 16 steps). The law is not changed here; the run is told, and
pointed at ``"min"``. Every solver that carries a stress history tells it, and a
multi-material model is told about its yielding constituents.
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]
CM = uw.constitutive_models


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _mesh():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    return mesh, v, p


def _sheared(solver, mesh):
    x, y = mesh.X
    for side in ("Top", "Bottom", "Left", "Right"):
        solver.add_dirichlet_bc((y - 0.5, 0.0), side)
    solver.petsc_use_pressure_nullspace = True
    return solver


def _vep(unknowns, yield_stress=1.0, **kwargs):
    cm = CM.ViscoElasticPlasticFlowModel(unknowns, order=1, **kwargs)
    cm.Parameters.shear_modulus = 1.0
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.yield_stress = yield_stress
    return cm


def _stokes(cls=None):
    mesh, v, p = _mesh()
    stokes = _sheared((cls or uw.systems.Stokes)(mesh, velocityField=v, pressureField=p), mesh)
    stokes.constitutive_model = _vep(stokes.Unknowns)
    return stokes


def _navier(cls):
    mesh, v, p = _mesh()
    ns = _sheared(cls(mesh, velocityField=v, pressureField=p, rho=1.0, order=1), mesh)
    ns.constitutive_model = _vep(ns.Unknowns)
    return ns


def _ti_vep():
    mesh, v, p = _mesh()
    stokes = _sheared(uw.systems.Stokes(mesh, velocityField=v, pressureField=p), mesh)
    cm = CM.TransverseIsotropicVEPFlowModel(stokes.Unknowns, order=1)
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.shear_viscosity_1 = 0.5
    cm.Parameters.shear_modulus = 1.0
    cm.Parameters.director = sympy.Matrix([[0, 1]])
    cm.Parameters.yield_stress = 1.0
    stokes.constitutive_model = cm
    return stokes


def _multi_material(yielding=True):
    mesh, v, p = _mesh()
    stokes = _sheared(uw.systems.Stokes(mesh, velocityField=v, pressureField=p), mesh)
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_degree=1)
    swarm.populate(fill_param=3)
    material.array[:, 0, 0] = (np.asarray(swarm.coords)[:, 0] > 0.5).astype(int)
    a = _vep(stokes.Unknowns, yield_stress=0.3 if yielding else sympy.oo, material_name="A")
    b = _vep(stokes.Unknowns, yield_stress=sympy.oo, material_name="B")
    stokes.constitutive_model = uw.MultiMaterialConstitutiveModel(stokes.Unknowns, material, [a, b])
    return stokes


def _sheet():
    mesh, _, _ = _mesh()
    sheet = uw.systems.ThinSheet(mesh)
    sheet.constitutive_model = _vep(sheet.Unknowns)
    sheet.add_essential_bc([0, 0], "Left")
    sheet.add_essential_bc([0.1, 0], "Right")
    return sheet


SOLVERS = {
    "stokes": _stokes,
    "ve_stokes": lambda: _stokes(uw.systems.VE_Stokes),
    "ti_vep": _ti_vep,
    "multi_material": _multi_material,
    "thin_sheet": _sheet,
    "navier_stokes": lambda: _navier(uw.systems.NavierStokes),
    "navier_stokes_slcn": lambda: _navier(uw.systems.NavierStokesSLCN),
}


def _notices(solver, steps=2):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(steps):
            solver.solve(timestep=0.1)
    return [str(w.message) for w in caught if "#1432" in str(w.message)]


@pytest.mark.parametrize("build", SOLVERS.values(), ids=SOLVERS.keys())
def test_an_elastic_yielding_model_on_the_default_law_is_told_once(build):
    notices = _notices(build())
    assert len(notices) == 1
    assert "yield_mode='min'" in notices[0] and "delta^2 f / (4 (1 - f))" in notices[0]
    # "min" fails from a warm start where the whole domain yields at the guess, on
    # the second step after a held traction changes: the notice gives the remedy
    assert "first two steps after each change of a held traction" in notices[0]
    assert "zero_init_guess=True" in notices[0]


@pytest.mark.parametrize("setting", ["min", "delta_zero", "no_yield", "no_yield_in_an_expression",
                                     "multi_material_no_yield"])
def test_a_model_that_does_not_pay_for_the_law_each_step_is_not_told(setting):
    if setting == "no_yield":
        solver = _stokes()
        solver.constitutive_model.Parameters.yield_stress = sympy.oo
    elif setting == "no_yield_in_an_expression":
        solver = _stokes()
        solver.constitutive_model.Parameters.yield_stress = uw.expression(
            r"\tau_{y,1432}", sympy.oo, "never yields")
    elif setting == "multi_material_no_yield":
        solver = _multi_material(yielding=False)
    else:
        solver = _stokes()
    if setting == "min":
        solver.constitutive_model.yield_mode = "min"
    elif setting == "delta_zero":
        solver.constitutive_model.yield_softness = 0.0
    assert not _notices(solver)


def test_the_yield_anchor_is_not_described_as_losing_stress():
    """The "yield" anchor stiffens the law below yield instead: the notice names
    the anchor and does not quote the onset anchor's loss."""
    solver = _stokes()
    solver.constitutive_model.yield_anchor = "yield"
    (notice,) = _notices(solver)
    assert "yield_anchor='yield'" in notice and "11 %" not in notice
    assert "zero_init_guess=True" in notice


def test_each_model_put_on_the_solver_is_told():
    solver = _stokes()
    assert len(_notices(solver)) == 1
    solver.constitutive_model = _vep(solver.Unknowns, yield_stress=0.5)
    assert len(_notices(solver)) == 1
