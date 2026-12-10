"""A viscoelastic model's stiffness K is the step's, not the dashpot's.

The Stokes solver preconditions the pressure Schur complement with 1/K, and K
also scales the grad-div and boundary penalties. Over one step a Maxwell body is
as stiff as eta (1 - phi) with the exponential (ETD) integrator, and as
eta mu dt / (c0 eta + mu dt) with BDF: both tend to mu dt as the dashpot
stiffens. The ETD models (isotropic and transversely isotropic) and the
transversely isotropic model under BDF reported the raw eta instead: at
eta = 1e12 (x = mu dt / eta = 1e-14) the 1/eta-scaled pressure mass matrix fell
under PETSc's zero-pivot tolerance and the solve stopped. The isotropic BDF
model, whose K is already the step's stiffness, solved.

Checked here in simple shear u = (y, 0), E_xy = 1/2, mu = 1, dt = 0.01, with the
automatic preconditioner: the solve completes and stores the closed-form stress
from eta = 1 to eta = 1e30; and in the viscous limit (no elastic history) K is
the viscosity, as before.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

MU, DT = 1.0, 0.01
ETAS = [1.0, 1.0e6, 1.0e12, 1.0e30]
CASES = [("isotropic", "etd", 1), ("isotropic", "etd", 2), ("isotropic", "bdf", 1),
         ("ti", "etd", 1), ("ti", "bdf", 1)]


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _model(stokes, model, integrator, order, eta):
    if model == "isotropic":
        cm = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            stokes.Unknowns, order=order, integrator=integrator, objective_rate="none")
        stokes.constitutive_model = cm
        cm.Parameters.shear_viscosity_0 = eta
    else:
        cm = uw.constitutive_models.TransverseIsotropicVEPFlowModel(
            stokes.Unknowns, order=order, integrator=integrator)
        stokes.constitutive_model = cm
        cm.Parameters.shear_viscosity_0 = eta
        cm.Parameters.shear_viscosity_1 = eta
        cm.Parameters.director = sympy.Matrix([0, 1])
    cm.Parameters.shear_modulus = MU
    return cm


def _one_step_stress(eta, model, integrator, order):
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    _model(stokes, model, integrator, order, eta)
    stokes.bodyforce = sympy.Matrix([0.0, 0.0])
    stokes.tolerance = 1.0e-10
    for wall in ("Left", "Right", "Top", "Bottom"):
        stokes.add_dirichlet_bc((y, 0.0), wall)
    stokes.solve(timestep=DT, zero_init_guess=True)
    tau = stokes.Unknowns.DFDt.psi_star[0].sym[0, 1]
    return float(np.asarray(uw.function.evaluate(tau, np.array([[0.5, 0.5]]))).ravel()[0])


def _expected(eta, integrator, order):
    x = MU * DT / eta
    if integrator == "bdf":
        return eta * MU * DT / (eta + MU * DT)            # 2 eta_ve E, E = 1/2
    if order == 1:
        return eta * -np.expm1(-x)                         # 2 eta (1 - alpha) E
    if x < 1.0e-3:                                         # 2 eta (1 - phi) E
        return eta * (x / 2 - x**2 / 6 + x**3 / 24 - x**4 / 120)
    return eta * (x + np.expm1(-x)) / x


@pytest.mark.parametrize("model,integrator,order", CASES,
                         ids=[f"{m}-{i}{o}" for m, i, o in CASES])
@pytest.mark.parametrize("eta", ETAS)
def test_the_solve_completes_however_stiff_the_dashpot(eta, model, integrator, order):
    expected = _expected(eta, integrator, order)
    got = _one_step_stress(eta, model, integrator, order)
    assert abs(got - expected) <= 1.0e-7 * abs(expected), (eta, model, integrator, order, got, expected)


@pytest.mark.parametrize("model,integrator,order", CASES,
                         ids=[f"{m}-{i}{o}" for m, i, o in CASES])
def test_the_viscous_limit_keeps_the_viscosity(model, integrator, order):
    """No elastic history (no step set): K is the viscosity itself."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = _model(stokes, model, integrator, order, 3.0)
    cm._update_history_coefficients()
    K = uw.function.expressions.unwrap(cm.K.sym if hasattr(cm.K, "sym") else cm.K)
    assert float(K) == pytest.approx(3.0, rel=1.0e-12)
