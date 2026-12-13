"""A viscoelastic model's pressure preconditioner is scaled by the step's stiffness.

The Stokes solver preconditions the pressure Schur complement with the inverse
of the model's stiffness. Over one step a Maxwell body is
as stiff as eta (1 - phi) with the exponential (ETD) integrator, and as
eta mu dt / (c0 eta + mu dt) with BDF: both tend to mu dt as the dashpot
stiffens. The ETD models (isotropic and transversely isotropic) and the
transversely isotropic model under BDF gave it the raw eta (their K) instead: at
eta = 1e12 (x = mu dt / eta = 1e-14) the 1/eta-scaled pressure mass matrix fell
under PETSc's zero-pivot tolerance and the solve stopped. The isotropic BDF
model, whose viscosity is already the step's stiffness, solved.

Checked here in simple shear u = (y, 0), E_xy = 1/2, mu = 1, dt = 0.01, with the
automatic preconditioner: the solve completes and stores the closed-form stress
from eta = 1 to eta = 1e30; in the viscous limit (dt >> tau) the stiffness is the
viscosity. Only the preconditioner takes the step's stiffness: K, which also scales
the grad-div and boundary penalties, stays the dashpot's, and Nitsche and grad-div
solves keep their answers.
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


def test_the_viscous_limit_is_the_viscous_solve():
    """dt >> tau (x = 1e6): the step is the dashpot's, and the stress is 2 eta E."""
    eta = 2.0
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = _model(stokes, "isotropic", "etd", 1, eta)
    stokes.bodyforce = sympy.Matrix([0.0, 0.0])
    stokes.tolerance = 1.0e-10
    for wall in ("Left", "Right", "Top", "Bottom"):
        stokes.add_dirichlet_bc((y, 0.0), wall)
    stokes.solve(timestep=1.0e6 * eta / MU, zero_init_guess=True)
    stiffness = float(uw.function.expressions.unwrap(cm._preconditioner_stiffness))
    assert stiffness == pytest.approx(eta, rel=1.0e-12)
    tau = stokes.Unknowns.DFDt.psi_star[0].sym[0, 1]
    got = float(np.asarray(uw.function.evaluate(tau, np.array([[0.5, 0.5]]))).ravel()[0])
    assert got == pytest.approx(eta, rel=1.0e-8)                # 2 eta E, E = 1/2


@pytest.mark.parametrize("model,integrator,order", CASES,
                         ids=[f"{m}-{i}{o}" for m, i, o in CASES])
def test_K_stays_the_dashpots(model, integrator, order):
    """Only the preconditioner takes the step's stiffness: K, which scales the
    grad-div and boundary penalties, is unchanged (eta at dt = tau)."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = _model(stokes, model, integrator, order, 3.0)
    cm.Parameters.dt_elastic = 3.0
    cm._update_history_coefficients()
    K = float(uw.function.expressions.unwrap(cm.K.sym if hasattr(cm.K, "sym") else cm.K))
    if model == "isotropic" and integrator == "bdf":
        assert K == pytest.approx(3.0 * 3.0 / (3.0 + 3.0), rel=1.0e-12)   # eta mu dt / (eta + mu dt)
    else:
        assert K == pytest.approx(3.0, rel=1.0e-12)


def _penalised_solve(model, integrator, order, kind, old_preconditioner):
    """A buoyant box at dt = tau with a Nitsche free-slip top or a grad-div
    penalty; ``old_preconditioner`` gives the Schur preconditioner 1/K, as
    before the change."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = _model(stokes, model, integrator, order, 1.0)
    stokes.bodyforce = sympy.Matrix([0.0, -sympy.cos(sympy.pi * x)])
    stokes.tolerance = 1.0e-10
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    stokes.add_dirichlet_bc((0.0, None), "Left")
    stokes.add_dirichlet_bc((0.0, None), "Right")
    if kind == "nitsche":
        stokes.add_nitsche_bc(0.0, "Top")
    else:
        stokes.add_dirichlet_bc((None, 0.0), "Top")
        stokes.penalty = 10.0
    if old_preconditioner:
        stokes.saddle_preconditioner = 1 / cm.K
    stokes.solve(timestep=1.0, zero_init_guess=True)
    return np.asarray(v.array).reshape(-1, 2).copy()


@pytest.mark.parametrize("kind", ["nitsche", "grad_div"])
@pytest.mark.parametrize("model,integrator,order", [("isotropic", "etd", 1), ("isotropic", "etd", 2), ("ti", "bdf", 1)],
                         ids=["isotropic-etd1", "isotropic-etd2", "ti-bdf1"])
def test_the_penalties_keep_their_answers(model, integrator, order, kind):
    """The preconditioner moves no converged answer: the Nitsche and grad-div
    solves at dt = tau equal those preconditioned with 1/K."""
    new = _penalised_solve(model, integrator, order, kind, old_preconditioner=False)
    old = _penalised_solve(model, integrator, order, kind, old_preconditioner=True)
    assert np.abs(new - old).max() <= 1.0e-6 * np.abs(old).max(), np.abs(new - old).max() / np.abs(old).max()
