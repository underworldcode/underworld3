"""The split transversely isotropic model's step, and the stretch term of the
deformation-convected step, against closed forms down to the elastic limit.

The split model (``TransverseIsotropicVEPSplitFlowModel``) is built at order 1,
with no strain-rate history, but its two branches took the second-order
coefficients: the step was alpha sigma* + 2 eta (1 - phi_2) E with the
(phi - alpha) E* term it pairs with missing. Under a constant strain rate the
stress then rose at half the elastic rate and settled at 2 eta E (1 - phi_2)/(1 - alpha)
(0.55 of 2 eta E at dt = tau) instead of 2 eta E. At order 1 both branches take
the ETD-1 step, which is exact for a constant strain rate:
sigma_{n+1} = alpha sigma_n + 2 eta (1 - alpha) E. The parallel branch's cap on
x also kept its digits only above x ~ 1e-16 (1 - exp(-c x) with no expm1).

Checked in simple shear u = (y, 0), E_xy = 1/2, mu = 1, eta_0 = eta_1 = eta, no
yield, over several steps from x = 3 to x = 1e-32: simple shear across the
director is the parallel branch's, so the stress takes the Maxwell step on that
branch's x, capped (the default, x -> (1 - e^-cx)/c, c = 1) or not; pure
shear is the matrix branch's, which takes the exact Maxwell step. And the stretch term of ``convected_step="deformation"``,
b^2 / ((1 - a) 2 lambda) in E_eff with b = lambda (1 - (1 + x) e^-x),
lambda = eta / mu: formed without cancellation (#1382), it is checked in the
first step from rest, beside the carried unit conformation, from x = 1e-2 to
x = 1e-10.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

MU = 1.0


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _simple_shear(build, dt, steps, component=(0, 1), flow=None):
    """The stored stress component after each of ``steps`` steps of u = (y, 0)
    (or ``flow(x, y)``)."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    build(stokes)
    stokes.bodyforce = sympy.Matrix([0.0, 0.0])
    stokes.tolerance = 1.0e-10
    # the step's stiffness, ~ mu dt in the elastic limit
    stokes.saddle_preconditioner = 1.0 / (MU * dt)
    velocity = (y, 0.0) if flow is None else flow(x, y)
    for wall in ("Left", "Right", "Top", "Bottom"):
        stokes.add_dirichlet_bc(velocity, wall)
    out = []
    for k in range(steps):
        stokes.solve(timestep=dt, zero_init_guess=(k == 0))
        tau = stokes.Unknowns.DFDt.psi_star[0].sym[component]
        out.append(float(np.asarray(uw.function.evaluate(tau, np.array([[0.5, 0.5]]))).ravel()[0]))
    return np.array(out)


def _maxwell_steps(eta, dt, steps, cap=0.0, strain_rate=0.5):
    """2 eta E-scaled stress after each Maxwell step under a constant strain-rate
    component (E_xy = 1/2 by default): exact, or with the split model's
    parallel-branch cap, x -> (1 - e^-cx)/c."""
    x = MU * dt / eta
    if cap > 0.0:
        x = -np.expm1(-cap * x) / cap
    alpha, gain = np.exp(-x), 2 * eta * strain_rate * -np.expm1(-x)
    sigma, out = 0.0, []
    for _ in range(steps):
        sigma = alpha * sigma + gain
        out.append(sigma)
    return np.array(out)


def _split(eta, cap):
    def build(stokes):
        cm = uw.constitutive_models.TransverseIsotropicVEPSplitFlowModel(stokes.Unknowns)
        cm.tau_par_cap_factor = cap
        stokes.constitutive_model = cm
        cm.Parameters.shear_viscosity_0 = eta
        cm.Parameters.shear_viscosity_1 = eta
        cm.Parameters.director = sympy.Matrix([0, 1])
        cm.Parameters.shear_modulus = MU
    return build


@pytest.mark.parametrize("eta,dt,steps", [(1.0, 3.0, 4), (1.0, 1.0, 6), (1.0, 0.1, 4),
                                          (1.0e4, 1.0, 3), (1.0e14, 0.01, 2), (1.0e30, 0.01, 2)],
                         ids=["x=3", "x=1", "x=0.1", "x=1e-4", "x=1e-16", "x=1e-32"])
@pytest.mark.parametrize("cap", [1.0, 0.0], ids=["capped", "uncapped"])
def test_the_split_model_takes_the_maxwell_step(eta, dt, steps, cap):
    """Simple shear across a director (0, 1) is the parallel branch's: the
    Maxwell step on its (capped) x."""
    expected = _maxwell_steps(eta, dt, steps, cap)
    got = _simple_shear(_split(eta, cap), dt, steps)
    assert np.abs(got - expected).max() <= 1.0e-7 * np.abs(expected).max(), (got, expected)


@pytest.mark.parametrize("eta,dt,steps", [(1.0, 3.0, 4), (1.0, 1.0, 4), (1.0e4, 1.0, 3), (1.0e30, 0.01, 2)],
                         ids=["x=3", "x=1", "x=1e-4", "x=1e-32"])
def test_the_split_model_matrix_branch_takes_the_maxwell_step(eta, dt, steps):
    """Pure shear u = (x, -y), E_xx = 1, with the director (0, 1) is the matrix
    branch's (eta_0, uncapped): sigma_xx takes the exact Maxwell step."""
    expected = _maxwell_steps(eta, dt, steps, strain_rate=1.0)
    got = _simple_shear(_split(eta, 1.0), dt, steps, component=(0, 0), flow=lambda x, y: (x, -y))
    assert np.abs(got - expected).max() <= 1.0e-7 * np.abs(expected).max(), (got, expected)


@pytest.mark.parametrize("eta", [1.0, 1.0e2, 1.0e4, 1.0e8],
                         ids=["x=1e-2", "x=1e-4", "x=1e-6", "x=1e-10"])
def test_the_deformation_step_stretch_term(eta):
    """E_eff_xx of the first step from rest under u = (y, 0), upper-convected with
    convected_step="deformation": the carried unit conformation,
    alpha mu dt^2 / (2 eta), plus the stretch b^2 / ((1 - a) 2 lambda)."""
    dt = 0.01
    x = MU * dt / eta
    lam = eta / MU
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=1, integrator="etd", objective_rate="upper_convected",
        convected_step="deformation")
    stokes.constitutive_model = cm
    cm.Parameters.shear_viscosity_0 = eta
    cm.Parameters.shear_modulus = MU
    coords = np.asarray(v.coords)
    v.array[:, 0, 0] = coords[:, 1]
    v.array[:, 0, 1] = 0.0
    cm.Parameters.dt_elastic = dt
    cm._update_history_coefficients()
    got = float(np.asarray(uw.function.evaluate(cm.E_eff.sym[0, 0], np.array([[0.5, 0.5]]))).ravel()[0])
    # 1 - (1 + x) e^-x without its cancellation: x (phi - alpha), by its series for small x
    gap = x * (x / 2 - x**2 / 3 + x**3 / 8 - x**4 / 30) if x < 1.0e-3 \
        else -np.expm1(-x) - x * np.exp(-x)
    b = lam * gap
    expected = np.exp(-x) * MU * dt**2 / (2 * eta) + b**2 / (-np.expm1(-x) * 2 * lam)
    assert abs(got - expected) <= 1.0e-10 * abs(expected), (got, expected)
