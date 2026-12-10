"""The exponential (ETD) stress step in the elastic limit.

With x = mu dt / eta, one ETD-1 step from rest under a strain rate E stores the
stress 2 eta (1 - exp(-x)) E = 2 mu dt phi(x) E, phi = (1 - exp(-x)) / x -> 1: the
elastic increment 2 mu dt E survives however stiff the dashpot. The first ETD-2
step (no strain-rate history yet) stores 2 eta (1 - phi) E -> mu dt E.

Written as differences of the coefficients, (1 - alpha) and (1 - phi) cancel
catastrophically as x -> 0, and the integrator clamped alpha = phi = 1 below
x = 1e-12, which removed the increment altogether (the velocity-driven solve then
had no stiffness). Checked here in simple shear u = (y, 0), E_xy = 1/2, mu = 1,
dt = 0.01, from x = 1e-2 to x = 1e-32 (eta = 1e30): the stored stress against the
closed form, with a constant viscosity (numerical coefficients) and a viscosity
that is an expression (symbolic coefficients, evaluated pointwise); and the
coefficients themselves down to x = 1e-300.
"""
import math

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

MU, DT = 1.0, 0.01
ETAS = [1.0, 1.0e4, 1.0e8, 1.0e11, 1.0e14, 1.0e30]


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _one_step_stress(eta, order, symbolic=False, model="isotropic"):
    """tau_xy stored after one step of simple shear from rest."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    # an expression equal to eta to rounding, which has no float value
    eta_value = eta * (1.0 + 1.0e-14 * x) if symbolic else eta
    if model == "isotropic":
        stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            stokes.Unknowns, order=order, integrator="etd", objective_rate="none")
        stokes.constitutive_model.Parameters.shear_viscosity_0 = eta_value
    else:
        stokes.constitutive_model = uw.constitutive_models.TransverseIsotropicVEPFlowModel(
            stokes.Unknowns, order=order, integrator="etd")
        stokes.constitutive_model.Parameters.shear_viscosity_0 = eta_value
        stokes.constitutive_model.Parameters.shear_viscosity_1 = eta_value
        stokes.constitutive_model.Parameters.director = sympy.Matrix([0, 1])
    stokes.constitutive_model.Parameters.shear_modulus = MU
    stokes.bodyforce = sympy.Matrix([0.0, 0.0])
    stokes.tolerance = 1.0e-10
    # The step's stiffness is 2 eta (1 - phi) ~ 2 mu dt, not the raw eta the ETD
    # model reports as its viscosity: the automatic 1/eta pressure preconditioner
    # is ~1e-30 at eta = 1e30 (a zero pivot), so it is given the step's own scale.
    stokes.saddle_preconditioner = 1.0 / (MU * DT)
    for wall in ("Left", "Right", "Top", "Bottom"):
        stokes.add_dirichlet_bc((y, 0.0), wall)
    stokes.solve(timestep=DT, zero_init_guess=True)
    tau = stokes.Unknowns.DFDt.psi_star[0].sym[0, 1]
    return float(np.asarray(uw.function.evaluate(tau, np.array([[0.5, 0.5]]))).ravel()[0])


def _expected(eta, order):
    x = MU * DT / eta
    if order == 1:
        return eta * -np.expm1(-x)            # 2 eta (1 - alpha) E, E = 1/2
    # 2 eta (1 - phi) E = eta (x - (1 - e^-x)) / x, from its series for small x
    if x < 1.0e-3:
        return eta * (x / 2 - x**2 / 6 + x**3 / 24 - x**4 / 120)
    return eta * (x + np.expm1(-x)) / x


@pytest.mark.parametrize("symbolic", [False, True], ids=["constant", "expression"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("eta", ETAS)
def test_the_elastic_increment_survives_a_stiff_dashpot(eta, order, symbolic):
    expected = _expected(eta, order)
    got = _one_step_stress(eta, order, symbolic)
    assert abs(got - expected) <= 1.0e-7 * abs(expected), (eta, order, got, expected)


@pytest.mark.parametrize("eta", [1.0, 1.0e14, 1.0e30])
def test_the_transversely_isotropic_model(eta):
    expected = _expected(eta, 1)
    got = _one_step_stress(eta, 1, model="ti")
    assert abs(got - expected) <= 1.0e-7 * abs(expected), (eta, got, expected)


@pytest.mark.parametrize("first_order", [True, False], ids=["etd1", "etd2"])
def test_the_coefficients_keep_their_digits(first_order):
    """1 - phi and phi - alpha against their closed forms (mpmath, 700 digits),
    numerical and symbolic, from x = 1e-300 to x = 40."""
    import mpmath
    from underworld3.systems.ddt import _create_exp_coefficients, _update_exp_values

    mpmath.mp.dps = 700  # 1 - exp(-1e-300) needs ~650 digits
    coeffs = _create_exp_coefficients(0)
    tau = sympy.Symbol("tau", positive=True)
    for x in [1.0e-300, 1.0e-32, 1.0e-16, 1.0e-12, 1.0e-8, 1.0e-4, 9.99e-4, 1.0e-3, 0.1, 1.0, 40.0]:
        X = mpmath.mpf(x)
        alpha = mpmath.exp(-X)
        phi = alpha if first_order else -mpmath.expm1(-X) / X
        want = [float(1 - phi), float(phi - alpha)]
        _update_exp_values(coeffs, x, 1.0, first_order=first_order)
        got = [float(coeffs[2].sym), float(coeffs[3].sym)]
        _update_exp_values(coeffs, x, tau, first_order=first_order)
        # the symbolic forms evaluated in double precision, as the kernels do
        sym = [float(sympy.lambdify(tau, uw.function.expressions.unwrap(c.sym),
                                    modules=[{"expm1": math.expm1}, "math"])(1.0))
               for c in coeffs[2:4]]
        for w, g, s_ in zip(want, got, sym):
            for value in (g, s_):
                assert abs(value - w) <= 1.0e-12 * abs(w), (x, first_order, w, g, s_)
