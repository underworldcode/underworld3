r"""Power-law viscoelastic creep, and the pointwise implicit solve it rests on.

The dashpot creeps as :math:`\dot{\boldsymbol\varepsilon}^v = \boldsymbol\tau\,
(\tau_{II}/\tau_0)^{n-1}/(2\eta_0)`: :math:`\eta_0` the viscosity at the reference
stress :math:`\tau_0`, :math:`n` the stress exponent (``n = 1`` is linear
Maxwell). A backward-Euler step is a radial return: the stress is the trial
stress times the ratio :math:`r`, the root of :math:`r + g\,r^n = 1` with
:math:`g = x\,(T/\tau_0)^{n-1}`, :math:`T` the trial stress's second invariant and
:math:`x = \Delta t\,\mu/\eta_0`. ``PowerLawRatio(g, n)`` is that root, a pointwise
implicit solve: a short Newton loop in the compiled kernel, its derivative from
the implicit function theorem (decision 6 of the design note).

Oracles: the closed form of the cubic for n = 3; the scalar recurrence of the
step for a uniform strain (exact in the space); the steady stress of simple
shear at a constant rate, :math:`\tau_{ss} = (2\eta_0\dot\varepsilon\,\tau_0^{n-1})^{1/n}`.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3._solid_laws import PowerLawRatio

pytestmark = pytest.mark.level_2

MU, K, ETA0, TAU0 = 1.0, 5.0 / 3.0, 1.0, 1.0e-2


def _global_max(local):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def _cubic_ratio(g):
    """The root of r + g r^3 = 1 in closed form."""
    g = np.asarray(g, dtype=float)
    return 2 / np.sqrt(3 * g) * np.sinh(np.arcsinh(1.5 * np.sqrt(3 * g)) / 3)


@pytest.mark.tier_b
def test_the_ratio_is_the_root_of_its_equation():
    """Against the cubic's closed form over 20 decades of g, its derivative
    against the implicit function theorem's and a central difference, and r = 1
    at g = 0."""
    g = np.logspace(-10, 10, 81)
    numeric = np.array([float(PowerLawRatio(sympy.Float(v), sympy.Integer(3))) for v in g])
    assert np.abs(numeric - _cubic_ratio(g)).max() < 1.0e-14
    assert PowerLawRatio(sympy.Integer(0), sympy.Integer(3)) == 1
    s = sympy.Symbol("g", positive=True)
    derivative = sympy.lambdify(s, sympy.diff(PowerLawRatio(s, sympy.Integer(3)), s), "numpy")
    for v in (1.0e-3, 0.5, 40.0):
        central = (_cubic_ratio(v * (1 + 1e-6)) - _cubic_ratio(v * (1 - 1e-6))) / (2e-6 * v)
        assert abs(derivative(v) - central) < 1.0e-6 * abs(central)


def _law(solver, n, order=1):
    solver.constitutive_model = uw.constitutive_models.solid.PowerLawViscoelastic
    law = solver.constitutive_model
    law.order = order
    law.stress_exponent = n
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = K
    law.Parameters.shear_viscosity = ETA0
    law.Parameters.reference_stress = TAU0
    solver.tolerance = 1.0e-11
    return law


def _stored(var):
    data = np.asarray(var.data).reshape(-1, var.num_components)
    out = np.empty((data.shape[0],) + var.sym.shape)
    for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
        out[:, i, j] = data[:, atom.component]
    return out


def _numpy_ratio(g, n):
    r = (1 + g) ** (-1.0 / n)
    for _ in range(60):
        r = r - (r + g * r**n - 1) / (1 + n * g * r ** (n - 1))
    return r


STRAIN = {2: np.array([[0.010, 0.004], [0.004, -0.003]]),
          3: np.array([[0.010, 0.004, -0.002], [0.004, -0.003, 0.001],
                       [-0.002, 0.001, 0.005]])}


@pytest.mark.tier_b
@pytest.mark.parametrize("form,dim,n,order", [("displacement", 2, 3, 1), ("mixed", 2, 3, 1),
                                              ("mixed", 3, 3, 1), ("mixed", 2, 5, 1),
                                              ("mixed", 2, 3, 2)])
def test_under_fixed_strain_each_step_is_the_radial_return(form, dim, n, order):
    """A uniform strain held on every wall: after each step the viscous strain
    at every integration point is the scalar recurrence's (backward Euler, or
    BDF2 after a backward-Euler first step), with the ratio from the cubic's
    closed form (n = 3) or a converged Newton."""
    dt = 0.5
    E = STRAIN[dim]
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=0.5)
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    _law(solver, n, order=order)
    exact = sympy.Matrix(E) * sympy.Matrix(mesh.X).reshape(dim, 1)
    walls = ("Left", "Right", "Bottom", "Top") + (("Front", "Back") if dim == 3 else ())
    for wall in walls:
        solver.add_essential_bc(exact.T, wall)
    e = E - np.trace(E) / 3 * np.eye(dim)
    v, v_previous = np.zeros((dim, dim)), np.zeros((dim, dim))
    for k in range(4):
        solver.solve(timestep=dt)
        # BDF2 at a constant step (ratio 1) after a backward-Euler first step
        a1, a2, beta = (4 / 3, 1 / 3, 2 / 3) if (order == 2 and k > 0) else (1.0, 0.0, 1.0)
        trial = 2 * MU * (e - (a1 * v - a2 * v_previous))
        J2 = 0.5 * (np.sum(trial**2) + (np.trace(trial) ** 2 if dim == 2 else 0.0))
        g = beta * dt * MU / ETA0 * (J2 / TAU0**2) ** ((n - 1) / 2)
        r = _cubic_ratio(g) if n == 3 else _numpy_ratio(g, n)
        v, v_previous = e - r * trial / (2 * MU), v
        error = np.abs(_stored(solver.law_state["viscous_strain"]) - v).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * np.abs(e).max()


@pytest.mark.tier_b
@pytest.mark.parametrize("form,order", [("displacement", 1), ("mixed", 2)])
def test_in_a_units_model_the_stress_is_the_radial_return_in_pascal(form, order):
    """With reference quantities: moduli in GPa, the reference stress in MPa, a
    viscosity in Pa s and a step in years. The viscous strain is the recurrence's,
    computed in SI, and uw.function.evaluate reads the stress and its deviator in
    pascal before the steps and after each, 2 mu (e - ev) and that less K tr(eps)."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = (uw.systems.Elasticity if form == "displacement"
                  else uw.systems.Elasticity_Mixed)(mesh)
        solver.constitutive_model = uw.constitutive_models.solid.PowerLawViscoelastic
        law = solver.constitutive_model
        law.order = order
        law.stress_exponent = 3
        law.Parameters.shear_modulus = uw.quantity(30, "GPa")
        law.Parameters.bulk_modulus = uw.quantity(50, "GPa")
        law.Parameters.shear_viscosity = uw.quantity(1.0e19, "Pa*s")
        law.Parameters.reference_stress = uw.quantity(300, "MPa")
        solver.tolerance = 1.0e-11
        E = STRAIN[2]
        exact = sympy.Matrix(E) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(exact.T, wall)
        mu, bulk, dt_years = 30.0e9, 50.0e9, 10.0
        x = mu * dt_years * 365.25 * 86400.0 / 1.0e19
        e = E - np.trace(E) / 3 * np.eye(2)
        points = solver.u.coords            # this rank's own nodes, with their units

        def stresses_are(viscous):
            tau = 2 * mu * (e - viscous)
            sigma = tau + bulk * np.trace(E) * np.eye(2)
            for expression, expected in ((solver.stress_deviator, tau), (solver.stress, sigma)):
                value = uw.function.evaluate(expression, points)
                assert uw.units(str(uw.get_units(value))).dimensionality == \
                    uw.units("Pa").dimensionality
                pascal = np.asarray(value.to("Pa")).reshape(-1, 2, 2)
                error = np.abs(pascal - expected).max(initial=0.0)
                assert _global_max(error) < 1.0e-6 * np.abs(expected).max()

        v, v_previous = np.zeros((2, 2)), np.zeros((2, 2))
        solver.solve()                                   # elastic, before a step
        stresses_are(v)
        for k in range(3):
            solver.solve(timestep=uw.quantity(dt_years, "year"))
            a1, a2, beta = (4 / 3, 1 / 3, 2 / 3) if (order == 2 and k > 0) else (1.0, 0.0, 1.0)
            trial = 2 * mu * (e - (a1 * v - a2 * v_previous))
            J2 = 0.5 * (np.sum(trial**2) + np.trace(trial) ** 2)
            r = _cubic_ratio(beta * x * J2 / 300.0e6**2)
            v, v_previous = e - r * trial / (2 * mu), v
            error = np.abs(_stored(solver.law_state["viscous_strain"]) - v).max(initial=0.0)
            assert _global_max(error) < 1.0e-8 * np.abs(e).max()
            stresses_are(v)
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


@pytest.mark.tier_b
@pytest.mark.parametrize("form,n,order", [("displacement", 3, 1), ("mixed", 3, 2),
                                          ("mixed", 3.5, 2)])
def test_pure_shear_under_a_constant_traction_creeps_at_the_closed_form_rate(form, n, order):
    """Stress-controlled, so the solved displacement shows the compiled stress:
    pure shear sigma = diag(s, -s) under constant tractions creeps at
    rate = s (s/tau0)^(n-1)/(2 eta0), u_x = x (s/(2 mu) + rate t), u_y = -y (...),
    linear in time and so exact for either order, with the step changing.
    (With fixed displacements, as in the other tests, a kernel solving the wrong
    equation was seen only through Newton's iteration count.)"""
    stress = 0.02
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    _law(solver, n, order=order)
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_natural_bc([-stress, 0.0], "Right")       # minus the traction (s, 0)
    solver.add_natural_bc([0.0, stress], "Top")          # minus the traction (0, -s)
    rate = stress * (stress / TAU0) ** (n - 1) / (2 * ETA0)
    t = 0.0
    for dt in (0.1, 0.15, 0.1, 0.2, 0.05):
        solver.solve(timestep=dt)
        t += dt
        X = np.asarray(solver.u.coords)
        U = np.asarray(solver.u.array).reshape(-1, 2)
        strain = stress / (2 * MU) + rate * t
        error = max(np.abs(U[:, 0] - X[:, 0] * strain).max(initial=0.0),
                    np.abs(U[:, 1] + X[:, 1] * strain).max(initial=0.0))
        # measured at most 3e-12 of the strain at np 1, 2 and 4 (2026-12-15); a
        # kernel solving with the wrong exponent, one Newton iteration, or from
        # r = 1 for two, misses by 4e-3 to 7e-2
        assert _global_max(error) < 1.0e-9 * strain


@pytest.mark.tier_b
@pytest.mark.parametrize("form,n,A,stress", [("displacement", 3, 2.0e3, 0.02),
                                             ("mixed", 3.5, 1.0e4, -0.02)])
def test_a_bar_under_uniaxial_stress_creeps_at_the_laboratory_rate(form, n, A, stress):
    """A flow law measured in uniaxial tests, rate = A |sigma|^n along the load, is
    this law with eta0 = 1/(3^((n+1)/2) A tau0^(n-1)), tau0 any reference stress:
    under a uniaxial sigma the deviator along the load is 2 sigma/3 and tau_II =
    |sigma|/sqrt(3). A 3-D bar pulled or pushed along x, its sides free: u_x =
    x (sigma/E + rate t), and half the creep rate, of the other sign, across it.
    The walls are rollers that meet at a corner, which leave the mixed form's
    displacement block singular (a uniform dilation) unless it has a penalty."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * 3, maxCoords=(1.0,) * 3,
                                             cellSize=0.5)
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    law = _law(solver, n)
    law.Parameters.shear_viscosity = 1.0 / (3 ** ((n + 1) / 2) * A * TAU0 ** (n - 1))
    if form == "mixed":
        solver.penalty = 1.0
    for axis, wall in enumerate(("Left", "Front", "Bottom")):
        solver.add_essential_bc([0.0 if i == axis else None for i in range(3)], wall)
    solver.add_natural_bc([-stress, 0.0, 0.0], "Right")  # minus the traction
    young = 9 * K * MU / (3 * K + MU)
    poisson = (3 * K - 2 * MU) / (2 * (3 * K + MU))
    rate = np.sign(stress) * A * abs(stress) ** n
    t = 0.0
    for dt in (0.3, 0.5, 0.4):
        solver.solve(timestep=dt)
        t += dt
        X = np.asarray(solver.u.coords)
        U = np.asarray(solver.u.array).reshape(-1, 3)
        along = stress / young + rate * t
        across = -poisson * stress / young - rate * t / 2
        error = np.abs(U - X * np.array([along, across, across])).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * abs(along)
    assert abs(rate * t) > 0.5 * abs(stress / young)     # the creep is not lost in the elastic strain


@pytest.mark.tier_b
@pytest.mark.parametrize("form,order", [("displacement", 1), ("mixed", 2)])
def test_relaxation_converges_at_the_schemes_order(form, order):
    """Under a strain held on every wall the invariant of the stress relaxes as
    tau(t) = tau_i (1 + (n-1) x_i t)^(-1/(n-1)), x_i = (mu/eta0)(tau_i/tau0)^(n-1),
    the continuous solution: the error at t = 0.3, where 0.6 of the stress is
    left, falls by 2^order as the step halves (measured: 0.96 and 2.03). The end
    time is short of t = 1, near which the error of BDF2's first,
    backward-Euler, step cancels that of the others and an order means nothing."""
    n, t_end, E = 3, 0.3, STRAIN[2]
    e = E - np.trace(E) / 3 * np.eye(2)
    initial = 2 * MU * e
    invariant = np.sqrt(0.5 * (np.sum(initial**2) + np.trace(initial) ** 2))
    x = MU / ETA0 * (invariant / TAU0) ** (n - 1)
    exact = initial * (1 + (n - 1) * x * t_end) ** (-1.0 / (n - 1))
    errors = []
    for steps in (10, 20):
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = (uw.systems.Elasticity if form == "displacement"
                  else uw.systems.Elasticity_Mixed)(mesh)
        _law(solver, n, order=order)
        wall_displacement = sympy.Matrix(E) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(wall_displacement.T, wall)
        for _ in range(steps):
            solver.solve(timestep=t_end / steps)
        tau = np.asarray(uw.function.evaluate(solver.stress_deviator, solver.u.coords))
        errors.append(_global_max(np.abs(tau.reshape(-1, 2, 2) - exact).max(initial=0.0)))
    observed = np.log2(errors[0] / errors[1])
    assert abs(observed - order) < 0.1, (observed, errors)


@pytest.mark.tier_b
def test_an_exponent_of_one_is_maxwell():
    """n = 1: the dashpot is linear, and every step is the Maxwell law's."""
    E = STRAIN[2]
    out = []
    for law_name in ("PowerLawViscoelastic", "MaxwellViscoelastic"):
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = uw.systems.Elasticity_Mixed(mesh)
        solver.constitutive_model = getattr(uw.constitutive_models.solid, law_name)
        law = solver.constitutive_model
        if law_name == "PowerLawViscoelastic":
            law.stress_exponent = 1
            law.Parameters.reference_stress = TAU0
        law.Parameters.shear_modulus = MU
        law.Parameters.bulk_modulus = K
        law.Parameters.shear_viscosity = ETA0
        solver.tolerance = 1.0e-11
        exact = sympy.Matrix(E) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(exact.T, wall)
        for dt in (0.3, 0.7, 0.2):
            solver.solve(timestep=dt)
        out.append(np.array(solver.law_state["viscous_strain"].data, copy=True))
    assert _global_max(np.abs(out[0] - out[1]).max(initial=0.0)) < 1.0e-12


@pytest.mark.tier_b
@pytest.mark.parametrize("n,order", [(3, 1), (3, 2), (5, 1)])
def test_simple_shear_at_a_constant_rate_reaches_the_steady_stress(n, order):
    """The shear box driven at a constant rate: the stress rises elastically and
    levels at the steady creep stress, tau_ss = (2 eta0 eps_dot tau0^(n-1))^(1/n),
    at either order (a fixed point of both schemes), with Newton converging as a
    consistent tangent makes it."""
    V0, dt, steps = 0.5, 0.25, 30
    eps_dot = V0                                   # gamma_dot / 2 on a unit-height box
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(-1.0, -0.5),
                                        maxCoords=(1.0, 0.5))
    solver = uw.systems.Elasticity_Mixed(mesh)
    law = _law(solver, n, order=order)
    law.Parameters.shear_viscosity = 1.0e3
    top = uw.expression(r"d_{\rm top,pl}", 0.0, "displacement of the top")
    solver.add_essential_bc([top, 0.0], "Top")
    solver.add_essential_bc([-top, 0.0], "Bottom")
    solver.add_essential_bc([None, 0.0], "Left")
    solver.add_essential_bc([None, 0.0], "Right")
    newton = []
    for k in range(1, steps + 1):
        top.sym = V0 * k * dt
        solver.solve(timestep=dt)
        newton.append(solver.snes.getIterationNumber())
    # the primitive's derivative is the implicit function theorem's: 4 Newton
    # iterations a step at n = 3 and 5 to 7 at n = 5; with it zeroed, 11 to 20
    # and 50 to 55 (measured 2026-12-15)
    assert max(newton) <= 9, newton
    points = np.asarray(solver.u.coords)[:4]
    tau = np.asarray(uw.function.evaluate(solver.stress[0, 1], points)).reshape(-1)
    steady = (2 * 1.0e3 * eps_dot * TAU0 ** (n - 1)) ** (1.0 / n)
    assert _global_max(np.abs(tau - steady).max(initial=0.0)) < 1.0e-6 * steady


@pytest.mark.tier_b
def test_what_the_power_law_refuses():
    """The exponent is a number: 1, or 3 and above (between 1 and 3 the
    derivative of the invariant's power is singular at rest), and the law
    describes itself."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.PowerLawViscoelastic
    law = solver.constitutive_model
    for bad in (2, 0, -1, sympy.Symbol("n"), "three", float("inf"), float("nan")):
        with pytest.raises((ValueError, TypeError), match="exponent"):
            law.stress_exponent = bad
    law.stress_exponent = 3.5
    assert law.stress_exponent == 3.5
    law.stress_exponent = np.int64(5)                  # a numpy number is a number
    assert law.stress_exponent == 5
    # a ratio whose g overflows (a huge invariant at a large exponent) is the
    # limit r = 0, not NaN
    assert float(PowerLawRatio(sympy.oo, sympy.Integer(3))) == 0.0
    with pytest.raises(ValueError, match="positive"):
        law.Parameters.reference_stress = 0.0
    assert "solid.PowerLawViscoelastic" in uw.utilities.capabilities.families()["constitutive_models"]


@pytest.mark.tier_b
def test_in_a_units_model_a_reference_stress_that_is_not_a_stress_is_refused():
    """With reference quantities, tau_0 in the units of something else is refused
    when it is set, and tau_0 left at its default, a bare 1, by the first solve,
    a step or not; set in MPa, the same solver steps."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = uw.systems.Elasticity_Mixed(mesh)
        solver.constitutive_model = uw.constitutive_models.solid.PowerLawViscoelastic
        P = solver.constitutive_model.Parameters
        P.shear_modulus = uw.quantity(30, "GPa")
        P.bulk_modulus = uw.quantity(50, "GPa")
        P.shear_viscosity = uw.quantity(1.0e19, "Pa*s")
        exact = sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(exact.T, wall)
        step = uw.quantity(10, "year")
        for bad in (uw.quantity(1.0e19, "Pa*s"), uw.quantity(300, "m")):
            with pytest.raises(ValueError, match="reference_stress has the dimension of Pa"):
                P.reference_stress = bad
        for timestep in (None, step):
            with pytest.raises(ValueError, match="'reference_stress' was left at its default"):
                solver.solve(timestep=timestep)
        P.reference_stress = uw.quantity(300, "MPa")
        solver.solve(timestep=step)
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)
