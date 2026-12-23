r"""Elastoplasticity: J2 (von Mises) and Drucker-Prager, with linear hardening.

The law is a closed-form radial return on the trial stress
:math:`\boldsymbol\tau^{\rm tr} = 2\mu(\mathbf e - \boldsymbol\varepsilon^p_n)`, whose
3-D invariant is :math:`T`: with the yield stress
:math:`\tau_y = \max(C\cos\phi + P\sin\phi, 0) + H\bar\varepsilon^p_n` (:math:`P` the
pressure, positive in compression), a point that yields takes
:math:`\Delta\bar\varepsilon^p = (T - \tau_y)/(2\mu + H)` and
:math:`\boldsymbol\tau = (1 - 2\mu\Delta\bar\varepsilon^p/T)\,\boldsymbol\tau^{\rm tr}`.

The oracles here are that scalar return, in numpy, along an imposed strain
path, and a body under constant tractions whose displacement is affine and in
closed form (so the solution itself shows the compiled stress, and a step that
unloads must stay elastic).
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

MU, K = 1.0, 5.0 / 3.0
COHESION = 1.0e-2


def _global_max(local):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def _solver(form, dim, cell=0.5):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=cell)
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    return mesh, solver


def _law(solver, friction_angle=0.0, hardening=0.0):
    solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
    law = solver.constitutive_model
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = K
    law.Parameters.cohesion = COHESION
    law.Parameters.friction_angle = friction_angle
    law.Parameters.hardening_modulus = hardening
    solver.tolerance = 1.0e-11
    return law


def _stored(var):
    data = np.asarray(var.data).reshape(-1, var.num_components)
    out = np.empty((data.shape[0],) + var.sym.shape)
    for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
        out[:, i, j] = data[:, atom.component]
    return out


def _invariant(tau):
    """The 3-D second invariant sqrt(tau:tau/2); in plane strain tau_zz = -tr tau."""
    J2 = 0.5 * np.sum(tau**2)
    if tau.shape[0] == 2:
        J2 += 0.5 * np.trace(tau) ** 2
    return np.sqrt(J2)


def _return(E, plastic, accumulated, friction_angle, hardening, mu=MU, bulk=K,
            cohesion=COHESION):
    """The scalar radial return at a uniform strain E: the plastic strain and the
    accumulated plastic strain at the end of the step."""
    dim = E.shape[0]
    e = E - np.trace(E) / 3 * np.eye(dim)
    pressure = -bulk * np.trace(E)
    trial = 2 * mu * (e - plastic)
    T = _invariant(trial)
    # past the apex the cohesion-and-pressure part is zero; the hardening stands
    yield_stress = (max(cohesion * np.cos(friction_angle) + pressure * np.sin(friction_angle), 0.0)
                    + hardening * accumulated)
    if T <= yield_stress:
        return plastic, accumulated
    step = (T - yield_stress) / (2 * mu + hardening)
    tau = (1 - 2 * mu * step / T) * trial
    return e - tau / (2 * mu), accumulated + step


# a shear with some compression, scaled along the path below
STRAIN = {2: np.array([[0.004, 0.009], [0.009, -0.010]]),
          3: np.array([[0.004, 0.009, -0.003], [0.009, -0.010, 0.002],
                       [-0.003, 0.002, 0.001]])}
# another shape of strain, for a leg that turns the strain's direction
TURN = {2: np.array([[0.010, -0.006], [-0.006, -0.012]]),
        3: np.array([[0.010, -0.006, 0.002], [-0.006, -0.012, 0.003],
                     [0.002, 0.003, 0.000]])}
# (STRAIN, TURN) scales: loading past yield, unloading, yielding again in the
# opposite direction, then legs that turn while yielding. The pressure stays
# above the apex of phi = 0.5 (with no hardening a point past it has no shear
# stiffness): test_past_the_apex_the_yield_stress_is_the_hardening goes there.
# The turn is taken in three steps: in one, perfectly plastic Drucker-Prager in
# the mixed form failed Newton's line search (each step that converges ends
# quadratically; measured 2026-12-15).
PATH = ((0.3, 0.0), (1.0, 0.0), (2.0, 0.0), (1.5, 0.0), (-0.5, 0.0), (-1.2, 0.0),
        (-1.2, 0.5), (-1.2, 1.0), (-1.2, 1.5), (-0.5, 2.0), (-0.5, 2.5))


def _traction(solver, name):
    """Pure shear by tractions: (s, 0) on the right wall, (0, -s) on the top,
    with Left and Bottom on rollers; returns s/2, an expression to set. (Half,
    times two: the displacement form does not build a natural condition whose
    component is an expression on its own.)"""
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([None, 0.0], "Bottom")
    half = uw.function.expression(rf"s_{{\rm {name}}}", 0.0, "half the applied shear stress")
    solver.add_natural_bc(half * sympy.Matrix([[-2, 0]]), "Right")   # minus the traction
    solver.add_natural_bc(half * sympy.Matrix([[0, 2]]), "Top")
    return half


@pytest.mark.tier_b
@pytest.mark.parametrize("form,dim,friction_angle,hardening,penalty",
                         [("displacement", 2, 0.0, 0.0, None), ("mixed", 2, 0.0, 0.0, 0.0),
                          ("mixed", 2, 0.5, 0.0, 0.0), ("mixed", 2, 0.0, 0.3, 0.0),
                          ("displacement", 2, 0.5, 0.3, None), ("mixed", 3, 0.5, 0.3, 0.0),
                          ("mixed", 2, 0.5, 0.3, 1.0)])
def test_along_a_strain_path_each_step_is_the_radial_return(form, dim, friction_angle,
                                                            hardening, penalty):
    """A uniform strain held on every wall, loaded past yield, unloaded,
    reloaded, then turned while yielding (so the flow direction is not the
    strain's): after each step the plastic strain and the accumulated plastic
    strain at every integration point are the scalar return's. With the mixed
    form's penalty too: the yield reads the mechanical pressure, not the solved
    one that the penalty moves."""
    mesh, solver = _solver(form, dim)
    law = _law(solver, friction_angle, hardening)
    if penalty is not None:
        solver.penalty = penalty
    scale = uw.function.expression(r"s_{\rm path}", 0.0, "the strain path's scale")
    turn = uw.function.expression(r"t_{\rm path}", 0.0, "the turning strain's scale")
    exact = ((scale * sympy.Matrix(STRAIN[dim]) + turn * sympy.Matrix(TURN[dim]))
             * sympy.Matrix(mesh.X).reshape(dim, 1))
    for wall in ("Left", "Right", "Bottom", "Top") + (("Front", "Back") if dim == 3 else ()):
        solver.add_essential_bc(exact.T, wall)
    plastic, accumulated = np.zeros((dim, dim)), 0.0
    for s, t in PATH:
        E = s * STRAIN[dim] + t * TURN[dim]
        scale.sym, turn.sym = s, t
        solver.solve(timestep=1.0)
        plastic, accumulated = _return(E, plastic, accumulated, friction_angle, hardening)
        size = np.abs(STRAIN[dim]).max()
        error = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * size
        stored = np.asarray(law.law_state["accumulated_plastic_strain"].data)
        assert _global_max(np.abs(stored - accumulated).max(initial=0.0)) < 1.0e-8 * size
    assert accumulated > 0.0                     # the path yields


@pytest.mark.tier_b
@pytest.mark.parametrize("form,degrees,hardening_GPa,penalty",
                         [("displacement", 0, None, None), ("mixed", 0, 3, 0.0),
                          ("displacement", 30, 3, None), ("mixed", 30, None, 0.0),
                          ("mixed", 30, 3, 1.0)])
def test_in_a_units_model_the_stress_is_the_return_in_pascal(form, degrees, hardening_GPa,
                                                             penalty):
    """With reference quantities: moduli in GPa, a cohesion in MPa, a friction
    angle in degrees, the hardening modulus set or left at its default. The plastic
    strain is the return's, computed in SI, and uw.function.evaluate reads the
    stress and its deviator in pascal before the steps and after each,
    2 mu (e - ep) and that less K tr(eps)."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh, solver = _solver(form, 2)
        solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
        law = solver.constitutive_model
        mu, bulk, cohesion = 30.0e9, 50.0e9, 200.0e6
        phi, hardening = np.radians(degrees), 1.0e9 * (hardening_GPa or 0)
        law.Parameters.shear_modulus = uw.quantity(30, "GPa")
        law.Parameters.bulk_modulus = uw.quantity(50, "GPa")
        law.Parameters.cohesion = uw.quantity(200, "MPa")
        if degrees:
            law.Parameters.friction_angle = uw.quantity(degrees, "degree")
        if hardening_GPa is not None:
            law.Parameters.hardening_modulus = uw.quantity(hardening_GPa, "GPa")
        solver.tolerance = 1.0e-11
        if penalty is not None:
            solver.penalty = penalty
        scale = uw.function.expression(r"s_{\rm path}", 0.0, "the strain path's scale")
        exact = scale * sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(exact.T, wall)
        points = solver.u.coords            # this rank's own nodes, with their units

        def stresses_are(E, plastic):
            tau = 2 * mu * (E - np.trace(E) / 3 * np.eye(2) - plastic)
            sigma = tau + bulk * np.trace(E) * np.eye(2)
            for expression, expected in ((solver.stress_deviator, tau), (solver.stress, sigma)):
                value = uw.function.evaluate(expression, points)
                assert uw.units(str(uw.get_units(value))).dimensionality == \
                    uw.units("Pa").dimensionality
                pascal = np.asarray(value.to("Pa")).reshape(-1, 2, 2)
                error = np.abs(pascal - expected).max(initial=0.0)
                assert _global_max(error) < 1.0e-6 * np.abs(expected).max()

        plastic, accumulated = np.zeros((2, 2)), 0.0
        scale.sym = 0.3
        solver.solve()                                   # elastic, before a step
        stresses_are(0.3 * STRAIN[2], plastic)
        for s in (0.3, 1.0, 1.5, 0.5):          # below yield, yielding twice, unloading
            scale.sym = s
            solver.solve(timestep=uw.quantity(1, "year"))
            E = s * STRAIN[2]
            plastic, accumulated = _return(E, plastic, accumulated, phi, hardening,
                                           mu=mu, bulk=bulk, cohesion=cohesion)
            error = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
            assert _global_max(error) < 1.0e-8 * np.abs(STRAIN[2]).max()
            stored = np.asarray(law.law_state["accumulated_plastic_strain"].data)
            assert _global_max(np.abs(stored - accumulated).max(initial=0.0)) \
                < 1.0e-8 * np.abs(STRAIN[2]).max()
            stresses_are(E, plastic)
        assert accumulated > 0.0                     # the path yields
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


# a dilation with shear: the pressure is past the apex at phi = 0.5
# (P = -K tr E = -0.0367 against -C cot(phi) = -0.0183)
APEX = np.array([[0.012, 0.003], [0.003, 0.010]])


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_past_the_apex_the_yield_stress_is_the_hardening(form):
    """Past the apex the cohesion-and-pressure part of the yield stress is zero
    and the hardening stands: the step returns onto H epsbar_p (consistent with
    the law's own yield stress at the end of the step), and a second step at the
    same strain is elastic."""
    friction_angle, hardening = 0.5, 0.3
    mesh, solver = _solver(form, 2)
    law = _law(solver, friction_angle, hardening)
    scale = uw.function.expression(r"s_{\rm apex}", 0.0, "the strain's scale")
    exact = scale * sympy.Matrix(APEX) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    plastic, accumulated = np.zeros((2, 2)), 0.0
    for s in (0.25, 1.0, 1.0, 1.0, 1.3):
        scale.sym = s
        solver.solve(timestep=1.0)
        plastic, accumulated = _return(s * APEX, plastic, accumulated, friction_angle, hardening)
        size = np.abs(APEX).max()
        error = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * size
        stored = np.asarray(law.law_state["accumulated_plastic_strain"].data)
        assert _global_max(np.abs(stored - accumulated).max(initial=0.0)) < 1.0e-8 * size
    assert -K * np.trace(APEX) < -COHESION / np.tan(friction_angle)      # past the apex
    assert accumulated > 0.0


@pytest.mark.tier_b
@pytest.mark.parametrize("form,friction_angle", [("displacement", 0.0), ("mixed", 0.0),
                                                 ("mixed", 0.4)])
def test_pure_shear_under_constant_tractions_hardens_at_the_closed_form(form, friction_angle):
    """Stress-controlled, so the solved displacement shows the compiled stress:
    pure shear sigma = diag(s, -s) (no pressure, so the yield stress is
    C cos(phi)) with hardening. Loading past yield, the plastic strain is
    (s - C cos(phi))/H along diag(1, -1); unloading is elastic; so
    u_x = x (s/(2 mu) + plastic), u_y = -y (...)."""
    hardening = 0.25
    mesh, solver = _solver(form, 2, cell=0.25)
    _law(solver, friction_angle, hardening)
    half = _traction(solver, "test")
    yield_stress = COHESION * np.cos(friction_angle)
    plastic = 0.0
    for s in (0.8, 1.3, 1.6, 1.4, 1.7):
        half.sym = s * yield_stress / 2
        solver.solve(timestep=1.0)
        plastic = max(plastic, (s - 1.0) * yield_stress / hardening)
        X = np.asarray(solver.u.coords)
        U = np.asarray(solver.u.array).reshape(-1, 2)
        strain = s * yield_stress / (2 * MU) + plastic
        error = max(np.abs(U[:, 0] - X[:, 0] * strain).max(initial=0.0),
                    np.abs(U[:, 1] + X[:, 1] * strain).max(initial=0.0))
        assert _global_max(error) < 1.0e-9 * strain


@pytest.mark.tier_b
def test_a_frictional_bar_on_corner_rollers_hardens_at_the_closed_form():
    """A 3-D bar squeezed along x, on rollers on three walls that meet at a
    corner: a uniform dilation is allowed, so the mixed form needs a penalty, and
    a frictional yield must read the mechanical pressure through it. Uniaxial
    stress -s: P = s/3 and tau_II = s/sqrt(3), so past yield epsbar_p =
    (s/sqrt(3) - C cos(phi) - s sin(phi)/3)/H, and the plastic strain is
    epsbar_p sqrt(3) diag(-2, 1, 1)/3."""
    friction_angle, hardening = 0.5, 0.5
    mesh, solver = _solver("mixed", 3)
    _law(solver, friction_angle, hardening)
    solver.penalty = 1.0
    for i, wall in enumerate(("Left", "Front", "Bottom")):
        solver.add_essential_bc([0.0 if j == i else None for j in range(3)], wall)
    half = uw.function.expression(r"s_{\rm bar}", 0.0, "half the squeeze")
    solver.add_natural_bc([2 * half, 0.0, 0.0], "Right")       # minus the traction
    young = 9 * K * MU / (3 * K + MU)
    poisson = (3 * K - 2 * MU) / (2 * (3 * K + MU))
    for s in (0.5 * COHESION, 3.0 * COHESION, 4.0 * COHESION):
        half.sym = s / 2
        solver.solve(timestep=1.0)
        accumulated = max(s / np.sqrt(3) - COHESION * np.cos(friction_angle)
                          - s * np.sin(friction_angle) / 3, 0.0) / hardening
        strain = (s / young * np.array([-1.0, poisson, poisson])
                  + accumulated / np.sqrt(3) * np.array([-2.0, 1.0, 1.0]))
        X = np.asarray(solver.u.coords)
        U = np.asarray(solver.u.array).reshape(-1, 3)
        error = np.abs(U - X * strain).max(initial=0.0)
        assert _global_max(error) < 1.0e-7 * np.abs(strain).max()
    assert accumulated > 0.0                     # the last loads yield


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_below_yield_it_is_linear_elastic(form):
    """A load below yield gives the linear elastic law's displacement, and the
    state stays zero."""
    results = []
    for law_class in ("LinearElastic", "ElastoPlastic"):
        mesh, solver = _solver(form, 2, cell=0.25)
        solver.constitutive_model = getattr(uw.constitutive_models.solid, law_class)
        law = solver.constitutive_model
        law.Parameters.shear_modulus = MU
        law.Parameters.bulk_modulus = K
        if law_class == "ElastoPlastic":
            law.Parameters.cohesion = COHESION
        solver.tolerance = 1.0e-11
        # a uniform stress, with no corner where it concentrates: shear at half
        # the yield stress, with some pressure
        solver.add_essential_bc([0.0, None], "Left")
        solver.add_essential_bc([None, 0.0], "Bottom")
        solver.add_natural_bc([-0.3 * COHESION, 0.0], "Right")
        solver.add_natural_bc([0.0, 0.7 * COHESION], "Top")
        solver.solve(timestep=1.0) if law_class == "ElastoPlastic" else solver.solve()
        results.append(np.asarray(solver.u.array).copy())
    assert _global_max(np.abs(results[0] - results[1]).max(initial=0.0)) < \
        1.0e-10 * _global_max(np.abs(results[0]).max(initial=0.0))
    state = law.law_state
    assert _global_max(np.abs(np.asarray(state["plastic_strain"].data)).max(initial=0.0)) == 0.0


@pytest.mark.tier_b
def test_between_steps_a_solve_is_elastic_about_the_state():
    """A solve without a time step neither yields nor changes the state: loaded
    further after a step, the stress is 2 mu (e - eps_p) of the state the step
    left, past the yield stress."""
    from underworld3.systems._integration_point_state import evaluate_at_integration_points
    mesh, solver = _solver("mixed", 2)
    law = _law(solver)
    scale = uw.function.expression(r"s_{\rm between}", 2.0, "the strain's scale")
    exact = scale * sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    solver.solve(timestep=1.0)
    plastic = _stored(law.law_state["plastic_strain"]).copy()
    assert _global_max(np.abs(plastic).max(initial=0.0)) > 0.0
    scale.sym = 3.0
    solver.solve()
    assert _global_max(np.abs(_stored(law.law_state["plastic_strain"]) - plastic)
                       .max(initial=0.0)) == 0.0
    E = 3.0 * STRAIN[2]
    e = E - np.trace(E) / 3 * np.eye(2)
    tau = evaluate_at_integration_points(solver.stress_deviator, mesh).reshape(-1, 2, 2)
    after_the_step, _ = _return(2.0 * STRAIN[2], np.zeros((2, 2)), 0.0, 0.0, 0.0)
    expected = 2 * MU * (e - after_the_step)
    assert _invariant(expected) > 1.2 * COHESION             # past the yield stress
    assert _global_max(np.abs(tau - expected).max(initial=0.0)) < 1.0e-9 * COHESION


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_after_the_first_step_no_solve_sets_the_solver_up_again(form):
    """Whether a step is under way is a runtime constant: after the first solve,
    neither a step nor a solve between steps derives the kernels again (that was
    most of a small problem's step). The new value still reaches them, as the
    displacement under constant tractions shows: a step yields, and a solve
    between steps at a higher load does not."""
    hardening = 0.25
    mesh, solver = _solver(form, 2)
    _law(solver, hardening=hardening)
    half = _traction(solver, "setup")
    half.sym = 0.8 * COHESION / 2
    solver.solve(timestep=1.0)
    setups, inner, snes = [], solver._setup_pointwise_functions, solver.snes

    def counted(*args, **kwargs):
        setups.append(1)
        return inner(*args, **kwargs)

    solver._setup_pointwise_functions = counted
    # (load, a step or not, the load the plastic strain has seen), over the cohesion
    for s, timestep, yielded in ((1.3, 1.0, 1.3), (1.6, None, 1.3), (1.6, 1.0, 1.6)):
        half.sym = s * COHESION / 2
        solver.solve(timestep=timestep)
        strain = s * COHESION / (2 * MU) + (yielded - 1.0) * COHESION / hardening
        X = np.asarray(solver.u.coords)
        U = np.asarray(solver.u.array).reshape(-1, 2)
        assert _global_max(np.abs(U[:, 0] - X[:, 0] * strain).max(initial=0.0)) < 1.0e-9 * strain
    assert not setups
    assert solver.snes is snes


@pytest.mark.tier_b
@pytest.mark.parametrize("form,friction_angle,penalty", [("displacement", 0.0, None),
                                                         ("mixed", 0.4, 0.0),
                                                         ("mixed", 0.4, 1.0)])
def test_newton_converges_on_the_consistent_tangent(form, friction_angle, penalty):
    """The return's derivative is the consistent tangent: a step past yield takes
    a few Newton iterations, where the elastic tangent takes many."""
    mesh, solver = _solver(form, 2, cell=0.25)
    _law(solver, friction_angle, hardening=0.25)
    if penalty is not None:
        solver.penalty = penalty
    half = _traction(solver, "newton")
    iterations = []
    for s in (0.9, 1.2, 1.5, 1.8):
        half.sym = s * COHESION * np.cos(friction_angle) / 2
        solver.solve(timestep=1.0)
        iterations.append(solver.snes.getIterationNumber())
    # measured 2 to 6 a step, both forms, J2 and Drucker-Prager: the first
    # iterate of a step that yields is elastic (the state starts on the yield
    # surface), then the convergence is quadratic. With the elastic tangent a
    # step past yield does not converge in 50.
    assert max(iterations) <= 7, iterations


@pytest.mark.tier_b
def test_what_the_plastic_law_refuses():
    """Parameters out of range; an initial stress (the yield would not see it)."""
    mesh, solver = _solver("mixed", 2)
    law = _law(solver)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="cohesion"):
            law.Parameters.cohesion = bad
    for bad in (-0.1, np.pi / 2, 2.0, float("nan")):
        with pytest.raises(ValueError, match="friction_angle"):
            law.Parameters.friction_angle = bad
    law.Parameters.friction_angle = uw.quantity(30.0, "degree")      # an angle, in radians
    assert abs(float(law.Parameters.friction_angle.sym) - np.radians(30.0)) < 1.0e-12
    with pytest.raises(ValueError, match="friction_angle"):
        law.Parameters.friction_angle = uw.quantity(30.0, "Pa")       # not an angle
    law.Parameters.friction_angle = 0.0
    for bad in (-0.1, float("inf")):
        with pytest.raises(ValueError, match="hardening_modulus"):
            law.Parameters.hardening_modulus = bad
    # a small strain, not rest: a solve at rest is a separate case (the zero
    # residual), not this test's
    exact = sympy.Matrix(0.1 * STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)

    solver.initial_stress = [[-1.0e-3, 0.0], [0.0, -1.0e-3]]
    with pytest.raises(ValueError, match="initial stress"):
        solver.solve(timestep=1.0)
    solver.initial_stress = [[0.0, 0.0], [0.0, 0.0]]

    # a value set through its expression is checked again at the solve
    for name, bad in (("friction_angle", 2.0), ("cohesion", -1.0), ("hardening_modulus", -0.5)):
        good = getattr(law.Parameters, name).sym
        getattr(law.Parameters, name).sym = bad
        with pytest.raises(ValueError, match=name):
            solver.solve(timestep=1.0)
        getattr(law.Parameters, name).sym = good
    solver.solve(timestep=1.0)


@pytest.mark.tier_b
def test_in_a_units_model_a_cohesion_or_hardening_that_is_not_a_stress_is_refused():
    """With reference quantities, a cohesion or a hardening modulus in the units of
    something else is refused when it is set, and a cohesion left at its default,
    a bare 1, by the first solve, a step or not; set in MPa, the same solver steps
    (the hardening modulus may stay at its default, 0)."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh, solver = _solver("mixed", 2)
        solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
        P = solver.constitutive_model.Parameters
        P.shear_modulus = uw.quantity(30, "GPa")
        P.bulk_modulus = uw.quantity(50, "GPa")
        exact = sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc(exact.T, wall)
        step = uw.quantity(1, "year")
        for name in ("cohesion", "hardening_modulus"):
            for bad in (uw.quantity(1.0e19, "Pa*s"), uw.quantity(300, "m")):
                with pytest.raises(ValueError, match=f"{name} has the dimension of Pa"):
                    setattr(P, name, bad)
        for timestep in (None, step):
            with pytest.raises(ValueError, match="'cohesion' was left at its default"):
                solver.solve(timestep=timestep)
        P.cohesion = uw.quantity(200, "MPa")
        solver.solve(timestep=step)
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


def _footing(form, cell):
    """Prandtl's strip footing, half model: a smooth rigid footing on
    0 <= x <= b of the top of [0, 4b] x [-4b, 0], a stiff spring on u_y (a
    natural condition that reads the displacement), rollers on the sides, the
    base fixed. Returns the solver, the settlement to set and the footing's
    pressure."""
    b = 1.0
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, -4.0 * b), maxCoords=(4.0 * b, 0.0),
                                             cellSize=cell)
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
    law = solver.constitutive_model
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = 10.0 * MU
    law.Parameters.cohesion = COHESION
    solver.tolerance = 1.0e-8
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    settlement = uw.function.expression(r"\delta_{\rm footing}", 0.0, "the footing's settlement")
    under = sympy.Piecewise((1, mesh.X[0] <= b + 1.0e-9), (0, True))
    pressure = 100.0 * MU / cell * (solver.u.sym[1] + settlement) * under
    solver.add_natural_bc(sympy.Matrix([[0, 1]]) * pressure, "Top")   # minus the traction
    return mesh, solver, settlement, pressure


@pytest.mark.tier_b
def test_the_strip_footing_levels_near_prandtls_limit_load():
    """Prandtl: a smooth rigid footing of half-width b pushed into a weightless
    J2 half-space levels at (2 + pi) C. On this coarse mesh (h = b/2) the mixed
    form levels 3.7% above it, measured; the error falls as h (5.255 at b/4,
    5.230 at b/5, 5.217 at b/6). The displacement form, at the same mesh, is
    farther off: 10.7% above (2.9 times the mixed form's excess; 2.5 times at
    b/4 and b/5), the stiffness of isochoric flow on its unknown alone."""
    levels = {}
    for form in ("mixed", "displacement"):
        mesh, solver, settlement, pressure = _footing(form, 0.5)
        for depth in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16):
            settlement.sym = depth
            solver.solve(timestep=1.0)
        levels[form] = uw.maths.BdIntegral(mesh, pressure, "Top").evaluate() / COHESION
    prandtl = 2.0 + np.pi
    assert prandtl < levels["mixed"] < 1.05 * prandtl, levels
    assert levels["displacement"] - prandtl > 2.0 * (levels["mixed"] - prandtl), levels
