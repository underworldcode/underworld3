r"""Elastoplasticity: J2 (von Mises) and Drucker-Prager, with linear hardening.

The law is a closed-form radial return on the trial stress
:math:`\boldsymbol\tau^{\rm tr} = 2\mu(\mathbf e - \boldsymbol\varepsilon^p_n)`, whose
3-D invariant is :math:`T`: with the yield stress
:math:`\tau_y = C\cos\phi + P\sin\phi + H\bar\varepsilon^p_n` (:math:`P` the pressure,
positive in compression), a point that yields takes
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


def _return(E, plastic, accumulated, friction_angle, hardening):
    """The scalar radial return at a uniform strain E: the plastic strain and the
    accumulated plastic strain at the end of the step."""
    dim = E.shape[0]
    e = E - np.trace(E) / 3 * np.eye(dim)
    pressure = -K * np.trace(E)
    trial = 2 * MU * (e - plastic)
    T = _invariant(trial)
    yield_stress = max(COHESION * np.cos(friction_angle) + pressure * np.sin(friction_angle)
                       + hardening * accumulated, 0.0)
    if T <= yield_stress:
        return plastic, accumulated
    step = (T - yield_stress) / (2 * MU + hardening)
    tau = (1 - 2 * MU * step / T) * trial
    return e - tau / (2 * MU), accumulated + step


# a shear with some compression, scaled along the path below
STRAIN = {2: np.array([[0.004, 0.009], [0.009, -0.010]]),
          3: np.array([[0.004, 0.009, -0.003], [0.009, -0.010, 0.002],
                       [-0.003, 0.002, 0.001]])}
# loading past yield, unloading, and loading again in another direction
PATH = (0.3, 1.0, 2.0, 1.5, -0.5, 2.5)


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
@pytest.mark.parametrize("form,dim,friction_angle,hardening",
                         [("displacement", 2, 0.0, 0.0), ("mixed", 2, 0.0, 0.0),
                          ("mixed", 2, 0.5, 0.0), ("mixed", 2, 0.0, 0.3),
                          ("displacement", 2, 0.5, 0.3), ("mixed", 3, 0.5, 0.3)])
def test_along_a_strain_path_each_step_is_the_radial_return(form, dim, friction_angle,
                                                            hardening):
    """A uniform strain held on every wall, loaded past yield, unloaded and
    reloaded: after each step the plastic strain and the accumulated plastic
    strain at every integration point are the scalar return's."""
    mesh, solver = _solver(form, dim)
    law = _law(solver, friction_angle, hardening)
    scale = uw.function.expression(r"s_{\rm path}", 0.0, "the strain path's scale")
    exact = scale * sympy.Matrix(STRAIN[dim]) * sympy.Matrix(mesh.X).reshape(dim, 1)
    for wall in ("Left", "Right", "Bottom", "Top") + (("Front", "Back") if dim == 3 else ()):
        solver.add_essential_bc(exact.T, wall)
    plastic, accumulated = np.zeros((dim, dim)), 0.0
    for s in PATH:
        E = s * STRAIN[dim]
        scale.sym = s
        solver.solve(timestep=1.0)
        plastic, accumulated = _return(E, plastic, accumulated, friction_angle, hardening)
        size = np.abs(STRAIN[dim]).max()
        error = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * size
        stored = np.asarray(law.law_state["accumulated_plastic_strain"].data)
        assert _global_max(np.abs(stored - accumulated).max(initial=0.0)) < 1.0e-8 * size
    assert accumulated > 0.0                     # the path yields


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
    expected = 2 * MU * (e - plastic)
    assert _invariant(expected[0]) > 1.2 * COHESION          # past the yield stress
    assert _global_max(np.abs(tau - expected).max(initial=0.0)) < 1.0e-9 * COHESION


@pytest.mark.tier_b
@pytest.mark.parametrize("form,friction_angle", [("displacement", 0.0), ("mixed", 0.4)])
def test_newton_converges_on_the_consistent_tangent(form, friction_angle):
    """The return's derivative is the consistent tangent: a step past yield takes
    a few Newton iterations, where the elastic tangent takes many."""
    mesh, solver = _solver(form, 2, cell=0.25)
    _law(solver, friction_angle, hardening=0.25)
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
    """Parameters out of range; an initial stress (the yield would not see it);
    a pressure-dependent yield with the mixed form's penalty (the yield reads the
    solved pressure, which the penalty moves)."""
    mesh, solver = _solver("mixed", 2)
    law = _law(solver)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="cohesion"):
            law.Parameters.cohesion = bad
    for bad in (-0.1, np.pi / 2, 2.0):
        with pytest.raises(ValueError, match="friction_angle"):
            law.Parameters.friction_angle = bad
    with pytest.raises(ValueError, match="radians"):
        law.Parameters.friction_angle = uw.quantity(30.0, "degree")
    with pytest.raises(ValueError, match="hardening_modulus"):
        law.Parameters.hardening_modulus = -0.1
    # a small strain, not rest: a solve at rest is a separate case (the zero
    # residual), not this test's
    exact = sympy.Matrix(0.1 * STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)

    solver.initial_stress = [[-1.0e-3, 0.0], [0.0, -1.0e-3]]
    with pytest.raises(ValueError, match="initial stress"):
        solver.solve(timestep=1.0)
    solver.initial_stress = [[0.0, 0.0], [0.0, 0.0]]

    law.Parameters.friction_angle = 0.4
    solver.penalty = 0.5
    with pytest.raises(ValueError, match="penalty"):
        solver.solve(timestep=1.0)
    law.Parameters.friction_angle = 0.0          # J2 reads no pressure: allowed
    solver.solve(timestep=1.0)
