r"""Maxwell viscoelasticity: the first solid law with state.

The law stores a viscous strain :math:`\boldsymbol\varepsilon^v` at the
integration points and steps it by backward Euler. Over a step of length
:math:`\Delta t` with :math:`x = \Delta t\,\mu/\eta`, the deviatoric stress is
:math:`\boldsymbol\tau = 2\mu(\mathbf e - \boldsymbol\varepsilon^v_n)/(1 + x)`,
:math:`\mathbf e` the 3-D deviator of the strain, and after the step
:math:`\boldsymbol\varepsilon^v_{n+1} = \boldsymbol\varepsilon^v_n + \tfrac{x}{1+x}
(\mathbf e - \boldsymbol\varepsilon^v_n)`. The oracles are the discrete
recurrences, exact for a uniform strain (the affine displacement is in the
space): under fixed strain :math:`\boldsymbol\tau_n = 2\mu\,\mathbf e/(1+x)^n`;
under a constant load the creep of a confined column follows a scalar
recurrence to the relaxed limit :math:`\varepsilon = -q/K`.
"""

import types

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

MU, ETA = 1.0, 2.0                      # Maxwell time 2
TIGHT = 1.0e-9

STRAIN = {2: np.array([[0.010, 0.004], [0.004, -0.003]]),
          3: np.array([[0.010, 0.004, -0.002], [0.004, -0.003, 0.001],
                       [-0.002, 0.001, 0.005]])}

FORMS = {"displacement": lambda mesh: uw.systems.Elasticity(mesh, degree=2),
         "mixed": lambda mesh: uw.systems.Elasticity_Mixed(mesh, degree=2)}


def _maxwell(solver, K, mu=MU, eta=ETA):
    solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.constitutive_model.Parameters.shear_viscosity = eta
    solver.tolerance = 1.0e-10
    return solver.constitutive_model


def _deviator(M):
    return M - np.trace(M) / 3.0 * np.eye(M.shape[0])


def _stored(var):
    """An integration-point variable's values as ``(n,) + sym.shape``."""
    data = np.asarray(var.data).reshape(-1, var.num_components)
    out = np.empty((data.shape[0],) + var.sym.shape)
    for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
        out[:, i, j] = data[:, atom.component]
    return out


def _box(dim, cell=0.5):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=cell)


def _global_max(local):
    """A float's maximum over the ranks (each rank tests what it holds)."""
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def _walls(dim):
    return ("Left", "Right", "Bottom", "Top") + (("Front", "Back") if dim == 3 else ())


@pytest.mark.tier_b
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("dim", [2, 3])
def test_under_fixed_strain_the_stress_follows_the_backward_euler_recurrence(form, dim):
    r"""The displacement is held at an affine field on every wall. The viscous
    strain after :math:`n` steps is :math:`\mathbf e(1 - (1+x)^{-n})`, the
    deviatoric stress :math:`2\mu\mathbf e(1+x)^{-n}`, and the pressure stays
    :math:`-K\operatorname{tr}\boldsymbol\varepsilon`; in plane strain this checks
    the 3-D deviator (a 2-D one would relax a different stress)."""
    K, dt = 5.0 / 3.0, 0.5
    x = dt * MU / ETA
    E = STRAIN[dim]
    mesh = _box(dim)
    solver = FORMS[form](mesh)
    _maxwell(solver, K)
    exact = sympy.Matrix(E) * sympy.Matrix(mesh.X).T
    for wall in _walls(dim):
        solver.add_essential_bc(exact.T, wall)
    e = _deviator(E)
    # this rank's own points (a point another rank holds is not answered here)
    points = np.asarray(solver.u.coords)[:3]
    for n in range(1, 6):
        solver.solve(timestep=dt)
        assert solver.snes.getConvergedReason() > 0
        viscous = _stored(solver.law_state["viscous_strain"])
        error = np.abs(viscous - e * (1 - (1 + x) ** -n)).max(initial=0.0)
        assert _global_max(error) < TIGHT * np.abs(e).max()
        sigma = np.asarray(uw.function.evaluate(solver.stress, points)).reshape(-1, dim, dim)
        expected = K * np.trace(E) * np.eye(dim) + 2 * MU * e * (1 + x) ** -n
        error = np.abs(sigma - expected).max(initial=0.0)
        assert _global_max(error) < 1.0e-7 * np.abs(expected).max()


def _relaxed_fraction(steps, order):
    """The fraction of e the viscous strain has taken after ``steps`` under a
    fixed strain, from a scalar recurrence: backward Euler, or variable-step
    BDF2 with a backward-Euler first step and a backward-Euler step wherever the
    step ratio reaches 1 + sqrt(2)."""
    r, r_prev, dt_prev = 0.0, 0.0, None
    for dt in steps:
        x = dt * MU / ETA
        w = dt / dt_prev if dt_prev else None
        if order == 2 and w is not None and w < 1 + np.sqrt(2):
            a1, a2, beta = (1 + w) ** 2 / (1 + 2 * w), w ** 2 / (1 + 2 * w), (1 + w) / (1 + 2 * w)
        else:
            a1, a2, beta = 1.0, 0.0, 1.0
        r, r_prev = (a1 * r - a2 * r_prev + beta * x) / (1 + beta * x), r
        dt_prev = dt
    return r


@pytest.mark.tier_b
@pytest.mark.parametrize("form,dim,order", [("displacement", 2, 1), ("mixed", 2, 1),
                                            ("mixed", 3, 1), ("mixed", 2, 2),
                                            ("mixed", 3, 2)])
def test_a_varying_strain_relaxes_point_by_point_with_a_varying_step(form, dim, order):
    r"""An affine field plus a divergence-free harmonic quadratic,
    :math:`a(x^2 - y^2, -2xy)` (and :math:`b(yz, zx, xy)` in 3-D), held on every
    wall: its deviatoric stress is divergence-free for any shear stiffness and
    any viscous strain proportional to it, so the displacement is the same at
    every step and the strain at each integration point is known. The viscous
    strain there is :math:`\mathbf e(\mathbf x)` times the fraction a scalar
    recurrence gives (:math:`1 - \prod_k (1 + x_k)^{-1}` for backward Euler;
    variable-step BDF2 at order 2), with the step changing between steps. A
    strain read as each cell's mean, a step length frozen at the first, or BDF2
    weights that ignore the step ratio fail this."""
    from underworld3.systems._integration_point_state import integration_points
    K, a, b = 5.0 / 3.0, 0.02, 0.015
    E = STRAIN[dim]
    mesh = _box(dim)
    X = sympy.Matrix(mesh.X).reshape(dim, 1)          # mesh.X is a row
    harmonic = [a * (X[0] ** 2 - X[1] ** 2), -2 * a * X[0] * X[1]]
    if dim == 3:
        harmonic = [harmonic[0] + b * X[1] * X[2], harmonic[1] + b * X[2] * X[0],
                    b * X[0] * X[1]]
    exact = sympy.Matrix(E) * X + sympy.Matrix(harmonic)
    solver = FORMS[form](mesh)
    _maxwell(solver, K).order = order
    for wall in _walls(dim):
        solver.add_essential_bc(exact.T, wall)
    P = integration_points(mesh).reshape(-1, dim)
    e = np.repeat(_deviator(E)[None], P.shape[0], axis=0)
    e[:, 0, 0] += 2 * a * P[:, 0]
    e[:, 1, 1] -= 2 * a * P[:, 0]
    e[:, 0, 1] -= 2 * a * P[:, 1]
    e[:, 1, 0] -= 2 * a * P[:, 1]
    if dim == 3:
        for (i, j), k in (((0, 1), 2), ((1, 2), 0), ((0, 2), 1)):
            e[:, i, j] += b * P[:, k]
            e[:, j, i] += b * P[:, k]
    steps = (0.5, 1.0, 0.3, 0.6, 10.0)        # ratios 2, 0.3, 2 and 16.7 (past the bound)
    for n in range(1, len(steps) + 1):
        solver.solve(timestep=steps[n - 1])
        fraction = _relaxed_fraction(steps[:n], order)
        error = np.abs(_stored(solver.law_state["viscous_strain"]) - e * fraction)
        assert _global_max(error.max(initial=0.0)) < 1.0e-9 * np.abs(e).max()


@pytest.mark.tier_b
def test_the_state_survives_what_should_not_touch_it():
    """Giving the solver the law it already holds keeps the state; a step that
    does not converge, and a failure inside a step, leave the state as it was
    and the step length at zero; a law held by another solver is refused (its
    state would rebind there)."""
    mesh = _box(2, cell=0.25)
    solver = uw.systems.Elasticity_Mixed(mesh)
    law = _maxwell(solver, 5.0 / 3.0)
    # a loaded column: each step moves the displacement, so a capped step fails
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_natural_bc([0.0, 1.0e-3], "Top")
    solver.solve()
    solver.solve(timestep=0.5)
    held = np.array(solver.law_state["viscous_strain"].data, copy=True)
    assert np.abs(held).max() > 0

    solver.constitutive_model = law
    assert np.array_equal(np.asarray(solver.law_state["viscous_strain"].data), held)

    def fails():
        raise RuntimeError("an update that fails")

    original = solver.law_state.update
    solver.law_state.update = lambda values: fails()
    with pytest.raises(RuntimeError, match="an update that fails"):
        solver.solve(timestep=0.5)
    solver.law_state.update = original
    assert float(law.Parameters.time_step.sym) == 0.0
    assert np.array_equal(np.asarray(solver.law_state["viscous_strain"].data), held)

    # another step length: the failed update left the displacement at the
    # solution of a 0.5 step from this same state, so that step has nothing to do
    solver.petsc_options["snes_max_it"] = 0
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(timestep=2.0)
    assert float(law.Parameters.time_step.sym) == 0.0
    assert np.array_equal(np.asarray(solver.law_state["viscous_strain"].data), held)

    other = uw.systems.Elasticity_Mixed(mesh)
    with pytest.raises(TypeError, match="another solver"):
        other.constitutive_model = law


@pytest.mark.tier_b
def test_a_step_records_its_length_and_the_state_update(tmp_path):
    """Inside ``model.step`` the solve event carries the step length, and the
    state update is an event of its own with its adjoint verdict (the
    transcript walk does not differentiate it)."""
    uw.reset_default_model()
    try:
        model = uw.get_default_model()
        model.transcript_file = str(tmp_path / "run.log")
        mesh = _box(2)
        solver = uw.systems.Elasticity_Mixed(mesh)
        _maxwell(solver, 5.0 / 3.0)
        exact = sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).T
        for wall in _walls(2):
            solver.add_essential_bc(exact.T, wall)
        with model.step(0.5) as step:
            solver.solve(timestep=0.5)
        events = step.events
        solves = [ev for ev in events if ev.get("kind") == "solve"]
        assert solves and solves[-1].get("timestep") == pytest.approx(0.5)
        updates = [ev for ev in events if ev.get("kind") == "state_update"]
        assert len(updates) == 1
        assert updates[0]["adjoint"]["supported"] is False
        assert updates[0]["state"] == ["viscous_strain", "viscous_strain_previous"]
        assert updates[0]["order"] == 1
        assert updates[0]["dt"] == pytest.approx(0.5)
        # a step that fails, caught inside the block, is recorded as a solve that did
        # not converge, with no step length: only a step that was taken has one
        solver.petsc_options["snes_max_it"] = 0
        with model.step(0.5) as step:
            with pytest.raises(RuntimeError, match="did not converge"):
                solver.solve(timestep=0.4, zero_init_guess=True)
            solver.petsc_options["snes_max_it"] = 50
            solver.solve(timestep=0.5)
        solves = [ev for ev in step.events if ev.get("kind") == "solve"]
        assert [(ev["converged"], ev.get("timestep")) for ev in solves] == [
            (False, None), (True, pytest.approx(0.5))]
        assert len([ev for ev in step.events if ev.get("kind") == "state_update"]) == 1
    finally:
        uw.reset_default_model()


def _column_recurrence(K, q, x, steps):
    """Uniaxial strain under a constant pressure q: the top's strain after the
    elastic solve and after each step, from the scalar recurrence."""
    eps = -q / (K + 4.0 * MU / 3.0)
    history, v = [eps], 0.0
    for _ in range(steps):
        eps = (-q + 2 * MU * v / (1 + x)) / (K + 4 * MU / (3 * (1 + x)))
        v = v + x / (1 + x) * (2 * eps / 3 - v)
        history.append(eps)
    return history


@pytest.mark.tier_b
@pytest.mark.parametrize("form,K", [("displacement", 5.0 / 3.0), ("mixed", 5.0 / 3.0),
                                    ("mixed", 1.0e3)])
def test_a_column_under_a_constant_load_creeps_to_the_relaxed_limit(form, K):
    r"""A confined column (rollers on the sides and the base) under a pressure on
    its top: an elastic solve, then steps of :math:`x = 1`. Each step's strain
    equals the scalar recurrence's, and after 30 steps the strain is the relaxed
    one, :math:`-q/K`, to the decay left (:math:`2^{-30}` of the deviatoric part).
    At :math:`K/\mu = 1000` the relaxed column is nearly incompressible."""
    q, dt, steps = 1.0e-3, ETA / MU, 30
    mesh = _box(2, cell=0.25)
    solver = FORMS[form](mesh)
    _maxwell(solver, K)
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_natural_bc([0.0, q], "Top")            # a pressure q: q n
    expected = _column_recurrence(K, q, dt * MU / ETA, steps)

    def strain():
        """u_y = eps y on the unit column: the strain is the top's u_y, the
        largest shortening any rank holds."""
        u_y = np.asarray(solver.u.array).reshape(-1, 2)[:, 1]
        return -_global_max(-u_y.min(initial=0.0))

    solver.solve()
    assert abs(strain() - expected[0]) < 1.0e-8 * abs(expected[0])
    for n in range(1, steps + 1):
        solver.solve(timestep=dt)
        assert abs(strain() - expected[n]) < 1.0e-8 * abs(expected[n])
    assert abs(strain() + q / K) < 1.0e-6 * q / K


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_a_quantity_time_step_and_viscosity_give_the_same_relaxation(form):
    """With reference quantities: a viscosity in Pa s, moduli in GPa and a step
    in years give the viscous strain of the recurrence with x = mu dt / eta, and
    uw.function.evaluate reads the stress in pascal before and after the steps,
    2 mu e (1 + x)^-n and that less K tr(eps). It raised before: the viscous
    strain had no units, and the step length went back to a plain 0 after a
    step (2026-12-21)."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = _box(2)
        solver = FORMS[form](mesh)
        solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
        law = solver.constitutive_model
        law.Parameters.shear_modulus = uw.quantity(30, "GPa")
        law.Parameters.bulk_modulus = uw.quantity(50, "GPa")
        law.Parameters.shear_viscosity = uw.quantity(1.0e19, "Pa*s")
        solver.tolerance = 1.0e-10
        E = STRAIN[2]
        exact = sympy.Matrix(E) * sympy.Matrix(mesh.X).T
        for wall in _walls(2):              # a strain: the same in any length unit
            solver.add_essential_bc(exact.T, wall)
        dt_years = 10.0
        x = 30.0e9 * dt_years * 365.25 * 86400.0 / 1.0e19
        e = _deviator(E)
        points = solver.u.coords            # this rank's own nodes, with their units

        def stresses_are(n):
            """evaluate's deviator and total stress, in Pa, against 2 mu e (1+x)^-n
            and that less K tr(E), the pressure of a uniform strain in either
            form (the mixed form's to its tolerance)."""
            tau = 2 * 30.0e9 * e * (1 + x) ** -n
            sigma = tau + 50.0e9 * np.trace(E) * np.eye(2)
            for expression, expected in ((solver.stress_deviator, tau), (solver.stress, sigma)):
                value = uw.function.evaluate(expression, points)
                assert uw.units(str(uw.get_units(value))).dimensionality == \
                    uw.units("Pa").dimensionality
                pascal = np.asarray(value.to("Pa")).reshape(-1, 2, 2)
                error = np.abs(pascal - expected).max(initial=0.0)
                assert _global_max(error) < 1.0e-6 * np.abs(expected).max()

        solver.solve()                                   # elastic, before a step
        stresses_are(0)
        for n in range(1, 4):
            solver.solve(timestep=uw.quantity(dt_years, "year"))
            viscous = _stored(solver.law_state["viscous_strain"])
            assert np.abs(viscous - e * (1 - (1 + x) ** -n)).max() < 1.0e-8 * np.abs(e).max()
            stresses_are(n)
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


@pytest.mark.tier_b
def test_what_a_step_refuses_and_what_it_warns():
    """A step must be positive. A law with no state takes a step as an elastic
    solve. The displacement form warns that a relaxing law locks there near
    incompressibility and names the mixed form."""
    mesh = _box(2)
    solver = uw.systems.Elasticity_Mixed(mesh)
    _maxwell(solver, 5.0 / 3.0)
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    with pytest.raises(ValueError, match="positive"):
        solver.solve(timestep=-1.0)
    with pytest.raises(ValueError, match="positive"):
        solver.solve(timestep=0.0)
    with pytest.raises(ValueError, match="finite"):
        solver.solve(timestep=float("inf"))
    with pytest.raises(ValueError, match="time"):
        solver.solve(timestep=uw.quantity(1.0, "m"))
    for eta in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            solver.constitutive_model.Parameters.shear_viscosity = eta

    elastic = uw.systems.Elasticity(mesh)
    elastic.constitutive_model = uw.constitutive_models.solid.LinearElastic
    elastic.add_essential_bc([0.0, 0.0], "Bottom")
    elastic.bodyforce = [0.0, -1.0]
    elastic.solve()
    u_static = np.asarray(elastic.u.array).copy()
    elastic.solve(timestep=1.0)
    assert np.abs(np.asarray(elastic.u.array) - u_static).max() < 1.0e-8 * np.abs(u_static).max()

    displacement = uw.systems.Elasticity(mesh)
    with pytest.warns(UserWarning, match="Elasticity_Mixed"):
        displacement.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic


@pytest.mark.tier_b
def test_the_law_declares_its_state_and_describes_itself():
    """The viscous strain is the law's declared state, a symmetric tensor, which
    the solver allocates; the law states its update and its parameters."""
    mesh = _box(2)
    solver = uw.systems.Elasticity_Mixed(mesh)
    law = _maxwell(solver, 5.0 / 3.0)
    assert "viscous_strain" in type(law).state_declaration
    assert solver.law_state.names == ["viscous_strain", "viscous_strain_previous"]
    assert solver.law_state["viscous_strain"].vtype == uw.VarType.SYM_TENSOR
    assert "solid.MaxwellViscoelastic" in uw.utilities.capabilities.families()["constitutive_models"]
    assert "backward Euler" in (type(law).__doc__ or "")


@pytest.mark.tier_b
def test_a_mixed_model_at_rest_takes_its_first_step_and_is_then_loaded():
    """A model loaded through time starts at rest, so its first step, at zero
    load, is a solve whose residual is exactly zero. On the mixed form that step
    ended DIVERGED_LINE_SEARCH before the zero-residual fix (#1416), and the
    model could not start. Now it takes the step with its state still zero, and
    the steps that load it converge."""
    mesh = _box(2)
    solver = FORMS["mixed"](mesh)
    law = _maxwell(solver, K=5.0 / 3.0)
    scale = uw.function.expression(r"s_{\rm rest}", 0.0, "the strain's scale")
    exact = scale * sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in _walls(2):
        solver.add_essential_bc(exact.T, wall)
    solver.solve(timestep=0.5)                       # at rest
    assert solver.snes.getConvergedReason() > 0
    viscous = law.law_state["viscous_strain"]
    assert _global_max(np.abs(_stored(viscous)).max(initial=0.0)) == 0.0
    for s in (0.5, 1.0):                             # then loaded
        scale.sym = s
        solver.solve(timestep=0.5)
        assert solver.snes.getConvergedReason() > 0
    assert _global_max(np.abs(_stored(viscous)).max(initial=0.0)) > 0.0


LAWS_WITH_STATE = ("MaxwellViscoelastic", "PowerLawViscoelastic", "ElastoPlastic")


def _with_law(solver, law):
    """``solver`` with the named law, its inelastic strain a good part of the strain
    at stresses of 1e-2."""
    solver.constitutive_model = getattr(uw.constitutive_models.solid, law)
    P = solver.constitutive_model.Parameters
    P.shear_modulus, P.bulk_modulus = MU, 5.0 / 3.0
    if law == "ElastoPlastic":
        P.cohesion, P.hardening_modulus = 1.0e-2, 0.2
    elif law != "LinearElastic":
        P.shear_viscosity = ETA
    if law == "PowerLawViscoelastic":
        P.reference_stress = 1.0e-2
    return solver


@pytest.mark.tier_b
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("law", LAWS_WITH_STATE)
def test_a_uniform_state_returned_to_no_strain_converges_from_rest(law, form):
    """A step under a uniform strain leaves a uniform inelastic strain. With the
    walls then brought back, a solve from a zero guess starts at the answer: the
    stress is uniform, so the residual is near its round-off and there is little or
    nothing to reduce. It converges on that residual, and the state steps."""
    from petsc4py import PETSc
    mesh = _box(2, 0.2)
    solver = _with_law(FORMS[form](mesh), law)
    shear = uw.function.expression(rf"\gamma_{{\rm {law} {form}}}", 0.0, "the imposed shear")
    x, y = mesh.X
    for wall in _walls(2):
        solver.add_essential_bc([shear * y, shear * x], wall)
    for tolerance in (1.0e-6, 1.0e-12):
        solver.tolerance = tolerance
        shear.sym = 0.012
        solver.solve(timestep=0.1)
        shear.sym = 0.0
        solver.solve(timestep=0.1, zero_init_guess=True)
        assert solver.snes.getConvergedReason() == PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
        # The answer is zero to the state's own non-uniformity (the first step's
        # tolerance left it, and later steps carry it): measured, 0.3 of it at most.
        inelastic = np.asarray(solver.law_state[solver.law_state.names[0]].data)
        spread = max(_global_max(inelastic[:, k].max(initial=-np.inf))
                     + _global_max((-inelastic[:, k]).max(initial=-np.inf))
                     for k in range(inelastic.shape[1]))
        assert spread < 1.0e-4 * 0.012
        assert _global_max(np.abs(np.asarray(solver.u.data)).max(initial=0.0)) < spread
        assert _global_max(np.abs(inelastic).max(initial=0.0)) > 1.0e-4


@pytest.mark.tier_b
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("law", LAWS_WITH_STATE)
def test_a_step_that_fails_raises_and_nothing_of_it_is_kept(law, form, monkeypatch):
    """Newton's step is scaled to nothing, as a line search leaves it where the tangent
    is singular: the residual stays at the load's. PETSc's step-norm test calls that
    converged. The step raises instead, with the displacement, the pressure, the state
    and the step's record as they were. So does a step that converges and whose state
    update then fails. The same step then converges. Whether the solver holds a
    solution to start the next solve from is put back too: none before the first step."""
    solver = _with_law(FORMS[form](_box(2, 0.25)), law)
    solver.tolerance = 1.0e-9
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    shear = uw.function.expression(rf"q_{{\rm {law} {form}}}", 0.0, "the shear traction")
    solver.add_natural_bc(shear * sympy.Matrix([[-1, 0]]), "Top")        # minus the traction
    shear.sym = 0.012

    def fails():
        raise TypeError("the update cannot be evaluated")
    # the first step's solve converges, then the state's update fails
    monkeypatch.setattr(solver.constitutive_model, "state_update", fails)
    with pytest.raises(TypeError, match="cannot be evaluated"):
        solver.solve(timestep=0.1)
    assert not solver.has_solution
    monkeypatch.undo()
    solver.solve(timestep=0.1)
    steers = solver.state
    assert steers.has_solution
    state = solver.law_state
    kept = [solver.u] + ([solver.p] if form == "mixed" else []) + [state[n] for n in state.names]
    before = [np.array(var.data, copy=True) for var in kept]
    assert _global_max(np.abs(before[-len(state.names)]).max(initial=0.0)) > 0.0

    def as_they_were():
        for var, values in zip(kept, before):
            assert np.array_equal(np.asarray(var.data), values), var.name
        assert solver.previous_time_step == 0.1
        assert solver.state == steers

    shear.sym = 0.015
    # one iteration of Richardson's, scaled: the linear solve's answer times 1e-10
    for name, value in {"ksp_type": "richardson", "ksp_richardson_scale": 1.0e-10,
                        "ksp_norm_type": "none", "ksp_max_it": 1, "snes_max_it": 3}.items():
        solver.petsc_options[name] = value
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(timestep=0.2)
    as_they_were()
    for name, value in {"ksp_type": "fgmres", "ksp_norm_type": "unpreconditioned",
                        "ksp_max_it": 1000, "snes_max_it": 50}.items():
        solver.petsc_options[name] = value
    # the solve converges, then the state's update fails
    monkeypatch.setattr(solver.constitutive_model, "state_update", fails)
    with pytest.raises(TypeError, match="cannot be evaluated"):
        solver.solve(timestep=0.2)
    as_they_were()
    monkeypatch.undo()
    solver.solve(timestep=0.2)
    assert solver.snes.getConvergedReason() in (2, 3)                    # on the residual
    assert solver.previous_time_step == 0.2
    assert not np.array_equal(np.asarray(solver.u.data), before[0])


@pytest.mark.tier_b
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("law", LAWS_WITH_STATE)
def test_a_step_after_a_failed_one_gives_the_bits_of_a_run_that_never_failed(law, form):
    """Two runs take the same two steps; between them one of the runs tries a larger load
    and fails. The displacement, the pressure and the state end the same: bit for bit in
    serial, and to round-off in parallel, where two runs that never failed differ by as much
    (1e-14 at np 4). Newton takes the same iterations."""
    ends, iterations = [], []
    for a_step_fails in (False, True):
        solver = _with_law(FORMS[form](_box(2, 0.25)), law)
        solver.add_essential_bc([0.0, 0.0], "Bottom")
        shear = uw.function.expression(rf"q_{{\rm {law} {form} {a_step_fails}}}", 0.0,
                                       "the shear traction")
        solver.add_natural_bc(shear * sympy.Matrix([[-1, 0]]), "Top")
        shear.sym = 0.012
        solver.solve(timestep=0.1)
        if a_step_fails:
            shear.sym = 0.015
            solver.petsc_options["snes_max_it"] = 0
            with pytest.raises(RuntimeError, match="did not converge"):
                solver.solve(timestep=0.2)
            solver.petsc_options["snes_max_it"] = 50
        shear.sym = 0.013
        solver.solve(timestep=0.1)
        iterations.append(solver.snes.getIterationNumber())
        ends.append([np.array(solver.u.data)]
                    + ([np.array(solver.p.data)] if form == "mixed" else [])
                    + [np.array(solver.law_state[n].data) for n in solver.law_state.names])
    assert iterations[0] == iterations[1]
    for never, after in zip(*ends):
        if uw.mpi.size == 1:
            assert np.array_equal(never, after)
        else:
            apart, largest = (max(uw.mpi.comm.allgather(np.abs(v).max(initial=0.0)))
                              for v in (never - after, never))
            assert apart <= 1.0e-12 * largest


@pytest.mark.tier_b
@pytest.mark.parametrize("law", ("LinearElastic",) + LAWS_WITH_STATE)
def test_a_value_out_of_range_that_never_met_the_setter_is_refused_by_the_solve(law):
    """A modulus, a viscosity, a reference stress or a cohesion set through its
    expression is checked when the solve starts, and the solve runs once it is put
    right."""
    mesh = _box(2, 0.5)
    solver = _with_law(uw.systems.Elasticity_Mixed(mesh), law)
    x, y = mesh.X
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc((1.0e-3 * y, 0.0), wall)
    P = solver.constitutive_model.Parameters
    names = {"LinearElastic": (), "MaxwellViscoelastic": ("shear_viscosity",),
             "PowerLawViscoelastic": ("shear_viscosity", "reference_stress"),
             "ElastoPlastic": ("cohesion", "hardening_modulus", "friction_angle")}[law]
    for name in ("shear_modulus", "bulk_modulus") + names:
        value = getattr(P, name).sym
        getattr(P, name).sym = -1.0
        with pytest.raises(ValueError, match=name):
            solver.solve(timestep=0.1)
        getattr(P, name).sym = value
    solver.solve(timestep=0.1)
    assert solver.snes.getConvergedReason() > 0


# ----------------------------------------------------------------------
# A step sets constants: the solver derives its forms once
# ----------------------------------------------------------------------

STEPPING_LAWS = ("MaxwellViscoelastic", "PowerLawViscoelastic")
#: Lengths that change every step, in Maxwell times. With ``order = 2`` the ratio
#: passes the BDF2 bound (1 + sqrt 2) once, so a backward-Euler step falls between.
LENGTHS = (0.2, 0.3, 0.15, 0.9, 0.5, 0.05)


def _sheared_box(mesh, law, form, order, units, rotated):
    """A box sheared and pressed from above, not uniformly. Returns the solver, the
    step of a length in Maxwell times, and the shear modulus as a named value (with
    the function that sets it to a factor of its first)."""
    q = uw.quantity
    mu0, K, eta, tau0 = ((q(30, "GPa"), q(50, "GPa"), q(3.0e19, "Pa*s"), q(300, "MPa"))
                         if units else (1.0, 5.0 / 3.0, 2.0, 1.0e-2))
    solver = FORMS[form](mesh)
    solver.constitutive_model = getattr(uw.constitutive_models.solid, law)
    model = solver.constitutive_model
    mu = uw.function.expression(r"\mu_{\rm named}", mu0, "a named modulus",
                                _unique_name_generation=True)
    model.Parameters.shear_modulus = mu
    model.Parameters.bulk_modulus = K
    model.Parameters.shear_viscosity = eta
    if law == "PowerLawViscoelastic":
        model.Parameters.reference_stress = tau0
    model.order = order
    solver.tolerance = 1.0e-10
    X = mesh.X
    solver.add_essential_bc((0.0, 0.0), "Bottom")
    solver.add_essential_bc((0.02 * X[0], 0.01 * X[0] - 0.02 * X[1]), "Top")
    if rotated:
        for wall in ("Left", "Right"):
            solver.add_rotated_freeslip_bc(0.0, wall)

    def step(length):
        solver.solve(timestep=q(1.0e9 * length, "s") if units else 2.0 * length)

    def set_modulus(factor):
        mu.sym = q(30 * factor, "GPa") if units else factor

    return solver, step, set_modulus


def _set_step_as_parameters(self, timestep, beta, alpha1, alpha2):
    """The step's constants assigned as parameters, which has the solver derive its
    forms again at every step."""
    P = self.Parameters
    P.time_step, P.rate_weight = timestep, beta
    P.history_weight, P.history_weight_previous = alpha1, alpha2


def _reference_quantities():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
        loading_time=uw.quantity(1.0e9, "s"))
    uw.use_nondimensional_scaling(True)


@pytest.mark.parametrize("units", [False, True], ids=["plain", "units"])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("law", STEPPING_LAWS)
def test_a_step_derives_no_forms_again(law, form, units, monkeypatch):
    """The step length and the weights are constants of the compiled kernels, whether
    or not the length changes. Set as parameters, they had the solver derive every
    residual and Jacobian again at every step, to find the same kernels."""
    if units:
        _reference_quantities()
    solver, step, _ = _sheared_box(_box(2), law, form, 2, units, rotated=False)
    step(LENGTHS[0])
    derived = []
    derive = solver._setup_pointwise_functions
    monkeypatch.setattr(solver, "_setup_pointwise_functions",
                        lambda *a, **k: (derived.append(1), derive(*a, **k))[1])
    for length in LENGTHS[:3]:
        step(length)
    solver.solve()                                   # between steps, the zero step
    assert not derived, f"{len(derived)} derivations in three steps and a solve"
    solver.constitutive_model.Parameters.bulk_modulus = (
        uw.quantity(60, "GPa") if units else 2.0)    # the count does see one
    step(LENGTHS[0])
    assert derived


@pytest.mark.parametrize("walls", ["standard", "rotated"])
@pytest.mark.parametrize("units", [False, True], ids=["plain", "units"])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("law", STEPPING_LAWS)
def test_steps_of_changing_length_match_a_solver_that_derives_its_forms_every_step(
        law, form, units, walls):
    """BDF2 with a length that changes every step, and a named shear modulus tripled
    half way: the displacement, the state and the Newton count of each step are those
    of a solver whose constants are assigned as parameters, so that it derives its
    forms again before every step."""
    if units:
        _reference_quantities()
    mesh = _box(2)
    runs = [_sheared_box(mesh, law, form, 2, units, walls == "rotated") for _ in range(2)]
    reference = runs[1][0].constitutive_model
    reference._set_step = types.MethodType(_set_step_as_parameters, reference)
    for i, length in enumerate(LENGTHS):
        for _solver, step, set_modulus in runs:
            if i == 3:
                set_modulus(3.0)
            step(length)
        (kept, *_), (derived, *_) = runs
        for var, other in [(kept.u, derived.u)] + [
                (kept.law_state[name], derived.law_state[name])
                for name in ("viscous_strain", "viscous_strain_previous")]:
            a, b = np.asarray(var.data), np.asarray(other.data)
            assert np.abs(a - b).max() <= 1.0e-9 * max(np.abs(b).max(), 1.0e-12), (i, length)
        count = ((lambda s: s._rotated_freeslip_info["nonlinear_iterations"])
                 if walls == "rotated" else (lambda s: s.snes.getIterationNumber()))
        assert count(kept) == count(derived), (i, length)
