r"""Maxwell viscoelasticity in time: against the continuous solutions, and against
the flow solver's viscoelastic path.

Backward Euler (order 1) and BDF2 (order 2) on the stored viscous strain. The
continuous oracle is a confined column under a constant pressure q, whose
deviatoric stress decays as :math:`e^{-t/\tau_c}` with
:math:`\tau_c = \tau_M(1 + 4\mu/3K)` (a closed form in both moduli), the strain
following as :math:`\varepsilon = -(q + \tau_{yy})/K`. The independent path is
the Maxwell shear box of ``test_1051`` solved by ``Stokes`` with a
viscoelastic flow law: a velocity unknown and a stress history instead of a
displacement and a viscous strain. At a constant strain rate the two discrete
recurrences are the same, so the two paths must agree to the solver tolerance.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

MU, ETA = 1.0, 1.0                  # Maxwell time 1


def _global_max(local):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def _column_strain(K, q, order, steps, t_end):
    """The column's strain at ``t_end`` after ``steps`` equal steps."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
    law = solver.constitutive_model
    law.order = order
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = K
    law.Parameters.shear_viscosity = ETA
    solver.tolerance = 1.0e-12
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_natural_bc([0.0, q], "Top")            # a pressure q: q n
    solver.solve()
    for _ in range(steps):
        solver.solve(timestep=t_end / steps)
    u_y = np.asarray(solver.u.array).reshape(-1, 2)[:, 1]
    return -_global_max(-u_y.min(initial=0.0))        # u_y = eps y: the top's


def _column_exact(K, q, t):
    eps0 = -q / (K + 4 * MU / 3)
    tau_c = ETA / MU * (1 + 4 * MU / (3 * K))
    tau = 4 * MU / 3 * eps0 * np.exp(-t / tau_c)
    return -(q + tau) / K


@pytest.mark.tier_b
@pytest.mark.parametrize("order,bound", [(1, 0.9), (2, 1.85)])
def test_the_column_converges_at_the_schemes_order(order, bound):
    """The error at t = 2 tau_M against the continuous solution falls by
    2^order as the step halves (measured: 0.94 to 0.99 for backward Euler;
    BDF2 starts with one backward-Euler step, which keeps it second order)."""
    K, q, t_end = 5.0 / 3.0, 1.0e-3, 2.0
    exact = _column_exact(K, q, t_end)
    errors = [abs(_column_strain(K, q, order, n, t_end) - exact) for n in (8, 16, 32)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert orders.min() > bound, orders


def _shear_box():
    return uw.meshing.StructuredQuadBox(elementRes=(16, 8), minCoords=(-1.0, -0.5),
                                        maxCoords=(1.0, 0.5))


def _stokes_stress(order, dt, steps, V0):
    mesh = _shear_box()
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=order)
    stokes.constitutive_model.Parameters.shear_viscosity_0 = ETA
    stokes.constitutive_model.Parameters.shear_modulus = MU
    stokes.constitutive_model.Parameters.dt_elastic = dt
    stokes.add_dirichlet_bc((V0, 0.0), "Top")
    stokes.add_dirichlet_bc((-V0, 0.0), "Bottom")
    stokes.add_dirichlet_bc((sympy.oo, 0.0), "Left")
    stokes.add_dirichlet_bc((sympy.oo, 0.0), "Right")
    stokes.tolerance = 1.0e-8
    points = np.asarray(stokes.u.coords)[:4]
    out = []
    for _ in range(steps):
        stokes.solve(timestep=dt, zero_init_guess=False, evalf=False)
        out.append(np.asarray(uw.function.evaluate(stokes.tau.sym[0, 1], points)).reshape(-1))
    return np.array(out)


def _elastic_stress(order, dt, steps, V0):
    mesh = _shear_box()
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
    law = solver.constitutive_model
    law.order = order
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = 1.0e3
    law.Parameters.shear_viscosity = ETA
    solver.tolerance = 1.0e-10
    top = uw.expression(r"d_{\rm top}", 0.0, "displacement of the top")
    solver.add_essential_bc([top, 0.0], "Top")
    solver.add_essential_bc([-top, 0.0], "Bottom")
    solver.add_essential_bc([None, 0.0], "Left")
    solver.add_essential_bc([None, 0.0], "Right")
    points = np.asarray(solver.u.coords)[:4]
    out = []
    for k in range(1, steps + 1):
        top.sym = V0 * k * dt
        solver.solve(timestep=dt)
        out.append(np.asarray(uw.function.evaluate(solver.stress[0, 1], points)).reshape(-1))
    return np.array(out)


def _bdf_weights(dt, previous, order):
    """Backward Euler, or variable-step BDF2 where there is a previous step and
    the ratio is below 1 + sqrt(2): (a1, a2, beta)."""
    w = dt / previous if previous else None
    if order == 2 and w is not None and w < 1 + np.sqrt(2):
        return (1 + w) ** 2 / (1 + 2 * w), w ** 2 / (1 + 2 * w), (1 + w) / (1 + 2 * w)
    return 1.0, 0.0, 1.0


def _shear_recurrence(steps, order, gamma_dot):
    """The shear stress after each step of simple shear at a constant rate, from
    the scalar recurrence on the viscous strain."""
    v, v_prev, previous, t, out = 0.0, 0.0, None, 0.0, []
    for dt in steps:
        t += dt
        e = gamma_dot * t / 2                       # the tensor shear strain
        a1, a2, beta = _bdf_weights(dt, previous, order)
        x = beta * dt * MU / ETA
        v, v_prev = (a1 * v - a2 * v_prev + x * e) / (1 + x), v
        out.append(2 * MU * (e - v))
        previous = dt
    return np.array(out)


@pytest.mark.tier_b
@pytest.mark.parametrize("order", [1, 2])
def test_the_shear_box_agrees_with_the_flow_solvers_viscoelastic_path(order):
    """Simple shear at a constant rate, 20 steps of 0.1 tau_M: the displacement
    and stored viscous strain against the velocity and stress history of
    ``Stokes`` with ``ViscoElasticPlasticFlowModel`` at the same order.

    Backward Euler is the same recurrence on both paths: 2.0e-11 apart, both
    2.0e-2 from the continuous solution (measured 2026-12-14). At order 2 this
    path is variable-step BDF2 on the viscous strain, the textbook recurrence
    (here, at a constant strain rate, the same as BDF2 on the stress), at every
    step. The flow path agrees on the backward-Euler first step and leaves the
    recurrence at its first BDF2 step (its second step's stress is 21/121
    against 31/176): second order still, but its error at the end is 8.1e-4
    against this path's 1.2e-4."""
    V0, dt, steps = 0.5, 0.1, 20
    flow = _stokes_stress(order, dt, steps, V0)
    solid = _elastic_stress(order, dt, steps, V0)
    scale = ETA * 2 * V0
    agree = steps if order == 1 else 1          # BDF2: the backward-Euler start
    assert _global_max(np.abs(solid[:agree] - flow[:agree]).max(initial=0.0)) < 1.0e-7 * scale
    # this path is the textbook recurrence at every step, at either order
    recurrence = _shear_recurrence([dt] * steps, order, 2 * V0)
    assert _global_max(np.abs(solid - recurrence[:, None]).max(initial=0.0)) < 1.0e-9 * scale
    t = dt * np.arange(1, steps + 1)[:, None]
    exact = scale * (1 - np.exp(-t * MU / ETA))
    # every step within the start-up error (BDF2's first step is backward
    # Euler: 4.3e-3 here), and the end within the scheme's own error
    final = 2.5e-2 if order == 1 else 5.0e-4
    for path, end_bound in ((solid, final), (flow, 2.5e-2 if order == 1 else 2.5e-3)):
        assert _global_max(np.abs(path - exact).max(initial=0.0)) / scale < 2.5e-2
        assert _global_max(np.abs(path[-1] - exact[-1]).max(initial=0.0)) / scale < end_bound


@pytest.mark.tier_b
def test_bdf2_takes_a_first_order_step_where_its_history_will_not_hold(tmp_path):
    """The first step from the elastic state has no previous level and is
    backward Euler. A step 1 + sqrt(2) or more times the one before it would
    make variable-step BDF2 unstable, so it is a backward-Euler step too, and so
    is the step after ``reset_step_history()``. Each step records the order it
    took; an order other than 1 or 2 is refused."""
    uw.reset_default_model()
    try:
        model = uw.get_default_model()
        model.transcript_file = str(tmp_path / "run.log")
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = uw.systems.Elasticity_Mixed(mesh)
        solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
        law = solver.constitutive_model
        with pytest.raises(ValueError, match="BDF2"):
            law.order = 3
        law.order = 2
        law.Parameters.bulk_modulus = 5.0 / 3.0
        solver.add_essential_bc([0.0, None], "Left")
        solver.add_essential_bc([0.0, None], "Right")
        solver.add_essential_bc([None, 0.0], "Bottom")
        solver.add_natural_bc([0.0, 1.0e-3], "Top")
        solver.solve()
        taken = []
        # ratios: -, 1, 2, 2.7 (past 1 + sqrt(2)), 1, then a reset, then 1
        for k, dt in enumerate((0.1, 0.1, 0.2, 0.54, 0.54, 0.54, 0.54)):
            if k == 5:
                solver.reset_step_history()
            with model.step(dt) as step:
                solver.solve(timestep=dt)
            update = [ev for ev in step.events if ev.get("kind") == "state_update"][-1]
            taken.append(update["order"])
        assert taken == [1, 2, 2, 1, 2, 1, 2]
    finally:
        uw.reset_default_model()


def _loaded_column(order, cell=0.5):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell)
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
    law = solver.constitutive_model
    law.order = order
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = 5.0 / 3.0
    law.Parameters.shear_viscosity = ETA
    solver.tolerance = 1.0e-12
    load = uw.expression(r"q_{\rm top}", 1.0e-3, "pressure on the top")
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_natural_bc([0.0, load], "Top")
    return mesh, solver, load


def _top_strain(solver):
    u_y = np.asarray(solver.u.array).reshape(-1, 2)[:, 1]
    return -_global_max(-u_y.min(initial=0.0))


@pytest.mark.tier_b
def test_a_load_jump_keeps_bdf2_second_order_after_a_reset():
    """The load doubles at t = 1, applied by an elastic solve between steps.
    BDF2's history then carries the old rate and the scheme drops to first
    order (measured 1.03 to 1.20); with ``reset_step_history()`` at the jump the
    next step is backward Euler and the run stays second order. The continuous
    solution is the superposition of two constant-load creeps."""
    K, q, t_jump, t_end = 5.0 / 3.0, 1.0e-3, 1.0, 2.0
    exact = _column_exact(K, q, t_end) + (_column_exact(K, q, t_end - t_jump))

    def run(steps, reset):
        mesh, solver, load = _loaded_column(order=2)
        solver.solve()
        dt = t_end / steps
        for k in range(steps):
            if k == steps // 2:
                load.sym = 2.0e-3
                solver.solve()                  # the instantaneous response
                if reset:
                    solver.reset_step_history()
            solver.solve(timestep=dt)
        return _top_strain(solver)

    errors = [abs(run(n, reset=True) - exact) for n in (8, 16, 32)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert orders.min() > 1.85, orders


@pytest.mark.tier_b
def test_a_failed_step_is_not_the_next_steps_previous():
    """BDF2 reads the length of the last step that completed: a step that did
    not converge between two steps is not counted. The viscous strain after
    steps of 0.5 and 1.0, with a failed attempt at 2.0 between them, is the
    recurrence of the two completed steps (ratio 2: a BDF2 step)."""
    mesh, solver, load = _loaded_column(order=2)
    solver.solve()
    solver.solve(timestep=0.5)
    solver.petsc_options["snes_max_it"] = 0
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(timestep=2.0)
    solver.petsc_options["snes_max_it"] = 50
    assert solver.previous_time_step == pytest.approx(0.5)
    solver.solve(timestep=1.0)
    assert solver.previous_time_step == pytest.approx(1.0)
    reference_mesh, reference, _ = _loaded_column(order=2)
    reference.solve()
    reference.solve(timestep=0.5)
    reference.solve(timestep=1.0)
    error = np.abs(np.asarray(solver.law_state["viscous_strain"].data)
                   - np.asarray(reference.law_state["viscous_strain"].data)).max(initial=0.0)
    assert _global_max(error) < 1.0e-10


@pytest.mark.tier_b
def test_a_saved_state_restores_the_step_history():
    """``model.save_state()`` captures the stored viscous strain with the mesh
    and the previous step length with the solver's step state; after
    ``load_state`` two more BDF2 steps repeat exactly. (It raised before: the
    store was published as the solver's ``state``, which a snapshot copies.)"""
    uw.reset_default_model()
    try:
        model = uw.get_default_model()
        mesh, solver, load = _loaded_column(order=2)
        solver.solve()
        for dt in (0.2, 0.2, 0.3):
            solver.solve(timestep=dt)
        token = model.save_state()
        for dt in (0.3, 0.4):
            solver.solve(timestep=dt)
        first = np.array(solver.law_state["viscous_strain"].data, copy=True)
        model.load_state(token)
        assert solver.previous_time_step == pytest.approx(0.3)
        for dt in (0.3, 0.4):
            solver.solve(timestep=dt)
        error = np.abs(np.asarray(solver.law_state["viscous_strain"].data) - first)
        assert _global_max(error.max(initial=0.0)) < 1.0e-12
    finally:
        uw.reset_default_model()


@pytest.mark.tier_b
def test_a_restart_from_file_continues_at_order_two(tmp_path):
    """The state written by the native writer, read back on the mesh rebuilt
    from its file, with the previous step length set, continues as the run
    that was not interrupted (without it the first step after the restart is
    backward Euler: 3.7% off, measured 2026-12-15)."""
    from pathlib import Path
    directory = Path(uw.mpi.comm.bcast(str(tmp_path), root=0))
    mesh, solver, load = _loaded_column(order=2)
    solver.solve()
    for dt in (0.2, 0.2, 0.3):
        solver.solve(timestep=dt)
    mesh.write_timestep("column", 0, outputPath=str(directory),
                        meshVars=[solver.u, solver.p] + solver.law_state.variables,
                        petsc_reload=True, create_xdmf=False)
    for dt in (0.3, 0.4):
        solver.solve(timestep=dt)
    uninterrupted = _top_strain(solver)

    reloaded_mesh = uw.discretisation.Mesh(str(directory / "column.mesh.00000.h5"))
    restarted = uw.systems.Elasticity_Mixed(reloaded_mesh)
    restarted.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
    law = restarted.constitutive_model
    law.order = 2
    law.Parameters.shear_modulus = MU
    law.Parameters.bulk_modulus = 5.0 / 3.0
    law.Parameters.shear_viscosity = ETA
    restarted.tolerance = 1.0e-12
    q = uw.expression(r"q_{\rm top,2}", 1.0e-3, "pressure on the top")
    restarted.add_essential_bc([0.0, None], "Left")
    restarted.add_essential_bc([0.0, None], "Right")
    restarted.add_essential_bc([None, 0.0], "Bottom")
    restarted.add_natural_bc([0.0, q], "Top")
    restarted.law_state.read_checkpoint("column", 0, outputPath=str(directory))
    restarted.previous_time_step = 0.3
    for dt in (0.3, 0.4):
        restarted.solve(timestep=dt)
    assert abs(_top_strain(restarted) - uninterrupted) < 1.0e-10 * abs(uninterrupted)
