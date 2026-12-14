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


@pytest.mark.tier_b
@pytest.mark.parametrize("order", [1, 2])
def test_the_shear_box_agrees_with_the_flow_solvers_viscoelastic_path(order):
    """Simple shear at a constant rate, 20 steps of 0.1 tau_M: the displacement
    and stored viscous strain against the velocity and stress history of
    ``Stokes`` with ``ViscoElasticPlasticFlowModel`` at the same order.

    Backward Euler is the same recurrence on both paths: 2.0e-11 apart, both
    2.0e-2 from the continuous solution (measured 2026-12-14). At order 2 both
    start with a backward-Euler step, identical, and are second order after it
    (measured 2.0 to 2.3), but they are different BDF2 histories: this one's
    error is 1.2e-4 at the end, the flow path's 8.1e-4."""
    V0, dt, steps = 0.5, 0.1, 20
    flow = _stokes_stress(order, dt, steps, V0)
    solid = _elastic_stress(order, dt, steps, V0)
    scale = ETA * 2 * V0
    agree = steps if order == 1 else 1          # BDF2: the backward-Euler start
    assert _global_max(np.abs(solid[:agree] - flow[:agree]).max(initial=0.0)) < 1.0e-7 * scale
    t = dt * np.arange(1, steps + 1)[:, None]
    exact = scale * (1 - np.exp(-t * MU / ETA))
    # every step within the start-up error (BDF2's first step is backward
    # Euler: 4.3e-3 here), and the end within the scheme's own error
    final = 2.5e-2 if order == 1 else 5.0e-4
    for path, end_bound in ((solid, final), (flow, 2.5e-2 if order == 1 else 2.5e-3)):
        assert _global_max(np.abs(path - exact).max(initial=0.0)) / scale < 2.5e-2
        assert _global_max(np.abs(path[-1] - exact[-1]).max(initial=0.0)) / scale < end_bound


@pytest.mark.tier_b
def test_bdf2_takes_a_first_order_step_where_its_history_will_not_hold():
    """The first step from the elastic state has no previous level and is
    backward Euler. A step more than 1 + sqrt(2) times the one before it would
    make variable-step BDF2 unstable, so it is a backward-Euler step too. Each
    step records the order it took; an order other than 1 or 2 is refused."""
    uw.reset_default_model()
    try:
        model = uw.get_default_model()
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
        for dt in (0.1, 0.1, 0.2, 1.0, 1.0):        # 1.0 / 0.2 = 5 > 1 + sqrt(2)
            with model.step(dt) as step:
                solver.solve(timestep=dt)
            update = [ev for ev in step.events if ev.get("kind") == "state_update"][-1]
            taken.append(update["order"])
        assert taken == [1, 2, 2, 1, 2]
    finally:
        uw.reset_default_model()
