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

import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.systems._integration_point_state import (evaluate_at_integration_points,
                                                          integration_points)

pytestmark = pytest.mark.level_2

MU, K = 1.0, 5.0 / 3.0
COHESION = 1.0e-2
# the SNES reasons that say the residual met its target (PETSc's 4 is the step norm)
ON_THE_RESIDUAL = (2, 3)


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
            cohesion=COHESION, pressure=None):
    """The scalar radial return at a uniform strain E: the plastic strain and the
    accumulated plastic strain at the end of the step. The pressure is the strain's
    unless it is given (the mixed form's is a field of its own)."""
    dim = E.shape[0]
    e = E - np.trace(E) / 3 * np.eye(dim)
    if pressure is None:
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


def _held_at(mesh, solver, name):
    """A uniform strain held on every wall: its three components, expressions to set."""
    strain = [uw.function.expression(rf"E^{{\rm {name}}}_{{{c}}}", 0.0, "a strain") for c in "abc"]
    exact = (sympy.Matrix([[strain[0], strain[1]], [strain[1], strain[2]]])
             * sympy.Matrix(mesh.X).reshape(2, 1))
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    return strain


def _law_in_pascal(solver, shear_GPa, bulk_GPa, cohesion_Pa):
    solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
    law = solver.constitutive_model
    law.Parameters.shear_modulus = uw.quantity(shear_GPa, "GPa")
    law.Parameters.bulk_modulus = uw.quantity(bulk_GPa, "GPa")
    law.Parameters.cohesion = uw.quantity(cohesion_Pa, "Pa")
    solver.tolerance = 1.0e-11
    return law


def _steps_are_the_return(solver, law, strain, path, friction_angle, cohesion, mu, bulk,
                          timestep=1.0, start=None):
    """Take each strain of ``path`` and compare the plastic strain with the scalar
    return's, relative to that strain. ``start`` is the plastic strain and its
    accumulation before the path (none). Returns Newton's iterations for each step and
    the two at the end."""
    (plastic, accumulated), iterations = start or (np.zeros((2, 2)), 0.0), []
    for E in path:
        for symbol, value in zip(strain, (E[0, 0], E[0, 1], E[1, 1])):
            symbol.sym = value
        solver.solve(timestep=timestep)
        iterations.append(solver.snes.getIterationNumber())
        before = accumulated
        plastic, accumulated = _return(E, plastic, accumulated, friction_angle, 0.0, mu=mu,
                                       bulk=bulk, cohesion=cohesion)
        assert accumulated > before                                     # it yields
        error = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
        assert _global_max(error) < 1.0e-8 * np.abs(E).max()
        stored = np.asarray(law.law_state["accumulated_plastic_strain"].data)
        assert _global_max(np.abs(stored - accumulated).max(initial=0.0)) < 1.0e-8 * np.abs(E).max()
    return iterations, (plastic, accumulated)


@pytest.mark.tier_b
@pytest.mark.parametrize("modulus", ["a number", "an expression"])
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_a_yield_stress_far_below_the_modulus_is_kept(form, modulus):
    """The cohesion is 1e-9 to 1e-6 of the shear modulus, and the strain as small. One
    solver takes them in turn, each from the plastic strain the last one left. With the
    modulus a number or an expression, the invariant was evaluated as (J2 + mu^2) - mu^2:
    not finite at 1e-9, and the plastic strain wrong by 2% at 1e-8 and 3e-7 at 1e-6, with no
    message (2026-12-25). Newton takes 6 to 8 iterations, as at a cohesion of 1e-2."""
    mu = 3.0
    mesh, solver = _solver(form, 2)
    law = _law(solver)
    law.Parameters.shear_modulus = mu if modulus == "a number" else uw.function.expression(
        rf"\mu_{{\rm {form}}}", mu, "the shear modulus")
    # a named cohesion: its value changes with no new kernel
    cohesion = law.Parameters.cohesion = uw.function.expression(
        rf"C_{{\rm {form} {modulus}}}", COHESION, "the cohesion")
    strain, state = _held_at(mesh, solver, "small"), None
    for ratio in (1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6):
        cohesion.sym = ratio * mu
        path = [scale * ratio / COHESION * STRAIN[2] for scale in (1.0, 2.0, -1.2)]
        iterations, state = _steps_are_the_return(solver, law, strain, path, 0.0, ratio * mu,
                                                  mu, K, start=state)
        assert max(iterations) <= 10


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_a_frictional_yield_stress_falls_to_the_return_towards_the_apex(form):
    """Pulled towards the apex, to 1e-4 of the way from it, where the yield stress is
    1e-4 of the cohesion's: each step is the scalar return, at a small cohesion and then,
    in the same solver, at an ordinary one."""
    mu, angle = 3.0, 0.4
    mesh, solver = _solver(form, 2)
    law = _law(solver, angle)
    law.Parameters.shear_modulus = mu
    named = law.Parameters.cohesion = uw.function.expression(
        rf"C_{{\rm apex {form}}}", COHESION, "the cohesion")
    strain, state = _held_at(mesh, solver, "apex"), None
    shape = np.array([[0.7, 0.4], [0.4, 0.3]])
    for cohesion in (1.0e-7, 1.0e-2):
        named.sym = cohesion
        trace = cohesion / np.tan(angle) / K                 # the apex: P = -C cot(phi)
        path = [(1.0 - left) * trace * shape for left in (0.5, 0.1, 1.0e-2, 1.0e-3, 1.0e-4)]
        _, state = _steps_are_the_return(solver, law, strain, path, angle, cohesion, mu, K,
                                         start=state)


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_in_a_units_model_a_cohesion_far_below_the_modulus_is_kept(form):
    """A cohesion of 300 Pa with a modulus of 30 GPa, 1e-8 of it. A step at zero strain
    first, where every point is elastic and its trial stress zero, then two that yield."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh, solver = _solver(form, 2)
        law = _law_in_pascal(solver, 30, 50, 300)
        strain = _held_at(mesh, solver, "Pa")
        solver.solve(timestep=uw.quantity(1, "kyr"))
        assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL
        assert _global_max(np.abs(_stored(law.law_state["plastic_strain"])).max(initial=0.0)) == 0.0
        _steps_are_the_return(solver, law, strain, [1.0e-6 * STRAIN[2], 2.0e-6 * STRAIN[2]],
                              0.0, 300.0, 30.0e9, 50.0e9, timestep=uw.quantity(1, "kyr"))
    finally:
        uw.reset_default_model()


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


def _told_of_the_apex(caught):
    """Whether any rank was warned: rank 0 alone is told, and the ranks must agree."""
    return any(uw.mpi.comm.allgather(any("past the apex" in str(w.message) for w in caught)))


@pytest.mark.tier_b
@pytest.mark.parametrize("form,friction_angle,hardening,past", [
    ("displacement", 0.4, 0.0, True), ("displacement", 0.4, 0.3, False),
    ("displacement", 0.0, 0.0, False), ("mixed", 0.4, 0.0, True), ("mixed", 0.4, 0.3, False)])
def test_a_step_that_ends_past_the_apex_with_no_hardening_says_so(form, friction_angle,
                                                                  hardening, past):
    """Past the apex with no hardening the yield stress is zero whatever the strain,
    so the solution is not unique. The displacement form converges to one of them and
    warns; the mixed form's step raises. Neither is silent, and with hardening, in J2,
    or above the apex neither says anything."""
    mesh, solver = _solver(form, 2)
    _law(solver, friction_angle, hardening)
    if form == "mixed":        # the iterative solve of a block with no stiffness is slow to fail
        solver.petsc_options["fieldsplit_velocity_ksp_type"] = "preonly"
        solver.petsc_options["fieldsplit_velocity_pc_type"] = "lu"
    strain = [uw.function.expression(rf"E_{{{name}}}", 0.0, "a strain") for name in "abc"]
    exact = (sympy.Matrix([[strain[0], strain[1]], [strain[1], strain[2]]])
             * sympy.Matrix(mesh.X).reshape(2, 1))
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    said = []
    for values in ((0.004, 0.012, -0.010), (0.020, 0.012, 0.008)):     # squeezed, then pulled
        for symbol, value in zip(strain, values):
            symbol.sym = value
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                solver.solve(timestep=1.0)
            except RuntimeError as error:
                assert form == "mixed" and "did not converge" in str(error)
                said.append("raised")
                continue
        said.append(_told_of_the_apex(caught))
    assert said == [False, {"displacement": True, "mixed": "raised"}[form] if past else False]


def _corner(mesh, weak, strong):
    """``weak`` in a corner of the box and ``strong`` elsewhere: a Piecewise in a Piecewise."""
    x, y = mesh.X
    return sympy.Piecewise((sympy.Piecewise((weak, y < 0.3), (strong, True)), x < 0.3),
                           (strong, True))


@pytest.mark.tier_b
@pytest.mark.parametrize("form,where,size", [
    ("displacement", "everywhere", 1.0), ("displacement", "everywhere", 1.0e4),
    ("displacement", "a corner", 1.0), ("mixed", "everywhere", 1.0),
    ("mixed", "everywhere", 1.0e4), ("mixed", "a corner", 1.0)])
def test_a_step_repeated_past_the_apex_changes_nothing(form, where, size):
    """Past the apex with no hardening the yield stress is zero, and a step repeated at
    the same strain starts from a trial stress of round-off. It is not a yield: the step
    converges, warns as the first did, and leaves the plastic strain as it was, and the
    accumulated plastic strain to the bit where the yield stress is zero. (Read as one, the
    return divided by an invariant that evaluated to exactly zero, 2026-12-24; it would now
    add round-off at each repeat.)
    The round-off is a fraction of the strain, and an answer that is not unique can have
    a strain in the hundreds: ``size`` imposes one. The mixed form converges here with a
    penalty; the corner's cohesion, friction angle and hardening are each a Piecewise."""
    mesh, solver = _solver(form, 2, 0.5 if where == "everywhere" else 0.25)
    law = _law(solver, friction_angle=0.4)
    if where == "a corner":
        P = law.Parameters
        P.cohesion = _corner(mesh, COHESION, 1.5 * COHESION)
        P.friction_angle = _corner(mesh, 0.4, 0.1)
        P.hardening_modulus = _corner(mesh, 0.0, 0.3)
    if form == "mixed":
        solver.penalty = 1.0
    strain = [uw.function.expression(rf"E^{{\rm rep}}_{{{name}}}", 0.0, "a strain") for name in "abc"]
    exact = (sympy.Matrix([[strain[0], strain[1]], [strain[1], strain[2]]])
             * sympy.Matrix(mesh.X).reshape(2, 1))
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    for values in ((0.004, 0.012, -0.010), (0.020, 0.012, 0.008), (0.031, -0.007, 0.002)):
        for symbol, value in zip(strain, values):
            symbol.sym = size * value
        solver.solve(timestep=1.0)
        plastic = _stored(law.law_state["plastic_strain"])
        accumulated = law.law_state["accumulated_plastic_strain"]
        before = np.array(accumulated.data, copy=True)
        for _repeat in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver.solve(timestep=1.0)
            assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL
            past = -K * size * (values[0] + values[2]) < -COHESION / np.tan(0.4)
            assert _told_of_the_apex(caught) == past
            moved = np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0)
            assert _global_max(moved) < 1.0e-14 * max(size, 1.0)
            # every point past the apex, at a strain the switch's floor is for
            if past and where == "everywhere" and size == 1.0:
                assert _global_max(np.abs(np.asarray(accumulated.data) - before).max(initial=0.0)) == 0


@pytest.mark.tier_b
def test_a_step_that_fails_past_the_apex_fails_the_same_way_again():
    """With no penalty and no hardening the mixed form's step past the apex raises.
    Repeated it raises the same error, with the state as it was, and a step that unloads
    is then taken."""
    mesh, solver = _solver("mixed", 2, 0.25)
    law = _law(solver, friction_angle=0.4)
    strain = [uw.function.expression(rf"E^{{\rm again}}_{{{name}}}", 0.0, "a strain") for name in "abc"]
    exact = (sympy.Matrix([[strain[0], strain[1]], [strain[1], strain[2]]])
             * sympy.Matrix(mesh.X).reshape(2, 1))
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)

    def pull(values):
        for symbol, value in zip(strain, values):
            symbol.sym = value
        solver.solve(timestep=1.0)
    pull((0.004, 0.012, -0.010))
    plastic = _stored(law.law_state["plastic_strain"])
    for _again in range(3):
        with pytest.raises(RuntimeError, match="did not converge"):
            pull((0.020, 0.012, 0.008))
        assert np.array_equal(_stored(law.law_state["plastic_strain"]), plastic)
    pull((0.0036, 0.0108, -0.009))                       # unloads
    assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL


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
    # measured 1 or 2 a step, both forms, J2 and Drucker-Prager: the strain is uniform,
    # and a point that yielded in the last step starts this one on the plastic tangent.
    # With the elastic tangent a step past yield does not converge in 50.
    assert max(iterations) <= 4, iterations


@pytest.mark.tier_b
@pytest.mark.parametrize("form,most", [("displacement", 14), ("mixed", 10)])
def test_newton_converges_on_a_partly_yielding_box_with_no_hardening(form, most):
    """Drucker-Prager with no hardening in a box sheared and squeezed by its top, its
    sides free: the strain is not uniform, and the zone that yields grows a step at a
    time, so Newton finds the set of points that yield before it converges
    quadratically. Measured on this mesh, 8 to 11 iterations a step in the displacement
    form and 6 to 7 in the mixed; it takes more on a finer mesh (see the guide)."""
    mesh, solver = _solver(form, 2, 0.25)
    law = _law(solver, friction_angle=0.3)
    solver.tolerance = 1.0e-10
    push = uw.function.expression(rf"a_{{\rm {form} box}}", 0.0, "the top's displacement")
    solver.add_essential_bc((0.0, 0.0), "Bottom")
    solver.add_essential_bc((push, -0.5 * push), "Top")
    iterations, yielded = [], []
    for amount in (0.004, 0.008, 0.012, 0.016):
        push.sym = amount
        solver.solve(timestep=1.0)
        assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL
        iterations.append(solver.snes.getIterationNumber())
        accumulated = _stored(law.law_state["accumulated_plastic_strain"])
        counts = uw.mpi.comm.allgather((np.count_nonzero(accumulated > 0.0), accumulated.size))
        yielded.append(sum(n for n, _ in counts) / sum(size for _, size in counts))
    assert max(iterations) <= most, iterations
    assert 0.3 < yielded[-1] < 0.9, yielded                 # some of it, not all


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
        P.friction_angle = 0.5                  # a number is in radians here too
        assert float(P.friction_angle.sym) == 0.5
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
    5.231 at b/5, 5.217 at b/6). The displacement form, at the same mesh, is
    farther off: 10.7% above (2.9 times the mixed form's excess; 2.5 at b/4
    and 2.7 at b/5), the stiffness of isochoric flow on its unknown alone."""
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


def _thick_cylinder(form, cell, bulk):
    """A quarter of a thick cylinder (inner radius 1/2, outer 1, plane strain, J2,
    no hardening) under an internal pressure: the solver, the pressure to set and
    the collapse pressure 2 C ln(b/a) of the rigid-plastic limit analysis."""
    inner, outer = 0.5, 1.0
    # SegmentofAnnulus spans 45 to 135 degrees; turned rigidly by -45 degrees it
    # spans 0 to 90, with its Right edge (the smaller angle) on y = 0
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=outer, radiusInner=inner, angleExtent=90.0,
                                       cellSize=cell)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    xy = np.asarray(mesh.X.coords)
    mesh.deform(np.column_stack((c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1])))
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
    P = solver.constitutive_model.Parameters
    P.shear_modulus, P.bulk_modulus, P.cohesion = MU, bulk, COHESION
    solver.tolerance = 1.0e-9
    if form == "mixed":     # near collapse the tangent is near singular: a direct solve
        solver.petsc_options["fieldsplit_velocity_ksp_type"] = "preonly"
        solver.petsc_options["fieldsplit_velocity_pc_type"] = "lu"
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    pressure = uw.function.expression(r"p_{\rm in}", 0.0, "the internal pressure")
    solver.add_natural_bc(-pressure * sympy.Matrix([[x / r, y / r]]), "Lower")
    solver.add_essential_bc([None, 0.0], "Right")       # the edge on y = 0
    solver.add_essential_bc([0.0, None], "Left")        # the edge on x = 0
    return solver, pressure, 2.0 * COHESION * np.log(outer / inner)


@pytest.mark.tier_b
@pytest.mark.parametrize("cell", [0.1, 0.07])
def test_a_step_past_the_limit_load_raises_and_is_not_taken(cell):
    """At 0.97 of the collapse pressure the step converges on its residual. Past
    collapse there is no solution, and the step raises, with the displacement and the
    plastic strain bit for bit what they were and no step recorded. (A step accepted
    while Newton stalls is tested in test_1405: whether it stalls here or creeps to the
    iteration limit depends on the mesh.)"""
    solver, pressure, collapse = _thick_cylinder("mixed", cell, bulk=1000.0)
    for fraction in (0.5, 0.75, 0.9, 0.97):
        pressure.sym = fraction * collapse
        solver.solve(timestep=0.5)
        assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL
    state = solver.law_state
    kept = [solver.u, solver.p] + [state[name] for name in state.names]
    before = [np.array(var.data, copy=True) for var in kept]
    assert _global_max(_stored(state["accumulated_plastic_strain"]).max(initial=0.0)) > 0.0
    pressure.sym = 1.02 * collapse
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(timestep=2.0)
    for var, held in zip(kept, before):
        assert np.array_equal(np.asarray(var.data), held), var.name
    assert solver.previous_time_step == 0.5


def _across(solver, below, above, condition="coordinate"):
    """A parameter that jumps across y = 1/2: ``below`` it and ``above`` it. The
    condition is on the mesh's coordinate, on its N, or on a field that marks the cells."""
    mesh = solver.mesh
    if condition == "coordinate":
        lower = mesh.X[1] < 0.5
    elif condition == "N":
        lower = mesh.N.y < 0.5
    else:
        mark = uw.discretisation.MeshVariable("layer", mesh, 1, degree=0, continuous=False)
        mark.data[:, 0] = np.where(np.asarray(mark.coords)[:, 1] < 0.5, 1.0, 0.0)
        lower = mark.sym[0] > 0.5
    return sympy.Piecewise((below, lower), (above, True))


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
@pytest.mark.parametrize("parameter,below,above,condition", [
    ("cohesion", COHESION, 100 * COHESION, "coordinate"),
    ("cohesion", COHESION, 1.2 * COHESION, "field"),
    ("friction_angle", 0.6, 0.1, "N"),
    ("hardening_modulus", 0.1, 0.4, "coordinate"),
])
def test_a_weak_layer_shears_at_the_closed_form(form, parameter, below, above, condition):
    """A weak zone is a parameter that jumps, a Piecewise. In simple shear by a
    traction the shear stress is the same in both layers, s, and the pressure is
    zero, so each hardens to its own (s - C cos phi)/H, and the top moves by the two
    layers' strains: the compiled stress reads the jump, and so does the state."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4))      # cells meet the jump
    solver = (uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed)(mesh)
    law = _law(solver, friction_angle=0.3, hardening=0.2)
    values = {"cohesion": (COHESION,) * 2, "friction_angle": (0.3,) * 2,
              "hardening_modulus": (0.2,) * 2, parameter: (below, above)}
    setattr(law.Parameters, parameter, _across(solver, below, above, condition))
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    for wall in ("Left", "Right", "Top"):
        solver.add_essential_bc([None, 0.0], wall)
    shear = uw.function.expression(rf"s_{{\rm {form} {parameter} {condition}}}", 0.0, "the shear")
    solver.add_natural_bc(shear * sympy.Matrix([[-1, 0]]), "Top")       # minus the traction
    lower = integration_points(mesh)[..., 1].reshape(-1) < 0.5
    for s in (0.8 * COHESION, 1.5 * COHESION, 2.0 * COHESION, 0.5 * COHESION):
        if s > shear.sym:                                       # the last step unloads
            slips = [max(s - C * np.cos(phi), 0.0) / H for C, phi, H in zip(*values.values())]
        shear.sym = s
        solver.solve(timestep=1.0)
        assert solver.snes.getConvergedReason() in ON_THE_RESIDUAL
        accumulated = _stored(law.law_state["accumulated_plastic_strain"])[:, 0, 0]
        error = np.abs(accumulated - np.where(lower, *slips))
        assert _global_max(error.max(initial=0.0)) < 1.0e-8 * COHESION
        top = _global_max(np.asarray(solver.u.data)[:, 0].max(initial=0.0))
        assert top == pytest.approx(s / MU + sum(slips), rel=1.0e-7)


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_where_every_parameter_jumps_each_point_takes_its_own_return(form):
    """Cohesion, friction angle and hardening that all jump, in compression on a mesh
    whose cells straddle the jump: at each integration point the state is the scalar
    return of that point's strain with its own side's parameters."""
    mesh, solver = _solver(form, 2, 0.25)
    law = _law(solver)
    sides = {"cohesion": (COHESION, 2 * COHESION), "friction_angle": (0.5, 0.1),
             "hardening_modulus": (0.1, 0.4)}
    for (name, values), condition in zip(sides.items(), ("coordinate", "N", "field")):
        setattr(law.Parameters, name, _across(solver, *values, condition))
    scale = uw.function.expression(rf"a_{{\rm {form} jump}}", 0.0, "the strain's scale")
    u = scale * sympy.Matrix(STRAIN[2]) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Top", "Bottom"):
        solver.add_essential_bc(u.T, wall)
    lower = integration_points(mesh)[..., 1].reshape(-1) < 0.5
    # the field marks whole cells: the hardening's side is its cell's
    marked = evaluate_at_integration_points(law.Parameters.hardening_modulus.sym, mesh).reshape(-1)
    plastic = np.zeros((lower.size, 2, 2))
    accumulated = np.zeros(lower.size)
    for a in (0.5, 1.5, 2.5, 1.0):
        scale.sym = a
        solver.solve(timestep=1.0)
        strain = evaluate_at_integration_points(law.strain, mesh).reshape(-1, 2, 2)
        pressure = evaluate_at_integration_points(law._pressure(), mesh).reshape(-1)
        for k in range(lower.size):
            C, phi = (sides[name][0 if lower[k] else 1] for name in ("cohesion", "friction_angle"))
            plastic[k], accumulated[k] = _return(strain[k], plastic[k], accumulated[k], phi,
                                                 marked[k], cohesion=C, pressure=pressure[k])
        error = max(np.abs(_stored(law.law_state["plastic_strain"]) - plastic).max(initial=0.0),
                    np.abs(_stored(law.law_state["accumulated_plastic_strain"])[:, 0, 0]
                           - accumulated).max(initial=0.0))
        assert _global_max(error) < 1.0e-12
    assert _global_max(accumulated[lower].max(initial=0.0)) > 1.0e-3
    assert _global_max(accumulated[~lower].max(initial=0.0)) > 1.0e-3


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_in_a_units_model_a_weak_layer_is_given_in_quantities(form):
    """With reference quantities, each side of the jump is an expression that holds a
    quantity: 200 MPa below 500 m and 400 MPa above. Each integration point's
    accumulated plastic strain is its own strain's return in SI. A side in metres is
    refused when it is set."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh, solver = _solver(form, 2, 0.25)
        solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
        law = solver.constitutive_model
        law.Parameters.shear_modulus = uw.quantity(30, "GPa")
        law.Parameters.bulk_modulus = uw.quantity(50, "GPa")
        law.Parameters.hardening_modulus = uw.quantity(3, "GPa")

        def quantity(name, value, units):
            return uw.function.expression(rf"{name}_{{\rm {form}}}", uw.quantity(value, units), name)

        height = mesh.X[1] < quantity("y_w", 500, "m")
        weak, strong = quantity("C_w", 200, "MPa"), quantity("C_s", 400, "MPa")
        with pytest.raises(ValueError, match="dimension"):
            law.Parameters.cohesion = sympy.Piecewise((weak, height), (quantity("L", 400, "m"), True))
        law.Parameters.cohesion = sympy.Piecewise((weak, height), (strong, True))
        x, y = mesh.X
        for wall in ("Left", "Right", "Bottom", "Top"):
            solver.add_essential_bc((0.008 * y, 0.008 * x), wall)
        solver.solve(timestep=uw.quantity(1, "year"))
        strain = evaluate_at_integration_points(law.strain, mesh).reshape(-1, 2, 2)
        lower = integration_points(mesh)[..., 1].reshape(-1) < 0.5
        expected = np.array([_return(E, np.zeros((2, 2)), 0.0, 0.0, 3.0e9, mu=30.0e9, bulk=50.0e9,
                                     cohesion=200.0e6 if low else 400.0e6)[1]
                             for E, low in zip(strain, lower)])
        stored = _stored(law.law_state["accumulated_plastic_strain"])[:, 0, 0]
        assert _global_max(np.abs(stored - expected).max(initial=0.0)) < 1.0e-12
        assert _global_max(expected[lower].max(initial=0.0)) > 1.0e-3
        assert _global_max(expected[~lower].max(initial=0.0)) > 1.0e-3
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)
