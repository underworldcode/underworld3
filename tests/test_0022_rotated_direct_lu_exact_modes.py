"""The rotated direct-LU route on an annulus, whose rotation is an exact null mode.

On an annulus with rotated free slip on both walls, the rigid rotation is a null
vector of the constrained operator to round-off. The iterative route takes it as a
null space; the direct-LU route used to factor the singular operator as it was, with
only the pressure pinned. The factorisation then returned the rotation with an
arbitrary amplitude: the forward iterate carried it at about 1e10 and lost digits
when it was removed at the end (it stalled at a relative residual of 7e-10 against a
1e-10 target), and the adjoint returned a multiplier of about 4e10 along the rotation,
which made the gradient 199 times too large.

The baselines are exact: the direct and iterative routes solve the same discrete
problem, so their answers agree to the solve tolerance; and the adjoint gradient is
the derivative of the objective, so it agrees with a central finite difference to the
difference's own truncation error.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.adjoint import misfit_duals

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

ETA = 0.2


def _annulus_problem(tag, direct, tolerance=1.0e-10):
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.1, qdegree=3)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    v = uw.discretisation.MeshVariable(f"V0022lu{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P0022lu{tag}", mesh, 1, degree=1)
    eta_1 = uw.expression(rf"\eta_{{lu{tag}}}", ETA, "viscosity gradient parameter")
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1 + eta_1 * r**2
    stokes.bodyforce = ((x * y + y**2) / r**2 * sympy.sin(2 * sympy.pi * (r - 0.5))
                        * sympy.Matrix([x / r, y / r]))
    stokes.add_rotated_freeslip_bc(0, "Lower")
    stokes.add_rotated_freeslip_bc(0, "Upper")
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = tolerance
    if direct:
        stokes._rotated_use_lu = True
    return mesh, v, p, eta_1, stokes


def _owned(var):
    """Each node once, in the DM's global numbering."""
    var._sync_lvec_to_gvec()
    owned = np.array(var._gvec.array).reshape(-1, var.num_components)
    return np.concatenate(uw.mpi.comm.allgather(owned), axis=0)


def test_the_direct_route_converges_to_the_iterative_answer():
    _m, v_lu, p_lu, _e, lu = _annulus_problem("f", direct=True)
    lu.solve(zero_init_guess=True)
    assert lu._rotated_freeslip_info["converged"], (
        "the direct-LU solve did not reach a relative residual of 1e-10 "
        f"(ended at {lu._rotated_freeslip_info.get('rnorm')})")
    _m, v_it, p_it, _e, it = _annulus_problem("i", direct=False)
    it.solve(zero_init_guess=True)
    assert it._rotated_freeslip_info["converged"]
    vl, vi = _owned(v_lu), _owned(v_it)
    pl, pi = _owned(p_lu), _owned(p_it)
    dv = np.linalg.norm(vl - vi) / np.linalg.norm(vi)
    dp = (np.linalg.norm((pl - pl.mean()) - (pi - pi.mean()))
          / np.linalg.norm(pi - pi.mean()))
    # both at a relative residual of 1e-10; measured 2026-12-13 after the fix
    assert dv < 1.0e-7, f"direct and iterative velocities differ by {dv:.3e}"
    assert dp < 1.0e-7, f"direct and iterative pressures differ by {dp:.3e}"


def test_the_direct_route_adjoint_matches_a_finite_difference():
    # forward solves at 1e-8, where the unfixed direct route also converges, so the
    # comparison below is of the gradient and not of a stalled forward solve
    mesh, v, _p, eta_1, stokes = _annulus_problem("a", direct=True, tolerance=1.0e-8)
    v_obs = uw.discretisation.MeshVariable("V0022luobs", mesh, 2, degree=2)

    def solve_at(value):
        eta_1.sym = sympy.Float(value)
        stokes.solve(zero_init_guess=True)
        assert stokes._rotated_freeslip_info["converged"]

    solve_at(0.5)
    v_obs.array[...] = np.asarray(v.array)
    misfit = sympy.Rational(1, 2) * ((v.sym[0] - v_obs.sym[0]) ** 2
                                     + (v.sym[1] - v_obs.sym[1]) ** 2)

    def objective_at(value):
        solve_at(value)
        return float(uw.maths.Integral(mesh, misfit).evaluate())

    objective_at(ETA)
    dual = misfit_duals(misfit, [v])[v]
    dual.array[...] = -np.asarray(dual.array)
    mu = uw.discretisation.MeshVariable("mu0022lu", mesh, 2, degree=2)
    lam = uw.discretisation.MeshVariable("lam0022lu", mesh, 1, degree=1)
    _ksp, reason = stokes.adjoint_solve((dual, None), target=(mu, lam))
    assert reason > 0
    gradient = float(stokes.sensitivity(mu, eta_1))
    h = 1.0e-4
    fd = (objective_at(ETA + h) - objective_at(ETA - h)) / (2 * h)
    # the iterative route agrees with this difference to 2.4e-8 (the difference's
    # truncation error at h = 1e-4 is well below 1e-6); before the fix the direct
    # route's gradient was 199 times the difference
    assert abs(gradient / fd - 1.0) < 1.0e-5, (
        f"direct-LU adjoint gradient {gradient:.6e} against finite difference {fd:.6e}")
