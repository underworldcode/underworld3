r"""An estimate of the pressure error a Stokes solve leaves behind (#1448).

The outer Krylov solve of a saddle point stops on one residual norm, and with a
sharp viscosity contrast the momentum rows dominate it. A continuity residual that
is negligible in that norm changes the pressure by about :math:`\eta\, r_p`, which
is large where the viscosity is: at a contrast of :math:`10^4` the default
tolerance leaves the dynamic pressure about a third wrong while the solve reports
convergence.

The estimate is lumped and nodal,

.. math::

    e_i = s\, \frac{r_i\, \eta_i}{d_i} ,

with :math:`r` the pressure block of the residual at the solution (the equation
as solved), :math:`d_i` the row sum of the pressure mass matrix, :math:`\eta_i`
the viscosity at pressure node :math:`i` (times :math:`1 + \lambda` for a grad-div
penalty :math:`\lambda`, combined with :math:`|\partial h/\partial p|` for a
constraint that depends on the pressure) and :math:`s = 2`. The size of
:math:`e`, means removed under a pressure null space, is reported relative to the
dynamic pressure (the depth profile removed) where the mesh has a depth direction.

It owns no solver, variable or option and compiles nothing: the viscosity is
evaluated at the nodes, and the mass row sums are built once per mesh state. It
is skipped, with the reason kept, where it cannot be trusted or would have to
build something: a viscosity that depends on the velocity gradient (its
evaluation projects into a work variable), a discontinuous linear pressure on
simplices (that element pair is not inf-sup stable and the estimate cannot see
its error), and a solver with inertia.

Measured against reference solves on 70 cases (2026-12-27), it read 0.4 to 3.2
times the true error between the 10th and 90th percentiles, with no warning where
the true error was below 0.3 % and none missed where it was above 1 %.
"""

import contextlib

import numpy as np
import sympy
import xxhash
from mpi4py import MPI

import underworld3 as uw

PRESSURE_ERROR_WARNING_THRESHOLD = 1.0e-2
"""An estimate above this fraction of the reference pressure is reported."""

LUMPED_SCALE = 2.0
"""The lumped form reads about half the projected one where a viscosity jump cuts
elements; the factor was calibrated on 70 cases (no false alarm below 0.3 %, no
missed warning above 1 %, at 1.5 to 2)."""

REWARN_FACTOR = 3.0
"""A solver warns once, and again only when the estimate is this many times the
one it last warned about."""

DEPTH_PROFILE_DEGREE = 8
"""Degree of the polynomial in depth fitted to the pressure and removed from it."""


# Reading a constitutive model's viscosity can make expression objects (a
# viscoelastic-plastic model builds its effective viscosity on each read). The
# estimate takes their numbers from this range, so every object built after it
# gets the number it gets with the check off: snapshots store solver states and
# some variables under those numbers.
_PRIVATE_NUMBERS = [2**40]


@contextlib.contextmanager
def _outside_the_numbering():
    from underworld3.utilities._api_tools import uw_object
    saved = uw_object._obj_count
    uw_object._obj_count = _PRIVATE_NUMBERS[0]
    try:
        yield
    finally:
        _PRIVATE_NUMBERS[0] = uw_object._obj_count
        uw_object._obj_count = saved


def _global_sum(values):
    return uw.mpi.comm.allreduce(values, op=MPI.SUM)


def _pressure_block(vec, pressure_is):
    """A copy of the pressure block of ``vec``; the subvector is restored (one left
    out leaked about 15 kB per call in parallel)."""
    sub = vec.getSubVector(pressure_is)
    try:
        return sub.getArray().copy()
    finally:
        vec.restoreSubVector(pressure_is, sub)


def _depth_coordinate(mesh, coords):
    """The coordinate along the mesh's depth direction at ``coords``, or None when
    the mesh has none: the last axis of a Cartesian mesh, the radius of an annulus
    or a spherical shell."""
    from underworld3.coordinates import CoordinateSystemType
    kind = mesh.CoordinateSystem.coordinate_type
    if kind == CoordinateSystemType.CARTESIAN:
        return coords[:, mesh.dim - 1]
    if kind in (CoordinateSystemType.CYLINDRICAL2D, CoordinateSystemType.SPHERICAL):
        return np.linalg.norm(coords, axis=1)
    return None


def _depth_profile_removed(values, depth):
    """``values`` less the least-squares fit of a polynomial in ``depth`` (owned
    nodes on every rank, so every rank fits the same polynomial)."""
    lo = uw.mpi.comm.allreduce(depth.min() if depth.size else np.inf, op=MPI.MIN)
    hi = uw.mpi.comm.allreduce(depth.max() if depth.size else -np.inf, op=MPI.MAX)
    scaled = (2.0 * depth - (hi + lo)) / max(hi - lo, np.finfo(float).tiny)
    basis = np.polynomial.legendre.legvander(scaled, DEPTH_PROFILE_DEGREE)
    normal = _global_sum(basis.T @ basis)
    rhs = _global_sum(basis.T @ values)
    coefficients = np.linalg.lstsq(normal, rhs, rcond=None)[0]
    return values - basis @ coefficients


def _holds_a_gradient(expr):
    """True when ``expr`` holds a derivative, followed through every named
    expression; also True when a part cannot be read, so that a doubt skips the
    estimate rather than evaluating a gradient (which projects into a work
    variable). Each node is visited once, as in ``_reaches``."""
    from underworld3.function.expressions import UWexpression
    from underworld3.function._function import UnderworldAppliedFunctionDeriv
    seen = set()
    stack = [expr]
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, (sympy.MatrixBase, sympy.NDimArray)):
            stack.extend(e)
            continue
        if isinstance(e, (int, float)):
            continue
        if not isinstance(e, sympy.Basic):
            return True
        if isinstance(e, (UnderworldAppliedFunctionDeriv, sympy.Derivative)):
            return True
        if isinstance(e, UWexpression):
            inner = getattr(e, "_sym", None)
            if inner is None:
                return True
            stack.append(inner)
            continue
        stack.extend(e.args)
    return False


def _effective_viscosity(solver):
    """The viscosity the pressure error scales with: the constitutive model's,
    plus the grad-div penalty coefficient, combined with the constraint's pressure
    dependence."""
    eta = solver.constitutive_model.K
    eta = eta + solver._grad_div_coefficient()
    g0 = getattr(solver, "_pp_J_G0", None)
    if g0 is not None:
        eta = 1 / (1 / eta + sympy.Abs(g0))
    return eta


def skip_reason(solver):
    """Why the estimate is not made for this solver, or None."""
    if not getattr(solver, "check_pressure_error", True):
        return "switched off (check_pressure_error = False)"
    if getattr(solver.Unknowns, "DuDt", None) is not None:
        return "the solver has inertia"
    p = solver.p
    if not p.continuous and p.degree >= 1 and solver.mesh.isSimplex:
        return ("a discontinuous pressure of degree 1 or more on simplices is not "
                "inf-sup stable, and its error is in the slopes within each element")
    try:
        eta = _effective_viscosity(solver)
        gradient = _holds_a_gradient(eta)
    except Exception as exc:                  # a doubt skips the estimate
        return f"the viscosity could not be read ({type(exc).__name__})"
    if gradient:
        return ("the viscosity depends on the velocity gradient; set the tolerance "
                "from the viscosity ratio instead")
    return None


def _mesh_state(solver):
    mesh = solver.mesh
    digest = xxhash.xxh64()
    digest.update(np.ascontiguousarray(mesh.X.coords))
    pressure_dm = solver._subdict["pressure"][1]
    return digest.intdigest(), mesh._topology_version, id(pressure_dm)


def _lumped_mass(solver):
    """Row sums of the pressure mass matrix on the owned pressure nodes, built from
    the solver's pressure space once per mesh state."""
    state = _mesh_state(solver)
    cache = solver._pressure_error_mass
    if cache is None or cache[0] != state:
        pressure_dm = solver._subdict["pressure"][1]
        M = pressure_dm.createMassMatrix(pressure_dm)
        ones = M.createVecRight()
        rows = M.createVecLeft()
        try:
            ones.set(1.0)
            M.mult(ones, rows)
            cache = (state, rows.getArray().copy())
        finally:
            for obj in (M, ones, rows):
                obj.destroy()
        solver._pressure_error_mass = cache
    return cache[1]


def _owned(solver, local_values, like_local, like_global):
    """Values in the local layout of the pressure space, on the owned nodes."""
    pressure_dm = solver._subdict["pressure"][1]
    like_local.setArray(local_values)
    pressure_dm.localToGlobal(like_local, like_global)
    return like_global.getArray().copy()


def estimate_pressure_error(solver):
    r"""Estimate the relative pressure error of the solver's current solution.

    Returns
    -------
    estimate : float
        :math:`\|e\| / \|p_\mathrm{ref}\|`, the same on every rank.
    relative_to : str
        ``"dynamic pressure"`` (the pressure with its depth profile removed) or
        ``"total pressure"``.
    """
    from underworld3.utilities.rotated_bc import _gather_fields_to_global
    pressure_is, pressure_dm = solver._subdict["pressure"]
    X = _gather_fields_to_global(solver)
    F = X.duplicate()
    work = [X, F]
    try:
        solver.snes.computeFunction(X, F)
        r = _pressure_block(F, pressure_is)
        pressure = _pressure_block(X, pressure_is)
        local = solver.p.vec.duplicate()
        owned = pressure_dm.createGlobalVec()
        work += [local, owned]

        flat = uw.function.expressions._unwrap_for_compilation(
            sympy.sympify(_effective_viscosity(solver)), keep_constants=False,
            return_self=False)
        coords = np.asarray(solver.p.coords).reshape(-1, solver.mesh.cdim)
        eta_local = np.asarray(uw.function.evaluate(flat, coords)).reshape(-1)
        eta = _owned(solver, np.broadcast_to(eta_local, (coords.shape[0],)).copy(),
                     local, owned)
        error = LUMPED_SCALE * r * eta / _lumped_mass(solver)

        count = owned.getSize()
        if solver.petsc_use_pressure_nullspace:   # the pressure is defined up to a constant
            error -= _global_sum(error.sum()) / count
            pressure -= _global_sum(pressure.sum()) / count

        total = np.sqrt(_global_sum(np.dot(pressure, pressure)))
        reference, relative_to = total, "total pressure"
        coords_nd = np.asarray(solver.p.coords_nd).reshape(-1, solver.mesh.cdim)
        depth_local = _depth_coordinate(solver.mesh, coords_nd)
        if depth_local is not None:
            depth = _owned(solver, depth_local, local, owned)
            dynamic_values = _depth_profile_removed(pressure, depth)
            dynamic = np.sqrt(_global_sum(np.dot(dynamic_values, dynamic_values)))
            # a dynamic part below the solve's tolerance of the total is not resolved
            # by the solve, so it cannot be the reference
            if dynamic > float(solver.tolerance) * total:
                reference, relative_to = dynamic, "dynamic pressure"
        size = np.sqrt(_global_sum(np.dot(error, error)))
    finally:
        for vec in work:
            vec.destroy()
    if reference > 0.0:
        return float(size / reference), relative_to
    return (0.0 if size == 0.0 else float("inf")), relative_to


def suggested_tolerance(tolerance, estimate):
    """A solver tolerance, rounded down to a power of ten, that brings the estimate
    below the threshold: the error scales with the tolerance."""
    target = tolerance * PRESSURE_ERROR_WARNING_THRESHOLD / estimate
    return 10.0 ** np.floor(np.log10(target))


def _attach_to_report(solver, record):
    """Put the record on the solver's latest solve report (and its history entry)."""
    import dataclasses
    report = getattr(solver, "_solve_report", None)
    if report is None:
        return
    updated = dataclasses.replace(report, pressure_error=record)
    solver._solve_report = updated
    history = getattr(solver, "_solve_history", None)
    if history and history[-1] is report:
        history[-1] = updated


def report_pressure_error(solver):
    """After a solve: estimate the pressure error, keep it on the solver and its
    solve report, and warn on rank 0 the first time it is above the threshold for
    a converged solve, and again only when it is ``REWARN_FACTOR`` times worse.
    An error inside the estimate never escapes: it is said once, and the estimate
    is None. Every rank holds the same estimate and takes the same decision."""
    from underworld3.cython.generic_solvers import _warn_from_caller
    solver.pressure_error_estimate = None
    solver.pressure_error_relative_to = None
    with _outside_the_numbering():
        reason = skip_reason(solver)
    # the reasons are read from the model, the same on every rank; reduced anyway,
    # so that every rank takes the same branch into the collective estimate
    skipped = uw.mpi.comm.allreduce(int(reason is not None), op=MPI.MAX)
    if skipped and reason is None:
        reason = "skipped on another rank"
    if not skipped:
        failure = None
        try:
            with _outside_the_numbering():
                estimate, relative_to = estimate_pressure_error(solver)
        except Exception as exc:
            failure = exc
        # every rank takes the same branch: a failure on any rank is a failure
        failed = uw.mpi.comm.allreduce(int(failure is not None), op=MPI.MAX)
        if failed:
            exc = failure if failure is not None else RuntimeError("on another rank")
            reason = f"the estimate failed ({type(exc).__name__}: {exc})"
            if not solver._pressure_error_failure_said:
                solver._pressure_error_failure_said = True
                if uw.mpi.rank == 0:
                    _warn_from_caller(
                        f"{type(solver).__name__}: the pressure-error estimate could not "
                        f"be made ({type(exc).__name__}: {exc}); the solve itself is "
                        "unaffected. Set solver.check_pressure_error = False to skip it.")
        else:
            solver.pressure_error_estimate = estimate
            solver.pressure_error_relative_to = relative_to
    solver.pressure_error_skipped = reason
    _attach_to_report(solver, {"estimate": solver.pressure_error_estimate,
                               "relative_to": solver.pressure_error_relative_to,
                               "skipped": reason})

    estimate = solver.pressure_error_estimate
    if estimate is None or not solver._last_solve_converged:
        return
    if estimate <= PRESSURE_ERROR_WARNING_THRESHOLD:
        return
    last = solver._pressure_error_warned_at
    if last is not None and estimate < REWARN_FACTOR * last:
        return
    solver._pressure_error_warned_at = estimate
    tolerance = float(solver.tolerance)
    if uw.mpi.rank == 0:
        _warn_from_caller(
            f"{type(solver).__name__}: the solve converged, but the estimate of its "
            f"pressure error is {estimate:.1e} of the {solver.pressure_error_relative_to} "
            "(the linear solve only; an unfinished nonlinear iteration adds to it). "
            "It can read a few times high, most where a viscosity jump follows element "
            f"edges or a penalty is set. solver.tolerance = "
            f"{suggested_tolerance(tolerance, estimate):.0e} (now {tolerance:.0e}) would "
            "bring it below 1 %. This is said once, and again if it gets 3 times worse; "
            "the value is in solver.pressure_error_estimate.")
