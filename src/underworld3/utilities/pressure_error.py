r"""An estimate of the pressure error a Stokes solve leaves behind (#1448).

The outer Krylov solve of a saddle point stops on one residual norm, and with a
sharp viscosity contrast the momentum rows dominate it. A continuity residual that
is negligible in that norm changes the pressure by about :math:`\eta\, r_p`, which
is large where the viscosity is: at a contrast of :math:`10^4` the default
tolerance leaves the dynamic pressure about a third wrong while the solve reports
convergence.

After the solve, the pressure error :math:`e_p` satisfies
:math:`S e_p = r_p - B A^{-1} r_u`, with :math:`S` the Schur complement and
:math:`r_u, r_p` the momentum and pressure residuals. Locally :math:`S^{-1}` acts
as multiplication by the viscosity, so the estimate is the L2 projection of the
viscosity times the projected residual,

.. math::

    e_p \approx M_1^{-1} M_\eta M_1^{-1} r_p ,

with :math:`M_1` the pressure mass matrix and :math:`M_\eta` the same weighted by
the viscosity (by :math:`1/(1/\eta + |\partial h/\partial p|)` for a constraint
that depends on the pressure). The viscosity is averaged arithmetically over each
node's support. Measured against a reference solve, this reads within about 1.5
times the true error where a viscosity jump cuts through elements or the viscosity
is smooth, and up to 8 times high where a jump follows element edges (1 to 3 times
on a conforming weak layer, inclusion and fault ribbon). Once it reaches about 1 it
says only that the pressure is wrong by about its own size or more. The inverse
of the Schur preconditioning matrix, :math:`M_{1/\eta}^{-1} r_p`, averages the
viscosity harmonically: it is right where a jump follows element edges but reads
4 to 8 times low where one cuts through elements, so it is not used.

:math:`r_p` is the residual of the pressure equation as the solver assembles it, so
a compressible constraint and the wall terms of a Nitsche condition are included.
The estimate covers the linear solve; the :math:`r_u` term, which an unfinished
nonlinear iteration leaves, is not part of it.

The size of :math:`e_p` is reported relative to the pressure with its depth profile
removed (the dynamic pressure) where the mesh has a depth direction, since the
hydrostatic part of a buoyancy-driven pressure can be orders of magnitude larger
than the part the flow sets. Norms are of the nodal values, with the same weights
in the numerator and the denominator.
"""

import contextlib

import numpy as np
import sympy
import xxhash
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw

PRESSURE_ERROR_WARNING_THRESHOLD = 1.0e-2
"""An estimate above this fraction of the reference pressure is reported."""

DEPTH_PROFILE_DEGREE = 8
"""Degree of the polynomial in depth fitted to the pressure and removed from it."""

MASS_SOLVE_RTOL = 1.0e-6
"""Relative tolerance of the mass-matrix solve; the estimate needs two digits."""


def _depth_coordinate(mesh, coords):
    """The coordinate along the mesh's depth direction at ``coords``, or None
    when the mesh has none: the last axis of a Cartesian mesh, the radius of an
    annulus or a spherical shell."""
    from underworld3.coordinates import CoordinateSystemType
    kind = mesh.CoordinateSystem.coordinate_type
    if kind == CoordinateSystemType.CARTESIAN:
        return coords[:, mesh.dim - 1]
    if kind in (CoordinateSystemType.CYLINDRICAL2D, CoordinateSystemType.SPHERICAL):
        return np.linalg.norm(coords, axis=1)
    return None


def _global_sum(values):
    return uw.mpi.comm.allreduce(values, op=MPI.SUM)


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


# The estimate's projections take their object numbers from this range, so a
# solver or variable built after the first estimate gets the number it gets with
# the check off; a snapshot stores solver states under those numbers.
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


def _mesh_state(mesh):
    """What a projection's discretisation was built on: the coordinates and the
    topology. A mesh move marks the solvers in its register for rebuild; these
    projections are not in it."""
    digest = xxhash.xxh64()
    digest.update(np.ascontiguousarray(mesh.X.coords))
    return digest.intdigest(), mesh._topology_version, id(mesh.dm)


def _private_projection(solver, weight):
    """A projection whose Jacobian is the pressure mass matrix weighted by
    ``weight``. Its field is the solver's own pressure, which it never writes,
    since it is assembled and never solved. It is made at the first estimate, so
    it is kept out of the object numbering and out of the mesh's solver
    register: a snapshot holds no state for it, and a fresh build of the model,
    which has none, restores the same solvers under the same names."""
    mesh = solver.mesh
    with _outside_the_numbering():
        projection = uw.systems.Projection(mesh, u_Field=solver.p, degree=solver.p.degree)
        projection.uw_function = sympy.Matrix([0])
        projection.uw_weighting_function = weight
        projection.smoothing = 0.0
    held = mesh._equation_systems_register._solvers
    for key in [k for k, v in list(held.items()) if v is projection]:
        del held[key]
    projection._built_on = None
    return projection


def _assembled_mass(projection):
    """The projection's Jacobian at the current fields, assembled without a
    solve: a solve would be a step in the transcript and would pick up the
    mesh's multigrid levels. The setup is the one its solve does first."""
    state = _mesh_state(projection.mesh)
    if state != projection._built_on:
        projection.is_setup = False
        projection._built_on = state
    with _outside_the_numbering():
        projection._build(False, False, None)
        projection.mesh.update_lvec()
        projection.dm.setAuxiliaryVec(projection.mesh.lvec, None)
        projection._update_constants(record=False)
        projection.snes.setUp()          # creates the Jacobian matrices
        x = projection.dm.getGlobalVec()
        x.set(0.0)                       # the operator is linear: any state will do
        J, P = projection.snes.getJacobian()[:2]
        projection.snes.computeJacobian(x, J, P)
        projection.dm.restoreGlobalVec(x)
    return J


def _expression_key(expression):
    """What the expression compiles to; it changes when a coefficient that was a
    number becomes a field, which the compiled kernel cannot follow."""
    from underworld3.function.expressions import _unwrap_for_compilation
    return str(_unwrap_for_compilation(expression, keep_constants=False, return_self=False))


class _PressureErrorMasses:
    """The two mass matrices of the estimate: unweighted, and weighted by the
    viscosity (the effective viscosity for a constraint that depends on the
    pressure). Their projections are kept on the solver; the viscous one is
    rebuilt when the viscosity compiles to something new."""

    def __init__(self, solver):
        self.solver = solver
        eta = self._viscosity()
        self.plain = _private_projection(solver, sympy.Integer(1))
        self.viscous = _private_projection(solver, eta)
        self._viscosity_key = _expression_key(eta)

    def _viscosity(self):
        solver = self.solver
        eta = solver.constitutive_model.K
        if solver._pp_J_G0 is not None:
            eta = 1 / (1 / eta + sympy.Abs(solver._pp_J_G0))
        return eta

    def _refresh_viscosity(self):
        eta = self._viscosity()
        key = _expression_key(eta)
        if key != self._viscosity_key:
            self.viscous.uw_weighting_function = eta
            self.viscous.is_setup = False
            self.viscous._needs_function_rewire = True
            self._viscosity_key = key

    def apply(self, r_local, local):
        """:math:`M_1^{-1} M_\\eta M_1^{-1} r`: the values of ``r`` in the local
        layout of the pressure space in, the same layout out. ``local`` is a work
        vector of that layout (both projections are on the pressure space)."""
        self._refresh_viscosity()
        M1 = _assembled_mass(self.plain)
        Me = _assembled_mass(self.viscous)
        dm1, dme = self.plain.dm, self.viscous.dm

        def to_global(dm, values):
            local.setArray(values)
            g = dm.createGlobalVec()
            dm.localToGlobal(local, g)
            return g

        def to_local(dm, g):
            dm.globalToLocal(g, local)
            g.destroy()
            return local.getArray().copy()

        rhs = to_global(dm1, r_local)
        projected = to_local(dm1, _mass_solve(M1, rhs))
        rhs.destroy()
        x = to_global(dme, projected)
        weighted = x.duplicate()
        Me.mult(x, weighted)
        x.destroy()
        rhs = to_global(dm1, to_local(dme, weighted))
        out = to_local(dm1, _mass_solve(M1, rhs))
        rhs.destroy()
        return out


def _mass_solve(M, rhs):
    ksp = PETSc.KSP().create(comm=M.getComm())
    ksp.setOperators(M)
    ksp.setType("cg")
    ksp.getPC().setType("jacobi")
    ksp.setTolerances(rtol=MASS_SOLVE_RTOL, atol=0.0, max_it=500)
    z = rhs.duplicate()
    ksp.solve(rhs, z)
    ksp.destroy()
    return z


def estimate_pressure_error(solver):
    r"""Estimate the relative pressure error of the solver's current solution.

    Returns
    -------
    estimate : float
        :math:`\|M_1^{-1} M_\eta M_1^{-1} r_p\| / \|p_\mathrm{ref}\|`, the same on
        every rank.
    relative_to : str
        ``"dynamic pressure"`` (the pressure with its depth profile removed) or
        ``"total pressure"``.
    """
    from underworld3.utilities.rotated_bc import _gather_fields_to_global
    pressure_is, pressure_dm = solver._subdict["pressure"]
    X = _gather_fields_to_global(solver)
    F = X.duplicate()
    solver.snes.computeFunction(X, F)
    r_p = F.getSubVector(pressure_is).copy()
    p = X.getSubVector(pressure_is).copy()
    local = solver.p.vec.duplicate()

    if solver._pressure_error_mass is None:
        solver._pressure_error_mass = _PressureErrorMasses(solver)
    pressure_dm.globalToLocal(r_p, local)
    z = r_p.duplicate()
    local.setArray(solver._pressure_error_mass.apply(local.getArray().copy(), local))
    pressure_dm.localToGlobal(local, z)

    error = z.getArray().copy()
    pressure = p.getArray().copy()
    count = z.getSize()
    if solver.petsc_use_pressure_nullspace:      # the pressure is defined up to a constant
        error -= _global_sum(error.sum()) / count
        pressure -= _global_sum(pressure.sum()) / count

    total = np.sqrt(_global_sum(np.dot(pressure, pressure)))
    reference, relative_to = total, "total pressure"
    coords = np.asarray(solver.p.coords_nd).reshape(-1, solver.mesh.cdim)
    depth_local = _depth_coordinate(solver.mesh, coords)
    if depth_local is not None:
        local.setArray(depth_local)
        depth = p.duplicate()
        pressure_dm.localToGlobal(local, depth)
        dynamic_values = _depth_profile_removed(pressure, depth.getArray().copy())
        depth.destroy()
        dynamic = np.sqrt(_global_sum(np.dot(dynamic_values, dynamic_values)))
        # a dynamic part below the solve's tolerance of the total is not resolved
        # by the solve, so it cannot be the reference
        if dynamic > float(solver.tolerance) * total:
            reference, relative_to = dynamic, "dynamic pressure"

    size = np.sqrt(_global_sum(np.dot(error, error)))
    for vec in (X, F, r_p, p, z, local):
        vec.destroy()
    if reference > 0.0:
        return float(size / reference), relative_to
    return (0.0 if size == 0.0 else float("inf")), relative_to


def suggested_tolerance(tolerance, estimate):
    """A solver tolerance, rounded down to a power of ten, that brings the
    estimate below the threshold: the error scales with the tolerance."""
    target = tolerance * PRESSURE_ERROR_WARNING_THRESHOLD / estimate
    return 10.0 ** np.floor(np.log10(target))


def report_pressure_error(solver):
    """Estimate the pressure error of the last solve, keep it on the solver, and
    warn on rank 0 when it is above the threshold and the solve converged. Every
    rank holds the same estimate, so the decision is the same on every rank."""
    from underworld3.cython.generic_solvers import _warn_from_caller
    estimate, relative_to = estimate_pressure_error(solver)
    solver.pressure_error_estimate = estimate
    solver.pressure_error_relative_to = relative_to
    if not (solver._last_solve_converged and estimate > PRESSURE_ERROR_WARNING_THRESHOLD):
        return
    tolerance = float(solver.tolerance)
    reference = ("dynamic pressure (the pressure with its depth profile removed)"
                 if relative_to == "dynamic pressure" else "total pressure")
    with uw.selective_ranks(0) as selected:
        if selected:
            _warn_from_caller(
                f"{type(solver).__name__}: the solve converged, but the estimate of its "
                f"pressure error is {estimate:.1e} of the {reference}, above "
                f"{PRESSURE_ERROR_WARNING_THRESHOLD:g}. The estimate covers the linear "
                f"solve only, not an unfinished nonlinear iteration, and can read up to "
                f"8 times high where a viscosity jump follows element edges. A "
                f"solver.tolerance of about {suggested_tolerance(tolerance, estimate):.0e} "
                f"(now {tolerance:g}) would bring the estimate below "
                f"{PRESSURE_ERROR_WARNING_THRESHOLD:g}: the error scales with the "
                f"tolerance. As a rule, with a sharp viscosity contrast the tolerance "
                f"is about the pressure error wanted divided by the viscosity ratio "
                f"(1e-6 for 1 % at a ratio of 1e4); smooth viscosity variations do not "
                f"need this. The value is kept in solver.pressure_error_estimate; "
                f"solver.check_pressure_error = False turns the check off (#1448).",
                RuntimeWarning)
