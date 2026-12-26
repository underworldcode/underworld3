r"""An estimate of the pressure error a Stokes solve leaves behind (#1448).

The outer Krylov solve of a saddle point stops on one residual norm, and with a
sharp viscosity contrast the momentum rows dominate it. A continuity residual that
is negligible in that norm changes the pressure by about :math:`\eta\, r_p`, which
is large where the viscosity is: at a contrast of :math:`10^4` the default
tolerance leaves the pressure about 10 % wrong while the solve reports convergence.

After the solve, the pressure error :math:`e_p` satisfies
:math:`S e_p = r_p - B A^{-1} r_u`, with :math:`S` the Schur complement and
:math:`r_u, r_p` the momentum and pressure residuals. :math:`S` is spectrally
equivalent to the viscosity-weighted pressure mass matrix :math:`M_{1/\eta}` (the
matrix the Schur preconditioner is built from), so

.. math::

    e_p \approx M_{1/\eta}^{-1} r_p .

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

import numpy as np
import sympy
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


class _WeightedPressureMass:
    """The pressure mass matrix weighted by the solver's default Schur weight,
    :math:`1/\\eta` plus :math:`|\\partial h/\\partial p|` for a constraint that
    depends on the pressure, for a solver whose ``saddle_preconditioner`` is not
    that default. Assembled through a projection onto a private copy of the
    pressure space; its numbering is that space's own."""

    def __init__(self, solver):
        p = solver.p
        mesh = solver.mesh
        self.work = uw.discretisation.MeshVariable(
            f"_pressure_error_{solver.instance_number}", mesh, 1, degree=p.degree,
            continuous=p.continuous)
        weight = 1 / solver.constitutive_model.K
        if solver._pp_J_G0 is not None:
            weight = weight + sympy.Abs(solver._pp_J_G0)
        self.projection = uw.systems.Projection(mesh, u_Field=self.work, degree=p.degree)
        self.projection.uw_function = sympy.Matrix([0])
        self.projection.uw_weighting_function = weight
        self.projection.smoothing = 0.0

    def assemble(self):
        """The weighted mass matrix at the current solution, and its DM."""
        self.projection.solve()          # a zero right-hand side: sets the solver up
        snes = self.projection.snes
        x = self.projection.dm.getGlobalVec()
        self.projection.dm.localToGlobal(self.work.vec, x)
        J, P = snes.getJacobian()[:2]
        snes.computeJacobian(x, J, P)
        self.projection.dm.restoreGlobalVec(x)
        return J, self.projection.dm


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
        :math:`\|M_{1/\eta}^{-1} r_p\| / \|p_\mathrm{ref}\|`, the same on every rank.
    relative_to : str
        ``"dynamic pressure"`` (the pressure with its depth profile removed) or
        ``"total pressure"``.
    """
    from underworld3.utilities.rotated_bc import (_gather_fields_to_global,
                                                  _pressure_mass_schur_pmat)
    pressure_is, pressure_dm = solver._subdict["pressure"]
    X = _gather_fields_to_global(solver)
    F = X.duplicate()
    solver.snes.computeFunction(X, F)
    r_p = F.getSubVector(pressure_is).copy()
    p = X.getSubVector(pressure_is).copy()
    local = solver.p.vec.duplicate()

    M = _pressure_mass_schur_pmat(solver) if solver.saddle_preconditioner is None else None
    if M is not None:
        z = _mass_solve(M, r_p)
        M.destroy()
    else:
        if solver._pressure_error_mass is None:
            solver._pressure_error_mass = _WeightedPressureMass(solver)
        Mw, dm_w = solver._pressure_error_mass.assemble()
        pressure_dm.globalToLocal(r_p, local)
        rhs = dm_w.getGlobalVec()
        dm_w.localToGlobal(local, rhs)
        z_w = _mass_solve(Mw, rhs)
        dm_w.globalToLocal(z_w, local)
        dm_w.restoreGlobalVec(rhs)
        z_w.destroy()
        z = r_p.duplicate()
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
                f"{type(solver).__name__}: the solve converged, but its pressure error "
                f"is about {estimate:.1e} of the {reference}, above "
                f"{PRESSURE_ERROR_WARNING_THRESHOLD:g}. The estimate covers the linear "
                f"solve only, not an unfinished nonlinear iteration. A "
                f"solver.tolerance of about {suggested_tolerance(tolerance, estimate):.0e} "
                f"(now {tolerance:g}) would bring it below "
                f"{PRESSURE_ERROR_WARNING_THRESHOLD:g}: the error scales with the "
                f"tolerance. As a rule, with a sharp viscosity contrast the tolerance "
                f"is about the pressure error wanted divided by the viscosity ratio "
                f"(1e-6 for 1 % at a ratio of 1e4); smooth viscosity variations do not "
                f"need this. The value is kept in solver.pressure_error_estimate; "
                f"solver.check_pressure_error = False turns the check off (#1448).",
                RuntimeWarning)
