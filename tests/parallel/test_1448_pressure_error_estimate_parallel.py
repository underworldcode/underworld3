"""The pressure-error estimate under mpirun (#1448): one value on every rank, one
warning on rank 0, and, with the fields fixed, the serial value on every rank.

The estimate is built from global reductions, so every rank must hold the same
number and take the same decision; a rank-local value would warn on some ranks
and not others, or hang a later collective. The viscosity is evaluated at the
local nodes and moved to the owned ones through local vectors, which only a run
with more than one rank can get wrong.

    python scripts/mpi_supervisor.py --silence 300 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1448_pressure_error_estimate_parallel.py
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw
from mpi4py import MPI

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]


def _stokes(mesh, tag, tolerance=None):
    """The box of the serial test: a viscosity jump of 1e4 at x = 0.5, free-slip walls."""
    x, y = mesh.X
    v = uw.discretisation.MeshVariable(f"V{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{tag}", mesh, 1, degree=1, continuous=True)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = sympy.Piecewise(
        (1.0e4, x > 0.5), (1.0, True))
    stokes.petsc_options["snes_type"] = "ksponly"
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(sympy.pi * x) * sympy.cos(sympy.pi * y)]])
    for wall, cond in (("Left", (0.0, None)), ("Right", (0.0, None)),
                       ("Bottom", (None, 0.0)), ("Top", (None, 0.0))):
        stokes.add_dirichlet_bc(cond, wall)
    stokes.petsc_use_pressure_nullspace = True
    if tolerance is not None:
        stokes.tolerance = tolerance
    return stokes


def _solve(stokes):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stokes.solve(zero_init_guess=True)
    return sum("pressure error" in str(w.message) for w in caught)


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=3)


def _owned_pressure(stokes):
    """The pressure and the depth at the pressure nodes this rank owns."""
    from underworld3.utilities.rotated_bc import _gather_fields_to_global
    pressure_is, pressure_dm = stokes._subdict["pressure"]
    X = _gather_fields_to_global(stokes)
    sub = X.getSubVector(pressure_is)
    pressure, count = sub.getArray().copy(), sub.getSize()
    depth = sub.duplicate()
    X.restoreSubVector(pressure_is, sub)     # sub is not to be touched after this
    local = stokes.p.vec.duplicate()
    local.setArray(np.asarray(stokes.p.coords).reshape(-1, 2)[:, 1])
    pressure_dm.localToGlobal(local, depth)
    depth_values = depth.getArray().copy()
    for vec in (depth, local, X):
        vec.destroy()
    return pressure, depth_values, count


def _global_sum(values):
    return uw.mpi.comm.allreduce(values, op=MPI.SUM)


def _depth_profile_removed(values, depth, degree=8):
    """``values`` less the least-squares fit of a Legendre polynomial in depth,
    the same fit on every rank (an independent reference for the estimate's own)."""
    lo = uw.mpi.comm.allreduce(depth.min() if depth.size else np.inf, op=MPI.MIN)
    hi = uw.mpi.comm.allreduce(depth.max() if depth.size else -np.inf, op=MPI.MAX)
    basis = np.polynomial.legendre.legvander((2.0 * depth - (hi + lo)) / (hi - lo), degree)
    coefficients = np.linalg.lstsq(_global_sum(basis.T @ basis),
                                   _global_sum(basis.T @ values), rcond=None)[0]
    return values - basis @ coefficients


def _true_error(loose, reference):
    """||p - p_ref|| over the reference's dynamic pressure, means removed, summed
    over the ranks."""
    a, _, count = _owned_pressure(loose)
    b, depth, _ = _owned_pressure(reference)
    a = a - _global_sum(a.sum()) / count
    b = b - _global_sum(b.sum()) / count
    dynamic = _depth_profile_removed(b, depth)
    return float(np.sqrt(_global_sum(np.dot(a - b, a - b)) / _global_sum(np.dot(dynamic, dynamic))))


def test_every_rank_holds_the_estimate_and_rank_0_alone_warns():
    """The partition changes the preconditioner, so the error the default tolerance
    leaves changes with it: the estimate is checked against a solve at 1e-10 on the
    same mesh and partition, within 0.5 to 2.5 (1.0 at one rank)."""
    mesh = _box()
    stokes = _stokes(mesh, "par")
    warned = _solve(stokes)
    estimates = uw.mpi.comm.allgather(stokes.pressure_error_estimate)
    counts = uw.mpi.comm.allgather(warned)

    assert all(e == estimates[0] for e in estimates), estimates
    assert counts == [1] + [0] * (uw.mpi.size - 1), counts

    reference = _stokes(mesh, "par_ref", tolerance=1.0e-10)
    reference.check_pressure_error = False
    _solve(reference)
    error = _true_error(stokes, reference)
    assert 0.2 < error < 0.6, error                # the fixture shows the effect
    assert 0.5 < estimates[0] / error < 2.5, (estimates[0], error)


def _fixed_fields(stokes):
    """Velocity and pressure set from formulas at their nodes, so the estimate is a
    function of the fields alone and must not depend on the partition."""
    xv = np.asarray(stokes.u.coords)
    stokes.u.array[:, 0, 0] = xv[:, 0] * xv[:, 1]
    stokes.u.array[:, 0, 1] = xv[:, 0] ** 2 - xv[:, 1] ** 2 + 0.3 * xv[:, 1]
    xp = np.asarray(stokes.p.coords)
    stokes.p.array[:, 0, 0] = np.cos(np.pi * xp[:, 0]) * xp[:, 1] + xp[:, 1] ** 2


# The serial value, as pinned in tests/test_1448_stokes_pressure_error_estimate.py.
FIXED_FIELDS_ESTIMATE = 242479.452485


def test_the_estimate_of_fixed_fields_is_the_serial_value_on_every_rank():
    from underworld3.utilities.pressure_error import estimate_pressure_error
    mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 16), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0), qdegree=3)
    stokes = _stokes(mesh, "fix")
    stokes.check_pressure_error = False
    _solve(stokes)                      # builds the solver; the fields are then replaced
    _fixed_fields(stokes)
    estimate, relative_to = estimate_pressure_error(stokes)
    values = uw.mpi.comm.allgather(estimate)

    assert all(e == values[0] for e in values), values
    assert relative_to == "dynamic pressure"
    assert values[0] == pytest.approx(FIXED_FIELDS_ESTIMATE, rel=1.0e-6), values


@pytest.mark.parametrize("where", ["_owned_positions", "_pressure_block", "evaluate"])
def test_a_failure_on_one_rank_is_a_failed_estimate_on_every_rank(monkeypatch, where):
    """An error raised on the last rank alone, in the estimate's rank-local work,
    must not hang the others in a reduction: every rank reports a failed estimate,
    the solve returns, and the next solve is estimated on every rank. Before the
    failure was carried through the reductions this hung at 2 and 4 ranks."""
    from underworld3.utilities import pressure_error as pe
    target = uw.function if where == "evaluate" else pe
    original = getattr(target, where)

    def fails_on_the_last_rank(*args, **kwargs):
        if uw.mpi.rank == uw.mpi.size - 1:
            raise RuntimeError("raised on one rank")
        return original(*args, **kwargs)

    stokes = _stokes(_box(), f"one_{where}")
    monkeypatch.setattr(target, where, fails_on_the_last_rank)
    _solve(stokes)
    skipped = uw.mpi.comm.allgather(stokes.pressure_error_skipped)
    estimates = uw.mpi.comm.allgather(stokes.pressure_error_estimate)
    assert estimates == [None] * uw.mpi.size, estimates
    assert all(reason and "failed" in reason for reason in skipped), skipped

    monkeypatch.setattr(target, where, original)
    _solve(stokes)
    estimates = uw.mpi.comm.allgather(stokes.pressure_error_estimate)
    assert estimates[0] is not None and all(e == estimates[0] for e in estimates), estimates
