"""The pressure-error estimate under mpirun (#1448): one value on every rank, one
warning on rank 0, and, with the fields fixed, the serial value on every rank.

The estimate is built from global reductions, so every rank must hold the same
number and take the same decision; a rank-local value would warn on some ranks
and not others, or hang a later collective. The estimator moves the pressure
residual between the solver's numbering and its own spaces through local vectors, which
only a run with more than one rank can get wrong.

    python scripts/mpi_supervisor.py --silence 300 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1448_pressure_error_estimate_parallel.py
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]


def _stokes(mesh, tag):
    """The box of the serial test: a viscosity jump of 1e4 at x = 0.5, free-slip
    walls, the default tolerance, which leaves the dynamic pressure about a third wrong."""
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
    local = stokes.p.vec.duplicate()
    local.setArray(np.asarray(stokes.p.coords).reshape(-1, 2)[:, 1])
    depth = sub.duplicate()
    pressure_dm.localToGlobal(local, depth)
    X.restoreSubVector(pressure_is, sub)     # sub is not to be touched after this
    depth_values = depth.getArray().copy()
    for vec in (depth, local, X):
        vec.destroy()
    return pressure, depth_values, count


def _true_error(loose, reference):
    """||p - p_ref|| over the reference's dynamic pressure, means removed, summed
    over the ranks."""
    from underworld3.utilities.pressure_error import _depth_profile_removed, _global_sum
    a, _, count = _owned_pressure(loose)
    b, depth, _ = _owned_pressure(reference)
    a = a - _global_sum(a.sum()) / count
    b = b - _global_sum(b.sum()) / count
    dynamic = _depth_profile_removed(b, depth)
    return float(np.sqrt(_global_sum(np.dot(a - b, a - b)) / _global_sum(np.dot(dynamic, dynamic))))


def test_every_rank_holds_the_estimate_and_rank_0_alone_warns():
    """The partition changes the preconditioner, so the error the default
    tolerance leaves changes with it (0.355 at np 1, 0.416 at np 2, 0.343 at
    np 4): the estimate is checked against a solve at 1e-10 on the same mesh
    and partition. It read 0.86, 1.49 and 1.09 times that error; the band is
    0.5 to 2."""
    mesh = _box()
    stokes = _stokes(mesh, "par")
    warned = _solve(stokes)
    estimates = uw.mpi.comm.allgather(stokes.pressure_error_estimate)
    counts = uw.mpi.comm.allgather(warned)

    assert all(e == estimates[0] for e in estimates), estimates
    assert counts == [1] + [0] * (uw.mpi.size - 1), counts

    reference = _stokes(mesh, "par_ref")
    reference.tolerance = 1.0e-10
    reference.check_pressure_error = False
    _solve(reference)
    error = _true_error(stokes, reference)
    assert 0.2 < error < 0.6, error                # the fixture shows the effect
    assert 0.5 < estimates[0] / error < 2.0, (estimates[0], error)


def _fixed_fields(stokes):
    """Velocity and pressure set from formulas at their nodes, so the estimate is a
    function of the fields alone and must not depend on the partition."""
    xv = np.asarray(stokes.u.coords)
    stokes.u.array[:, 0, 0] = xv[:, 0] * xv[:, 1]
    stokes.u.array[:, 0, 1] = xv[:, 0] ** 2 - xv[:, 1] ** 2 + 0.3 * xv[:, 1]
    xp = np.asarray(stokes.p.coords)
    stokes.p.array[:, 0, 0] = np.cos(np.pi * xp[:, 0]) * xp[:, 1] + xp[:, 1] ** 2


SERIAL_ESTIMATE_OF_THE_FIXED_FIELDS = 2.448574e5   # np 1; large, since the fields are no solution


def test_the_estimate_of_fixed_fields_is_the_serial_value_on_every_rank():
    """The estimator moves the residual between the solver's numbering and its own
    private spaces through local vectors; with the fields fixed, every rank must
    hold the serial value (measured at np 1, 2026-12-27)."""
    from underworld3.utilities.pressure_error import estimate_pressure_error
    stokes = _stokes(_box(), "fix")
    stokes.check_pressure_error = False
    _solve(stokes)                      # builds the solver; the fields are then replaced
    _fixed_fields(stokes)
    estimate, relative_to = estimate_pressure_error(stokes)
    values = uw.mpi.comm.allgather(estimate)

    assert all(e == values[0] for e in values), values
    assert relative_to == "dynamic pressure"
    assert values[0] == pytest.approx(SERIAL_ESTIMATE_OF_THE_FIXED_FIELDS, rel=1.0e-4), values
