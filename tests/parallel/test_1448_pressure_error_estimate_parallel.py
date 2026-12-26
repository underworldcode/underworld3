"""The pressure-error estimate under mpirun (#1448): one value on every rank, one
warning on rank 0, and the private weighted mass matrix (a given
``saddle_preconditioner``) numbered like the Schur block it stands in for.

The estimate is built from global reductions, so every rank must hold the same
number and take the same decision; a rank-local value would warn on some ranks
and not others, or hang a later collective. The private path moves the pressure
residual between the solver's numbering and its own through local vectors, which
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


def _stokes(mesh, tag, saddle_preconditioner=None):
    """The box of the serial test: a viscosity jump of 1e4 at x = 0.5, free-slip
    walls, the default tolerance, which leaves the pressure about 10 % wrong."""
    x, y = mesh.X
    v = uw.discretisation.MeshVariable(f"V{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{tag}", mesh, 1, degree=1, continuous=True)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = sympy.Piecewise(
        (1.0e4, x > 0.5), (1.0, True))
    stokes.petsc_options["snes_type"] = "ksponly"
    if saddle_preconditioner is not None:
        stokes.saddle_preconditioner = saddle_preconditioner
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


def test_every_rank_holds_the_estimate_and_rank_0_alone_warns():
    stokes = _stokes(_box(), "par")
    warned = _solve(stokes)
    estimates = uw.mpi.comm.allgather(stokes.pressure_error_estimate)
    counts = uw.mpi.comm.allgather(warned)

    assert all(e == estimates[0] for e in estimates), estimates
    # 0.197 in serial; the partition changes the preconditioner, not the size
    assert 0.1 < estimates[0] < 0.4, estimates
    assert counts == [1] + [0] * (uw.mpi.size - 1), counts


def test_a_given_saddle_preconditioner_gives_the_same_estimate_on_every_rank():
    """The same 1/eta, written as another expression, takes the private matrix;
    its estimate equals the Schur block's."""
    mesh = _box()
    x, _ = mesh.X
    default = _stokes(mesh, "pd")
    given = _stokes(mesh, "pg", saddle_preconditioner=sympy.Piecewise(
        (1.0e-4, x > 0.5), (1.0, True)))
    _solve(default)
    _solve(given)
    pairs = uw.mpi.comm.allgather((default.pressure_error_estimate,
                                   given.pressure_error_estimate))

    assert all(pair == pairs[0] for pair in pairs), pairs
    assert pairs[0][1] == pytest.approx(pairs[0][0], rel=1.0e-6), pairs
