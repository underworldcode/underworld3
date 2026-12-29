"""evaluate(..., evalf=True) flags a point as extrapolated only when it is not in
this rank's mesh (#798). It flagged every point, so at np > 1 each rank warned that
all its query points were "not located on this rank", and Swarm.estimate_dt, which
evaluates this way on the swarm's own particles, made every advection warn on every
rank, every step."""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.mpi(min_size=2),
              pytest.mark.timeout(300, method="thread")]


def _setup():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=2)
    V = uw.discretisation.MeshVariable("V", mesh, 2, degree=2)
    V.array[...] = 1.0
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    return mesh, V, swarm


def _not_located_warnings(record):
    return [w for w in record if "not located on this rank" in str(w.message)]


def test_evalf_flags_none_of_this_ranks_own_particles():
    mesh, V, swarm = _setup()
    pts = np.asarray(swarm._particle_coordinates.data)
    _, flag = uw.function.evaluate(V.sym, pts, evalf=True, check_extrapolated=True)
    assert not np.any(flag)


def test_evalf_still_flags_a_point_outside_the_mesh():
    mesh, V, swarm = _setup()
    pts = np.array([[1.5, 0.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, flag = uw.function.evaluate(V.sym, pts, evalf=True, check_extrapolated=True)
    assert np.all(flag)


def test_advection_does_not_warn_about_the_swarms_own_particles():
    mesh, V, swarm = _setup()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        swarm.estimate_dt(V.sym)
        swarm.advection(V.sym, 0.01)
    assert _not_located_warnings(record) == []
