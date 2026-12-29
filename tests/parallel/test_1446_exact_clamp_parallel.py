"""The exact box clamp holds through parallel advection, and the facet test stays off.

An undeformed box's face clamp puts a particle exactly on the wall, so swarm
advection skips the facet test (``Mesh._analytic_closure_is_exact``). In parallel
the point location read the coordinates through a writable view on every step,
which moved the coordinate vector's state with no value changed; the flag, keyed
on that state, lapsed for good after the first step, and every call sent the
particles collected at the walls through the facet restore's per-point loop
(a 3-D box at np 2 went from 0.2 to 1.9 s per call in 12 calls). Counted, not
timed: the flag holds on every rank and the facet test is never entered. On a
deformed box the facet geometry is built once, not on every step.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from mpi4py import MPI

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_a]


def _counting(obj, name, counts):
    fn = getattr(obj, name)

    def counted(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return fn(*args, **kwargs)

    setattr(obj, name, counted)


def _into_the_walls(mesh):
    # pushes particles out through every wall of the unit box
    return sympy.Matrix([[2.0 * (c - 0.5) for c in mesh.X]])


@pytest.mark.parametrize("dim", [2, 3])
def test_an_undeformed_box_keeps_its_exact_clamp_and_never_enters_the_facet_test(dim):
    if dim == 2:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 12)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=1.0 / 5)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    counts = {}
    _counting(swarm, "_facet_restore_candidates", counts)
    _counting(mesh, "_facet_return_coords_to_bounds", counts)
    _counting(mesh, "_nearest_boundary_facets", counts)
    n0 = swarm.dm.getSize()
    v = _into_the_walls(mesh)
    dt = 0.5 * float(mesh.get_min_radius())
    for step in range(10):
        swarm.advection(v, dt)
        held = uw.mpi.comm.allreduce(bool(mesh._analytic_closure_is_exact), op=MPI.LAND)
        assert held, f"the exact clamp lapsed at step {step}"
    entered = uw.mpi.comm.allreduce(sum(counts.values()), op=MPI.SUM)
    assert entered == 0, counts
    assert swarm.dm.getSize() == n0


def test_a_deformed_box_builds_its_facet_geometry_once_over_ten_steps():
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 12)
    X = np.asarray(mesh.X.coords, dtype=float).copy()
    X[:, 0] *= 1.0 - 0.1 * np.sin(np.pi * X[:, 1])
    mesh.deform(X)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    v = _into_the_walls(mesh)
    dt = 0.5 * float(mesh.get_min_radius())
    swarm.advection(v, dt)
    facets = mesh._bnd_restore_cache[1]
    rebuilt = 0
    for _ in range(9):
        swarm.advection(v, dt)
        rebuilt += mesh._bnd_restore_cache[1] is not facets
        facets = mesh._bnd_restore_cache[1]
    assert rebuilt == 0


@pytest.mark.parametrize("dim", [2, 3])
def test_a_coordinate_change_on_one_rank_lapses_the_exact_clamp_on_every_rank(dim):
    # The flag decides whether the collective facet test runs, so every rank
    # must take the same answer. One rank's coordinates are written through the
    # vector alone (no mesh rebuild, no other rank told): that rank's own flag
    # lapses, and the answer agreed for the step must be False everywhere. A
    # rank-local answer would send one rank into the facet test and leave the
    # others waiting.
    if dim == 2:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 12)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=1.0 / 5)
    comm = uw.mpi.comm
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    v = _into_the_walls(mesh)
    dt = 0.5 * float(mesh.get_min_radius())
    for _ in range(2):
        swarm.advection(v, dt)
    assert all(comm.allgather(bool(mesh._analytic_closure_is_exact)))

    if comm.rank == comm.size - 1:
        a = mesh.dm.getCoordinatesLocal().array
        a[0] += 1.0e-3
        del a
    local = comm.allgather(bool(mesh._analytic_closure_is_exact))
    assert local == [True] * (comm.size - 1) + [False]

    # asked directly first, so a rank-local answer fails here instead of hanging
    # in the step below
    assert comm.allgather(mesh._analytic_closure_is_exact_on_every_rank()) == [False] * comm.size

    agreed = []
    ask = mesh._analytic_closure_is_exact_on_every_rank

    def recorded():
        answer = ask()
        agreed.append(answer)
        return answer

    mesh._analytic_closure_is_exact_on_every_rank = recorded
    counts = {}
    _counting(mesh, "_facet_return_coords_to_bounds", counts)
    n0 = swarm.dm.getSize()
    for _ in range(3):
        swarm.advection(v, dt)
    answers = comm.allgather(agreed)
    assert answers == [[False] * 3] * comm.size, answers
    # every rank went through the facet test together
    assert all(comm.allgather(counts.get("_facet_return_coords_to_bounds", 0) > 0))
    assert swarm.dm.getSize() == n0
