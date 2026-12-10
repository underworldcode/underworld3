"""A swarm populated on some ranks only: every rank takes the same branch.

Until particles are added on a rank, PETSc reports that rank's DMSwarm size as
-1 (#702), a rank-local state. When an add of no particles is made on rank 0
only, the other ranks stay in it while rank 0 does not. ``migrate``,
``_route_by_nearest_centroid`` and ``advection`` agree the state over the
ranks (``Swarm._agree_never_populated``), so none of them branches on it rank
by rank: a rank still unpopulated is sized 0 and takes part as an empty rank.
The public routes to that state are covered too: an add inside
``migration_control`` on rank 0 only, and a snapshot restore into a fresh
swarm where a rank saved nothing.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0118_swarm_populated_on_some_ranks_parallel.py
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]


def _swarm():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    return mesh, swarm, s


def _add_nothing_on_rank_0(swarm):
    # the raw add a rank makes when it adds no particle; only rank 0 makes it
    if uw.mpi.rank == 0:
        swarm.dm.finalizeFieldRegister()
        swarm.dm.addNPoints(npoints=0)
    assert swarm._never_populated == (uw.mpi.rank != 0)


def test_migrate_with_only_rank_0_added():
    _mesh, swarm, s = _swarm()
    _add_nothing_on_rank_0(swarm)
    swarm.migrate()
    assert swarm.local_size == 0
    assert not swarm._never_populated          # every rank is now an empty rank
    assert s.array.shape[0] == 0
    swarm.migrate()                             # and again, as an ordinary empty swarm
    assert int(uw.mpi.comm.allreduce(swarm.local_size)) == 0


def test_routing_with_only_rank_0_added():
    _mesh, swarm, _s = _swarm()
    _add_nothing_on_rank_0(swarm)
    swarm._route_by_nearest_centroid()
    assert swarm.local_size == 0


def test_advection_with_only_rank_0_added_does_not_raise():
    mesh, swarm, _s = _swarm()
    x, y = mesh.X
    _add_nothing_on_rank_0(swarm)
    # some rank has added, so the swarm is not "never populated": no rank raises
    swarm.advection(sympy.Matrix([[-y, x]]), 0.01)
    assert int(uw.mpi.comm.allreduce(swarm.local_size)) == 0


def _rank_0_points(mesh):
    # a few of rank 0's own cell centroids: owned there, so only rank 0 adds
    # (computed on every rank, in case the computation is collective)
    centroids = np.asarray(mesh._get_cell_radii()[1], dtype=float)[:, :2]
    if uw.mpi.rank != 0:
        return np.zeros((0, 2))
    return centroids[:5]


def test_migration_control_with_only_rank_0_adding_completes():
    # every rank's count changes on the add (rank 0's to 5, the others' from
    # -1 to 0), so no rank migrates at the exit; the decision is agreed
    mesh, swarm, _s = _swarm()
    with swarm.migration_control():
        swarm.add_particles_with_coordinates(_rank_0_points(mesh))
    assert int(uw.mpi.comm.allreduce(swarm.local_size)) == 5


def test_restoring_an_empty_rank_into_a_fresh_swarm():
    # the restore leaves a rank with nothing saved never populated while the
    # others are populated; it is made an empty rank, so the writes of the
    # proxied variable (its proxy update is collective) run on every rank
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    src = uw.swarm.Swarm(mesh)
    s0 = uw.swarm.SwarmVariable("s", src, 1, proxy_degree=1)
    src.add_particles_with_coordinates(_rank_0_points(mesh))
    s0.data[:, 0] = 3.0
    payload = src.snapshot_payload()

    dst = uw.swarm.Swarm(mesh)
    s1 = uw.swarm.SwarmVariable("s", dst, 1, proxy_degree=1)
    payload["name"] = dst._snapshot_stable_name()
    dst.apply_snapshot_payload(payload)
    assert not dst._never_populated
    assert int(uw.mpi.comm.allreduce(dst.local_size)) == 5
    assert np.all(s1.data[:, 0] == 3.0)
    dst.migrate()
    assert int(uw.mpi.comm.allreduce(dst.local_size)) == 5


def test_advecting_a_swarm_no_rank_populated_raises_on_every_rank():
    mesh, swarm, _s = _swarm()
    x, y = mesh.X
    with pytest.raises(RuntimeError, match="never been populated"):
        swarm.advection(sympy.Matrix([[-y, x]]), 0.01)
