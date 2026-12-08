"""A deferred write made on some ranks only is flushed without a hang (#1355).

Writes to a swarm variable inside ``migration_control()`` or
``migration_disabled()`` are deferred, and packed into the DMSwarm when the
context exits (``Swarm._flush_pending_petsc_sync``). The set of pending names is
rank-local: it holds what each rank wrote. Packing a variable updates its proxy,
and for an ``IndexSwarmVariable`` that update is collective. When only some
ranks wrote the index variable, only those ranks entered the proxy update, and
the job hung (or the update paired with the exit's own collective on the other
ranks).

Every case writes the index variable on rank 0 only, then checks that every rank
leaves the context and that rank 0's write reached the swarm.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0121_flush_pending_set_differs_by_rank_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(120)]


def _swarm_with_material(proxy_location):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_degree=1,
                                           proxy_location=proxy_location)
    swarm.populate(fill_param=2)
    material.array[...] = 0
    return mesh, swarm, material


@pytest.mark.parametrize("proxy_location", ["integration_points", "nodes"])
@pytest.mark.parametrize("context", ["migration_control", "migration_disabled"])
def test_an_index_write_on_rank_0_only_is_flushed_without_a_hang(context, proxy_location):
    _mesh, swarm, material = _swarm_with_material(proxy_location)
    with getattr(swarm, context)():
        if uw.mpi.rank == 0:
            material.array[...] = 1
    # every rank got here; rank 0's write reached the DMSwarm
    swarm._invalidate_canonical_data()
    expected = 1 if uw.mpi.rank == 0 else 0
    held = uw.mpi.comm.allgather(bool(np.all(material.array[...] == expected)))
    assert all(held), held


@pytest.mark.parametrize("proxy_location", ["integration_points", "nodes"])
def test_an_index_write_on_rank_0_only_outside_any_context(proxy_location):
    # the same write with no context: it packs at once, and the pack refreshes
    # the proxy (collective) on the writing rank only
    _mesh, swarm, material = _swarm_with_material(proxy_location)
    if uw.mpi.rank == 0:
        material.array[...] = 1
    swarm._invalidate_canonical_data()
    expected = 1 if uw.mpi.rank == 0 else 0
    held = uw.mpi.comm.allgather(bool(np.all(material.array[...] == expected)))
    assert all(held), held
