"""A stale proxy whose swarm is gone is refused in parallel too (#1398), also
where only some ranks changed the particles before the swarm went.

``global_evaluate`` is collective, so every rank refuses together.
``evaluate`` may be called on one rank alone, so it checks that rank's
proxy only and never waits on the others.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1398_a_proxy_whose_swarm_is_gone_parallel.py
"""
import gc

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(180, method="thread")]


def _orphan_stale_on_rank_0(location):
    """A proxy read once while fresh everywhere, then changed on rank 0 only,
    and its swarm collected."""
    uw.reset_default_model()
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 8, regular=False)
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("p1398", swarm, 1, proxy_location=location, proxy_degree=1)
    swarm.populate(fill_param=2)
    var.data[:, 0] = 1.0
    expression = var.sym[0]
    uw.function.global_evaluate(expression, np.array([[0.5, 0.5]]))   # fresh everywhere
    if uw.mpi.rank == 0:
        var.data[:, 0] = 5.0                                           # stale on rank 0 only
    del swarm
    gc.collect()
    return expression


def _refused(evaluate, expression):
    """Whether evaluating is refused as an orphaned stale proxy. Returns
    instead of raising, so a rank that is not refused still reaches the
    collective check and the test fails rather than hangs."""
    try:
        evaluate(expression, np.array([[0.5, 0.5]]))
    except RuntimeError as error:
        return "outlive" in str(error)
    return False


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_global_evaluate_refuses_on_every_rank(location):
    expression = _orphan_stale_on_rank_0(location)
    refused = _refused(uw.function.global_evaluate, expression)
    assert all(uw.mpi.comm.allgather(refused))                         # every rank refused


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_evaluate_on_the_stale_rank_alone_refuses_without_waiting(location):
    expression = _orphan_stale_on_rank_0(location)
    refused = True
    if uw.mpi.rank == 0:                                               # rank-local call
        refused = _refused(uw.function.evaluate, expression)
    assert all(uw.mpi.comm.allgather(refused))                         # no rank was left waiting
