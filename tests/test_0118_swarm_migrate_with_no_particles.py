"""A swarm that has never been populated reads as an empty swarm.

Until particles are added on some rank, PETSc reports the DMSwarm's local size
as -1 on every rank (#702). ``Swarm.migrate()`` read the coordinate field first,
and ``DMSwarm.getField`` on that swarm died inside numpy ("negative dimensions
are not allowed"); reading a variable's ``.array`` died the same way. Such a
swarm now reports zero particles, migrating it does nothing, and its variables
read as empty arrays. Advecting it is still an error (#702,
test_0116_swarm_never_populated).

Run: pixi run python -m pytest tests/test_0118_swarm_migrate_with_no_particles.py -v
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _never_populated():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    v = uw.swarm.SwarmVariable("v", swarm, 2)
    return swarm, s, v


@pytest.mark.parametrize("kwargs", [{}, {"delete_lost_points": True},
                                    {"delete_lost_points": False}],
                         ids=["default", "delete", "keep"])
def test_migrating_a_never_populated_swarm_does_nothing(kwargs):
    # migrate returns before it reads delete_lost_points; the three forms are
    # kept so that a reordering of migrate cannot bring one of them back
    swarm, s, _v = _never_populated()
    swarm.migrate(**kwargs)
    assert swarm.local_size == 0
    # still usable: populated afterwards, its variable holds values
    swarm.populate(fill_param=1)
    assert int(uw.mpi.comm.allreduce(swarm.local_size)) > 0
    s.array[:, 0, 0] = 2.0
    assert np.all(s.array[:, 0, 0] == 2.0)


def test_a_never_populated_swarm_counts_zero_and_reads_empty():
    swarm, s, v = _never_populated()
    assert swarm.local_size == 0
    assert s.array.shape == (0, 1, 1)
    assert v.array.shape == (0, 1, 2)
