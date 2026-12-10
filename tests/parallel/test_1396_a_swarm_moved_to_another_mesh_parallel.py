"""A swarm moved to another mesh (``swarm.mesh = new_mesh``) lives on it (#1396,
#867).

The setter re-registered the swarm and rebuilt its proxies on the new mesh,
but left each particle on the rank that held it under the OLD mesh's
partition, and kept the old mesh's cell of each particle: until something
migrated the swarm, a rank held particles outside its part of the new mesh,
and the cells used for cell-wise work were the old mesh's. Unregistering from
the mesh being left is #867.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1396_a_swarm_moved_to_another_mesh_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1396_a_swarm_moved_to_another_mesh_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(240, method="thread")]


@pytest.fixture
def moved():
    """A swarm filled on mesh A, then assigned to mesh B: the same unit square,
    meshed and so partitioned differently."""
    uw.reset_default_model()
    A = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0),
                                     maxCoords=(1.0, 1.0))
    B = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                          cellSize=0.1, regular=False)
    swarm = uw.swarm.Swarm(A)
    s = uw.swarm.SwarmVariable("S1396", swarm, 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    s.data[:, 0] = 2.0
    swarm._owning_cells()                       # cells found on A, as any cell-wise use does
    total = uw.mpi.comm.allreduce(swarm.local_size)
    swarm.mesh = B
    swarm.s1396 = s
    yield A, B, swarm, total
    uw.reset_default_model()


def _coords(swarm):
    return np.asarray(swarm._particle_coordinates.data).reshape(-1, swarm.cdim)


def test_every_particle_is_on_a_rank_whose_part_of_the_new_mesh_holds_it(moved):
    A, B, swarm, total = moved
    X = _coords(swarm)
    inside = np.asarray(B.points_in_domain(X, strict_validation=True)) if len(X) else np.zeros(0, bool)
    outside = int(np.count_nonzero(~inside))
    assert uw.mpi.comm.allreduce(outside) == 0
    assert uw.mpi.comm.allreduce(swarm.local_size) == total            # none lost


def test_the_owning_cells_are_the_new_meshs(moved):
    A, B, swarm, total = moved
    X = _coords(swarm)
    cells = np.asarray(swarm._owning_cells())
    if len(X):
        expected = np.asarray(B._robust_owning_cells(X), dtype=np.int64)
        np.testing.assert_array_equal(cells, expected)
    uw.mpi.comm.barrier()


def test_the_swarm_leaves_the_old_mesh(moved):
    """#867 (already right on development): the swarm is unregistered from the
    mesh it leaves, not from the model's primary mesh."""
    A, B, swarm, total = moved
    assert swarm.mesh is B
    assert swarm not in list(A._registered_swarms)
    assert swarm in list(B._registered_swarms)


def test_a_proxy_on_the_new_mesh_reads_the_particles(moved):
    A, B, swarm, total = moved
    s = swarm.s1396
    assert s._meshVar.mesh is B
    B.update_lvec()
    values = np.asarray(s._meshVar.data).ravel()
    if values.size:
        assert np.allclose(values, 2.0)
    uw.mpi.comm.barrier()
