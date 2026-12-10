"""A swarm moved to another mesh (``swarm.mesh = new_mesh``) lives on it (#1396,
#867).

The setter re-registered the swarm and rebuilt its proxies on the new mesh,
but left each particle on the rank that held it under the OLD mesh's
partition, and kept the old mesh's cell of each particle: until something
migrated the swarm, a rank held particles outside its part of the new mesh,
and the cells used for cell-wise work were the old mesh's. Unregistering from
the mesh being left is #867.

The move is made outside any migration scope and inside
``migration_disabled()``, the documented way to batch swarm operations. Inside
it, ``migrate()`` returns at once, and the setter records the new mesh's
geometry as seen, so nothing moved the swarm later either.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1396_a_swarm_moved_to_another_mesh_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1396_a_swarm_moved_to_another_mesh_parallel.py
"""
import contextlib

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(240, method="thread")]

SCOPES = ["no scope", "migration_disabled"]


def _scope(swarm, scope):
    return swarm.migration_disabled() if scope == "migration_disabled" else contextlib.nullcontext()


def _coords(swarm):
    return np.asarray(swarm._particle_coordinates.data).reshape(-1, swarm.cdim)


_POINTS = np.array([[0.1, 0.5], [0.45, 0.5], [0.8, 0.5]])


def _move(B, scope, location="nodes", res=8):
    """A swarm filled on an 8x8 quad box of the unit square, carrying x, with
    its cells found and its proxy read there; then assigned to B."""
    uw.reset_default_model()
    A = uw.meshing.StructuredQuadBox(elementRes=(res, res), minCoords=(0.0, 0.0),
                                     maxCoords=(1.0, 1.0))
    swarm = uw.swarm.Swarm(A)
    s = uw.swarm.SwarmVariable("S1396", swarm, 1, proxy_location=location, proxy_degree=1)
    swarm.populate(fill_param=2)
    s.data[:, 0] = _coords(swarm)[:, 0]          # the field is x
    swarm._owning_cells()                       # cells found on A, as any cell-wise use does
    uw.function.global_evaluate(s.sym[0], _POINTS)   # its proxy used on A
    total = uw.mpi.comm.allreduce(swarm.local_size)
    B = B()
    with _scope(swarm, scope):
        swarm.mesh = B
    return A, B, swarm, s, total


def _other_partition():
    """The same unit square, meshed and so partitioned differently."""
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, regular=False)


def _left_half():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(0.5, 1.0),
                                             cellSize=0.1, regular=False)


def _finer_quads():
    return uw.meshing.StructuredQuadBox(elementRes=(10, 10), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))


def _outside(B, swarm):
    X = _coords(swarm)
    inside = np.asarray(B.points_in_domain(X, strict_validation=True)) if len(X) else np.zeros(0, bool)
    return uw.mpi.comm.allreduce(int(np.count_nonzero(~inside)))


@pytest.mark.parametrize("scope", SCOPES)
def test_every_particle_is_on_a_rank_whose_part_of_the_new_mesh_holds_it(scope):
    A, B, swarm, s, total = _move(_other_partition, scope)
    assert _outside(B, swarm) == 0
    assert uw.mpi.comm.allreduce(swarm.local_size) == total            # none lost


@pytest.mark.parametrize("scope", SCOPES)
def test_particles_outside_a_smaller_new_mesh_are_not_kept(scope):
    """The new mesh is the left half of the old one: the particles outside it
    are handled as migrate() handles them, and none keeps a cell of -1."""
    A, B, swarm, s, total = _move(_left_half, scope)
    assert _outside(B, swarm) == 0
    kept = uw.mpi.comm.allreduce(swarm.local_size)
    assert 0 < kept < total
    cells = np.asarray(swarm._owning_cells())
    assert uw.mpi.comm.allreduce(int(np.count_nonzero(cells < 0))) == 0


@pytest.mark.parametrize("scope", SCOPES)
def test_the_owning_cells_are_the_new_meshs(scope):
    A, B, swarm, s, total = _move(_other_partition, scope)
    X = _coords(swarm)
    cells = np.asarray(swarm._owning_cells())
    if len(X):
        expected = np.asarray(B._robust_owning_cells(X), dtype=np.int64)
        np.testing.assert_array_equal(cells, expected)
    uw.mpi.comm.barrier()


def test_the_swarm_leaves_the_old_mesh():
    """#867 (already right on development): the swarm is unregistered from the
    mesh it leaves, not from the model's primary mesh."""
    A, B, swarm, s, total = _move(_other_partition, "no scope")
    assert swarm.mesh is B
    assert swarm not in list(A._registered_swarms)
    assert swarm in list(B._registered_swarms)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("location", ["nodes", "cells"])
def test_a_proxy_on_the_new_mesh_reads_the_particles(location, scope):
    """The proxy, made again on the new mesh, is fitted there from the
    particles and reads x. It was up to date on the old mesh, so nothing
    else marks the new one as needing a fit."""
    A, B, swarm, s, total = _move(_finer_quads, scope, location=location)
    assert s._meshVar.mesh is B
    values = np.asarray(uw.function.global_evaluate(s.sym[0], _POINTS)).reshape(-1)
    np.testing.assert_allclose(values, _POINTS[:, 0], atol=1.0e-6)
