"""A sparse swarm's "cells" proxy at np > 1: empty ranks, one-particle ranks, and
cells beside them read the stated value or their fit, the same from every rank.

``proxy_empty`` sets the cells of a rank that holds no particles to the stated
value. That rank skips the fit but makes the same collective calls as the rest
(the proxy read and write), so nothing hangs. A rank with exactly one particle now
reaches the fit, which gives that particle's cell the particle's value.

Every assertion is on values gathered from all ranks (via global_evaluate), so
every rank asserts the same thing.

Run: mpirun -n 4 python -m pytest --with-mpi tests/parallel/test_1403_swarm_proxy_empty_parallel.py
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.cell_polynomial_projection import cell_affine_maps

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

EMPTY = -2.5
_REF = np.array([[0.3, 0.3], [0.8, 0.3], [0.3, 0.8], [0.55, 0.55], [0.9, 0.6], [0.6, 0.9]])


def field(xy):
    return 1.0 + 2.0 * xy[:, 0] + 3.0 * xy[:, 1]


def local_cells(mesh):
    v0, invJ, _ = cell_affine_maps(mesh.dm)
    if v0.shape[0] == 0:
        return v0, invJ, np.zeros((0, 2))
    J = np.linalg.inv(invJ)
    return v0, J, v0 + np.einsum("cij,j->ci", J, np.full(2, 2.0 / 3.0))


def points_in(mesh, select):
    """Six interior points in every local cell whose centroid ``select`` picks."""
    v0, J, centroids = local_cells(mesh)
    pick = np.flatnonzero(select(centroids)) if len(centroids) else np.zeros(0, dtype=int)
    if len(pick) == 0:
        return np.zeros((0, 2))
    return (v0[pick][:, None, :] + np.einsum("cij,pj->cpi", J[pick], _REF)).reshape(-1, 2)


def all_centroids(mesh):
    _, _, c = local_cells(mesh)
    return np.concatenate(uw.mpi.comm.allgather(c))


def read(var, X):
    """The proxy at points X, the same on every rank (collective)."""
    return np.asarray(uw.function.global_evaluate(var.sym[0], X)).reshape(-1)


def band(c, half_width=0.12, offset=0.0):
    return np.abs(c[:, 1] - c[:, 0] - offset) < half_width


@pytest.fixture
def mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 16, regular=False)


def _swarm(mesh, points, empty):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1,
                                 proxy_empty=empty)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    var.array[:, 0, 0] = field(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    return swarm, var


def test_a_rank_left_without_particles_reads_the_stated_value(mesh):
    """The band is filled on every rank, read, then every particle off rank 0 is moved
    into one of rank 0's band cells: the other ranks now hold none, and their cells
    must read the stated value, not the fit they held a moment ago."""
    swarm, var = _swarm(mesh, points_in(mesh, band), EMPTY)
    C = all_centroids(mesh)
    first = read(var, C)
    in_band = band(C)
    assert np.allclose(first[in_band], field(C[in_band]), atol=1e-8)
    assert np.allclose(first[~in_band], EMPTY, rtol=0, atol=1e-12)

    # rank 0's first band cell: a target inside it, known on every rank
    mine = points_in(mesh, band)[:1] if uw.mpi.rank == 0 else np.zeros((0, 2))
    target = uw.mpi.comm.bcast(mine, root=0)
    with swarm.migration_control():
        if uw.mpi.rank != 0:
            swarm._particle_coordinates.data[...] = target[0]
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert held[0] > 0 and all(h == 0 for h in held[1:]), held

    second = read(var, C)
    centroids_by_rank = uw.mpi.comm.allgather(local_cells(mesh)[2])
    for r in range(1, uw.mpi.size):
        others = read(var, centroids_by_rank[r]) if len(centroids_by_rank[r]) else np.zeros(0)
        assert np.allclose(others, EMPTY, rtol=0, atol=1e-12), (r, np.unique(others)[:5])
    assert np.isfinite(second).all()


def test_one_particle_on_rank_zero_only(mesh):
    """The reported case: particles per rank [1, 0, ...], value 7. Its cell reads 7; every other
    cell, on every rank, reads the stated value (here 0)."""
    # one interior point of rank 0's first local cell (add_particles_with_coordinates keeps local points only)
    p = points_in(mesh, lambda c: np.arange(len(c)) == 0)[3:4] if uw.mpi.rank == 0 else np.zeros((0, 2))
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1,
                                 proxy_empty=0.0)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(p))
    var.array[:, 0, 0] = 7.0
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert sum(held) == 1, held
    C = all_centroids(mesh)
    values = read(var, C)
    nonzero = np.flatnonzero(np.abs(values) > 1e-12)
    assert len(nonzero) == 1, len(nonzero)
    assert values[nonzero[0]] == pytest.approx(7.0, abs=1e-9)


def test_cells_beside_an_empty_rank_read_the_same_everywhere(mesh):
    """Particles only in rank 0's band cells. Rank 0's cells on its partition boundary
    keep their fit, the neighbouring ranks' cells read the stated value, and every rank
    reads the same numbers (the mesh has no overlap: a cell's particles are on its owner)."""
    pts = points_in(mesh, band) if uw.mpi.rank == 0 else np.zeros((0, 2))
    swarm, var = _swarm(mesh, pts, EMPTY)
    centroids_by_rank = uw.mpi.comm.allgather(local_cells(mesh)[2])
    C0 = centroids_by_rank[0]
    v0 = read(var, C0)
    b0 = band(C0)
    assert np.allclose(v0[b0], field(C0[b0]), atol=1e-8)
    assert np.allclose(v0[~b0], EMPTY, rtol=0, atol=1e-12)
    for r in range(1, uw.mpi.size):
        if len(centroids_by_rank[r]):
            assert np.allclose(read(var, centroids_by_rank[r]), EMPTY, rtol=0, atol=1e-12), r
    # the same values on every rank
    agree = uw.mpi.comm.allgather(np.round(v0, 12).tobytes())
    assert all(a == agree[0] for a in agree)
