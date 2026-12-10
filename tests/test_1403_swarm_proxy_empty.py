"""A sparse swarm's "cells" proxy reads a stated value where there are no particles.

``SwarmVariable(..., proxy_location="cells", proxy_empty=value)``: a cell that
holds no particles, and every cell of a rank that holds none, takes ``value``.
A swarm seeded only where a field is non-zero (damage made along a fault) needs
absence to mean the field's background value. Without ``proxy_empty`` an empty
cell keeps its previous fit, and on the first fit takes a linear fit to the
nearest particles anywhere, so a sparse field never reads its background away
from its particles.

Serial cases here; the parallel ones (a rank with no particles, a rank with one,
cells beside an empty rank) are in
``tests/parallel/test_1403_swarm_proxy_empty_parallel.py``.
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.cell_polynomial_projection import CellPolynomialProjector

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

EMPTY = -2.5          # not zero, so it cannot be mistaken for an unset proxy


def field(xy):
    """Linear in x and y: a degree-1 cell fit reproduces it to rounding."""
    return 1.0 + 2.0 * xy[:, 0] + 3.0 * xy[:, 1]


# Interior points of the reference triangle, in PETSc's [-1, 1] frame shifted by
# one: six per cell, more than the five a degree-1 fit needs to count as dense.
_REF = np.array([[0.3, 0.3], [0.8, 0.3], [0.3, 0.8], [0.55, 0.55], [0.9, 0.6], [0.6, 0.9]])


def band_points(mesh, in_band):
    """Six interior points in every local cell whose centroid ``in_band`` selects."""
    from underworld3.utilities.cell_polynomial_projection import cell_affine_maps

    v0, invJ, _ = cell_affine_maps(mesh.dm)
    if v0.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    J = np.linalg.inv(invJ)
    centroids = v0 + np.einsum("cij,j->ci", J, np.full(2, 2.0 / 3.0))
    pick = np.flatnonzero(in_band(centroids))
    pts = (v0[pick][:, None, :] + np.einsum("cij,pj->cpi", J[pick], _REF)).reshape(-1, 2)
    return pts, centroids


def sparse_swarm(mesh, points, **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1, **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    coords = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    var.array[:, 0, 0] = field(coords)
    return swarm, var


def proxy_by_cell(var):
    """The refreshed proxy, one row per local cell: (centroid, mean of its dofs)."""
    uw.function.global_evaluate(var.sym[0], np.array([[0.5, 0.5]]))   # agreed refresh
    proxy = var._meshVar
    P = CellPolynomialProjector(proxy)
    U = np.asarray(proxy.data).reshape(P.ncells, P.Nb)
    return P.centroids, U.mean(axis=1)


def diagonal_band(c, half_width=0.12):
    return np.abs(c[:, 1] - c[:, 0]) < half_width


@pytest.fixture
def mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 16, regular=False)


def test_a_sparse_band_reads_the_stated_value_away_from_its_particles(mesh):
    points, _ = band_points(mesh, diagonal_band)
    swarm, var = sparse_swarm(mesh, points, proxy_empty=EMPTY)
    centroids, values = proxy_by_cell(var)
    band = diagonal_band(centroids)
    assert band.any() and (~band).any()
    # the band's cells reproduce the linear field (the mean of a P1 cell's dofs is its centroid value)
    assert np.allclose(values[band], field(centroids[band]), atol=1e-8), \
        np.abs(values[band] - field(centroids[band])).max()
    # every cell clear of the band reads the stated value, not a fit to far particles
    assert np.all(values[~band] == EMPTY), np.unique(values[~band])[:5]


def test_one_particle_alone_gives_its_cell_its_value(mesh):
    target = np.array([[0.37, 0.61]])
    swarm, var = sparse_swarm(mesh, target, proxy_empty=0.0)
    var.array[:, 0, 0] = 7.0
    centroids, values = proxy_by_cell(var)
    nonzero = np.flatnonzero(values != 0.0)
    assert len(nonzero) == 1, len(nonzero)
    assert values[nonzero[0]] == pytest.approx(7.0, abs=1e-9)


def test_proxy_empty_needs_the_cells_proxy(mesh):
    swarm = uw.swarm.Swarm(mesh)
    with pytest.raises(ValueError, match="proxy_empty"):
        uw.swarm.SwarmVariable("d", swarm, 1, proxy_location="nodes", proxy_empty=0.0)


def _fresh_mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 16, regular=False)


def test_the_default_leaves_the_cells_proxy_unchanged(mesh):
    """proxy_empty=None is the fit without it, bit for bit, including the empty cells.
    Each swarm gets its own mesh: two cells proxies on one mesh are not compared here."""
    points, _ = band_points(mesh, diagonal_band)
    _, plain = sparse_swarm(mesh, points)
    _, explicit = sparse_swarm(_fresh_mesh(), points, proxy_empty=None)
    _, a = proxy_by_cell(plain)
    _, b = proxy_by_cell(explicit)
    assert np.array_equal(a, b)
    # and without proxy_empty an empty cell is NOT set to a stated value: it carries a patch fit
    centroids, values = proxy_by_cell(plain)
    assert not np.all(values[~diagonal_band(centroids)] == EMPTY)
