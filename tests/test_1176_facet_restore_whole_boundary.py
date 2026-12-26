"""The facet restore on one rank (#1176).

The restore takes the nearest point on the mesh's boundary facets. To keep that
affordable once the facets are those of the whole mesh, the search is bounded: only
facets whose centroid is within the nearest centroid's distance plus the largest
facet radius are tested. That bound is exact, so the nearest point it gives is the
one the search over every facet gives, bit for bit and with the same facet on a
tie. Checked here on a 2-D and a 3-D boundary against the search over every facet.

And the fixture from #1176 on one rank: an annulus moved by deform, walls at 0.45
and 0.90. A point inside is returned unchanged; a point beyond the outer wall lands
on it.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.discretisation.discretisation_mesh import (
    _facets_that_can_hold_the_nearest_point)
from underworld3.meshing.smoothing.graph import _nearest_on_facets_2d, _nearest_on_facets_3d

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.mark.parametrize("dim", [2, 3])
def test_the_bounded_search_finds_the_nearest_point_the_full_search_finds(dim):
    if dim == 2:
        mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.05)
        nearest_on = _nearest_on_facets_2d
    else:
        mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25)
        nearest_on = _nearest_on_facets_3d
    mesh.deform(0.9 * np.asarray(mesh.X.coords, dtype=float))
    fpts, _ = mesh._boundary_facet_geometry()
    rng = np.random.default_rng(1176)
    pts = rng.uniform(-1.1, 1.1, (2000, dim))
    # points on the facets themselves, where ties between facets are likeliest
    vertices = fpts.reshape(-1, dim)
    pts = np.vstack([pts, vertices[rng.choice(len(vertices), 200, replace=False)]])

    centroids = np.ascontiguousarray(fpts.mean(axis=1))
    tree = uw.kdtree.KDTree(centroids)
    bounded = np.array([nearest_on(p[None], fpts[c])[0] for p, c in zip(
        pts, _facets_that_can_hold_the_nearest_point(pts, fpts, centroids, tree))])
    full = nearest_on(pts, fpts)

    assert np.array_equal(bounded, full)


def test_inside_points_stay_and_outside_points_reach_the_wall():
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.1)
    mesh.deform(0.9 * np.asarray(mesh.X.coords, dtype=float))
    assert mesh.return_coords_to_bounds == mesh._facet_return_coords_to_bounds
    theta = 0.1 + 2.0 * np.pi * np.arange(32) / 32
    ring = np.column_stack([np.cos(theta), np.sin(theta)])
    inside = np.vstack([0.47 * ring, 0.75 * ring, 0.88 * ring])

    restored_inside = np.asarray(mesh.return_coords_to_bounds(inside.copy()))
    restored_beyond = np.asarray(mesh.return_coords_to_bounds(0.95 * ring))

    assert np.array_equal(restored_inside, inside)
    # within the largest chord's sagitta of the 0.90 circle (cell size 0.09 there)
    sagitta = 0.9 - np.sqrt(0.9 ** 2 - 0.09 ** 2)
    r = np.linalg.norm(restored_beyond, axis=1)
    assert np.all(r <= 0.9) and np.all(r >= 0.9 - 2.0 * sagitta)


def _moved_walls_with_the_same_coordinate_sum(mesh):
    """New coordinates that move the top and bottom walls but keep the sum of this
    rank's coordinates bit for bit: y stretched 1.2x about 0.5 (walls to -0.1 and
    1.1) and x sheared by the opposite amount, so each node's x + y is unchanged up
    to round-off, which a nudge of the node nearest the centre then removes."""
    X = np.asarray(mesh.X.coords, dtype=float).copy()
    d = 0.2 * (X[:, 1] - 0.5)
    new = np.column_stack([X[:, 0] - d, X[:, 1] + d])
    k = np.argmin(np.abs(X[:, 0] - 0.5) + np.abs(X[:, 1] - 0.5))
    for _ in range(400):               # a round-off nudge, one ulp at a time
        gap = float(X.sum()) - float(new.sum())
        if gap == 0.0:
            break
        new[k, 1] = np.nextafter(new[k, 1], np.inf if gap > 0 else -np.inf)
    return new, float(new.sum()) == float(X.sum())


def test_a_move_by_the_internal_primitive_that_keeps_the_coordinate_sum_restores_to_the_new_wall():
    """The facet restore caches the boundary. The movers, the smoothing API, remesh
    and the old-frame trace-back move the mesh through ``_deform_mesh``, not
    ``deform``; the cache was keyed on the coordinates' shape and sum, so a move
    there that kept the sum left the old walls in it, and a point between the old
    and the new top wall was put back on the old one."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    mesh.deform(np.asarray(mesh.X.coords, dtype=float).copy())   # to the facet restore
    probe = np.array([[0.5, 1.15], [0.5, 1.05]])   # beyond the new top wall; between the two
    mesh.return_coords_to_bounds(probe.copy())     # the cache holds the old walls
    new, same_sum = _moved_walls_with_the_same_coordinate_sum(mesh)
    assert same_sum                                # the collision the old key could not see

    mesh._deform_mesh(new)
    restored = np.asarray(mesh.return_coords_to_bounds(probe.copy()))

    assert np.array_equal(restored[1], probe[1])   # inside the new domain: left alone
    # the restore puts a point this far inside the wall it reaches (1e-3 of the
    # smallest cell radius, read after the move)
    inset = 1.0e-3 * float(mesh.get_min_radius())
    assert abs(restored[0, 0] - 0.5) <= inset
    assert 1.1 - 2.0 * inset <= restored[0, 1] <= 1.1 - 0.5 * inset, restored[0]   # the new wall


def test_the_boundary_is_not_rebuilt_while_the_mesh_stays_where_it_is():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    mesh.deform(np.asarray(mesh.X.coords, dtype=float).copy())
    fpts, _ = mesh._boundary_facet_geometry()
    again, _ = mesh._boundary_facet_geometry()
    assert again is fpts
