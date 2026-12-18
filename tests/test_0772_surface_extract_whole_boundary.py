"""``Mesh.extract_surface`` keeps every face of the boundary.

gmsh classifies the nodes on a seam (the meridian where its sphere
parametrisation closes, the point where a circle does) to the seam's curve or
point, not to the surface, so the boundary label of a ``SphericalShell`` or an
``Annulus`` misses them. ``DMPlexCreateSubmesh`` keeps a face only when all of
its vertices are labelled, and the extracted sphere had a hole one cell wide
from pole to pole; a box's top lost the cells on its rim. Baselines: one surface
cell per labelled face, and the Euler characteristic (2 for a sphere, 0 for a
circle, 1 for a box's top).

The surface's own ``All_Boundaries`` is its rim: the top of a box has one, a
sphere none, and it stays so when the parent is remeshed in place. A surface's
``return_coords_to_bounds`` takes a point to the nearest point of its cells.
"""

import numpy as np
import pytest
from petsc4py import PETSc

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _owned(dm, points):
    """The points of ``points`` this rank owns (not leaves of the point SF)."""
    if uw.mpi.size == 1:
        return np.asarray(points)
    _, leaves, remote = dm.getPointSF().getGraph()
    leaves = np.arange(len(remote)) if leaves is None else np.asarray(leaves)
    return np.setdiff1d(points, leaves)


def _global_count(dm, start, end):
    return uw.mpi.comm.allreduce(_owned(dm, np.arange(start, end)).size)


@pytest.mark.parametrize("builder, boundary, euler", [
    (lambda: uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25), "Upper", 2),
    (lambda: uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2), "Upper", 0),
    (lambda: uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(2.0, 1.0, 0.5),
                                               cellSize=0.2), "Top", 1),
    (lambda: uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0),
                                               cellSize=0.1), "Top", 1),
], ids=["shell", "annulus", "box_3d", "box_2d"])
def test_every_face_of_the_boundary_becomes_a_cell(builder, boundary, euler):
    mesh = builder()
    dm = mesh.dm
    f_start, f_end = dm.getHeightStratum(1)
    label = dm.getLabel(boundary)
    value = mesh.boundaries[boundary].value
    stratum = np.asarray(label.getStratumIS(value).getIndices()) if label.getStratumSize(value) else np.empty(0, int)
    faces = uw.mpi.comm.allreduce(_owned(dm, stratum[(stratum >= f_start) & (stratum < f_end)]).size)

    surface = mesh.extract_surface(boundary)
    sdm = surface.dm
    assert _global_count(sdm, *sdm.getHeightStratum(0)) == faces
    characteristic = sum((-1) ** d * _global_count(sdm, *sdm.getDepthStratum(d)) for d in range(surface.dim + 1))
    assert characteristic == euler


def test_the_parent_label_is_left_as_it_was():
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25)
    label = mesh.dm.getLabel("Upper")
    value = mesh.boundaries.Upper.value
    before = np.asarray(label.getStratumIS(value).getIndices()).copy()
    labels = mesh.dm.getNumLabels()
    mesh.extract_surface("Upper")
    assert np.array_equal(np.asarray(label.getStratumIS(value).getIndices()), before)
    assert mesh.dm.getNumLabels() == labels


def _marked(dm, name, value=1001):
    """Coordinates of the vertices, and the midpoints, of this rank's faces in label ``name``."""
    cdim = dm.getCoordinateDim()
    v_start, v_end = dm.getDepthStratum(0)
    coords = dm.getCoordinatesLocal().array.reshape(-1, cdim)
    label = dm.getLabel(name)
    vertices, midpoints = [np.empty((0, cdim))], [np.empty((0, cdim))]
    for face in range(*dm.getHeightStratum(1)):
        if label.getValue(face) == value:
            closure = dm.getTransitiveClosure(face)[0]
            corners = coords[closure[(closure >= v_start) & (closure < v_end)] - v_start]
            vertices.append(corners)
            midpoints.append(corners.mean(axis=0, keepdims=True))
    gather = lambda rows: np.concatenate(uw.mpi.comm.allgather(np.concatenate(rows)))
    return gather(vertices), gather(midpoints), coords


def _longest_edge(dm):
    """The number of vertices of a cell, and the longest edge of any cell on any rank."""
    cdim = dm.getCoordinateDim()
    v_start, v_end = dm.getDepthStratum(0)
    coords = dm.getCoordinatesLocal().array.reshape(-1, cdim)
    k, longest = 0, 0.0
    for cell in range(*dm.getHeightStratum(0)):
        closure = dm.getTransitiveClosure(cell)[0]
        corners = coords[closure[(closure >= v_start) & (closure < v_end)] - v_start]
        k = len(corners)
        longest = max(longest, float(np.max(np.linalg.norm(corners[:, None] - corners[None], axis=2))))
    return max(uw.mpi.comm.allgather(k)), max(uw.mpi.comm.allgather(longest))


def _on_rim(points):
    x, y = points[:, 0], points[:, 1]
    return np.isclose(x, 0.0) | np.isclose(x, 2.0) | np.isclose(y, 0.0) | np.isclose(y, 1.0)


@pytest.mark.parametrize("builder, boundary", [
    (lambda: uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(2.0, 1.0, 0.5),
                                               cellSize=0.2), "Top"),
    (lambda: uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25), "Upper"),
], ids=["box", "shell"])
def test_the_rim_of_the_surface_is_its_all_boundaries(builder, boundary):
    surface = builder().extract_surface(boundary)
    vertices, midpoints, coords = _marked(surface.dm, "All_Boundaries")
    if boundary == "Upper":
        assert len(midpoints) == 0
        return
    # every marked face lies on the rim, and every rim vertex is in one
    assert len(midpoints) > 0 and _on_rim(midpoints).all()
    rim = np.concatenate(uw.mpi.comm.allgather(coords[_on_rim(coords)]))
    rows = lambda points: np.unique(np.round(points, 9), axis=0)
    assert np.array_equal(rows(vertices), rows(rim))


@pytest.mark.parametrize("builder, boundary, points, expected", [
    (lambda: uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(2.0, 1.0, 0.5),
                                               cellSize=0.2), "Top",
     [[1.0, 0.5, 0.7], [2.3, 0.5, 0.5], [-0.2, 1.4, 0.6]], [[1.0, 0.5, 0.5], [2.0, 0.5, 0.5], [0.0, 1.0, 0.5]]),
    (lambda: uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0),
                                               cellSize=0.1), "Top",
     [[1.0, 1.3], [2.4, 1.0], [-0.3, 0.8]], [[1.0, 1.0], [2.0, 1.0], [0.0, 1.0]]),
    (lambda: uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25), "Upper",
     [[0.0, 0.0, 1.2], [0.6, 0.6, 0.6], [0.1, -0.2, 0.3]], None),
    (lambda: uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2), "Upper",
     [[0.0, 1.3], [0.5, 0.5], [-0.2, 0.1]], None),
], ids=["box_3d", "box_2d", "shell", "annulus"])
def test_a_point_returns_to_the_nearest_point_of_the_surface(builder, boundary, points, expected):
    surface = builder().extract_surface(boundary)
    on = np.asarray(surface.X.coords, dtype=float)
    assert np.array_equal(surface.return_coords_to_bounds(on.copy()), on)

    points = np.asarray(points, dtype=float)
    back = np.asarray(surface.return_coords_to_bounds(points.copy()))
    if expected is not None:
        assert np.allclose(back, expected, atol=1.0e-12)
    else:
        # on a cell of k vertices on the unit circle or sphere, with edges at most L:
        # 1 - L^2 (1 - 1/k) / 2 <= r^2 <= 1
        k, longest = _longest_edge(surface.dm)
        r = np.linalg.norm(back, axis=1)
        assert np.all(r <= 1.0 + 1.0e-12)
        assert np.all(r >= np.sqrt(1.0 - 0.5 * longest ** 2 * (1.0 - 1.0 / k)) - 1.0e-12)
        # nearest: no vertex of the surface is nearer than the point it went to
        gap = np.linalg.norm(points - back, axis=1)
        vertices = np.concatenate(uw.mpi.comm.allgather(on))
        nearest_vertex = np.min(np.linalg.norm(points[:, None] - vertices[None], axis=2), axis=1)
        assert np.all(gap <= nearest_vertex + 1.0e-12)
    # once on the surface, a point stays where it is, and every rank gives the same answer
    assert np.array_equal(surface.return_coords_to_bounds(back.copy()), back)
    assert all(np.array_equal(b, back) for b in uw.mpi.comm.allgather(back))


@pytest.mark.skipif(uw.mpi.size > 1 or not PETSc.Sys.hasExternalPackage("mmg"),
                    reason="mesh.remesh() of a 2-D mesh needs a PETSc built with mmg, in serial")
def test_the_rim_is_still_the_rim_after_the_parent_is_remeshed():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 16.0)
    top = mesh.extract_surface("Top")
    metric = uw.discretisation.MeshVariable("H", mesh, 1, degree=1)
    metric.array[:, 0, 0] = np.where(metric.coords[:, 0] > 0.5, 1.0 / 0.03 ** 2, 1.0 / 0.1 ** 2)
    cells = top.dm.getHeightStratum(0)
    mesh.remesh(metric)

    assert top.dm.getHeightStratum(0) != cells
    label = top.dm.getLabel("All_Boundaries")
    assert not any(label.getValue(c) != -1 for c in range(*top.dm.getHeightStratum(0)))
    vertices, _, _ = _marked(top.dm, "All_Boundaries")
    assert np.allclose(np.sort(vertices[:, 0]), [0.0, 1.0]) and np.allclose(vertices[:, 1], 1.0)
