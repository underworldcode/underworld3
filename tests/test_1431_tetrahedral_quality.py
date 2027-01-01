"""Quality control for the finest tetrahedral mesh, independent of transfer."""

import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw
from underworld3.cython.petsc_discretisation import (
    petsc_dm_find_labeled_points_local as vertices,
)

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

_BOX = dict(minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.25)
_PATCH = np.array(
    [[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.75, 0.75, 0.5], [0.25, 0.75, 0.5]]
)
_CASES = [
    ("UnstructuredSimplexBox", _BOX, ()),
    ("BoxInternalBoundary", dict(simplex=True, cellSize=0.25), ("Internal",)),
    (
        "BoxInternalPatch",
        dict(cellSize=0.25, patch_points=_PATCH, patch_name="Sheet"),
        ("Sheet",),
    ),
    (
        "RegionalGeographicBox",
        dict(numElements=(3, 3, 3)),
        ("Surface", "Bottom", "West", "East", "South", "North"),
    ),
    ("SegmentofSphere", dict(cellSize=0.25, centroid=(0.0, 0.0, 0.3)), ()),
    ("CubedSphere", dict(simplex=True, numElements=4), ()),
    ("SegmentedSphericalShell", dict(cellSize=0.35, numSegments=4), ("Slices",)),
    (
        "SegmentedSphericalBall",
        dict(cellSize=0.35, numSegments=4),
        ("Slices", "Centre", "PoleAxisN", "PoleAxisS"),
    ),
    (
        "RegionalSphericalBox",
        dict(simplex=True, numElementsLon=6, numElementsLat=6, numElementsDepth=6),
        ("North", "South", "East", "West"),
    ),
]


@pytest.mark.parametrize("in_memory", [True, False])
@pytest.mark.parametrize("name,options,labels", _CASES)
def test_refined_tetrahedra(name, options, labels, in_memory, monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality

    original = quality._smooth
    snapshots = []

    def record(dm, x, cells, *args):
        snapshots.append(
            (dm.getCoordinatesLocal().array.reshape(-1, 3).copy(), cells.copy())
        )
        return original(dm, x, cells, *args)

    monkeypatch.setattr(quality, "_smooth", record)
    mesh = getattr(uw.meshing, name)(
        **options, refinement=1, in_memory=in_memory, smooth_refinement=True
    )
    dm = mesh.dm
    comm = uw.mpi.comm
    assert len(mesh.multigrid_levels) == 2
    if comm.allreduce(bool(mesh._refinement_left_off_surface), op=MPI.LOR):
        assert not snapshots
        return
    [(before, cells)] = snapshots
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    np.testing.assert_array_equal(quality._owned_cells(dm), cells)
    q = quality._signed_quality(coords[cells])
    minimum = comm.allreduce(q.min(initial=np.inf), op=MPI.MIN)
    assert minimum > 0.2
    for label in labels:
        ids = vertices(dm, label)
        assert comm.allreduce(len(ids)) > 0
        if name in ("RegionalGeographicBox", "RegionalSphericalBox") or label == "Slices":
            _check_facet_planes(dm, label, before, coords)
        else:
            np.testing.assert_allclose(coords[ids], before[ids], atol=1.0e-12)
    if name in ("UnstructuredSimplexBox", "BoxInternalBoundary", "BoxInternalPatch"):
        faces = np.isclose(before, 0) | np.isclose(before, 1)
        np.testing.assert_allclose(coords[faces], before[faces], atol=1.0e-12)
    elif name != "RegionalGeographicBox":
        centre = options.get("centroid", (0.0, 0.0, 0.0))
        for label in ("Upper", "Lower"):
            if dm.hasLabel(label):
                ids = vertices(dm, label)
                np.testing.assert_allclose(
                    np.linalg.norm(coords[ids] - centre, axis=1),
                    np.linalg.norm(before[ids] - centre, axis=1),
                    rtol=0,
                    atol=1.0e-12,
                )


def test_box_repair_only(monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality

    def unexpected(*args):
        pytest.fail("Unexpected smoothing")

    monkeypatch.setattr(quality, "_smooth", unexpected)
    for levels in (None, 1):
        mesh = uw.meshing.UnstructuredSimplexBox(
            **_BOX,
            in_memory=True,
            refinement=levels,
            smooth_refinement=False,
            min_scaled_jacobian=0.25,
        )
        dm = mesh.dm
        q = quality._signed_quality(
            dm.getCoordinatesLocal().array.reshape(-1, 3)[quality._owned_cells(dm)]
        )
        assert uw.mpi.comm.allreduce(q.min(initial=np.inf), op=MPI.MIN) > 0.25


def test_invalid_options():
    for value in [0, -0.1, 1, np.nan]:
        with pytest.raises(ValueError, match="min_scaled_jacobian"):
            uw.meshing.UnstructuredSimplexBox(**_BOX, min_scaled_jacobian=value)
    with pytest.raises(ValueError, match="tetrahed"):
        uw.meshing.UnstructuredSimplexBox(min_scaled_jacobian=0.2)
    with pytest.raises(ValueError, match="radial_grading"):
        uw.meshing.CubedSphere(refinement=1, radial_grading=True)


@pytest.mark.parametrize("name,options,labels", _CASES[4:])
def test_spherical_grading(name, options, labels, monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality

    snapshots = []
    smooth = quality._smooth

    def snapshot(dm, x, *args):
        snapshots.append(dm.getCoordinatesLocal().array.reshape(-1, 3).copy())
        return smooth(dm, x, *args)

    monkeypatch.setattr(quality, "_smooth", snapshot)
    original = quality._grade
    changes = []

    def record(points, radii):
        before = points.copy()
        original(points, radii)
        changes.append(np.count_nonzero(points != before))

    monkeypatch.setattr(quality, "_grade", record)
    mesh = getattr(uw.meshing, name)(
        **options, in_memory=True, radial_grading=True, refinement=1, smooth_refinement=True
    )
    comm = uw.mpi.comm
    if comm.allreduce(bool(mesh._refinement_left_off_surface), op=MPI.LOR):
        assert not changes
        return
    assert comm.allreduce(sum(changes)) > 0
    dm = mesh.dm
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    q = quality._signed_quality(coords[quality._owned_cells(dm)])
    assert comm.allreduce(q.min(initial=np.inf), op=MPI.MIN) > 0.2
    if "Slices" in labels:
        _check_facet_planes(dm, "Slices", snapshots[0], coords)
    for wall in ("Upper", "Lower"):
        if dm.hasLabel(wall):
            rows = vertices(dm, wall)
            centre = options.get("centroid", (0.0, 0.0, 0.0))
            np.testing.assert_allclose(
                np.linalg.norm(coords[rows] - centre, axis=1),
                np.linalg.norm(snapshots[0][rows] - centre, axis=1),
                rtol=0,
                atol=1.0e-12,
            )
    if name == "SegmentofSphere":
        offset = coords - options["centroid"]
        for wall, normal in (
            ("East", (1, 0, -1)),
            ("West", (1, 0, 1)),
            ("North", (0, 1, -1)),
            ("South", (0, 1, 1)),
        ):
            np.testing.assert_allclose(
                offset[vertices(dm, wall)] @ normal, 0.0, atol=1.0e-10
            )


def test_direct_and_disabled_quality(monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality

    calls = []
    original = quality._smooth

    def record(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(quality, "_smooth", record)
    uw.meshing.UnstructuredSimplexBox(**_BOX, in_memory=True)
    uw.meshing.UnstructuredSimplexBox(
        **_BOX, in_memory=True, refinement=1
    )
    uw.meshing.BoxInternalBoundary(simplex=False, in_memory=True, refinement=1)
    assert not calls
    uw.meshing.UnstructuredSimplexBox(**_BOX, in_memory=True, min_scaled_jacobian=0.2)
    assert not calls
    uw.meshing.UnstructuredSimplexBox(**_BOX, in_memory=True, refinement=1, smooth_refinement=True)
    assert calls == [True]


def _check_facet_planes(dm, label, before, after):
    """All three vertices must remain in the original plane, without a flip."""
    start, end = dm.getHeightStratum(1)
    lo, hi = dm.getDepthStratum(0)
    count = 0
    for face in range(start, end):
        if dm.getLabelValue(label, face) < 0:
            continue
        points = dm.getTransitiveClosure(face)[0]
        ids = points[(lo <= points) & (points < hi)] - lo
        a, b, c = before[ids]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        np.testing.assert_allclose((after[ids] - a) @ normal, 0.0, atol=1.0e-9)
        u, v, w = after[ids]
        assert np.dot(np.cross(v - u, w - u), normal) > 0
        count += 1
    assert uw.mpi.comm.allreduce(count) > 0


def test_reject_drift_and_reversed_faces():
    from underworld3.meshing._tetrahedral_quality import _preserves_facets

    tri = np.array([[0, 1, 2]])
    before = np.eye(3)
    assert _preserves_facets(tri, before, before)
    assert not _preserves_facets(tri, before, before[::-1])
    assert not _preserves_facets(tri, before, before + 0.001)


def test_signed_quality_all_corner_orders():
    """The longest corner product of a right tetrahedron is at the longest axis."""
    from itertools import permutations
    from underworld3.meshing._tetrahedral_quality import _signed_quality

    vertices = np.vstack((np.zeros(3), np.diag([1.0, 2.0, 3.0])))
    cells = vertices[np.array(list(permutations(range(4))))]
    signs = np.sign(np.linalg.det(cells[:, 1:] - cells[:, :1]))
    expected = np.sqrt(2) * 6 / (3 * np.sqrt(10) * np.sqrt(13))
    np.testing.assert_allclose(_signed_quality(cells), signs * expected, rtol=1e-14)


def test_repair_thin_tetrahedron_next_to_stretched_neighbour():
    """A correction for the long cell must leave room for the thin cell."""
    from petsc4py import PETSc
    from underworld3.meshing import _tetrahedral_quality as quality

    # Two oppositely oriented faces share the triangle in the xy plane.
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=PETSc.IntType)
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.4, 0.4, 0.003],
            [3.05, 3.08, -0.564],
        ]
    )
    dm = PETSc.DMPlex().createFromCellList(
        3, cells[:, [1, 0, 2, 3]].copy(), x, comm=PETSc.COMM_SELF
    )
    try:
        fixed = np.array([False, False, False, True, False])
        anchor = x[fixed].copy()
        q, shortest = quality._quality(MPI.COMM_SELF, x, cells)
        assert np.all(q > 0)
        quality._repair(dm, x, cells, np.zeros(len(x)), fixed, q, shortest, [])
        np.testing.assert_array_equal(x[fixed], anchor)
        assert quality._signed_quality(x[cells]).min() > 0.2
    finally:
        dm.destroy()
