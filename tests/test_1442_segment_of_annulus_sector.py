"""SegmentofAnnulus builds a sector of a disc when radiusInner is 0 (#1442).

The sector is centred on the y axis and spans 90 - angleExtent/2 to
90 + angleExtent/2 degrees, with its centre vertex in the ``Centre`` label.
It replaces QuarterAnnulus, whose region with an inner radius was skewed.
The baselines are closed-form: the corner angles, the outer radius, and the
area of the sector, which the straight-edged mesh approaches from below
(each chord of angle d cuts off r^2 (d - sin d) / 2).
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.cython.petsc_discretisation import petsc_dm_find_labeled_points_local

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

RO = 1.0
CELL = 0.1


def vertex_coords(mesh):
    return mesh.dm.getCoordinatesLocal().array.reshape(-1, 2)


def sector_area(extent_degrees):
    return 0.5 * RO**2 * np.radians(extent_degrees)


def check_sector(mesh, extent):
    xy = vertex_coords(mesh)
    r = np.hypot(xy[:, 0], xy[:, 1])
    theta = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))[r > 1.0e-12 * RO]
    assert theta.min() == pytest.approx(90.0 - extent / 2, abs=1.0e-9)
    assert theta.max() == pytest.approx(90.0 + extent / 2, abs=1.0e-9)
    assert r.max() == pytest.approx(RO, rel=1.0e-12)

    upper = petsc_dm_find_labeled_points_local(mesh.dm, "Upper")
    assert len(upper) > 0
    np.testing.assert_allclose(r[upper], RO, rtol=1.0e-12)

    # chords of about one cell (angle CELL / RO) lose less than 1e-3 of the area;
    # the integral needs a variable on the mesh
    uw.discretisation.MeshVariable("area_probe", mesh, 1, degree=1)
    area = uw.maths.Integral(mesh, 1.0).evaluate()
    exact = sector_area(extent)
    assert area < exact
    assert area > exact * (1.0 - (CELL / RO) ** 2 / 6.0)


@pytest.mark.parametrize("extent", [60.0, 90.0, 150.0])
def test_a_sector_from_the_centre_covers_its_angle(extent):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=0.0,
                                       angleExtent=extent, cellSize=CELL)
    check_sector(mesh, extent)


def test_the_sector_marks_its_centre_vertex():
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=0.0,
                                       angleExtent=90.0, cellSize=CELL)
    dm = mesh.dm
    assert dm.hasLabel("Centre")
    points = dm.getLabel("Centre").getStratumIS(mesh.boundaries.Centre.value)
    points = [] if points is None else points.getIndices()
    v0, v1 = dm.getDepthStratum(0)
    vertices = [p for p in points if v0 <= p < v1]
    assert len(vertices) == 1
    assert np.allclose(vertex_coords(mesh)[vertices[0] - v0], 0.0, atol=1.0e-12)
    assert len(petsc_dm_find_labeled_points_local(dm, "Lower")) == 0


def test_a_refined_sector_keeps_its_arc_on_the_circle():
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=0.0,
                                       angleExtent=90.0, cellSize=2 * CELL,
                                       refinement=1)
    assert len(mesh.dm_hierarchy) == 2
    check_sector(mesh, 90.0)


@pytest.mark.parametrize("extent", [180.0, 0.0])
def test_a_sector_angle_outside_zero_to_180_is_refused(extent):
    with pytest.raises(ValueError, match="angleExtent"):
        uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=0.0,
                                    angleExtent=extent, cellSize=CELL)


def test_a_negative_inner_radius_is_refused():
    with pytest.raises(ValueError, match="radiusInner"):
        uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=-0.1,
                                    angleExtent=90.0, cellSize=CELL)


@pytest.mark.parametrize("inner", [0.0, 0.5])
def test_right_is_the_edge_at_the_smaller_angle(inner):
    """QuarterAnnulus called the smaller-angle edge Left: the names are swapped."""
    extent = 90.0
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=inner,
                                       angleExtent=extent, cellSize=CELL)
    xy = vertex_coords(mesh)
    r = np.hypot(xy[:, 0], xy[:, 1])
    theta = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    for name, angle in (("Right", 90.0 - extent / 2), ("Left", 90.0 + extent / 2)):
        edge = np.asarray(petsc_dm_find_labeled_points_local(mesh.dm, name))
        edge = edge[r[edge] > 1.0e-12 * RO]          # the centre vertex has no angle
        assert len(edge) > 2
        np.testing.assert_allclose(theta[edge], angle, atol=1.0e-9)


@pytest.mark.parametrize("inner,angle", [(0.547, 45), (0.5, 0), (0.0, 45)])
def test_quarter_annulus_refuses_and_names_its_replacement(inner, angle):
    """QuarterAnnulus is retired: with an inner radius its region was skewed. It
    refuses, gives the equivalent SegmentofAnnulus call with the caller's radii and
    cell size, and warns that Left and Right are swapped between the two."""
    with pytest.raises(RuntimeError) as refused:
        uw.meshing.QuarterAnnulus(radiusOuter=2.0, radiusInner=inner, angle=angle,
                                  cellSize=0.25)
    message = str(refused.value)
    assert (f"SegmentofAnnulus(radiusOuter=2.0, radiusInner={inner}, angleExtent=90, "
            f"cellSize=0.25)") in message
    assert "45 to 135 degrees" in message
    assert "Left and Right are swapped" in message
    assert "#1442" in message
