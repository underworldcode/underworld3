"""SegmentofAnnulus replaces QuarterAnnulus, and builds a sector of a disc
when radiusInner is 0 (#1442).

The segment is centred on the y axis and spans 90 - angleExtent/2 to
90 + angleExtent/2 degrees; a sector has its centre vertex in the ``Centre``
label. QuarterAnnulus's region with an inner radius was skewed: its corners
also spanned 45 to 135 degrees, but its inner arc covered only 45 to 90 and
its outer arc 90 to 135, half the area. The baselines are closed-form: the
corner angles, the radii of the arcs, the angle of every node on a radial edge,
and the area, which the straight-edged mesh misses by at most a chord's
segment per arc edge (a chord of angle d cuts off r^2 (d - sin d) / 2, about
r^2 d^3 / 12: summed over an arc of angle theta with chords of length h, about
theta h^2 / 12, lost on the outer arc and gained on the inner one).

The checks reduce over ranks, so the file is safe under mpirun.
"""
import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw
from underworld3.cython.petsc_discretisation import petsc_dm_find_labeled_points_local

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

RO = 1.0
CELL = 0.1


def global_min(values):
    return uw.mpi.comm.allreduce(float(np.min(values, initial=np.inf)), op=MPI.MIN)


def global_max(values):
    return uw.mpi.comm.allreduce(float(np.max(values, initial=-np.inf)), op=MPI.MAX)


def global_count(points):
    return uw.mpi.comm.allreduce(len(points))


def polar(mesh):
    """Radius and angle (degrees) of this rank's vertices, ghosts included."""
    xy = mesh.dm.getCoordinatesLocal().array.reshape(-1, 2)
    return np.hypot(xy[:, 0], xy[:, 1]), np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))


def labelled(mesh, name):
    return np.asarray(petsc_dm_find_labeled_points_local(mesh.dm, name), dtype=int)


def check_segment(mesh, inner, extent):
    r, theta = polar(mesh)
    off_centre = r > 1.0e-12 * RO                     # the centre vertex has no angle
    assert global_min(theta[off_centre]) == pytest.approx(90.0 - extent / 2, abs=1.0e-9)
    assert global_max(theta[off_centre]) == pytest.approx(90.0 + extent / 2, abs=1.0e-9)
    assert global_max(r) == pytest.approx(RO, rel=1.0e-12)

    for name, radius in (("Upper", RO), ("Lower", inner)):
        arc = labelled(mesh, name)
        if radius == 0.0:
            assert global_count(arc) == 0
            continue
        assert global_count(arc) > 0
        np.testing.assert_allclose(r[arc], radius, rtol=1.0e-12)

    # the integral needs a variable on the mesh
    uw.discretisation.MeshVariable("area_probe", mesh, 1, degree=1)
    area = uw.maths.Integral(mesh, 1.0).evaluate()
    angle = np.radians(extent)
    exact = 0.5 * (RO**2 - inner**2) * angle
    chord_segments = angle * CELL**2 / 12.0
    assert area > exact - chord_segments
    if inner == 0.0:
        assert area < exact
    else:
        assert area < exact + chord_segments


@pytest.mark.parametrize("inner", [0.0, 0.5])
@pytest.mark.parametrize("extent", [60.0, 90.0, 150.0])
def test_a_segment_covers_its_angle_and_area(inner, extent):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=inner,
                                       angleExtent=extent, cellSize=CELL)
    check_segment(mesh, inner, extent)


@pytest.mark.parametrize("inner", [0.0, 0.5])
def test_a_refined_segment_keeps_its_arcs_on_the_circles(inner):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=inner,
                                       angleExtent=90.0, cellSize=2 * CELL,
                                       refinement=1)
    assert len(mesh.dm_hierarchy) == 2
    check_segment(mesh, inner, 90.0)


def test_the_sector_marks_its_centre_vertex():
    """One vertex, at the origin. Under mpirun the vertex is on every rank that
    shares it, so each rank holds at most one and at least one rank holds it."""
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=0.0,
                                       angleExtent=90.0, cellSize=CELL)
    dm = mesh.dm
    assert dm.hasLabel("Centre")
    label = dm.getLabel("Centre")
    value = mesh.boundaries.Centre.value
    # a rank without the vertex gets a null IS, not None, and reading it segfaults
    points = label.getStratumIS(value).getIndices() if label.getStratumSize(value) > 0 else []
    v0, v1 = dm.getDepthStratum(0)
    vertices = [p - v0 for p in points if v0 <= p < v1]
    assert len(vertices) <= 1
    assert global_count(vertices) >= 1
    xy = dm.getCoordinatesLocal().array.reshape(-1, 2)
    for v in vertices:
        assert np.allclose(xy[v], 0.0, atol=1.0e-12)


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
    """QuarterAnnulus called the smaller-angle edge Left: the names are swapped.
    Every node of each edge lies on its ray, which the skewed region's did not."""
    extent = 90.0
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=RO, radiusInner=inner,
                                       angleExtent=extent, cellSize=CELL)
    r, theta = polar(mesh)
    for name, angle in (("Right", 90.0 - extent / 2), ("Left", 90.0 + extent / 2)):
        edge = labelled(mesh, name)
        edge = edge[r[edge] > 1.0e-12 * RO]
        assert global_count(edge) > 2
        np.testing.assert_allclose(theta[edge], angle, atol=1.0e-9)


@pytest.mark.parametrize("inner,angle", [(0.547, 45), (0.5, 0), (0.0, 45)])
def test_quarter_annulus_refuses_and_names_its_replacement(inner, angle):
    """QuarterAnnulus is retired. It refuses, gives the equivalent SegmentofAnnulus
    call with the caller's radii and cell size, and warns that Left and Right are
    swapped between the two."""
    with pytest.raises(RuntimeError) as refused:
        uw.meshing.QuarterAnnulus(radiusOuter=2.0, radiusInner=inner, angle=angle,
                                  cellSize=0.25)
    message = str(refused.value)
    assert (f"SegmentofAnnulus(radiusOuter=2.0, radiusInner={inner}, angleExtent=90, "
            f"cellSize=0.25)") in message
    assert "45 to 135 degrees" in message
    assert "Left and Right are swapped" in message
    assert "#1442" in message


def test_the_replacement_call_can_be_pasted_when_given_quantities():
    with pytest.raises(RuntimeError) as refused:
        uw.meshing.QuarterAnnulus(radiusOuter=uw.quantity(6370, "km"),
                                  radiusInner=uw.quantity(3480, "km"),
                                  cellSize=uw.quantity(100, "km"))
    assert ('SegmentofAnnulus(radiusOuter=uw.quantity(6370, "kilometer"), '
            'radiusInner=uw.quantity(3480, "kilometer"), angleExtent=90, '
            'cellSize=uw.quantity(100, "kilometer"))') in str(refused.value)
