"""A 2-D surface's normals follow its polyline (#1371).

pyvista defines no normals for line cells. A 2-D surface's vertex normals were
computed from its segments once, at ``discretize()``; ``deform_vertices`` then
called pyvista's ``compute_normals``, which leaves them as they were, so
``normals`` kept the undeformed directions. Normals feed rotated constraints
and fault frames, so stale ones are wrong values.

A straight trace from (0.2, 0.3) to (0.8, 0.7) has the unit normal
(-0.4, 0.6)/|.| = (-0.5547, 0.8321) (its tangent turned a quarter turn
anticlockwise). Displacing its vertices in y by -0.2, 0, +0.2 gives the
straight trace (0.2, 0.1)-(0.8, 0.9), whose normal is (-0.8, 0.6).

Also checked: ``compute_normals()`` and ``flip_normals()`` on a 2-D surface,
the agreement of ``normals`` and ``face_normals`` after a flip (as in 3-D,
where both are negated), and a flipped surface saved and read back.
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

TRACE = np.array([[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]])
BEFORE = np.array([-0.4, 0.6]) / np.hypot(0.4, 0.6)
AFTER = np.array([-0.8, 0.6])


def _surface():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    fault = uw.meshing.Surface("f1371", mesh, TRACE)
    fault.discretize()
    return fault


def _rotate(fault):
    shift = np.zeros((fault.n_vertices, 3))
    shift[:, 1] = np.linspace(-0.2, 0.2, fault.n_vertices)
    fault.deform_vertices(shift)


def _all_equal_to(vectors, expected):
    vectors = np.asarray(vectors)
    return np.allclose(vectors[:, :2], expected, rtol=0, atol=1e-12) and \
        np.allclose(vectors[:, 2], 0.0, atol=1e-12)


def test_normals_follow_deform_vertices():
    fault = _surface()
    assert _all_equal_to(fault.normals, BEFORE)
    _rotate(fault)
    assert _all_equal_to(fault.normals, AFTER)
    assert _all_equal_to(fault.face_normals, AFTER)


def test_compute_normals_keeps_the_2d_normals():
    fault = _surface()
    _rotate(fault)
    fault.compute_normals()
    assert _all_equal_to(fault.normals, AFTER)


def test_a_flip_negates_both_normals_and_survives_a_deformation():
    fault = _surface()
    fault.flip_normals()
    assert _all_equal_to(fault.normals, -BEFORE)
    assert _all_equal_to(fault.face_normals, -BEFORE)
    _rotate(fault)
    assert _all_equal_to(fault.normals, -AFTER)
    assert _all_equal_to(fault.face_normals, -AFTER)


def test_a_flipped_surface_saved_and_read_back(tmp_path):
    fault = _surface()
    fault.flip_normals()
    _rotate(fault)
    fault.save(str(tmp_path / "f1371.vtk"))
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "f1371.vtk"), fault.mesh)
    assert _all_equal_to(loaded.normals, -AFTER)
    assert _all_equal_to(loaded.face_normals, -AFTER)


def test_a_polyline_of_two_lines_read_from_vtk(tmp_path):
    """Two separate line cells, not one ordered line: each vertex takes its own
    segment's normal, and a deformation moves them."""
    import pyvista as pv

    points = np.array([[0.1, 0.2, 0.0], [0.4, 0.2, 0.0],     # along +x: normal +y
                       [0.6, 0.3, 0.0], [0.6, 0.8, 0.0]])    # along +y: normal -x
    pv.PolyData(points, lines=np.array([2, 0, 1, 2, 2, 3])).save(str(tmp_path / "two.vtk"))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    two = uw.meshing.Surface.from_vtk(str(tmp_path / "two.vtk"), mesh)
    expected = np.array([[0.0, 1.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(np.asarray(two.normals)[:, :2], expected, rtol=0, atol=1e-12)
    shift = np.zeros((4, 3))
    shift[1, 1] = 0.3          # the first line now runs along (0.3, 0.3)
    two.deform_vertices(shift)
    expected[:2] = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    assert np.allclose(np.asarray(two.normals)[:, :2], expected, rtol=0, atol=1e-12)
