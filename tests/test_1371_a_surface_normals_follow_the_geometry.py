"""A surface's normals follow its geometry and keep a flip (#1371).

``deform_vertices`` moved a surface's points but left its normals at the
undeformed directions, in both dimensions:

- 2-D: pyvista defines no normals for line cells; the vertex normals were
  computed from the segments once, at ``discretize()``.
- 3-D: pyvista's ``compute_normals`` leaves an existing ``Normals`` array as
  it is, so recomputing after a deformation changed nothing.

Normals feed rotated constraints and fault frames, so stale ones are wrong
values.

Closed forms used:

- 2-D: the straight trace (0.2, 0.3)-(0.8, 0.7) has the unit normal
  (-0.4, 0.6)/|.| (its tangent turned a quarter turn anticlockwise).
  Displacing its vertices in y by -0.2, 0, +0.2 gives (0.2, 0.1)-(0.8, 0.9),
  whose normal is (-0.8, 0.6).
- 3-D: a flat sheet at z = 0.5 has the normal (0, 0, 1); displacing z by
  0.5 x tilts it to (-1, 0, 2)/sqrt(5). pyvista stores normals in single
  precision, hence 1e-6 there.

Also checked: a flip negates vertex and face normals together and holds
through a deformation, ``compute_normals()`` and a save and read back; the
saved file holds the current normals; a file's flip is read from all its
normals, not the first.
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

TRACE = np.array([[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]])
BEFORE = np.array([-0.4, 0.6]) / np.hypot(0.4, 0.6)
AFTER = np.array([-0.8, 0.6])

FLAT = np.array([0.0, 0.0, 1.0])
TILTED = np.array([-1.0, 0.0, 2.0]) / np.sqrt(5.0)


def _mesh_2d():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)


def _surface_2d():
    fault = uw.meshing.Surface("f1371", _mesh_2d(), TRACE)
    fault.discretize()
    return fault


def _rotate(fault):
    shift = np.zeros((fault.n_vertices, 3))
    shift[:, 1] = np.linspace(-0.2, 0.2, fault.n_vertices)
    fault.deform_vertices(shift)


def _all_equal_to(vectors, expected, atol=1e-12):
    vectors = np.asarray(vectors, dtype=float)
    expected = np.broadcast_to(np.append(expected, [0.0] * (3 - len(expected))), vectors.shape)
    return np.allclose(vectors, expected, rtol=0, atol=atol)


def _sheet_3d():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0),
                                             maxCoords=(1.0, 1.0, 1.0), cellSize=0.34)
    x, y = np.meshgrid(np.linspace(0.1, 0.9, 4), np.linspace(0.1, 0.9, 4))
    points = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.5)])
    sheet = uw.meshing.Surface("s1371", mesh, points)
    sheet.discretize()
    return sheet


def _tilt(sheet):
    shift = np.zeros((sheet.n_vertices, 3))
    shift[:, 2] = 0.5 * np.asarray(sheet.vertices)[:, 0]
    sheet.deform_vertices(shift)


# --- 2-D ---------------------------------------------------------------------

def test_normals_follow_deform_vertices():
    fault = _surface_2d()
    assert _all_equal_to(fault.normals, BEFORE)
    _rotate(fault)
    assert _all_equal_to(fault.normals, AFTER)
    assert _all_equal_to(fault.face_normals, AFTER)


def test_a_flip_negates_both_normals_and_survives_a_deformation():
    fault = _surface_2d()
    fault.flip_normals()
    assert _all_equal_to(fault.normals, -BEFORE)
    assert _all_equal_to(fault.face_normals, -BEFORE)
    _rotate(fault)
    assert _all_equal_to(fault.normals, -AFTER)
    assert _all_equal_to(fault.face_normals, -AFTER)


def test_a_flipped_surface_saved_and_read_back(tmp_path):
    import pyvista as pv

    fault = _surface_2d()
    fault.flip_normals()
    _rotate(fault)
    fault.save(str(tmp_path / "f1371.vtk"))
    # the file holds the normals as they are now
    assert _all_equal_to(pv.read(str(tmp_path / "f1371.vtk")).point_data["Normals"], -AFTER)
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "f1371.vtk"), fault.mesh)
    assert _all_equal_to(loaded.normals, -AFTER)
    assert _all_equal_to(loaded.face_normals, -AFTER)


def test_a_file_whose_first_normal_alone_is_reversed_is_not_flipped(tmp_path):
    """Stale or mixed normals in a file: the flip is read from all of them."""
    import pyvista as pv

    points = np.array([[0.2, 0.1, 0.0], [0.5, 0.5, 0.0], [0.8, 0.9, 0.0]])
    stored = np.array([[0.8, -0.6, 0.0], [-0.8, 0.6, 0.0], [-0.8, 0.6, 0.0]])
    trace = pv.lines_from_points(points)
    trace.point_data["Normals"] = stored
    trace.save(str(tmp_path / "mixed.vtk"))
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "mixed.vtk"), _mesh_2d())
    assert _all_equal_to(loaded.normals, AFTER)


def test_a_polyline_of_two_lines_read_from_vtk(tmp_path):
    """Two separate line cells, not one ordered line: each vertex takes its own
    segment's normal, and a deformation moves them."""
    import pyvista as pv

    points = np.array([[0.1, 0.2, 0.0], [0.4, 0.2, 0.0],     # along +x: normal +y
                       [0.6, 0.3, 0.0], [0.6, 0.8, 0.0]])    # along +y: normal -x
    pv.PolyData(points, lines=np.array([2, 0, 1, 2, 2, 3])).save(str(tmp_path / "two.vtk"))
    two = uw.meshing.Surface.from_vtk(str(tmp_path / "two.vtk"), _mesh_2d())
    expected = np.array([[0.0, 1.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(np.asarray(two.normals)[:, :2], expected, rtol=0, atol=1e-12)
    shift = np.zeros((4, 3))
    shift[1, 1] = 0.3          # the first line now runs along (0.3, 0.3)
    two.deform_vertices(shift)
    expected[:2] = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    assert np.allclose(np.asarray(two.normals)[:, :2], expected, rtol=0, atol=1e-12)


# --- 3-D ---------------------------------------------------------------------

def test_3d_normals_follow_deform_vertices():
    sheet = _sheet_3d()
    assert _all_equal_to(sheet.normals, FLAT, atol=1e-6)
    _tilt(sheet)
    assert _all_equal_to(sheet.normals, TILTED, atol=1e-6)
    assert _all_equal_to(sheet.face_normals, TILTED, atol=1e-6)


def test_3d_flip_holds_through_deformation_and_compute_normals():
    sheet = _sheet_3d()
    sheet.flip_normals()
    _tilt(sheet)
    assert _all_equal_to(sheet.normals, -TILTED, atol=1e-6)
    assert _all_equal_to(sheet.face_normals, -TILTED, atol=1e-6)
    # points moved without deform_vertices: compute_normals() recomputes
    sheet._pv_mesh.points[:, 2] -= 0.5 * np.asarray(sheet._pv_mesh.points)[:, 0]
    sheet.compute_normals()
    assert _all_equal_to(sheet.normals, -FLAT, atol=1e-6)
    assert _all_equal_to(sheet.face_normals, -FLAT, atol=1e-6)


def test_3d_flipped_surface_read_back_keeps_the_flip_when_deformed(tmp_path):
    sheet = _sheet_3d()
    sheet.flip_normals()
    sheet.save(str(tmp_path / "s1371.vtk"))
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "s1371.vtk"), sheet.mesh)
    assert _all_equal_to(loaded.normals, -FLAT, atol=1e-6)
    _tilt(loaded)
    assert _all_equal_to(loaded.normals, -TILTED, atol=1e-6)


def test_3d_file_with_point_normals_only_flips_vertex_and_face_normals(tmp_path):
    """A file from another tool: point Normals only, against the winding."""
    import pyvista as pv

    x, y = np.meshgrid(np.linspace(0.1, 0.9, 4), np.linspace(0.1, 0.9, 4))
    sheet = pv.PolyData(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.5)]))
    sheet = sheet.delaunay_2d()
    sheet.point_data["Normals"] = np.tile(-FLAT, (sheet.n_points, 1))
    sheet.save(str(tmp_path / "foreign.vtk"))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0),
                                             maxCoords=(1.0, 1.0, 1.0), cellSize=0.34)
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "foreign.vtk"), mesh)
    assert _all_equal_to(loaded.normals, -FLAT, atol=1e-6)
    assert _all_equal_to(loaded.face_normals, -FLAT, atol=1e-6)
    loaded.flip_normals()
    assert _all_equal_to(loaded.normals, FLAT, atol=1e-6)
    assert _all_equal_to(loaded.face_normals, FLAT, atol=1e-6)


def test_a_polyline_read_without_a_mesh_is_2d(tmp_path):
    import pyvista as pv

    pv.lines_from_points(np.column_stack([TRACE, np.zeros(3)])).save(str(tmp_path / "p.vtk"))
    trace = uw.meshing.Surface.from_vtk(str(tmp_path / "p.vtk"))
    assert trace.is_2d
    _rotate(trace)
    assert _all_equal_to(trace.normals, AFTER)
