"""A surface's distance fields follow its geometry, wherever they are read (#1368).

``Surface.distance`` and ``Surface.abs_distance`` used to be computed in their
getters, on the calling rank alone, although creating and writing the fields
is collective. Reading them on one rank hung the job, and an expression built
from ``surface.distance.sym`` before the geometry moved kept the old
distances until some rank read the getter again. These serial cases check
the reading side:

- an expression built before the geometry moves reads the new distances,
  signed and unsigned, after ``set_control_points`` and after
  ``deform_vertices``;
- the field read directly holds them too (a contract of the new design:
  before, the getter recomputed, so this alone did not fail);
- a surface read from VTK and deformed keeps a distance that follows it;
- in 2-D, ``deform_vertices`` moves the distance itself (``signed_distance``
  read the undeformed polyline);
- before the first ``discretize()`` the getters are refused: filling is
  collective, and a getter can be read on one rank alone;
- a symbol set once the fields exist gives fields with the new symbol (it
  re-declared the field before), and
  two surfaces of one name keep their own distance fields.

The parallel side is
``tests/parallel/test_1368_b_surface_distance_read_on_one_rank_parallel.py``.
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

TRACE = np.array([[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]])
MOVED = np.array([[0.1, 0.6], [0.5, 0.4], [0.9, 0.5]])


def _setup():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    fault = uw.meshing.Surface("f1368", mesh, TRACE)
    fault.discretize()          # fills the distance fields, on every rank
    return mesh, fault


def _move(fault, how):
    if how == "set_control_points":
        fault.set_control_points(MOVED)
    else:
        shift = np.zeros((fault.n_vertices, 3))
        shift[:, 1] = 0.15
        fault.deform_vertices(shift)


@pytest.mark.parametrize("how", ["set_control_points", "deform_vertices"])
def test_an_expression_built_before_a_move_reads_the_new_distances(how):
    mesh, fault = _setup()
    signed = fault.distance.sym[0]
    unsigned = fault.abs_distance.sym[0]
    nodes = np.asarray(mesh.X.coords)
    before = np.asarray(uw.function.evaluate(signed, nodes)).reshape(-1)
    assert np.allclose(before, fault.signed_distance(nodes), rtol=0, atol=1e-12)

    _move(fault, how)
    exact = fault.signed_distance(nodes)
    assert not np.allclose(exact, before, atol=1e-3)       # the move is visible
    after = np.asarray(uw.function.evaluate(signed, nodes)).reshape(-1)
    assert np.allclose(after, exact, rtol=0, atol=1e-12)
    after_abs = np.asarray(uw.function.evaluate(unsigned, nodes)).reshape(-1)
    assert np.allclose(after_abs, np.abs(exact), rtol=0, atol=1e-12)
    # and the field read directly, with no evaluate: the getter does no work
    assert np.allclose(fault.distance.array[:, 0, 0], exact, rtol=0, atol=1e-12)


def test_a_surface_read_from_vtk_can_be_deformed(tmp_path):
    mesh, fault = _setup()
    fault.save(str(tmp_path / "f1368.vtk"))
    loaded = uw.meshing.Surface.from_vtk(str(tmp_path / "f1368.vtk"), mesh)
    shift = np.zeros((loaded.n_vertices, 3))
    shift[:, 1] = 0.15
    loaded.deform_vertices(shift)
    nodes = np.asarray(mesh.X.coords)
    assert np.allclose(loaded.distance.array[:, 0, 0], loaded.signed_distance(nodes),
                       rtol=0, atol=1e-12)
    expected = 0.15 * np.cos(np.arctan2(0.4, 0.6))
    assert np.allclose(np.abs(loaded.signed_distance(np.array([[0.5, 0.5]]))), expected,
                       rtol=0, atol=1e-9)


def test_deform_vertices_moves_the_2d_distance():
    mesh, fault = _setup()
    point = np.array([[0.5, 0.5]])
    assert np.allclose(fault.signed_distance(point), 0.0, atol=1e-12)   # on the trace
    _move(fault, "deform_vertices")
    # the trace is shifted up by 0.15; (0.5, 0.5) now lies 0.15 below it,
    # measured perpendicular to a line at 33.7 degrees
    expected = 0.15 * np.cos(np.arctan2(0.4, 0.6))
    assert np.allclose(np.abs(fault.signed_distance(point)), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("getter", ["distance", "abs_distance"])
def test_a_getter_before_discretize_is_refused(getter):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    fault = uw.meshing.Surface("f1368g", mesh, TRACE)
    fault.n_vertices            # a lazy, geometry-only discretisation fills nothing
    with pytest.raises(RuntimeError, match="discretize\\(\\) on every rank first"):
        getattr(fault, getter)


def test_a_symbol_set_after_the_fields_exist():
    mesh, fault = _setup()
    fault.distance.sym          # the fields exist (before, a read made them)
    fault.symbol = "G"
    assert "d_{G}" in str(fault.distance.sym)
    nodes = np.asarray(mesh.X.coords)
    result = np.asarray(uw.function.evaluate(fault.distance.sym[0], nodes)).reshape(-1)
    assert np.allclose(result, fault.signed_distance(nodes), rtol=0, atol=1e-12)


def test_two_surfaces_of_one_name_keep_their_own_distance():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    first = uw.meshing.Surface("f1368h", mesh, TRACE)
    second = uw.meshing.Surface("f1368h", mesh, MOVED)
    first.discretize()
    second.discretize()
    assert first.distance is not second.distance
    nodes = np.asarray(mesh.X.coords)
    for fault in (first, second):
        result = np.asarray(uw.function.evaluate(fault.distance.sym[0], nodes)).reshape(-1)
        assert np.allclose(result, fault.signed_distance(nodes), rtol=0, atol=1e-12)


def test_remap_and_back_keeps_the_field_expressions_read():
    mesh, fault = _setup()
    other = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                              cellSize=0.07)
    signed = fault.distance.sym[0]          # built on the first mesh
    fault.remap_to(other)
    fault.set_control_points(MOVED)
    fault.remap_to(mesh)
    nodes = np.asarray(mesh.X.coords)
    result = np.asarray(uw.function.evaluate(signed, nodes)).reshape(-1)
    assert np.allclose(result, fault.signed_distance(nodes), rtol=0, atol=1e-12)
