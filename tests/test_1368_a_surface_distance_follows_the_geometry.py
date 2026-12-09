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
- the getter's data hold the new distances (a direct read of the field).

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
    return mesh, uw.meshing.Surface("f1368", mesh, TRACE)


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


@pytest.mark.parametrize("how", ["set_control_points", "deform_vertices"])
def test_the_field_read_directly_holds_the_new_distances(how):
    mesh, fault = _setup()
    fault.distance          # computed once before the move
    _move(fault, how)
    nodes = np.asarray(fault.distance.coords)
    assert np.allclose(fault.distance.array[:, 0, 0], fault.signed_distance(nodes),
                       rtol=0, atol=1e-12)
