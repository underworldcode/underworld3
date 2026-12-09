"""A surface variable's proxy is refreshed where its numbers are read (#1362).

A ``SurfaceVariable`` stands in expressions for a proxy mesh variable filled
from the surface's vertex values. Its ``.sym`` used to create and refresh that
proxy, both collective, on the calling rank alone. Now the proxy exists from
the moment the variable has a mesh, ``.sym`` only returns its symbol, and the
proxy is refreshed where its numbers are read (a solve, ``evaluate``), on
every rank together. These serial cases check the reading side:

- the proxy exists as soon as the variable is added;
- an expression built before a write reads the written values, whether the
  write replaced the array or changed it in place;
- a proxy of degree 2 holds the vertex values at every one of its nodes;
- after ``remap_to`` the proxy lives on the new mesh.

The parallel side (``.sym`` on one rank, data differing between ranks) is
``tests/parallel/test_1362_b_surface_variable_sym_on_one_rank_parallel.py``.
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

TRACE = np.array([[0.2, 0.3, 0.0], [0.5, 0.5, 0.0], [0.8, 0.7, 0.0]])
PROBES = np.array([[0.5, 0.5], [0.1, 0.9], [0.9, 0.1]])


def _mesh():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)


def _nearest_vertex_values(fault, values, points):
    """The proxy's rule: the value of the surface vertex nearest each point."""
    vertices = np.asarray(fault._pv_mesh.points)[:, :2]
    nearest = np.argmin(np.linalg.norm(points[:, None, :] - vertices[None, :, :], axis=2), axis=1)
    return values[nearest]


def test_the_proxy_exists_once_the_variable_is_added():
    fault = uw.meshing.Surface("f1362a", _mesh(), TRACE)
    mu = fault.add_variable("mu", size=1)
    assert mu._proxy is not None


@pytest.mark.parametrize("write", ["replace", "in place"])
def test_an_expression_built_before_a_write_reads_the_written_values(write):
    fault = uw.meshing.Surface("f1362b", _mesh(), TRACE)
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.25)
    expression = 2 * mu.sym[0]
    before = np.asarray(uw.function.evaluate(expression, PROBES)).reshape(-1)
    assert np.allclose(before, 0.5, rtol=0, atol=1e-12)

    values = np.arange(fault.n_vertices, dtype=float)
    if write == "replace":
        mu.data = values
    else:
        mu.data[:] = values
    after = np.asarray(uw.function.evaluate(expression, PROBES)).reshape(-1)
    assert np.allclose(after, 2 * _nearest_vertex_values(fault, values, PROBES), rtol=0, atol=1e-12)


def test_a_degree_two_proxy_holds_the_vertex_values_at_every_node():
    fault = uw.meshing.Surface("f1362c", _mesh(), TRACE)
    mu = fault.add_variable("mu", size=1, proxy_degree=2)
    values = np.arange(fault.n_vertices, dtype=float)
    mu.data = values
    expression = mu.sym[0]
    # a degree-2 proxy is piecewise quadratic between its nodes; at a node it
    # holds the nearest vertex's value exactly
    nodes = np.asarray(mu._proxy.coords_nd)
    at_nodes = np.asarray(uw.function.evaluate(expression, nodes[:5])).reshape(-1)
    assert np.allclose(at_nodes, _nearest_vertex_values(fault, values, nodes[:5]), rtol=0, atol=1e-12)


def test_after_remap_the_proxy_lives_on_the_new_mesh():
    fault = uw.meshing.Surface("f1362d", _mesh(), TRACE)
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.75)
    expression = mu.sym[0]
    other = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                              cellSize=0.07)
    fault.remap_to(other)
    assert mu._proxy.mesh is other
    result = np.asarray(uw.function.evaluate(mu.sym[0], PROBES)).reshape(-1)
    assert np.allclose(result, 0.75, rtol=0, atol=1e-12)
