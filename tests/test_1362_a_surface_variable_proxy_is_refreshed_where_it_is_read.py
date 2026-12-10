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
- after ``remap_to``, or an assignment of the mesh, the proxy and the
  distance fields live on the new mesh;
- two surfaces of the same name keep their own proxies;
- a surface discretised again, which discards its variables' values, is
  refused by name at the next read rather than with a bare KeyError.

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
    # at each of its nodes, edge midpoints included, a degree-2 proxy holds
    # the value of the nearest surface vertex
    nodes = np.asarray(mu._proxy.coords_nd)
    assert nodes.shape[0] > mu.surface.mesh.X.coords.shape[0]     # midpoints are there
    at_nodes = np.asarray(uw.function.evaluate(expression, nodes)).reshape(-1)
    assert np.allclose(at_nodes, _nearest_vertex_values(fault, values, nodes), rtol=0, atol=1e-12)


@pytest.mark.parametrize("how", ["remap_to", "assignment"])
def test_after_rehoming_the_proxy_lives_on_the_new_mesh(how):
    fault = uw.meshing.Surface("f1362d", _mesh(), TRACE)
    fault.discretize()          # the distance fields are in use
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.75)
    expression = mu.sym[0]
    other = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                              cellSize=0.07)
    distance_before = fault.distance
    if how == "remap_to":
        fault.remap_to(other)
    else:
        fault.mesh = other
    assert mu._proxy.mesh is other
    assert fault.distance.mesh is other and fault.distance is not distance_before
    result = np.asarray(uw.function.evaluate(mu.sym[0], PROBES)).reshape(-1)
    assert np.allclose(result, 0.75, rtol=0, atol=1e-12)


def test_two_surfaces_of_one_name_keep_their_own_proxies():
    mesh = _mesh()
    first = uw.meshing.Surface("f1362e", mesh, TRACE)
    second = uw.meshing.Surface("f1362e", mesh, TRACE + [0.0, 0.1, 0.0])
    a = first.add_variable("mu", size=1)
    b = second.add_variable("mu", size=1)
    a.data = np.full(first.n_vertices, 1.0)
    b.data = np.full(second.n_vertices, 2.0)
    assert a._proxy is not b._proxy
    result = np.asarray(uw.function.evaluate(a.sym[0] + 10 * b.sym[0], PROBES)).reshape(-1)
    assert np.allclose(result, 21.0, rtol=0, atol=1e-12)


def test_a_surface_discretised_again_is_refused_by_name():
    mesh = _mesh()
    T = uw.discretisation.MeshVariable("T1362f", mesh, 1)
    T.array[...] = 3.0
    fault = uw.meshing.Surface("f1362f", mesh, TRACE)
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 1.0)
    fault.set_control_points(np.array([[0.1, 0.1], [0.5, 0.6], [0.9, 0.8], [0.95, 0.9]]))
    fault.discretize()
    with pytest.raises(RuntimeError, match="'mu' has no data.*discretised again"):
        uw.function.evaluate(T.sym[0], PROBES)
    mu.data = np.full(fault.n_vertices, 1.0)
    result = np.asarray(uw.function.evaluate(T.sym[0] + mu.sym[0], PROBES)).reshape(-1)
    assert np.allclose(result, 4.0, rtol=0, atol=1e-12)
