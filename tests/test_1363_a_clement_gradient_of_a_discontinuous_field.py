"""The Clement gradient of a discontinuous field reads the field, not its first dofs (#1363).

The Clement recovery (``compute_clement_gradient_at_nodes``, and
``evaluate_gradient(method="interpolant")``) read a field's values at the mesh
vertices: for a P1 scalar the local vector itself, for anything else the first
``n_vertices`` dofs of it. A discontinuous field stores every dof on its
cells, so those first dofs are the first few cells' values and the recovered
gradient was noise. The derivative of an integration-point swarm proxy under
``evaluate(..., rbf=True)`` goes through exactly that: the proxy is first
fitted cell by cell into a discontinuous P2 variable. On a field 0.5 + x + 2y,
d/dx came back as -0.693, -3.479 and 0.443 at three points.

A linear field is reproduced exactly by every variable here and by the cell
fit, and the Clement average of exact cell gradients is exact, so every
gradient is checked against the field's own coefficients to 1e-6.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.function.gradient_evaluation import (compute_clement_gradient_at_nodes,
                                                      evaluate_gradient)

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

POINTS = np.array([[0.3, 0.4], [0.6, 0.5], [0.45, 0.7]])


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)


@pytest.mark.parametrize("degree", [1, 2])
def test_clement_gradient_of_a_discontinuous_scalar(degree):
    mesh = _box()
    f = uw.discretisation.MeshVariable(f"F1363_{degree}", mesh, 1, degree=degree,
                                       continuous=False)
    X = f.coords
    f.array[:, 0, 0] = 0.5 + X[:, 0] + 2.0 * X[:, 1]
    at_nodes = compute_clement_gradient_at_nodes(f)
    assert at_nodes.shape == (mesh.X.coords.shape[0], 2)
    assert np.allclose(at_nodes, [1.0, 2.0], atol=1e-6)
    at_points = np.asarray(evaluate_gradient(f, POINTS)).reshape(-1, 2)
    assert np.allclose(at_points, [1.0, 2.0], atol=1e-6)


def test_clement_gradient_of_one_component_of_a_discontinuous_vector():
    # the components of a dof are interleaved; component 1 is its own field
    mesh = _box()
    v = uw.discretisation.MeshVariable("V1363", mesh, 2, degree=2, continuous=False)
    X = v.coords
    v.array[:, 0, 0] = X[:, 0] + 2.0 * X[:, 1]
    v.array[:, 0, 1] = 3.0 * X[:, 0] - X[:, 1]
    assert np.allclose(compute_clement_gradient_at_nodes(v, component=0), [1.0, 2.0], atol=1e-6)
    assert np.allclose(compute_clement_gradient_at_nodes(v, component=1), [3.0, -1.0], atol=1e-6)


@pytest.mark.parametrize("rbf", [False, True], ids=["default", "rbf"])
@pytest.mark.parametrize("location", ["nodes", "integration_points"])
def test_derivative_of_a_swarm_proxy(location, rbf):
    mesh = _box()
    x, y = mesh.X
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1, proxy_degree=1, proxy_location=location)
    swarm.populate(fill_param=3)
    P = swarm._particle_coordinates.data
    s.data[:, 0] = 0.5 + P[:, 0] + 2.0 * P[:, 1]
    for d, expected in ((x, 1.0), (y, 2.0)):
        got = np.asarray(uw.function.evaluate(s.sym[0].diff(d), POINTS, rbf=rbf)).ravel()
        assert np.allclose(got, expected, atol=1e-6), (location, rbf, str(d), got)
