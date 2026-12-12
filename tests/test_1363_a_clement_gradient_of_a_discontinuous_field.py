"""The Clement gradient reads a field's own values, not its first dofs (#1363).

The Clement recovery (``compute_clement_gradient_at_nodes``, and
``evaluate_gradient(method="interpolant")``) read a field at the mesh vertices:
for a P1 scalar the local vector itself, for anything else the first
``n_vertices`` dofs of it. Plex numbers cells first, so those were vertex dofs
only where the cells carry none:

- a discontinuous field stores every dof on its cells, so its gradient was
  noise (a discontinuous P1 scalar stopped with a size mismatch instead);
- a continuous P3 triangle, or a Q2 or Q3 quadrilateral or hexahedron, has cell
  dofs too, and its gradient was noise as well.

The derivative of an integration-point or cell swarm proxy under
``evaluate(..., rbf=True)`` reaches the first case: the proxy is (fitted into)
a discontinuous variable. On a field 0.5 + x + 2y, d/dx came back as -0.693,
-3.479 and 0.443 at three points. Beside the derivative, the same quick path
also read a discontinuous P1 variable's data as nodal.

A linear field is reproduced exactly by every variable here and by the cell
fit, and the Clement average of exact cell gradients is exact, so the
recovered gradients are checked against the field's own coefficients to 1e-6.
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


CELL_DOF_MESHES = {
    "triangle P3": (lambda: _box(), 3, 2),
    "quadrilateral Q2": (lambda: uw.meshing.StructuredQuadBox(elementRes=(8, 8)), 2, 2),
    "quadrilateral Q3": (lambda: uw.meshing.StructuredQuadBox(elementRes=(8, 8)), 3, 2),
    "hexahedron Q2": (lambda: uw.meshing.StructuredQuadBox(elementRes=(3, 3, 3),
                                                           minCoords=(0.0, 0.0, 0.0),
                                                           maxCoords=(1.0, 1.0, 1.0)), 2, 3),
}


@pytest.mark.parametrize("case", list(CELL_DOF_MESHES))
def test_clement_gradient_of_a_continuous_field_whose_cells_hold_dofs(case):
    # a continuous field is reduced to its vertex dofs, read through its own
    # section: the first n_vertices dofs were the cells' dofs here
    make_mesh, degree, dim = CELL_DOF_MESHES[case]
    mesh = make_mesh()
    coefficients = np.array([1.0, 2.0, -1.0])[:dim]
    T = uw.discretisation.MeshVariable("T1363c", mesh, 1, degree=degree)
    v = uw.discretisation.MeshVariable("V1363c", mesh, dim, degree=degree)
    T.array[:, 0, 0] = 0.5 + T.coords @ coefficients
    v.array[:, 0, 0] = 0.5 + v.coords @ coefficients
    v.array[:, 0, 1] = -(v.coords @ coefficients)
    assert np.allclose(compute_clement_gradient_at_nodes(T), coefficients, atol=1e-6)
    assert np.allclose(compute_clement_gradient_at_nodes(v, component=1), -coefficients,
                       atol=1e-6)
    x = mesh.X[0]
    point = np.full((1, dim), 0.37)
    got = np.asarray(uw.function.evaluate(v.sym[0].diff(x), point, rbf=True)).ravel()
    assert np.allclose(got, coefficients[0], atol=1e-6)


@pytest.mark.parametrize("rbf", [False, True], ids=["default", "rbf"])
@pytest.mark.parametrize("location, proxy_degree", [
    ("nodes", 1), ("cells", 1), ("cells", 2), ("integration_points", 1),
])
def test_derivative_of_a_swarm_proxy(location, proxy_degree, rbf):
    # rbf: the Clement path, exact here (errors ~1e-10). default: the L2
    # projection (errors ~3e-7, set by the solver tolerance), so 1e-5.
    mesh = _box()
    x, y = mesh.X
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1, proxy_degree=proxy_degree,
                               proxy_location=location)
    swarm.populate(fill_param=3)
    P = np.asarray(swarm.coords)
    s.array[:, 0, 0] = 0.5 + P[:, 0] + 2.0 * P[:, 1]
    tolerance = 1e-6 if rbf else 1e-5
    for d, expected in ((x, 1.0), (y, 2.0)):
        got = np.asarray(uw.function.evaluate(s.sym[0].diff(d), POINTS, rbf=rbf)).ravel()
        assert np.allclose(got, expected, atol=tolerance), (location, rbf, str(d), got)


def test_a_continuous_field_is_recovered_from_its_vertex_values_unchanged():
    # The continuous path is the P1 recovery of the field's vertex values, as
    # it was. A P2 field holding a quadratic and a P1 field holding the same
    # vertex values give bit-identical gradients, scalar and vector.
    mesh = _box()
    T2 = uw.discretisation.MeshVariable("T2_1363", mesh, 1, degree=2)
    T1 = uw.discretisation.MeshVariable("T1_1363", mesh, 1, degree=1)
    V2 = uw.discretisation.MeshVariable("V2_1363", mesh, 2, degree=2)
    V1 = uw.discretisation.MeshVariable("V1_1363", mesh, 2, degree=1)

    def quadratic(X):
        return 0.5 + X[:, 0] ** 2 - X[:, 0] * X[:, 1] + 2.0 * X[:, 1] ** 2

    T2.array[:, 0, 0] = quadratic(T2.coords)
    T1.array[:, 0, 0] = quadratic(T1.coords)
    V2.array[:, 0, 0] = quadratic(V2.coords)
    V2.array[:, 0, 1] = -quadratic(V2.coords[:, ::-1])
    V1.array[:, 0, 0] = quadratic(V1.coords)
    V1.array[:, 0, 1] = -quadratic(V1.coords[:, ::-1])

    assert np.array_equal(compute_clement_gradient_at_nodes(T2),
                          compute_clement_gradient_at_nodes(T1))
    for c in (0, 1):
        assert np.array_equal(compute_clement_gradient_at_nodes(V2, component=c),
                              compute_clement_gradient_at_nodes(V1, component=c))
    assert np.array_equal(np.asarray(evaluate_gradient(T2, POINTS)),
                          np.asarray(evaluate_gradient(T1, POINTS)))


@pytest.mark.parametrize("degree", [1, 2])
def test_a_discontinuous_field_beside_its_derivative_under_rbf(degree):
    # Beside the derivative, the quick path reads each variable at the mesh
    # vertices: a continuous P1 variable from its data, anything else by an
    # rbf evaluate there. A discontinuous P1 variable was read from its data
    # as if nodal, and the shapes (726 cell dofs, 142 vertices) clashed.
    # The rbf evaluate at the vertices is an interpolation (measured within
    # 0.035 of the exact values here), so the band is 0.1 on values 1.6-2.35.
    mesh = _box()
    x = mesh.X[0]
    f = uw.discretisation.MeshVariable(f"G1363_{degree}", mesh, 1, degree=degree,
                                       continuous=False)
    f.array[:, 0, 0] = 0.5 + f.coords[:, 0] + 2.0 * f.coords[:, 1]
    got = np.asarray(uw.function.evaluate(f.sym[0] * f.sym[0].diff(x), POINTS,
                                          rbf=True)).ravel()
    assert np.allclose(got, 0.5 + POINTS[:, 0] + 2.0 * POINTS[:, 1], atol=0.1)
