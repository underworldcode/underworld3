"""The Clement gradient reads each rank's vertex values, ghosts included (#1363).

The recovery's input is read through the field's own section: a continuous
field's vertex dofs by each vertex point's offset, a discontinuous field's
cell dofs on its own element. On a rank the local section holds owned and
ghost points, so every local vertex (ghosts too) must get its own value, and
the recovered gradient must not depend on the partition.

A linear field is reproduced exactly by every variable here, and the Clement
average of exact cell gradients is exact, so gradients are checked against the
field's own coefficients to 1e-6:

- at every local vertex (``compute_clement_gradient_at_nodes``);
- at each rank's own points (``evaluate_gradient``, and an rbf derivative);
- at points spread over the whole domain, through ``global_evaluate`` of an
  rbf derivative, the same answer on every rank.

Run: mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1363_a_clement_gradient_reads_each_ranks_own_vertices_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.function.gradient_evaluation import (compute_clement_gradient_at_nodes,
                                                      evaluate_gradient)

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

COEFFICIENTS = np.array([1.0, 2.0])
SPREAD = np.array([[0.1, 0.1], [0.9, 0.15], [0.5, 0.5], [0.15, 0.85], [0.85, 0.9],
                   [0.33, 0.66], [0.7, 0.3]])

CASES = {
    "quadrilateral Q2": (lambda: uw.meshing.StructuredQuadBox(elementRes=(12, 12)), 2, True),
    "triangle P3": (lambda: uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.1), 3, True),
    "triangle P2, discontinuous": (lambda: uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.1), 2, False),
}


@pytest.mark.parametrize("case", list(CASES))
def test_linear_field_gradient_is_exact_on_every_rank(case):
    make_mesh, degree, continuous = CASES[case]
    mesh = make_mesh()
    x, y = mesh.X
    T = uw.discretisation.MeshVariable("T1363p", mesh, 1, degree=degree, continuous=continuous)
    T.array[:, 0, 0] = 0.5 + T.coords @ COEFFICIENTS

    at_nodes = compute_clement_gradient_at_nodes(T)
    assert at_nodes.shape == (mesh.X.coords.shape[0], 2)
    assert np.allclose(at_nodes, COEFFICIENTS, atol=1e-6)

    # each rank's own points: its local vertices, pulled a little towards the
    # centre so none sits on the domain boundary
    own = 0.5 + 0.9 * (np.asarray(mesh.X.coords) - 0.5)
    if own.shape[0]:
        grad = np.asarray(evaluate_gradient(T, own)).reshape(-1, 2)
        assert np.allclose(grad, COEFFICIENTS, atol=1e-6)
    d_dy = np.asarray(uw.function.evaluate(T.sym[0].diff(y), own, rbf=True)).reshape(-1)
    assert np.allclose(d_dy, COEFFICIENTS[1], atol=1e-6)

    # points over the whole domain, wherever they live: the same on every rank
    d_dx = np.asarray(uw.function.global_evaluate(T.sym[0].diff(x), SPREAD, rbf=True)).reshape(-1)
    assert np.allclose(d_dx, COEFFICIENTS[0], atol=1e-6)
    gathered = uw.mpi.comm.allgather(d_dx)
    assert all(np.array_equal(gathered[0], other) for other in gathered)
