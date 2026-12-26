"""A swarm variable's order-1 nodal proxy stays bounded where its particles leave (#1443).

The default nodal proxy fits each node from its nearest particles with weights that
reproduce linear fields. Where the flow empties a corner, a node's nearest particles
all lie to one side of it, nearly in a line, and the fit extrapolates without bound:
measured on development 29643a57, particles holding values in [0.500, 1.497] gave a
node 1339.9 after one advection step.

A row's weights w bound how far its node can leave its particles' values:
with sum_j w_j = 1 and A = sum_j |w_j|, the node lies within (A - 1) / 2 times their
spread outside their range. A row with A above the proxy's amplification limit takes
the bounded inverse-distance weights (after a wider stencil fails to bring A under
it); every other row is the one it was, bit for bit.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities import rbf_stencil

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

LIMIT = rbf_stencil.PROXY_AMPLIFICATION_LIMIT


def _after_one_step_that_empties_two_corners(cell=0.1):
    """The fixture of #1443: a positive, curved field on the particles, then one step
    of a diagonal flow, which empties the top-left and top-right corners."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell, qdegree=3)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=1)
    v.data[:, :] = [0.7, -0.7]
    swarm = uw.swarm.Swarm(mesh)
    S = uw.swarm.SwarmVariable("S", swarm, 1, proxy_degree=2)
    swarm.populate(fill_param=3)
    xy = np.asarray(swarm._particle_coordinates.data)
    S.data[:, 0] = 1.0 + 0.5 * np.tanh((xy[:, 0] - 0.85) / 0.05)
    swarm.advection(v.sym, cell)
    return mesh, swarm, S


def _proxy_operators(swarm, S):
    """The proxy's operator as the library builds it, and the same operator with no
    amplification limit (today's weights)."""
    nnn, order = S._resolve_stencil(None, 1, swarm.local_size)
    gated = swarm._proxy_interpolation_operator(S._meshVar, nnn, 2, order).tocsr()
    plain = swarm._get_kdtree().interpolation_matrix(
        S._meshVar.coords_nd, nnn=nnn, p=2, order=order, amplification_limit=None).tocsr()
    return gated, plain


def test_the_nodes_stay_within_the_bound_of_the_amplification_limit():
    mesh, swarm, S = _after_one_step_that_empties_two_corners()
    p = np.asarray(S.data[:, 0])
    nodes = np.asarray(uw.function.evaluate(S.sym[0], np.asarray(S._meshVar.coords_nd))).ravel()
    spread = p.max() - p.min()
    margin = 0.5 * (LIMIT - 1.0) * spread
    assert nodes.min() >= p.min() - margin and nodes.max() <= p.max() + margin, (
        nodes.min(), nodes.max(), p.min(), p.max())


def test_only_the_rows_past_the_limit_change_and_none_is_left_past_it():
    """Every row whose own weights are within the limit is the same row, bit for bit,
    and still reproduces a linear field; every row of the proxy is within the limit."""
    mesh, swarm, S = _after_one_step_that_empties_two_corners()
    gated, plain = _proxy_operators(swarm, S)
    A_plain = np.asarray(abs(plain).sum(axis=1)).ravel()
    A_gated = np.asarray(abs(gated).sum(axis=1)).ravel()
    within = A_plain <= LIMIT
    assert (~within).any()                      # the fixture has rows past the limit
    for i in np.flatnonzero(within):
        a, b = gated.getrow(i), plain.getrow(i)
        assert np.array_equal(a.indices, b.indices) and np.array_equal(a.data, b.data), i
    assert A_gated.max() <= LIMIT, A_gated.max()

    X = np.asarray(swarm._particle_coordinates.data)
    nodes = np.asarray(S._meshVar.coords_nd)
    linear = 0.3 + 2.0 * X[:, 0] - 1.5 * X[:, 1]
    expect = 0.3 + 2.0 * nodes[:, 0] - 1.5 * nodes[:, 1]
    assert np.allclose((gated @ linear)[within], expect[within], rtol=0, atol=1e-10)
    # a gated row that the wider stencil brought under the limit is linear-exact too
    widened = np.diff(gated.indptr) > nnn_of(S, swarm)
    assert np.allclose((gated @ linear)[widened], expect[widened], rtol=0, atol=1e-10)


def nnn_of(S, swarm):
    return S._resolve_stencil(None, 1, swarm.local_size)[0]


def test_in_3d_a_freshly_filled_swarm_recovers_its_boundary_rows_on_the_wider_stencil():
    """The limit was calibrated in 2-D, where a freshly filled swarm's rows stay near 2.
    In 3-D a few boundary rows of a fresh swarm pass it (6 of 232 here); each is
    re-solved on the wider stencil, comes back under the limit and still reproduces a
    linear field, and every other row is the one it was, bit for bit."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0),
                                             cellSize=0.2, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    S = uw.swarm.SwarmVariable("S", swarm, 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    gated, plain = _proxy_operators(swarm, S)
    A_plain = np.asarray(abs(plain).sum(axis=1)).ravel()
    past = A_plain > LIMIT
    widened = np.diff(gated.indptr) > nnn_of(S, swarm)
    assert past.any()
    assert np.array_equal(widened, past)
    for i in np.flatnonzero(~past):
        a, b = gated.getrow(i), plain.getrow(i)
        assert np.array_equal(a.indices, b.indices) and np.array_equal(a.data, b.data), i
    X = np.asarray(swarm._particle_coordinates.data)
    nodes = np.asarray(S._meshVar.coords_nd)
    linear = 0.3 + 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.7 * X[:, 2]
    expect = 0.3 + 2.0 * nodes[:, 0] - 1.5 * nodes[:, 1] + 0.7 * nodes[:, 2]
    assert np.allclose(gated @ linear, expect, rtol=0, atol=1e-10)


def test_a_transfer_that_is_not_a_proxy_keeps_the_plain_weights(monkeypatch):
    """``gated=False`` (what adaptivity.mesh2mesh_meshVariable asks for) takes no limit:
    with the limit forced down to 1, which gates almost every row, the plain transfer
    still reproduces a linear field and the gated one does not."""
    monkeypatch.setattr(rbf_stencil, "PROXY_AMPLIFICATION_LIMIT", 1.0)
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=3)
    swarm = uw.swarm.Swarm(mesh)
    S = uw.swarm.SwarmVariable("S", swarm, 1, proxy_degree=1)
    target = uw.discretisation.MeshVariable("target", mesh, 1, degree=1)
    swarm.populate(fill_param=3)
    X = np.asarray(swarm._particle_coordinates.data)
    S.data[:, 0] = 0.3 + 2.0 * X[:, 0] - 1.5 * X[:, 1]
    nodes = np.asarray(target.coords_nd)
    expect = 0.3 + 2.0 * nodes[:, 0] - 1.5 * nodes[:, 1]
    S._rbf_to_meshVar(target, gated=False)
    assert np.allclose(np.asarray(target.data)[:, 0], expect, rtol=0, atol=1e-10)
    S._rbf_to_meshVar(target, gated=True)
    assert not np.allclose(np.asarray(target.data)[:, 0], expect, rtol=0, atol=1e-10)


def test_a_thickness_peaked_in_the_emptied_corner_stays_positive():
    """The thin-sheet kind of case in #1443: a particle-carried thickness, 0.95 to 1.5,
    largest at the corner the flow empties. Without the gate, one step put a node
    near -2474 (measured on this fixture), a negative thickness for the next solve;
    with it, every node stays positive for three steps."""
    cell = 0.1
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell, qdegree=3)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=1)
    v.data[:, :] = [0.7, -0.7]
    swarm = uw.swarm.Swarm(mesh)
    H = uw.swarm.SwarmVariable("H", swarm, 1, proxy_degree=2)
    swarm.populate(fill_param=3)
    xy = np.asarray(swarm._particle_coordinates.data)
    H.data[:, 0] = 0.95 + 0.55 * np.exp(-((xy[:, 0] - 0.9) ** 2 + (xy[:, 1] - 0.9) ** 2) / 0.02)
    for step in range(3):
        swarm.advection(v.sym, cell)
        nodes = np.asarray(uw.function.evaluate(H.sym[0], np.asarray(H._meshVar.coords_nd))).ravel()
        assert nodes.min() > 0.0, (step, nodes.min(), nodes.max())


def test_a_well_filled_swarm_has_the_proxy_it_had():
    """Freshly filled: no row is near the limit, and the operator is today's, bit for bit."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=3)
    swarm = uw.swarm.Swarm(mesh)
    S = uw.swarm.SwarmVariable("S", swarm, 1, proxy_degree=2)
    swarm.populate(fill_param=3)
    gated, plain = _proxy_operators(swarm, S)
    assert np.array_equal(gated.indptr, plain.indptr)
    assert np.array_equal(gated.indices, plain.indices)
    assert np.array_equal(gated.data, plain.data)


def test_a_sparse_proxy_with_a_thin_stencil_stays_bounded():
    """The within-radius fit of a sparse proxy (proxy_empty_radius) takes the same
    gate: six particles almost in a line, alternating 0 and 1 across it, and nodes a
    cell away from the line. Without the gate the fit reads the alternation as a steep
    gradient across the line and extrapolates it to the nodes."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(10, 10), minCoords=(0, 0), maxCoords=(1, 1))
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("thin", swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_empty=0.5, proxy_empty_radius=0.3)
    x = np.linspace(0.30, 0.70, 6)
    pts = np.column_stack([x, 0.5 + 1.0e-4 * (-1.0) ** np.arange(6)])
    swarm.add_particles_with_coordinates(pts)
    xy = np.asarray(swarm._particle_coordinates.data)
    var.array[:, 0, 0] = (xy[:, 1] > 0.5).astype(float)
    values = np.asarray(uw.function.evaluate(var.sym[0], np.asarray(var._meshVar.coords_nd))).ravel()
    margin = 0.5 * (LIMIT - 1.0) * 1.0
    assert values.min() >= 0.0 - margin and values.max() <= 1.0 + margin, (values.min(), values.max())
