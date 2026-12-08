"""The 2-D cavity fill gives the same triangles whatever the cavity's numbering.

A placement gathers the cavity onto one rank and fills it with gmsh. The ring
reached gmsh starting at its smallest local vertex number, which depends on the
partition, and gmsh's fill depends on where the ring starts: the placed mesh at
two ranks differed from the one at one and three ranks by seven fill points,
moved up to 1.1 km (UNFILED 155). The fill now starts the ring, and orders the
other points it hands to gmsh, by coordinate.

The fixture is a cavity large enough that gmsh inserts fill points, since a
cavity it fills from the ring alone has nothing to move. Rotating its ring by
one vertex changed the fill before the fix (469 against 471 fill points). The
comparison is by coordinates, so the numbering itself plays no part in it.
"""
import numpy as np
import pytest

from underworld3.utilities.place_surface import _gmsh_fill_2d

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

N_RING = 160


def _cavity():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0.0, 2.0 * np.pi, N_RING))
    radius = 1.0 + 0.02 * rng.standard_normal(N_RING)
    ring_xy = np.column_stack([1.6 * radius * np.cos(t), radius * np.sin(t)])
    s = np.linspace(-1.0, 1.0, 7)
    chain_xy = np.column_stack([0.9 * s, 0.1 * s ** 2])
    return np.vstack([ring_xy, chain_xy])


def _fill_as_coordinates(X, ring, chain):
    tris, extra = _gmsh_fill_2d(X, ring, chain)
    P = np.vstack([X, extra])
    return sorted(tuple(sorted(tuple(P[v]) for v in t)) for t in tris)


def _renumbered(X, ring, chain, permutation):
    new_of = np.empty(len(X), dtype=int)
    new_of[permutation] = np.arange(len(X))
    ring = [int(new_of[v]) for v in ring]
    k = ring.index(min(ring))          # where the cavity's ring starts, as built
    return X[permutation], ring[k:] + ring[:k], [int(new_of[v]) for v in chain]


def test_the_fill_does_not_depend_on_where_the_ring_starts():
    X = _cavity()
    ring, chain = list(range(N_RING)), list(range(N_RING, len(X)))
    reference = _fill_as_coordinates(X, ring, chain)
    for k in (1, 5, 113):
        assert _fill_as_coordinates(X, ring[k:] + ring[:k], chain) == reference, k


def test_the_fill_does_not_depend_on_the_vertex_numbers():
    X = _cavity()
    ring, chain = list(range(N_RING)), list(range(N_RING, len(X)))
    reference = _fill_as_coordinates(X, ring, chain)
    permutation = np.random.default_rng(7).permutation(len(X))
    assert _fill_as_coordinates(*_renumbered(X, ring, chain, permutation)) == reference


# The node tags must follow the order the nodes reach gmsh: tagging the chain's
# nodes in coordinate order (a first version of the fix) refused every chain
# not already running in increasing x, a right-to-left trace included.


def _two_chains_and_a_hole():
    # two chains whose x ranges overlap, and a small hole loop clear of both
    X = _cavity()[:N_RING]
    s = np.linspace(-1.0, 1.0, 6)
    upper = np.column_stack([0.8 * s, 0.35 + 0.05 * s])
    lower = np.column_stack([0.6 * s + 0.1, -0.35 + 0.05 * s ** 2])
    t = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    hole = np.column_stack([-0.9 + 0.08 * np.cos(t), 0.08 * np.sin(t)])
    X = np.vstack([X, upper, lower, hole])
    n = N_RING
    ring = list(range(n))
    chains = [list(range(n, n + 6)), list(range(n + 6, n + 12))]
    hole_loop = list(range(n + 12, n + 20))
    return X, ring, chains, hole_loop


def _size_of(x, y):
    return 0.03 + 0.05 * abs(y)


def _fill_with_holes(X, ring, chains, holes):
    tris, extra = _gmsh_fill_2d(X, ring, chains, holes=holes, size_of=_size_of)
    P = np.vstack([X, extra])
    return sorted(tuple(sorted(tuple(P[v]) for v in t)) for t in tris)


def test_a_chain_given_in_either_direction_fills_alike():
    X = _cavity()
    ring, chain = list(range(N_RING)), list(range(N_RING, len(X)))
    assert _fill_as_coordinates(X, ring, chain[::-1]) == _fill_as_coordinates(X, ring, chain)


def test_chains_and_holes_in_any_order_direction_and_numbering_fill_alike():
    X, ring, chains, hole = _two_chains_and_a_hole()
    reference = _fill_with_holes(X, ring, chains, [hole])
    k = 37
    assert _fill_with_holes(X, ring[k:] + ring[:k], [chains[1][::-1], chains[0]],
                            [hole[3:] + hole[:3]]) == reference
    permutation = np.random.default_rng(11).permutation(len(X))
    new_of = np.empty(len(X), dtype=int)
    new_of[permutation] = np.arange(len(X))
    renum = lambda c: [int(new_of[v]) for v in c]
    assert _fill_with_holes(X[permutation], renum(ring), [renum(c) for c in chains],
                            [renum(hole)]) == reference


def test_a_trace_placed_right_to_left():
    import underworld3 as uw
    from underworld3.utilities.place_surface import place_along_lines

    def placed(trace):
        box = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                cellSize=0.1)
        dm, _info = place_along_lines(box.dm, [trace], label="Fault", label_value=7)
        vS, vE = dm.getDepthStratum(0)
        X = dm.getCoordinatesLocal().array.reshape(-1, 2)[: vE - vS]
        return np.unique(np.round(X, 12), axis=0)

    fault = np.array([[0.25, 0.45], [0.70, 0.56]])
    assert np.array_equal(placed(fault[::-1]), placed(fault))
