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
