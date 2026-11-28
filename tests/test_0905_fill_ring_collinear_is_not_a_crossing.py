"""A straight run of a fill ring is not a crossing of the ring with itself.

Before meshing the fill around a ribbon the placement refuses a ring that crosses
itself. A ladder ribbon's rail is straight, and the ring runs along it through
several collinear points; two non-adjacent edges of that run have orientations of
exactly 0 and 5e-20 against each other, which the count read as opposite sides of a
crossing. An outcropping ribbon dipping 15 degrees was refused for it, at most of the
depths where its band crossed the wall ("the fill ring crosses itself 1 time(s)").

What is asserted: two disjoint collinear edges, the dumped ring's four rail points
and 2000 seeded random rails included, are not a crossing; a proper crossing still is,
a shallow one, one 1e-7 across and one at 1e-8 rad included; and
the ribbon that was refused is placed, its band on the wall, the wall's edges labelled
and the fault split.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.place_surface import _loop_self_crossings, place_fault_ribbon_2d

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

# four consecutive points of the refused ring, on the ribbon's rail (dip 15, k = 1)
# (full precision: the defect lives in the last bits)
RAIL = np.array([[0.006470476127563078, 0.9991481456572266],
                 [0.030618621784789787, 0.9926776695296636],
                 [0.0547667674420165, 0.9862071934021006],
                 [0.07891491309924321, 0.9797367172745376]])


def _closed(run, back):
    """The run, closed by a detour well away from it."""
    return np.vstack([run, back])


def test_a_straight_run_is_not_a_crossing():
    # every rotation of a straight run sampled at four points: whatever the
    # round-off, two of its edges are never a crossing
    for deg in range(0, 180, 7):
        t = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        n = np.array([-t[1], t[0]])
        run = np.array([0.1, 0.9]) + np.outer(np.arange(4) * 0.0249, t)
        back = run[-1] - 0.3 * n, run[0] - 0.3 * n
        assert _loop_self_crossings(_closed(run, back)) == 0, deg


def test_the_refused_rings_rail_is_not_a_crossing():
    back = np.array([[0.08, 0.90], [0.0, 0.90]])
    assert _loop_self_crossings(_closed(RAIL, back)) == 0


def test_a_proper_crossing_is_still_counted():
    bowtie = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=float)
    assert _loop_self_crossings(bowtie) == 1
    # a crossing at a shallow angle, far above the tolerance
    shallow = np.array([[0, 0], [1, 0.001], [1, 0], [0, 0.001]], dtype=float)
    assert _loop_self_crossings(shallow) == 1
    # the tolerance is relative to the edges: a bowtie 1e-7 across still crosses
    assert _loop_self_crossings(1e-7 * bowtie) == 1
    # and small: two unit edges crossing at their middles at 1e-8 rad
    d = 0.5e-8
    assert _loop_self_crossings(np.array([[0, 0], [1, 0], [1, d], [0, -d]])) == 1


def _rails(seed, n):
    """Straight runs of five points, as a ladder's rail, at random angles,
    spacings and places, each closed by a detour beside it."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        ang, h, c = rng.uniform(0, np.pi), rng.uniform(0.005, 0.05), rng.uniform(-1, 1, 2)
        t = np.array([np.cos(ang), np.sin(ang)])
        nrm = np.array([-t[1], t[0]])
        run = c + np.outer(np.arange(5) * h, t)
        yield np.vstack([run, run[-1] - 3 * h * nrm, run[0] - 3 * h * nrm])


def test_no_random_straight_run_is_a_crossing():
    # this seeded set held two false crossings for the bare sign test
    assert sum(_loop_self_crossings(ring) for ring in _rails(1, 2000)) == 0


def test_an_outcropping_ribbon_dipping_15_degrees_is_placed():
    base = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.4, cellSize=0.05,
                              refinement=1, qdegree=2)
    h, dip, th = 0.025, np.radians(15.0), np.radians(90.0)
    # built as the slab probe built it: cos(90 degrees) is 6e-17, not 0, and that
    # round-off is what put the rail's run onto both sides of itself
    r_hat = np.array([np.cos(th), np.sin(th)])
    t_hat = np.array([-np.sin(th), np.cos(th)])
    down = -np.cos(dip) * t_hat - np.sin(dip) * r_hat
    trace = (1.0 - h) * r_hat + (h * np.arange(7))[:, None] * down
    mesh, info = place_fault_ribbon_2d(base, [("Fault", trace)], 2 * h, margin_rings=2,
                                       clearance=0.3, split=True, mesher="ladder")
    dm = mesh.dm
    vS, vE = dm.getDepthStratum(0)
    eS, eE = dm.getDepthStratum(1)
    cS, _cE = dm.getHeightStratum(0)
    X = dm.getCoordinatesLocal().array.reshape(-1, 2)
    upper = [b for b in mesh.boundaries if b.name == "Upper"][0]
    outer = [e for e in range(eS, eE) if dm.getSupportSize(e) == 1
             and (np.linalg.norm(X[[int(q) - vS for q in dm.getCone(e)]], axis=1) > 1 - 1e-6).all()]
    assert outer and all(dm.getLabel("Upper").getValue(e) == upper.value for e in outer)
    on_wall = 0
    for c in np.flatnonzero(np.asarray(info["band"])):
        cl = dm.getTransitiveClosure(cS + int(c))[0]
        v = cl[(cl >= vS) & (cl < vE)] - vS
        on_wall += int((np.linalg.norm(X[v], axis=1) > 1 - 1e-6).any())
    assert on_wall > 0, "the band should reach the wall: an outcrop"
    assert "FaultPlus" in [b.name for b in mesh.boundaries]
