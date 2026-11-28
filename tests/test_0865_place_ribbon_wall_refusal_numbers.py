"""A ribbon whose cavity runs along the wall, with room for the cells between, is placed.

The fixture is an interior ribbon 0.1 from the outer wall of an annulus with cells of
0.05: the cavity around it reaches the wall (the check dates from #549 and #670). It
was refused, first with "with clearance to spare" alone and then with the cavity's
reach and the wall's distance. The wall's vertices are protected from the carve, so
the cavity can run along the wall and keep its edges and labels, and a band whose skin
is 0.3 or more of the wall's cells from it is now placed: here about 0.67 (0.0335 on
macOS, the same on Linux). The refusal left is for a sliver's gap (test_0904).
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.place_surface import place_fault_ribbon_2d

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def test_a_cavity_along_the_wall_is_placed_and_keeps_the_wall():
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.1,
                              refinement=1, qdegree=2)
    th, dip = np.radians(80.0), np.radians(35.0)
    top = 0.9 * np.array([np.cos(th), np.sin(th)])
    inward = -np.array([np.cos(th - dip), np.sin(th - dip)])
    trace = top + (0.05 * np.arange(7))[:, None] * inward

    placed, _info = place_fault_ribbon_2d(mesh, [("Fault", trace)], 0.1, margin_rings=1,
                                          clearance=0.7, split=False, mesher="ladder")

    dm = placed.dm
    vS, _vE = dm.getDepthStratum(0)
    eS, eE = dm.getDepthStratum(1)
    X = dm.getCoordinatesLocal().array.reshape(-1, 2)
    upper = [b for b in placed.boundaries if b.name == "Upper"][0]
    outer = [e for e in range(eS, eE) if dm.getSupportSize(e) == 1
             and (np.linalg.norm(X[[int(q) - vS for q in dm.getCone(e)]], axis=1) > 1 - 1e-6).all()]
    assert outer
    assert all(dm.getLabel("Upper").getValue(e) == upper.value for e in outer)
