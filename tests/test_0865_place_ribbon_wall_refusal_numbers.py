"""The ribbon's wall refusal says how far the cavity reaches and how far the wall is.

The fixture is an interior ribbon 0.1 from the outer wall of an annulus with cells of
0.05: the cavity around it reaches the wall, and the placement refuses it (the check
dates from #549 and #670). The message used to say only "with clearance to spare".
"""

import re

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.place_surface import place_fault_ribbon_2d

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def test_wall_refusal_gives_the_cavity_reach_and_the_wall_distance():
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.1,
                              refinement=1, qdegree=2)
    th, dip = np.radians(80.0), np.radians(35.0)
    top = 0.9 * np.array([np.cos(th), np.sin(th)])
    inward = -np.array([np.cos(th - dip), np.sin(th - dip)])
    trace = top + (0.05 * np.arange(7))[:, None] * inward

    with pytest.raises(RuntimeError, match="reached the domain wall") as err:
        place_fault_ribbon_2d(mesh, [("Fault", trace)], 0.1, margin_rings=1,
                              clearance=0.7, split=False, mesher="ladder")

    m = re.search(r"the cavity reaches ([0-9.e+-]+) from the band's skin and "
                  r"the nearest wall vertex is ([0-9.e+-]+) from it", str(err.value))
    assert m, str(err.value)
    reach, wall = float(m.group(1)), float(m.group(2))
    assert reach > wall
    assert (reach, wall) == (0.112, 0.0335)
