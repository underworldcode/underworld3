"""The sheet's wall refusal says how far the cavity reaches and how far the wall is.

A flat sheet 0.13 below the top wall of a unit box with cells of 0.11 is refused: its
cavity reaches the wall. The message used to say only "the sheet must clear the other
walls", which gave no hint that the sheet was more than a cell from the wall, or that
the cells' own size, not clearance, set the carve. The assertions are relations, not
one mesher's numbers.
"""

import re

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.place_surface import place_sheet

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def test_sheet_wall_refusal_gives_the_cavity_reach_and_the_wall_distance():
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.11,
        regular=False, qdegree=2)
    s = np.linspace(-0.2, 0.2, 5)
    pts = np.array([(0.5 + a, 0.5 + b, 0.87) for a in s for b in s])
    tris = []
    for i in range(4):
        for j in range(4):
            a, b, c, d = 5 * i + j, 5 * i + j + 1, 5 * (i + 1) + j, 5 * (i + 1) + j + 1
            tris += [(a, b, d), (a, d, c)]

    with pytest.raises(RuntimeError, match="reached the domain wall") as err:
        place_sheet(mesh.dm, pts, np.array(tris, dtype=np.int64), label="Fault")

    msg = str(err.value)
    m = re.search(r"the cavity reaches ([0-9.e+-]+) from the sheet, and the nearest "
                  r"wall vertex off the outcrop is ([0-9.e+-]+) from it", msg)
    assert m, msg
    reach, wall = float(m.group(1)), float(m.group(2))
    terms = [float(x) for x in re.findall(r"= ([0-9.e+-]+)", msg)]
    # the top wall's vertices are at z = 1 on any mesh, so the wall is 0.13 away;
    # the cavity reaches past it and past the carve, and the cells set the carve
    assert reach > wall, msg
    assert abs(wall - 0.13) < 1e-3, msg
    assert reach >= max(terms), msg
    assert "refine the mesh near it" in msg and "mesh units" in msg, msg
    assert "at least about" in msg and "a guide" in msg, msg
