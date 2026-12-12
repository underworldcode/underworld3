"""An interior ribbon close to a domain wall is placed; only a sliver's gap is refused.

A ribbon whose band ended a few cells below the wall was refused: the cavity around
the band reached the wall ("the volume must be interior, with clearance to spare"),
and the band did not reach the wall either, so it could not be an outcrop. On an
annulus with a ladder ribbon, every band whose highest corner lay between 0 and
about 2 cells below the wall was refused, at any dip and cell size; a slab model
lost the middle of its dip scan to it.

The wall's vertices are protected from the carve, so the cavity can run along the
wall and keep the wall's edges and labels. It is placed now, unless the gap between
the band's skin and the wall is below 0.3 wall cells, where the cells
filled in between would be slivers; that refusal gives the gap in cells.

The fixture is an annulus (inner radius 0.4) with one refinement, and a ribbon 2
cells wide on a 7-point trace a cell apart, dipping 30 degrees, its top k cells
below the outer wall, 2 margin rings, clearance 0.3, split. Asserted as relations:
the band does not touch the wall, every outer-wall edge keeps its label, the fault
is split, and the cells beside the wall are no worse than 0.8 of those of the same
ribbon placed deep (k = 6) on the same mesh. A box corner, where the cavity runs
along two walls, keeps both walls' labels and the corner vertex.
"""
import re

import numpy as np
import pytest

import underworld3 as uw
from mpi4py import MPI
from underworld3.utilities.place_surface import place_fault_ribbon_2d

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

DIP = np.radians(30.0)
R_HAT = np.array([0.0, 1.0])
T_HAT = np.array([-1.0, 0.0])
DOWN = -np.cos(DIP) * T_HAT - np.sin(DIP) * R_HAT


@pytest.fixture(scope="module", params=[0.05, 0.025], ids=["h0.025", "h0.0125"])
def annulus(request):
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.4, cellSize=request.param,
                              refinement=1, qdegree=2), request.param / 2


def _place(mesh, h, k):
    trace = (1.0 - k * h) * R_HAT + (h * np.arange(7))[:, None] * DOWN
    return place_fault_ribbon_2d(mesh, [("Fault", trace)], 2 * h, margin_rings=2,
                                 clearance=0.3, split=True, mesher="ladder")


def _band_gap_cells(h, k):
    """The band's highest corner below the outer circle, in nominal cells."""
    top = (1.0 - k * h) * R_HAT
    ext = top - 2 * h * DOWN
    rail = h * np.array([DOWN[1], -DOWN[0]])
    return (1.0 - max(np.linalg.norm(ext + rail), np.linalg.norm(ext - rail))) / h


def _angles(P):
    out = []
    for i in range(3):
        u, w = P[(i + 1) % 3] - P[i], P[(i + 2) % 3] - P[i]
        out.append(np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w),
                                                -1, 1))))
    return min(out)


def _inspect(mesh, info, on_wall_of, wall_labels, near):
    """Band cells on the wall, wall edges without their label, the smallest
    angle of the cells touching a wall near ``near``: reduced over the ranks
    (counts summed, the angle the least), so every rank asserts the same."""
    dm = mesh.dm
    vS, vE = dm.getDepthStratum(0)
    eS, eE = dm.getDepthStratum(1)
    cS, cE = dm.getHeightStratum(0)
    X = dm.getCoordinatesLocal().array.reshape(-1, 2)
    value = {b.name: b.value for b in mesh.boundaries}
    unlabelled = 0
    for e in range(eS, eE):
        if dm.getSupportSize(e) != 1:
            continue
        v = [int(q) - vS for q in dm.getCone(e)]
        for name in wall_labels:
            if on_wall_of[name](X[v]).all() and dm.getLabel(name).getValue(e) != value[name]:
                unlabelled += 1
    band_on_wall, smallest, smallest_all = 0, 180.0, 180.0
    band = np.asarray(info["band"])
    for c in range(cS, cE):
        cl = dm.getTransitiveClosure(c)[0]
        P = X[cl[(cl >= vS) & (cl < vE)] - vS]
        touches = any(on_wall_of[n](P).any() for n in wall_labels)
        if touches and band[c - cS]:
            band_on_wall += 1
        angle = _angles(P)
        smallest_all = min(smallest_all, angle)
        if touches and np.linalg.norm(P.mean(0) - near) < 0.3:
            smallest = min(smallest, angle)
    comm = uw.mpi.comm
    return (comm.allreduce(band_on_wall), comm.allreduce(unlabelled),
            comm.allreduce(smallest, op=MPI.MIN), "FaultPlus" in value,
            comm.allreduce(smallest_all, op=MPI.MIN))


OUTER = {"Upper": lambda P: np.linalg.norm(P, axis=1) > 1.0 - 1e-6}


@pytest.mark.parametrize("k", [2.5, 3.0, 3.5])
def test_a_band_two_cells_below_the_wall_is_placed_inside(annulus, k):
    mesh, h = annulus
    deep = _inspect(*_place(mesh, h, 6.0), OUTER, ["Upper"], R_HAT)
    band_on_wall, unlabelled, smallest, split, _all = _inspect(*_place(mesh, h, k), OUTER,
                                                               ["Upper"], R_HAT)
    assert band_on_wall == 0 and unlabelled == 0 and split
    assert smallest >= 0.8 * deep[2], (smallest, deep[2])


# just past the floor: 0.31 cells at h = 0.025 (k = 2.2) and 0.37 at h = 0.0125
# (k = 2.25). Placed at both sizes, so the floor is in cells, not mesh units; and
# no cell anywhere is a sliver (measured 22.5 and 24.3 degrees, against about 38
# for the deep placement)
JUST_PAST = {"h0.025": 2.2, "h0.0125": 2.25}


def test_a_band_just_past_the_floor_is_placed_without_slivers(annulus, request):
    mesh, h = annulus
    k = JUST_PAST[request.node.callspec.id]
    assert 0.3 < _band_gap_cells(h, k) < 0.4
    deep = _inspect(*_place(mesh, h, 6.0), OUTER, ["Upper"], R_HAT)
    band_on_wall, unlabelled, _smallest, split, smallest_all = _inspect(
        *_place(mesh, h, k), OUTER, ["Upper"], R_HAT)
    assert band_on_wall == 0 and unlabelled == 0 and split
    assert smallest_all >= 0.5 * deep[4], (smallest_all, deep[4])


def test_a_sliver_gap_is_refused_with_the_gap_in_cells(annulus):
    mesh, h = annulus
    k = 1.95
    with pytest.raises(RuntimeError, match="comes within") as err:
        _place(mesh, h, k)
    m = re.search(r"within ([0-9.]+) cells \(([0-9.e+-]+)\) of the domain wall at "
                  r"\([^)]*\), whose cells there are ([0-9.e+-]*[0-9])", str(err.value))
    assert m, str(err.value)
    cells, gap, h_wall = (float(x) for x in m.groups())
    # the reported gap against the band's corner below the circle (the wall's
    # chords sit inside it by about h^2/8, under 0.01 cells here)
    assert abs(cells - _band_gap_cells(h, k) * h / h_wall) < 0.05, (cells, err.value)
    assert 0 < cells < 0.3
    assert "further from the wall" in str(err.value) and "outcrop" in str(err.value)


def test_a_band_beside_a_box_corner_keeps_both_walls():
    h = 0.05
    box = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                            cellSize=h, regular=True)
    d = np.array([-1.0, -1.0]) / np.sqrt(2)
    top = np.array([1 - 2.5 * h, 1 - 2.5 * h])          # band corner 0.38 cells off both
    trace = top + (h * np.arange(7))[:, None] * d
    mesh, info = place_fault_ribbon_2d(box, [("Fault", trace)], 2 * h, margin_rings=2,
                                       clearance=0.3, split=True, mesher="ladder")
    walls = {"Top": lambda P: np.abs(P[:, 1] - 1) < 1e-9,
             "Right": lambda P: np.abs(P[:, 0] - 1) < 1e-9}
    band_on_wall, unlabelled, _smallest, split, _all = _inspect(mesh, info, walls,
                                                          ["Top", "Right"], np.array([1.0, 1.0]))
    dm = mesh.dm
    vS, vE = dm.getDepthStratum(0)
    X = dm.getCoordinatesLocal().array.reshape(-1, 2)
    ghost = set()
    if uw.mpi.size > 1:                 # serially the point SF has no graph
        _n, leaves, _r = dm.getPointSF().getGraph()
        ghost = {int(p) - vS for p in (leaves if leaves is not None else [])
                 if vS <= int(p) < vE}
    corner = [v for v in np.flatnonzero(np.linalg.norm(X - [1.0, 1.0], axis=1) < 1e-12)
              if int(v) not in ghost]
    assert band_on_wall == 0 and unlabelled == 0 and split
    # the corner vertex survives once, on whichever rank owns it
    assert uw.mpi.comm.allreduce(len(corner)) == 1


def test_a_ring_another_rank_still_holds_is_not_measured():
    # the gathered path should leave no shared vertex on a cavity ring; one that
    # does is refused rather than measured on part of the ring. This tests the
    # gate itself; it cannot pin the call site, since no real placement makes a
    # shared ring vertex
    from underworld3.utilities.place_surface import _refuse_a_partial_ring
    ring = [3, 4, 5, 9, 12]                  # 12 is a new (fill) vertex, past n_old
    shared = np.zeros(10, dtype=bool)
    _refuse_a_partial_ring(ring, shared, 10)
    shared[5] = True
    with pytest.raises(RuntimeError, match="does not cover the cavity ring"):
        _refuse_a_partial_ring(ring, shared, 10)
