"""A ribbon beside a wall, at any rank count: the gathered path places it, the
seam-conforming path refuses it, and every rank agrees.

Seam-conforming, at np 3 with the top at 60 degrees on the annulus, one rank's
fill ring held a chord across the band and gmsh spun on it while the other ranks
waited; at np 2 the outcome depended on the partition. That path refuses a cavity
along the wall again, with the remedy, before any rank meshes; the gathered path,
the default, places it (tests/test_0904).

    mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_0904_place_ribbon_beside_the_wall_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.place_surface import place_fault_ribbon_2d

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(600)]

H = 0.025


@pytest.fixture(scope="module")
def annulus():
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.4, cellSize=2 * H,
                              refinement=1, qdegree=2)


def _trace(k, theta=60.0, dip=30.0):
    th, d = np.radians(theta), np.radians(dip)
    r_hat = np.array([np.cos(th), np.sin(th)])
    t_hat = np.array([-np.sin(th), np.cos(th)])
    down = -np.cos(d) * t_hat - np.sin(d) * r_hat
    return (1.0 - k * H) * r_hat + (H * np.arange(7))[:, None] * down


def _checks(mesh):
    """Every outer-wall edge keeps its label, and the fault's two sides hold
    as many facets as each other; counted over the ranks (owned edges only)."""
    dm = mesh.dm
    vS, vE = dm.getDepthStratum(0)
    eS, eE = dm.getDepthStratum(1)
    X = dm.getCoordinatesLocal().array.reshape(-1, 2)
    ghost = set()
    if uw.mpi.size > 1:                 # serially the point SF has no graph
        _n, leaves, _r = dm.getPointSF().getGraph()
        # Plex returns None for the leaves when the SF holds the identity (no
        # ghosts on this rank): that is "no ghosts", not "unknown"
        ghost = {int(p) for p in (leaves if leaves is not None else [])}
    value = {b.name: b.value for b in mesh.boundaries}
    unlabelled = 0
    # only labels the mesh has (the base has no fault): getValue on a label the
    # DM lacks dereferences a null handle
    walls = {w: 0 for w in ("Upper", "Lower") if dm.hasLabel(w)}
    sides = {s: 0 for s in ("FaultPlus", "FaultMinus") if dm.hasLabel(s)}
    for e in range(eS, eE):
        if e in ghost:
            continue
        v = [int(q) - vS for q in dm.getCone(e)]
        if dm.getSupportSize(e) == 1 and (np.linalg.norm(X[v], axis=1) > 1 - 2e-4).all():
            unlabelled += int(dm.getLabel("Upper").getValue(e) != value["Upper"])
        for side in sides:
            sides[side] += dm.getLabel(side).getValue(e) == value[side]
        for wall in walls:
            walls[wall] += dm.getLabel(wall).getValue(e) == value[wall]
    comm = uw.mpi.comm
    sides = {s: sides.get(s, 0) for s in ("FaultPlus", "FaultMinus")}
    return (comm.allreduce(unlabelled), {s: comm.allreduce(n) for s, n in sides.items()},
            {w: comm.allreduce(n) for w, n in walls.items()})


def _outcome(annulus, k, seams):
    try:
        placed, _info = place_fault_ribbon_2d(annulus, [("Fault", _trace(k))], 2 * H, margin_rings=2,
                              clearance=0.3, split=True, seams=seams,
                              # as the slab driver pairs them: the seam-conforming
                              # path takes the network mesher
                              mesher="ladder" if seams == "gather" else "network")
        unlabelled, sides, walls = _checks(placed)
        _u, _s, base_walls = _checks(annulus)
        out = (f"placed (wall unlabelled {unlabelled}, Plus {sides['FaultPlus']}, "
               f"Minus {sides['FaultMinus']}, walls {walls == base_walls})")
    except Exception as exc:     # noqa: BLE001 - compared across the ranks
        out = f"{type(exc).__name__}: {exc}"
    every = uw.mpi.comm.allgather(out)
    assert all(o == every[0] for o in every), every
    return every[0]


@pytest.mark.parametrize("k", [2.196, 2.5], ids=["gap0.31", "gap0.61"])
def test_the_gathered_path_places_it(annulus, k):
    out = _outcome(annulus, k, "gather")
    assert out.startswith("placed (wall unlabelled 0, ") and out.endswith("walls True)"), out
    fields = out[len("placed (wall unlabelled 0, "):-1].split(", ")
    plus, minus = (int(x.split()[-1]) for x in fields[:2])
    # the placement leaves every wall facet as the base had it, on both walls
    assert plus == minus > 0, out


@pytest.mark.parametrize("k", [2.196, 2.5], ids=["gap0.31", "gap0.61"])
def test_the_seam_conforming_path_refuses_it_before_meshing(annulus, k):
    out = _outcome(annulus, k, "conform")
    assert "seam-conforming path" in out and "seams='gather'" in out, out
