"""Periodic seam at np 2: strip points are claimed, owned once, and survive.

The locator reads PETSc's per-cell chart through two questions that are
COLLECTIVE: ``DMGetCoordinatesLocalized`` is an allreduce, and the first
``DMGetCellCoordinatesLocal`` runs a ``DMGlobalToLocal``. The locator runs on
rank-dependent paths — one rank builds its face tables while another skips
them — so asking them from there deadlocked at np 2 (both ranks waited in a
collective the other had already left, #1347 review). They are now answered
once, in ``Mesh._install_coords_array``, which every rank reaches.

This test is that property: uneven query batches (one rank holding all the
points, the other none, and then the same points on both), plus the swarm path
that depends on it. Assertions are on gathered state, so every rank checks the
same global answer.

    python scripts/mpi_supervisor.py --silence 300 -- \
        mpirun -n 2 python -m pytest --with-mpi \
        tests/parallel/test_1347_periodic_seam_parallel.py
"""

from enum import Enum

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b, pytest.mark.timeout(300)]

LX, H, NX, NY = 2.0, 1.0, 40, 20
DX = LX / NX

#: Two points inside the seam strip and one on the identified seam vertex.
STRIP = np.array(
    [
        [LX - DX + 1e-3, 0.5123],
        [LX - DX / 2, 0.5123],
        [LX, 0.5123],
    ]
)


class PeriodicBdry(Enum):
    Bottom = 1
    Top = 3


def _periodic_box():
    uw.reset_default_model()
    dm = PETSc.DMPlex().createBoxMesh(
        faces=[NX, NY], lower=[0.0, 0.0], upper=[LX, H],
        simplex=False, periodic=[True, False], interpolate=True,
    )
    return uw.discretisation.Mesh(
        dm, degree=1, boundaries=PeriodicBdry,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.CARTESIAN,
        qdegree=3,
    )


def _claim_report(rows):
    """Per query point: the ranks that were given it, claimed it, and own it."""
    given = [[] for _ in range(len(STRIP))]
    claimed_by = [[] for _ in range(len(STRIP))]
    owned_by = [[] for _ in range(len(STRIP))]
    for row in rows:
        for index, point in enumerate(row["points"]):
            if point is None:
                continue
            given[point].append(row["rank"])
            if row["claimed"][index]:
                claimed_by[point].append(row["rank"])
            if row["owned"][index]:
                owned_by[point].append(row["rank"])
    return given, claimed_by, owned_by


def _gather_batch(mesh, mine):
    """Classify ``mine`` on this rank and gather every rank's answer."""
    points = [STRIP.tolist().index(p) if p in STRIP.tolist() else None
              for p in mine.tolist()]
    claimed = np.asarray(
        mesh.points_in_domain(mine, strict_validation=True), dtype=bool).tolist()
    owned = np.asarray(
        mesh._points_owned_here(mine, strict_validation=True), dtype=bool).tolist()
    rows = uw.mpi.comm.allgather(
        {"rank": uw.mpi.rank, "points": points, "claimed": claimed, "owned": owned})
    return _claim_report(rows)


def test_an_uneven_batch_is_claimed_and_owned_once():
    """Each rank gets only the points it can claim: sizes differ, one is empty.

    A point handed to a rank whose domain does not contain it is claimed by
    nobody — that is the contract — so the batch here is built from each
    rank's own answer, and the empty-batch collective path is the one a rank
    with no strip cell takes.
    """
    mesh = _periodic_box()
    _, mine_claims, _ = _gather_batch(mesh, STRIP)
    mine = STRIP[[uw.mpi.rank in ranks for ranks in mine_claims]]
    given, claimed_by, owned_by = _gather_batch(mesh, mine)
    sizes = uw.mpi.comm.allgather(len(mine))
    assert sum(sizes) == len(STRIP), f"the batch is not a partition: {sizes}"
    assert min(sizes) == 0, f"no rank was left empty: {sizes}"
    for index in range(len(STRIP)):
        assert len(claimed_by[index]) == 1, (
            f"strip point {STRIP[index].tolist()} claimed by {claimed_by[index]} "
            f"(given to {given[index]})")
        assert len(owned_by[index]) == 1, (
            f"strip point {STRIP[index].tolist()} owned by {owned_by[index]}")


def test_the_same_batch_on_every_rank_is_owned_once():
    """The documented usage: every rank is given the same global array."""
    mesh = _periodic_box()
    given, claimed_by, owned_by = _gather_batch(mesh, STRIP)
    assert all(given), f"every rank must be given every point: {given}"
    for index in range(len(STRIP)):
        assert claimed_by[index], (
            f"strip point {STRIP[index].tolist()} claimed by no rank")
        assert len(owned_by[index]) == 1, (
            f"strip point {STRIP[index].tolist()} owned by {owned_by[index]}")


def test_markers_seeded_into_the_strip_survive_migration():
    mesh = _periodic_box()
    swarm = uw.swarm.Swarm(mesh)
    swarm.add_particles_with_coordinates(STRIP)
    seeded = uw.mpi.comm.allreduce(max(swarm.local_size, 0), op=MPI.SUM)
    assert seeded == len(STRIP), f"seeded {seeded} of {len(STRIP)}"
    swarm.migrate()
    kept = uw.mpi.comm.allreduce(max(swarm.local_size, 0), op=MPI.SUM)
    assert kept == len(STRIP), f"migrate kept {kept} of {len(STRIP)}"
    uw.reset_default_model()
