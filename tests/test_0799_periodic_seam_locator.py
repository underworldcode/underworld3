"""Periodic seam: the locator must read PETSc's per-cell unwrapped chart.

A periodic ``DMPlex`` stores no vertex for the far side of the seam. For a box
of length ``Lx`` with ``nx`` elements the x vertices span ``[0, Lx - dx]``, and
the seam element's far vertex is the ``x = 0`` vertex, identified with
``x = Lx``. Its RAW coordinate chart therefore runs from ``Lx - dx`` back to
``0``: the cell looks like the whole domain. Everything built from that chart
is wrong — the seam cell's centroid sits at mid-domain, its half-spaces enclose
every point in its row, and the strip ``(Lx - dx, Lx]`` belongs to no cell.

PETSc keeps the corrected chart. ``DMLocalizeCoordinates`` (called by
``DMSetPeriodicity`` and by ``DMPlexCreateBoxMesh(periodic=...)``) stores a
per-cell copy of the seam cells' coordinates, unwrapped so each cell is
contiguous; ``DMGetCoordinatesLocalized`` reports it and
``DMPlexGetCellCoordinates`` returns it. ``DMLocatePoints`` and
``DMPlexComputeCellGeometryFEM`` already read it. The properties pinned here
are that the locator tables and the interpolation reference-coordinate solve
read it too:

1. ``points_in_domain`` accepts the strip, and gives its points the seam cell.
   Before, it reported them exterior — and ``Swarm.migrate`` deletes a marker
   it cannot place.
2. ``add_particles_with_coordinates`` accepts a marker in the strip, which goes
   through the same classification.
3. Interpolation in the strip reaches the a-priori P1 error of the field
   instead of clamping to the last raw vertex. The oracle is the analytic
   interpolation error of ``cos(pi x)`` on a cell of width ``h``,
   ``(pi^2 / 2) s (h - s)``, computed without ``uw.function.evaluate``.

A point beyond the period (``x > Lx``) is still rejected, so the fix is not
"accept everything near the seam".
"""

from enum import Enum

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

Lx, H, NX, NY = 2.0, 1.0, 40, 20
DX = Lx / NX


class PeriodicBdry(Enum):
    Bottom = 1
    Top = 3


@pytest.fixture(scope="module")
def periodic_box():
    uw.reset_default_model()
    dm = PETSc.DMPlex().createBoxMesh(
        faces=[NX, NY], lower=[0.0, 0.0], upper=[Lx, H],
        simplex=False, periodic=[True, False], interpolate=True,
    )
    mesh = uw.discretisation.Mesh(
        dm, degree=1, boundaries=PeriodicBdry,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.CARTESIAN,
        qdegree=3,
    )
    yield mesh
    uw.reset_default_model()


def _total(swarm):
    return uw.mpi.comm.allreduce(swarm.local_size, op=MPI.SUM)


def test_the_dm_carries_a_localized_chart(periodic_box):
    """The chart the fix reads has to be there, or the assertions below pass
    for the wrong reason."""
    dm = periodic_box.dm
    assert dm.getCoordinatesLocalized()

    raw_x = np.unique(np.round(np.asarray(periodic_box._coords)[:, 0], 10))
    assert raw_x.max() == pytest.approx(Lx - DX)

    section = dm.getCellCoordinateSection()
    coordinates = dm.getCellCoordinatesLocal()
    array = coordinates.getArray()
    seam = []
    for cell in range(*dm.getHeightStratum(0)):
        dof = section.getDof(cell)
        if dof:
            offset = section.getOffset(cell)
            block = np.asarray(array[offset:offset + dof]).reshape(-1, 2)
            seam.append(block)
    assert len(seam) == NY, "one seam cell per y row"
    for block in seam:
        assert block[:, 0].max() - block[:, 0].min() == pytest.approx(DX)


def test_the_strip_is_in_the_domain(periodic_box):
    mesh = periodic_box
    strip = np.column_stack([
        [Lx - DX + 1e-3, Lx - DX / 2, Lx - 1e-3, Lx],
        np.full(4, 0.5123),
    ])
    assert np.all(mesh.points_in_domain(strip, strict_validation=True))


def test_a_point_beyond_the_period_is_still_exterior(periodic_box):
    mesh = periodic_box
    pts = np.array([[Lx + 1e-3, 0.5123], [Lx + DX, 0.5123]])
    assert not np.any(mesh.points_in_domain(pts, strict_validation=True))


def test_strip_points_own_the_seam_cell(periodic_box):
    mesh = periodic_box
    together = np.column_stack([[Lx - DX + 1e-3, Lx - 1e-3, Lx],
                                np.full(3, 0.5123)])
    cells = mesh._robust_owning_cells(together)
    assert cells[0] >= 0
    assert len(set(cells.tolist())) == 1, "one cell owns the whole strip"


def test_the_last_normal_cell_keeps_its_own_points(periodic_box):
    """The seam cell's raw half-spaces used to enclose the last normal cell's
    points as well, so a point inside that cell was assigned to the seam."""
    mesh = periodic_box
    pts = np.column_stack([[Lx - DX - 1e-3, Lx - DX + 1e-3],
                           np.full(2, 0.5123)])
    cells = mesh._robust_owning_cells(pts)
    assert cells[0] >= 0 and cells[1] >= 0
    assert cells[0] != cells[1]


def test_markers_seed_and_survive_in_the_strip(periodic_box):
    mesh = periodic_box
    mesh.return_coords_to_bounds = None
    swarm = uw.swarm.Swarm(mesh)
    seeds = np.column_stack([[Lx - DX - 1e-3, Lx - DX + 1e-3, Lx - 1e-3],
                             [0.21, 0.22, 0.23]])
    swarm.add_particles_with_coordinates(seeds)
    assert _total(swarm) == 3, "the strip must be seedable"
    swarm.migrate()
    assert _total(swarm) == 3, "migrate must not delete a marker in the strip"


def test_interpolation_in_the_strip_reaches_the_p1_error(periodic_box):
    mesh = periodic_box
    field = uw.discretisation.MeshVariable("seam_f", mesh, 1, degree=1)
    field.array[:, 0, 0] = np.cos(np.pi * np.asarray(mesh._coords)[:, 0])

    xs = np.array([0.0, 1e-2, Lx - DX + 4e-3, Lx - DX + 1e-2, Lx - 1e-2, Lx])
    pts = np.column_stack([xs, np.full(len(xs), 0.5123)])
    values = np.asarray(uw.function.global_evaluate(field.sym, pts)).ravel()

    # The identified pair: x = 0 and x = Lx are one vertex.
    assert values[0] == pytest.approx(values[-1], abs=1e-14)

    for x, value in zip(xs[2:], values[2:]):
        offset = (x - (Lx - DX)) % DX
        bound = 0.5 * np.pi**2 * offset * (DX - offset)
        assert abs(value - np.cos(np.pi * x)) <= bound + 1e-4, (
            f"x = {x}: {value} vs {np.cos(np.pi * x)}, bound {bound}")


def test_the_fix_reaches_a_three_dimensional_box():
    """The interpolation helper's 3-D branch has no other test.

    Same construction one dimension up: a hex box periodic in x, where the
    reference-coordinate solve needs the triclinic corner permutation
    (PETSc's zToPlex3) rather than the 2-D one.
    """
    uw.reset_default_model()
    nx3 = 20
    dx3 = Lx / nx3
    dm = PETSc.DMPlex().createBoxMesh(
        faces=[nx3, 10, 10], lower=[0.0, 0.0, 0.0], upper=[Lx, H, H],
        simplex=False, periodic=[True, False, False], interpolate=True,
    )
    mesh = uw.discretisation.Mesh(
        dm, degree=1, boundaries=PeriodicBdry,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.CARTESIAN,
        qdegree=3,
    )

    strip = np.column_stack([
        [Lx - dx3 + 1e-3, Lx - dx3 / 2, Lx],
        np.full(3, 0.55),
        np.full(3, 0.55),
    ])
    assert np.all(mesh.points_in_domain(strip, strict_validation=True))
    beyond = np.column_stack([[Lx + 1e-3], [0.55], [0.55]])
    assert not np.any(mesh.points_in_domain(beyond, strict_validation=True))

    field = uw.discretisation.MeshVariable("seam_f3", mesh, 1, degree=1)
    field.array[:, 0, 0] = np.cos(np.pi * np.asarray(mesh._coords)[:, 0])
    xs = np.array([Lx - dx3 + 4e-3, Lx - 1e-2, Lx])
    pts = np.column_stack([xs, np.full(len(xs), 0.55), np.full(len(xs), 0.55)])
    values = np.asarray(uw.function.global_evaluate(field.sym, pts)).ravel()

    for x, value in zip(xs, values):
        offset = (x - (Lx - dx3)) % dx3
        bound = 0.5 * np.pi**2 * offset * (dx3 - offset)
        assert abs(value - np.cos(np.pi * x)) <= bound + 1e-4, (
            f"x = {x}: {value} vs {np.cos(np.pi * x)}, bound {bound}")
    uw.reset_default_model()
