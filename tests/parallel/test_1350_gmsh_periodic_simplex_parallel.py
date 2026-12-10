"""A periodic gmsh simplex mesh through the house .msh -> .h5 workflow, at np 2.

gmsh is the only way to a periodic simplex mesh here: PETSc's ``createBoxMesh``
refuses periodicity on simplex cells. The serial recipe (``test_0804``) imports
the ``.msh`` with ``createFromFile``, whose gmsh reader builds the localized
chart itself from the file's ``$Periodic`` section. That call cannot be run in
parallel from every rank — it does not complete — and having each rank import
and then call ``distribute`` gives every rank the full mesh, with the seam
markers duplicated. The route the mesh generators in ``meshing/cartesian.py``
use is:

1. rank 0 writes the ``.msh`` (gmsh runs there alone);
2. rank 0 converts it to ``.msh.h5`` (``_gmsh_to_h5``, ``discretisation_mesh.py``);
3. every rank loads and partitions in one step (``_from_plexh5``).

Step 3 is where periodicity is lost. PETSc's HDF5 viewer stores topology,
vertex coordinates and labels; it does not store the cell-wise chart
(``DMLocalizeCoordinates``' ``coordinates[1]``) or the periodicity metadata.
Measured here: after step 3 ``getCoordinatesLocalized()`` is False and
``DMSetPeriodicity`` was never called, while the merged seam topology is intact
(a seam vertex is shared by cells on both sides of the box). The periods have to
be re-declared, and two measured details decide whether the re-declaration
works:

* gmsh's ``$Periodic`` merge leaves the two corner seam vertices on the far
  sheet (``x = L`` exactly, the other 31 on ``x = 0``). PETSc's localization
  requires an anchor ``< Lstart + L``, so a vertex at ``L`` aborts it with
  "Anchor 1. out of bounds". Moving those vertices by one period — the same
  point modulo the period, no geometry change — lets the chart build.
* ``maxCell`` must exceed the longest real cell edge, not the nominal mesh
  size. At ``cellSize = 1/32`` the longest edge is 0.03214, so ``maxCell =
  1/32`` misreads an ordinary cell as seam-crossing and aborts with "Cell 3
  does not fit into the torus". ``2 * cellSize`` clears it.

Everything is asserted on gathered state, so every rank checks the same answer.

    mpirun -n 2 python -m pytest tests/parallel/test_1350_gmsh_periodic_simplex_parallel.py
"""

from enum import Enum

import gmsh
import numpy as np
import pytest
import sympy as sp
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw
from underworld3.discretisation.discretisation_mesh import (
    _from_plexh5,
    _gmsh_to_h5,
)
from underworld3.meshing._mesh_files import mesh_file_path, write_gmsh

pytestmark = [
    pytest.mark.mpi(min_size=2),
    pytest.mark.level_2,
    pytest.mark.tier_b,
    pytest.mark.timeout(300),
]

LX, H, CELL = 1.0, 1.0, 1.0 / 32.0

#: Longer than the longest real cell edge (0.03214), shorter than the seam gap
#: (0.97 at this resolution). See the module note.
MAXCELL = 2.0 * CELL

TAGS = {"Bottom": 1, "Right": 2, "Top": 3, "Left": 4}

#: gmsh reads the 16 entries row by row and applies the matrix to (x, y, z, 1),
#: so entry 3 is the +1-in-x translation identifying Right with Left.
TRANSLATION = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]  # fmt: skip

CARTESIAN = uw.coordinates.CoordinateSystemType.CARTESIAN

#: Four queries in the seam strip: two inside it, one on the last cell's inner
#: edge, one on the merged seam vertex itself.
STRIP = np.array(
    [
        [0.98, 0.5123],
        [0.999, 0.5123],
        [LX - CELL + 1e-3, 0.5123],
        [LX, 0.5123],
    ]
)

#: Six markers, two of them in the seam strip. Those two are the ones the
#: seeding path used to drop.
SEEDS = np.array(
    [
        [0.02, 0.30],
        [0.50, 0.30],
        [0.94, 0.30],
        [0.98, 0.30],
        [0.999, 0.30],
        [0.02, 0.70],
    ]
)


class Bdry(Enum):
    Bottom = 1
    Right = 2
    Top = 3
    Left = 4


def _write_gmsh_box(path):
    """Rank 0 builds the periodic box and writes it; returns the node count.

    The block mirrors the generators in ``meshing/cartesian.py``: gmsh runs on
    rank 0 alone, and the write goes through ``_mesh_files.write_gmsh`` so
    another process sharing the directory never reads a half-written file.
    The node count is what the merge is measured against: the DM holds fewer
    vertices than this when the ``$Periodic`` pairs were identified.
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("periodic_simplex")

    points = [
        gmsh.model.geo.add_point(x, y, 0.0, CELL)
        for x, y in ((0.0, 0.0), (LX, 0.0), (0.0, H), (LX, H))
    ]
    p1, p2, p3, p4 = points
    bottom = gmsh.model.geo.add_line(p1, p2, tag=TAGS["Bottom"])
    right = gmsh.model.geo.add_line(p2, p4, tag=TAGS["Right"])
    top = gmsh.model.geo.add_line(p4, p3, tag=TAGS["Top"])
    left = gmsh.model.geo.add_line(p3, p1, tag=TAGS["Left"])
    loop = gmsh.model.geo.add_curve_loop((bottom, right, top, left))
    surface = gmsh.model.geo.add_plane_surface([loop])
    gmsh.model.geo.synchronize()

    gmsh.model.mesh.setPeriodic(
        1, [TAGS["Right"]], [TAGS["Left"]], list(TRANSLATION))

    for name, curve in (
        ("Bottom", bottom), ("Right", right), ("Top", top), ("Left", left)
    ):
        group = gmsh.model.add_physical_group(1, [curve])
        gmsh.model.set_physical_name(1, group, name)
    gmsh.model.addPhysicalGroup(2, [surface], 999999)
    gmsh.model.setPhysicalName(2, 999999, "Elements")

    gmsh.model.mesh.generate(2)
    nodes = int(gmsh.model.mesh.getNodes()[0].size)
    write_gmsh(path)
    gmsh.finalize()
    return nodes


@pytest.fixture(scope="module")
def mesh_file():
    """Steps 1 and 2: rank-0 gmsh, then the collective conversion to h5.

    The name comes from ``mesh_file_path``, the generators' own helper, so the
    file lands where every rank of the job expects it and respects
    ``UW_MESH_CACHE_DIR``.
    """
    path = mesh_file_path("uw_1350_gmsh_periodic_simplex.msh")
    nodes = _write_gmsh_box(path) if uw.mpi.rank == 0 else None
    nodes = uw.mpi.comm.bcast(nodes, root=0)
    h5 = _gmsh_to_h5(
        path,
        markVertices=True,
        useRegions=True,
        useMultipleTags=True,
        comm=PETSc.COMM_WORLD,
    )
    return h5, nodes


def _load(h5):
    """Step 3: load and distribute in one step; the seam topology survives."""
    _, dm = _from_plexh5(h5, PETSc.COMM_WORLD, return_sf=True)
    return dm


def _declare_periods(dm):
    """Step 4: fold the far sheet and declare the periods, returning the count.

    The fold is a sheet choice, not a geometry change: a vertex at ``L`` and a
    vertex at ``0`` are the same point of a periodic direction, and the chart
    PETSc builds is what puts the seam cells back on the ``x = L`` side.
    """
    coords = dm.getCoordinatesLocal()
    array = coords.array.reshape(-1, dm.getCoordinateDim())
    far = np.abs(array[:, 0] - LX) < 1e-12
    array[far, 0] -= LX
    folded = uw.mpi.comm.allreduce(int(far.sum()), op=MPI.SUM)

    uw.cython.petsc_discretisation.petsc_dm_set_periodicity(
        dm, [MAXCELL, 0.0], [0.0, 0.0], [LX, -1.0])
    return folded


def _wrap(dm):
    return uw.discretisation.Mesh(
        dm,
        simplex=True,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=Bdry,
        coordinate_system_type=CARTESIAN,
        qdegree=3,
    )


def _mesh(h5):
    dm = _load(h5)
    _declare_periods(dm)
    return _wrap(dm)


def _seam_vertices_touching_both_sheets(dm):
    """Local vertices at ``x = 0`` that belong to a cell reaching ``x > 0.9``.

    That is what a merged seam means topologically: the vertex is shared by the
    cells on the right of the box and the cells on the left. Before the merge
    each sheet has its own vertex and no cell does this.
    """
    coords = dm.getCoordinatesLocal()
    section = dm.getCoordinateSection()
    vs, ve = dm.getDepthStratum(0)
    count = 0
    for vertex in range(vs, ve):
        xy = np.asarray(dm.getVecClosure(section, coords, vertex)).ravel()
        if abs(xy[0]) > 1e-12:
            continue
        for cell in dm.getSupport(vertex):
            cell_x = np.asarray(dm.getVecClosure(section, coords, cell)).reshape(-1, 2)[:, 0]
            if cell_x.max() > 0.9:
                count += 1
                break
    return count


def _local_marker_coordinates(swarm):
    """Every rank's markers, gathered in rank order."""
    local = np.asarray(swarm.coords)
    if local.size == 0:
        local = np.empty((0, 2))
    return np.vstack(uw.mpi.comm.allgather(local.reshape(-1, 2)))


# ---------------------------------------------------------------------------
# What the round trip keeps, and what it drops
# ---------------------------------------------------------------------------


def test_the_h5_round_trip_keeps_the_merge_and_drops_the_chart(mesh_file):
    """Topology and labels survive; the chart and the periods do not."""
    h5, nodes = mesh_file
    dm = _load(h5)

    vs, ve = dm.getDepthStratum(0)
    vertices = uw.mpi.comm.allreduce(ve - vs, op=MPI.SUM)
    assert vertices < nodes, (
        f"the file has {nodes} gmsh nodes and the DM {vertices} vertices: the "
        f"$Periodic pairs were not merged on the way through h5")

    seam = uw.mpi.comm.allreduce(_seam_vertices_touching_both_sheets(dm), op=MPI.SUM)
    assert seam > 0, (
        "no vertex at x = 0 is shared by a cell reaching x > 0.9: the seam "
        "identification is gone, so the mesh is not periodic at all")

    for name in TAGS:
        assert dm.getLabel(name) is not None, f"label {name} was dropped"

    # The reader built no chart. The periods are deliberately not asked for
    # before they are declared: with DMSetPeriodicity never called,
    # DMGetPeriodicity hands back NULL pointers and petsc4py dereferences them
    # (test_0804 pins that path).
    assert dm.getCoordinatesLocalized() is False, (
        "the h5 file carried a localized chart; this test's re-declaration "
        "step is no longer the thing being measured")


def test_declaring_the_periods_after_the_load_builds_the_chart(mesh_file):
    """After step 4 the DM answers both questions, and Mesh accepts it."""
    h5, _ = mesh_file
    dm = _load(h5)
    folded = _declare_periods(dm)

    # The fold's post-condition: no vertex is left on the far sheet, which is
    # what PETSc's anchor rule refuses. Two vertices are folded on this mesh
    # (the two corners gmsh left at x = L).
    array = dm.getCoordinatesLocal().array.reshape(-1, dm.getCoordinateDim())
    remaining = uw.mpi.comm.allreduce(
        int(np.sum(np.abs(array[:, 0] - LX) < 1e-12)), op=MPI.SUM)
    assert remaining == 0, (
        f"{remaining} vertices still sit at x = L (folded {folded})")

    assert dm.getCoordinatesLocalized() is True, (
        "DMLocalizeCoordinates refused the merged-topology seam cell")
    maxcell, lstart, length = dm.getPeriodicity()
    assert np.allclose(maxcell, [MAXCELL, 0.0])
    assert np.allclose(lstart, [0.0, 0.0])
    assert np.allclose(length, [LX, -1.0])

    # No RuntimeError: this DM is localized AND carries its periods, so the
    # guard that refuses a localized chart without them does not fire.
    mesh = _wrap(dm)
    assert mesh._periodic_chart is True
    assert mesh._periodic_lengths == (LX, 0.0)


# ---------------------------------------------------------------------------
# The seam strip, gathered across ranks
# ---------------------------------------------------------------------------


def test_the_strip_is_claimed_and_owned_by_exactly_one_rank(mesh_file):
    """Every rank is given the same strip; one rank claims and owns each point."""
    mesh = _mesh(mesh_file[0])

    inside = np.asarray(mesh.points_in_domain(STRIP, strict_validation=True), dtype=bool)
    owned = np.asarray(
        mesh._points_owned_here(STRIP, strict_validation=True), dtype=bool)
    claims = uw.mpi.comm.allgather(inside.tolist())
    owners = uw.mpi.comm.allgather(owned.tolist())

    for index, point in enumerate(STRIP):
        claiming = [rank for rank in range(uw.mpi.size) if claims[rank][index]]
        owning = [rank for rank in range(uw.mpi.size) if owners[rank][index]]
        assert len(claiming) == 1, (
            f"strip point {point.tolist()} claimed by ranks {claiming}")
        assert len(owning) == 1, (
            f"strip point {point.tolist()} owned by ranks {owning}")

    # A claim is containment up to the evaluation face tolerance, which in
    # parallel admits a few 1e-6 past a cell wall (measured: 3.2e-6 here, and
    # nothing at 1e-5). The probe therefore sits a cell past the period, where
    # only a locator that wrapped the query modulo L could claim it.
    # Containment, not only the claim: the claim falls back to the evaluation
    # face tolerance near a cell wall, so it is the weaker question. Every
    # strip point must be inside some rank's cell.
    cells = np.asarray(mesh._robust_owning_cells(STRIP), dtype=np.int64)
    located = uw.mpi.comm.allgather((cells >= 0).tolist())
    for index, point in enumerate(STRIP):
        holders = [rank for rank in range(uw.mpi.size) if located[rank][index]]
        assert holders, (
            f"strip point {point.tolist()} is in no rank's cells: the seam cell "
            f"chart is not there")

    # The face tolerance admits a few 1e-6 past a cell wall in parallel
    # (measured: 3.2e-6 claimed here, nothing at 1e-5), so the probe sits a
    # cell past the period, where only a locator that wrapped the query modulo
    # L could claim it.
    beyond = np.array([[LX + CELL, 0.5123], [LX + 0.1, 0.5123]])
    outside = np.asarray(mesh.points_in_domain(beyond, strict_validation=True))
    assert not np.any(uw.mpi.comm.allgather(outside.tolist())), (
        "a point past the period was claimed: the fix accepts near the seam")


def test_markers_seeded_into_the_strip_survive_migration(mesh_file):
    """Six markers, two in the strip: all six kept and each owned once."""
    mesh = _mesh(mesh_file[0])
    swarm = uw.swarm.Swarm(mesh)

    kept = swarm.add_particles_with_coordinates(SEEDS)
    seeded = uw.mpi.comm.allreduce(kept, op=MPI.SUM)
    assert seeded == len(SEEDS), (
        f"asked for {len(SEEDS)} markers, kept {seeded} (strip dropped)")

    swarm.migrate()
    after = uw.mpi.comm.allreduce(swarm.local_size, op=MPI.SUM)
    assert after == len(SEEDS), f"migrate kept {after} of {len(SEEDS)}"

    rows = np.round(_local_marker_coordinates(swarm), 9)
    assert len(np.unique(rows, axis=0)) == len(SEEDS), (
        f"markers are duplicated across ranks: {rows.tolist()}")


def test_a_marker_folded_past_the_seam_keeps_its_place(mesh_file):
    """Fold at the seam, advect across it, migrate: nothing is lost."""
    mesh = _mesh(mesh_file[0])
    mesh.return_coords_to_bounds = lambda c: np.column_stack(
        [c[:, 0] % LX, np.clip(c[:, 1], 0.0, H)])

    velocity = uw.discretisation.MeshVariable("Vadv", mesh, mesh.dim, degree=2)
    velocity.array[:, 0, 0] = 1.0
    velocity.array[:, 0, 1] = 0.0

    swarm = uw.swarm.Swarm(mesh)
    swarm.add_particles_with_coordinates(SEEDS)
    before = np.sort(_local_marker_coordinates(swarm)[:, 0])

    # 20 steps of 0.02 at u_x = 1: 0.4 of travel, so the markers seeded at
    # 0.94 and beyond cross the seam once and fold.
    for _ in range(20):
        swarm.advection(velocity.sym, 0.02)
    swarm.migrate()

    after_size = uw.mpi.comm.allreduce(swarm.local_size, op=MPI.SUM)
    assert after_size == len(SEEDS), (
        f"the seam crossing lost markers: {after_size} of {len(SEEDS)}")

    after = np.sort(_local_marker_coordinates(swarm)[:, 0])
    assert np.all((after >= 0.0) & (after <= LX)), (
        f"a folded marker left the box: {after.tolist()}")
    expected = np.sort(np.mod(before + 0.4, LX))
    assert np.allclose(after, expected, atol=5e-3), (
        f"markers did not translate across the seam: {before.tolist()} -> "
        f"{after.tolist()}, expected {expected.tolist()}")


# ---------------------------------------------------------------------------
# The mesh is periodic in the equation, not only on the labels
# ---------------------------------------------------------------------------


def test_a_localized_body_force_reaches_the_far_edge(mesh_file):
    """Couette cannot tell the two meshes apart; a blob at x = 0.02 can.

    With free-slip side walls only the near edge responds to a force blob near
    ``x = 0``. Measured on this geometry: the periodic answer leaves
    ``|u_x(0.95) - u_x(0.03)| = 0.033``, the walled box 0.221, and the two edges
    of a walled box respond at 0.93 and 0.71. The tolerance sits between them.
    """
    mesh = _mesh(mesh_file[0])
    velocity = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=1, continuous=True)
    stokes = uw.systems.Stokes(mesh, velocityField=velocity, pressureField=pressure)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.viscosity = 1.0

    x, y = mesh.X
    stokes.bodyforce = sp.Matrix(
        [100.0 * sp.exp(-((x - 0.02) ** 2 + (y - 0.5) ** 2) / (2 * 0.05 ** 2)), 0.0])

    stokes.add_dirichlet_bc([1.0, 0.0], "Top")
    stokes.add_dirichlet_bc([0.0, 0.0], "Bottom")
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-12
    stokes.solve(zero_init_guess=True)

    stations = np.array([[0.03, 0.5], [0.50, 0.5], [0.95, 0.5]])
    values = np.asarray(uw.function.global_evaluate(velocity.sym[0], stations)).ravel()
    spread = abs(values[2] - values[0])
    assert spread < 0.05, (
        f"the far edge does not feel the blob: u_x = {np.round(values, 5).tolist()}, "
        f"|right-left| = {spread:.5f} (walled box gives 0.221)")
    assert values[0] < 0.90, (
        f"the near edge answers like a walled box: u_x(0.03) = {values[0]:.5f} "
        f"(walled 0.933, periodic 0.807)")
