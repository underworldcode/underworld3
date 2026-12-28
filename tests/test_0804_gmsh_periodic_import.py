"""gmsh ``$Periodic`` import and the simplex seam strip.

Two gaps left by the tensor-cell seam fix of #1346/#1347:

1. **Construction.** PETSc's gmsh reader acts on a ``$Periodic`` section — it
   merges the identified nodes and localizes the chart — but never calls
   ``DMSetPeriodicity``. ``DMGetCoordinatesLocalized`` then reports ``True``
   while ``DMGetPeriodicity`` has NULL pointers, and petsc4py's array
   conversion segfaults. ``Mesh._refresh_periodic_chart`` now asks a small C
   helper (``DMPeriodicityIsSet_UW``; ``DMGetPeriodicity`` itself only copies
   pointers) and, when the metadata is absent, raises with the recipe instead
   of crashing. The recipe is: declare the periods on the DMPlex before
   wrapping it in ``Mesh``.

2. **Simplex strip.** The exact barycentric locator (``SimplexLocator``) read
   the raw vertex chart. At a periodic seam a vertex has two positions — the
   seam cell puts it at ``x = L``, its neighbour at ``x = 0`` — so a per-vertex
   array cannot describe the seam cell, and the strip ``(L - dx, L]`` was
   outside every raw cell. The locator now reads each cell's own chart
   (``Mesh._localized_cell_vertices``); ``points_in_domain`` and
   ``add_particles_with_coordinates`` keep markers there.

PETSc's ``createBoxMesh`` refuses periodicity on a simplex mesh
("Periodicity is not supported for simplex meshes"), so the simplex periodic DM
here comes from gmsh, which is what a user importing one has.
"""

import tempfile
from enum import Enum
from pathlib import Path

import gmsh
import numpy as np
import pytest
from petsc4py import PETSc

import underworld3 as uw

# Serial only: the assertions read this rank's own answer for a geometric
# strip. The tensor-cell np 2 property is
# tests/parallel/test_1347_periodic_seam_parallel.py; a simplex periodic DM
# cannot be built at np 2 in this PETSc (see the module note above).
pytestmark = [
    pytest.mark.level_1,
    pytest.mark.tier_b,
    pytest.mark.skipif(uw.mpi.size > 1, reason="serial geometric assertions"),
]

LX, H = 1.0, 1.0
CELL = 1.0 / 32.0
TAGS = {"Bottom": 1, "Right": 2, "Top": 3, "Left": 4}
# gmsh reads the 16 entries row by row and applies the matrix to (x, y, z, 1),
# so entry 3 is the +1-in-x translation that identifies Right with Left.
TRANSLATION = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]  # fmt: skip

CARTESIAN = uw.coordinates.CoordinateSystemType.CARTESIAN


class Bdry(Enum):
    Bottom = 1
    Right = 2
    Top = 3
    Left = 4


def _write_gmsh_box(path: Path, periodic: bool = True) -> Path:
    """The notebook's box, written to ``path`` (the probes' builder)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(path.stem)

    n = CELL
    p1 = gmsh.model.geo.add_point(0.0, 0.0, 0.0, n)
    p2 = gmsh.model.geo.add_point(LX, 0.0, 0.0, n)
    p3 = gmsh.model.geo.add_point(0.0, H, 0.0, n)
    p4 = gmsh.model.geo.add_point(LX, H, 0.0, n)
    bottom = gmsh.model.geo.add_line(p1, p2, tag=TAGS["Bottom"])
    right = gmsh.model.geo.add_line(p2, p4, tag=TAGS["Right"])
    top = gmsh.model.geo.add_line(p4, p3, tag=TAGS["Top"])
    left = gmsh.model.geo.add_line(p3, p1, tag=TAGS["Left"])
    loop = gmsh.model.geo.add_curve_loop((bottom, right, top, left))
    surface = gmsh.model.geo.add_plane_surface([loop])
    gmsh.model.geo.synchronize()

    if periodic:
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
    gmsh.write(str(path))
    gmsh.finalize()
    return path


def _wrapped_file():
    """A gmsh periodic .msh in a fresh temporary directory."""
    workdir = Path(tempfile.mkdtemp(prefix="uw3_gmsh_periodic_"))
    return _write_gmsh_box(workdir / "periodic.msh")


def _imported_plex(path: Path, declare_periods: bool = True) -> PETSc.DMPlex:
    """Read the .msh and do the label surgery the notebook does.

    ``declare_periods`` adds the ``DMSetPeriodicity`` metadata the reader
    omits; without it the DM carries a localized chart and no periods.
    """
    plex = PETSc.DMPlex().createFromFile(str(path))
    for name, tag in TAGS.items():
        plex.createLabel(name)
        label = plex.getLabel(name)
        index_set = plex.getStratumIS("Face Sets", tag)
        if index_set:
            label.insertIS(index_set, tag)
        else:
            plex.removeLabel(name)
    plex.removeLabel("Face Sets")
    if declare_periods:
        uw.cython.petsc_discretisation.petsc_dm_set_periodicity(
            plex, [CELL, 0.0], [0.0, 0.0], [LX, -1.0])
    return plex


def _wrap(plex: PETSc.DMPlex) -> uw.discretisation.Mesh:
    return uw.discretisation.Mesh(
        plex,
        simplex=True,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=Bdry,
        coordinate_system_type=CARTESIAN,
        qdegree=3,
    )


# ---------------------------------------------------------------------------
# Fix A: construction, with and without the periodicity metadata
# ---------------------------------------------------------------------------


def test_a_gmsh_periodic_dm_builds_only_with_declared_periods():
    """The full recipe: setPeriodic -> createFromFile -> declare -> wrap."""
    uw.reset_default_model()
    mesh = _wrap(_imported_plex(_wrapped_file(), declare_periods=True))

    assert mesh._periodic_chart is True
    assert mesh._periodic_lengths == (1.0, 0.0)
    for name in ("Top", "Bottom", "Left", "Right"):
        assert mesh.dm.getLabel(name) is not None, f"label {name} was dropped"

    strip = np.column_stack([
        [0.98, 0.999, LX - CELL + 1e-3, LX],
        np.full(4, 0.3),
    ])
    inside = np.asarray(mesh.points_in_domain(strip, strict_validation=True))
    assert np.all(inside), f"seam strip not interior: {inside.tolist()}"

    swarm = uw.swarm.Swarm(mesh)
    seeds = np.array([
        [0.02, 0.30], [0.50, 0.30], [0.94, 0.30],
        [0.98, 0.30], [0.999, 0.30], [0.02, 0.70],
    ])
    assert swarm.add_particles_with_coordinates(seeds) == len(seeds)
    swarm.migrate()
    assert swarm.local_size == len(seeds), "migrate dropped a seam marker"
    uw.reset_default_model()


def test_a_gmsh_periodic_dm_without_periods_raises_not_segfaults():
    """The absent-metadata path names the fix instead of dereferencing NULL."""
    uw.reset_default_model()
    plex = _imported_plex(_wrapped_file(), declare_periods=False)
    assert plex.getCoordinatesLocalized(), "precondition: the reader built the chart"
    with pytest.raises(RuntimeError) as raised:
        _wrap(plex)
    message = str(raised.value)
    assert "petsc_dm_set_periodicity" in message
    assert "DMSetPeriodicity" in message
    uw.reset_default_model()


# ---------------------------------------------------------------------------
# Fix B: the simplex strip
# ---------------------------------------------------------------------------


def test_a_periodic_simplex_strip_is_inside_the_domain():
    """Strip points are contained in the seam cell, and only inside the period."""
    uw.reset_default_model()
    mesh = _wrap(_imported_plex(_wrapped_file(), declare_periods=True))

    inside = np.array([LX - CELL + 1e-3, LX - CELL / 2, LX - 1e-3, LX])
    pts = np.column_stack([inside, np.full(inside.size, 0.5123)])
    assert np.all(mesh.points_in_domain(pts, strict_validation=True)), (
        "the simplex locator still loses the seam strip")

    # Every strip point is contained in some local cell (in an unstructured
    # triangulation the strip is not a single triangle, so not one cell).
    cells = mesh._robust_owning_cells(pts)
    assert np.all(cells >= 0)

    # Beyond the period is still exterior: the fix is not "accept near the seam".
    beyond = np.array([[LX + 1e-6, 0.5], [LX + CELL, 0.5]])
    assert not np.any(mesh.points_in_domain(beyond, strict_validation=True))
    uw.reset_default_model()


def test_markers_seeded_into_a_periodic_simplex_strip_are_kept():
    """Six markers, two in the strip: all six kept, and survive migration."""
    uw.reset_default_model()
    mesh = _wrap(_imported_plex(_wrapped_file(), declare_periods=True))

    seeds = np.array([
        [0.02, 0.30], [0.50, 0.30], [0.94, 0.30],
        [0.98, 0.30], [0.999, 0.30], [0.02, 0.70],
    ])
    swarm = uw.swarm.Swarm(mesh)
    kept = swarm.add_particles_with_coordinates(seeds)
    assert kept == len(seeds), f"asked {len(seeds)}, kept {kept} (strip dropped)"
    swarm.migrate()
    assert swarm.local_size == len(seeds), (
        f"migrate kept {swarm.local_size} of {len(seeds)}")
    uw.reset_default_model()


def test_interpolation_in_a_periodic_simplex_strip_reaches_the_p1_bound():
    """A periodic P1 field interpolates in the strip, not at a clamped vertex.

    The field is ``cos(2*pi*x)``, single-valued across the identified seam
    (``x = 0`` and ``x = L`` coincide), so a nodal assignment is well defined.
    A clamp to the last raw vertex would return the value there, which differs
    from the analytic value by up to 1.4e-2 in the strip; the P1 interpolation
    error on this mesh is 3.5e-3.
    """
    uw.reset_default_model()
    mesh = _wrap(_imported_plex(_wrapped_file(), declare_periods=True))

    field = uw.discretisation.MeshVariable("seam_periodic_f", mesh, 1, degree=1)
    field.array[:, 0, 0] = np.cos(
        2.0 * np.pi * np.asarray(field.coords)[:, 0])

    xs = np.array([0.0, LX - CELL + 1e-3, LX - CELL / 2, LX - 1e-3, LX])
    pts = np.column_stack([xs, np.full(xs.size, 0.5123)])
    values = np.asarray(uw.function.global_evaluate(field.sym, pts)).ravel()
    truth = np.cos(2.0 * np.pi * xs)
    report = ", ".join(
        f"x={x:.4f}: {v:.6f} vs {t:.6f}" for x, v, t in zip(xs, values, truth))
    assert np.allclose(values, truth, atol=6e-3), (
        "interpolation in the seam strip is clamped: " + report)
    # The identified pair is one vertex: the periodic field agrees there.
    assert values[0] == pytest.approx(values[-1], abs=1e-12)
    uw.reset_default_model()
