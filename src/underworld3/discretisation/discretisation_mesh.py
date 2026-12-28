from typing import Optional, Tuple, Union
from enum import Enum
from contextlib import contextmanager

import numbers
import os
import weakref
import threading
from mpi4py.MPI import Info
import numpy
import sympy
from sympy.matrices.expressions.blockmatrix import bc_dist
import sympy.vector
from petsc4py import PETSc
import underworld3 as uw

from underworld3.utilities._api_tools import Stateful
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities._utils import gather_data
from underworld3.utilities._io import _short_io_path
from underworld3.utilities.nd_array_callback import (
    fire_canonical_callbacks,
    register_collective_flush,
)

from underworld3.coordinates import CoordinateSystem, CoordinateSystemType

# from underworld3.cython import petsc_discretisation
import underworld3.cython
import underworld3.timing as timing

## Introduce these two specific types of coordinate tracking vector objects

from sympy.vector import CoordSys3D


class _SolverRegister:
    """The solvers built on a mesh, held weakly, in the order they were built.

    A mesh move or DM change marks each live solver for rebuild, and a
    snapshot captures its step state. A plain list kept every solver ever
    built on the mesh alive for as long as the mesh, with its SNES and its
    PETSc options (#1041). Like the model's own registries, it does not
    extend a solver's lifetime: a snapshot or transcript that names a
    dropped solver's state cannot be restored into it.
    """

    def __init__(self):
        self._solvers = weakref.WeakValueDictionary()
        self._count = 0

    def append(self, solver):
        self._solvers[self._count] = solver
        self._count += 1

    def __iter__(self):
        return iter(self._solvers.values())

    def __len__(self):
        return len(self._solvers)


@contextmanager
def _temporary_petsc_option(key, value):
    opts = PETSc.Options()
    try:
        old_value = opts.getString(key)
    except KeyError:
        old_value = None
    opts[key] = value
    try:
        yield
    finally:
        if old_value is None:
            opts.delValue(key)
        else:
            opts[key] = old_value


# The ``dm_plex_gmsh_*`` options configure how PETSc imports a Gmsh ``.msh``
# file (coordinate space dimension, label handling, …). They are GLOBAL on the
# PETSc options database and are *import-time scratch* — meaningful only for the
# single import that follows. A mesh constructor that sets one (notably the
# manifold-surface generators set ``dm_plex_gmsh_spacedim = 2``) and then raises
# before cleanup leaks it, and the stale option silently corrupts the NEXT gmsh
# import (e.g. a subsequent SphericalShell is read with spacedim=2 → a 2-D mesh
# in a 3-D cdim → a "cannot reshape" crash, or a corrupt cache). ``_from_gmsh``
# therefore clears the whole namespace after every import (see below).
_GMSH_IMPORT_OPTION_KEYS = (
    "dm_plex_gmsh_spacedim",
    "dm_plex_gmsh_multiple_tags",
    "dm_plex_gmsh_use_regions",
    "dm_plex_gmsh_mark_vertices",
)


def _clear_gmsh_import_options():
    """Remove all ``dm_plex_gmsh_*`` import-scratch options from the global
    PETSc options database (idempotent)."""
    opts = PETSc.Options()
    for key in _GMSH_IMPORT_OPTION_KEYS:
        try:
            if opts.hasName(key):
                opts.delValue(key)
        except Exception:
            pass


## Add the ability to inherit an Enum, so we can add standard boundary
## types to ones that are supplied by the users / the meshing module
## https://stackoverflow.com/questions/46073413/python-enum-combination


def extend_enum(inherited):
    def wrapper(final):
        joined = {}
        inherited.append(final)
        for i in inherited:
            for j in i:
                joined[j.name] = j.value
        return Enum(final.__name__, joined)

    return wrapper


@timing.routine_timer_decorator
def _gmsh_to_h5(
    filename,
    markVertices=False,
    useRegions=True,
    useMultipleTags=True,
    comm=None,
):
    """Convert a Gmsh file to PETSc HDF5 without loading the resulting DM.

    ``comm`` is the communicator the caller will build the mesh on. A caller on
    a one-rank communicator is converting on one rank alone, inside its own
    rank-0 block, so the closing barrier on the world communicator is skipped:
    no other rank would reach it. Such a caller orders its own write before the
    collective read that follows.
    """

    h5_filename = filename + ".h5"
    options = PETSc.Options()
    options["dm_plex_hash_location"] = None

    # This option allows objects to be in multiple physical groups
    # Rather than just the first one found.
    if useMultipleTags:
        options.setValue("dm_plex_gmsh_multiple_tags", True)
    else:
        options.setValue("dm_plex_gmsh_multiple_tags", False)

    # This is usually True because dmplex then contains
    # Labels for physical groups
    if useRegions:
        options["dm_plex_gmsh_use_regions"] = None

    else:
        options.delValue("dm_plex_gmsh_use_regions")

    # Marking the vertices may be necessary to constrain isolated points
    # but it means that the labels will have a mix of points, and edges / faces
    if markVertices:
        options.setValue("dm_plex_gmsh_mark_vertices", True)
    else:
        options.delValue("dm_plex_gmsh_mark_vertices")

    # this process is more efficient done on the root process and then distributed
    # we do this by saving the mesh as h5 which is more flexible to re-use later

    try:
        if uw.mpi.rank == 0:
            plex_0 = PETSc.DMPlex().createFromFile(filename, interpolate=True, comm=PETSc.COMM_SELF)

            plex_0.setName("uw_mesh")
            plex_0.markBoundaryFaces("All_Boundaries", 1001)

            # Write aside and rename, so ``filename + ".h5"`` never names a
            # half-written file. The name comes from the mesh PARAMETERS, so a
            # second process building the same geometry in this directory picks
            # the same one and would otherwise read what this one is still
            # writing (issue #563).
            # Imported here, not at module scope: the meshing package imports
            # this module, so a top-level import would close a cycle.
            from underworld3.meshing._mesh_files import _scratch_name

            scratch = _scratch_name(h5_filename)
            with _short_io_path(str(scratch)) as io_filename:
                viewer = PETSc.ViewerHDF5().create(io_filename, "w", comm=PETSc.COMM_SELF)
                viewer(plex_0)
                viewer.destroy()
            os.replace(scratch, h5_filename)
    finally:
        # The gmsh import options are import-time scratch — meaningful only for
        # the createFromFile above. Clear the whole namespace so a value set by
        # the caller for THIS import (notably ``dm_plex_gmsh_spacedim`` for a
        # manifold-surface generator) cannot leak into the next gmsh import and
        # silently produce a wrong-dimension mesh (e.g. a later SphericalShell
        # read as 2-D). Runs on success or failure.
        _clear_gmsh_import_options()

    # The barrier ensures every rank sees the complete atomically-renamed file.
    if comm is None or comm.getSize() > 1:
        uw.mpi.barrier()

    return filename + ".h5"


@timing.routine_timer_decorator
def _from_gmsh(
    filename,
    comm=None,
    markVertices=False,
    useRegions=True,
    useMultipleTags=True,
):
    """Read a Gmsh .msh file from `filename`.

    :kwarg comm: Optional communicator to build the mesh on (defaults to
        COMM_WORLD).
    """

    ## NOTE: - this should be smart enough to serialise the msh conversion
    ## and then read back in parallel via h5.  This is currently done
    ## by every gmesh mesh

    comm = comm or PETSc.COMM_WORLD
    h5_filename = _gmsh_to_h5(
        filename,
        markVertices=markVertices,
        useRegions=useRegions,
        useMultipleTags=useMultipleTags,
        comm=comm,
    )

    return _from_plexh5(h5_filename, comm, return_sf=True)


@timing.routine_timer_decorator
def _from_plexh5(
    filename,
    comm=None,
    return_sf=False,
):
    """Read a dmplex .h5 file from `filename` provided.

    comm: Optional communicator to build the mesh on (defaults to
    COMM_WORLD).
    """

    if comm == None:
        comm = PETSc.COMM_WORLD

    # resolved before _short_io_path changes into the file's directory: a
    # relative path resolved inside it names a file that does not exist
    source_file = os.path.realpath(filename)
    with _short_io_path(filename) as io_filename:
        viewer = PETSc.ViewerHDF5().create(io_filename, "r", comm=comm)
        h5plex = PETSc.DMPlex().create(comm=comm)
        h5plex.setName("uw_mesh")
        viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
        try:
            sf0 = h5plex.topologyLoad(viewer)
            # the file whose point numbering sf0 maps from: read_checkpoint
            # checks a variable file against it (#1310)
            sf0.setAttr("_uw_source_file", source_file)
            h5plex.coordinatesLoad(viewer, sf0)
            # DMPlexCoordinatesLoad restores the coordinates with their stored
            # block size but leaves the embedding dimension at the topological
            # one, so a manifold (triangles in three-space) came back with
            # cdim = 2 under three-component coordinates, and the coordinate
            # space rebuild then failed on a 576 != 384 length mismatch (#870).
            # Every rank must agree on cdim, so the block size is reduced.
            from mpi4py import MPI as _MPI
            loaded_cdim = comm.tompi4py().allreduce(
                int(h5plex.getCoordinatesLocal().getBlockSize()), op=_MPI.MAX)
            if loaded_cdim != h5plex.getCoordinateDim():
                h5plex.setCoordinateDim(loaded_cdim)
            h5plex.labelsLoad(viewer, sf0)
            h5plex.markBoundaryFaces("All_Boundaries", 1001)
        finally:
            viewer.popFormat()
            viewer.destroy()

    if not return_sf:
        return h5plex
    else:
        return sf0, h5plex


def _hierarchy_sidecar_name(mesh_filename):
    """Filename for the coarse hierarchy sidecar of a mesh checkpoint.

    The geometric-multigrid (FMG) hierarchy is persisted as a single extra
    single-DM HDF5 file holding the **coarsest** level beside the main mesh
    checkpoint — PETSc's ``HDF5_PETSC`` format does not support several
    DMPlex objects in one file. The intermediate coarse levels are rebuilt
    by refinement on reload, so only ``mymesh.hierarchy.L0.h5`` is ever
    written (the ``L0`` suffix names that coarsest level).
    """
    base, ext = os.path.splitext(mesh_filename)
    return f"{base}.hierarchy.L0{ext}"


# Name of the per-vertex reference-coordinate vector that ``Mesh.write`` stores
# in a refined mesh's checkpoint (#690). The reference position of a fine vertex
# is where refining the coarsest level puts it, before any refinement callback
# or mesh motion. That is what a reload rebuilds, so it pairs the file's
# vertices with the rebuilt ones exactly, however far the saved mesh has moved.
_REFERENCE_COORDINATES = "uw_reference_coordinates"


def _vertex_coordinates(dm):
    """Coordinates of ``dm``'s local vertices, one row per vertex in point order."""
    from underworld3.utilities._plex_topology import section_offsets

    cdim = dm.getCoordinateDim()
    vs, ve = dm.getDepthStratum(0)
    array = dm.getCoordinatesLocal().array_r
    offsets = section_offsets(dm.getCoordinateSection(), numpy.arange(vs, ve))
    return array[offsets[:, None] + numpy.arange(cdim)].reshape(-1, cdim)


def _holds_cell_coordinates(dm):
    """Does ``dm`` hold its coordinates cell by cell, as a periodic mesh does?"""
    cell_coordinates = dm.getCellCoordinatesLocal()
    return cell_coordinates is not None and bool(cell_coordinates.handle)


# A localized cell's chart differs from its raw coordinates by whole periods of
# the periodic directions: 0 or one period per vertex, nothing in between. The
# comparison is scaled by the CELL's own extent, never by the coordinate
# magnitude — on a box translated to x ~ 1e6 a relative-to-|x| tolerance calls a
# 2.0 shift "no change", the chart is skipped, and the seam bug returns (#1347
# review). The C reader (petsc_tools.c) applies the same rule with the same
# constant, because the two must agree on when to fall back.
_CHART_SHIFT_REL_TOL = 1e-9


def _is_chart_lattice_shift(shift, periods, tol):
    """Whether every vertex displacement is zero or a whole period.

    Parameters
    ----------
    shift : numpy.ndarray
        ``(n_vertices, cdim)``: the localized chart minus the raw coordinates.
    periods : sequence of float
        Each direction's period, 0.0 where the direction is not periodic.
    tol : float
        Absolute tolerance, scaled by the cell's extent by the caller.

    A chart fresh from ``DMLocalizeCoordinates`` moves only the vertices that
    fall outside the torus, and moves them by exactly one period; everything
    else stays where it was. Any other displacement means the vertex
    coordinates have moved since the chart was built — PETSc does not refresh
    the cell-wise copy on ``DMSetCoordinates`` — and both readers must fall
    back to the raw chart rather than classify against stale geometry.
    """
    for direction, period in enumerate(periods):
        magnitude = numpy.abs(shift[:, direction])
        if period > 0.0:
            ok = (magnitude <= tol) | (numpy.abs(magnitude - period) <= tol)
        else:
            ok = magnitude <= tol
        if not ok.all():
            return False
    return True


def _control_point_offset(base, coords):
    """A face-control-point offset that survives the coordinates' resolution.

    ``base`` is the geometric offset the caller wants (a fraction of a cell).
    It is raised to a few ulp of the largest coordinate magnitude when the mesh
    sits far from the origin, where ``base`` alone rounds away: at y ~ 1e9,
    eps(1e9) ~ 1e-7, so an absolute 1e-8 inner/outer pair collapses onto one
    point and the boundary sign test becomes a coin toss. Measured on a
    NON-periodic box at (1e6, 1e9): every interior point classified exterior.
    A no-op for a mesh near the origin, which is every mesh in the suite.
    """
    if not numpy.size(coords):
        return base
    magnitude = float(numpy.abs(coords).max())
    return max(base, 16.0 * numpy.finfo(float).eps * magnitude)


def _vertex_section_dm(dm, name):
    """Clone of ``dm`` whose local section holds ``cdim`` values on each vertex.

    Its local vector is laid out one row per vertex, in point order."""
    cdim = dm.getCoordinateDim()
    sdm = dm.clone()
    sdm.setName(name)
    section = PETSc.Section().create(comm=dm.getComm())
    section.setNumFields(1)
    section.setFieldComponents(0, cdim)
    section.setChart(*dm.getChart())
    for v in range(*dm.getDepthStratum(0)):
        section.setDof(v, cdim)
        section.setFieldDof(v, 0, cdim)
    section.setUp()
    sdm.setLocalSection(section)
    section.destroy()
    return sdm


def _load_reference_coordinates(filename, dm, sf):
    """Per-vertex reference coordinates saved with a refined mesh, or None.

    ``dm`` and ``sf`` are the DM loaded from ``filename`` and the SF from the
    file's points to it. Returns one row per local vertex of ``dm``, in point
    order. A file written before #690 was fixed has no such vector. Collective.
    """
    import h5py

    present = None
    if uw.mpi.rank == 0:
        with h5py.File(filename, "r") as fh:
            present = f"topologies/{dm.getName()}/dms/{_REFERENCE_COORDINATES}" in fh
    if not uw.mpi.comm.bcast(present, root=0):
        return None

    cdim = dm.getCoordinateDim()
    sdm = dm.clone()
    sdm.setName(_REFERENCE_COORDINATES)
    with _short_io_path(filename) as io_filename:
        viewer = PETSc.ViewerHDF5().create(io_filename, "r", comm=dm.getComm())
        viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
        try:
            lvec = underworld3.cython.petsc_discretisation.petsc_dmplex_load_local_vector(
                dm, viewer, sdm, sf, _REFERENCE_COORDINATES
            )
        finally:
            viewer.popFormat()
            viewer.destroy()
    section = sdm.getLocalSection()
    vs, ve = dm.getDepthStratum(0)
    offsets = numpy.array([section.getOffset(v) for v in range(vs, ve)], dtype=numpy.int64)
    reference = lvec.array_r[offsets[:, None] + numpy.arange(cdim)].reshape(-1, cdim).copy()
    lvec.destroy()
    sdm.destroy()
    return reference


def _rows_as_keys(rows):
    """View each row of an integer array as one opaque, sortable key."""
    rows = numpy.ascontiguousarray(rows, dtype=numpy.int64)
    return rows.view(numpy.dtype((numpy.void, 8 * rows.shape[1]))).ravel()


def _closure_vertex_rows(dm, vertex_ids):
    """Group ``dm``'s non-vertex points by (depth, closure size).

    Each point is keyed by the sorted ids (``vertex_ids``, indexed by vertex
    point minus the first vertex) of the vertices in its closure. In a
    conforming mesh these name an edge, face or cell uniquely. Returns
    ``{(depth, n): (points, rows)}``.
    """
    vs, ve = dm.getDepthStratum(0)
    groups = {}
    for depth in range(1, dm.getDepth() + 1):
        for p in range(*dm.getDepthStratum(depth)):
            closure = dm.getTransitiveClosure(p)[0]
            verts = closure[(closure >= vs) & (closure < ve)]
            groups.setdefault((depth, len(verts)), []).append(
                (p, numpy.sort(vertex_ids[verts - vs]))
            )
    return {
        key: (
            numpy.array([p for p, _ in entries], dtype=numpy.int64),
            numpy.array([row for _, row in entries], dtype=numpy.int64),
        )
        for key, entries in groups.items()
    }


def _match_file_points(loaded, sf0, rebuilt, reference):
    """Map every point of ``rebuilt`` to its point in a mesh file (#690).

    ``loaded`` is the fine DM read from the file, and ``sf0`` the SF from the
    file's points to it. ``rebuilt`` is the fine level the reload rebuilt by
    refining the coarse sidecar: the same mesh, numbered and distributed
    differently. ``reference`` holds the reference coordinates of ``loaded``'s
    vertices (one row per vertex), or None for a file written before they
    were saved; the saved coordinates then stand in for them.

    Vertices are matched by reference position; every other point by the file
    ids of its closure vertices. Returns ``(sf, saved)``: an SF from the file's
    points to ``rebuilt``'s points (the contract of the SF a plain reload
    composes), and the saved coordinates of ``rebuilt``'s vertices. Returns
    None on every rank if any point could not be matched. Collective.
    """
    from mpi4py import MPI
    from scipy.spatial import cKDTree

    comm = uw.mpi.comm
    exact = comm.allreduce(reference is not None, op=MPI.LAND)

    # File id of each loaded point: its root in sf0, numbered globally.
    nroots, ilocal, iremote = sf0.getGraph()
    root_offsets = numpy.concatenate(
        [[0], numpy.cumsum(comm.allgather(nroots))]
    ).astype(numpy.int64)
    iremote = numpy.asarray(iremote, dtype=numpy.int64).reshape(-1, 2)
    ps, pe = loaded.getChart()
    loaded_ids = numpy.full(pe - ps, -1, dtype=numpy.int64)
    if ilocal is None or len(ilocal) == 0:
        leaves = numpy.arange(len(iremote))
    else:
        leaves = numpy.asarray(ilocal)
    loaded_ids[leaves - ps] = root_offsets[iremote[:, 0]] + iremote[:, 1]

    vs, ve = loaded.getDepthStratum(0)
    saved = _vertex_coordinates(loaded)
    if reference is None:
        reference = saved
    vertex_ids = loaded_ids[vs - ps : ve - ps]

    # Every rank holds the whole vertex table, as the sidecar reload already
    # broadcast whole coordinate arrays. Shared vertices appear more than once.
    all_ids = numpy.concatenate(comm.allgather(vertex_ids))
    all_ref = numpy.concatenate(comm.allgather(reference))
    all_saved = numpy.concatenate(comm.allgather(saved))
    all_ids, first = numpy.unique(all_ids, return_index=True)
    all_ref, all_saved = all_ref[first], all_saved[first]

    # The rebuilt vertices sit at their reference positions (refinement of
    # the coarsest level, with no callback, not yet stamped).
    rvs, rve = rebuilt.getDepthStratum(0)
    rebuilt_ref = _vertex_coordinates(rebuilt)
    ok = bool(numpy.all(vertex_ids >= 0)) and len(all_ref) > 0
    if ok and len(rebuilt_ref):
        distance, nearest = cKDTree(all_ref).query(rebuilt_ref)
        if exact:
            extent = max(float(numpy.ptp(all_ref, axis=0).max()), 1.0)
            ok = float(distance.max()) <= 1.0e-8 * extent
        rebuilt_vertex_ids = all_ids[nearest]
        ok = ok and len(numpy.unique(rebuilt_vertex_ids)) == len(rebuilt_vertex_ids)
    else:
        nearest = numpy.zeros(len(rebuilt_ref), dtype=numpy.int64)
        rebuilt_vertex_ids = numpy.full(len(rebuilt_ref), -1, dtype=numpy.int64)

    # Every other point: by the file ids of its closure vertices.
    rps, rpe = rebuilt.getChart()
    rebuilt_ids = numpy.full(rpe - rps, -1, dtype=numpy.int64)
    rebuilt_ids[rvs - rps : rve - rps] = rebuilt_vertex_ids
    loaded_groups = _closure_vertex_rows(loaded, vertex_ids)
    rebuilt_groups = _closure_vertex_rows(rebuilt, rebuilt_vertex_ids)
    all_groups = comm.allgather(
        {k: (rows, loaded_ids[points - ps]) for k, (points, rows) in loaded_groups.items()}
    )
    for key, (points, rows) in rebuilt_groups.items():
        if not ok:
            break
        parts = [g[key] for g in all_groups if key in g]
        if not parts:
            ok = False
            break
        table = _rows_as_keys(numpy.concatenate([r for r, _ in parts]))
        table_ids = numpy.concatenate([i for _, i in parts])
        order = numpy.argsort(table)
        table, table_ids = table[order], table_ids[order]
        wanted = _rows_as_keys(rows)
        where = numpy.minimum(numpy.searchsorted(table, wanted), len(table) - 1)
        if not numpy.all(table[where] == wanted):
            ok = False
            break
        rebuilt_ids[points - rps] = table_ids[where]
    ok = ok and bool(numpy.all(rebuilt_ids >= 0))

    if not comm.allreduce(ok, op=MPI.LAND):
        return None

    owner = numpy.searchsorted(root_offsets, rebuilt_ids, side="right") - 1
    remote = numpy.stack([owner, rebuilt_ids - root_offsets[owner]], axis=1)
    sf = PETSc.SF().create(comm=rebuilt.getComm())
    sf.setGraph(
        nroots,
        numpy.arange(rps, rpe, dtype=PETSc.IntType),
        remote.astype(PETSc.IntType).ravel(),
    )
    sf.setUp()
    return sf, all_saved[nearest]


def _require_metric_remesher(what, cause=None):
    """Raise a plain error when this PETSc has no metric remesher (mmg, parmmg or
    pragmatic). ``what`` names the route. These routes are an external opt-in:
    conda-forge's PETSc has none, and without one PETSc fails deep inside
    DMAdaptMetric. Called when that PETSc call has failed, so that a DM whose
    adaptMetric is supplied otherwise (a test's stand-in) is not refused. Not
    collective (every rank reads the same build). ``cause`` is the PETSc error,
    which the RuntimeError is raised from."""
    if not any(PETSc.Sys.hasExternalPackage(p) for p in ("mmg", "parmmg", "pragmatic")):
        raise RuntimeError(
            f"{what} needs a PETSc built with a metric remesher (mmg, parmmg for "
            f"parallel 3-D, or pragmatic), an external opt-in that this PETSc (as "
            f"conda-forge's) does not have. Without one: mesh.adapt(metric, "
            f"max_levels=...) refines a base built with refinement>=1 into a child "
            f"mesh, uw.meshing.node_redistribution moves the nodes to a metric, and "
            f"refinement= builds a multigrid hierarchy.") from cause


def _mesh_coords_update_callback(array, change_context):
    """Setter callback for a mesh's canonical coordinate array.

    Routes every user write to ``mesh.X.coords`` through the full
    ``_deform_mesh`` geometry rebuild and bumps ``_mesh_version`` so
    registered swarms see the coordinate change. Installed by
    :meth:`Mesh._install_coords_array` — the ONE callback shared by all
    sites that (re)create the coordinate array (construction, submesh
    re-extraction, adaptation), so the teardown guard and the identity
    gate below cannot silently diverge between copies again.

    Verbosity is read from the owning mesh's ``_coords_callback_verbose``
    flag (set at install time).
    """
    mesh = array.owner
    if mesh is None:
        # This guard handles cases where the array is accessed during
        # object teardown (e.g. at application exit or during mesh
        # replacement), where the owning Python mesh object has already
        # been garbage collected but the NDArray proxy still exists.
        return

    # ``NDArray_With_Callback.__array_finalize__`` propagates this
    # callback (and the owner) to every view / fancy-index copy of the
    # coordinate array. Only the mesh's *canonical* coordinate array
    # represents an actual coordinate update; a derived sub-array (e.g.
    # a boundary subset built inside the tangent-slip / bounding-surface
    # / mover machinery) that merely inherited this callback must NOT
    # trigger a full-mesh deform. Identity-gate on the canonical
    # ``_coords`` — note this is NOT a size filter, so a genuinely
    # malformed full coordinate update still reaches ``_deform_mesh``
    # and surfaces loudly rather than being silently dropped.
    if array is not mesh._coords:
        return

    verbose = getattr(mesh, "_coords_callback_verbose", False)
    if verbose:
        uw.pprint(f"Mesh update callback - mesh deform")

    coords = array.reshape(-1, mesh.cdim)
    try:
        mesh._deform_mesh(coords, verbose=verbose)
    except Exception:
        # The user's write landed in the canonical array BEFORE this
        # callback ran. A rejected/failed deform must not leave
        # mesh.X.coords disagreeing with the DM — the guard's message
        # says the write "is rejected", so make that true by restoring
        # the canonical from the DM, then let the error surface.
        # (np.copyto bypasses callbacks; this restore must not re-fire.)
        dm_coords = mesh.dm.getCoordinatesLocal().array.reshape(-1, mesh.cdim)
        cached = numpy.asarray(mesh._coords).reshape(-1, mesh.cdim)
        if cached.shape == dm_coords.shape:
            numpy.copyto(cached, dm_coords)
        # else: the failure replaced the coordinate Vec at a different size
        # (mid-rebuild) — restoring is impossible and a broadcast error here
        # would mask the original exception (round-2 review).
        raise

    # This write reached the mesh without mesh.deform (which a mesh that carries no
    # variables yet allows). It may have moved a boundary off the surface declared
    # for it, so it releases the declarations as deform does.
    if not (getattr(mesh, "_in_remesh_transfer", False)
            or getattr(mesh, "_coord_mutation_depth", 0) > 0):
        mesh._release_bounding_surfaces(
            "the mesh coordinates were written directly since it was declared, so the "
            "boundary may no longer lie on it")
        # As in deform: points are returned to the boundary the mesh now has,
        # not to the constructor's circles or faces.
        mesh._geometry_deformed = True
        mesh._bnd_restore_cache = None

    # Increment mesh version to notify registered swarms of coordinate changes
    with mesh._mesh_update_lock:
        mesh._mesh_version += 1
        if verbose:
            uw.pprint(f"Mesh version incremented to {mesh._mesh_version}")

    return



def _compose_prolongations(fine, coarse):
    """The transfer ``fine @ coarse``, as COO triplets, in numpy alone.

    Composing two prolongations is a sparse matrix product, but not one that
    needs a sparse-matrix library: every row of a bisection prolongation holds
    one or two entries (an inherited vertex, or the average of two), so expanding
    each entry of ``fine`` through the matching rows of ``coarse`` and summing
    duplicates stays small and is the whole operation.

    ``fine`` maps the middle level to the fine one and ``coarse`` maps the coarse
    level to the middle, so the result maps coarse to fine.
    """
    f_rows, f_cols, f_vals = fine
    c_rows, c_cols, c_vals = coarse

    order = numpy.argsort(c_rows, kind="stable")
    cr, cc, cv = c_rows[order], c_cols[order], c_vals[order]

    start = numpy.searchsorted(cr, f_cols, side="left")
    stop = numpy.searchsorted(cr, f_cols, side="right")
    counts = stop - start
    if counts.sum() == 0:
        return (numpy.empty(0, dtype=numpy.int64),
                numpy.empty(0, dtype=numpy.int64), numpy.empty(0))

    # Gather every (fine entry, matching coarse entry) pair without a Python loop.
    total = int(counts.sum())
    offsets = numpy.repeat(numpy.cumsum(counts) - counts, counts)
    picks = numpy.repeat(start, counts) + (numpy.arange(total) - offsets)

    rows = numpy.repeat(f_rows, counts)
    cols = cc[picks]
    vals = numpy.repeat(f_vals, counts) * cv[picks]

    # A fine vertex can reach the same coarse vertex by more than one route, so
    # duplicates are summed rather than dropped — dropping them silently loses
    # part of the weight and the transfer stops being a partition of unity.
    key = rows * (int(cols.max()) + 1) + cols
    uniq, inverse = numpy.unique(key, return_inverse=True)
    summed = numpy.bincount(inverse, weights=vals, minlength=uniq.size)
    width = int(cols.max()) + 1
    return (uniq // width, uniq % width, summed)

def _is_rigid_rotation(mode, X):
    """Whether the sympy field ``mode`` of the coordinates ``X`` is a rigid rotation
    ``A (x - c)``: affine, with A antisymmetric and nonzero, and zero on its axis, so
    that ``A c = -mode(0)`` has a solution. A screw adds a part along the axis and has
    none. Checked numerically to a relative 1e-12, so a float coefficient with
    round-off asymmetry or an unsimplified constant is accepted."""
    grad = mode.jacobian(X)
    if grad.free_symbols:
        grad = sympy.simplify(grad)
    if grad.free_symbols:
        return False
    A = numpy.array(grad.evalf(), dtype=float)
    m0 = numpy.array(mode.subs(dict(zip(X, [0] * len(X)))).evalf(), dtype=float).ravel()
    scale = numpy.linalg.norm(A)
    if scale == 0.0 or numpy.linalg.norm(A + A.T) > 1.0e-12 * scale:
        return False
    centre = numpy.linalg.lstsq(A, -m0, rcond=None)[0]
    return bool(numpy.linalg.norm(A @ centre + m0)
                <= 1.0e-12 * scale * max(1.0, numpy.linalg.norm(centre)))


def _apply_refinement_callback(dm, refinement_callback):
    r"""Apply a refinement callback to a refined DM without letting it invert a cell.

    A refinement callback moves vertices of a freshly refined mesh, typically the new
    boundary vertices onto a curved boundary. Regular refinement subdivides every cell,
    so before the callback no cell is inverted. A vertex moved past its neighbours turns
    the cells between them inside out: on a concave wall, a snapped midpoint can overtake
    an interior vertex that is not snapped (#946). Of each cell the callback inverted,
    the vertex it moved furthest goes back where refinement placed it, until no cell is
    inverted. Returns the number put back, over all ranks, and this rank's mask of them
    (indexed like the DM's vertices): those vertices are not where the callback meant
    them to be.

    In parallel the copies of one vertex can disagree after the callback. A callback
    finds the vertices it moves through the labels a rank holds, and a rank can hold a
    shared vertex without holding every labelled facet around it. The copy that moved is
    the intended one, so every copy takes it before any cell is checked. Copies that
    moved agree, because the callback is a function of the vertex's position.

    Cells are checked when they are simplices of the coordinate dimension; a manifold
    mesh or a mesh of quadrilaterals or hexahedra is not checked. A callback that writes
    a non-finite coordinate raises. Collective: every rank sees the same verdicts.
    """
    from underworld3.utilities._plex_topology import closure_points, section_offsets

    dim, cdim = dm.getDimension(), dm.getCoordinateDim()
    refined = dm.getCoordinatesLocal().array.reshape(-1, cdim).copy()
    refinement_callback(dm)

    coordinates = dm.getCoordinatesLocal()
    moved_to = coordinates.array.reshape(-1, cdim).copy()
    moved = numpy.any(moved_to != refined, axis=1)
    shifts, _ = _sum_over_sharers(dm, numpy.where(moved[:, None], moved_to - refined, 0.0))
    movers, _ = _sum_over_sharers(dm, numpy.repeat(moved[:, None].astype(float), cdim, axis=1))
    movers = movers[:, 0]
    moved_to = numpy.where((movers > 0.0)[:, None],
                           refined + shifts / numpy.maximum(movers, 1.0)[:, None], refined)
    _, broken = _flag_on_every_sharer(dm, ~numpy.isfinite(moved_to).all(axis=1))
    if broken:
        raise RuntimeError(f"The refinement callback wrote non-finite coordinates at "
                           f"{broken} vertices.")

    total = 0
    vs, ve = dm.getDepthStratum(0)
    put_back = numpy.zeros(ve - vs, dtype=bool)
    if dim == cdim:
        cs, ce = dm.getHeightStratum(0)
        rows = section_offsets(dm.getCoordinateSection(), numpy.arange(vs, ve)) // cdim
        cells = closure_points(dm, numpy.arange(cs, ce), 0)
        if cells.shape[1] == dim + 1 and (cells >= 0).all():
            cells = rows[cells - vs]
        else:
            cells = numpy.empty((0, dim + 1), dtype=numpy.int64)

        def orientation(x):
            return numpy.sign(numpy.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]]))

        reference = orientation(refined)
        shift = numpy.linalg.norm(moved_to - refined, axis=1)
        held = numpy.zeros(len(refined), dtype=bool)
        while True:
            current = numpy.where(held[:, None], refined, moved_to)
            inverted = cells[orientation(current) != reference]
            reach = numpy.where(held[inverted], 0.0, shift[inverted])
            culprits = numpy.zeros(len(refined), dtype=bool)
            culprits[inverted[numpy.arange(len(inverted)), reach.argmax(axis=1)]] = True
            culprits, count = _flag_on_every_sharer(dm, culprits & ~held)
            if count == 0:
                break
            held |= culprits
        _, total = _flag_on_every_sharer(dm, held)
        moved_to = numpy.where(held[:, None], refined, moved_to)
        put_back = held[rows]

    coordinates.array[...] = moved_to.ravel()
    dm.setCoordinatesLocal(coordinates)
    return total, put_back


def _labels_holding_vertices(dm, vertices, names):
    """Those of the boundary labels ``names`` that hold, on any rank, one of the
    flagged ``vertices`` (a mask indexed like the DM's vertices). A label holds a
    vertex if it tags the vertex or a facet the vertex belongs to. ``names`` is the
    same sequence on every rank. Collective: every rank gets the same answer."""
    from mpi4py import MPI
    from underworld3.meshing.smoothing.graph import _pinned_mask

    local = numpy.array(
        [dm.hasLabel(name) and numpy.any(_pinned_mask(dm, (name,)) & vertices)
         for name in names], dtype=numpy.int32)
    anywhere = numpy.zeros_like(local)
    uw.mpi.comm.Allreduce(local, anywhere, op=MPI.MAX)
    return {name for name, held in zip(names, anywhere) if held}


def _facets_that_can_hold_the_nearest_point(pts, fpts, centroids, tree):
    """For each point, the facets (indices in ascending order) on which its nearest
    point over all facets ``fpts`` can lie. ``tree`` holds the facet ``centroids``.

    A facet's centroid lies on the facet, so the nearest point is no farther than
    the nearest centroid, at distance ``d1``. A facet holding a point that near has
    its centroid within ``d1 + reach``, where ``reach`` is the largest distance from
    a centroid to its facet's vertices. Exact: the nearest point taken over these
    facets, in ascending order, is the one taken over all of them, ties included."""
    reach = float(numpy.sqrt(((fpts - centroids[:, None, :]) ** 2).sum(axis=2).max()))
    candidates = [None] * len(pts)
    todo = numpy.arange(len(pts))
    k = min(16, len(fpts))
    while len(todo):
        d, idx = tree.query(pts[todo], k, sqr_dists=False)
        d = numpy.asarray(d, dtype=float).reshape(len(todo), k)
        idx = numpy.asarray(idx).reshape(len(todo), k)
        bound = d[:, :1] + reach
        complete = (d[:, -1] > bound[:, 0]) | (k == len(fpts))
        for row in numpy.flatnonzero(complete):
            candidates[todo[row]] = numpy.sort(idx[row][d[row] <= bound[row, 0]])
        todo = todo[~complete]
        k = min(2 * k, len(fpts))
    return candidates


def _corner_normals(fpts, normals, vertex_ids):
    """The outward normals of the boundary at its vertices and (in 3-D) its edges,
    from the facets ``fpts`` with outward unit ``normals`` and the global numbers
    ``vertex_ids`` of their vertices. Where several facets meet no one facet's
    normal decides the side of a point: beyond a corner, the vector from the corner
    to the point can lie along one wall, square to the other's normal. The normal
    at a vertex is the angle-weighted sum of the normals of the facets meeting
    there, and at an edge the sum of the two facets sharing it; the sign of a
    point's offset from its nearest boundary point along it is the side of the
    boundary the point is on, at a convex corner and at a reentrant one alike
    (Baerentzen and Aanaes, IEEE TVCG 11, 2005). Facets meet where they share a
    vertex's global number.

    Returns ``(vid, verts, vertex_normal, edge_key, edge_normal)``: each facet's
    vertices as indices into ``verts``, the vertices, their unit normals, the
    sorted keys of the edges and the edges' unit normals (empty in 2-D). Built
    with the gathered facets and cached with them."""
    nf, nv, cdim = fpts.shape
    numbers, vid = numpy.unique(vertex_ids.ravel(), return_inverse=True)
    vid = vid.reshape(nf, nv)
    verts = numpy.empty((len(numbers), cdim))
    verts[vid.ravel()] = fpts.reshape(-1, cdim)

    # the facets meeting at a vertex, each weighted by its angle there (in 2-D
    # every angle is the same)
    vertex_normal = numpy.zeros((len(verts), cdim))
    for k in range(nv):
        if cdim == 2:
            weight = numpy.ones(nf)
        else:
            e1 = fpts[:, (k + 1) % 3] - fpts[:, k]
            e2 = fpts[:, (k + 2) % 3] - fpts[:, k]
            cos = (numpy.einsum("ij,ij->i", e1, e2)
                   / (numpy.linalg.norm(e1, axis=1) * numpy.linalg.norm(e2, axis=1)))
            weight = numpy.arccos(numpy.clip(cos, -1.0, 1.0))
        numpy.add.at(vertex_normal, vid[:, k], weight[:, None] * normals)
    vertex_normal /= numpy.linalg.norm(vertex_normal, axis=1)[:, None]

    if cdim == 3:
        # the two facets that share each edge
        pairs = numpy.sort(numpy.concatenate(
            [vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [0, 2]]]), axis=1)
        edges, eid = numpy.unique(pairs, axis=0, return_inverse=True)
        edge_normal = numpy.zeros((len(edges), 3))
        numpy.add.at(edge_normal, eid.ravel(), numpy.tile(normals, (3, 1)))
        edge_normal /= numpy.linalg.norm(edge_normal, axis=1)[:, None]
        edge_key = edges[:, 0] * len(verts) + edges[:, 1]
    else:
        edge_key = numpy.empty(0, dtype=numpy.int64)
        edge_normal = numpy.empty((0, cdim))
    return vid, verts, vertex_normal, edge_key, edge_normal


def _outward_normals_at_nearest_points(closest, normals, corners, found, span):
    """The outward normals for the side test of points against their nearest
    boundary points ``closest``. Each lies on facet ``found``, in the span of the
    facet's vertices marked in ``span``, as the nearest-point search decides it
    from the region of the facet that holds the point: all of them inside the
    facet, two on an edge, one at a vertex. ``normals`` are the facets' outward
    unit normals and ``corners`` what :func:`_corner_normals` built from them.
    Returns the nearest points and the normals.

    Inside a facet the normal is that facet's; on an edge or at a vertex it is the
    edge's or the vertex's (:func:`_corner_normals`). The vertex itself is
    returned as the nearest point there, so the restore moves the point off every
    wall meeting at it."""
    vid, verts, vertex_normal, edge_key, edge_normal = corners
    closest = closest.copy()
    nvec = normals[found].copy()
    held_by = span.sum(axis=1)

    rows = numpy.flatnonzero(held_by == 1)
    which = vid[found[rows], numpy.argmax(span[rows], axis=1)]
    closest[rows] = verts[which]
    nvec[rows] = vertex_normal[which]

    rows = numpy.flatnonzero(held_by == 2) if len(edge_key) else numpy.empty(0, dtype=int)
    if len(rows):
        ends = numpy.sort(vid[found[rows]][span[rows]].reshape(-1, 2), axis=1)
        nvec[rows] = edge_normal[numpy.searchsorted(
            edge_key, ends[:, 0] * len(verts) + ends[:, 1])]
    return closest, nvec


def _sum_over_sharers(dm, values):
    """The sum, over every rank's copy of each vertex, of ``values``, an array indexed
    like the local coordinate array; each copy gets the sum. Also returns how many
    vertices have a nonzero sum, over all ranks. Collective."""
    cdm = dm.getCoordinateDM()
    cdim = dm.getCoordinateDim()
    local, glob = cdm.createLocalVec(), cdm.createGlobalVec()
    local.array[...] = numpy.asarray(values, dtype=float).ravel()
    glob.set(0.0)
    cdm.localToGlobal(local, glob, addv=PETSc.InsertMode.ADD_VALUES)
    marks = glob.duplicate()
    marks.array[...] = numpy.repeat(
        numpy.any(glob.array.reshape(-1, cdim) != 0.0, axis=1).astype(float), cdim)
    count = int(round(marks.sum() / cdim))
    marks.destroy()
    cdm.globalToLocal(glob, local, addv=PETSc.InsertMode.INSERT_VALUES)
    summed = local.array.reshape(-1, cdim).copy()
    local.destroy()
    glob.destroy()
    return summed, count


def _flag_on_every_sharer(dm, flags):
    """A vertex flagged on any rank that holds it, flagged on every rank that holds it,
    and the global number of flagged vertices. ``flags`` is indexed like the rows of
    the local coordinate array. Collective."""
    cdim = dm.getCoordinateDim()
    summed, count = _sum_over_sharers(dm, numpy.repeat(flags[:, None].astype(float), cdim, axis=1))
    return summed[:, 0] > 0.0, count


class Mesh(Stateful, uw_object):
    r"""
    Unstructured mesh with PETSc DMPlex backend.

    The Mesh class provides the spatial discretisation for finite element
    computations. It wraps PETSc's DMPlex for unstructured mesh management,
    supporting various cell types (triangles, quadrilaterals, tetrahedra,
    hexahedra) and coordinate systems.

    Parameters
    ----------
    plex_or_meshfile : PETSc.DMPlex or str
        Either a PETSc DMPlex object or path to a mesh file (gmsh, exodus).
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    simplex : bool, optional
        True for simplicial elements (triangles/tets), False for quads/hexes.
    coordinate_system_type : CoordinateSystemType, optional
        Coordinate system for vector calculus (Cartesian, cylindrical, etc.).
    qdegree : int, optional
        Quadrature degree for numerical integration (default 2).
    boundaries : list of NamedTuple, optional
        Boundary region definitions with names and values.
    boundary_normals : dict, optional
        Outward normal vectors for each boundary.
    units : str or pint.Unit, optional
        Deprecated and ignored (DeprecationWarning). Mesh coordinate units
        always come from the model's reference quantities
        (``model.set_reference_quantities``); query them via ``mesh.units``.
    verbose : bool, optional
        Print mesh construction information.

    Examples
    --------
    Meshes are typically created via the meshing module::

        >>> mesh = uw.meshing.UnstructuredSimplexBox(
        ...     minCoords=(0, 0), maxCoords=(1, 1), cellSize=0.1
        ... )
        >>> T = mesh.add_variable("T", vtype=uw.VarType.SCALAR)

    See Also
    --------
    underworld3.meshing : Mesh generation utilities.
    underworld3.discretisation.MeshVariable : Field variables on meshes.
    """

    mesh_instances = 0

    @timing.routine_timer_decorator
    def __init__(
        self,
        plex_or_meshfile,
        degree=1,
        simplex=True,
        coordinate_system_type=None,
        qdegree=2,
        markVertices=None,
        useRegions=None,
        useMultipleTags=None,
        filename=None,
        refinement=None,
        refinement_callback=None,
        coarsening=None,
        coarsening_callback=None,
        return_coords_to_bounds=None,
        boundaries=None,
        boundary_normals=None,
        name=None,
        units=None,
        verbose=False,
        *args,
        _preserve_partition=False,
        **kwargs,
    ):
        Mesh._require_straight_sided_cells(degree, plex_or_meshfile)

        self.instance = Mesh.mesh_instances
        Mesh.mesh_instances += 1

        # Building a mesh is collective over its DM's communicator, so it is
        # where the PETSc objects of meshes dropped since the last one are
        # destroyed in parallel. A file is read on the communicator the
        # reader below takes (``comm=``, else COMM_WORLD).
        from underworld3.mpi import _free_petsc_garbage
        _free_petsc_garbage(plex_or_meshfile.getComm()
                            if isinstance(plex_or_meshfile, PETSc.DM)
                            else kwargs.get("comm", PETSc.COMM_WORLD))

        # Coordinate units come from the model (not a user parameter):
        # the model owns the unit system so all meshes and variables agree.
        import underworld3 as uw

        model = uw.get_default_model()

        # Deprecated 2026-07 (WA-23/WC-11, units-family ruling D7): the
        # `units=` kwarg was always ignored in favour of the model units;
        # now it says so.
        if units is not None:
            import warnings

            warnings.warn(
                f"The 'units' mesh-constructor parameter is deprecated and "
                f"ignored. Mesh coordinates use the model's units "
                f"('{model.get_coordinate_unit()}', set via "
                "model.set_reference_quantities). Remove the argument.",
                DeprecationWarning,
                stacklevel=3,
            )

        # Set units from model
        self.units = model.get_coordinate_unit()

        # Lock model units now that a mesh has been created
        # This prevents changing reference quantities after mesh exists
        model._lock_units()

        # === LENGTH SCALE FOR NON-DIMENSIONALIZATION ===
        # The length scale is IMMUTABLE after mesh creation to ensure
        # synchronization with all spatial operators (grad, div, curl)
        self._derive_length_scale_from_model(model)

        # Mesh coordinate version tracking for swarm coordination
        self._mesh_version = 0
        # Committed moves of the geometry (mesh.deform and every mover): what a FAC
        # patch was built on (#1017). Not _mesh_version, which a snapshot restore
        # checks, so a mover leaves a snapshot restorable. A restore does not count:
        # it puts the coarse levels back with this mesh, and the patch built before
        # the move applies again.
        self._move_version = 0
        # The vertex coordinates the mesh was made with, and whether
        # _deform_mesh has run since: the geometry its cells' parents on the
        # level below are read on (fault_mg.reference_vertices, #1091). Taken
        # by _record_as_built when the mesh is built. The flag is set by a
        # call that restores or repeats the coordinates too (a reload's stamp,
        # ephemeral_coords).
        self._as_built_vertices = None
        self._moved_since_built = False
        # The vertex coordinates the transfers to the level below are built
        # on once the mesh has moved (fault_mg.as_built_nodes): the as-built
        # ones, or those a relax of the mesh where it was made left
        # (_record_transfer_geometry).
        self._transfer_vertices = None
        # For a mesh made on a moved one: the pair (level, vertices), its
        # vertices in the geometry of that level (addon_partition.inherit_provenance).
        self._addon_reference = None
        # The coarse levels of a refined hierarchy move with the finest level
        # (_move_coarse_levels_with_the_finest): each coarse level's map from its
        # vertices to the finest level's, its vertices as built (both taken on
        # the first call), and the finest geometry version they last followed.
        self._refined_hierarchy = False
        self._coarse_vertex_maps = None
        self._coarse_built_vertices = None
        self._coarse_levels_at_version = None
        self._registered_swarms = weakref.WeakSet()
        self._registered_surfaces = weakref.WeakSet()  # Surfaces using this mesh
        # surface variables with a proxy here, held strongly in creation order
        self._surface_variables = []
        # surfaces with distance fields here, held strongly in creation order
        self._distance_surfaces = []
        self._registered_submeshes = weakref.WeakSet()  # Submeshes from extract_region
        self._registered_children = weakref.WeakSet()    # SBR refinement children from adapt()

        # _mesh_update_lock: Re-entrant lock to coordinate mesh deformation.
        # Held by mesh_update_callback during _deform_mesh(). Checked by
        # MeshVariable callbacks (blocking=False) to skip PETSc sync during
        # sensitive coordinate changes.
        self._mesh_update_lock = threading.RLock()

        name, boundaries, coordinate_system_type, regions = self._load_dm_from_file(
            plex_or_meshfile,
            boundaries,
            coordinate_system_type,
            markVertices,
            useRegions,
            useMultipleTags,
            verbose,
            kwargs,
        )

        self._patch_boundary_enum(
            plex_or_meshfile, boundaries, boundary_normals, regions, filename
        )

        ## ---
        ## Note - coarsening callback is tricky because the coarse meshes do not have the labels
        ##

        self.refinement_callback = refinement_callback
        self.coarsening_callback = coarsening_callback
        self.name = name
        self.sf1 = None
        # The mesh-specific ANALYTIC restore (radial on an annulus/sphere, box faces on a
        # Cartesian box). Valid only while the boundary still has the shape the closure
        # was written for: it is captured at construction with the ORIGINAL radii/extent.
        # Once the geometry is deformed (a moving free surface) it is silently wrong — the
        # true boundary is no longer that surface — so `return_coords_to_bounds` switches
        # to the general facet-based restore. See the property below.
        self._analytic_return_coords_to_bounds = return_coords_to_bounds
        self._geometry_deformed = False
        self._bnd_restore_cache = None
        # Boundary labels whose vertices refinement had to leave off the surface
        # its callback moves them to (set by _build_refined_hierarchy).
        self._refinement_left_off_surface = frozenset()

        ## This is where we can refine the dm if required, and rebuild / redistribute

        if verbose and uw.mpi.rank == 0:
            print(
                f"Mesh refinement levels: {refinement}",
                flush=True,
            )
            print(
                f"Mesh coarsening levels: {coarsening}",
                flush=True,
            )

        uw.mpi.barrier()

        # Default: no navigation-only auxiliary DM. Only the
        # no-refinement / no-coarsening branch sets up a non-None
        # _nav_dm on manifold meshes. Other branches leave it as None
        # which means the navigation indices use self.dm directly.
        self._nav_dm = None

        if (
            getattr(self, "_sidecar_coarsest", None) is not None
            and self._splice_hierarchy_from_sidecar()
        ):
            pass  # hierarchy restored; otherwise reload the fine mesh flat below

        elif not refinement is None and refinement > 0:
            self._build_refined_hierarchy(refinement, refinement_callback, boundaries)

        elif not coarsening is None and coarsening > 0:
            self._build_coarsened_hierarchy(coarsening)

        else:
            # An extracted region can occupy one rank without needing a new
            # partition. Redistributing it breaks its rank-local parent maps.
            if not _preserve_partition and not self.dm.isDistributed():
                self.sf1 = self.dm.distribute()

            # On manifold meshes (dim != cdim — e.g. SphericalManifold
            # and future bounded-surface patches) we want each rank to
            # see its neighbours' partition-boundary cells so that
            # surface query points near the seam can be located by
            # local navigation rather than ending up orphaned. Apply
            # the 1-cell overlap on a *clone* of the DM and use that
            # clone solely for the navigation kdtree / in-cell test.
            # The solver / FE assembly DM stays non-overlapped — PETSc
            # FE assembly with overlap double-counts contributions at
            # the partition seam via LocalToGlobal+ADD_VALUES, breaking
            # accuracy. Volume meshes don't enter this branch.
            if uw.mpi.size > 1 and self.dm.getDimension() != self.dm.getCoordinateDim():
                self._nav_dm = self.dm.clone()
                self._nav_dm.distributeOverlap(1)

            self.dm_hierarchy = [self.dm]
            self.dm_h = self.dm.clone()

        # This will be done anyway - the mesh maybe in a
        # partially adapted state

        if self.sf1 and self.sf0:
            self.sf = self.sf0.compose(self.sf1)
        else:
            self.sf = self.sf0  # could be None !
        if not hasattr(self, "_sf_source_file"):
            self._sf_source_file = (None if self.sf0 is None
                                    else self.sf0.getAttr("_uw_source_file"))

        if self.name is None:
            self.name = "mesh"
            self.dm.setName("uw_mesh")
        else:
            self.dm.setName(f"uw_{self.name}")

        if verbose and uw.mpi.rank == 0:
            print(
                f"PETSc dmplex set-up complete",
                flush=True,
            )

        self._install_coordinate_array(verbose)

        self._setup_symbolic_coordinates(coordinate_system_type)

        try:
            local_simplex = self.dm.isSimplex()
        except:
            local_simplex = simplex

        # DMPlexIsSimplex is rank-local and returns False on empty ranks.
        # Coordinate FE construction must use one cell family everywhere;
        # mixed simplex/tensor construction desynchronises PETSc MPI tags.
        cell_start, cell_end = self.dm.getHeightStratum(0)
        cell_families = self.dm.comm.tompi4py().allgather(
            local_simplex if cell_end > cell_start else None
        )
        populated_families = [family for family in cell_families if family is not None]
        self.isSimplex = all(populated_families) if populated_families else simplex

        # The mesh owns its variables (a variable created and not kept lives as
        # long as its mesh). Each variable holds its mesh back; the cycle is
        # collected with the mesh once nothing else holds either.
        self._vars = {}
        self._block_vars = {}

        # the equation systems that need to be rebuilt if the mesh
        # coordinates change; held weakly (#1041)

        self._equation_systems_register = _SolverRegister()

        # Operator on_remesh(ctx) hooks (SemiLagrangian / Lagrangian DDt,
        # solver-coupled history transfers). Stored as weakrefs so a
        # forgotten operator does not keep the mesh holding it alive.
        # The adapt op (smooth_mesh_interior / follow_metric)
        # fires these after the generic per-variable REMAP pass; see
        # discretisation/remesh.py.
        self._remesh_hooks = []

        # Capability gate for coordinate mutation. `_deform_mesh` (the raw
        # primitive that moves nodes WITHOUT the field/SL-history transfer)
        # is only permitted inside a sanctioned context: a remesh transaction
        # (`_in_remesh_transfer`, set by remesh_with_field_transfer) or a
        # `_coord_mutation()` scope (depth>0, opened by `deform`,
        # `ephemeral_coords`, and trusted internal movers). Outside those,
        # a bare call on a mesh that already carries variables/history raises
        # with a pointer to the public methods — so the field/history transfer
        # can never be silently skipped. See `deform`/`ephemeral_coords`.
        self._in_remesh_transfer = getattr(self, "_in_remesh_transfer", False)
        self._coord_mutation_depth = 0

        self._evaluation_hash = None
        self._evaluation_interpolated_results = None
        self._dm_initialized = False
        self._quadrature = False
        self._stale_lvec = True
        self._lvec = None
        self.petsc_fe = None

        # Rigid-body rotation null modes for this geometry: None until declared.
        # Mesh factories declare them for closed surfaces (annulus, sphere); a
        # user declares them through the nullspace_rotations setter. Each entry
        # is a SymPy Matrix velocity field in mesh coordinates.
        self._nullspace_rotations = None

        self.qdegree = qdegree

        # Populate the element information for this mesh. This is intended to be
        # human readable because the mesh is quite simple: lines in 1D (a surface
        # submesh of a 2-D domain), quads / tris in 2D, tetrahedra / hexahedra
        # in 3D. ``entities[k]`` counts a cell's points of codimension k
        # (entities[1] its faces, entities[dim] its vertices); face_entities[dim]
        # counts a face's vertices.

        from dataclasses import dataclass

        @dataclass
        class ElementInfo:
            type: str
            entities: tuple
            face_entities: tuple

        if self.dim == 1:
            # A line cell, simplex or not: two faces, which are its two
            # vertices. Without this a 1-D mesh fell through to the
            # tetrahedron entry and read 4 faces and 4 vertices per cell.
            self._element = ElementInfo("line", (1, 2), (0, 1))
        elif self.isSimplex:
            if self.dim == 2:
                self._element = ElementInfo("triangle", (1, 3, 3), (0, 1, 2))
            else:
                self._element = ElementInfo("tetrahedron", (1, 4, 6, 4), (0, 1, 3, 3))
        else:
            if self.dim == 2:
                self._element = ElementInfo("quadrilateral", (1, 4, 4), (0, 1, 2))
            else:
                self._element = ElementInfo("hexahedron", (1, 6, 12, 8), (0, 1, 4, 4))

        # Initialize generic parameters property - mesh factories can set this
        self.parameters = None

        # Initialize DMInterpolation caching system
        from underworld3.function.dminterpolation_cache import DMInterpolationCache
        self._topology_version = 0  # Track mesh topology changes
        self._dminterpolation_cache = DMInterpolationCache(self, name=self.name)
        self.enable_dminterpolation_cache = True  # User can disable if needed

        if verbose and uw.mpi.rank == 0:
            print(
                f"PETSc spatial discretisation",
                flush=True,
            )

        # Navigation / coordinates etc
        self.nuke_coords_and_rebuild(verbose)

        # before the stamp below, which is a move: a reloaded mesh was made
        # where its hierarchy was rebuilt
        self._record_as_built()

        # Apply a deferred FMG-hierarchy deformed-coordinate stamp (set in the
        # reload/splice branch above). The hierarchy + working dm were rebuilt
        # with reference coordinates; the splice matched each local vertex to its
        # point in the file (#690) and stashed (reference, saved) rows for this
        # rank's vertices. Each row of the local coordinate array is found by
        # its (unchanged) reference position, and the saved coordinates are
        # applied through _deform_mesh().
        _pending = getattr(self, "_pending_hierarchy_stamp", None)
        if _pending is not None:
            self._pending_hierarchy_stamp = None
            from scipy.spatial import cKDTree

            _ref_rows, _saved_rows, _cdim = _pending
            _ref_local = self.dm.getCoordinatesLocal().array_r.reshape(-1, _cdim)
            if len(_ref_local):
                _d, _idx = cKDTree(_ref_rows).query(_ref_local)
                _moved = float(_d.max()) > 0.0
                _new = _saved_rows[_idx]
            else:
                _moved = False
                _new = _ref_local.copy()
            # Raised on every rank together: a rank-local raise would leave the
            # others waiting in _deform_mesh's collectives.
            from mpi4py import MPI as _MPI

            if uw.mpi.comm.allreduce(_moved, op=_MPI.LOR):
                raise RuntimeError(
                    "FMG hierarchy restore: the coordinates of the rebuilt "
                    "mesh changed between the reload match and the stamp."
                )
            # Restoring saved deformed geometry; fields are reloaded
            # separately from the checkpoint, so this is a sanctioned
            # internal coordinate move (no live-state transfer needed).
            with self._coord_mutation():
                self._deform_mesh(_new.reshape(-1, _cdim))

        if verbose and uw.mpi.rank == 0:
            print(
                f"Populating mesh coordinates {coordinate_system_type}",
                flush=True,
            )

        ## Coordinate System

        if False:  # NATIVE coordinate systems deprecated
            self.vector = uw.maths.vector_calculus_cylindrical(
                mesh=self,
            )
        elif False:  # SPHERICAL_NATIVE deprecated
            self.vector = uw.maths.vector_calculus_spherical(
                mesh=self,
            )  ## Not yet complete or tested

        elif False:  # SPHERE_SURFACE_NATIVE deprecated
            self.vector = uw.maths.vector_calculus_spherical_surface2D_lonlat(
                mesh=self,
            )

        else:
            self.vector = uw.maths.vector_calculus(mesh=self)

        super().__init__()

        # Register with default model for orchestration and store reference
        self._model = uw.get_default_model()
        self._model._register_mesh(self)

    # --- Mesh.__init__ construction phases -------------------------------
    # The eight methods below are the named phases of mesh construction,
    # called in sequence from __init__ (pure code motion from the former
    # monolithic constructor). They are internal: each assumes the state
    # established by the preceding phases and is not safe to call again
    # on a fully constructed mesh.

    def _derive_length_scale_from_model(self, model):
        """Set the immutable length scale used for non-dimensionalisation.

        The length scale ties mesh coordinates to the model's reference
        quantities so that all spatial operators (grad, div, curl) share
        one consistent scaling. Priority order: ``domain_depth`` over
        ``length``; default 1.0 (no scaling) when the model defines
        neither.

        Parameters
        ----------
        model : uw.Model
            The orchestration model whose reference quantities define
            the scale.
        """
        self._length_scale = 1.0  # Default: no scaling
        self._length_units = (
            self.units if self.units else "dimensionless"
        )  # Same as coordinate units

        # Derive length scale from model reference quantities if available.
        # Priority order: domain_depth > length (first match wins).
        if hasattr(model, "_reference_quantities") and model._reference_quantities:
            for key in ("domain_depth", "length"):
                if key not in model._reference_quantities:
                    continue
                ref_qty = model._reference_quantities[key]
                # Convert to base units (SI: meters) for consistent scaling
                try:
                    base_qty = ref_qty.to_base_units()
                    self._length_scale = float(base_qty.magnitude)
                    self._length_units = str(base_qty.units)
                except (AttributeError, TypeError, ValueError):
                    # Sanctioned fallback rather than raise: a reference
                    # quantity stored as a plain number (no .to_base_units,
                    # AttributeError) or with a unit pint cannot reduce
                    # (pint errors subclass TypeError/AttributeError) still
                    # yields a usable scale in its OWN units — mesh
                    # construction must not fail on unit bookkeeping.
                    self._length_scale = float(ref_qty.magnitude)
                    self._length_units = (
                        str(ref_qty.units) if hasattr(ref_qty, "units") else "dimensionless"
                    )
                break

    def _load_dm_from_file(
        self,
        plex_or_meshfile,
        boundaries,
        coordinate_system_type,
        markVertices,
        useRegions,
        useMultipleTags,
        verbose,
        kwargs,
    ):
        """Build ``self.dm`` from a DMPlex object or a mesh file.

        Dispatches on the constructor's first argument: an existing
        ``PETSc.DMPlex`` is wrapped as-is; a ``.msh`` file is imported via
        gmsh; a ``.h5`` DMPlex checkpoint is reloaded together with any
        boundary / coordinate-system / region / ellipsoid metadata and the
        FMG coarse-hierarchy sidecar it carries.

        Returns
        -------
        tuple
            ``(name, boundaries, coordinate_system_type, regions)`` — the
            mesh name derived from the source, plus the metadata possibly
            restored from an ``.h5`` checkpoint (unchanged from the passed
            arguments otherwise).
        """
        comm = PETSc.COMM_WORLD
        regions = None  # May be set from h5 metadata or mesh generator

        if isinstance(plex_or_meshfile, PETSc.DMPlex):
            isDistributed = plex_or_meshfile.isDistributed()
            if verbose and uw.mpi.rank == 0:
                print(
                    f"Constructing UW mesh from DMPlex object (distributed == {isDistributed})",
                    flush=True,
                )
            if verbose:
                plex_or_meshfile.view()

            name = "plexmesh"
            self.dm = plex_or_meshfile
            self.sf0 = None  # Should we build one ?

            # Don't set from options — don't want to redistribute the dm
            # or change any settings as this should be left to the user

        else:
            comm = kwargs.get("comm", PETSc.COMM_WORLD)
            name = plex_or_meshfile
            basename, ext = os.path.splitext(plex_or_meshfile)

            # Note: should be able to handle a .geo as well on this pathway
            if ext.lower() == ".msh":
                if verbose and uw.mpi.rank == 0:
                    print(f"Constructing UW mesh from gmsh {plex_or_meshfile}", flush=True)

                self.sf0, self.dm = _from_gmsh(
                    plex_or_meshfile,
                    comm,
                    markVertices=markVertices,
                    useRegions=useRegions,
                    useMultipleTags=useMultipleTags,
                )

            elif ext.lower() == ".h5":
                if verbose and uw.mpi.rank == 0:
                    print(
                        f"Constructing UW mesh from DMPlex h5 file {plex_or_meshfile}",
                        flush=True,
                    )
                self.sf0, self.dm = _from_plexh5(plex_or_meshfile, PETSc.COMM_WORLD, return_sf=True)

                ## We can check if there is boundary metadata in the h5 file and we
                ## should use it if it is present.

                import h5py, json

                f = h5py.File(plex_or_meshfile, "r")

                try:
                    json_str = f["metadata"].attrs["boundaries"]
                    bdr_dict = json.loads(json_str)
                    boundaries = Enum("Boundaries", bdr_dict)
                except KeyError:
                    pass

                try:
                    json_str = f["metadata"].attrs["coordinate_system_type"]
                    coord_type_dict = json.loads(json_str)
                    coordinate_system_type = CoordinateSystemType(coord_type_dict["value"])
                except KeyError:
                    # A checkpointed mesh normally carries its coordinate
                    # system; a missing entry means the metadata was lost
                    # (or the file predates it). The construction defaults
                    # to CARTESIAN (#397) — say so, because for an annulus
                    # or spherical checkpoint that label is wrong and would
                    # otherwise propagate silently into re-written files.
                    if coordinate_system_type is None and uw.mpi.rank == 0:
                        import warnings

                        warnings.warn(
                            f"{plex_or_meshfile} has no coordinate_system_type "
                            "metadata; defaulting to CARTESIAN. Pass "
                            "coordinate_system_type= explicitly if this mesh "
                            "is not Cartesian.",
                            stacklevel=2,
                        )

                regions = None
                try:
                    json_str = f["metadata"].attrs["regions"]
                    rgn_dict = json.loads(json_str)
                    regions = Enum("Regions", rgn_dict)
                except KeyError:
                    pass

                # Restore ellipsoid with quantities for geographic meshes
                self._checkpoint_ellipsoid = None
                try:
                    json_str = f["metadata"].attrs["ellipsoid"]
                    ellipsoid_raw = json.loads(json_str)
                    for k, v in ellipsoid_raw.items():
                        if isinstance(v, dict) and "value" in v and "unit" in v:
                            ellipsoid_raw[k] = uw.quantity(v["value"], v["unit"])
                    self._checkpoint_ellipsoid = ellipsoid_raw
                except KeyError:
                    pass

                f.close()

                # Restore the geometric-multigrid (FMG) coarse hierarchy from the
                # sidecar, if present. We keep the *undistributed* coarsest level
                # and the refinement count; the hierarchy is rebuilt by
                # _splice_hierarchy_from_sidecar exactly the way a fresh
                # refinement mesh is built — distribute the coarsest, then
                # refine() locally — which is robust in serial and at any
                # parallel decomposition.
                self._sidecar_coarsest = None
                try:
                    with h5py.File(plex_or_meshfile, "r") as fh:
                        n_coarse = int(
                            fh["metadata"].attrs.get("hierarchy_coarse_levels", 0)
                        )
                except (KeyError, OSError):
                    n_coarse = 0
                if n_coarse > 0:
                    sidecar = _hierarchy_sidecar_name(plex_or_meshfile)
                    if os.path.isfile(sidecar):
                        self._sidecar_coarsest = _from_plexh5(
                            sidecar, PETSc.COMM_WORLD
                        )
                        self._sidecar_n_coarse = n_coarse
                        self._sidecar_meshfile = plex_or_meshfile

                # Do not call setFromOptions() here. DMPlexTopologyLoad()
                # returns the topology SF needed to reload checkpoint fields.
                # setFromOptions() can repartition/reorder the DM before UW
                # composes that SF with any later redistribution SF, leaving
                # checkpoint field reloads mapped to stale point numbering.

            else:
                raise RuntimeError(
                    "Mesh file %s has unknown format '%s'." % (plex_or_meshfile, ext[1:])
                )

        return name, boundaries, coordinate_system_type, regions

    def _patch_boundary_enum(
        self, plex_or_meshfile, boundaries, boundary_normals, regions, filename
    ):
        """Extend the boundary enum and rebuild the DM's boundary labels.

        Patches the user-supplied boundary enum with ``All_Boundaries``
        (value 1001, every exterior facet, populated by ``markBoundaryFaces``),
        records the boundary / region metadata attributes on the mesh, rebuilds
        named boundary labels for wrapped DMPlex imports that only expose
        stacked Gmsh label sets, and builds the stacked ``UW_Boundaries`` label
        used by the boundary-condition machinery.

        ``Null_Boundary`` (value 666, every VERTEX of the mesh) used to be
        added here as well. Nothing needs it: it marks no facet, so it
        integrates nothing, and its one functional consumer — a fake natural BC
        the solver manufactured to guarantee "a surface integral term on every
        process" — has been removed and measured to change no answer at any
        rank count. What it did do was mislead: any pass that reads *labelled
        points* to find material interfaces saw every vertex of the mesh
        labelled, which silently refused 1114 of 1114 mesh-repair candidates.
        A boundaries enum supplied by a caller may still declare it, and old
        checkpoints still carry the value, so the sentinel skips downstream
        remain.
        """
        ## Patch up the boundaries to include the additional
        ## definitions that we do / might need. Note: the
        ## extend_enum decorator will replace existing members with
        ## the new ones.

        if boundaries is None:

            class replacement_boundaries(Enum):
                All_Boundaries = 1001

            boundaries = replacement_boundaries
        else:

            @extend_enum([boundaries])
            class replacement_boundaries(Enum):
                All_Boundaries = 1001

            boundaries = replacement_boundaries

        self.filename = filename
        self.boundaries = boundaries
        # Bounding-surface objects (tangent-slip + restore), keyed by boundary
        # label. SEPARATE from self.boundaries (the persisted gmsh/DMPlex
        # labelling, untouched). Populated by analytic-geometry constructors;
        # see docs/developer/design/boundary-slip-strategy.md.
        self._bounding_surfaces = {}
        self.boundary_normals = boundary_normals
        self.regions = regions
        self.parent = None       # Set by extract_region()/adapt() for children
        self.subpoint_is = None  # IS mapping submesh points -> parent points
        # How this mesh was derived from ``self.parent`` (the parent/child DAG):
        #   None        -- a base mesh (no parent)
        #   "submesh"   -- a subset extracted via extract_region (DOFs coincide)
        #   "refinement"-- an SBR adapt-on-top child (parent ⊂ child, DOFs differ)
        # copy_into/restrict/prolongate dispatch on this kind.
        self._relationship_kind = None
        # Mesh-owned custom-P geometric-MG hierarchy (set on refinement children
        # by adapt()): the static coarse-mesh tail every solver on this mesh
        # consumes. ``None`` => no mesh-owned hierarchy (solvers fall back to
        # their own preconditioner / an explicit set_custom_fmg).
        self._custom_mg_coarse_meshes = None
        self._custom_mg_builder = "barycentric"

        # Wrapped imported DMPlex meshes may only expose generic Gmsh labels
        # such as "Face Sets". Rebuild named boundary labels from those sets so
        # boundary APIs behave the same way as the standard Mesh(mesh_file) path.
        if isinstance(plex_or_meshfile, PETSc.DMPlex) and self.boundaries is not None:
            has_named_boundary_labels = any(self.dm.getLabel(b.name) for b in self.boundaries)
            if not has_named_boundary_labels:
                for stacked_label_name in ("Face Sets", "Edge Sets", "Vertex Sets"):
                    if self.dm.getLabel(stacked_label_name):
                        uw.adaptivity._dm_unstack_bcs(self.dm, self.boundaries, stacked_label_name)
                        break

        ## --- UW_Boundaries label
        if self.boundaries is not None:

            self.dm.removeLabel("UW_Boundaries")
            uw.mpi.barrier()
            self.dm.createLabel("UW_Boundaries")

            stacked_bc_label = self.dm.getLabel("UW_Boundaries")

            for b in self.boundaries:
                bc_label_name = b.name
                label = self.dm.getLabel(bc_label_name)

                if label:
                    label_is = label.getStratumIS(b.value)

                    # Load this up on the stacked BC label
                    if label_is:
                        stacked_bc_label.setStratumIS(b.value, label_is)

            uw.mpi.barrier()

    def _splice_hierarchy_from_sidecar(self):
        """Rebuild the FMG hierarchy of a reloaded mesh from its sidecar.

        Reloaded mesh with a persisted FMG hierarchy: rebuild the geometric
        multigrid hierarchy exactly as a fresh refinement mesh does —
        distribute the coarsest level, then refine() it locally. refine()
        never moves points across the decomposition (only distribute()
        does), so a coarse cell and all of its children are guaranteed
        co-resident on one rank — precisely what the nested interpolator
        needs, and robust at any np. (Independently distributing pre-built
        levels misaligns at uneven np and aborts inside
        DMPlexComputeInterpolatorNested.)

        The rebuilt fine level is the saved fine mesh, numbered and
        distributed differently, and at its *reference* coordinates. Each of
        its points is matched to its point in the file (#690):
        vertices by reference position, using the reference coordinates the
        file stores (or, for an older file, the saved coordinates as a
        stand-in), and every other point by its closure vertices. The match
        gives the SF from the file's points to the rebuilt DM, which
        checkpointed fields are reloaded through, and the saved coordinates,
        which are stamped on at the end of ``__init__``.

        Returns False, collectively and with the mesh untouched, when the
        match does not close (an older file of a mesh that has moved far
        from its reference geometry); the caller then reloads the fine mesh
        without the hierarchy, which is always correct.
        """
        n_coarse = self._sidecar_n_coarse
        cdim = self._sidecar_coarsest.getCoordinateDim()
        coarsest = self._sidecar_coarsest
        self._sidecar_coarsest = None

        loaded, sf0 = self.dm, self.sf0
        reference = _load_reference_coordinates(self._sidecar_meshfile, loaded, sf0)

        # --- aligned hierarchy: distribute the coarsest, then local refine,
        #     EXACTLY as _build_refined_hierarchy does (proven to
        #     build a correct nested geometric-MG hierarchy at any np):
        #     setRefinementUniform() on the base before distribute(), then a
        #     plain refine() loop. refine() flags the regular refinement
        #     itself — setting it by hand on a non-uniformly-refined DM
        #     instead corrupts the nested interpolator and the solve diverges.
        coarsest.setRefinementUniform()
        if not coarsest.isDistributed():
            coarsest.distribute()
        hierarchy = [coarsest]
        for i in range(n_coarse):
            dm_refined = hierarchy[i].refine()
            dm_refined.setCoarseDM(hierarchy[i])
            hierarchy.append(dm_refined)

        matched = _match_file_points(loaded, sf0, hierarchy[-1], reference)
        if matched is None:
            if uw.mpi.rank == 0:
                import warnings

                warnings.warn(
                    f"{self._sidecar_meshfile}: the saved fine mesh could not be "
                    "matched to its refined coarse sidecar (a checkpoint written "
                    "before #690 was fixed, of a mesh that has moved). Reloading it "
                    "without its multigrid hierarchy; solvers will not have FMG.",
                    stacklevel=3,
                )
            return False
        sf, saved = matched

        self.dm_hierarchy = hierarchy
        self._refined_hierarchy = True
        self.dm_h = self.dm_hierarchy[-1]
        self.dm_h.setName("uw_hierarchical_dm")

        # Working dm is a link-free clone of the finest level (mirrors the
        # refinement branch). It must NOT carry a coarse-DM link or
        # mesh.update_lvec()'s createFieldDecomposition recurses into the
        # 0-field coarse levels and fails.
        self.dm = self.dm_h.clone()

        # The matched SF replaces sf0 (which maps the file to the loaded DM,
        # now discarded); there is no later distribute to compose with.
        # (it maps the same file's points, so the source recorded at load stands)
        self._sf_source_file = (None if sf0 is None else sf0.getAttr("_uw_source_file"))
        self.sf0, self.sf1 = sf, None

        # Defer the deformed-coordinate stamp: the hierarchy and working dm
        # are built with REFERENCE coordinates here, and the saved deformed
        # coordinates are applied through the normal _deform_mesh() path at
        # the END of __init__ (once self._coords and the rebuild machinery
        # exist). A raw setCoordinatesLocal() at this point — before the
        # coordinate cache/callbacks are set up — leaves the mesh in an
        # inconsistent state and the geometric multigrid solve diverges. Stash
        # the (reference, saved) pair of this rank's vertices for the apply.
        self._pending_hierarchy_stamp = (_vertex_coordinates(self.dm), saved, cdim)
        return True

    def _build_refined_hierarchy(self, refinement, refinement_callback, boundaries):
        """Distribute the DM and build a uniformly refined FMG hierarchy.

        Each level is a plain ``refine()`` of the previous one (never
        ``refineHierarchy`` — the per-level loop lets the optional
        ``refinement_callback`` repair each refined mesh, e.g. snapping
        new boundary vertices back onto a curved surface). The working
        ``self.dm`` becomes a link-free clone of the finest level.
        """
        self.dm.setRefinementUniform()

        if not self.dm.isDistributed():
            self.sf1 = self.dm.distribute()

        # This is preferable to the refineHierarchy call
        # because we can repair the refined mesh at each
        # step along the way

        self.dm_hierarchy = [self.dm]
        for i in range(refinement):
            dm_refined = self.dm_hierarchy[i].refine()
            dm_refined.setCoarseDM(self.dm_hierarchy[i])

            if callable(refinement_callback):
                _apply_refinement_callback(dm_refined, refinement_callback)

            self.dm_hierarchy.append(dm_refined)

        self._refined_hierarchy = True
        self.dm_h = self.dm_hierarchy[-1]
        self.dm_h.setName("uw_hierarchical_dm")

        # Is this needed here, after the above calls ?
        # The second pass re-applies the callback to every level from the state the
        # first left, so it holds back again every vertex that needs it: its sum is
        # the number left off the callback's surface, over the hierarchy.
        if callable(refinement_callback):
            held = 0
            # The boundaries those vertices belong to are not on the surface the
            # callback moves them to: a constructor that registers such a
            # boundary's surface afterwards has it released (bounding_surface).
            left_off_surface = set()
            # The pressure-pin point labels (Centre) are not walls.
            boundary_names = sorted(
                member.name for member in (boundaries or ())
                if member.name not in ("All_Boundaries", "Null_Boundary", "Centre"))
            for dm in self.dm_hierarchy:
                count, put_back = _apply_refinement_callback(dm, refinement_callback)
                held += count
                if count:
                    left_off_surface |= _labels_holding_vertices(dm, put_back, boundary_names)
            self._refinement_left_off_surface = frozenset(left_off_surface)
            # the walls are each rank's own, gathered for the message (#949);
            # gathered before the branch, so every rank with a callback is here
            walls = sorted(set().union(*uw.mpi.comm.allgather(left_off_surface)))
            if held:
                remedy = getattr(refinement_callback, "remedy", None)
                with uw.selective_ranks(0) as selected:
                    if selected:
                        import warnings

                        warnings.warn(
                            f"The refinement callback would have turned cells inside "
                            f"out. {held} vertices it moved, over the hierarchy's "
                            f"{len(self.dm_hierarchy)} levels, stay where refinement "
                            f"placed them instead"
                            + (f", off the walls {walls}: a condition or a surface "
                               f"placed on those walls sees them off the wall"
                               if walls else "")
                            + " (#946)." + (f" {remedy}" if remedy else ""),
                            UserWarning,
                        )

        # Single level equivalent dm (needed for aux vars ?? Check this - LM)
        self.dm = self.dm_h.clone()

    def _build_coarsened_hierarchy(self, coarsening):
        """Distribute the DM and build a coarsened FMG hierarchy.

        Builds ``coarsening`` successively coarser levels below the input
        mesh, then reverses the list so the coarsest mesh is first —
        consistent with the ordering the refinement path produces. The
        working ``self.dm`` becomes a link-free clone of the finest level.

        Note: coarsening callbacks are not supported — the coarse meshes
        do not carry the boundary labels a callback would need.

        PETSc coarsens a mesh through DMAdaptMetric, so ``coarsening=`` needs a
        PETSc built with mmg (an external opt-in that conda-forge's PETSc does not
        have); ``refinement=`` builds a hierarchy on any build.
        """
        # Does this have any effect on a coarsening strategy ?
        self.dm.setRefinementUniform()

        if not self.dm.isDistributed():
            self.sf1 = self.dm.distribute()

        self.dm_hierarchy = [self.dm]
        for i in range(coarsening):
            try:
                dm_coarsened = self.dm_hierarchy[i].coarsen()
            except PETSc.Error as err:
                _require_metric_remesher("Mesh(coarsening=...)", err)
                raise
            self.dm_hierarchy[i].setCoarseDM(dm_coarsened)
            self.dm_hierarchy.append(dm_coarsened)

        # Coarsest mesh should be first in the hierarchy to be consistent
        # with the way we manage refinements
        self.dm_hierarchy.reverse()

        self.dm_h = self.dm_hierarchy[-1]
        self.dm_h.setName("uw_hierarchical_dm")

        # Single level equivalent dm (needed for aux vars ?? Check this - LM)
        self.dm = self.dm_h.clone()

    def _install_coordinate_array(self, verbose):
        """Expose the DM's coordinates as the mesh's canonical coord array.

        Validates the raw coordinate buffer against ``cdim``, wraps it as
        an ``NDArray_With_Callback`` (``self._coords``) whose setter
        callback routes every user coordinate write through the full
        ``_deform_mesh`` rebuild, and builds the navigation-only coord
        view used by the point-location indices on manifold meshes.
        """
        # Validate that the DM's coordinate array is consistent with the
        # coordinate dimension before reshaping. A mismatch here almost always
        # means a STALE or CORRUPT cached mesh file — e.g. a cached .h5 that was
        # written as a lower-dimension mesh (the classic symptom of a leaked
        # ``dm_plex_gmsh_spacedim`` during generation; see _from_gmsh). Raise a
        # clear, actionable error instead of an opaque numpy "cannot reshape"
        # failure.
        _coord_size = self.dm.getCoordinatesLocal().array.size
        if self.cdim and _coord_size % self.cdim != 0:
            _src = f" ('{self.filename}')" if getattr(self, "filename", None) else ""
            raise RuntimeError(
                f"Mesh coordinate array (size {_coord_size}) is not divisible by "
                f"the coordinate dimension cdim={self.cdim}, so it cannot be a "
                f"valid set of {self.cdim}-D node coordinates. This usually "
                f"indicates a stale or corrupt cached mesh file{_src} (e.g. a "
                f"cache written at a different space dimension). Delete the "
                f"cached '.meshes/*.msh' and '.msh.h5' for this mesh and "
                f"regenerate."
            )

        # Expose mesh points through special numpy array class with a callback
        # on all setter operations (see _mesh_coords_update_callback).
        self._install_coords_array(verbose=verbose)

        # Navigation-only coord view. On manifold meshes the nav DM is
        # a 1-cell-overlap clone with extra ghost vertices; navigation
        # indices (kdtree, in-cell control points) read from these
        # coords. On volume meshes _nav_dm is None and we reuse the
        # main coords.
        if self._nav_dm is not None:
            # distributeOverlap grew the coordinate section to the ghost
            # vertices but left their coordinates unscattered, so build a
            # section-consistent local array (incl. ghost rows) here — a plain
            # getCoordinatesLocal() is short by the ghost rows (issue #360).
            self._nav_coords = self._navigation_coords_from_dm(self._nav_dm)
        else:
            self._nav_coords = self._coords

    def _install_coords_array(self, verbose=False):
        """(Re)wrap the DM's local coordinates as the canonical coord array.

        Creates ``self._coords`` as an ``NDArray_With_Callback`` view of
        the DM's local coordinate buffer and attaches the shared
        module-level :func:`_mesh_coords_update_callback`. Every site
        that replaces the coordinate buffer uses this ONE installer —
        initial construction (:meth:`_install_coordinate_array`), submesh
        re-extraction (:meth:`_re_extract_from_parent`) and adaptation
        (:meth:`adapt`) — so the callback's teardown guard and identity
        gate are identical everywhere.
        """
        self._coords_callback_verbose = bool(verbose)
        self._coords = uw.utilities.NDArray_With_Callback(
            numpy.ndarray.view(self.dm.getCoordinatesLocal().array.reshape(-1, self.cdim)),
            owner=self,
        )
        # Canonical registration: the guard keeps derived views/copies from
        # firing a full-mesh deform (#376-class), and — because the deform
        # is COLLECTIVE — the mesh joins the synchronised-update flush
        # registry so coordinate writes inside uw.synchronised_array_update
        # defer to the single rank-agreed flush instead of replaying a
        # rank-local deform at exit.
        self._coords.add_canonical_callback(_mesh_coords_update_callback)
        if not hasattr(self, "_collective_flush_id"):
            # Register once per mesh: re-installs (submesh re-extraction,
            # adaptation) replace the array, not the mesh's flush identity.
            self._collective_flush_id = register_collective_flush(self)
        self._refresh_periodic_chart()

    def _refresh_periodic_chart(self):
        """Cache whether PETSc holds a per-cell chart, and its periods.

        Both questions are COLLECTIVE — ``DMGetCoordinatesLocalized`` reports a
        global flag through an allreduce, and ``DMGetCellCoordinatesLocal``
        runs a ``DMGlobalToLocal`` the first time it is asked — and the locator
        reads them from rank-dependent paths (one rank builds its tables while
        another skips them), so a collective taken there deadlocks. They are
        answered here instead, from ``_install_coords_array``, which every
        coordinate change and every DM replacement goes through
        (construction, submesh re-extraction, remesh, adaptation).

        petsc4py 3.25.5 exposes neither ``DMGetCoordinatesLocalizedLocal`` nor
        ``DMGetCellCoordinatesLocalNoncollective``, so this warm-up is the
        guard: after it, the locator's reads are local.
        """
        self._periodic_chart = bool(self.dm.getCoordinatesLocalized())
        self._periodic_lengths = (0.0,) * self.cdim
        self._periodic_chart_warned = False
        # A chart refresh outranks the locator's own cache key: drop it here so
        # no locator built on the previous chart can outlive this call.
        self._simplex_locator_cache = None
        if not self._periodic_chart:
            return
        self.dm.getCellCoordinatesLocal()
        # DMGetCoordinatesLocalized only reports that a cell-coordinate DM
        # exists. PETSc's gmsh reader creates one from a $Periodic section
        # without calling DMSetPeriodicity, so the periods below can be unset;
        # getPeriodicity() then dereferences a NULL pointer and segfaults.
        # Ask first (DMGetPeriodicity itself only copies pointers), and refuse
        # with the recipe rather than proceed with zero periods — zero periods
        # make the lattice test reject every localized cell, the locator falls
        # back to the raw chart, and the seam strip is lost silently.
        from underworld3.function._dminterp_wrapper import dm_periodicity_is_set

        if not dm_periodicity_is_set(self.dm):
            raise RuntimeError(
                "underworld3: this DM carries a localized periodic coordinate "
                "chart (DMGetCoordinatesLocalized is true) but no periodicity "
                "metadata (DMSetPeriodicity was never called), so "
                "DMGetPeriodicity has nothing to return and the mesh cannot "
                "tell which directions are periodic or over what length. "
                "PETSc's gmsh reader is the usual cause: with "
                "-dm_plex_gmsh_periodic (the default) it merges the $Periodic "
                "nodes and builds the chart, but never calls DMSetPeriodicity. "
                "Declare the periods on the DMPlex before constructing the "
                "Mesh, e.g. for the 1x1 gmsh box in "
                "probe_gmsh_periodic_import.py with dx = 1/32:\n"
                "    uw.cython.petsc_discretisation.petsc_dm_set_periodicity(\n"
                "        dm, [dx, 0.0], [0.0, 0.0], [1.0, -1.0])\n"
                "where maxCell is the cell size, Lstart the period origin and "
                "a negative L marks a non-periodic direction. Do not pass zero "
                "periods: that silently reverts the locator to the raw seam "
                "chart and drops the seam strip."
            )
        _, _, lengths = self.dm.getPeriodicity()
        lengths = numpy.asarray(lengths, dtype=float).reshape(-1)
        self._periodic_lengths = tuple(
            float(lengths[d]) if d < lengths.size and lengths[d] > 0.0 else 0.0
            for d in range(self.cdim)
        )

    def _deferred_canonical_flush(self):
        """Collective flush target for ``uw.synchronised_array_update``.

        Coordinate writes made inside the context land in the canonical
        array immediately; the deform they imply runs here, once, on every
        rank in the agreed flush order.
        """
        fire_canonical_callbacks(self._coords)

    def _setup_symbolic_coordinates(self, coordinate_system_type):
        """Create the sympy coordinate systems and their JIT code bindings.

        Builds the generic Cartesian ``CoordSys3D`` (``N``, mapped to
        ``petsc_x`` in generated kernels) and the boundary-normal system
        (``Gamma``, mapped to ``petsc_n`` in surface integrals), attaches
        the mesh's natural :class:`CoordinateSystem`, the time symbol
        ``mesh.t`` (``petsc_t``), and patches unit awareness onto the
        coordinate symbols.
        """
        # Set sympy constructs. First a generic, symbolic, Cartesian coordinate system
        # A unique set of vectors / names for each mesh instance
        #

        # A mesh constructed without an explicit coordinate system (e.g.
        # loaded directly from a .msh file, or from an h5 checkpoint with no
        # coordinate metadata) is Cartesian — the default every uw.meshing
        # constructor passes. Leaving None here crashed mesh.write()'s
        # metadata block (issue #397).
        if coordinate_system_type is None:
            coordinate_system_type = CoordinateSystemType.CARTESIAN

        self.CoordinateSystemType = coordinate_system_type

        from sympy.vector import CoordSys3D

        self._N = CoordSys3D(f"N")

        # Tidy some of this printing without changing the
        # underlying vector names (as these are part of the code generation system)

        self._N.x._latex_form = r"\mathrm{\xi_0}"
        self._N.y._latex_form = r"\mathrm{\xi_1}"
        self._N.z._latex_form = r"\mathrm{\xi_2}"
        self._N.i._latex_form = r"\mathbf{\hat{\mathbf{e}}_0}"
        self._N.j._latex_form = r"\mathbf{\hat{\mathbf{e}}_1}"
        self._N.k._latex_form = r"\mathbf{\hat{\mathbf{e}}_2}"

        self._Gamma = CoordSys3D(r"\Gamma")

        self._Gamma.x._latex_form = r"\Gamma_x"
        self._Gamma.y._latex_form = r"\Gamma_y"
        self._Gamma.z._latex_form = r"\Gamma_z"

        # Now add the appropriate coordinate system for the mesh's natural geometry
        # This step will usually over-write the defaults we just defined
        # For geographic meshes loaded from checkpoint, pre-set the ellipsoid
        # so the CoordinateSystem __init__ picks it up.
        if hasattr(self, "_checkpoint_ellipsoid") and self._checkpoint_ellipsoid is not None:
            self._checkpoint_ellipsoid_pending = self._checkpoint_ellipsoid

        self._CoordinateSystem = CoordinateSystem(self, coordinate_system_type)

        # This was in the _jit extension but ... if
        # not here then the tests fail sometimes (caching ?)

        self._N.x._ccodestr = "petsc_x[0]"
        self._N.y._ccodestr = "petsc_x[1]"
        self._N.z._ccodestr = "petsc_x[2]"

        # Surface integrals also have normal vector information as petsc_n

        self._Gamma.x._ccodestr = "petsc_n[0]"
        self._Gamma.y._ccodestr = "petsc_n[1]"
        self._Gamma.z._ccodestr = "petsc_n[2]"

        # Time coordinate. This is a live-rampable ``constants[]`` atom, NOT
        # PETSc's ``petsc_t``: the high-level solve() wrappers never set
        # petsc_t, so an expression built on it evaluated to zero inside every
        # solve (silently — a time-dependent BC was identically zero). Time is
        # owned by the orchestration model; ``mesh.t`` reads that clock.
        # ``_sync_time_from_model`` repacks it before each solve, from the
        # solver's ``_update_constants``, so no kernel is recompiled per step.
        self._t = uw.expression(
            r"t", 0.0, "model time — the clock on uw.get_default_model().tracker"
        )

        # Add unit awareness to coordinate symbols if mesh has units or model has scales
        from ..utilities.unit_aware_coordinates import patch_coordinate_units

        patch_coordinate_units(self)

    @staticmethod
    def _require_straight_sided_cells(degree, plex=None):
        """Raise unless ``degree``, a mesh's coordinate degree, is the integer 1,
        and unless ``plex``, when one is given, carries coordinates of degree 1.

        Particle location, cell geometry, boundary normals and mesh motion all
        read the coordinates as straight-sided cells (#978). The constructors in
        ``uw.meshing`` call this before they generate anything, and
        ``Mesh.__init__`` calls it first. ``degree`` is an argument and the
        coordinate space is a property of the plex, both of which every rank
        holds alike, so every rank refuses together.
        """
        if isinstance(degree, bool) or not isinstance(degree, numbers.Integral) or degree != 1:
            raise ValueError(
                f"Mesh: degree={degree!r} is not supported; mesh coordinates are degree 1 "
                "(straight-sided cells). For a higher-order field, give the MeshVariable "
                "its own degree, e.g. MeshVariable('v', mesh, 2, degree=2).")

        if not isinstance(plex, PETSc.DM):
            return
        coordinate_dm = plex.getCoordinateDM()
        if coordinate_dm.getNumFields() == 0:
            return
        # a plex as generated or read has vertex coordinates and no finite
        # element here; one given a coordinate space has, and it has a degree
        space = coordinate_dm.getField(0)[0]
        if not isinstance(space, PETSc.FE):
            return
        plex_degree = space.getBasisSpace().getDegree()[0]
        if plex_degree != 1:
            raise ValueError(
                f"Mesh: the plex carries coordinates of degree {plex_degree}; mesh "
                "coordinates are degree 1 (straight-sided cells). For a higher-order field, "
                "give the MeshVariable its own degree, e.g. MeshVariable('v', mesh, 2, degree=2).")

    @property
    def degree(self) -> int:
        """Degree of the mesh coordinates: always 1, and read-only (#978)."""
        return 1

    @property
    def dim(self) -> int:
        """Topological dimension of the mesh.

        Returns
        -------
        int
            The mesh dimension (2 for 2D, 3 for 3D).
        """
        return self.dm.getDimension()

    @property
    def cdim(self) -> int:
        """Coordinate dimension (embedding space dimension).

        For most meshes, ``cdim == dim``. For surface meshes embedded in 3D
        (e.g., a 2D spherical shell), ``dim=2`` but ``cdim=3``.

        Returns
        -------
        int
            The coordinate dimension.
        """
        return self.dm.getCoordinateDim()

    @property
    def element(self) -> dict:
        """Element type information for the mesh.

        Contains details about the finite element discretization including
        cell type, polynomial degree, and quadrature order.

        Returns
        -------
        dict
            Element information dictionary.

        Notes
        -----
        UW3 does not support mixed-element meshes; this applies uniformly
        to all cells.
        """

        return self._element

    @property
    def length_scale(self) -> float:
        """
        Length scale for non-dimensionalization.

        This property is IMMUTABLE after mesh creation to ensure synchronization
        with all spatial operators (gradient, divergence, curl, etc.).

        The length scale is derived from model reference quantities at mesh creation:
        - Priority 1: `domain_depth` from `model.set_reference_quantities()`
        - Priority 2: `length` from `model.set_reference_quantities()`
        - Default: 1.0 (no scaling)

        Returns
        -------
        float
            Length scale value for non-dimensionalization

        Examples
        --------
        >>> model.set_reference_quantities(domain_depth=uw.quantity(100, "km"))
        >>> mesh = uw.meshing.UnstructuredSimplexBox(...)
        >>> mesh.length_scale
        100000.0  # meters

        See Also
        --------
        length_units : Units string for length scale
        """
        return self._length_scale

    @property
    def length_units(self) -> str:
        """
        Unit string for the length scale.

        Returns
        -------
        str
            Units for the length scale (e.g., "meter", "kilometer")

        Examples
        --------
        >>> mesh.length_units
        'kilometer'
        """
        return self._length_units

    def quality(self, per_cell=False):
        r"""Cell-quality diagnostics relevant to FE / solver conditioning.

        Bulk volume ratios (min/mean) hide the handful of
        near-degenerate cells that nonetheless dominate
        stiffness-matrix conditioning — a Stokes / saddle-point
        solve line-search-fails on the *worst* element, not the
        mean. This reports the tail metrics that actually predict
        that. For a 2-D simplex (triangle) mesh, per cell:

        * shape quality ``q = 4√3·A / Σℓ²``  (1 = equilateral,
          → 0 = sliver; folds skew + stretch into one number)
        * largest interior angle (→ 180° is the conditioning killer)
        * aspect ratio ``ℓ_max² / (2A)``  (longest edge / shortest
          altitude)
        * neighbour size-jump (adjacent-cell area ratio — the mesh
          gradation the solver actually sees)

        The conditioning-relevant numbers are the *worst* cell
        (``q_min``, ``angle_max_deg``, ``aspect_max``) and the
        poor-cell counts, not the means. Non-2-D-simplex meshes get
        the dimension-agnostic cell-volume-spread subset only.

        Parameters
        ----------
        per_cell : bool, default False
            Also return per-cell arrays (``q``, ``angle_deg``,
            ``aspect``, ``volume``) under ``"per_cell"`` — for
            plotting or locating the bad cells.

        Returns
        -------
        dict
            Aggregate + tail stats. Headline scalars (min/max/counts)
            are MPI-reduced so they are correct in parallel;
            percentiles and the neighbour size-jump are rank-local
            estimates (exact in serial — the convention for the
            mesh-redistribution tooling).

        Examples
        --------
        >>> q = mesh.quality()
        >>> q["q_min"], q["n_q_lt_0p3"], q["aspect_max"]
        >>> mesh.quality(per_cell=True)["per_cell"]["q"]  # to plot
        """
        import numpy as np

        dm = self.dm
        cdim = self.cdim
        cStart, cEnd = dm.getHeightStratum(0)
        pStart, pEnd = dm.getDepthStratum(0)
        vertex_coords = np.asarray(
            dm.getCoordinatesLocal().array).reshape(-1, cdim)

        def _reduce(val, op):
            if uw.mpi.size > 1:
                from mpi4py import MPI as _MPI
                return uw.mpi.comm.allreduce(
                    val, op=getattr(_MPI, op))
            return val

        # A rank owning zero cells contributes the identity element of each
        # reduction rather than raising on an empty array (issue #405).
        def _reduce_min(arr):
            return _reduce(float(arr.min()) if arr.size else float("inf"),
                           "MIN")

        def _reduce_max(arr):
            return _reduce(float(arr.max()) if arr.size else float("-inf"),
                           "MAX")

        def _local_percentile(arr, pct):
            # Rank-local estimate (see the docstring); a rank with no cells
            # has no local distribution to take a percentile of.
            return float(np.percentile(arr, pct)) if arr.size else float("nan")

        tri_vertex_lists = []
        is_simplex2d = cdim == 2
        if is_simplex2d:
            for cell_id in range(cStart, cEnd):
                closure_points = dm.getTransitiveClosure(cell_id)[0]
                cell_vertices = [p - pStart for p in closure_points
                                 if pStart <= p < pEnd]
                if len(cell_vertices) != 3:
                    is_simplex2d = False
                    break
                tri_vertex_lists.append(cell_vertices)

        # Choose the branch COLLECTIVELY. A rank owning zero cells collects no
        # triangles and would otherwise take the volume-only branch (three
        # reductions) while its populated peers took the simplex branch
        # (eleven) — mismatched collective counts, i.e. a hang (issue #405).
        # A starved rank abstains from the vote instead.
        has_cells = cEnd > cStart
        n_simplex_ranks = _reduce(
            int(has_cells and is_simplex2d and bool(tri_vertex_lists)), "SUM")
        n_populated_ranks = _reduce(int(has_cells), "SUM")
        is_simplex2d = (n_populated_ranks > 0
                        and n_simplex_ranks == n_populated_ranks)

        if not is_simplex2d:
            try:
                volume = np.abs(np.array(
                    [dm.computeCellGeometryFVM(cell_id)[0]
                     for cell_id in range(cStart, cEnd)]))
            except Exception:
                volume = np.array([1.0])
            # A rank that owns cells but cannot compute their geometry keeps
            # the unit-volume placeholder; a rank owning NO cells contributes
            # nothing at all, so the global cell count stays honest.
            if not volume.size and has_cells:
                volume = np.array([1.0])
            n_cells = _reduce(int(volume.size), "SUM")
            vol_min = _reduce_min(volume)
            vol_sum = _reduce(float(volume.sum()), "SUM")
            metrics = dict(
                n_cells=n_cells, element="non-2D-simplex",
                vol_min_over_mean=vol_min / (vol_sum / max(n_cells, 1)),
                shape_metrics=None,
                note="shape quality / angle / aspect need a 2-D "
                     "triangle mesh; only volume spread reported")
            if per_cell:
                metrics["per_cell"] = dict(volume=volume)
            return metrics

        # reshape(-1, 3) keeps the (0, 3) shape on a rank with no cells, where
        # np.asarray([]) would be 1-D and the column indexing below would fail.
        tri = np.asarray(tri_vertex_lists, dtype=np.int64).reshape(-1, 3)
        v0, v1, v2 = (vertex_coords[tri[:, 0]],
                      vertex_coords[tri[:, 1]],
                      vertex_coords[tri[:, 2]])
        # Triangle side lengths, each named for the vertex it is opposite
        edge_a = np.linalg.norm(v1 - v2, axis=1)
        edge_b = np.linalg.norm(v2 - v0, axis=1)
        edge_c = np.linalg.norm(v0 - v1, axis=1)
        # 2-D triangle area from the z-component of the edge cross product
        # (numpy 2.0 removed the 2-D np.cross that returned this scalar).
        _e1, _e2 = v1 - v0, v2 - v0
        _cross_z = _e1[:, 0] * _e2[:, 1] - _e1[:, 1] * _e2[:, 0]
        area = np.maximum(0.5 * np.abs(_cross_z), 1.0e-300)
        shape_q = 4.0 * np.sqrt(3.0) * area / (
            edge_a * edge_a + edge_b * edge_b + edge_c * edge_c)

        def _angle_deg(opposite, side1, side2):
            # Interior angle opposite the side `opposite`, law of cosines
            return np.degrees(np.arccos(np.clip(
                (side1 * side1 + side2 * side2 - opposite * opposite)
                / (2.0 * side1 * side2),
                -1.0, 1.0)))
        largest_angle = np.maximum.reduce(
            [_angle_deg(edge_a, edge_b, edge_c),
             _angle_deg(edge_b, edge_c, edge_a),
             _angle_deg(edge_c, edge_a, edge_b)])
        longest_edge = np.maximum.reduce([edge_a, edge_b, edge_c])
        aspect = longest_edge * longest_edge / (2.0 * area)
        # rel_area only ever masks this rank's own cells, so the rank-local
        # mean is the right scale — and an empty rank has no cells to mask.
        rel_area = area / area.mean() if area.size else area

        # Neighbour size-jump: map each (undirected) edge to the triangles
        # sharing it; interior edges (exactly two triangles) contribute the
        # adjacent-cell area ratio — the gradation the solver actually sees.
        edge_to_tris = {}
        for tri_idx, (i, j, k) in enumerate(tri):
            for u, w in ((i, j), (j, k), (k, i)):
                edge_to_tris.setdefault((min(u, w), max(u, w)),
                                        []).append(tri_idx)
        size_jump = np.array([max(area[t]) / min(area[t])
                              for t in edge_to_tris.values() if len(t) == 2]
                             or [1.0])

        n_cells = _reduce(int(tri.shape[0]), "SUM")
        q_sum = _reduce(float(shape_q.sum()), "SUM")
        area_sum = _reduce(float(area.sum()), "SUM")
        metrics = dict(
            n_cells=n_cells, element="2D-simplex",
            q_min=_reduce_min(shape_q),
            q_mean=q_sum / max(n_cells, 1),
            q_p01=_local_percentile(shape_q, 1),
            q_p05=_local_percentile(shape_q, 5),
            n_q_lt_0p3=_reduce(int((shape_q < 0.3).sum()), "SUM"),
            n_q_lt_0p2=_reduce(int((shape_q < 0.2).sum()), "SUM"),
            angle_max_deg=_reduce_max(largest_angle),
            n_angle_gt_150=_reduce(int((largest_angle > 150).sum()), "SUM"),
            n_angle_gt_165=_reduce(int((largest_angle > 165).sum()), "SUM"),
            aspect_max=_reduce_max(aspect),
            aspect_p99=_local_percentile(aspect, 99),
            sizejump_max=float(size_jump.max()),
            sizejump_p99=_local_percentile(size_jump, 99),
            n_big_thin=_reduce(
                int(((rel_area > 2.0) & (aspect > 4.0)).sum()), "SUM"),
            vol_min_over_mean=(_reduce_min(area)
                               / (area_sum / max(n_cells, 1))))
        if per_cell:
            metrics["per_cell"] = dict(
                q=shape_q, angle_deg=largest_angle, aspect=aspect, volume=area)
        return metrics

    def _print_variable_table(self):
        """Print the variable name / components / degree / type table (rank 0)."""
        if len(self.vars) > 0:
            uw.pprint(f"| Variable Name       | component | degree |     type        |")
            uw.pprint(f"| ---------------------------------------------------------- |")
            for vname in self.vars.keys():
                v = self.vars[vname]
                uw.pprint(
                    f"| {v.clean_name:<20}|{v.num_components:^10} |{v.degree:^7} | {v.vtype.name:^15} |"
                )

            uw.pprint(f"| ---------------------------------------------------------- |")
            uw.pprint("\n")
        else:
            uw.pprint(f"No variables are defined on the mesh\n")

    def _print_boundary_table(self, with_sizes=False):
        """Print the boundary-label table (rank 0).

        ``with_sizes=True`` adds the min/max per-rank stratum sizes; those
        gathers are collective, so in that mode every rank must call this
        together.
        """
        import numpy as np

        if len(self.boundaries) > 0:
            if with_sizes:
                uw.pprint(f"| Boundary Name            | ID    | Min Size | Max Size |")
                uw.pprint(f"| ------------------------------------------------------ |")
            else:
                uw.pprint(f"| Boundary Name            | ID    |")
                uw.pprint(f"| -------------------------------- |")
        else:
            uw.pprint(f"No boundary labels are defined on the mesh\n")

        i = 0
        for bd in self.boundaries:
            l = self.dm.getLabel(bd.name)
            if l:
                i = l.getStratumSize(bd.value)
            else:
                i = 0

            if with_sizes:
                ii = uw.utilities.gather_data(np.array([i]), dtype="int")
                uw.pprint(f"| {bd.name:<20}     | {bd.value:<5} | {ii.min():<8} | {ii.max():<8} |")
            else:
                uw.pprint(f"| {bd.name:<20}     | {bd.value:<5} |")

        if with_sizes:
            # TODO(DESIGN): this All_Boundaries row re-gathers the FINAL loop
            # iteration's stratum size (quirk preserved from the original
            # inline table) instead of querying the All_Boundaries label.
            ii = uw.utilities.gather_data(np.array([i]), dtype="int")
            uw.pprint(f"| {'All_Boundaries':<20}     | 1001  | {ii.min():<8} | {ii.max():<8} |")
        else:
            uw.pprint(f"| {'All_Boundaries':<20}     | 1001  |")

        ## UW_Boundaries (stacked label): total of the per-boundary strata
        l = self.dm.getLabel("UW_Boundaries")
        i = 0
        if l:
            for bd in self.boundaries:
                i += l.getStratumSize(bd.value)

        if with_sizes:
            ii = uw.utilities.gather_data(np.array([i]), dtype="int")
            uw.pprint(f"| {'UW_Boundaries':<20}     | --    | {ii.min():<8} | {ii.max():<8} |")
            uw.pprint(f"| ------------------------------------------------------ |")
        else:
            uw.pprint(f"| {'UW_Boundaries':<20}     | --    |")
            uw.pprint(f"| -------------------------------- |")

        uw.pprint("\n")

    def describe(self, depth=4):
        """What this mesh is, as data: dimension, coordinate system, size,
        units and boundaries, with its variables as children."""
        from underworld3.utilities.describe import record
        facts = {"dimension": self.dim, "coordinate dimension": self.cdim}
        try:
            facts["coordinate system"] = self.CoordinateSystem.coordinate_type.name
        except Exception:
            pass
        try:
            nstart, nend = self.dm.getHeightStratum(0)
            facts["cells"] = int(nend - nstart)
        except Exception:
            pass
        units = getattr(self, "units", None)
        if units:
            facts["coordinate units"] = str(units)
        try:
            facts["boundaries"] = [b.name for b in self.boundaries]
        except Exception:
            pass
        try:
            Q = self.quality()
            if Q.get("element") == "2D-simplex":
                facts["cell quality"] = (f"q_min {Q['q_min']:.3f}, mean {Q['q_mean']:.2f}, "
                                         f"{Q['n_q_lt_0p3']} cells below 0.3")
        except Exception:
            pass
        children = []
        if depth > 0:
            for var in list(self.vars.values()):
                if hasattr(var, "describe"):
                    try:
                        children.append(var.describe(depth=depth - 1))
                    except Exception:
                        continue
        summary = f"{self.dim}-D mesh" + (f", {facts['cells']} cells" if "cells" in facts else "")
        return record("mesh", getattr(self, "name", None), summary, facts=facts, children=children)

    def view(self, level=0, format=None):
        """
        Displays mesh information at different levels.

        Parameters
        ----------
        level : int (0 default)
            The display level.
            0, for basic mesh information (variables and boundaries), while level=1 displays detailed mesh information (including PETSc information)
        """

        import numpy as np

        if level == 0:
            # every rank describes (the cell-quality summary is a collective);
            # the renderer prints on rank 0 only
            from underworld3.utilities.describe import view as _view
            _view(self, format=format)
            if uw.is_notebook() and uw.mpi.size == 1:
                uw.visualisation.plot_mesh(self, window_size=(600, 400))
        elif level == 1:
            if uw.mpi.rank == 0:
                print(f"\n")
                print(f"Mesh # {self.instance}: {self.name}\n")
                uw.visualisation.plot_mesh(self)

                # Total number of cells
                nstart, nend = self.dm.getHeightStratum(0)
                num_cells = nend - nstart
                print(f"Number of cells: {num_cells}\n")

            self._print_variable_table()

            ## Boundary information (with collective size gathers)
            self._print_boundary_table(with_sizes=True)

            ## Information on the mesh DM
            self.dm.view()

        else:
            print(
                f"\n Please use view() or view(0) for default view and view(1) for a detailed view of the mesh."
            )

    def view_parallel(self):
        """
        returns the break down of boundary labels from each processor
        """

        import numpy as np

        uw.pprint(f"\n")
        uw.pprint(f"Mesh # {self.instance}: {self.name}\n")

        self._print_variable_table()

        ## Boundary information on each proc

        if len(self.boundaries) > 0:
            uw.pprint(f"| Boundary Name            | ID    | Size | Proc ID      |")
            uw.pprint(f"| ------------------------------------------------------ |")
        else:
            uw.pprint(f"No boundary labels are defined on the mesh\n")

        ### goes through each processor and gets the label size
        with uw.mpi.call_pattern(pattern="sequential"):
            for bd in self.boundaries:
                l = self.dm.getLabel(bd.name)
                if l:
                    i = l.getStratumSize(bd.value)
                else:
                    i = 0
                print(f"| {bd.name:<20}     | {bd.value:<5} | {i:<8} | {uw.mpi.rank:<8} |")

        uw.mpi.barrier()

        if uw.mpi.rank == 0:
            print(f"| ------------------------------------------------------ |")
            print("\n", flush=True)

        ## Information on the mesh DM
        # self.dm.view()

    def clone_dm_hierarchy(self):
        """
        Clone the dm hierarchy on the mesh, its coarse levels moved with the
        finest (:meth:`_move_coarse_levels_with_the_finest`). Collective.
        """

        from underworld3.cython.petsc_maths import dm_force_coordinate_field

        self._move_coarse_levels_with_the_finest()
        dm_hierarchy = self.dm_hierarchy

        # A clone does not carry the coordinate field (DMClone copies the
        # coordinates, not the DMField over them), so PETSc creates it lazily
        # the first time an assembly needs a cell's geometry -- and a rank
        # holding no cells never does in the residual. Creating a PETSc object
        # on the mesh's communicator takes a tag from that communicator, so the
        # ranks' tag counters drift apart, and a later two-sided exchange on it
        # (the next mesh load's label read) waits on messages under a tag the
        # other ranks never use. The field is created here, where every rank
        # clones. dm_force_coordinate_field also strips every label but depth
        # and celltype from the clone's coordinate DM. On a refined mesh the
        # levels' coordinate DMs carry the boundary labels, so the clones lose
        # them; the solver reads its labels from the clone itself, not from its
        # coordinate DM (#96).
        new_dm_hierarchy = []
        for dm in dm_hierarchy:
            clone = dm.clone()
            dm_force_coordinate_field(clone)
            new_dm_hierarchy.append(clone)

        for i, dm in enumerate(new_dm_hierarchy[:-1]):
            new_dm_hierarchy[i + 1].setCoarseDM(new_dm_hierarchy[i])

        return new_dm_hierarchy

    def _surviving_labels(self, subdm, candidates):
        """Return the candidate labels that survive on an extracted submesh DM.

        Both submesh flavours (:meth:`extract_region`, :meth:`extract_surface`)
        need the subset of the parent's boundary / region labels that still
        mark points on the filtered DM, to build the submesh's boundary enum.

        Uses the safe probe order for submesh DMs: enumerate the SUBMESH's
        labels by index (probing parent labels by name on a submesh DM can
        hard-abort PETSc), and check each label's live value set via
        ``getValueIS()`` BEFORE asking for a stratum — calling
        ``getStratumIS(v)`` for a value not in the live set can also
        hard-abort on some labels (cf. the "Centre" pseudo-label).

        Parameters
        ----------
        subdm : PETSc.DMPlex
            The filtered / extracted submesh DM.
        candidates : dict
            Parent label names mapped to their stratum values, in the order
            the surviving enum members should keep.

        Returns
        -------
        dict
            Candidates with a non-empty stratum anywhere on the DM communicator,
            preserving candidate order: the same on every rank, so solver
            boundary registration is rank independent. Collective.
        """
        present = set()
        for i in range(subdm.getNumLabels()):
            name = subdm.getLabelName(i)
            if name not in candidates:
                continue  # internal PETSc label (celltype, depth, ...)
            lab = subdm.getLabel(name)
            if lab is None:
                continue
            try:
                vis = lab.getValueIS()
                vals = (
                    set(int(v) for v in vis.getIndices())
                    if vis is not None else set()
                )
            except Exception:
                # Sanctioned swallow: a label whose value set cannot be
                # queried on the submesh is treated as not-surviving rather
                # than aborting the whole extraction.
                continue
            value = candidates[name]
            if value not in vals:
                continue
            lsis = lab.getStratumIS(value)
            if lsis is not None and lsis.getSize() > 0:
                present.add(name)
        # A boundary may have no points on this rank while present on its peers.
        # Its name must nevertheless be in every rank's enum: boundary-condition
        # registration and solver setup look the same names up on all ranks.
        # (The label itself already exists on every rank: a filtered DM carries
        # the parent's label list, empty strata included.)
        present = set().union(*subdm.comm.tompi4py().allgather(present))
        return {name: v for name, v in candidates.items() if name in present}

    def extract_region(self, label_name, label_value=None):
        """Extract a submesh containing only cells with the given region label.

        Uses ``DMPlexFilter`` to create a new mesh sharing exact node
        positions with the parent. The submesh carries a ``subpoint_is``
        mapping back to the parent for restrict/prolongate operations,
        and a ``parent`` reference.

        Boundary labels from the parent survive the filter. For example,
        an "Internal" boundary on the parent becomes an exterior boundary
        on the submesh and can be referenced by the same name.

        Parameters
        ----------
        label_name : str
            DM label name identifying the region (e.g., ``"Inner"``).
        label_value : int, optional
            Stratum value within the label. If ``None``, uses
            ``mesh.regions.<label_name>.value`` when available.

        Returns
        -------
        Mesh
            A new mesh covering only the specified region.

        Examples
        --------
        >>> full_mesh = uw.meshing.AnnulusInternalBoundary(...)
        >>> rock_mesh = full_mesh.extract_region("Inner")
        >>> rock_mesh.parent is full_mesh
        True
        """
        from underworld3.cython.petsc_discretisation import petsc_dm_filter_by_label

        # Resolve label value
        if label_value is None:
            if self.regions is not None:
                try:
                    label_value = self.regions[label_name].value
                except KeyError:
                    raise ValueError(
                        f"Region '{label_name}' not found. "
                        f"Available: {[r.name for r in self.regions]}"
                    )
            else:
                raise ValueError(
                    "No regions defined on this mesh. Provide label_value explicitly."
                )

        # Filter the DM
        subdm = petsc_dm_filter_by_label(self.dm, label_name, label_value)
        subdm.markBoundaryFaces("All_Boundaries", 1001)

        # Build boundaries enum from labels that survived the filter
        # (DMPlexFilter preserves parent labels on the submesh)
        candidates = {}
        if self.boundaries is not None:
            for b in self.boundaries:
                if b.name in ("Null_Boundary", "All_Boundaries"):
                    continue
                candidates[b.name] = b.value
        if self.regions is not None:
            for r in self.regions:
                candidates[r.name] = r.value

        surviving = self._surviving_labels(subdm, candidates)
        sub_boundaries = Enum("Boundaries", surviving) if surviving else None

        # Get the subpoint IS before wrapping (the Mesh constructor may modify the DM)
        subpoint_is = subdm.getSubpointIS()

        # Construct the submesh
        sub_mesh = Mesh(
            subdm,
            degree=self.degree,
            qdegree=self.qdegree,
            boundaries=sub_boundaries,
            coordinate_system_type=self.CoordinateSystemType,
            verbose=False,
            _preserve_partition=True,
        )

        # Store lineage
        sub_mesh.parent = self
        sub_mesh._relationship_kind = "submesh"
        sub_mesh.subpoint_is = subpoint_is
        sub_mesh._parent_mesh_version = self._mesh_version
        sub_mesh._extract_label_name = label_name
        sub_mesh._extract_label_value = label_value

        # Inherit regions from parent (for nested extraction)
        sub_mesh.regions = self.regions

        # Cache for DOF mappings (built lazily on first restrict/prolongate)
        sub_mesh._dof_maps = {}

        # Build and cache the vertex map now (before any deformation)
        sub_mesh._build_vertex_map()

        # Register with parent for coordinate sync notifications
        self._registered_submeshes.add(sub_mesh)

        return sub_mesh

    def extract_surface(self, label_name, label_value=None, verbose=False):
        """Extract the codimension-1 surface marked by ``label_name`` as a mesh.

        The third submesh flavour (alongside :meth:`extract_region`, which
        filters cells of the *same* dimension): a *surface submesh* is a real
        :class:`Mesh` for the parent's codim-1 boundary stratum, sharing exact
        vertex positions with the parent. On a 3D ``SphericalShell``,
        ``shell.extract_surface("Upper")`` returns a 2-manifold embedded in
        3-space (``dim = parent.dim - 1``, ``cdim = parent.cdim``).

        Mechanism: ``DMPlexCreateSubmesh`` on the face label produces a cd-1
        DM but retains an upward-DAG phantom stratum (one point per parent
        volume cell) that breaks closure-based navigation; ``DMPlexFilter`` on
        ``(depth, dim-1)`` strips it, leaving a clean standalone manifold. The
        two subpoint IS's compose into a single surface→parent point map.

        Parent ↔ submesh DOF transfer reuses :meth:`restrict` / :meth:`prolongate`
        (the same KDTree coordinate-match-at-1e-10 path as ``extract_region``);
        surface vertices are an *exact* subset of the parent's, so it is
        bit-exact.

        Parameters
        ----------
        label_name : str
            Name of the parent boundary label whose marked faces become the
            cells of the surface submesh (e.g. ``"Upper"``).
        label_value : int, optional
            Stratum value within the label. If ``None``, resolved from
            ``self.boundaries[label_name].value``.

        Notes
        -----
        Collective on the parent communicator: every rank must call this method,
        including ranks with no local marked faces.

        Returns
        -------
        Mesh
            A surface mesh with ``parent`` set to this mesh and the standard
            submesh lineage (``subpoint_is``, registration with
            ``_registered_submeshes``).

        Raises
        ------
        ValueError
            If ``label_name`` is missing from the parent or its face stratum
            is empty (loud-fail contract — no degenerate-mesh fallback).
        """
        from underworld3.cython.petsc_discretisation import (
            petsc_dm_create_submesh_from_label,
            petsc_dm_filter_by_label,
        )

        # --- resolve the label value (from boundaries, not regions) ---
        if label_value is None:
            if self.boundaries is None:
                raise ValueError(
                    "No boundaries defined on this mesh. "
                    "Provide label_value explicitly."
                )
            try:
                label_value = self.boundaries[label_name].value
            except KeyError:
                raise ValueError(
                    f"Boundary '{label_name}' not found on parent mesh. "
                    f"Available: {[b.name for b in self.boundaries]}"
                )

        # Reject globally empty surfaces, not ranks outside the surface.
        # NB: never call getStratumIS(v) for a value not in the live value set
        # — that hard-aborts PETSc on some labels (cf. the "Centre" pseudo-
        # label). Probe getValueIS() first.
        # getLabel returns a null handle, not None, for a missing label, and
        # getValueIS on it aborts PETSc: ask hasLabel first.
        vals_is = (self.dm.getLabel(label_name).getValueIS()
                   if self.dm.hasLabel(label_name) else None)
        live_values = (
            set(int(v) for v in vals_is.getIndices())
            if vals_is is not None else set()
        )
        sis = (self.dm.getLabel(label_name).getStratumIS(label_value)
               if int(label_value) in live_values else None)
        local_faces = sis.getSize() if sis is not None else 0
        if uw.mpi.comm.allreduce(local_faces) == 0:
            raise ValueError(
                f"Label '{label_name}' (value {label_value}) has a globally empty "
                f"face stratum. There is no surface to extract."
            )

        # Stage 1: cd-1 DM (with the phantom upward-DAG stratum).
        sub_with_phantoms = petsc_dm_create_submesh_from_label(
            self.dm, label_name, label_value, marked_faces=True,
        )
        # Stage 2: strip the phantom — keep only the surface cells (height-0
        # of the cd-1 chart, i.e. depth dim-1) and their downward closure.
        surf_dm = petsc_dm_filter_by_label(
            sub_with_phantoms, "depth", self.dim - 1,
        )

        # Compose the two subpoint maps (surf -> sub1 -> parent) BEFORE the
        # Mesh constructor wraps the DM (constructor side-effects can
        # invalidate cached IS handles).
        stage1_sp = sub_with_phantoms.getSubpointIS()
        stage2_sp = surf_dm.getSubpointIS()
        composed_indices = stage1_sp.getIndices()[stage2_sp.getIndices()]
        subpoint_is = PETSc.IS().createGeneral(
            composed_indices, comm=surf_dm.getComm(),
        )

        # Surviving boundaries on the surface submesh (safe getValueIS-first
        # probe; see _surviving_labels). "Centre" is additionally excluded
        # here: it is a pseudo-label with no persisted stratum.
        sub_boundaries = None
        if self.boundaries is not None:
            candidates = {
                b.name: b.value
                for b in self.boundaries
                if b.name not in ("Null_Boundary", "All_Boundaries", "Centre")
            }
            surviving = self._surviving_labels(surf_dm, candidates)
            sub_boundaries = Enum("Boundaries", surviving) if surviving else None

        # Construct the surface Mesh (dim = parent.dim - 1, cdim preserved).
        surf_mesh = Mesh(
            surf_dm,
            degree=self.degree,
            qdegree=self.qdegree,
            boundaries=sub_boundaries,
            coordinate_system_type=self.CoordinateSystemType,
            verbose=verbose,
            _preserve_partition=True,
        )

        # Submesh lineage — same shape as extract_region
        surf_mesh.parent = self
        surf_mesh._relationship_kind = "submesh"
        surf_mesh.subpoint_is = subpoint_is
        surf_mesh._parent_mesh_version = self._mesh_version
        surf_mesh._extract_label_name = label_name
        surf_mesh._extract_label_value = label_value
        surf_mesh._is_surface_submesh = True  # disambiguates from extract_region
        surf_mesh.regions = self.regions
        surf_mesh._dof_maps = {}

        # Vertex map (sub_rows -> parent_rows for coincident vertices) — the
        # same coordinate-coincidence build as extract_region. Surface
        # vertices are an exact subset of the parent's, so the 1e-10 match
        # is bit-exact. (The issue-#197 breakage that once forced an inline
        # copy here was fixed in _build_vertex_map itself.)
        surf_mesh._build_vertex_map()

        # Register with parent for coordinate sync notifications
        self._registered_submeshes.add(surf_mesh)

        return surf_mesh

    def _build_vertex_map(self):
        """Build vertex index mapping between submesh and parent.

        Uses coordinate matching at extraction time (before any
        deformation). Cached permanently since topology doesn't change.
        """
        if hasattr(self, "_vertex_map") and self._vertex_map is not None:
            return self._vertex_map

        # Build a KDTree directly on the coordinate arrays rather than
        # ``self.X._get_kdtree()`` — ``mesh.X`` is a CoordinateSystem, which has
        # no ``_get_kdtree`` (that lives on MeshVariable/swarm vars), so the old
        # call raised AttributeError on every extract_region (UW3 issue #197).
        # This mirrors the proven inline path in ``extract_surface``: submesh
        # vertices are an exact subset of the parent's, so the 1e-10 coincidence
        # match is bit-exact.
        import underworld3 as _uw

        sub_coords = numpy.asarray(self._coords)
        parent_coords = numpy.asarray(self.parent._coords)
        tree = _uw.kdtree.KDTree(sub_coords)
        dists, indices = tree.query(parent_coords, sqr_dists=False)
        dists = numpy.asarray(dists).reshape(-1)
        indices = numpy.asarray(indices).reshape(-1)
        matched = dists < 1.0e-10

        # parent_rows[i] -> sub_rows[i]: matched vertex pairs
        parent_rows = numpy.where(matched)[0]
        sub_rows = indices[matched]

        self._vertex_map = (sub_rows, parent_rows)
        return self._vertex_map

    def sync_coordinates_from_parent(self):
        """Update submesh coordinates from the parent mesh.

        Called automatically when the parent mesh deforms. Uses the
        cached vertex map to copy parent vertex positions to the
        submesh, then calls ``_deform_mesh`` to rebuild geometry.

        Raises
        ------
        ValueError
            If this mesh has no parent.
        """
        if self.parent is None:
            raise ValueError("sync_coordinates_from_parent requires a submesh")

        sub_rows, parent_rows = self._build_vertex_map()

        # Model coordinates, the frame _deform_mesh writes.
        new_sub_coords = numpy.array(self._coords).reshape(-1, self.cdim)
        parent_coords = numpy.asarray(self.parent._coords).reshape(-1, self.parent.cdim)
        new_sub_coords[sub_rows] = parent_coords[parent_rows]

        # Submesh follows its parent's geometry; this is a sanctioned
        # internal coordinate move (the parent owns the transfer).
        with self._coord_mutation():
            self._deform_mesh(new_sub_coords)
        self._parent_mesh_version = self.parent._mesh_version

    # --- shared DM-replacement helpers (submesh re-extraction + adapt) ---

    def _destroy_variable_petsc_state(self, var):
        """Destroy a variable's PETSc vectors and drop its cached data views.

        Required before re-initialising variables on a REPLACED DM (submesh
        re-extraction, adaptation): a stale lvec/gvec still carries field_ids
        from the old DM, and createSubDM on the new DM fails while any
        variable holds one (#48).
        """
        if var._lvec is not None:
            var._lvec.destroy()
            var._lvec = None
        if var._gvec is not None:
            var._gvec.destroy()
            var._gvec = None
        if hasattr(var, '_canonical_data'):
            var._canonical_data = None
        if hasattr(var, '_cached_data_array'):
            var._cached_data_array = None

    def _reinit_variable_on_new_dm(self, var):
        """Re-create a variable's discretisation and vectors on the current DM.

        The variable's data comes back zeroed; transferring old values is the
        caller's responsibility — see :meth:`_idw_transfer_to_var` (submesh
        re-extraction) and :meth:`adapt`'s symbol re-evaluation, the two
        deliberately different transfer strategies.
        """
        var._setup_ds()
        var._set_vec(available=True)

    @staticmethod
    def _any_rank_failed(failure):
        """Whether ``failure`` is set on any rank, the same answer on all of them.
        COLLECTIVE, on the communicator no PETSc object shares."""
        return uw.mpi.first_verdict(
            None if failure is None else f"{type(failure).__name__}: {failure}",
            site="Mesh._any_rank_failed") is not None

    def _idw_transfer_to_var(self, old_coords, old_data, var):
        """Inverse-distance-weighted transfer of backed-up DOF values.

        Submesh re-extraction's transfer strategy: each new DOF value is the
        1/d-weighted average of its dim+1 nearest old DOFs. (:meth:`adapt`
        instead re-evaluates each variable's SYMBOL at the new DOF
        coordinates — an intentional difference, do not merge the two.)
        """
        tree = uw.kdtree.KDTree(old_coords)
        nnn = 3 if self.dim == 2 else 4
        dists, indices = tree.query(var.coords, k=nnn, sqr_dists=False)

        # Inverse distance weighting
        weights = 1.0 / (dists + 1e-30)
        weights /= weights.sum(axis=1, keepdims=True)
        new_data = numpy.zeros_like(var.data)
        for i in range(nnn):
            new_data += weights[:, i:i+1] * old_data[indices[:, i]]

        var.pack_raw_data_to_petsc(new_data, sync=True)

    def _invalidate_caches_after_dm_change(self, reason):
        """Mark solvers for rebuild and drop geometry-keyed caches.

        Shared tail of every DM replacement (submesh re-extraction,
        adaptation): solvers must not trust their assembled SNES/DM, and the
        evaluation / DMInterpolation caches keyed on the old geometry must
        not serve stale results.
        """
        for solver in self._equation_systems_register:
            if solver is not None and hasattr(solver, 'is_setup'):
                solver.is_setup = False

        self._evaluation_hash = None
        self._evaluation_interpolated_results = None
        if hasattr(self, '_dminterpolation_cache'):
            self._dminterpolation_cache.invalidate_all(reason=reason)

    def _re_extract_from_parent(self, verbose=False):
        """Re-extract this submesh from the adapted parent mesh.

        Called automatically when the parent mesh adapts. Replaces the
        DM, rebuilds coordinates and vertex map, and reinitialises all
        MeshVariables on the new submesh (reset to zero).

        The Python object is updated in-place — external references
        to this submesh remain valid.
        """
        import underworld3 as uw
        from underworld3.cython.petsc_discretisation import petsc_dm_filter_by_label

        if self.parent is None:
            raise ValueError("_re_extract_from_parent requires a submesh")

        # Find which region label this submesh was extracted from
        # (stored at extraction time)
        if not hasattr(self, '_extract_label_name') or not hasattr(self, '_extract_label_value'):
            raise RuntimeError(
                "Cannot re-extract: submesh doesn't know its extraction label. "
                "Was it created with extract_region()?"
            )

        label_name = self._extract_label_name
        label_value = self._extract_label_value

        if verbose:
            uw.pprint(f"Re-extracting submesh '{label_name}' from adapted parent...")

        # Extract new DM
        new_subdm = petsc_dm_filter_by_label(self.parent.dm, label_name, label_value)
        new_subdm.markBoundaryFaces("All_Boundaries", 1001)

        # Back up old variable data and coordinates for interpolation
        old_vars = {}
        old_var_backups = {}
        for var_name, var in self._vars.items():
            if var is not None:
                old_vars[var_name] = var
                try:
                    if var._lvec is not None and var.data.size > 0:
                        old_var_backups[var_name] = (
                            numpy.array(var.coords),  # old DOF coords
                            numpy.array(var.data),     # old DOF values
                        )
                except Exception:
                    pass

        # Update DM in-place
        with self._mesh_update_lock:
            self.dm = new_subdm
            self.subpoint_is = new_subdm.getSubpointIS()

            # Rebuild coordinates with the shared coordinate-update callback
            self._install_coords_array(verbose=False)

            self._mesh_version += 1
            self._topology_version += 1
            self.nuke_coords_and_rebuild(verbose=False)
            # another topology: what this mesh was made with is its new grid
            self._record_as_built()

        # Rebuild vertex map (for restrict/prolongate)
        self._vertex_map = None
        self._build_vertex_map()

        # Invalidate DOF maps
        self._dof_maps = {}

        # Reinitialise variables on the new DM.
        # TODO(DESIGN): adapt() destroys ALL variable vectors upfront before
        # any _setup_ds (#48); this per-variable destroy order predates that
        # fix and has not bitten on submeshes — align when next touched.
        for var_name, old_var in old_vars.items():
            try:
                self._destroy_variable_petsc_state(old_var)
                self._reinit_variable_on_new_dm(old_var)

                # Interpolate from backed-up data via kd-tree IDW
                if var_name in old_var_backups:
                    try:
                        old_coords, old_data = old_var_backups[var_name]
                        self._idw_transfer_to_var(old_coords, old_data, old_var)
                        if verbose:
                            uw.pprint(f"  Submesh variable '{var_name}' transferred")
                    except Exception as e2:
                        if verbose:
                            uw.pprint(f"  Submesh variable '{var_name}' reset (transfer failed: {e2})")
                else:
                    if verbose:
                        uw.pprint(f"  Submesh variable '{var_name}' reset")
            except Exception as e:
                if verbose:
                    uw.pprint(f"  Warning: failed to reinitialise '{var_name}': {e}")

        # Mark solvers for rebuild and clear geometry-keyed caches
        self._invalidate_caches_after_dm_change(reason="submesh_re_extraction")

        self._parent_mesh_version = self.parent._mesh_version

        if verbose:
            uw.pprint(f"  Submesh re-extracted: {self.dm.getChart()}")

    def _build_dof_map(self, parent_var, sub_var):
        """Build a DOF-level index mapping between parent and submesh variables.

        Uses coordinate matching on DOF coordinates (exact match from
        DMPlexFilter shared nodes). Cached per variable pair.

        Returns (sub_rows, parent_rows) — numpy arrays of matching DOF indices.
        """
        import numpy as np

        key = (id(parent_var), id(sub_var))
        if key in self._dof_maps:
            return self._dof_maps[key]

        tree = sub_var._get_kdtree()
        dists, indices = tree.query(parent_var.coords_nd, sqr_dists=False)
        matched = dists < 1.0e-10

        # indices[matched] maps parent row → sub row
        parent_rows = np.where(matched)[0]
        sub_rows = indices[matched]

        if len(sub_rows) != sub_var.data.shape[0]:
            import warnings
            warnings.warn(
                f"DOF mapping: matched {len(sub_rows)} of "
                f"{sub_var.data.shape[0]} submesh DOFs"
            )

        result = (sub_rows, parent_rows)
        self._dof_maps[key] = result
        return result

    def restrict(self, parent_var, sub_var, mode="replace"):
        """Copy data from a parent-mesh variable to a submesh variable.

        Parameters
        ----------
        parent_var : MeshVariable
            Source variable on the parent mesh.
        sub_var : MeshVariable
            Destination variable on this (sub)mesh.
        mode : str
            ``"replace"`` overwrites submesh values (INSERT_VALUES).
            ``"add"`` adds parent values into submesh (ADD_VALUES).

        Raises
        ------
        ValueError
            If this mesh has no parent, or the variable meshes don't match.
        """
        if self.parent is None:
            raise ValueError("restrict requires a submesh (parent is None)")
        if parent_var.mesh is not self.parent:
            raise ValueError("parent_var must be on this mesh's parent")
        if sub_var.mesh is not self:
            raise ValueError("sub_var must be on this mesh")

        sub_rows, parent_rows = self._build_dof_map(parent_var, sub_var)

        # Copy, modify, then write through pack_raw_data_to_petsc
        # to properly sync the PETSc Vec without callback issues
        new_data = numpy.array(sub_var.data)

        if mode == "replace":
            new_data[sub_rows] = parent_var.data[parent_rows]
        elif mode == "add":
            new_data[sub_rows] += parent_var.data[parent_rows]
        else:
            raise ValueError(f"mode must be 'replace' or 'add', got '{mode}'")

        sub_var.pack_raw_data_to_petsc(new_data, sync=True)

    def _reduce_injection(self, parent_var, sub_var, sub_rows, parent_rows):
        """Combine every rank's copy of each injected value at its parent owner.

        Returns ``(matched, injected)``: a mask over the parent variable's local
        rows that received a submesh value on any rank, and the value for each
        (the mean of the agreeing copies). Collective; raises on every rank if
        shared copies disagree or are not finite. See :meth:`prolongate`.
        """
        from mpi4py import MPI

        shape = numpy.asarray(parent_var.data).shape
        indexset, field_dm = self.parent.dm.createSubDM(parent_var.field_id)
        values = parent_var.vec.duplicate()
        counts = parent_var.vec.duplicate()
        global_values = parent_var._gvec.duplicate()
        global_counts = parent_var._gvec.duplicate()
        overlap = None
        try:
            values.set(0.0)
            counts.set(0.0)
            # Variable-to-variable injection copies the stored nondimensional values.
            source = numpy.asarray(sub_var.data)[sub_rows]
            values.array.reshape(shape)[parent_rows] = source
            # Reconcile every coincident copy through the DOF overlap, including
            # owners with no local child match. Neutral entries do not contribute.
            minimum = numpy.full(values.getLocalSize(), numpy.inf)
            maximum = numpy.full(values.getLocalSize(), -numpy.inf)
            minimum.reshape(shape)[parent_rows] = source
            maximum.reshape(shape)[parent_rows] = source
            if uw.mpi.size > 1:
                overlap = field_dm.getSectionSF()
                owned_minimum = numpy.full(global_values.getLocalSize(), numpy.inf)
                owned_maximum = numpy.full(global_values.getLocalSize(), -numpy.inf)
                # Section-SF roots use the owned global-vector layout; leaves
                # use the local vector, which also includes ghost entries.
                for leaves, roots, operation in (
                    (minimum, owned_minimum, MPI.MIN),
                    (maximum, owned_maximum, MPI.MAX),
                ):
                    overlap.reduceBegin(MPI.DOUBLE, leaves, roots, operation)
                    overlap.reduceEnd(MPI.DOUBLE, leaves, roots, operation)
                minimum, maximum = owned_minimum, owned_maximum
            present = minimum <= maximum
            disagree = not numpy.all(numpy.isclose(
                minimum[present], maximum[present], rtol=1e-12, atol=1e-14,
            ))
            invalid = disagree or not numpy.all(numpy.isfinite(source))
            if uw.mpi.comm.allreduce(int(invalid)):
                raise ValueError(
                    "prolongate received inconsistent or nonfinite shared submesh values; "
                    "synchronize the source field before injection"
                )
            counts.array.reshape(shape)[parent_rows] = 1.0
            global_values.set(0.0)
            global_counts.set(0.0)
            field_dm.localToGlobal(values, global_values, addv=PETSc.InsertMode.ADD_VALUES)
            field_dm.localToGlobal(counts, global_counts, addv=PETSc.InsertMode.ADD_VALUES)
            field_dm.globalToLocal(global_values, values, addv=False)
            field_dm.globalToLocal(global_counts, counts, addv=False)
            multiplicity = counts.array.reshape(shape)
            matched = multiplicity > 0
            return matched, values.array.reshape(shape)[matched] / multiplicity[matched]
        finally:
            # The section SF is a reference the DM keeps; holding it here and not
            # releasing it grew memory on every parallel prolongate (#858 review).
            if overlap is not None:
                overlap.destroy()
            values.destroy()
            counts.destroy()
            global_values.destroy()
            global_counts.destroy()
            field_dm.destroy()
            indexset.destroy()

    def prolongate(self, sub_var, parent_var, mode="replace"):
        """Copy data from a submesh variable to a parent-mesh variable.

        Parameters
        ----------
        sub_var : MeshVariable
            Source variable on this (sub)mesh.
        parent_var : MeshVariable
            Destination variable on the parent mesh.
        mode : str
            ``"replace"`` overwrites parent values at submesh DOFs.
            ``"add"`` adds submesh values into parent.

        Notes
        -----
        A parent DOF owner need not retain any extracted-region cells. Local
        coordinate matches can therefore exist only on another rank's parent
        ghosts. Reduce matching contributions and their multiplicities through
        the parent field DM before writing owner values. Shared copies must
        agree within ``1e-14 + 1e-12 * abs(value)``; inconsistent values raise
        collectively before modifying the target. Averaging agreeing copies
        preserves injection, including ``add`` semantics; unmatched
        parent DOFs keep their original values. No global coordinate gather or
        interpolation is used.

        Raises
        ------
        ValueError
            If this mesh has no parent, or the variable meshes don't match.
        """
        if self.parent is None:
            raise ValueError("prolongate requires a submesh (parent is None)")
        if parent_var.mesh is not self.parent:
            raise ValueError("parent_var must be on this mesh's parent")
        if sub_var.mesh is not self:
            raise ValueError("sub_var must be on this mesh")

        sub_rows, parent_rows = self._build_dof_map(parent_var, sub_var)

        if mode not in ("replace", "add"):
            raise ValueError(f"mode must be 'replace' or 'add', got '{mode}'")

        new_data = numpy.array(parent_var.data)
        matched, injected = self._reduce_injection(parent_var, sub_var, sub_rows, parent_rows)
        if mode == "replace":
            new_data[matched] = injected
        else:
            new_data[matched] += injected
        parent_var.pack_raw_data_to_petsc(new_data, sync=True)

        parent_var._data_is_dirty = True

    # ------------------------------------------------------------------ #
    #  Refinement-child transfers (SBR adapt-on-top; self is the CHILD)
    #
    #  Unlike the submesh restrict/prolongate above (DOFs coincide via
    #  ``subpoint_is``), an adapt() child is *bigger* than its parent and the
    #  DOFs do not coincide. Direction therefore flips:
    #    parent (coarse) -> child (fine)  = PROLONGATE  (FE-exact custom-P)
    #    child  (fine)   -> parent (coarse) = RESTRICT  (injection at shared nodes)
    #  Serial uses the structured barycentric custom-P / nearest-node injection
    #  (FE-exact, the quality path); parallel (np>1) falls back to the
    #  partition-agnostic ``global_evaluate`` REMAP (swarm-migration based).
    # ------------------------------------------------------------------ #

    def _refine_prolongate(self, parent_var, child_var, mode="replace"):
        """Coarse parent -> fine child interpolation (this mesh is the child)."""
        if self._relationship_kind != "refinement":
            raise ValueError("_refine_prolongate requires an adapt() refinement child")
        pv = getattr(parent_var, "_base_var", parent_var)
        cv = getattr(child_var, "_base_var", child_var)

        if uw.mpi.size > 1:
            from underworld3.discretisation.discretisation_mesh_variables import _evaluated_in_storage_layout
            # Evaluated at the non-dimensional coordinates the DM holds, and laid out
            # by _data_layout, which a flat reshape is not for a MATRIX or a
            # symmetric tensor.
            from underworld3.function.functions_unit_system import _internal_resampling
            with _internal_resampling():
                out = _evaluated_in_storage_layout(
                    cv, uw.function.global_evaluate(pv.sym, numpy.asarray(cv.coords_nd)))
        else:
            from underworld3.utilities import custom_mg
            cc = numpy.asarray(self.parent._get_coords_for_basis(pv.degree, pv.continuous))
            fc = numpy.asarray(self._get_coords_for_basis(cv.degree, cv.continuous))
            # A field transfer needs every row right, not every coarse column
            # reached: the orphan repair (a multigrid fix, #424) would overwrite
            # rows with an injection from a far node.
            P = custom_mg.barycentric_prolongation(cc, fc, repair_orphans=False)
            out = (P @ numpy.asarray(pv.data)).reshape(cv.data.shape)

        new = numpy.array(cv.data)
        if mode == "replace":
            new[:] = out
        elif mode == "add":
            new[:] += out
        else:
            raise ValueError(f"mode must be 'replace' or 'add', got '{mode}'")
        cv.pack_raw_data_to_petsc(new, sync=True)

    def _refine_restrict(self, child_var, parent_var, mode="replace"):
        """Fine child -> coarse parent injection (this mesh is the child)."""
        if self._relationship_kind != "refinement":
            raise ValueError("_refine_restrict requires an adapt() refinement child")
        pv = getattr(parent_var, "_base_var", parent_var)
        cv = getattr(child_var, "_base_var", child_var)

        if uw.mpi.size > 1:
            from underworld3.discretisation.discretisation_mesh_variables import _evaluated_in_storage_layout
            # Evaluated at the non-dimensional coordinates the DM holds, and laid out
            # by _data_layout, which a flat reshape is not for a MATRIX or a
            # symmetric tensor.
            from underworld3.function.functions_unit_system import _internal_resampling
            with _internal_resampling():
                out = _evaluated_in_storage_layout(
                    pv, uw.function.global_evaluate(cv.sym, numpy.asarray(pv.coords_nd)))
        else:
            from underworld3.utilities import custom_mg
            cc = numpy.asarray(self.parent._get_coords_for_basis(pv.degree, pv.continuous))
            fc = numpy.asarray(self._get_coords_for_basis(cv.degree, cv.continuous))
            if getattr(self, "_refine_dofs_coincide", True):
                from scipy.spatial import cKDTree
                # nested SBR: every coarse DOF coincides with a fine DOF (P1) or
                # sits on a fine element edge (P2) -> nearest fine node is exact.
                _, idx = cKDTree(fc).query(cc)
                out = numpy.asarray(cv.data)[idx].reshape(pv.data.shape)
            else:
                # A child that MOVED parent nodes — adding a conforming surface
                # snaps vertices onto it — has no coincident DOF to inject from.
                # Nearest-node still returns that vertex, so the query succeeds
                # and silently reports the field at the DISPLACED position, an
                # O(snap_frac x h) error that nothing downstream can see.
                # Interpolate instead, which is what the parallel path above does.
                # The child's DOFs are the "coarse" cloud here and outnumber
                # the parent's, so most of them are orphans; the repair (a
                # multigrid fix, #424) overwrote a parent row with an
                # injection from a nearby child node for each one, an O(h)
                # error on every such row. A field transfer needs no repair.
                P = custom_mg.barycentric_prolongation(fc, cc, repair_orphans=False)
                out = (P @ numpy.asarray(cv.data)).reshape(pv.data.shape)

        new = numpy.array(pv.data)
        if mode == "replace":
            new[:] = out
        elif mode == "add":
            new[:] += out
        else:
            raise ValueError(f"mode must be 'replace' or 'add', got '{mode}'")
        pv.pack_raw_data_to_petsc(new, sync=True)
        pv._data_is_dirty = True

    def nuke_coords_and_rebuild(
        self,
        verbose=False,
        active_vars=None,
    ):
        """Rebuild DM/DS, the kd-tree, mesh sizes, and per-variable DOF
        coordinate caches after a coordinate change.

        ``active_vars`` (optional set/list of MeshVariables): restrict
        the per-variable DOF coordinate-cache recomputation to this set.
        When ``None`` (default) every registered variable is
        recomputed eagerly, matching the BUGFIX(#130) collective-safe
        behaviour. Movers that thread their own work-vars through
        ``_deform_mesh(..., active_vars=...)`` skip recomputing the
        non-mover variables n_outer× during the inner sweep; the
        wrapper does one final ``_deform_mesh`` (or a direct
        ``nuke_coords_and_rebuild()``) with ``active_vars=None`` at
        sweep exit to bring the full cache back into sync.

        Naming note: "nuke and rebuild" historically referred to the
        DS+DM tear-down/recreate; what was called "refill" of the
        per-variable cache (line 1890 in the old code) is in fact
        *recomputation* of each variable's DOF coordinates from the new
        mesh coordinates — the storage is per-variable, the values are
        derived. The ``active_vars`` whitelist controls which of those
        recomputations runs now versus deferring to the next full
        rebuild.
        """
        # This is a reversion to the old version (3.15 compatible which seems to work in 3.16 too)
        #
        #

        # Geometry generation counter. First call (construction) -> 0; every
        # later call means the coordinates changed (deform / adapt /
        # re-extract), which invalidates factory-declared analytic boundary
        # normals (see the boundary_normals setter and canonical_normal).
        self._geometry_version = getattr(self, "_geometry_version", -1) + 1

        self.dm.clearDS()
        self.dm.createDS()

        if verbose:
            uw.pprint(f"PETScDS - (re) initialised")

        self._coord_array = {}
        # Cleared with _coord_array because both describe the same node layout:
        # the coordinates and which cell owns each of them. Topology only, so it
        # survives node motion — but it is invalidated by the same re-creation
        # of the DS that invalidates the coordinates.
        self._cell_node_array = {}

        # let's go ahead and do an initial projection from linear (the default)
        # to linear. this really is a nothing operation, but a
        # side effect of this operation is that coordinate DM DMField is
        # converted to the required `PetscFE` type. this may become necessary
        # later where we call the interpolation routines to project from the linear
        # mesh coordinates to other mesh coordinates.

        # Dual-space options control node placement on simplices and must be set
        # before createDefault(). Mesh coordinates are degree 1 (#978), with
        # nodes at the vertices only.
        options = PETSc.Options()
        fe_prefix = f"meshproj_{self.mesh_instances}_"
        fe_keys = {f"{fe_prefix}petscspace_degree": self.degree,
                   f"{fe_prefix}petscdualspace_lagrange_continuity": True,
                   f"{fe_prefix}petscdualspace_lagrange_node_endpoints": False}
        for key, value in fe_keys.items():
            options.setValue(key, value)

        self.petsc_fe = PETSc.FE().createDefault(
            self.dim,
            self.cdim,
            self.isSimplex,
            self.qdegree,
            fe_prefix,
        )
        # createDefault has read them; left in place they grew the global options
        # database by three keys for every mesh ever built (#950)
        for key in fe_keys:
            options.delValue(key)

        if verbose and uw.mpi.rank == 0:
            print(
                f"PETScFE - (re) initialised",
                flush=True,
            )

        if PETSc.Sys.getVersion() <= (3, 20, 5) and PETSc.Sys.getVersionInfo()["release"] == True:
            self.dm.projectCoordinates(self.petsc_fe)
        elif hasattr(self.dm, "createCoordinateSpace"):
            # Use createCoordinateSpace rather than setCoordinateDisc.
            # setCoordinateDisc with a user-created FE leaves the coordinate
            # dual space without proper point subspaces, causing
            # DMPlexComputeBdIntegral to segfault/deadlock (issue #96).
            # createCoordinateSpace builds the FE internally with correct
            # subspace initialisation. The coordinates are carried across by
            # UW3's copy of PETSc's interpolator: PETSc's own projection of a
            # degree >= 2 space cannot be assembled on a rank that holds cells
            # but owns none of their nodes (#902).
            from underworld3.cython.petsc_discretisation import (
                petsc_dm_create_coordinate_space_within_plex,
            )
            petsc_dm_create_coordinate_space_within_plex(self.dm, self.degree)

            # Issue #96 fix: Force coordinate field creation and strip
            # boundary labels from the coordinate DM. createCoordinateSpace
            # clears the coordinate field cache. Without this, BdIntegral
            # lazily recreates the field by cloning mesh.dm (with boundary
            # labels), causing DMCompleteBCLabels_Internal MPI errors.
            from underworld3.cython.petsc_maths import dm_force_coordinate_field
            dm_force_coordinate_field(self.dm)
        elif PETSc.Sys.getVersion() >= (3, 24, 0):
            self.dm.setCoordinateDisc(disc=self.petsc_fe, localized=False, project=False)
        else:
            self.dm.setCoordinateDisc(disc=self.petsc_fe, project=False)

        if verbose and uw.mpi.rank == 0:
            print(
                f"PETSc DM - coordinates",
                flush=True,
            )

        # now set copy of this array into dictionary
        arr = self.dm.getCoordinatesLocal().array

        key = (
            self.isSimplex,
            self.degree,
            True,
        )  # True here assumes continuous basis for coordinates ...

        self._coord_array[key] = arr.reshape(-1, self.cdim).copy()

        # invalidate the cell-search k-d tree and the mesh centroid data / rebuild
        #

        if verbose and uw.mpi.rank == 0:
            print(
                f"UW kD-Tree",
                flush=True,
            )

        # The navigation coords (used to build the kd-tree control points and
        # for point location) were captured as a reference to the ORIGINAL
        # coords in __init__ and are not updated by the DM rebuild above, so
        # on an adapted/deformed mesh they still describe the old geometry.
        # They MUST be refreshed BEFORE _build_kd_tree_index() runs: that
        # rebuild indexes _nav_coords with the NEW nav-DM point range, and a
        # stale (old-sized) array raises IndexError when the mesh grew — and
        # silently mislocates points otherwise (issue #286).
        if getattr(self, "_nav_dm", None) is None:
            self._nav_coords = numpy.asarray(
                self.dm.getCoordinatesLocal().array
            ).reshape(-1, self.cdim)
        else:
            # manifold mesh: the nav clone carries its own (ghosted) coords.
            # Push the rebuilt/deformed geometry onto the clone via its GLOBAL
            # coordinate vector (owned points share numbering with the main
            # DM), then rebuild the section-consistent local array incl. the
            # ghost rows. setCoordinatesLocal(main-local) is size-mismatched on
            # an overlapped clone and leaves ghost rows unfilled (issue #360).
            try:
                self._nav_dm.setCoordinates(self.dm.getCoordinates())
                self._nav_coords = self._navigation_coords_from_dm(self._nav_dm)
            except Exception:
                pass

        self._index = None
        self._build_kd_tree_index()

        if verbose and uw.mpi.rank == 0:
            print(
                f"UW kD-Tree - constructed",
                flush=True,
            )

        # `_min_size` and `_search_lengths` used to be unpacked here and were
        # never read anywhere in src/ or tests/ -- the kd-tree loop computed
        # three distance statistics per cell and two were discarded.
        self._cell_radii, self._centroids = self._get_cell_radii()

        # Skip self-copy when hierarchy is trivial (issue #96 investigation)
        if self.dm is not self.dm_hierarchy[-1]:
            self.dm.copyDS(self.dm_hierarchy[-1])

        # Invalidate projected boundary normals (rebuilt lazily on access)
        self._projected_normals = None
        # Per-boundary deformation-tracking normals are stale now too. The
        # variables persist (we keep the name->var map); their DATA is refilled
        # eagerly by Mesh.deform() after the remesh completes, so BCs that
        # captured boundary_normal(...).sym at setup read the new geometry.

        # BUGFIX(#135): invalidate the per-cell face control-point arrays.
        # These are populated lazily by _get_mesh_face_control_points, sized
        # (num_faces, num_local_cells, dim). After mesh.adapt() the new mesh
        # has a different cell count, so the stale arrays from the old mesh
        # would be indexed with new-mesh cell IDs in
        # _test_if_points_in_cells_internal — producing IndexError when the
        # new cell count exceeds the old one (and silent corruption otherwise).
        self.faces_outer_control_points = None
        self.faces_inner_control_points = None

        # BUGFIX (deformed-domain membership): also invalidate the boundary-
        # skeleton kd-tree used by points_in_domain() (and the SL out-of-domain
        # restore). It is cached from the boundary geometry and was only rebuilt
        # on adapt. After a DEFORM the surface has moved, so the stale control
        # points (at the OLD boundary) wrongly flag a bulged-out region (r>r_o
        # on a free surface) as EXTERIOR — stranding semi-Lagrangian trace-back
        # feet there and mis-locating evaluations, which injects the cold
        # boundary value at the topographic highs (upwellings). Rebuilt lazily
        # from the deformed boundary on next points_in_domain() access.
        self.boundary_face_control_points_kdtree = None
        self.boundary_face_control_points_sign = None
        self._domain_radius_squared = float("inf")

        # NB: the _nav_coords refresh for the deformed/adapted geometry happens
        # ABOVE, before _build_kd_tree_index() — see the issue #286 note there.

        # BUGFIX(#130): recompute the DOF coordinate cache for every
        # already-registered variable. Variables created before this
        # rebuild would otherwise have their cache entry (from __init__)
        # wiped above and recompute lazily from rank-local code paths
        # (rbf_interpolate), which deadlocks when the collectives
        # inside _get_coords_for_basis are reached by only a subset of
        # ranks.
        #
        # ``active_vars`` (Phase-1 remesh redesign): when set, restrict
        # the recompute to the listed variables. Movers in
        # smoothing.py thread their work-vars during the inner sweep so
        # the n_outer× recompute of user fields (T, V, P, every
        # psi_star, ...) is paid only once at sweep exit. The collective
        # safety property (#130) is preserved because the mover is
        # itself collective — every rank passes the same active set —
        # and the sweep wrapper does one full recompute at exit.
        if active_vars is None:
            _recompute = list(self.vars.values())
        else:
            # Map identity-equal lookup; tolerate either base or wrapper
            # variables in the whitelist (mesh.vars stores base vars but
            # callers commonly pass the user-visible wrapper).
            _ids = set()
            for v in active_vars:
                _ids.add(id(v))
                _ids.add(id(getattr(v, "_base_var", None)))
            _recompute = [v for v in self.vars.values() if id(v) in _ids]
        for _var in _recompute:
            self._get_coords_for_var(_var)

        if verbose and uw.mpi.rank == 0:
            print(
                f"Mesh Spatial Discretisation Complete",
                flush=True,
            )

        return

    def _update_projected_normals(self):
        """Project PETSc face normals (Gamma) onto a P1 field and normalise.

        Creates ``_projected_normals`` on first call, updates in-place
        thereafter. The result is a smooth, consistently-oriented unit
        normal field that works well for penalty and Nitsche BCs on
        curved boundaries.

        NOTE: this GLOBAL field point-evaluates ``mesh.Gamma`` whose petsc_n
        only exists in surface-integral kernels, so it falls back to the
        coordinate (radial for a circle) and does NOT track a deformed
        surface. For deformation-aware, corner-correct normals use the
        per-boundary :meth:`boundary_normal` (which ``add_nitsche_bc`` now
        uses). This global field is retained unchanged for back-compat.
        """
        import underworld3 as uw

        Gamma = self.Gamma

        if not hasattr(self, '_projected_normals') or self._projected_normals is None:
            existing = self.vars.get("_n_proj")
            if existing is not None:
                self._projected_normals = existing
            else:
                self._projected_normals = uw.discretisation.MeshVariable(
                    "_n_proj", self, self.cdim, degree=1,
                    remesh_policy="reinit",
                )

        n = self._projected_normals
        for i in range(self.cdim):
            n.data[:, i] = uw.function.evaluate(Gamma[i], n.coords).flatten()

        mag = numpy.sqrt(numpy.sum(n.data ** 2, axis=1))
        nonzero = mag > 1.0e-30
        n.data[nonzero] /= mag[nonzero, numpy.newaxis]

    def boundary_normal(self, boundary):
        """Outward unit normal of a single boundary, tracking deformation.

        Assembles the EXACT, outward, measure-weighted PETSc facet normals
        (``dm.computeCellGeometryFVM``) from ONLY this boundary's facets onto
        its P1 vertices. Because each boundary is assembled independently,
        a vertex shared by two boundaries (a sharp corner) is NOT averaged
        across the discontinuity — each boundary keeps its own normal. On a
        smooth boundary (e.g. a free surface) the result is the smooth
        deformed normal. Cached per boundary; rebuilt lazily after a deform.

        COLLECTIVE. The per-vertex sum runs over ALL the facets meeting the
        vertex, which in parallel are split between ranks, so it is completed
        through the variable's own local↔global scatter before normalising
        (#564). Every rank must call this, including one that owns no part of
        the boundary.

        .. note:: **The 3-D answer changed at #564, in SERIAL as well as in
           parallel.** Facet contributions used to be routed to "the DOFs
           nearest the facet centroid" by a kd-tree query. On a TETRAHEDRAL
           boundary the three DOFs nearest a face centroid are not always that
           face's own three vertices, so the query silently picked up a
           neighbour and the assembled normal was wrong — by up to **0.103 in
           the unit normal (≈5.9°) on ``SphericalShell(0.55, 1.0, cs=0.35)``,
           at np=1, on a UNIFORM mesh**. Rows now come from the variable's own
           section, which is exact: measured against an independent
           global-facet-sum oracle, 1.9e-16 (Upper) and 2.2e-16 (Lower) where the
           old route was 4.7e-02 and 1.03e-01.

           2-D is unaffected (annulus 1.1e-16 old and new, box bit-identical) —
           on an edge the two nearest DOFs to the midpoint are always its own two
           vertices. So any **3-D** result that used the default ``normal=None``
           on a curved boundary moves, and moves toward the right answer. Guarded
           by ``tests/parallel/test_1069_boundary_normal_parallel.py``, which runs
           at np=1 as well as np>1 precisely so this path is covered.

        Returns a sympy Matrix (row) of the P1 normal-field components, for
        use as the constraint direction in Nitsche/penalty BCs.

        Parameters
        ----------
        boundary : str or enum
            Boundary label name (or a ``mesh.boundaries`` enum member).
        """
        import underworld3 as uw

        name = getattr(boundary, "name", str(boundary))
        if not hasattr(self, "_boundary_normal_vars") or self._boundary_normal_vars is None:
            self._boundary_normal_vars = {}
        var = self._boundary_normal_vars.get(name)
        if var is None:
            existing = self.vars.get(f"_n_bd_{name}")
            var = existing if existing is not None else uw.discretisation.MeshVariable(
                f"_n_bd_{name}", self, self.cdim, degree=1, remesh_policy="reinit")
            self._boundary_normal_vars[name] = var
        self._assemble_boundary_normal(var, name)
        return var.sym

    def _boundary_facets(self, name):
        """This rank's facet (height-1) points carrying boundary label ``name``.

        Uses the DM label named after the boundary with the stratum keyed by
        the boundary's value (the same access the BC code uses). Returns an
        empty list when this rank owns no facets of the boundary.
        """
        dm = self.dm
        bvalue = None
        for b in (self.boundaries or []):
            if b.name == name:
                bvalue = b.value
                break
        face_pts = []
        label = dm.getLabel(name) if dm.hasLabel(name) else None
        if label is not None and bvalue is not None:
            # NB: getStratumIS(value) for a value NOT in this rank's live value
            # set can hard-abort the interpreter (e.g. a rank holding no faces
            # of this boundary in parallel). Only query a live value.
            try:
                vis = label.getValueIS()
                live = set(int(x) for x in vis.getIndices()) if vis.getSize() else set()
            except Exception:
                # Sanctioned: no value IS on this rank means no facets here —
                # fall through to the empty list.
                live = set()
            if int(bvalue) in live:
                pis = label.getStratumIS(bvalue)
                if pis is not None and pis.getSize():
                    fS, fE = dm.getHeightStratum(1)
                    for p in pis.getIndices():
                        if fS <= int(p) < fE:
                            face_pts.append(int(p))
        return face_pts

    def _assemble_boundary_normal(self, var, name):
        """Fill ``var`` with the measure-weighted outward facet normal assembled
        from the faces of boundary ``name`` only (see :meth:`boundary_normal`).

        The nodal normal is ``Σ_f |f| n̂_f`` over EVERY facet of this boundary that
        meets the node, normalised at the end. In parallel that sum has to be
        completed across ranks before the normalise: a boundary facet is labelled
        on exactly one rank (measured — see the note below), so a node on a
        partition seam sees only SOME of its facets locally and normalising a
        partial stencil gives it a rotated normal. That is #564: on an
        ``Annulus(cellSize=0.12)`` the Upper arc's worst nodal normal was 3.0e-10
        from the exact radial one in serial and 5.8e-02 (3.3 degrees) at np=2,3,4 —
        exactly the error of taking one facet's normal instead of the average of
        the two — and it moved a constrained free-slip answer by 3.4 %.

        COLLECTIVE. The reduction runs on every rank, including one that owns no
        facet of this boundary (the #405 lesson: a rank-local early return here
        deadlocks the ranks that do own facets).

        Why a plain ADD is exact, with no de-duplication: no boundary facet is
        labelled on two ranks and none is labelled away from its owner. Measured
        on the annulus and the spherical shell at np=2,3,4 for BOTH label sources
        (the per-boundary label this uses and the consolidated ``UW_Boundaries``);
        the guard that keeps it true is
        ``tests/parallel/test_1069_boundary_normal_parallel.py``.

        FAILURE IS COLLECTIVE AND LOUD. A rank that cannot complete its facet walk
        raises :class:`RuntimeError` on EVERY rank, not just its own. Two failure
        modes are being avoided, and both were measured on the first version of
        this routine:

        * swallowing the failure rank-locally and carrying on gives that rank's
          OWNED boundary DOFs a ZERO normal — so the constraint direction over
          that part of the boundary is the zero vector, with a converged solve
          and no message. That is strictly worse than the 3.3-degree error this
          routine exists to remove, and indistinguishable from success;
        * raising rank-locally takes that rank out of the sub-DM collectives
          below and HANGS the others (measured: rank 1 returns, rank 0 blocks,
          killed by the launcher timeout).

        So the flag is agreed with an all-reduce first, every rank then takes the
        same branch, and every rank raises. Callers that swallow the exception
        (:meth:`deform`) are therefore safe by construction: what reaches them is
        already symmetric.
        """
        from underworld3.utilities.facet_normals import facet_measure_and_normal

        cdim = self.cdim
        dm = self.dm
        comm = dm.comm.tompi4py()
        failed = 0
        detail = ""
        ncomp = None
        accum = None

        # Rank-local set-up. Guarded like the facet walk below and for the same
        # reason: `dm.createSubDM` is COLLECTIVE, so a rank must not leave before
        # reaching it.
        try:
            ncomp = var.num_components
            # One node per DMPlex point is assumed by the `offset // ncomp` row
            # arithmetic below. True for the degree-1 variable `boundary_normal`
            # builds, but that path adopts a pre-existing `_n_bd_<name>` variable
            # if one is already registered (a checkpoint restore, or user code),
            # and a higher-degree space puts several nodes on one point — a P3
            # edge carries two in 2-D — which would land both on the first row and
            # leave the second at zero. Refuse rather than silently half-fill.
            if var.degree != 1:
                raise RuntimeError(
                    f"boundary_normal needs a degree-1 field; '{var.clean_name}' is "
                    f"degree {var.degree}. A higher-degree space carries several "
                    f"nodes per DMPlex point and this assembly writes one row per "
                    f"point.")
            # Dense over this rank's LOCAL DOFs (ghosts included), so a node whose
            # labelled facets all live on a neighbour needs no special enumeration —
            # it is simply a row that stays zero until the reduction fills it.
            accum = numpy.zeros_like(numpy.asarray(var.data))
        except Exception as exc:
            failed, detail = 1, f"{type(exc).__name__}: {exc}"

        # DOF rows come from the variable's OWN section on its sub-DM: exact on
        # every rank, and the same section the reduction below scatters through.
        # (This used to be a kd-tree lookup of the DOFs nearest the facet
        # centroid. That is a heuristic, and not only on a graded mesh: on a
        # TETRAHEDRAL boundary the three DOFs nearest a face centroid are not
        # always that face's own three vertices, so it mis-assigned on a uniform
        # spherical shell in SERIAL — see :meth:`boundary_normal`. It also cannot
        # be made to agree across ranks, because each rank's tree is built from
        # its own local coordinates.)
        # A facet on a partition seam lies between two ranks' cells: interior,
        # even where this rank holds only one of them. Read on every rank,
        # before the rank-local walk, since it is collective (#1135).
        seam = self._seam_points()
        indexset, subdm = dm.createSubDM(var.field_id)
        try:
            try:
                ssec = subdm.getLocalSection()
                for f in self._boundary_facets(name):
                    # Orientation needs the facet's OWN support cell, and only an
                    # exterior facet has exactly one. An internal boundary's facets
                    # have two and support[0] is arbitrary, so neighbouring facets
                    # of the same surface could be oriented oppositely and CANCEL
                    # in the sum — those facets are skipped, which is why a normal
                    # requested for an INTERNAL boundary comes back zero.
                    # (rotated_bc keeps the raw PETSc normal there instead;
                    # neither is a supported use of this routine today.)
                    # In parallel an internal boundary's facet on a seam has one
                    # LOCAL cell, so ``exterior`` alone took it for an outer
                    # facet: an Internal surface then claimed the vertices where
                    # it meets the walls on that rank, and the slip normal there
                    # was refused (#1135). The seam test is topological, from
                    # the point star forest.
                    if int(f) in seam:
                        continue
                    measure, nrm, exterior = facet_measure_and_normal(dm, f)
                    if not exterior:
                        continue
                    for q in (int(c) for c in dm.getTransitiveClosure(f)[0]):
                        if ssec.getDof(q) <= 0:
                            continue
                        accum[ssec.getOffset(q) // ncomp] += measure * nrm[:cdim]
            except Exception as exc:
                if not failed:
                    failed, detail = 1, f"{type(exc).__name__}: {exc}"

            # Agree on the outcome BEFORE the reduction, so every rank takes the
            # same branch. Skipping the reduction on a failure is what keeps the
            # raise below from being reached by only some ranks.
            if comm.size > 1:
                failed = comm.allreduce(failed)
            if not failed:
                accum = self._sum_local_dofs_across_ranks(subdm, accum) \
                    if comm.size > 1 else accum
        finally:
            indexset.destroy()
            subdm.destroy()

        if failed:
            reports = [d for d in (comm.allgather(detail) if comm.size > 1
                                   else [detail]) if d]
            raise RuntimeError(
                f"boundary normal assembly for {name!r} failed on "
                f"{failed} of {comm.size} rank(s): {'; '.join(reports[:4])}")

        mag = numpy.sqrt(numpy.sum(accum ** 2, axis=1))
        nonzero = mag > 1.0e-30
        accum[nonzero] /= mag[nonzero, numpy.newaxis]
        var.data[...] = accum

    def _sum_local_dofs_across_ranks(self, subdm, values):
        """Complete a per-DOF sum across ranks: this rank's own contributions in,
        the sum over EVERY rank's contributions out — the same value on every rank
        that holds the DOF.

        ``values`` is dense over ``subdm``'s LOCAL DOFs, shaped ``(ndof, ncomp)``
        exactly like the variable's ``.data``. The sum rides the sub-DM's own
        local↔global scatter: ADD into the global vector accumulates every ghost
        copy onto the owner, and scattering back hands every rank the identical
        total. Work vectors are created here rather than borrowed from the
        variable, whose global vec is built lazily.

        COLLECTIVE on the DM's communicator.

        There is deliberately NO "the round trip lost this DOF, keep the local
        value" fallback. The question such a fallback wants to ask is "was this
        DOF constrained out of the global vector?"; the only thing it can cheaply
        test is "did it come back all-zero?", and those two differ on exactly the
        input where it would matter — a node whose GLOBAL contributions cancel
        (opposed facets on a degenerate or zero-thickness boundary) would have its
        rank-local PARTIAL value restored, re-introducing #564 on the one case the
        reduction exists to get right. The mesh DM carries no essential-BC
        constraints (those live on the solver DM), so nothing is lost today; if
        that ever changes, this should fail loudly rather than guess, and
        ``ssec.getConstraintDof(q)`` is the predicate to use.
        """
        ncomp = values.shape[1]
        lvec = subdm.createLocalVector()
        gvec = subdm.createGlobalVector()
        try:
            lvec.array[...] = values.reshape(-1)
            gvec.set(0.0)
            subdm.localToGlobal(lvec, gvec, addv=PETSc.InsertMode.ADD_VALUES)
            subdm.globalToLocal(gvec, lvec, addv=PETSc.InsertMode.INSERT_VALUES)
            summed = numpy.array(lvec.array, dtype=float).reshape(-1, ncomp)
        finally:
            lvec.destroy()
            gvec.destroy()
        return summed

    def cell_size(self):
        """Local, per-cell characteristic mesh size as a scalar field symbol.

        Returns the ``.sym`` of a cell-constant (degree-0, discontinuous)
        scalar MeshVariable holding each cell's characteristic length (the
        ``volume**(1/dim)`` equivalent radius, i.e. ``self._cell_radii``,
        which comes from PETSc and is independent of the MPI partition). Unlike
        the single *global* scalar from :meth:`get_min_radius` (the smallest
        cell anywhere), this varies cell to cell, so a stabilisation that
        scales as :math:`1/h` — e.g. the Nitsche free-slip penalty
        :math:`\\gamma\\mu/h` — is correctly scaled on every facet of a
        non-uniform or adaptively-refined mesh rather than using the global
        minimum (which over-penalises coarse cells and drifts as refinement
        changes the global min).

        On a boundary integral the kernel sees the value of the cell adjacent
        to the facet. The field is cached and rebuilt lazily; its data is
        refreshed when the mesh deforms or is adapted (see :meth:`deform`),
        so it tracks a moving / re-refined mesh — a stale size on a deformed
        mesh would re-introduce the mis-scaling.

        On a uniform mesh every cell is the same size, so this reduces to the
        global ``get_min_radius`` value everywhere and existing behaviour is
        preserved to tolerance.

        Returns
        -------
        sympy scalar
            The cell-size field symbol, for use in JIT-compiled residuals.
        """
        var = self._cell_size_var()
        return var.sym[0]

    def _cell_size_var(self):
        """Lazily create / fetch the per-cell size MeshVariable (filled).

        Mirrors the per-boundary normal machinery (:meth:`boundary_normal`):
        a small ``reinit`` MeshVariable owned by the mesh, refreshed from the
        current geometry. The reinit callback re-fills it during any remesh
        transaction (deform / mover sweep), and :meth:`deform` / :meth:`adapt`
        re-fill it explicitly so BCs that captured ``cell_size()`` at setup
        read the new geometry at solve time.
        """
        import underworld3 as uw

        if getattr(self, "_cell_size_variable", None) is None:
            existing = self.vars.get("_h_cell")
            var = existing if existing is not None else uw.discretisation.MeshVariable(
                "_h_cell", self, 1, degree=0, continuous=False,
                remesh_policy="reinit")
            self._cell_size_variable = var

            def _refresh():
                try:
                    self._assemble_cell_size(var)
                except Exception:
                    # Sanctioned swallow: this fires inside a remesh
                    # transaction where the variable may be mid-teardown
                    # (vecs destroyed, sizes transiently inconsistent).
                    # deform()/adapt() re-fill the field explicitly right
                    # after, so a failed opportunistic refresh here only
                    # delays the update — it must not abort the remesh.
                    pass

            var._remesh_reinit_callback = _refresh

        self._assemble_cell_size(self._cell_size_variable)
        return self._cell_size_variable

    def _assemble_cell_size(self, var):
        """Fill ``var`` (degree-0 scalar) with each cell's characteristic size.

        Uses the per-cell characteristic lengths ``self._cell_radii`` computed
        by :meth:`_get_cell_radii` on the *current* geometry. A degree-0
        discontinuous variable's local DOFs and ``self._cell_radii`` are BOTH
        indexed by this rank's cell-stratum order, so a direct assignment is
        correct on every rank.

        This routine has TWO collectives in it and therefore no early return,
        which is the opposite of what its previous docstring claimed (#698):

        * the first ``var.data`` access lazily reaches ``MeshVariable._set_vec``,
          which calls ``dm.createSubDM`` and ``createGlobalVector``;
        * assigning into ``var.data`` fires the array's write-back callback,
          ``pack_raw_data_to_petsc``.

        A rank owning no cells used to short-circuit on ``radii.size == 0`` and
        return before either, while its populated peers made both. Measured on a
        region submesh at np=8 with cells per rank ``[12, 11, 0, 19, 0, 0, 0, 0]``:
        the populated ranks sat in ``pack_raw_data_to_petsc`` and the job never
        finished. A starved rank now walks the same path writing a zero-length
        slice.

        ``var.coords`` is still deliberately not read: it triggers the collective
        ``_get_coords_for_basis``, and reading it only on some ranks would put a
        third conditional collective back in."""
        # `_cell_radii` is PETSc's volume**(1/dim), a property of each cell, so
        # the values here do not depend on the partition -- and neither does the
        # Nitsche penalty gamma*mu/h that consumes them under the default
        # local_h=True. It was a kd-tree distance to the nearest centroid among
        # THIS RANK's centroids, which near a seam could simply be absent (#694).
        # There is NO early return here, and that is the point. Both steps below
        # are collective, so a rank owning no cells has to walk through them
        # writing nothing rather than skipping them (#698).
        data = var.data                                   # allocates: createSubDM + createGlobalVector
        radii = numpy.asarray(self._cell_radii).reshape(-1)

        # `n` is 0 on a starved rank. The assignment still fires the array's
        # write-back callback, which is the second collective.
        n = min(data.shape[0], radii.shape[0])
        data[:n, 0] = radii[:n]

    @property
    def Gamma_P1(self):
        """Deprecated — use :attr:`Gamma` in integrands and BCs, or
        :meth:`boundary_normal` for a per-boundary P1 normal field.

        This global field point-evaluates :attr:`Gamma` at every mesh
        vertex, but the underlying ``petsc_n`` only exists inside
        surface-integral kernels; off-kernel evaluation falls back to a
        coordinate-based direction and, on internal boundaries, averages
        oppositely-oriented facet normals into sub-unit vectors. Retained
        unchanged for back-compat (mesh-smoothing internals).

        Automatically updated when the mesh deforms.
        """
        if not hasattr(self, '_projected_normals') or self._projected_normals is None:
            self._update_projected_normals()
        return self._projected_normals.sym

    @property
    def boundary_normals(self):
        """Declared analytic boundary normals (Enum or mapping), or ``None``.

        Assigning stamps the declaration against the mesh's current
        geometry: any later coordinate change (``deform``, ``adapt``,
        direct coordinate writes) marks it stale, and
        :meth:`canonical_normal` then refuses to serve it. Re-assign after
        a deformation to re-declare normals that are valid for the new
        geometry (e.g. a radial normal after a radius-preserving remesh).
        """
        return getattr(self, "_boundary_normals", None)

    @boundary_normals.setter
    def boundary_normals(self, value):
        self._boundary_normals = value
        self._boundary_normals_geometry_version = getattr(
            self, "_geometry_version", 0)

    def canonical_normal(self, boundary_name):
        r"""Analytic outward-pointing normal for a boundary, or ``None``
        if no analytic normal was declared for that boundary.

        Sourced from the mesh factory's ``boundary_normals`` Enum: for
        axis-aligned box boundaries this is a constant sympy Matrix, for
        annulus / spherical-shell radial boundaries it is the analytic
        radial unit vector, and so on.

        The primary caller is code that needs a **partition-safe** normal
        on an *internal* boundary — see :issue:`327`. On an internal
        boundary at a partition seam, PETSc's per-quadrature ``petsc_n[]``
        (surfacing as :attr:`Gamma` / :attr:`Gamma_N`) is derived from
        ``support[0]`` of the DMPlex facet closure, which is
        partition-dependent; different ranks disagree on which cell is
        "support[0]" for the one seam facet, and the outward normal of
        that facet flips sign. A signed integral of ``Gamma[k]`` is then
        wrong by O(seam-facets / total-facets). The analytic normal
        returned here is partition-independent and does not touch
        ``petsc_n``, so it sidesteps the defect entirely for the mesh
        classes that know their internal-boundary geometry
        (:class:`BoxInternalBoundary`, :class:`AnnulusInternalBoundary`,
        :class:`SphericalShellInternalBoundary`).

        Parameters
        ----------
        boundary_name : str
            Name of the boundary label to look up (case-sensitive; must
            match one of :attr:`boundaries`).

        Returns
        -------
        sympy.Matrix or None
            Row matrix of length :attr:`cdim` giving the outward-pointing
            normal, or ``None`` if this mesh factory did not declare
            an analytic normal for ``boundary_name``.

        Raises
        ------
        RuntimeError
            If the mesh coordinates have changed since the normals were
            declared (``deform`` / ``adapt``): the declaration describes
            the original geometry and may no longer match the deformed
            surface. Re-assign :attr:`boundary_normals` to re-declare
            normals valid for the current geometry.

        See Also
        --------
        Gamma : the raw per-quadrature normal — use for external
            boundaries; may be partition-dependent on internal seams.
        Gamma_N : normalised :attr:`Gamma`.
        Gamma_P1 : projected P1 normals, useful for curved external
            boundaries.
        """
        bn = self.boundary_normals
        if bn is None:
            return None
        declared_at = getattr(self, "_boundary_normals_geometry_version", 0)
        if declared_at != getattr(self, "_geometry_version", 0):
            raise RuntimeError(
                f"The declared analytic boundary normals for this mesh "
                f"describe its original (factory) geometry, but the mesh "
                f"coordinates have changed since (deform / adapt). The "
                f"declaration for '{boundary_name}' may no longer match the "
                f"deformed surface. If the normals are still valid for the "
                f"new geometry (e.g. a radial normal after a "
                f"radius-preserving remesh), re-declare them:\n"
                f"    mesh.boundary_normals = mesh.boundary_normals\n"
                f"or assign a new Enum / dict of normal expressions. "
                f"Otherwise use an explicit normal expression in place of "
                f"mesh.Gamma / canonical_normal on this boundary."
            )
        try:
            member = bn[boundary_name]
        except (KeyError, AttributeError):
            return None
        value = getattr(member, "value", member)
        return value

    def _boundaries_that_mark_faces(self):
        """The members of ``self.boundaries`` whose value marks a face (a
        height-1 point) of ``UW_Boundaries`` on some rank, in enum order.

        A solver refuses a condition on a boundary that marks no point (#1211).
        Many stock meshes list a boundary with no faces behind it: ``Centre``
        on an ``Annulus`` marks nothing, and on a solid shell it marks a
        vertex. Faces are counted, not points, so a boundary of vertices or of
        cells is left out.

        Collective: the counts are summed over every rank, so every rank
        returns the same list.
        """
        import numpy as np
        import underworld3 as uw

        members = list(self.boundaries)
        label = self.dm.getLabel("UW_Boundaries") if self.dm.hasLabel("UW_Boundaries") else None
        f_start, f_end = self.dm.getHeightStratum(1)
        local = np.zeros(len(members), dtype=np.int64)
        if label is not None:
            for k, b in enumerate(members):
                if label.getStratumSize(b.value):
                    points = np.asarray(label.getStratumIS(b.value).getIndices())
                    local[k] = np.count_nonzero((points >= f_start) & (points < f_end))
        total = np.zeros_like(local)
        self.dm.getComm().tompi4py().Allreduce(local, total, op=uw.MPI.SUM)
        return [b for b, n in zip(members, total) if n > 0]

    def _boundaries_covering_the_exterior_once(self):
        """Boundaries whose faces cover the exterior of the mesh, each face once.

        For library code that puts one condition on the whole boundary. Every
        stock mesh lists ``All_Boundaries``, the faces ``markBoundaryFaces``
        finds, and also lists the named boundaries that share those faces: a
        condition on all of them puts each exterior face's term in twice
        (#1211, measured on the ``EulerianSUPG`` inflow). So ``All_Boundaries``
        alone where it marks faces.

        Otherwise the boundaries that mark faces and are not internal surfaces,
        provided no face is in two of them and every exterior face is in one.
        A mesh that lists overlapping boundaries (an internal patch and its
        halves, say) has no such cover, nor has one whose boundaries leave
        exterior faces out, nor one with no exterior boundary; each is refused
        rather than guessed at. Collective.
        """
        import numpy as np
        import underworld3 as uw

        faced = self._boundaries_that_mark_faces()
        exterior = [b for b in faced if b.name == "All_Boundaries"]
        if exterior:
            return exterior
        cover = [b for b in faced if not self._boundary_is_internal(b.name)]
        if not cover:
            raise ValueError(
                "This mesh has no boundary that marks exterior faces, so a condition "
                "on the whole boundary has nowhere to go. Name the boundaries instead.")
        label = self.dm.getLabel("UW_Boundaries")
        f_start, f_end = self.dm.getHeightStratum(1)
        seen = np.zeros(max(f_end - f_start, 0), dtype=np.int64)
        for b in cover:
            if label.getStratumSize(b.value):         # a null IS on a rank without the value
                points = np.asarray(label.getStratumIS(b.value).getIndices())
                points = points[(points >= f_start) & (points < f_end)]
                seen[points - f_start] += 1
        comm = self.dm.getComm().tompi4py()
        if comm.allreduce(bool(np.any(seen > 1)), op=uw.MPI.LOR):
            raise ValueError(
                f"This mesh lists boundaries that share faces "
                f"({', '.join(b.name for b in cover)}) and no All_Boundaries faces, so "
                f"a condition on the whole boundary would count some faces twice. "
                f"Name the boundaries instead.")
        exterior = self._exterior_face_mask()
        missing = int(np.count_nonzero(exterior & (seen == 0)))
        if comm.allreduce(missing, op=uw.MPI.SUM):
            raise ValueError(
                f"This mesh's exterior boundaries ({', '.join(b.name for b in cover)}) "
                f"leave some exterior faces in no boundary, and it has no "
                f"All_Boundaries faces, so a condition on the whole boundary would "
                f"miss them. Name the boundaries instead.")
        return cover

    def _exterior_face_mask(self):
        """Which of this rank's faces (height-1 points, from the start of the
        stratum) lie on the exterior of the whole mesh. Collective.

        The faces ``markBoundaryFaces`` marks: one cell in the whole mesh, not
        on this rank, so a face on a partition boundary is interior wherever it
        is held. Local support sizes cannot tell: a face on an internal surface
        that a partition boundary runs along has one cell on each rank holding
        it (review of #1235, ``BoxInternalBoundary`` at np 2).
        """
        import numpy as np

        dm = self.dm
        f_start, f_end = dm.getHeightStratum(1)
        scratch = "uw_exterior_faces_scratch"
        dm.createLabel(scratch)
        dm.markBoundaryFaces(scratch, 1)
        label = dm.getLabel(scratch)
        mask = np.zeros(max(f_end - f_start, 0), dtype=bool)
        if label.getStratumSize(1):
            points = np.asarray(label.getStratumIS(1).getIndices())
            points = points[(points >= f_start) & (points < f_end)]
            mask[points - f_start] = True
        dm.removeLabel(scratch)
        return mask

    def _boundary_is_internal(self, boundary_name):
        """True if boundary ``boundary_name`` is an internal surface: some of its
        facets have a cell on both sides in the whole mesh, rather than lying on
        its exterior (:meth:`_exterior_face_mask`).

        Collective on first call per boundary (the local answer is
        MAX-reduced so every rank agrees even when it owns no facets of the
        boundary); cached thereafter.
        """
        import underworld3 as uw
        from mpi4py import MPI

        if not hasattr(self, "_internal_boundary_cache") or \
                self._internal_boundary_cache is None:
            self._internal_boundary_cache = {}
        cached = self._internal_boundary_cache.get(boundary_name)
        if cached is not None:
            return cached

        exterior = self._exterior_face_mask()
        f_start = self.dm.getHeightStratum(1)[0]
        local = 0
        for f in self._boundary_facets(boundary_name):
            if not exterior[f - f_start]:
                local = 1
                break
        result = bool(uw.mpi.comm.allreduce(local, op=MPI.MAX))
        self._internal_boundary_cache[boundary_name] = result
        return result

    def _resolve_boundary_normals(self, fn, boundary_name):
        r"""Return ``fn`` with :attr:`Gamma` resolved for ``boundary_name``.

        ``mesh.Gamma`` is the single user-facing boundary-normal symbol. On
        an EXTERNAL boundary its components compile directly to PETSc's
        exact per-quadrature outward unit normal (``petsc_n[]``) and ``fn``
        is returned unchanged. On an INTERNAL boundary ``petsc_n[]`` is
        orientation-ambiguous — the facet has two support cells and the sign
        follows the partition-dependent ``support[0]`` — so a signed integral
        of ``Gamma`` components is partition-dependent (issue #327). Here the
        ``Gamma`` components are substituted with the mesh factory's declared
        analytic normal (:meth:`canonical_normal`), which is
        partition-independent by construction.

        Called by every boundary-integrand consumer that knows its boundary
        (``uw.maths.BdIntegral``, natural boundary conditions), so users
        write ``mesh.Gamma`` everywhere and never choose an implementation.

        Raises
        ------
        RuntimeError
            If ``boundary_name`` is internal and the mesh declares no
            analytic normal for it. There is no orientation convention for
            an arbitrary internal surface until the surface itself is
            oriented (PETSc ``DMPlexOrientLabel``, open-surface support
            pending upstream), so failing loudly beats integrating a
            partition-dependent sign.
        """
        import underworld3 as uw

        gamma_syms = tuple(self._Gamma.base_scalars()[0:self.cdim])
        expr = uw.function.expressions.unwrap(
            fn, keep_constants=False, return_self=False)
        if not isinstance(expr, sympy.MatrixBase):
            expr = sympy.sympify(expr)
        free = expr.free_symbols
        if not any(g in free for g in gamma_syms):
            return fn
        if not self._boundary_is_internal(boundary_name):
            return fn

        normal = self.canonical_normal(boundary_name)
        if normal is None:
            raise RuntimeError(
                f"The integrand references mesh.Gamma on the internal "
                f"boundary '{boundary_name}', but this mesh declares no "
                f"analytic normal for it. On an internal surface the "
                f"discrete facet normal has no well-defined orientation "
                f"(issue #327). Declare one in the mesh factory's "
                f"'boundary_normals' Enum, or use an explicit normal "
                f"expression in place of mesh.Gamma."
            )
        subs = {g: normal[i] for i, g in enumerate(gamma_syms)}
        return expr.xreplace(subs)

    # ===================================================================
    #  Bounding surfaces — per-surface tangent-slip + restore.
    #  See docs/developer/design/boundary-slip-strategy.md. SEPARATE from
    #  self.boundaries (the persisted gmsh/DMPlex labelling, untouched).
    # ===================================================================
    @property
    def return_coords_to_bounds(self):
        r"""Callable ``coords -> coords`` returning out-of-domain points to the mesh.

        Used by the semi-Lagrangian trace-back (``systems.ddt``) and by swarm advection
        to pull a departure point / particle that has left the domain back inside.

        Two implementations, selected by the state of the geometry:

        * **analytic** (default) — the closure installed by the mesh constructor
          (radial on an annulus/sphere, face clamps on a box). Cheap and exact **while
          the boundary keeps the shape it was written for**.
        * **general facet restore** (once :meth:`deform` has moved the geometry, and for
          any mesh with no analytic closure at all — every mesh read from a file) — the
          nearest point on the mesh's CURRENT boundary facets, with an outward-normal
          side test (:meth:`_facet_return_coords_to_bounds`).

        The switch matters for a moving free surface: the analytic closure is captured at
        construction with the ORIGINAL radii/extent, so on a deformed mesh it tests the
        wrong surface — where the surface has moved inward a point beyond the true
        boundary is not detected as outside, is never restored, and falls through to the
        evaluator's RBF/Shepard fallback, which averages distant DOFs (hot material
        appearing in a cold boundary layer). The general restore follows the deformed
        boundary, so it stays correct.

        Assigning to this attribute overrides both (the setter replaces the analytic
        closure and is honoured until the geometry deforms).

        The general facet restore is collective: it tests every point against the
        boundary facets gathered from all ranks, so a point gets the same answer
        whichever rank asks (#1176), and every rank must call it, including a rank
        with no points to restore. The analytic closures are local.
        """
        if (getattr(self, "_geometry_deformed", False)
                or self._analytic_return_coords_to_bounds is None):
            # No analytic closure means a mesh built from a file (every gmsh mesh), which
            # is where the benchmark geometries live. Without this they returned None and
            # a trace-back foot leaving through an inlet was never restored: it fell
            # through to the evaluator's distance-weighted fallback, which is both slow
            # and wrong. The general restore already handles that case, and returns
            # interior points untouched, so it is the right fallback rather than nothing.
            return self._facet_return_coords_to_bounds
        return self._analytic_return_coords_to_bounds

    @return_coords_to_bounds.setter
    def return_coords_to_bounds(self, fn):
        self._analytic_return_coords_to_bounds = fn

    def _coordinates_record(self):
        """A record of this rank's current coordinates for
        :meth:`_coordinates_unchanged_since`: the geometry counter, the local
        coordinate vector's handle and object state, and a digest of its values."""
        import hashlib

        cvec = self.dm.getCoordinatesLocal()
        digest = hashlib.blake2b(cvec.array_r.tobytes(), digest_size=16).digest()
        return [getattr(self, "_geometry_version", 0), cvec.handle, cvec.stateGet(), digest]

    def _coordinates_unchanged_since(self, record):
        """Whether this rank's coordinates are those ``record`` was taken of.

        Every write to the coordinate vector moves its object state, so an
        unchanged state is the cheap answer. The state also moves when a writable
        view of the vector is released with no value changed (``.array`` rather
        than ``.array_r``: the domain boxes of a parallel point location did it on
        every advection step), so a changed state is settled by the digest of the
        values, and the record takes the new state when they are the same. The
        geometry counter and the vector's handle catch a rebuild or a replaced
        vector; the state and digest catch a move made through another Mesh on
        the same DM, which bumps neither of this mesh's counters. Rank-local."""
        import hashlib

        cvec = self.dm.getCoordinatesLocal()
        if record[0] != getattr(self, "_geometry_version", 0) or record[1] != cvec.handle:
            return False
        state = cvec.stateGet()
        if record[2] == state:
            return True
        if hashlib.blake2b(cvec.array_r.tobytes(), digest_size=16).digest() != record[3]:
            return False
        record[2] = state
        return True

    def _declare_analytic_closure_exact(self):
        """Record that the constructor's analytic closure puts a point exactly on
        the mesh's boundary facets (a box: flat faces, clamped onto their planes),
        so swarm advection need not test its particles against the facets. Holds
        for the closure and geometry it was declared with: see
        :attr:`_analytic_closure_is_exact`."""
        self._exact_closure_at = (self._analytic_return_coords_to_bounds,
                                  self._coordinates_record())

    @property
    def _analytic_closure_is_exact(self):
        """True while the closure declared exact is the mesh's restore and the
        geometry has not changed since: any deform, direct coordinate write,
        mover or remesh (each bumps ``_geometry_version`` or sets
        ``_geometry_deformed``), a move through another Mesh on the same DM
        (the coordinate vector's state) and any assigned closure turn it off,
        and an adapted mesh is a new mesh that was never declared."""
        declared = getattr(self, "_exact_closure_at", None)
        if declared is None or getattr(self, "_geometry_deformed", False):
            return False
        # the coordinates themselves as well (:meth:`_coordinates_unchanged_since`):
        # a move made through another Mesh on the same DM bumps neither this
        # mesh's version nor its deformed flag
        return (declared[0] is self._analytic_return_coords_to_bounds
                and self._coordinates_unchanged_since(declared[1]))

    def _analytic_closure_is_exact_on_every_rank(self):
        """:attr:`_analytic_closure_is_exact`, agreed over the ranks (true only if
        it holds on every rank). The answer chooses whether the collective facet
        test runs, so every rank must take it alike. Collective."""
        from mpi4py import MPI

        return bool(uw.mpi.comm.allreduce(bool(self._analytic_closure_is_exact), op=MPI.LAND))

    def _boundary_facet_geometry(self, with_corner_normals=False):
        """Boundary facets of the CURRENT geometry of the whole mesh, gathered from
        every rank, as ``(facet_pts, outward_normals)``: the same arrays, in the same
        order, on every rank (#1176), each facet once. With ``with_corner_normals``,
        also the normals at the boundary's vertices and edges
        (:func:`_corner_normals`). Cached against the geometry, so it refreshes
        after any coordinate change. Collective."""
        from mpi4py import MPI
        from underworld3.meshing.smoothing.graph import _boundary_facets

        if self.dim != self.cdim:
            raise NotImplementedError(
                f"The facet restore needs a mesh whose dimension equals its "
                f"coordinate dimension; this is a {self.dim}-D mesh in "
                f"{self.cdim}-D (a surface mesh). Assign its "
                f"return_coords_to_bounds a function that puts a point back on "
                f"the surface."
            )
        cache = self._bnd_restore_cache
        # Inside _facet_geometry_held the geometry was checked, collectively, on
        # entry and cannot change, so the per-call reduction is skipped.
        if getattr(self, "_facet_geometry_hold", False) and cache is not None:
            return cache[1:4] if with_corner_normals else cache[1:3]
        # Keyed on the coordinates (:meth:`_coordinates_unchanged_since`): the
        # geometry counter, which every coordinate change through the rebuild
        # bumps (deform, and _deform_mesh called directly by the movers, the
        # smoothing API, remesh, the old-frame trace-back); the coordinate
        # vector's handle and state, for a write that reaches it without the
        # rebuild or a move made through another Mesh on the same DM; and a digest
        # of the values where the state moved, since releasing a writable view
        # moves it with nothing changed. A key on the coordinates' sum alone
        # missed a move that kept it, and points went back to the old walls.
        # A rank whose own coordinates did not change rebuilds with the others:
        # the gather below is collective.
        stale = cache is None or not self._coordinates_unchanged_since(cache[0])
        if not uw.mpi.comm.allreduce(stale, op=MPI.LOR):
            return cache[1:4] if with_corner_normals else cache[1:3]
        stamp = self._coordinates_record()
        # Model coordinates, the units particles and trace-back feet are in, read
        # from the DM's current local coordinate vector (the one the record holds,
        # so a move made through another Mesh on the same DM is seen). Not
        # mesh.X.coords, which is in metres when the model has reference
        # quantities: a facet geometry in metres put every particle outside the
        # mesh, and one advection step deleted them all (#1462). Read-only: a
        # writable view moves the vector's state.
        cvec = self.dm.getCoordinatesLocal()
        coords = numpy.ascontiguousarray(cvec.array_r.reshape(-1, self.cdim))

        cdim = self.cdim
        # The DM's boundary label separates domain faces from partition faces;
        # the topological search (a facet in exactly one local cell) cannot, and
        # on a distributed mesh would restore every foot crossing a rank seam to
        # that seam. Only a mesh without the label falls back to the search.
        facets, opp = self._labelled_boundary_facets()
        values = self._labelled_facet_values
        if facets is None:
            # TODO(BUG): on a distributed mesh without the All_Boundaries label the
            # topological search also returns partition faces, and gathering them
            # restores interior points to a seam (#1176).
            facets, opp = _boundary_facets(self, cdim)
            values = None
        # Non-simplicial: no general restore. Agreed over ranks, so that every rank
        # takes the same path (a rank with no cells finds no facets, not None).
        if uw.mpi.comm.allreduce(facets is None, op=MPI.LOR):
            self._bnd_restore_cache = (stamp, None, None, None, None)
            return self._bnd_restore_cache[1:4] if with_corner_normals else (None, None)
        fpts = coords[facets]                   # (nf, k, cdim)
        numbering = numpy.asarray(self.dm.getVertexNumbering().getIndices(), dtype=numpy.int64)
        gid = numpy.where(numbering < 0, -numbering - 1, numbering)[facets]
        if cdim == 2:
            e = fpts[:, 1] - fpts[:, 0]
            n = numpy.column_stack([e[:, 1], -e[:, 0]])
        else:
            n = numpy.cross(fpts[:, 1] - fpts[:, 0], fpts[:, 2] - fpts[:, 0])
        n = n / (numpy.linalg.norm(n, axis=1, keepdims=True) + 1e-300)
        # orient outward: away from the opposite cell vertex
        inward = coords[opp] - fpts[:, 0]
        flip = numpy.einsum("ij,ij->i", n, inward) > 0.0
        n[flip] *= -1.0
        # Which side of the boundary a point is on, and the wall it goes back to, are
        # properties of the point and the whole mesh. A rank's own facets are part of
        # the boundary only: with them alone, a point whose nearest wall lies on
        # another rank is tested against some other facet's plane, and an interior
        # point can be moved onto a wall (#1176). In rank order, so that every rank
        # holds the same arrays and takes the same nearest facet on a tie.
        k = fpts.shape[1]
        fpts = numpy.concatenate(uw.mpi.comm.allgather(fpts.reshape(-1, k, cdim)))
        n = numpy.concatenate(uw.mpi.comm.allgather(n.reshape(-1, cdim)))
        gid = numpy.concatenate(uw.mpi.comm.allgather(gid.reshape(-1, k)))
        # each facet's boundaries, as bits over list(self.boundaries) (none where
        # the mesh has no UW_Boundaries label, or the facets came from the
        # topological search)
        if values is None or len(values) != len(facets):
            values = numpy.zeros(len(facets), dtype=numpy.int64)
        values = numpy.concatenate(uw.mpi.comm.allgather(values.reshape(-1)))
        # A facet two ranks both hold is gathered twice: keep its first copy, so
        # that the facets meeting at a corner each count once in its normal.
        _, first = numpy.unique(numpy.sort(gid, axis=1), axis=0, return_index=True)
        keep = numpy.sort(first)
        fpts, n, gid, values = fpts[keep], n[keep], gid[keep], values[keep]
        # The normals at the boundary's vertices and edges are built here, once per
        # geometry, not on every call.
        corners = _corner_normals(fpts, n, gid)
        self._bnd_restore_cache = (stamp, fpts, n, corners, values)
        return (fpts, n, corners) if with_corner_normals else (fpts, n)

    @contextmanager
    def _facet_geometry_held(self):
        """Check the boundary facet geometry once, collectively, and use it as it is
        for the rest of the block: for an operation (a swarm advection step) that
        reads it many times and does not move the mesh. Collective on entry."""
        self._boundary_facet_geometry()
        held, self._facet_geometry_hold = getattr(self, "_facet_geometry_hold", False), True
        try:
            yield
        finally:
            self._facet_geometry_hold = held

    def _boundary_facet_labels(self):
        """Each boundary facet's boundaries, as bits over ``list(self.boundaries)``
        (bit k for member k), aligned with :meth:`_boundary_facet_geometry`, or
        None where the mesh has no facet geometry. Collective."""
        fpts, _ = self._boundary_facet_geometry()
        return None if fpts is None else self._bnd_restore_cache[4]

    def _labelled_boundary_facets(self):
        """Boundary facets and the opposite cell vertex from the DM's own
        ``All_Boundaries`` label: ``(facets, opp)`` as :func:`_boundary_facets`
        returns them (vertex indices in point order), or ``(None, None)`` when
        the label is absent or the mesh is not simplicial. Which boundaries each
        facet belongs to is kept in ``self._labelled_facet_values``, in the same
        order: bit k set for ``list(self.boundaries)[k]`` (a face is in its own
        wall and in ``All_Boundaries`` at once, so one label value cannot say)."""
        dm = self.dm
        self._labelled_facet_values = None
        if not dm.hasLabel("All_Boundaries"):
            return None, None
        label = dm.getLabel("All_Boundaries")
        named = dm.getLabel("UW_Boundaries") if dm.hasLabel("UW_Boundaries") else None
        members = list(self.boundaries) if named is not None else []
        values = []
        d = self.dim
        f0, f1 = dm.getHeightStratum(1)
        v0, v1 = dm.getDepthStratum(0)
        facets, opp = [], []
        for f in range(f0, f1):
            if dm.getSupportSize(f) != 1 or label.getValue(f) == -1:
                continue
            fverts = [p for p in dm.getTransitiveClosure(f)[0] if v0 <= p < v1]
            cverts = [p for p in dm.getTransitiveClosure(dm.getSupport(f)[0])[0] if v0 <= p < v1]
            if len(fverts) != d or len(cverts) != d + 1:
                return None, None
            facets.append([p - v0 for p in fverts])
            opp.append([p for p in cverts if p not in fverts][0] - v0)
            values.append(sum(1 << k for k, b in enumerate(members)
                              if named.stratumHasPoint(b.value, f)))
        self._labelled_facet_values = numpy.array(values, dtype=numpy.int64)
        return (numpy.array(facets, dtype=int).reshape(-1, d),
                numpy.array(opp, dtype=int).reshape(-1))

    def _facet_return_coords_to_bounds(self, coords):
        """General restore: snap points lying OUTSIDE the current boundary to just inside
        the nearest boundary facet. Interior points are returned untouched (the
        outward-normal side test), so this is safe to apply to every trace-back foot.

        The facets are those of the whole mesh, so a point gets the same answer on
        every rank that asks about it. Collective: every rank calls it, with or
        without points of its own."""
        fpts, _, _ = self._boundary_facet_geometry(with_corner_normals=True)
        if fpts is None:                        # fall back to the analytic closure
            fn = self._analytic_return_coords_to_bounds
            return fn(coords) if fn is not None else coords

        pts = numpy.ascontiguousarray(numpy.asarray(coords, dtype=float))
        closest, found, nvec, outside = self._nearest_boundary_facets(pts)
        # get_min_radius is collective: read it on every rank, not only on the
        # ranks that have a point to restore
        eps = 1.0e-3 * float(self.get_min_radius())
        if numpy.any(outside):
            pts[outside] = closest[outside] - eps * nvec[outside]
        return pts

    def _nearest_boundary_facets(self, pts):
        """For each point: the nearest point on the boundary, the index of the facet
        it lies on, the outward normal there, and whether the point is outside (the
        side test). Facets are those of :meth:`_boundary_facet_geometry`, which must
        exist. Collective."""
        from underworld3.meshing.smoothing.graph import (
            _nearest_on_facets_2d, _nearest_on_facets_3d)

        fpts, nrm, corners = self._boundary_facet_geometry(with_corner_normals=True)
        pts = numpy.ascontiguousarray(numpy.asarray(pts, dtype=float))
        cdim = self.cdim
        nearest_on = _nearest_on_facets_2d if cdim == 2 else _nearest_on_facets_3d
        centroids = numpy.ascontiguousarray(fpts.mean(axis=1))
        tree = uw.kdtree.KDTree(centroids)
        closest = numpy.empty_like(pts)
        found = numpy.empty(len(pts), dtype=int)
        span = numpy.empty((len(pts), fpts.shape[1]), dtype=bool)
        for i, candidates in enumerate(_facets_that_can_hold_the_nearest_point(
                pts, fpts, centroids, tree)):
            near, which, held = nearest_on(pts[i:i + 1], fpts[candidates], with_facet=True)
            closest[i], found[i], span[i] = near[0], candidates[which[0]], held[0]
        # side test against the outward normal where the nearest point lies: the
        # facet's, or the corner's where facets meet
        closest, nvec = _outward_normals_at_nearest_points(
            closest, nrm, corners, found, span)
        outside = numpy.einsum("ij,ij->i", pts - closest, nvec) > 0.0
        return closest, found, nvec, outside

    @property
    def bounding_surfaces(self):
        """Mapping ``{label: BoundingSurface}`` of this mesh's registered
        bounding-surface objects (tangent-slip + restore).

        This is a NEW collection, separate from and additional to
        :attr:`boundaries` (the persisted gmsh/DMPlex label ``Enum``, left
        untouched). Populated by analytic-geometry constructors (Annulus,
        SphericalShell, CubedSphere, box meshes); user-extendable via
        :meth:`register_tangent_slip_provider`.
        """
        if not hasattr(self, "_bounding_surfaces") or self._bounding_surfaces is None:
            self._bounding_surfaces = {}
        return self._bounding_surfaces

    def analytic_surface(self, label):
        """The exact circle, sphere or plane this mesh declares for boundary ``label``.

        A method that uses an analytic shortcut on a wall (its exact radius and
        centre, or the plane it lies in) reads it here, and must not take the
        geometry from its caller. The registration is the declaration: the
        constructors of the annulus, shell and box meshes register their walls,
        and :meth:`register_tangent_slip_provider` registers others. Nothing is
        measured. An operation that writes coordinates either keeps a wall on
        its declared surface by construction (a mover holds a pinned wall, and
        restores a sliding one onto the surface) or releases the declaration:
        :meth:`deform` and a direct write to the coordinates release every
        surface; a mover releases each wall it neither pins nor restores;
        :meth:`boundary_slip` releases a label passed as free; refinement
        releases a wall where it had to leave a vertex off the surface. A
        released surface is refused, with the reason.

        Parameters
        ----------
        label : str or Enum
            A boundary name in :attr:`boundaries`, or the member itself.

        Returns
        -------
        BoundingSurface
            The registered surface, of kind ``"radial"`` (``centre``,
            ``radius``) or ``"plane"`` (``point``, ``normal``), in the mesh's
            coordinate units.

        Raises
        ------
        ValueError
            If no surface is registered for ``label``, if the registered
            surface is not analytic, or if it was released (the message
            gives the reason). The verdict is the same on every rank.
        """
        name = label.name if isinstance(label, Enum) else label
        surface = self.bounding_surfaces.get(name)
        if surface is None:
            raise ValueError(
                f"no analytic surface is registered for boundary {name!r} of this "
                f"mesh; registered: {sorted(self.bounding_surfaces)}")
        if surface.kind in ("radial", "plane") and not surface.is_free:
            return surface
        if surface._prev_kind in ("radial", "plane"):
            reason = surface.release_reason or "the boundary may no longer lie on it"
            raise ValueError(
                f"the {surface._prev_kind} surface of boundary {name!r} was released: "
                f"{reason}")
        raise ValueError(
            f"boundary {name!r} is registered as {surface.kind!r}, which is not an "
            f"analytic surface (radial or plane)")

    def _release_bounding_surfaces(self, reason, labels=None):
        """Release the analytic (``radial`` / ``plane``) surfaces registered for
        ``labels``, or all of them: an operation is about to write, or has
        written, coordinates without keeping those boundaries on their declared
        surfaces. Called with the same arguments on every rank."""
        for label, surface in self.bounding_surfaces.items():
            if labels is not None and label not in labels:
                continue
            if surface.kind in ("radial", "plane"):
                surface.release(reason)

    def register_tangent_slip_provider(self, label, surface):
        """Install a :class:`BoundingSurface` object for a boundary ``label``
        (separate from the persisted ``mesh.boundaries`` labelling).

        Lets a user declare a custom analytic surface (e.g. an ellipsoid) the
        constructors don't know about, or replace one (free-surface release).
        """
        from underworld3.meshing.bounding_surface import BoundingSurface
        if not isinstance(surface, BoundingSurface):
            raise TypeError(
                "surface must be a BoundingSurface; got "
                f"{type(surface).__name__}")
        self.bounding_surfaces[str(label)] = surface
        return surface

    def _resolve_slip_spec(self, slip_spec):
        """Resolve a ``slip_spec`` to ``(slip_labels tuple, free_labels set)``.

        Back-compatible forms: ``True``/``"all"``/``"ring"``/``"box"`` → all
        geometric boundary labels; ``False``/``None`` → none; a label name; a
        list of labels; a ``dict {label: snap_bool}`` (``False`` = free
        surface, slip but do not restore).
        """
        from underworld3.meshing.smoothing import _auto_pinned_labels
        geo = _auto_pinned_labels(self)
        if slip_spec is None or slip_spec is False:
            return (), set()
        if slip_spec is True:
            return tuple(geo), set()
        if isinstance(slip_spec, dict):
            return tuple(slip_spec.keys()), {k for k, v in slip_spec.items() if not v}
        if isinstance(slip_spec, str):
            s = slip_spec.strip().lower()
            if s in ("true", "on", "1", "all", "ring", "box", "axes", "axis"):
                return tuple(geo), set()
            if s in ("false", "off", "0", "none", ""):
                return (), set()
            return (slip_spec,), set()
        return tuple(slip_spec), set()

    def restore_to_surface(self, coords, label):
        """Snap ``coords`` onto the named bounding surface (delegates to the
        surface object's ``restore``)."""
        return self.bounding_surfaces[str(label)].restore(
            numpy.asarray(coords, dtype=float))

    def tangent_project(self, coords, label, reference):
        """Tangent-slide ``coords`` (displacement measured from ``reference``)
        on the named bounding surface (delegates to the surface object)."""
        return self.bounding_surfaces[str(label)].tangent_project(
            numpy.asarray(coords, dtype=float),
            numpy.asarray(reference, dtype=float))

    def _seam_points(self):
        """The mesh points this rank shares with another through the point star
        forest: a leaf here, or a root with leaves elsewhere. A facet among them
        lies between two ranks' cells, so it is interior to the mesh even when
        this rank holds only one of its cells. Empty in serial. Collective (the
        root degrees are an SF reduction)."""
        dm = self.dm
        if dm.getComm().getSize() == 1:
            return set()
        sf = dm.getPointSF()
        _nroots, leaves, _remote = sf.getGraph()
        degree = numpy.asarray(sf.computeDegree())               # collective
        shared = set(int(p) for p in (leaves if leaves is not None else []))
        shared.update(int(p) for p in numpy.flatnonzero(degree > 0))
        return shared

    def _drop_seam_facets(self, facets):
        """``facets`` without those on a partition seam. Collective.

        ``smoothing._boundary_facets`` finds a rank's boundary facets as those
        in one local cell, so a facet between two ranks' cells counted on both,
        and an internal surface along the seam (``BoxInternalBoundary``'s
        ``Internal``) gained facets serial lacks: its vertices then slid where
        serial pins them (2.0e-2 off serial at np 4, #1103 review). A facet on
        a seam is shared through the point star forest (a leaf here, or a root
        with leaves elsewhere); a true boundary facet is not. The identity is
        the mesh point, not coordinates: a split fault's Plus and Minus
        replicas coincide by design, and a coordinate key dropped both."""
        dm = self.dm
        shared = self._seam_points()                             # collective
        if facets is None or not len(facets):
            return facets
        vS = dm.getDepthStratum(0)[0]
        # the FULL join: getJoin walks one level up, so the three vertices of
        # a tet facet have no common edge and joined to nothing (3-D seam
        # facets were never dropped)
        keep = numpy.array([not shared.intersection(int(q) for q in dm.getFullJoin(
                             [int(v) + vS for v in facet]))
                         for facet in facets], dtype=bool)
        return facets[keep]

    def boundary_slip(self, slip_spec=True, reference_coords=None,
                      boundary_labels=None):
        """Build ``(is_pinned, project)`` for tangent slip on this mesh's
        bounding surfaces — the orchestrator the metric movers call.

        See ``docs/developer/design/boundary-slip-strategy.md``. The mesh
        classifies which vertices slip vs pin (the cross-surface concern); each
        surface object owns its tangent-project + restore.

        A vertex **slips** iff it lies on **exactly one** slip surface that has a
        registered analytic :class:`BoundingSurface`; non-boundary, junction
        (≥2 surfaces), unregistered-surface, or degenerate-normal vertices are
        **pinned** (the step-1 safe default — ``facet`` restore is a follow-up).

        Parameters
        ----------
        slip_spec :
            See :meth:`_resolve_slip_spec`. Default ``True`` (all surfaces).
        reference_coords : ndarray, optional
            Fixed reference vertex positions (local-chart vertex order) that
            displacements are measured from. Defaults to ``mesh.X.coords``.
        boundary_labels : iterable of str, optional
            Boundary labels defining the boundary (``is_bnd``). Defaults to all
            geometric boundary labels; pass a mover's pinned set for parity.

        Returns
        -------
        (is_pinned, project) : (ndarray[bool], callable)
            ``is_pinned`` is the per-vertex pinned mask (local-chart order);
            ``project(Y)`` slides+restores the slip vertices of ``Y`` in place
            and returns it.

        Notes
        -----
        .. note::

           Building the projector for a label passed as free (``{label:
           False}``) releases that label's declared surface, whether or not
           ``project`` is then applied: :meth:`analytic_surface` refuses it
           from here on, and ``adapt`` no longer snaps new vertices onto it.
           The label has no circle, sphere or plane any more, so its
           tangent-slide normals come from the mesh (a collective projection
           of the boundary normal: building the projector takes about 0.03 s
           on a 2-D annulus of cell size 0.1, against 0.001 s with the
           analytic normal), and a mover run differs from one made with the
           analytic normal at the 1e-5 level in the vertex positions. A later call asking for the label
           to be restored restores nothing, and warns.

        .. note::

           A boundary whose declared surface was released (by a free slip, by
           :meth:`deform`, by a direct write to ``mesh.X.coords``, or by a
           refinement that could not put its vertices on it) is not restored
           onto that surface when a later call asks for it to be: its vertices
           slide along the wall as it is. The call warns, once per surface for
           the life of the mesh, so a later call on the same surface is silent.
           Interior surfaces are not named: their vertices are pinned. A user
           who knows the wall is still the circle, sphere or plane declares it
           again with :meth:`register_tangent_slip_provider`.
        """
        from underworld3.meshing.smoothing import _pinned_mask, _owned_vertex_mask
        from underworld3.meshing.smoothing.graph import _pinned_labels_or_default
        from underworld3.meshing.smoothing import _boundary_facets
        from underworld3.meshing.bounding_surface import BoundingSurface

        dm = self.dm
        cdim = self.cdim
        pStart, pEnd = dm.getDepthStratum(0)
        n_verts = pEnd - pStart
        if reference_coords is None:
            reference_coords = numpy.asarray(self.X.coords, dtype=float)
        ref = numpy.asarray(reference_coords, dtype=float)

        all_labels = _pinned_labels_or_default(self, boundary_labels)
        # _pinned_mask closes every tagged point (edge in 2D, face in 3D)
        # down to its vertices, so face-only 3D labels classify correctly.
        # Which boundaries a vertex lies on is read from the labelled facets in
        # its closure. A vertex on a partition seam sees only its own rank's
        # facets: a box corner whose two edges are on different ranks counted
        # one label on each, was classed as a slip vertex, and slid off the
        # domain (#1086). Every mask is combined over the ranks holding the
        # vertex, so each rank classifies it as serial does.
        from mpi4py import MPI
        from underworld3.meshing.smoothing.graph import _reduce_over_sharing_ranks

        def shared_mask(local):
            return _reduce_over_sharing_ranks(dm, local, MPI.BOR)

        is_bnd = shared_mask(_pinned_mask(dm, all_labels))

        slip_labels, free_labels = self._resolve_slip_spec(slip_spec)
        # A free label is slid and not restored, so it is no longer declared to
        # lie on its analytic surface. Released here, where the projector is
        # built: the request is the same on every rank, while which rank slides a
        # vertex of the label, and whether a mover keeps a trial step, is not.
        self._release_bounding_surfaces(
            "it was slid as a free surface, without restoring its vertices onto it",
            labels=free_labels)
        # A label asked to be restored whose surface has been released has
        # nothing to be restored onto. The surfaces' state is the same on every
        # rank, so the ranks agree on what to say, and rank 0 says it once. An
        # interior surface is left out: its vertices are pinned, never slid.
        for label in slip_labels:
            surface = self.bounding_surfaces.get(label)
            if (label in free_labels or surface is None or surface.interior
                    or surface._prev_kind is None or surface._restore_warning_given):
                continue
            surface._restore_warning_given = True
            with uw.selective_ranks(0) as selected:
                if selected:
                    import warnings

                    warnings.warn(
                        f"slip with restore was asked for boundary {label!r}, whose "
                        f"declared {surface._prev_kind} surface was released "
                        f"({surface.release_reason}). Its vertices slide along the "
                        f"wall as it is and are not restored onto that surface. If "
                        f"the wall is still that surface, declare it again with "
                        f"mesh.register_tangent_slip_provider.", UserWarning,
                        stacklevel=2)
        # Per-label vertex masks (closure of each label's tagged facets). The
        # rank's own masks pick its reference facets below; the shared ones
        # classify the vertices.
        local_masks = {lab: _pinned_mask(dm, (lab,)) for lab in slip_labels}
        masks = {lab: shared_mask(m) for lab, m in local_masks.items()}

        # Resolve a BoundingSurface for every slip label. Constructor-registered
        # labels (radial / plane) restore analytically; a slip label with NO
        # registered surface (a loaded mesh, an internal boundary) gets a
        # *transient* ``facet`` surface built from THIS call's reference facets
        # — nearest-reference-facet restore, matching the mover's
        # ``_build_slip_projector`` facet fallback rather than pinning. FREE
        # labels (dict ``False``) still slide-without-restore regardless of
        # kind (handled in ``project`` below). A label with no boundary facets
        # at all stays unusable → its vertices pin (the safe default).
        # INTERIOR surfaces (embedded interfaces, e.g. the Internal circle/
        # sphere of the *InternalBoundary meshes) are never slip-eligible:
        # interface motion is physics-owned (deform / free-surface
        # machinery), so their nodes fall through to the pinned default —
        # exactly as when no surface was registered. Their registration
        # exists for adapt()'s refinement snapping.
        surf = {lab: s for lab, s in dict(self.bounding_surfaces).items()
                if not getattr(s, "interior", False)}
        # A facet surface is the label's boundary facets over ALL ranks (#1103):
        # restored onto its own rank's facets only, a vertex that slid past
        # their end was clamped there (3e-2 to 5e-2 off serial), and a rank
        # owning slip vertices of a label without any of its facets raised
        # alone. Gathering also makes the usable labels the same on every rank
        # (#1082), which the collective normal projection below needs.
        unreg = [lab for lab in slip_labels if lab not in surf]
        if unreg:
            facets, _opp = _boundary_facets(self, cdim)
            if uw.mpi.size > 1:
                # every rank, a rank with no cells (facets None) included: it is
                # a collective
                facets = self._drop_seam_facets(facets)
            for lab in unreg:
                if facets is not None and facets.size:
                    local = ref[facets[local_masks[lab][facets].all(axis=1)]]
                else:
                    local = numpy.zeros((0, cdim, cdim))
                gathered = numpy.concatenate(uw.mpi.comm.allgather(local))
                if len(gathered):
                    surf[lab] = BoundingSurface(self, lab, "facet",
                                                reference_facets=gathered)
        usable = [lab for lab in slip_labels if lab in surf]
        masks = {lab: masks[lab] for lab in usable}
        count = numpy.zeros(n_verts, dtype=int)
        for m in masks.values():
            count += m.astype(int)
        slip_mask = is_bnd & (count == 1)
        is_pinned = is_bnd & ~slip_mask
        vert_label = numpy.empty(n_verts, dtype=object)
        for lab, m in masks.items():
            vert_label[m & slip_mask] = lab

        # Project only OWNED slip vertices: the movers halo-sync owned→ghost
        # after calling project(), so a leaf/ghost receives its owner's
        # projected value — modifying non-owned coordinates here is both
        # wasteful and a parallel-safety hazard. (Serial: every vertex is
        # owned, so this is a no-op.) is_pinned stays the full geometric
        # classification, which is rank-consistent for shared vertices.
        slip_b = numpy.nonzero(slip_mask & _owned_vertex_mask(dm))[0]
        old_slip = ref[slip_b]
        labels_b = vert_label[slip_b]

        # Precompute each slip vertex's tangent-slide normal ONCE, at the fixed
        # reference (see the re-solve-vs-cached trade-off in the DESIGN NOTE on
        # ``BoundingSurface.normals``). The metric movers call ``project``
        # repeatedly inside their line-search backtrack; re-deriving the
        # projected normal (a ``Gamma_P1`` re-solve via ``_slip_normals``) on
        # every call would be a severe regression. The normal is taken at the
        # reference and is constant
        # across the backtrack — matching ``_build_slip_projector``, which also
        # fixes the normal per build. A slip vertex with a degenerate normal
        # (``valid`` False — e.g. a corner the junction rule missed) keeps its
        # reference position under the slide; the surface restore still applies.
        normals_b = numpy.zeros((slip_b.size, cdim))
        valid_b = numpy.zeros(slip_b.size, dtype=bool)
        # Every rank calls normals() for every usable label, with no vertices if
        # it has none: a facet surface's normals are a collective projection.
        for lab in usable:
            sel = labels_b == lab
            nrm, val = surf[lab].normals(old_slip[sel])
            normals_b[sel] = nrm
            valid_b[sel] = val

        def project(Y):
            Y = numpy.asarray(Y, dtype=float)
            # tangent slide with the precomputed reference normals
            disp = Y[slip_b] - old_slip
            dn = (disp * normals_b).sum(axis=1, keepdims=True)
            slid = numpy.where(valid_b[:, None],
                               old_slip + (disp - dn * normals_b), old_slip)
            for lab in usable:
                sel = labels_b == lab
                if not sel.any():
                    continue
                idx = slip_b[sel]
                # FREE surfaces (dict spec False) slide but do not restore.
                Y[idx] = (slid[sel] if lab in free_labels
                          else surf[lab].restore(slid[sel]))
            return Y

        return is_pinned, project

    def project_to_slip_surface(self, coords, slip_spec=True,
                                reference_coords=None, boundary_labels=None):
        """In-place convenience over :meth:`boundary_slip`: slide+restore the
        slip vertices of ``coords`` (a full local-chart vertex array) and return
        it. For callers that just want coordinates snapped back (a diagnostic,
        the free-surface module).

        It restores onto a declared surface only. A mesh reloaded from a file
        declares none, and writing saved coordinates into ``mesh.X.coords``
        releases the surfaces a constructor declared, so after a checkpoint
        reload the slip vertices slide along the wall as it was saved and are
        not put back on the constructor's circle or sphere. After the write the
        call warns; on a reloaded mesh, which never declared a surface, it does
        not.

        The projector of :meth:`boundary_slip` moves the vertices a rank owns.
        This method then copies each owner's value to the other ranks holding
        the vertex, as the movers do after projecting, so the array returned
        is the same for every copy of a vertex. Collective.

        As in :meth:`boundary_slip`, a label passed as free (``{label: False}``)
        has its declared surface released by this call."""
        _is_pinned, project = self.boundary_slip(
            slip_spec, reference_coords=reference_coords,
            boundary_labels=boundary_labels)
        projected = project(numpy.asarray(coords, dtype=float))
        if uw.mpi.size > 1:
            coord_dm = self.dm.getCoordinateDM()
            local, owned = coord_dm.createLocalVec(), coord_dm.createGlobalVec()
            local.array[:] = projected.ravel()
            coord_dm.localToGlobal(local, owned, addv=False)
            coord_dm.globalToLocal(owned, local)
            projected[...] = local.array.reshape(projected.shape)
            local.destroy()
            owned.destroy()
        return projected

    @timing.routine_timer_decorator
    def _owned_row_mask(self):
        """Which rows of the vertex coordinates (``_coords``, and so
        ``X.coords``) this rank owns: False for a vertex another rank owns
        (a leaf of the point SF), mapped through the coordinate section. A
        global reduction of coordinates counts each vertex once, on its
        owner. Local (no collective), cached while the coordinate buffer
        stands."""
        cached = getattr(self, "_owned_row_mask_cache", None)
        if cached is not None and cached[0] == id(self._coords):
            return cached[1]
        import underworld3 as uw
        rows = numpy.asarray(self._coords).shape[0]
        mask = numpy.ones(rows, dtype=bool)
        if uw.mpi.size > 1:
            leaves = self.dm.getPointSF().getGraph()[1]
            if leaves is not None:
                section = self.dm.getCoordinateSection()
                start, end = section.getChart()
                cdim = self.cdim
                for point in numpy.asarray(leaves):
                    if not (start <= point < end):
                        continue
                    dof = section.getDof(int(point))
                    if dof:
                        offset = section.getOffset(int(point))
                        mask[offset // cdim:(offset + dof) // cdim] = False
        self._owned_row_mask_cache = (id(self._coords), mask)
        return mask

    def update_lvec(self, swarm_sync=True):
        """
        This method creates and/or updates the mesh variable local vector.
        If the local vector is already up to date, this method will do nothing.

        ``swarm_sync=False`` skips the swarm-dependency hook below (and the
        surface-variable refresh beside it). It MUST
        be passed at call sites that only a SUBSET of ranks reach (e.g. the
        refresh calls inside ``petsc_interpolate`` — ranks with zero interior
        points skip that function entirely): the hook performs collective
        reductions, so running it on a subset of ranks deadlocks. Such sites
        rely on an earlier all-ranks ``update_lvec()`` for freshness, exactly
        as they already do for the collective ``globalToLocal`` below.
        """

        # Swarm dependencies first (issues #215 Bug 3 / #289): run any
        # deferred particle migration and refresh stale swarm-variable
        # proxies BEFORE the staleness check below — the refresh writes
        # proxy MeshVariable data, which is what sets _stale_lvec. This is
        # where a proxy is refreshed (`.sym` does not refresh);
        # solvers read the proxy DM directly. Collective; flag-guarded
        # no-op when nothing changed. Ordered deterministically so all
        # ranks act on swarms in the same sequence.
        if swarm_sync and not getattr(self, "_swarm_sync_in_progress", False):
            self._swarm_sync_in_progress = True
            try:
                for swarm in sorted(
                    self._registered_swarms,
                    key=lambda s: s._instance_number,
                ):
                    swarm._sync_before_assembly()
                # surface variables' proxies, the same way (#1362)
                from underworld3.meshing.surfaces import _refresh_surface_proxies
                _refresh_surface_proxies(self)
            finally:
                self._swarm_sync_in_progress = False
            # Writes through views of the stored numbers (#1335) are
            # synchronised here, on the all-ranks path only: one reduction
            # agrees which variables any rank wrote, then each runs its
            # ordinary pack-and-synchronise once, on every rank.
            self._synchronise_view_writes()

        if self._stale_lvec:
            if not self._lvec:
                self.dm.clearDS()
                self.dm.createDS()
                # create the local vector (memory chunk) and attach to original dm
                self._lvec = self.dm.createLocalVec()

            # push avar arrays into the parent dm array
            a_global = self.dm.getGlobalVec()

            # The field decomposition seems to fail if coarse DMs are present
            names, isets, dms = self.dm.createFieldDecomposition()

            # Traverse the DM's fields BY NAME. `self.vars` holds its
            # variables weakly, so a dropped-and-collected variable leaves
            # a field behind in the DM; a positional zip would then pack
            # every later variable into the wrong field (measured: the
            # cell-size field landing in a P2 slot as garbage, NaN
            # residuals in a solver that reads it). An orphaned field is
            # zeroed so nothing stale can reach a kernel.
            for name, subiset, subdm in zip(names, isets, dms):
                var = self.vars.get(name)
                subvec = a_global.getSubVector(subiset)
                if var is None:
                    subvec.set(0.0)
                else:
                    # var.vec lazily creates the PETSc local vector on first access
                    subdm.localToGlobal(var.vec, subvec, addv=False)
                a_global.restoreSubVector(subiset, subvec)

            for iset in isets:
                iset.destroy()
            for dm in dms:
                dm.destroy()

            self.dm.globalToLocal(a_global, self._lvec)
            self.dm.restoreGlobalVec(a_global)
            self._stale_lvec = False

    def _synchronise_view_writes(self):
        """Agree and synchronise the variables written through views (#1335).

        A write through a view of a variable's stored numbers lands in the
        writing rank's local values and marks the variable, rank-locally. Here,
        on every rank, one ``MPI_MAX`` reduction over a flag per DM field
        agrees which variables any rank marked, whatever the number of writes
        on each rank (none included); each agreed variable is then packed and
        synchronised once, in field order, as a direct write would have done.
        All ranks hold the same variables, as the field loop in
        ``update_lvec`` already assumes.
        """
        from mpi4py import MPI
        import underworld3 as uw

        by_field = {}
        for var in list(self.vars.values()):
            if var is not None:
                by_field[var.field_id] = var
        nfields = self.dm.getNumFields()
        marked = numpy.zeros(nfields, dtype=numpy.int32)
        for field_id, var in by_field.items():
            if getattr(var, "_view_writes_pending", False) and 0 <= field_id < nfields:
                marked[field_id] = 1
        agreed = numpy.zeros_like(marked)
        uw.mpi.comm.Allreduce(marked, agreed, op=MPI.MAX)
        for field_id in numpy.flatnonzero(agreed):
            var = by_field.get(int(field_id))
            if var is None:
                continue
            var._flush_canonical_to_petsc(var.data)      # clears the mark

    @property
    def lvec(self) -> PETSc.Vec:
        """
        Returns a local Petsc vector containing the flattened array
        of all the mesh variables.
        """
        if self._stale_lvec:
            raise RuntimeError("Mesh `lvec` needs to be updated using the update_lvec()` method.")
        return self._lvec

    def __del__(self):
        if hasattr(self, "_lvec") and self._lvec:
            self._lvec.destroy()

    def register_remesh_hook(self, op):
        """Register an operator's ``on_remesh(ctx)`` callback.

        Called by the adapt op (``smooth_mesh_interior``,
        ``follow_metric``) after the generic per-variable REMAP pass.
        ``op`` must expose an ``on_remesh(ctx)`` method; ``ctx`` is a
        :class:`~underworld3.discretisation.remesh.RemeshContext` with
        the old/new coords, total displacement, ``dt``, and a scratch
        dict for stashing things like ``v_mesh`` for the next solve.

        Stored as a weak reference so operators that go out of scope are
        cleaned up automatically. Idempotent: registering the same
        operator twice is a no-op.
        """
        import weakref as _wr
        # Drop any dead refs while we are here.
        self._remesh_hooks = [r for r in self._remesh_hooks
                              if (r() if isinstance(r, _wr.ReferenceType)
                                  else r) is not None]
        # De-dupe by identity.
        for r in self._remesh_hooks:
            cur = r() if isinstance(r, _wr.ReferenceType) else r
            if cur is op:
                return
        try:
            self._remesh_hooks.append(_wr.ref(op))
        except TypeError:
            # Some objects can't be weak-referenced (e.g. certain C
            # extension types). Store strongly as a fallback — the
            # caller takes responsibility for unregistering.
            self._remesh_hooks.append(op)

    def unregister_remesh_hook(self, op):
        """Drop an operator's ``on_remesh`` registration. Idempotent."""
        import weakref as _wr
        kept = []
        for r in self._remesh_hooks:
            cur = r() if isinstance(r, _wr.ReferenceType) else r
            if cur is None or cur is op:
                continue
            kept.append(r)
        self._remesh_hooks = kept

    # ------------------------------------------------------------------
    # Coordinate-mutation capability gate + sanctioned entry points
    # ------------------------------------------------------------------
    def _assert_coord_mutation_allowed(self):
        """Guard for :meth:`_deform_mesh`.

        Moving coordinates with the raw primitive skips the field /
        SL-DDt-history transfer. That is only safe (a) before the mesh
        carries any variables/history (construction, restart-before-solvers)
        or (b) inside a sanctioned scope — a remesh transaction
        (``_in_remesh_transfer``) or a ``_coord_mutation()`` scope opened by
        :meth:`deform`, :meth:`ephemeral_coords`, or a trusted internal mover.
        Outside those, on a live mesh, raise with a pointer to the public API.
        """
        allowed = (getattr(self, "_in_remesh_transfer", False)
                   or getattr(self, "_coord_mutation_depth", 0) > 0)
        if allowed:
            return
        has_state = bool(getattr(self, "vars", None)) or bool(
            getattr(self, "_remesh_hooks", None))
        if not has_state:
            return
        raise RuntimeError(
            "Mesh._deform_mesh() is an internal primitive — it moves nodes "
            "WITHOUT transferring fields or solver/DDt history onto the new "
            "layout, which corrupts the solution. This mesh already carries "
            "variables, so a direct call (or an in-place write to "
            "`mesh.X.coords`) is rejected.\n"
            "  Use instead:\n"
            "    • mesh.deform(new_coords, dt=…)        — impose an arbitrary "
            "node displacement (free surface / prescribed motion)\n"
            "    • uw.meshing.node_redistribution(mesh, metric) / "
            "uw.meshing.smooth_mesh_interior(…) / uw.meshing.follow_metric(…)\n"
            "    • mesh.adapt(metric, max_levels=…)       — a refined child mesh "
            "(the base built with refinement>=1)\n"
            "    • mesh.remesh(metric)                     — needs a PETSc built "
            "with mmg (external opt-in)\n"
            "  These route the field + SL/DDt-history transfer "
            "(remesh_with_field_transfer). For trusted scheme-internal trial "
            "meshes that will be discarded, use `with mesh.ephemeral_coords(): …`."
        )

    @contextmanager
    def _coord_mutation(self):
        """Internal: sanction direct ``_deform_mesh`` calls within this scope.

        Re-entrant. Does NOT itself transfer fields — callers either are the
        transfer transaction (REMAP + ``on_remesh`` already run by
        ``remesh_with_field_transfer``), restore saved state separately, or
        intend an ephemeral trial (see :meth:`ephemeral_coords`).
        """
        self._coord_mutation_depth += 1
        try:
            yield
        finally:
            self._coord_mutation_depth -= 1

    @contextmanager
    def ephemeral_coords(self):
        """Trusted scheme-internal trial coordinate moves, restored on exit.

        For schemes (e.g. RK4 surface stages) that probe trial meshes to
        compute velocities/increments and must NOT commit a transfer. The
        coordinates are snapshotted on enter and restored on exit, so the
        intermediate meshes are genuinely ephemeral — only the final
        committed move (via :meth:`deform`) updates fields + history.
        """
        saved = numpy.asarray(self._coords).reshape(-1, self.cdim).copy()
        self._coord_mutation_depth += 1
        try:
            yield
        finally:
            try:
                self._deform_mesh(saved)
            finally:
                self._coord_mutation_depth -= 1

    def _model_coordinates_from(self, coords):
        """``coords`` as model coordinates, the frame the DM holds and _deform_mesh writes.

        Coordinates with units are converted by the model's length scale, in any
        length unit; a unit that is not a length is refused. A plain array is model
        coordinates, as evaluate reads one, and so are dimensionless coordinates. They
        are read in this model's frame: values scaled by another model cannot be told
        apart. In a units model a plain array is refused: it could be metres or model
        units (#1081).
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        scale = (self.CoordinateSystem._length_scale
                 if getattr(self.CoordinateSystem, "_scaled", False) else 1.0)
        units = getattr(coords, "units", None)
        if units is not None and not (1.0 * uw.units(str(units))).dimensionality:
            # Coordinates marked dimensionless are model coordinates, by the
            # caller's statement (#1081).
            coords = coords.to("dimensionless")
            return numpy.asarray(getattr(coords, "magnitude", coords), dtype=float)
        if units is not None:
            if (1.0 * uw.units(str(units))).dimensionality != (1.0 * uw.units("m")).dimensionality:
                raise ValueError(f"mesh coordinates must be a length, not {units}")
            if not isinstance(coords, UnitAwareArray):        # a pint Quantity
                coords = UnitAwareArray(numpy.asarray(coords.magnitude), units=str(units))
            model = uw.non_dimensionalise(coords)
            return numpy.asarray(getattr(model, "magnitude", model), dtype=float)
        model = numpy.asarray(coords, dtype=float)
        # In a model with reference quantities a plain array is ambiguous (metres,
        # or model units?) and is refused, as a bare number for a dimensional
        # parameter is (#1081; units ruling, 2026-11-13). The rule depends only on
        # the model, so every rank decides the same.
        if uw.get_default_model().has_units():
            raise ValueError(
                "mesh.deform: a plain array is ambiguous in a model with reference "
                "quantities. Pass coordinates with units, e.g. mesh.X.coords plus a "
                "displacement with units, or model coordinates marked as such, e.g. "
                "UnitAwareArray(model_coords, units=\"dimensionless\") (#1081).")
        return model

    def deform(self, new_coords, *, dt=None, zero=None, verbose=False):
        """Move the mesh to ``new_coords``, transferring all fields + history.

        The public, foolproof way to impose an arbitrary node displacement
        (free surface, prescribed mesh motion). Wraps the remesh transaction
        so that REMAP variables are re-interpolated onto the new layout and
        every registered ``on_remesh`` hook fires — in particular the
        SemiLagrangian DDt's coherent ALE (carry its history stack + a
        one-step ``v_mesh = Δx/dt`` correction consumed by the next solve).

        Parameters
        ----------
        new_coords : ndarray
            Target vertex coordinates, in the shape of ``mesh.X.coords``. Coordinates
            with units, such as ``mesh.X.coords`` itself in a model with reference
            quantities, are converted. Without reference quantities a plain array is
            model coordinates; with them it is refused, and model coordinates are
            passed marked ``units="dimensionless"`` (#1081).
        dt : float, optional
            Timestep for the ALE ``v_mesh = Δx/dt`` correction. Required when
            SemiLagrangian history is present and the move is advective (a
            free-surface step); omit for a pure geometric re-mesh.
        zero : list of MeshVariable, optional
            Variables to zero after the move (e.g. V, P for a cold restart).
        verbose : bool

        Returns
        -------
        bool
            True if the mesh moved (geometry changed), False for a no-op.
        """
        from underworld3.discretisation.remesh import remesh_with_field_transfer

        _nc = self._model_coordinates_from(new_coords)

        # The geometry is about to move, so any ANALYTIC return_coords_to_bounds closure
        # (captured with the original radii/extent) no longer describes the boundary:
        # switch to the general facet restore, which follows the deformed surface. Also
        # release any registered analytic BoundingSurface on this mesh for the same
        # reason — a rigid `radial`/`plane` surface would keep restoring to the old shape.
        self._geometry_deformed = True
        self._bnd_restore_cache = None
        self._release_bounding_surfaces(
            "the mesh has been deformed since it was declared, so the boundary may no "
            "longer lie on it")

        def _do_move():
            self._deform_mesh(_nc)

        result = remesh_with_field_transfer(
            self, _do_move, dt=dt, extra_zero=zero, verbose=verbose)

        # Notify registered swarms: solve-entry sync compares this version
        # and marks them for deferred migration (#379 item 1 retired the
        # read-trigger that consumed this channel). The bump lives HERE,
        # not in _deform_mesh: the internal primitive also runs on
        # snapshot restore, whose integrity check treats a moved version
        # as invalidation and would refuse its own recovery.
        if result:
            self._mesh_version += 1

        # Refresh deformation-tracking per-boundary normals so Nitsche/penalty
        # BCs that captured ``boundary_normal(...).sym`` at setup read the new
        # geometry (the JIT reads the variable's .data, which would otherwise
        # hold the setup-time normal). Re-assemble each cached boundary normal.
        if getattr(self, "_boundary_normal_vars", None):
            _bn_comm = self.dm.comm.tompi4py()
            for _nm, _var in list(self._boundary_normal_vars.items()):
                # The outcome is decided COLLECTIVELY, not per rank. The callee
                # already all-reduces its own failure flag and raises on every rank
                # or none, so this is belt and braces for anything raised OUTSIDE
                # its guarded region — but it is what makes "every rank takes the
                # same branch" a property of this loop rather than an inherited
                # assumption. The all-reduce is reached on the exception path too;
                # that is the whole point.
                _bn_failed, _bn_exc = 0, None
                try:
                    self._assemble_boundary_normal(_var, _nm)
                except Exception as _e:
                    _bn_failed, _bn_exc = 1, _e
                if _bn_comm.size > 1:
                    _bn_failed = _bn_comm.allreduce(_bn_failed)
                if _bn_failed:
                    _exc = _bn_exc if _bn_exc is not None else RuntimeError(
                        "failed on another rank")
                    # Sanctioned swallow: a normal refresh can fail for a
                    # boundary whose label vanished from the current DM
                    # (e.g. after region extraction); the deform itself is
                    # complete and must not be rolled back for one BC aid.
                    # Consequence of skipping: that Nitsche/penalty BC
                    # keeps its setup-time normal until next refresh — which is
                    # why it is a WARNING and not silence. A silent skip here
                    # leaves a stale constraint direction on a moved boundary.
                    #
                    # SAFE TO SWALLOW because _assemble_boundary_normal is
                    # COLLECTIVE (it completes the facet sum across ranks, #564)
                    # and its failures are collective too: it all-reduces its own
                    # failure flag and raises on EVERY rank or none. So what
                    # arrives here is already symmetric and every rank takes this
                    # branch together. Do not weaken that contract — a rank-local
                    # raise out of that routine hangs the job here rather than
                    # failing it. The dict is built by a collective accessor, so
                    # every rank iterates the same boundaries in the same order.
                    uw.mpi.pprint(
                        f"[mesh.deform] WARNING: could not refresh the boundary "
                        f"normal for {_nm!r} ({type(_exc).__name__}: {_exc}); BCs "
                        f"that captured it keep their pre-deform direction.")
        # Likewise refresh the local cell-size field (Nitsche penalty scaling)
        # so its cell-constant data tracks the deformed geometry.
        if getattr(self, "_cell_size_variable", None) is not None:
            try:
                self._assemble_cell_size(self._cell_size_variable)
            except Exception:
                # Sanctioned swallow: same contract as the normal refresh
                # above — a failed size re-fill leaves the penalty scaling
                # one geometry behind rather than aborting a completed
                # deform. The next deform/adapt re-fills it.
                pass
        return result

    def _sync_hierarchy_finest_coordinates(self):
        """Give the finest hierarchy level the coordinates ``self.dm`` now has.

        For a mesh built with ``refinement`` (or coarsening) ``self.dm`` is a
        clone of ``dm_hierarchy[-1]``, so the two share point numbering but
        not, after a move, coordinates. Solvers build on a clone of the
        hierarchy, so without this they assemble on the pre-move geometry
        while integrals and evaluation use the moved one (#1037).

        The coarse levels follow at the next solve
        (:meth:`_move_coarse_levels_with_the_finest`). For PETSc's geometric
        multigrid their coordinates cost nothing either way: the nested
        interpolation is topological and the coarse operators are Galerkin
        products. Custom-P transfers are built from coordinates. A moved
        simplex pair is read where it was made (``fault_mg.as_built_nodes``),
        so its transfers are those of the unmoved mesh; a quadrilateral or
        hexahedral pair is read where it stands, the coarse level moved with
        the fine one.

        The level gets a copy of the global coordinates; its local vector is
        regenerated from them. Its coordinate field (cell geometry, quadrature
        Jacobians) is then rebuilt the way ``nuke_coords_and_rebuild`` rebuilds
        ``self.dm``'s, since a solver's clone of the level inherits it.
        """
        hierarchy = getattr(self, "dm_hierarchy", None)
        if not hierarchy or hierarchy[-1] is self.dm:
            return
        finest = hierarchy[-1]
        g = self.dm.getCoordinates().duplicate()
        self.dm.getCoordinates().copy(g)
        finest.setCoordinates(g)
        self._rebuild_level_coordinate_field(finest)
        # The rebuild releases the level's old coordinate DM, section and
        # vectors to petsc4py's deferred-destroy list, six entries a move.
        # Every rank is here (the move is collective), so free them now rather
        # than let a long run of moves accumulate them.
        PETSc.garbage_cleanup(self.dm.getComm())

    def _rebuild_level_coordinate_field(self, level):
        """Rebuild the coordinate field (cell geometry, quadrature Jacobians) of a
        hierarchy level whose coordinates were just set, the way
        ``nuke_coords_and_rebuild`` rebuilds ``self.dm``'s. A solver's clone of
        the level does not inherit the field (``DMClone`` copies the coordinates,
        not the ``DMField`` over them): ``clone_dm_hierarchy`` creates the
        clone's own, on every rank (#1271)."""
        if PETSc.Sys.getVersion() <= (3, 20, 5) and PETSc.Sys.getVersionInfo()["release"] == True:
            level.projectCoordinates(self.petsc_fe)
        elif hasattr(level, "createCoordinateSpace"):
            from underworld3.cython.petsc_discretisation import (
                petsc_dm_create_coordinate_space_within_plex,
            )
            from underworld3.cython.petsc_maths import dm_force_coordinate_field
            petsc_dm_create_coordinate_space_within_plex(level, self.degree)
            dm_force_coordinate_field(level)
        elif PETSc.Sys.getVersion() >= (3, 24, 0):
            level.setCoordinateDisc(disc=self.petsc_fe, localized=False, project=False)
        else:
            level.setCoordinateDisc(disc=self.petsc_fe, project=False)

    def _move_coarse_levels_with_the_finest(self):
        """Give each coarse level of a refined hierarchy the displacement its
        vertices have on the finest level. Collective.

        A coarse level stands where the fine one does, so that anything that
        reads its geometry (a quadrilateral or hexahedral transfer, the normals
        of a rotated boundary on a coarse level, a coarse level taken as a mesh)
        sees the moved domain (Louis's ruling, 2026-11-19: the coarse levels
        move, by injection of the fine-level coordinates). Every vertex of a
        coarse level is a vertex of each finer level
        (``_plex_topology.inherited_vertices``, the refinement's own map), so a
        coarse vertex takes its finest vertex's displacement since the mesh was
        made (``_transfer_vertices``): exact and topological, with no search.
        The displacement, not the position, so that a level a refinement
        callback snapped onto a curved wall stands where it was made until the
        mesh moves.

        Lazy: called where the levels are read (:meth:`clone_dm_hierarchy` for a
        solver, :meth:`_coarse_level_meshes` for the custom multigrid), and a
        no-op unless the finest geometry changed since the last call
        (``_geometry_version``, which every coordinate change bumps, a restore
        and ``ephemeral_coords`` included, so the levels come back with them).
        Both copies of a level move: the hierarchy DM and its cached wrap, whose
        record of where it was made is kept, so a transfer read as built
        (``fault_mg.as_built_nodes``) is the one the pair had before the move.

        Not for a coarsened hierarchy (its levels are not nested), a mesh holding
        cell-wise coordinates (periodic), or a hierarchy the finest level no
        longer matches (a remesh gave it another topology): those keep their
        levels where they are.
        """
        from underworld3.utilities._plex_topology import inherited_vertices, section_offsets

        hierarchy = getattr(self, "dm_hierarchy", None)
        if (not self._refined_hierarchy or not hierarchy or len(hierarchy) < 2
                or self._transfer_vertices is None):
            return
        if self._coarse_levels_at_version == self._geometry_version:
            return
        # A mesh that has never moved has its levels where they were made.
        # The flag is set on every rank by the collective move.
        if not self._moved_since_built:
            self._coarse_levels_at_version = self._geometry_version
            return
        comm = self.dm.getComm().tompi4py()
        if comm.allreduce(hierarchy[-1].getChart() != self.dm.getChart(), op=uw.MPI.LOR):
            return

        if self._coarse_vertex_maps is None:
            # Taken before any coarse level has moved: the maps are the
            # refinement's, and the coarse vertices are where they were made.
            maps = [None] * (len(hierarchy) - 1)
            to_finest = None
            for k in range(len(hierarchy) - 2, -1, -1):
                fine_start = hierarchy[k + 1].getDepthStratum(0)[0]
                one_level = inherited_vertices(hierarchy[k]) - fine_start
                to_finest = one_level if to_finest is None else to_finest[one_level]
                maps[k] = to_finest
            self._coarse_vertex_maps = maps
            self._coarse_built_vertices = [_vertex_coordinates(dm) for dm in hierarchy[:-1]]
            self._stamp_coarse_wraps_as_built(
                (getattr(self, "_coarse_level_meshes_cache", None) or [None])[:-1])

        displacement = _vertex_coordinates(self.dm) - self._transfer_vertices
        wraps = getattr(self, "_coarse_level_meshes_cache", None)
        cdim = self.cdim
        for k, level in enumerate(hierarchy[:-1]):
            moved = self._coarse_built_vertices[k] + displacement[self._coarse_vertex_maps[k]]
            vs, ve = level.getDepthStratum(0)
            offsets = section_offsets(level.getCoordinateSection(), numpy.arange(vs, ve))
            # A new vector: clones of the level taken before share the old one
            # and keep their geometry.
            coordinates = level.getCoordinatesLocal().duplicate()
            level.getCoordinatesLocal().copy(coordinates)
            coordinates.array[offsets[:, None] + numpy.arange(cdim)] = moved
            level.setCoordinatesLocal(coordinates)
            self._rebuild_level_coordinate_field(level)
            if wraps is not None:
                wrap = wraps[k]
                wvs, wve = wrap.dm.getDepthStratum(0)      # a clone: the same points
                woffsets = section_offsets(wrap.dm.getCoordinateSection(),
                                           numpy.arange(wvs, wve))
                local = numpy.array(wrap.dm.getCoordinatesLocal().array)
                local[woffsets[:, None] + numpy.arange(cdim)] = moved
                with wrap._coord_mutation():
                    wrap._deform_mesh(local.reshape(-1, cdim))
                wrap._moves_with_the_finest = True
        PETSc.garbage_cleanup(self.dm.getComm())
        # Recorded once the levels have moved: a failure part way leaves the
        # next call to move them again.
        self._coarse_levels_at_version = self._geometry_version

    def _coarsest_level_as_built(self):
        """The coarsest hierarchy level where it was made: the level itself if it
        has not moved with the finest, otherwise a clone of it carrying the
        coordinates it was made with. A checkpoint saves this, so a write gives
        the same file whether or not a solve moved the levels before it. The
        caller destroys a clone."""
        from underworld3.utilities._plex_topology import section_offsets

        level = self.dm_hierarchy[0]
        if self._coarse_built_vertices is None:
            return level
        clone = level.clone()
        coordinates = level.getCoordinatesLocal().duplicate()
        level.getCoordinatesLocal().copy(coordinates)
        vs, ve = level.getDepthStratum(0)
        offsets = section_offsets(level.getCoordinateSection(), numpy.arange(vs, ve))
        coordinates.array[offsets[:, None] + numpy.arange(self.cdim)] = \
            self._coarse_built_vertices[0]
        clone.setCoordinatesLocal(coordinates)
        return clone

    def _stamp_coarse_wraps_as_built(self, wraps):
        """Give wraps made of moved coarse levels the record of where the level
        was made, so a transfer read as built is the one the pair had before the
        move (:meth:`_move_coarse_levels_with_the_finest`)."""
        if self._coarse_built_vertices is None:
            return
        for wrap, built in zip(wraps, self._coarse_built_vertices):
            if wrap is None:
                continue
            wrap._as_built_vertices = built
            wrap._transfer_vertices = built
            # True on every rank, as a move sets it: the collective
            # _moved_off_transfer_geometry decides whether it stands off its
            # record. A comparison of this rank's vertices alone would differ
            # between ranks under a move that touches part of the mesh, and the
            # ranks would part at that collective.
            wrap._moved_since_built = True
            wrap._moves_with_the_finest = True

    def _record_as_built(self):
        """Keep the vertex coordinates the mesh stands on as the ones it was made
        with. Called once the coordinates of a new DM are in place, when the
        mesh is built and wherever it is given another topology, and never by
        a move.

        The record has to exist before anything moves the mesh. A mover may
        write into the coordinate vector of the DM before it calls
        :meth:`_deform_mesh` (the halo exchanges of the MMPDE mover and of the
        Laplacian smoother do, at more than one rank), so that call is too
        late to read the built grid (#1091). The record costs one copy of the
        vertex coordinates per mesh. A mesh built over a DM that had already
        moved records the coordinates it was given: a cut reaches the level
        below through ``_addon_reference``. The add-on partition's copy of a
        moved level is the same mesh redistributed, and is given that level's
        own record afterwards (``addon_partition.partition_addon``). A periodic
        mesh holds its coordinates cell by cell and keeps no record."""
        self._record_transfer_geometry()
        self._as_built_vertices = self._transfer_vertices
        self._moved_since_built = False
        self._addon_reference = None

    def _record_transfer_geometry(self):
        """Keep the vertex coordinates the mesh stands on as the ones its
        transfers to the level below are built on (``fault_mg.as_built_nodes``).

        For a new DM, and for :meth:`relax` on a mesh that stands where its
        transfers are built: the relax repairs the shapes the refinement left
        and is part of making the mesh, so the transfers are built on the
        relaxed coordinates. A move after it is taken back to this geometry.
        The parent of a cell is still read on the as-built record
        (``fault_mg.reference_vertices``), which a relax leaves alone."""
        self._transfer_vertices = (None if _holds_cell_coordinates(self.dm)
                                   else _vertex_coordinates(self.dm))

    def _moved_off_transfer_geometry(self):
        """Do the vertices stand anywhere but on the coordinates the transfers
        are built on? Collective. The comparison is exact, so coordinates that
        were written and put back (``ephemeral_coords``, a restore, a deform
        back to rest) are not a move, and any other change is one."""
        if self._transfer_vertices is None:
            return False
        moved = not numpy.array_equal(_vertex_coordinates(self.dm),
                                      self._transfer_vertices)
        return bool(self.dm.comm.tompi4py().allreduce(int(moved)))

    def _deform_mesh(self, new_coords: numpy.ndarray, verbose=False,
                     active_vars=None):
        """
        This method will update the mesh coordinates and reset any cached coordinates in
        the mesh and in equation systems that are registered on the mesh.

        The coord array that is passed in should match the shape of self.data

        ``active_vars`` (optional): restrict the per-variable DOF
        coordinate-cache recomputation in
        :meth:`nuke_coords_and_rebuild` to this set of variables. The
        default ``None`` preserves today's behaviour — every registered
        variable's coord cache is recomputed eagerly, which is the
        BUGFIX(#130) collective-safe path. Movers that opt in pass their
        own work-vars during the inner sweep (skipping non-mover-var
        recompute n_outer×); the wrapper does a full recompute once at
        sweep exit by calling ``_deform_mesh`` again with
        ``active_vars=None``.

        .. warning::

           This is the **internal** coordinate-mutation primitive. It moves
           nodes WITHOUT transferring fields or solver/DDt history onto the
           new layout. It may only be called inside a sanctioned coordinate-
           mutation scope (see :meth:`deform`, :meth:`ephemeral_coords`, and
           ``remesh_with_field_transfer``). A bare call on a mesh that already
           carries variables raises — use the public methods instead.
        """

        self._assert_coord_mutation_allowed()

        with self._mesh_update_lock:
            self._moved_since_built = True
            coord_vec = self.dm.getCoordinatesLocal()
            coords = coord_vec.array.reshape(-1, self.cdim)
            coords[...] = new_coords[...]

            self.dm.setCoordinatesLocal(coord_vec)
            self.nuke_coords_and_rebuild(active_vars=active_vars)
            self._sync_hierarchy_finest_coordinates()

            # Rebuild the _coords array view.  nuke_coords_and_rebuild may
            # replace the coordinate vector internally (createCoordinateSpace),
            # leaving self._coords as a stale numpy view of the old buffer.
            import underworld3.utilities
            old_callbacks = getattr(self._coords, "_callbacks", [])
            self._coords = underworld3.utilities.NDArray_With_Callback(
                numpy.ndarray.view(
                    self.dm.getCoordinatesLocal().array.reshape(-1, self.cdim)
                ),
                owner=self,
            )
            for cb in old_callbacks:
                original = getattr(cb, "_wrapped", None)
                if original is not None:
                    # Canonical dispatch wrappers are bound (by weakref) to
                    # the OLD array's identity — copied verbatim they never
                    # fire on the replacement, so a SECOND coords write
                    # would silently do nothing (round-2 review; same
                    # class as the sync_data re-homing). Re-register the
                    # original function against the new canonical.
                    self._coords.add_canonical_callback(original)
                else:
                    self._coords.add_callback(cb)

            # BUGFIX(#122): mark registered solvers for rebuild. Since PR #127
            # ("Trust JIT cache: skip DM rebuild on constant-only parameter
            # changes") a solver with is_setup=True trusts its cached PETSc DM
            # / SNES assembly and skips rebuild on the next solve(). After a
            # coordinate change the cached DM still carries pre-deform
            # coordinates, so F(v_prev) ≈ 0 and the solver converges in 0
            # iterations without updating the solution. mesh.adapt() already
            # does this; _deform_mesh must match.
            for solver in self._equation_systems_register:
                if solver is not None and hasattr(solver, "is_setup"):
                    solver.is_setup = False

            # Invalidate caches whose contents become stale when mesh
            # coordinates change. Matches the cache hygiene already
            # performed by mesh.adapt() and _legacy_access. Without
            # these, uw.function.evaluate (and any user code that keys
            # lookups off _topology_version) can return values
            # computed against the pre-deform mesh.
            self._evaluation_hash = None
            self._evaluation_interpolated_results = None
            if hasattr(self, '_dminterpolation_cache'):
                self._dminterpolation_cache.invalidate_all(
                    reason="mesh deformed")
            self._topology_version += 1

            # Propagate coordinate changes to registered submeshes
            for submesh in self._registered_submeshes:
                submesh.sync_coordinates_from_parent()

        return

    def _legacy_access(self, *writeable_vars: "MeshVariable"):
        """
        This context manager makes the underlying mesh variables data available to
        the user. The data should be accessed via the variables `data` handle.

        As default, all data is read-only. To enable writeable data, the user should
        specify which variable they wish to modify.

        Parameters
        ----------
        writeable_vars
            The variables for which data write access is required.

        Example
        -------
        Legacy pattern only — new code writes ``var.data[...]`` directly
        (see docs/developer/subsystems/data-access.md)::

            >>> import underworld3 as uw
            >>> mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4))
            >>> T = uw.discretisation.MeshVariable("T", mesh, 1)
            >>> with mesh._legacy_access(T):
            ...     T.data[:, 0] = 1.0
        """

        import time

        timing._incrementDepth()
        stime = time.time()

        if writeable_vars is not None:
            self._evaluation_hash = None
            self._evaluation_interpolated_results = None

            # Invalidate DMInterpolation cache when DM structure changes
            self._topology_version += 1
            self._dminterpolation_cache.invalidate_all("DM rebuilt with new variables")

        self._dm_initialized = True
        deaccess_list = []
        for var in self.vars.values():
            # if already accessed within higher level context manager, continue.
            if var._is_accessed == True:
                continue

            # set flag so variable status can be known elsewhere
            var._is_accessed = True
            # add to de-access list to rewind this later
            deaccess_list.append(var)

            # create & set vec
            var._set_vec(available=True)

            # grab numpy object, setting read only if necessary
            var._data = var.vec.array.reshape(-1, var.num_components)

            if var not in writeable_vars:
                var._old_data_flag = var._data.flags.writeable
                var._data.flags.writeable = False
            else:
                # increment variable state
                var._increment()

            # make view for each var component

            for i in range(0, var.shape[0]):
                for j in range(0, var.shape[1]):
                    # var._data_ij[i, j] = var.data[:, var._data_layout(i, j)]
                    var._data_container[i, j] = var._data_container[i, j]._replace(
                        data=var.data[:, var._data_layout(i, j)],
                    )

        class exit_manager:
            def __init__(self, mesh):
                self.mesh = mesh

            def __enter__(self):
                pass

            def __exit__(self, *args):
                for var in self.mesh.vars.values():
                    # only de-access variables we have set access for.
                    if var not in deaccess_list:
                        continue
                    # set this back, although possibly not required.
                    if var not in writeable_vars:
                        var._data.flags.writeable = var._old_data_flag
                    # perform sync for any modified vars.

                    if var in writeable_vars:
                        indexset, subdm = self.mesh.dm.createSubDM(var.field_id)

                        # sync ghost values
                        subdm.localToGlobal(var.vec, var._gvec, addv=False)
                        subdm.globalToLocal(var._gvec, var.vec, addv=False)

                        indexset.destroy()
                        subdm.destroy()
                        self.mesh._stale_lvec = True

                    var._data = None
                    var._set_vec(available=False)
                    var._is_accessed = False

                    for i in range(0, var.shape[0]):
                        for j in range(0, var.shape[1]):
                            var._data_container[i, j] = var._data_container[i, j]._replace(
                                data=f"MeshVariable[...].data is only available within mesh.access() context",
                            )

                timing._decrementDepth()
                timing.log_result(time.time() - stime, "Mesh.access", 1)

        return exit_manager(self)

    def access(self, *writeable_vars: "MeshVariable"):
        """
        Dummy access manager that provides deferred sync for backward compatibility.
        Uses NDArray_With_Callback.delay_callbacks_global() internally.

        This is a compatibility wrapper that allows existing code using the access()
        context manager to work with the new direct-access variable interfaces.
        All variable modifications are deferred and synchronized at context exit.

        Parameters
        ----------
        writeable_vars
            Variables that will be modified (ignored - all variables are writable
            with the new interface, this parameter is kept for API compatibility)

        Returns
        -------
        Context manager that defers variable synchronization until exit

        Notes
        -----
        This method is deprecated. New code should access variable.data or
        variable.array directly without requiring an access context.
        """
        import underworld3.utilities

        class DummyAccessContext:
            def __init__(self, mesh, writeable_vars):
                self.mesh = mesh
                self.writeable_vars = writeable_vars
                self.delay_context = None

            def __enter__(self):
                # Use NDArray_With_Callback global delay context for deferred sync
                self.delay_context = (
                    underworld3.utilities.NDArray_With_Callback.delay_callbacks_global(
                        "mesh.access compatibility"
                    )
                )
                return self.delay_context.__enter__()

            def __exit__(self, exc_type, exc_val, exc_tb):
                # This triggers all accumulated callbacks from all variables
                if self.delay_context:
                    return self.delay_context.__exit__(exc_type, exc_val, exc_tb)
                return False

        return DummyAccessContext(self, writeable_vars)

    @property
    def N(self) -> sympy.vector.CoordSys3D:
        r"""SymPy coordinate system for symbolic calculus.

        The base coordinate system used for gradient, divergence, and
        curl operations. Access base scalars via ``mesh.N.x``, ``mesh.N.y``,
        ``mesh.N.z`` and base vectors via ``mesh.N.i``, ``mesh.N.j``, ``mesh.N.k``.

        Returns
        -------
        sympy.vector.CoordSys3D
            The SymPy coordinate system object.

        See Also
        --------
        X : Coordinate system with data access.
        r : Tuple of coordinate scalars.
        """
        return self._N

    @property
    def Gamma_N(self) -> sympy.Matrix:
        r"""Deprecated alias — use :attr:`Gamma`.

        Retained for back-compatibility: returns ``Gamma / |Gamma|``, which
        is numerically identical to :attr:`Gamma` (the quadrature-point
        normal is already unit length).

        Returns
        -------
        sympy.Matrix
            Row matrix of normalised boundary normal components.
        """
        G = self.Gamma
        return G / sympy.sqrt(G.dot(G))

    @property
    def Gamma(self) -> sympy.Matrix:
        r"""The boundary unit normal, as a symbolic row matrix.

        This is the single user-facing normal symbol: use it in boundary
        integrands (:class:`uw.maths.BdIntegral`) and natural boundary
        conditions on any boundary, external or internal.

        The consumer that compiles the integrand resolves the symbol per
        boundary: on an external boundary the components map to PETSc's
        exact per-quadrature outward unit normal (``petsc_n[]``); on an
        internal boundary — where the discrete facet normal has no
        well-defined orientation (issue #327) — they are substituted with
        the mesh factory's declared analytic normal (see
        :meth:`canonical_normal` and :meth:`_resolve_boundary_normals`).

        Returns
        -------
        sympy.Matrix
            Row matrix of boundary normal components.
        """
        return sympy.Matrix(self._Gamma.base_scalars()[0 : self.cdim]).T

    @property
    def X(self):
        r"""Coordinate system with symbolic coordinates and data access.

        The primary interface for mesh coordinates, providing both symbolic
        expressions for equations and numerical data for evaluation.

        Returns
        -------
        CoordinateSystem
            Coordinate system object with:

            - ``mesh.X[0]``, ``mesh.X[1]``: Symbolic coordinate functions
            - ``mesh.X.coords``: Coordinate data array (vertex positions)
            - ``mesh.X.units``: Coordinate units
            - ``x, y = mesh.X``: Unpack symbolic coordinates

        Examples
        --------
        >>> x, y = mesh.X  # Symbolic coordinates for equations
        >>> coords = mesh.X.coords  # Numerical vertex positions

        See Also
        --------
        N : SymPy coordinate system for vector calculus.
        """
        return self._CoordinateSystem

    @property
    def CoordinateSystem(self) -> CoordinateSystem:
        r"""Alias for :attr:`X` (the coordinate system object)."""
        return self._CoordinateSystem

    @property
    def t(self):
        r"""Symbolic model time.

        A live-rampable ``constants[]`` atom carrying the clock owned by the
        orchestration model, ``uw.get_default_model().tracker.time``. Every
        solver repacks it from that clock immediately before solving, so an
        expression built on ``mesh.t`` follows time with no JIT recompilation
        per step.

        Maintain the clock as part of the timestepping loop (see
        ``docs/developer/guides/HOW-TO-WRITE-UW3-SCRIPTS.md``). A script that
        never advances it leaves ``mesh.t`` at zero.

        A dimensional clock is non-dimensionalised on the way in, so the value
        the kernels see is always in solver units.

        .. note::
            Assign it as part of an expression rather than bare. A boundary
            condition takes a Matrix / array form, and a bare atom handed to a
            scalar setter is stored by value.

        Examples
        --------
        >>> omega = 2 * np.pi / period
        >>> stokes.add_dirichlet_bc((V0 * sympy.sin(omega * mesh.t), 0.0), "Top")
        >>> model.tracker.time = 1.5 * uw.quantity(1, "Myr")
        >>> stokes.solve()                    # mesh.t picks the clock up
        """
        return self._t

    def _sync_time_from_model(self):
        """Repack ``mesh.t`` from the model clock. Called by every solver's
        ``_update_constants`` immediately before a solve, so an expression
        containing ``mesh.t`` sees the current time without a rebuild.

        Silent no-op when the model has no clock: ``mesh.t`` then stays at
        whatever it was last set to (0.0 for a fresh mesh), which is the
        behaviour a script that never advances a clock already expects.
        """
        try:
            model = uw.get_default_model()
            time = model.tracker.time
        except Exception:
            return
        if time is None:
            return
        try:
            if hasattr(time, "magnitude") or hasattr(time, "_pint_qty"):
                time = float(uw.non_dimensionalise(time))
            self._t.sym = sympy.sympify(float(time))
        except Exception:
            # A clock we cannot reduce to a number is not worth failing a
            # solve over; leave mesh.t as it stands.
            return

    @property
    def nullspace_rotations(self):
        """Symbolic velocity fields for rigid-body rotation null modes.

        Returns a list of SymPy Matrix expressions in mesh Cartesian
        coordinates. Empty for meshes with no rotation nullspace (boxes,
        wedge segments with walls). Set by mesh factory functions for
        closed surfaces (annulus, spherical shell, etc.).

        Each entry represents a rigid rotation: v = omega x r.

        The standard Stokes path reads these for ``petsc_use_nullspace``, and
        rotated free slip takes its rotation modes from them (#906). A mesh
        built without them (a gmsh import, a wrapped DM) declares its modes by
        assignment, ``mesh.nullspace_rotations = [sympy.Matrix([-y, x])]``;
        assigning ``[]`` declares that it has none. A mesh that does not declare
        has its rotations detected: rotated free slip keeps those that satisfy the
        discrete constraints. A declared mode is exempt from that test only while
        every rotated wall's vertices are equidistant from the rotation's centre;
        a deformed wall, such as a free surface, loses the exemption. Meshes
        adapted or cut from a declaring mesh inherit its modes.

        Returns
        -------
        list of sympy.Matrix
            Velocity fields for each independent rotation mode.

        Examples
        --------
        >>> annulus = uw.meshing.Annulus(...)
        >>> annulus.nullspace_rotations  # [Matrix([-y, x])]
        >>> shell = uw.meshing.SphericalShell(...)
        >>> shell.nullspace_rotations   # 3 rotation matrices
        """
        return list(self._nullspace_rotations or [])

    def _inherit_rotation_modes(self, parent):
        """Take ``parent``'s declared rotation modes, rewritten in this mesh's
        coordinates (each mesh has its own coordinate symbols). A mesh derived from
        it (adapted, cut, split, placed into) keeps its walls, and rotated free slip
        checks at each solve that a mode still leaves every wall in place (#906)."""
        modes = getattr(parent, "_nullspace_rotations", None)
        if modes is not None:
            to_self = dict(zip(parent.X, self.X))
            modes = [sympy.Matrix(m).xreplace(to_self) for m in modes]
        self._nullspace_rotations = modes

    @nullspace_rotations.setter
    def nullspace_rotations(self, modes):
        modes = [sympy.Matrix(m) for m in modes]
        coords = set(self.X)
        for m in modes:
            if len(m) != self.cdim:
                raise ValueError(
                    f"a rotation mode needs {self.cdim} components on this mesh, "
                    f"got {len(m)}: {m.T}")
            if not m.free_symbols <= coords:
                raise ValueError(
                    f"a rotation mode is a field of the mesh coordinates {tuple(self.X)} "
                    f"only, got {m.T}")
            if not _is_rigid_rotation(m, list(self.X)):
                raise ValueError(f"a rotation mode is a rigid rotation, omega x (r - c): "
                                 f"affine, with a nonzero antisymmetric gradient, and "
                                 f"zero on its axis (a screw is not one), got {m.T}")
        self._nullspace_rotations = modes

    @property
    def r(self) -> Tuple[sympy.vector.BaseScalar]:
        r"""Tuple of coordinate scalars :math:`(x, y)` or :math:`(x, y, z)`.

        Returns
        -------
        tuple
            Tuple of SymPy base scalars ``(N.x, N.y[, N.z])``.

        See Also
        --------
        rvec : Position vector form.
        """
        return self._N.base_scalars()[0 : self.cdim]

    @property
    def rvec(self) -> sympy.vector.Vector:
        r"""Position vector :math:`\mathbf{r} = x\hat{i} + y\hat{j} [+ z\hat{k}]`.

        Returns
        -------
        sympy.vector.Vector
            The position vector in the mesh coordinate system.
        """
        N = self.N

        r_vec = sympy.vector.Vector.zero

        N_s = N.base_scalars()
        N_v = N.base_vectors()
        for i in range(self.cdim):
            r_vec += N_s[i] * N_v[i]

        return r_vec

    @property
    def data(self) -> numpy.ndarray:
        """
        The array of mesh element vertex coordinates.

        .. deprecated:: 0.99.0
            Use :attr:`X.coords` instead.
            ``mesh.data`` is deprecated in favor of ``mesh.X.coords``
            (coordinate-system-aware interface).

        This is an alias for mesh.points (which is also deprecated).
        """
        import warnings

        warnings.warn(
            "mesh.data is deprecated, use mesh.X.coords instead", DeprecationWarning, stacklevel=2
        )
        return self.X.coords

    @property
    def points(self):
        """
        Mesh node coordinates in physical units.

        .. deprecated:: 0.99.0
            Use :attr:`X.coords` instead.
            ``mesh.points`` is deprecated in favor of ``mesh.X.coords``
            (coordinate-system-aware interface).

        When the mesh has coordinate scaling applied (via model units),
        this property automatically converts from internal model coordinates
        to physical coordinates for user access.

        When the mesh has coordinate units specified, returns a unit-aware array.

        Returns:
            numpy.ndarray or UnitAwareArray: Node coordinates (with units if specified)
        """
        import warnings

        warnings.warn(
            "mesh.points is deprecated, use mesh.X.coords instead", DeprecationWarning, stacklevel=2
        )

        model_coords = self._coords

        # Apply scaling to convert model coordinates to physical coordinates
        if hasattr(self.CoordinateSystem, "_scaled") and self.CoordinateSystem._scaled:
            scale_factor = self.CoordinateSystem._length_scale
            coords = model_coords * scale_factor
        else:
            coords = model_coords

        # Wrap with unit-aware array if units are specified. A vertex on a
        # partition boundary is on several ranks: the counting global
        # reductions count it once, on its owner
        from underworld3.utilities.nd_array_callback import mesh_vertex_coordinates
        if self.units is not None:
            from underworld3.utilities.unit_aware_array import UnitAwareArray

            return mesh_vertex_coordinates(UnitAwareArray(coords, units=self.units), self)

        return mesh_vertex_coordinates(coords, self)

    @points.setter
    def points(self, value):
        """Removed. Move mesh nodes with :meth:`deform`.

        The deprecated setter rebound ``self._coords`` to a plain ndarray,
        silently discarding the ``NDArray_With_Callback`` wrapper: the
        deform callback never fired, so PETSc coordinates, kd-trees and
        dependent caches were never updated — writes looked accepted but
        changed nothing downstream (2026-07 audit, BF-18 / READ-43).
        Rather than repair an already-deprecated write path, it now
        refuses loudly.
        """
        raise AttributeError(
            "Assigning to mesh.points has been removed: it never propagated "
            "the new coordinates to PETSc (2026-07 audit, BF-18). "
            "Use mesh.deform(new_coords) to move mesh nodes; read "
            "coordinates via mesh.X.coords."
        )

    @property
    def physical_coordinates(self):
        """
        Mesh coordinates in physical units.

        Returns the mesh coordinate array scaled to physical units using
        the model's length scale. Requires the mesh to be associated with
        a model that has reference quantities set.

        Returns
        -------
        UWQuantity or None
            Coordinates in physical units, or None if no model scaling available

        Examples
        --------
        >>> model.set_reference_quantities(domain_length=1000*uw.units.km, ...)
        >>> mesh = uw.meshing.StructuredQuadBox(...)
        >>> physical_coords = mesh.physical_coordinates  # In kilometers
        """
        if not hasattr(self, "_model") or self._model is None:
            return None

        return self._model.scale_to_physical(self.points, dimension="length")

    @property
    def physical_bounds(self):
        """
        Mesh bounds in physical units.

        Returns the mesh bounding box scaled to physical units using
        the model's length scale.

        COLLECTIVE: the bounding box spans the whole mesh, so it is reduced
        across ranks (see :meth:`_global_coord_bounds`).

        Returns
        -------
        tuple of UWQuantity or None
            (min_coords, max_coords) in physical units, or None if no model scaling

        Examples
        --------
        >>> physical_min, physical_max = mesh.physical_bounds
        >>> print(f"Domain: {physical_min} to {physical_max}")
        """
        if not hasattr(self, "_model") or self._model is None:
            return None

        min_coords, max_coords = self._global_coord_bounds()

        return (
            self._model.scale_to_physical(min_coords, dimension="length"),
            self._model.scale_to_physical(max_coords, dimension="length"),
        )

    @property
    def physical_extent(self):
        """
        Mesh spatial extent in physical units.

        Returns the mesh size (max - min) in each dimension scaled to physical units.

        COLLECTIVE: the extent spans the whole mesh, so it is reduced across
        ranks (see :meth:`_global_coord_bounds`).

        Returns
        -------
        UWQuantity or None
            Extent in physical units, or None if no model scaling

        Examples
        --------
        >>> extent = mesh.physical_extent
        >>> print(f"Domain size: {extent}")
        """
        if not hasattr(self, "_model") or self._model is None:
            return None

        min_coords, max_coords = self._global_coord_bounds()

        return self._model.scale_to_physical(
            max_coords - min_coords, dimension="length")

    def _global_coord_bounds(self):
        """Bounding box of the mesh nodes, ``(min_coords, max_coords)``.

        COLLECTIVE. Each rank holds only its own subdomain's nodes, so a
        rank-local ``min``/``max`` describes the partition rather than the
        mesh — every rank would report a different "domain size". The
        reduction makes the answer global and identical everywhere, and lets
        a rank owning no cells (hence no nodes) contribute the identity
        elements instead of raising on an empty array (issue #405).

        Reads the same node coordinates as the deprecated ``mesh.points``
        (without its warning or unit wrapping), so the physical-bounds /
        physical-extent answers are unchanged apart from being global.

        .. TODO(BUG): ``mesh.points`` already multiplies by
           ``CoordinateSystem._length_scale`` when the coordinate system is
           scaled, and both callers then pass the result through
           ``model.scale_to_physical(..., dimension="length")`` — a second
           application of the same factor. Reproduced here deliberately so
           this fix stays behaviour-neutral; the double scaling is a separate
           question for the units owner.
        """
        import numpy as np
        from mpi4py import MPI

        coords = np.asarray(self._coords, dtype=np.float64).reshape(
            -1, self.cdim)
        if getattr(self.CoordinateSystem, "_scaled", False):
            coords = coords * self.CoordinateSystem._length_scale
        coords = np.ascontiguousarray(coords)

        if coords.shape[0] > 0:
            local_min = np.ascontiguousarray(coords.min(axis=0))
            local_max = np.ascontiguousarray(coords.max(axis=0))
        else:
            local_min = np.full(self.cdim, np.inf)
            local_max = np.full(self.cdim, -np.inf)

        if uw.mpi.size > 1:
            # Buffer (uppercase) Allreduce: the pickling `allreduce` applies
            # MPI.MIN through Python's `min()`, which is ambiguous for arrays.
            global_min = np.empty_like(local_min)
            global_max = np.empty_like(local_max)
            uw.mpi.comm.Allreduce(local_min, global_min, op=MPI.MIN)
            uw.mpi.comm.Allreduce(local_max, global_max, op=MPI.MAX)
            local_min, local_max = global_min, global_max

        return local_min, local_max

    @timing.routine_timer_decorator
    def write_timestep(
        self,
        filename: str,
        index: int,
        outputPath: Optional[str] = "",
        meshVars: Optional[list] = [],
        swarmVars: Optional[list] = [],
        meshUpdates: bool = False,
        create_xdmf: bool = True,
        petsc_reload: bool = False,
    ):
        """
        Write mesh and selected variables for timestep output.

        This is the standard mesh output method. It always writes:

        - one mesh HDF5 file, shared across timesteps unless ``meshUpdates=True``
        - one HDF5 file per mesh variable
        The variable-file payloads are controlled explicitly:

        - ``create_xdmf=True`` writes a companion XDMF file that reads the
          dimensional ``/fields`` datasets directly for P1, P2 triangles and
          tetrahedra, DG0, and simplex DG1. All simplex DG1 variables share one
          disconnected-corner geometry in the mesh file; each variable stores
          one exact corner-nodal value array. Continuous P3+ fields receive one
          compact P1 visualization dataset; discontinuous DG2+ fields receive
          DG0.
        - ``petsc_reload=True`` writes native nondimensional PETSc DMPlex
          section/global-vector data under ``/restart/petsc``.
          Load that optional payload with ``MeshVariable.read_checkpoint()``
          for an exact solver restart. When XDMF is disabled, this is the only
          variable payload; no duplicate ``/fields`` values are written.
        - With both flags disabled, the established low-level native
          ``/fields`` output is retained for compatibility.

        Common choices are:

        - visualisation/remap only:
          ``create_xdmf=True, petsc_reload=False``
        - PETSc-native reload only (no duplicate ``/fields`` values):
          ``create_xdmf=False, petsc_reload=True``
        - unified visualisation/remap and PETSc reload:
          ``create_xdmf=True, petsc_reload=True``

        With both flags enabled, the same variable HDF5 file supports
        dimensional analysis, XDMF visualization, coordinate remapping, and
        exact PETSc-native restart without duplicate P1 field copies.

        Parameters
        ----------
        filename
            Output filename base. Files are written as
            ``<filename>.mesh.<index>.h5`` and
            ``<filename>.mesh.<variable>.<index>.h5``.
        index
            Timestep/output index used in generated filenames.
        outputPath
            Directory where output files are written.
        meshVars
            Mesh variables to write.
        swarmVars
            Swarm variables to write as proxy fields.
        meshUpdates
            If ``False``, reuse ``<filename>.mesh.00000.h5`` when it already
            exists. If ``True``, write an indexed mesh file for this timestep.
        create_xdmf
            Write ParaView/XDMF-compatible dimensional datasets and the
            companion XDMF file. DG1 on full-dimensional triangles/tetrahedra
            uses independent vertices per cell, preserving jumps without
            smoothing. Continuous P2 triangles and tetrahedra use their exact
            quadratic connectivity. Higher-order fields use compact P1 or DG0
            visualization reductions while their exact dimensional values
            remain in ``/fields``.
        petsc_reload
            Write PETSc DMPlex section/vector metadata for reload with
            ``MeshVariable.read_checkpoint()``.

        Notes
        -----
        Field and coordinate units and model-to-physical conversion factors
        are saved for dimensional output. ``index`` is an output identifier,
        not physical elapsed time; this writer does not record a simulation
        time scale or FreeSurface time metadata.

        """
        # A swarm proxy reaches the file from its own vector, refreshed by
        # nothing on the way out: bring every stale one up to date first, on
        # every rank together (.sym does not refresh).
        self.update_lvec()

        if create_xdmf:
            for var in meshVars or []:
                if getattr(var, "is_integration_point", False):
                    raise NotImplementedError(
                        "Integration-point XDMF output is not supported; use "
                        "create_xdmf=False for native-only output."
                    )
        options = PETSc.Options()
        options.setValue("viewer_hdf5_sp_output", True)
        options.setValue("viewer_hdf5_collective", False)

        output_base_name = os.path.join(outputPath, filename)

        # Fail early, with the absolute path in the message, if the output
        # directory is missing or read-only — clearer than a mid-write error.
        abs_dir = os.path.abspath(os.path.dirname(output_base_name))
        if not os.path.exists(abs_dir):
            raise RuntimeError(f"{abs_dir} does not exist")
        if not os.access(abs_dir, os.W_OK):
            raise RuntimeError(f"No write access to {abs_dir}")

        # Checkpoint the mesh file itself if required

        if not meshUpdates:
            from pathlib import Path

            mesh_file = output_base_name + ".mesh.00000.h5"
            path = Path(mesh_file)
            if not path.is_file():
                self.write(mesh_file)

        else:
            mesh_file = output_base_name + f".mesh.{index:05}.h5"
            self.write(mesh_file)

        if create_xdmf:
            _write_visualisation_geometry(self, mesh_file)

        checkpoint_variables = []
        if meshVars is not None:
            for var in meshVars:
                save_location = output_base_name + f".mesh.{var.clean_name}.{index:05}.h5"
                if create_xdmf:
                    var.write(save_location)
                    if petsc_reload:
                        self._write_petsc_reload_file(save_location, [var], mode="a")
                    _write_xdmf_field(self, var, save_location, mesh_file)
                elif petsc_reload:
                    # Exact-restart-only output needs the PETSc section/vector
                    # payload, not a second native /fields copy of the values.
                    self._write_petsc_reload_file(save_location, [var], mode="w")
                else:
                    # Preserve the established low-level native output when no
                    # optional visualization or restart payload was requested.
                    var.write(save_location)

        if swarmVars is not None:
            for svar in swarmVars:
                save_location = output_base_name + f".proxy.{svar.clean_name}.{index:05}.h5"
                svar.write_proxy(save_location)
                if petsc_reload:
                    checkpoint_variables.append((svar._meshVar, save_location))

        if petsc_reload:
            for var, save_location in checkpoint_variables:
                self._write_petsc_reload_file(save_location, [var], mode="a")

        if create_xdmf and uw.mpi.rank == 0:
            checkpoint_xdmf(
                output_base_name,
                meshUpdates,
                meshVars,
                swarmVars,
                index,
            )

        return

    @timing.routine_timer_decorator
    def petsc_save_checkpoint(
        self,
        index: int,
        meshVars: Optional[list] = [],
        outputPath: Optional[str] = "",
    ):
        """Save the mesh and mesh variables to HDF5 with XDMF.

        This is a convenience wrapper around ``write_timestep()`` that
        provides the simpler interface used by earlier Underworld3 code.
        Output uses the same compact dimensional ``/fields`` layout and XDMF
        generation as ``write_timestep()``.

        Parameters
        ----------
        meshVars :
            List of UW mesh variables to save. If left empty then just
            the mesh is saved.
        index :
            An index which might correspond to the timestep or output
            number (for example).
        outputPath :
            Path to save the data. If left empty it will save the data
            in the current working directory.
        """

        if meshVars is not None and not isinstance(meshVars, list):
            raise RuntimeError("`meshVars` does not appear to be a list.")

        # Split outputPath into directory and filename base for write_timestep().
        # Old callers pass outputPath like './output/' or './output/run_name'.
        import os

        outputPath = outputPath or ""
        if outputPath.endswith(os.sep) or outputPath.endswith("/"):
            # Directory only — use 'checkpoint' as the file base name
            directory = outputPath
            filename = "checkpoint"
        elif os.sep in outputPath or "/" in outputPath:
            # Path with filename component
            directory = os.path.dirname(outputPath)
            filename = os.path.basename(outputPath)
        else:
            # Bare name, no directory
            directory = ""
            filename = outputPath if outputPath else "checkpoint"

        self.write_timestep(
            filename=filename,
            index=index,
            outputPath=directory,
            meshVars=meshVars if meshVars is not None else [],
            swarmVars=[],
            meshUpdates=False,
            create_xdmf=True,
        )

    def _write_petsc_reload_variable(self, viewer, var):
        """Write one variable's PETSc DMPlex reload metadata to ``viewer``."""

        if var._lvec is None:
            var._set_vec(available=True)
        var._sync_lvec_to_gvec()

        iset, subdm = self.dm.createSubDM(var.field_id)
        subdm.setName(var.clean_name)
        old_lvec_name = var._lvec.getName()
        old_gvec_name = var._gvec.getName()

        try:
            var._lvec.setName(var.clean_name)
            var._gvec.setName(var.clean_name)
            self.dm.sectionView(viewer, subdm)
            self.dm.globalVectorView(viewer, subdm, var._gvec)
        finally:
            var._lvec.setName(old_lvec_name)
            var._gvec.setName(old_gvec_name)
            iset.destroy()
            subdm.destroy()

    def _petsc_layout_token(self):
        """This rank's part of the mesh's parallel layout: the chart, the cell
        count and the point SF's graph. Adding a variable rebuilds the DM but
        keeps these, and so does moving the mesh. The same token on every rank
        at a read means a vector this mesh wrote loads directly. Rank-local."""
        import hashlib
        pS, pE = self.dm.getChart()
        cS, cE = self.dm.getHeightStratum(0)
        digest = hashlib.sha1()
        if uw.mpi.size > 1:
            _nroots, leaves, remotes = self.dm.getPointSF().getGraph()
            for arr in (leaves, remotes):
                if arr is not None:
                    digest.update(numpy.ascontiguousarray(arr).tobytes())
        return (uw.mpi.size, int(pS), int(pE), int(cE - cS), digest.hexdigest())

    def _write_petsc_reload_file(self, checkpoint_file, variables, mode="w"):
        """Write compact DMPlex reload metadata and native global vectors."""

        old_dm_name = self.dm.getName()
        self.dm.setName("uw_mesh")
        # resolved before _short_io_path changes directory (see _from_plexh5)
        written_key = os.path.realpath(checkpoint_file)

        with _short_io_path(checkpoint_file) as io_filename:
            viewer = PETSc.ViewerHDF5().create(
                io_filename, mode, comm=PETSc.COMM_WORLD
            )
            viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
            viewer.pushGroup("/restart/petsc")
            try:
                # PETSc needs the complete source section to construct the
                # migration SF when the checkpoint is read with a different MPI
                # ownership ordering. This is metadata only; owned field values are
                # stored once in each variable's global-vector payload.
                self.dm.sectionView(viewer, self.dm)

                for var in variables:
                    self._write_petsc_reload_variable(viewer, var)

                uw.mpi.barrier()
                # this mesh, in this layout, wrote the file: read_checkpoint on
                # it may read it back directly (same_layout) when its own point
                # map is for another file (#1310)
                written = getattr(self, "_petsc_reload_written", None)
                if written is None:
                    written = self._petsc_reload_written = {}
                written[written_key] = self._petsc_layout_token()
            finally:
                viewer.popGroup()
                viewer.popFormat()
                viewer.destroy()
                if old_dm_name is not None:
                    self.dm.setName(old_dm_name)

    @timing.routine_timer_decorator
    def write_checkpoint(
        self,
        filename: str,
        outputPath: str = "",
        meshUpdates: bool = True,
        meshVars: Optional[list] = [],
        swarmVars: Optional[list] = [],
        index: Optional[int] = 0,
        unique_id: Optional[bool] = False,
        separate_variable_files: bool = True,
        create_xdmf: bool = False,
    ):
        """Compatibility wrapper for PETSc DMPlex reload output.

        This method is retained for existing callers. New code should use
        ``write_timestep(..., petsc_reload=True)`` so all mesh-variable output
        goes through the standard timestep writer. By default this compatibility
        method writes PETSc DMPlex section/vector metadata required for exact
        parallel reload and does not write XDMF or vertex-field visualisation
        datasets. Use ``create_xdmf=True`` to route through the unified
        timestep-style output path.

        Parameters
        ----------
        filename
            Checkpoint base filename. With ``outputPath`` unset, this may include
            a directory. With ``outputPath`` set, it is joined to that directory.
        outputPath
            Optional output directory, matching the ``write_timestep()`` style.
        meshUpdates
            If ``False``, write the mesh checkpoint only when it does not already
            exist. If ``True``, always write the indexed mesh checkpoint.
        meshVars, swarmVars
            Variables to write into checkpoint files.
        index
            Checkpoint index used in output filenames.
        unique_id
            Preserve existing unique-rank filename behaviour for checkpoint data.
        separate_variable_files
            If ``True`` (default), write one file per variable:
            ``<base>.<variable>.<index>.h5``. If ``False``, write all variables
            into one file: ``<base>.checkpoint.<index>.h5``.
        create_xdmf
            If ``True``, route through ``write_timestep()`` and write XDMF,
            dimensional field/remap data, and PETSc reload metadata. The output
            uses the timestep filename
            convention ``<base>.mesh.<variable>.<index>.h5``. This mode does
            not support ``unique_id=True`` or ``separate_variable_files=False``.
        """
        # A swarm proxy reaches the file from its own vector, refreshed by
        # nothing on the way out: bring every stale one up to date first, on
        # every rank together (.sym does not refresh).
        self.update_lvec()

        import warnings

        warnings.warn(
            "write_checkpoint() is deprecated and retained for compatibility. "
            "Use write_timestep(..., petsc_reload=True) for PETSc reload output; "
            "set create_xdmf=True when visualization/remap payloads are also "
            "needed.",
            FutureWarning,
            stacklevel=2,
        )

        if outputPath:
            filename = os.path.join(outputPath, filename)

        if create_xdmf:
            if unique_id:
                raise RuntimeError(
                    "write_checkpoint(create_xdmf=True) uses write_timestep() "
                    "layout and does not support unique_id=True."
                )
            if not separate_variable_files:
                raise RuntimeError(
                    "write_checkpoint(create_xdmf=True) uses per-variable "
                    "timestep files and does not support "
                    "separate_variable_files=False."
                )
            output_dir = os.path.dirname(filename)
            output_name = os.path.basename(filename)
            self.write_timestep(
                output_name,
                index=index,
                outputPath=output_dir,
                meshVars=meshVars,
                swarmVars=swarmVars,
                meshUpdates=meshUpdates,
                create_xdmf=True,
                petsc_reload=True,
            )
            return

        def _checkpoint_filename(var_name=None):
            variable_part = f".{var_name}" if var_name is not None else ".checkpoint"
            if unique_id:
                return filename + f"{uw.mpi.unique}{variable_part}.{index:05}.h5"
            return filename + f"{variable_part}.{index:05}.h5"

        old_dm_name = self.dm.getName()
        self.dm.setName("uw_mesh")

        try:
            with _temporary_petsc_option("dm_plex_view_hdf5_storage_version", "3.0.0"):
                # The mesh checkpoint is the same as the one required for visualisation

                if not meshUpdates:
                    from pathlib import Path

                    mesh_file = filename + f".mesh.{index:05}.h5"
                    path = Path(mesh_file)
                    if not path.is_file():
                        self.write(mesh_file, petsc_format=True)

                else:
                    self.write(filename + f".mesh.{index:05}.h5", petsc_format=True)

                variables = []
                if meshVars is not None:
                    variables.extend(meshVars)
                if swarmVars is not None:
                    variables.extend(svar._meshVar for svar in swarmVars)

                if separate_variable_files:
                    for var in variables:
                        self._write_petsc_reload_file(
                            _checkpoint_filename(var.clean_name), [var], mode="w"
                        )
                else:
                    self._write_petsc_reload_file(
                        _checkpoint_filename(), variables, mode="w"
                    )
        finally:
            if old_dm_name is not None:
                self.dm.setName(old_dm_name)

    # ----- Unitary snapshot / restore -----
    #
    # See ``src/underworld3/checkpoint/snapshot.py`` and
    # ``docs/developer/design/in_memory_checkpoint_design.md``. v1
    # captures deformed coords + per-MV global-vector DOFs; v1.2 will
    # add topology / section capture so the DM can be rebuilt on
    # restore after ``mesh.adapt()``.

    def snapshot_payload(self) -> dict:
        """Return a self-contained dict describing this mesh's state.

        The returned dict is consumed by
        :mod:`underworld3.checkpoint.snapshot` capture. Keys:

        - ``name``: stable string identifier for the mesh.
        - ``mesh_version``: current ``_mesh_version`` integer.
        - ``coords``: deformed mesh coordinates, in MODEL UNITS — the
          representation :meth:`_deform_mesh` writes back. ``mesh.X.coords``
          is the unit-aware view and returns metres when a model declares a
          length scale; capturing that and restoring it through
          ``_deform_mesh`` would multiply the mesh by the length scale on
          every restore, silently and without changing any array's shape.
        - ``vars``: ``{var.clean_name: gvec_array.copy()}`` for every
          mesh variable on this mesh.

        v1.2 will additionally populate a ``topology`` key with
        section / DM-topology data sufficient to rebuild the DM on
        restore.
        """
        coords = numpy.asarray(self._coords).copy()
        var_arrays: dict[str, numpy.ndarray] = {}
        for var in self.vars.values():
            var._sync_lvec_to_gvec()
            # Variables created but never touched have _gvec=None (lazy
            # allocation in MeshVariable). They carry no data so they
            # contribute nothing to the snapshot — skip cleanly.
            if var._gvec is None:
                continue
            var_arrays[var.clean_name] = numpy.asarray(var._gvec.array).copy()
        return {
            "name": self.name,
            "mesh_version": int(getattr(self, "_mesh_version", 0)),
            "coords": coords,
            "vars": var_arrays,
        }

    def apply_snapshot_payload(self, payload: dict) -> None:
        """Restore this mesh from a payload produced by :meth:`snapshot_payload`.

        v1 implementation writes coordinates and per-variable DOFs
        back in place. The captured DOF arrays must match the current
        section, which means ``_mesh_version`` must equal the captured
        value — mesh-adapt during the interval would have resized the
        section and is detected as a v1 refusal here.

        v1.2 will replace the ``_mesh_version`` refusal with a
        rebuild-from-payload path: destroy the current DM, rebuild
        from ``payload["topology"]``, allocate vectors, write DOFs,
        and re-bind MeshVariable / Swarm wrappers. The interface stays
        the same; only this method's body changes.
        """
        from underworld3.checkpoint.snapshot import SnapshotInvalidatedError

        current_version = int(getattr(self, "_mesh_version", 0))
        captured_version = int(payload["captured_mesh_version"])
        if current_version != captured_version:
            raise SnapshotInvalidatedError(
                f"mesh {self.name!r}: _mesh_version moved from "
                f"{captured_version} to {current_version} since snapshot. "
                f"mesh.adapt() rebuild on restore is scheduled for v1.2; "
                f"v1 refuses rather than corrupt the DOF arrays"
            )

        coords = numpy.asarray(payload["coords"])
        expected_shape = numpy.asarray(self._coords).shape
        # the shapes are per rank and the move below is collective: agreed
        problem = None
        if coords.shape != expected_shape:
            problem = (
                f"mesh {self.name!r}: coordinate shape changed "
                f"({coords.shape} vs current {expected_shape}); programming "
                f"error since _mesh_version matched"
            )
        uw.mpi.collective_raise(problem, error=SnapshotInvalidatedError)
        # Snapshot restore: variables are reloaded just below, so this is a
        # sanctioned internal coordinate move (no live-state transfer needed).
        # Only when the geometry actually moved: a move bumps the mesh version
        # and makes every solver on the mesh rebuild, and a rebuilt solver starts
        # from a different place, so a restore of an undeformed mesh would no
        # longer be invisible. Decided on every rank together, since the move
        # is collective.
        moved = int(not numpy.array_equal(coords, numpy.asarray(self._coords)))
        if self.dm.comm.tompi4py().allreduce(moved):
            with self._coord_mutation():
                self._deform_mesh(coords)

        # Every variable is synced and checked before any is written (the
        # coordinates above have already moved), and the first problem agreed
        # over the ranks: the shapes are per rank, and
        # the sync and the scatter below are collective, so no rank may leave
        # the loop early.
        current_vars = {var.clean_name: var for var in self.vars.values()}
        problem = None
        for var_clean_name, saved_array in payload["vars"].items():
            var = current_vars.get(var_clean_name)
            if var is None:
                problem = problem or (
                    f"mesh {self.name!r}: variable {var_clean_name!r} "
                    f"from snapshot is no longer present"
                )
                continue
            var._sync_lvec_to_gvec()
            current_shape = numpy.asarray(var._gvec.array).shape
            if saved_array.shape != current_shape:
                problem = problem or (
                    f"mesh {self.name!r}: variable {var_clean_name!r} gvec "
                    f"shape changed ({saved_array.shape} vs current "
                    f"{current_shape})"
                )
        uw.mpi.collective_raise(problem, error=SnapshotInvalidatedError)

        for var_clean_name, saved_array in payload["vars"].items():
            var = current_vars[var_clean_name]
            var._gvec.array[...] = saved_array
            iset, subdm = self.dm.createSubDM(var.field_id)
            subdm.globalToLocal(var._gvec, var._lvec, addv=False)
            iset.destroy()
            subdm.destroy()
            self._stale_lvec = True

    @timing.routine_timer_decorator
    def _view_reference_coordinates(self, viewer):
        """Write each fine vertex's reference coordinates beside the mesh (#690).

        The reference position is where refining the coarsest hierarchy level
        (as saved in the sidecar) puts the vertex, with no refinement callback
        and no mesh motion: exactly the geometry a reload rebuilds. Stored as
        a vertex vector on ``self.dm``, so a reload on any number of ranks
        reads it in the file's own vertex order and pairs the saved mesh with
        the rebuilt one exactly. Skipped (on every rank) if ``self.dm`` is no
        longer the refinement of the coarsest level. Collective.
        """
        # The coarsest level is already flagged for uniform refinement (by
        # _build_refined_hierarchy or the reload splice); refine() leaves it as is.
        # Where it was made, as the sidecar saves it: it may have moved with the
        # finest since (_move_coarse_levels_with_the_finest).
        coarsest = self._coarsest_level_as_built()
        reference = coarsest
        for _ in range(len(self.dm_hierarchy) - 1):
            refined = reference.refine()
            if reference is not coarsest:
                reference.destroy()
            reference = refined
        if coarsest is not self.dm_hierarchy[0]:
            coarsest.destroy()

        same = reference.getChart() == self.dm.getChart() and all(
            reference.getDepthStratum(d) == self.dm.getDepthStratum(d)
            for d in range(self.dm.getDepth() + 1)
        )
        from mpi4py import MPI

        if not uw.mpi.comm.allreduce(same, op=MPI.LAND):
            reference.destroy()
            return

        sdm = _vertex_section_dm(self.dm, _REFERENCE_COORDINATES)
        lvec = sdm.createLocalVec()
        lvec.array[...] = _vertex_coordinates(reference).ravel()
        gvec = sdm.createGlobalVec()
        sdm.localToGlobal(lvec, gvec, addv=PETSc.InsertMode.INSERT_VALUES)
        gvec.setName(_REFERENCE_COORDINATES)
        # Stored under the DM name the reload gives the loaded mesh
        # (_from_plexh5), which is where _load_reference_coordinates looks.
        old_name = self.dm.getName()
        self.dm.setName("uw_mesh")
        viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
        try:
            self.dm.sectionView(viewer, sdm)
            self.dm.globalVectorView(viewer, sdm, gvec)
        finally:
            viewer.popFormat()
            if old_name is not None:
                self.dm.setName(old_name)
            for obj in (gvec, lvec, sdm, reference):
                obj.destroy()

    def write(
        self,
        filename: str,
        index: Optional[int] = None,
        petsc_format: Optional[bool] = None,
    ):
        """
        Save mesh data to the specified hdf5 file.


        Parameters
        ----------
        filename :
            The filename for the mesh checkpoint file.
        index :
            Not yet implemented. An optional index which might
            correspond to the timestep (for example).
        petsc_format :
            If True, force PETSc DMPlex HDF5 checkpoint/restart topology.
            If False, force PETSc HDF5_VIZ topology only.
            If None, use PETSc's default HDF5 layout, which includes the
            restart-style topology and labels as well as visualization
            topology for XDMF.

        """

        if index is not None:
            raise RuntimeError("Recording `index` not currently supported")
            ## JM:To enable timestep recording, the following needs to be called.
            ## I'm unsure if the corresponding xdmf functionality is enabled via
            ## the PETSc xdmf script.
            # viewer.pushTimestepping(viewer)
            # viewer.setTimestep(index)

        with _short_io_path(filename) as io_filename:
            viewer = PETSc.ViewerHDF5().create(io_filename, "w", comm=PETSc.COMM_WORLD)
            try:
                if petsc_format is not None:
                    viewer_format = (
                        PETSc.Viewer.Format.HDF5_PETSC
                        if petsc_format
                        else PETSc.Viewer.Format.HDF5_VIZ
                    )
                    viewer.pushFormat(viewer_format)
                viewer(self.dm)
                if petsc_format is not False and len(self.dm_hierarchy) > 1:
                    self._view_reference_coordinates(viewer)
            finally:
                if petsc_format is not None:
                    viewer.popFormat()
                viewer.destroy()

        ## Add boundary metadata to the file

        import h5py, json

        # Use preferred selective_ranks pattern for metadata operations
        with uw.selective_ranks(0) as should_execute:
            if should_execute:
                # Context manager: an exception mid-block must not leak the
                # handle (a live handle keeps the HDF5 lock held).
                with h5py.File(filename, "a") as f:
                    g = f.create_group("metadata")

                    boundaries_dict = {i.name: i.value for i in self.boundaries}
                    g.attrs["boundaries"] = json.dumps(boundaries_dict)

                    if self.regions is not None:
                        regions_dict = {i.name: i.value for i in self.regions}
                        g.attrs["regions"] = json.dumps(regions_dict)

                    coordinates_type_dict = {
                        "name": self.CoordinateSystemType.name,
                        "value": self.CoordinateSystemType.value,
                    }
                    g.attrs["coordinate_system_type"] = json.dumps(coordinates_type_dict)

                    # Save ellipsoid metadata for geographic meshes
                    if hasattr(self.CoordinateSystem, "ellipsoid"):
                        ellipsoid_ser = {}
                        for k, v in self.CoordinateSystem.ellipsoid.items():
                            if hasattr(v, "to"):  # uw.quantity
                                ellipsoid_ser[k] = {
                                    "value": float(v.magnitude),
                                    "unit": str(v.units),
                                }
                            else:
                                ellipsoid_ser[k] = v
                        g.attrs["ellipsoid"] = json.dumps(ellipsoid_ser)

                    # Add coordinate units metadata
                    if hasattr(self, "coordinate_units"):
                        coord_units_dict = {
                            "coordinate_units": str(self.coordinate_units),
                            "coordinate_dimensionality": (
                                str(self.coordinate_dimensionality)
                                if hasattr(self, "coordinate_dimensionality")
                                else None
                            ),
                            "length_scale": (
                                str(self.length_scale) if hasattr(self, "length_scale") else None
                            ),
                            "mesh_type": type(self).__name__,
                            "dimension": self.dim,
                        }
                        g.attrs["coordinate_units"] = json.dumps(coord_units_dict)

                    # Number of coarse multigrid levels in the hierarchy (= number
                    # of refinements from the stored coarsest level up to the fine
                    # mesh). Used on reload to rebuild the intermediate levels.
                    g.attrs["hierarchy_coarse_levels"] = len(self.dm_hierarchy) - 1

        # Same quiescence contract as Swarm.save (issue #330): every rank
        # waits for rank 0's metadata append, so an immediate reopen of the
        # mesh file cannot hit HDF5 file locking.
        uw.mpi.barrier()

        # Persist the geometric-multigrid (FMG) hierarchy as a SINGLE sidecar
        # holding the coarsest level only. On reload the intermediate coarse
        # levels are rebuilt by refining it (they come back canonically numbered,
        # which is all the co-located nested interpolation needs). Without this
        # file a reloaded mesh has a single level and falls back to GAMG. One
        # single-DM HDF5 file (PETSc's HDF5_PETSC format holds one DMPlex per
        # file). Collective write. See _hierarchy_sidecar_name and the .h5 reload.
        if len(self.dm_hierarchy) > 1:
            coarse_dm = self._coarsest_level_as_built()
            sidecar = _hierarchy_sidecar_name(filename)
            with _short_io_path(sidecar) as io_filename:
                cviewer = PETSc.ViewerHDF5().create(io_filename, "w", comm=PETSc.COMM_WORLD)
                cviewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
                saved_name = coarse_dm.getName()
                coarse_dm.setName("uw_mesh")  # _from_plexh5 loads the DM named "uw_mesh"
                try:
                    cviewer(coarse_dm)
                finally:
                    coarse_dm.setName(saved_name)
                    cviewer.popFormat()
                    cviewer.destroy()
                    if coarse_dm is not self.dm_hierarchy[0]:
                        coarse_dm.destroy()

    def vtk(self, filename: str):
        """
        Save mesh to the specified file
        """

        viewer = PETSc.Viewer().createVTK(filename, "w", comm=PETSc.COMM_WORLD)
        viewer(self.dm)
        viewer.destroy()

    def generate_xdmf(self, filename: str):
        """
        This method generates an xdmf schema for the specified file.

        The filename of the generated file will be the same as the hdf5 file
        but with the `xmf` extension.

        Parameters
        ----------
        filename :
            File name of the checkpointed hdf5 file for which the
            xdmf schema will be written.
        """
        from underworld3.utilities import generateXdmf

        if uw.mpi.rank == 0:
            generateXdmf(filename)

        return

    # ToDo: rename this so it does not clash with the vars built in
    @property
    def vars(self):
        """
        A list of variables recorded on the mesh.
        """
        return self._vars

        # ToDo: rename this so it does not clash with the vars built in

    @property
    def block_vars(self):
        """
        A list of variables recorded on the mesh.
        """
        return self._block_vars

    def _get_coords_for_var(self, var):
        """
        This function returns the vertex array for the
        provided variable. If the array does not already exist,
        it is first created and then returned.
        """
        key = var._basis_key

        # if array already created, return.
        if key in self._coord_array:
            return self._coord_array[key]
        if getattr(var, "is_integration_point", False):
            # Cell-major, point-minor: the layout of the variable's own vector.
            self._coord_array[key] = var.integration_points.reshape(-1, self.cdim).copy()
        else:
            self._coord_array[key] = self._get_coords_for_basis(var.degree, var.continuous)
        return self._coord_array[key]

    @property
    def integration_rule(self):
        """The cell quadrature rule every field on this mesh is integrated on.

        Fixed by ``qdegree`` (PETSc's ``PetscDSSetUp`` forces one rule per
        discrete system), so it is a property of the mesh, not of any field.
        Integration-point variables are built on it.
        """
        if getattr(self, "_integration_rule", None) is None:
            fe = PETSc.FE().createDefault(
                self.dim, 1, self.isSimplex, self.qdegree, "integration_rule_", PETSc.COMM_SELF,
            )
            self._integration_rule = fe.getQuadrature()
            self._integration_rule_fe = fe   # keeps the rule alive
        return self._integration_rule

    def _verify_integration_rule(self, fe):
        """Raise unless ``fe`` integrates on this mesh's rule.

        An integration-point variable reads as zeros on any other rule, which
        would silently drop the term it carries, so a solver that attaches the
        mesh's auxiliary vector checks its own element here.
        """
        if fe is None or not any(getattr(v, "is_integration_point", False) for v in self.vars.values()):
            return
        q_mesh = numpy.asarray(self.integration_rule.getData()[0]).reshape(-1, self.dim)
        q_fe = numpy.asarray(fe.getQuadrature().getData()[0]).reshape(-1, self.dim)
        if q_mesh.shape != q_fe.shape or not numpy.allclose(q_mesh, q_fe, atol=1e-12):
            raise RuntimeError(
                f"Solver quadrature ({q_fe.shape[0]} points) differs from the mesh integration "
                f"rule ({q_mesh.shape[0]} points, qdegree={self.qdegree}); integration-point "
                "variables on this mesh would read as zero. Build the solver on mesh.qdegree."
            )

    def _basis_coordinate_dm(self, degree, continuous):
        """Coordinate DM carrying a degree-``degree`` Lagrange field.

        Its local section defines the node layout that
        :meth:`_get_coords_for_basis` reads, so anything that needs to know
        WHICH node is which — as opposed to just where the nodes are — has to
        come from this same DM. The caller destroys it.
        """
        dmold = self.dm.getCoordinateDM()
        dmold.createDS()
        dmnew = dmold.clone()

        options = PETSc.Options()
        options["coordinterp_petscspace_degree"] = degree
        options["coordinterp_petscdualspace_lagrange_continuity"] = continuous
        options["coordinterp_petscdualspace_lagrange_node_endpoints"] = False

        dmfe = PETSc.FE().createDefault(
            self.dim,
            self.cdim,
            self.isSimplex,
            self.qdegree,
            "coordinterp_",
            PETSc.COMM_SELF,
        )

        dmnew.setField(0, dmfe)
        dmnew.createDS()
        dmfe.destroy()          # DMSetField took its own reference
        return dmnew

    def _cell_node_indices(self, degree, continuous):
        """Rows of each cell's degrees of freedom, indexing exactly the array
        :meth:`_get_coords_for_basis` returns for the same ``(degree,
        continuous)``.

        Returns an ``(n_cells, nodes_per_cell)`` integer array; row ``k`` lists
        cell ``cStart + k``'s DOF rows in closure order. The order within a row
        is arbitrary but self-consistent, which is all any consumer needs: the
        weights are computed from the coordinates read at these same rows, so
        no reference-element node ordering is ever assumed. (Element assembly
        WOULD care — the two DOFs on an edge follow the edge's own orientation,
        not the cell's — so do not repurpose this for that.)

        Knowing a cell's nodes is what turns the adapt parent-CELL map into an
        exact transfer at any polynomial degree: for a Lagrange element the
        basis is dual to its nodal points, so a coarse cell's own DOF
        coordinates determine the coarse interpolant inside it (#425).
        """
        from math import comb

        key = (self.isSimplex, degree, continuous)
        if key in self._cell_node_array:
            return self._cell_node_array[key]

        from underworld3.utilities._plex_topology import closure_dof_rows

        dmnew = self._basis_coordinate_dm(degree, continuous)
        cStart, cEnd = self.dm.getHeightStratum(0)
        rows = closure_dof_rows(dmnew, dmnew.getLocalSection(),
                                numpy.arange(cStart, cEnd), self.cdim)
        dmnew.destroy()

        expected = comb(degree + self.dim, self.dim)
        counts = (rows >= 0).sum(axis=1)
        if not self.isSimplex or (counts != expected).any():
            # A tensor-product Q_k cell carries (k+1)^dim nodes, so the monomial
            # basis of total degree <= k would not be square against them and
            # the dual-basis construction does not apply. Say so here rather
            # than return a ragged array the caller has to second-guess.
            got = sorted(set(counts.tolist()))
            raise NotImplementedError(
                f"_cell_node_indices needs a simplex mesh: expected "
                f"{expected} nodes per cell for degree {degree} in {self.dim}D, "
                f"got {got}")

        self._cell_node_array[key] = rows.reshape(cEnd - cStart, expected)
        return self._cell_node_array[key]

    def _get_coords_for_basis(self, degree, continuous, vertices=None):
        """The coordinates of the nodes of a degree-``degree`` Lagrange field, an
        ``(n, cdim)`` array in the local layout of :meth:`_basis_coordinate_dm`
        (ghost nodes included).

        The interpolation matrix comes from UW3's copy of PETSc's nested
        interpolator, which assembles also on a rank that holds cells but owns
        none of their nodes (#902; ``petsc_dm_create_interpolation_within_plex``).

        ``vertices`` reads the nodes on other vertex coordinates than those the
        mesh stands on: one row per local vertex in point order, as
        ``_vertex_coordinates`` gives them, each rank's owned rows being the
        ones read. The matrix holds the place of every node in its cell and no
        coordinate, so vertices recorded earlier give the nodes of that time
        bit for bit.
        """
        from underworld3.cython.petsc_discretisation import (
            petsc_dm_create_interpolation_within_plex,
        )

        dmold = self.dm.getCoordinateDM()
        dmnew = self._basis_coordinate_dm(degree, continuous)

        matInterp = petsc_dm_create_interpolation_within_plex(dmold, dmnew)
        if vertices is None:
            coordsOld = self.dm.getCoordinates()
        else:
            coordsOld = self._coordinate_vector_of(vertices)
        coordsNewL = dmnew.getLocalVec()
        coordsNewG = dmnew.getGlobalVec()
        matInterp.mult(coordsOld, coordsNewG)
        dmnew.globalToLocal(coordsNewG, coordsNewL)

        arrcopy = coordsNewL.array.reshape(-1, self.cdim).copy()

        if vertices is not None:
            coordsOld.destroy()
        dmnew.restoreGlobalVec(coordsNewG)
        dmnew.restoreLocalVec(coordsNewL)
        # Clean up the PETSc interpolation objects built above. Without this
        # they accumulate until Python GC runs — noticeable in long adapt
        # loops that re-fill the coord cache per variable.
        matInterp.destroy()
        dmnew.destroy()

        return arrcopy

    def _coordinate_vector_of(self, vertices):
        """A global coordinate vector holding ``vertices``, one row per local
        vertex in point order (``_vertex_coordinates``). Each rank's owned rows
        are the ones kept. The caller destroys it."""
        from underworld3.utilities._plex_topology import section_offsets

        dm = self.dm
        vs, ve = dm.getDepthStratum(0)
        offsets = section_offsets(dm.getCoordinateSection(), numpy.arange(vs, ve))
        local = dm.getCoordinatesLocal().duplicate()
        local.array[offsets[:, None] + numpy.arange(self.cdim)] = vertices
        held = dm.getCoordinates().duplicate()
        dm.getCoordinateDM().localToGlobal(local, held)
        local.destroy()
        return held

    def _coord_rows_for_points(self, nav_dm, points):
        """Row indices into the navigation coordinate array (``_nav_coords``)
        for the given vertex plex points, via the coordinate PetscSection
        offsets.

        Correct in parallel: on the 1-cell-overlap navigation clone (manifold
        meshes) the local coordinate array is laid out by the coordinate
        section, so mapping a vertex with the affine shift ``plex_point -
        pStart`` runs negative or past the end across ghost/halo vertices
        (issue #360). The section offset is the authoritative vertex->row map.
        In serial the section offset equals ``(plex_point - pStart) * cdim``,
        so the rows returned here are bit-identical to the previous affine
        indexing (verified) and serial navigation is unchanged.
        """
        from underworld3.utilities._plex_topology import section_offsets

        return section_offsets(nav_dm.getCoordinateSection(),
                               numpy.asarray(points, dtype=numpy.int64)) // self.cdim

    def _navigation_coords_from_dm(self, nav_dm):
        """Section-consistent LOCAL coordinate rows for a navigation DM.

        On the 1-cell-overlap navigation clone (manifold meshes, parallel)
        ``distributeOverlap`` expands the coordinate section to cover the
        ghost vertices but does NOT scatter their coordinates into the local
        vector, so a plain ``getCoordinatesLocal()`` is short by the ghost
        rows and any vertex->row map overruns it (issue #360). Rebuild the
        full local coordinate vector through the coordinate DM's
        global->local scatter so every ghost vertex referenced by a local
        cell closure carries coordinates. In serial (no overlap) this equals
        ``getCoordinatesLocal()``.
        """
        from petsc4py import PETSc

        coord_dm = nav_dm.getCoordinateDM()
        local_coords = coord_dm.createLocalVec()
        coord_dm.globalToLocal(
            nav_dm.getCoordinates(), local_coords, addv=PETSc.InsertMode.INSERT_VALUES
        )
        return numpy.array(local_coords.array).reshape(-1, self.cdim)

    def _localized_cell_vertices(
        self, dm, cells: numpy.ndarray, P_raw: numpy.ndarray
    ) -> numpy.ndarray:
        """Per-cell vertex coordinates from PETSc's periodic coordinate chart.

        A periodic ``DM`` keeps, in its cell-coordinate DM, a per-cell copy of
        the coordinates of the cells that straddle the seam, unwrapped so that
        each cell is contiguous (``DMLocalizeCoordinates``, reported by
        ``DMGetCoordinatesLocalized``). ``DMPlexGetCellCoordinates`` returns
        that chart, and PETSc's own geometry readers use it: ``DMLocatePoints``
        locates in it, ``DMPlexComputeCellGeometryFEM`` integrates in it.

        The locator tables below did not. They read ``_nav_coords``, the raw
        vertex chart, in which a seam cell spans the whole domain: its centroid
        sits at mid-domain, its half-spaces enclose every point of that row (so
        it claims its neighbours' points), and the strip past the last raw
        vertex belongs to no cell at all — which makes
        :meth:`points_in_domain` report it exterior, and ``Swarm.migrate``
        delete a marker there.

        Parameters
        ----------
        dm : petsc4py.PETSc.DMPlex
            The DM the cells are numbered on (the nav DM where there is one).
        cells : numpy.ndarray
            Cell point numbers, the order ``P_raw`` is stacked in.
        P_raw : numpy.ndarray
            Raw vertex coordinates, shape ``(n_cells, n_vertices, cdim)``, in
            closure order.

        Returns
        -------
        numpy.ndarray
            ``P_raw`` itself when no cell's chart differs from its raw one, so
            a mesh without a periodic seam takes exactly the path it took
            before.
        """
        if dm is not self.dm or not getattr(self, "_periodic_chart", False):
            return P_raw
        section = dm.getCellCoordinateSection()
        coordinates = dm.getCellCoordinatesLocal()
        if section is None or coordinates is None or not coordinates.handle:
            return P_raw
        # Get-borrowed: neither is ours to destroy (same pattern as
        # _holds_cell_coordinates).
        array = coordinates.getArray()
        periods = self._periodic_lengths
        n_cells, num_vertices, cdim = P_raw.shape
        moved = {}
        stale = 0
        for cell in range(n_cells):
            point = int(cells[cell])
            if section.getDof(point) != num_vertices * cdim:
                # A cell whose chart is unchanged carries no cell-wise dofs:
                # DMLocalizeCoordinates stores only the cells that need it.
                continue
            offset = section.getOffset(point)
            block = numpy.asarray(
                array[offset:offset + num_vertices * cdim]
            ).reshape(num_vertices, cdim)
            shift = block - P_raw[cell]
            extent = float(numpy.ptp(P_raw[cell], axis=0).max())
            tol = _CHART_SHIFT_REL_TOL * extent if extent > 0.0 else 0.0
            if not _is_chart_lattice_shift(shift, periods, tol):
                stale += 1
                continue
            if numpy.abs(shift).max() <= tol:
                continue
            moved[cell] = block
        if stale:
            # The chart describes a mesh that has since moved. Both readers
            # fall back to the raw coordinates (petsc_tools.c applies the same
            # test), so say so once rather than silently reverting to the
            # pre-#1346 behaviour for this mesh.
            if not getattr(self, "_periodic_chart_warned", False):
                uw.pprint(
                    "underworld3: the periodic cell chart no longer matches this "
                    "mesh's coordinates (a coordinate change moves the vertices "
                    "and PETSc does not refresh the cell-wise copy), so the "
                    "locator and the interpolator both fall back to the raw "
                    "vertex chart. Classification and interpolation inside the "
                    "seam element revert to the behaviour before #1346.",
                )
                self._periodic_chart_warned = True
            return P_raw
        if not moved:
            return P_raw
        localized = P_raw.copy()
        for cell, block in moved.items():
            localized[cell] = block
        return localized

    def _build_kd_tree_index(self):

        if hasattr(self, "_index") and self._index is not None:
            return

        dim = self.dim
        # Navigation indices build from the nav DM (a 1-cell-overlap
        # clone on manifold meshes; identical to self.dm on volume
        # meshes). Cell indices in the resulting _indexMap and
        # _centroid_index correspond to nav-DM local cell ordering.
        nav_dm = self._nav_dm if self._nav_dm is not None else self.dm
        nav_coords = self._nav_coords

        cStart, cEnd = nav_dm.getHeightStratum(0)

        from underworld3.utilities._plex_topology import closure_points

        # Each cell's vertices in closure order, read as one table. The count
        # is the closure's own: the element table's vertex count does not
        # describe a 1-D surface mesh (it gave 4 for a line cell, and the
        # earlier per-cell slice then took the edge point itself as a vertex).
        cells = numpy.arange(cStart, cEnd)
        verts = closure_points(nav_dm, cells, 0)
        if (verts < 0).any():
            raise RuntimeError(
                "_build_kd_tree_index: the cells do not all have the same "
                "number of vertices")
        cell_num_points = verts.shape[1]
        n_cells = cEnd - cStart
        # Use raw internal array for KD-tree construction (avoid unit-aware wrapping)
        P = nav_coords[self._coord_rows_for_points(nav_dm, verts.ravel())].reshape(
            n_cells, cell_num_points, self.cdim)
        # A periodic DM's seam cells have a different, unwrapped chart (see the
        # helper); everything else comes back unchanged.
        P = self._localized_cell_vertices(nav_dm, cells, P)
        centroids = P.mean(axis=1)
        # Largest distance from a cell centroid to one of that cell's own
        # vertices, maximised over local cells. A convex cell is the convex
        # hull of its vertices, so every point of it lies within this distance
        # of its centroid — which makes it the rejection radius the locator
        # needs (see _get_closest_local_cells_internal).
        cell_reach = (float(numpy.linalg.norm(P - centroids[:, None, :],
                                              axis=2).max())
                      if n_cells else 0.0)
        # Control points: each cell's vertices pulled 1% toward its centroid,
        # then the centroid itself, cell by cell.
        control = numpy.concatenate(
            [0.99 * P + 0.01 * centroids[:, None, :], centroids[:, None, :]], axis=1)

        # A rank can own zero cells (small mesh / imbalanced partition):
        # shape the point arrays explicitly so an empty table is a
        # well-formed (0, cdim) array, which the KDTree accepts (issue #399).
        self._indexCoords = numpy.ascontiguousarray(
            control, dtype=numpy.float64).reshape(-1, self.cdim)
        self._index = uw.kdtree.KDTree(self._indexCoords)
        self._indexMap = numpy.repeat(cells, cell_num_points + 1).astype(numpy.int64)

        # Cell-centroid kdtree, built from the nav-DM cells in the
        # same enumeration order as _indexMap, so the indices it
        # returns can be used directly as nav-DM cell indices.
        # We keep _nav_centroids separate from _centroids (which is
        # the main-DM cell centroids set in __init__) so the FE-side
        # ``_centroids`` semantics are unchanged on manifold meshes.
        self._nav_centroids = numpy.ascontiguousarray(
            centroids, dtype=numpy.float64).reshape(-1, self.cdim)
        self._centroid_index = uw.kdtree.KDTree(self._nav_centroids)

        # Rejection radius for the lost-point walk. Rebuilt with the kd-tree
        # (i.e. invalidated by deform / adapt along with _index) — this is the
        # ONE place it is set, and the only builder of ``_index``, so a stale
        # reach cannot outlive the geometry it was measured on. Two other
        # builders (``_build_kd_tree_index_PIC``, ``_build_kd_tree_index_DS``)
        # set ``_index`` without the reach; both had zero callers and are
        # deleted rather than taught the new invariant. Pinned by
        # test_0761_point_locator.py::test_the_rejection_radius_is_rebuilt_when_the_mesh_moves.
        self._local_cell_reach = cell_reach

        return

    # Note - need to add this to the mesh rebuilding triggers
    def _facet_outward_unit_normal(
        self, facet_point_coords, facet_centroid, cell_centroid,
        cell_point_coords=None,
    ):
        """Outward unit normal of a cell facet, for each dimension/embedding case.

        Used by the in-cell / in-domain control-point builders
        (:meth:`_mark_faces_inside_and_out`,
        :meth:`_mark_local_boundary_faces_inside_and_out`): the returned
        normal orients the mirrored inner/outer control-point pair each
        facet gets. The four cases are:

        - ``dim == 1``: 1-manifold (annulus / shell boundary loop as a
          surface submesh) — a cell is an edge, its facets are end
          vertices. The outward direction is along the edge, away from
          the cell centroid (the sign fix below orients it).
        - ``dim == 2, cdim == 2``: 2-D volume mesh — perpendicular to the
          edge in the plane of the mesh.
        - ``dim == 2, cdim == 3``: 2-manifold in 3-space — perpendicular
          to the edge, lying in the cell's tangent plane (the natural
          generalisation of the 2-D rule, where the implicit z-hat is
          replaced by the explicit cell normal). Needs
          ``cell_point_coords`` (three cell vertices) to build the cell
          normal.
        - otherwise: 3-D simplex / hex face — face normal from two
          in-face edges.

        Parameters
        ----------
        facet_point_coords : ndarray
            Coordinates of the facet's vertices.
        facet_centroid, cell_centroid : ndarray
            Centroids used to orient the normal outward.
        cell_point_coords : ndarray, optional
            Coordinates of the owning cell's vertices; required only for
            the 2-manifold-in-3-space case.

        Returns
        -------
        ndarray
            Unit normal pointing from the cell centroid out through the
            facet.
        """
        if self.dim == 1:
            normal = facet_centroid - cell_centroid
        elif self.dim == 2 and self.cdim == 2:
            vector = facet_point_coords[1] - facet_point_coords[0]
            normal = numpy.array((-vector[1], vector[0]))
        elif self.dim == 2 and self.cdim == 3:
            cell_normal = numpy.cross(
                cell_point_coords[1] - cell_point_coords[0],
                cell_point_coords[2] - cell_point_coords[0],
            )
            edge_vector = facet_point_coords[1] - facet_point_coords[0]
            normal = numpy.cross(cell_normal, edge_vector)
        else:
            normal = numpy.cross(
                (facet_point_coords[1] - facet_point_coords[0]),
                (facet_point_coords[2] - facet_point_coords[0]),
            )

        # Orient outward: flip if the normal points from the facet centroid
        # back toward the cell centroid; normalise to unit length.
        inward_outward = numpy.sign(normal.dot(facet_centroid - cell_centroid))
        normal *= inward_outward / numpy.sqrt(normal.dot(normal))
        return normal

    def _mark_faces_inside_and_out(self):
        """
        Create a collection of control point pairs that are slightly inside
        and slightly outside each mesh face (mirrors to each other). This
        allows a fast lookup of whether we on the inside or outside of the plane
        defined by a face (i.e. same side or other side as the cell centroid). If we are inside
        for all faces in a convex polyhedron, then we are inside the cell.

        Internal Coordinate System Access Pattern
        ------------------------------------------
        This method uses `self._coords` (raw PETSc array) instead of `self.data`
        or `self.X.coords` (unit-wrapped properties) for performance and correctness:

        1. **Guard at boundaries**: External interfaces use unit-aware properties
        2. **Raw access internally**: Internal geometric calculations use `self._coords`
        3. **Performance**: Avoids UnitAwareArray overhead in tight loops
        4. **Correctness**: Prevents unit conversion issues in geometric operations

        This is the recommended pattern for internal mesh operations that manipulate
        coordinates directly.
        """

        if (
            hasattr(self, "faces_inner_control_points")
            and self.faces_inner_control_points is not None
            and hasattr(self, "faces_outer_control_points")
            and self.faces_outer_control_points is not None
        ):
            return

        dim = self.dim
        # Build face control points from the nav DM (includes ghost
        # cells on manifold meshes). Volume meshes have _nav_dm is
        # None and we use self.dm directly.
        nav_dm = self._nav_dm if self._nav_dm is not None else self.dm
        nav_coords = self._nav_coords

        cStart, cEnd = nav_dm.getHeightStratum(0)
        fStart, fEnd = nav_dm.getHeightStratum(1)
        pStart, pEnd = nav_dm.getDepthStratum(0)
        num_local_cells = cEnd - cStart
        cell_num_faces = self.element.entities[1]
        cell_num_points = self.element.entities[self.dim]
        face_num_points = self.element.face_entities[self.dim]

        # All elements in our mesh are a single type

        mesh_cell_outer_control_points = numpy.ndarray(
            shape=(cell_num_faces, num_local_cells, self.cdim)
        )
        mesh_cell_inner_control_points = numpy.ndarray(
            shape=(cell_num_faces, num_local_cells, self.cdim)
        )
        face_offset = _control_point_offset(1e-3, nav_coords)

        cells = numpy.arange(cStart, cEnd, dtype=numpy.int64)
        cell_vertices = numpy.array(
            [nav_dm.getTransitiveClosure(int(c))[0][-cell_num_points:]
             for c in cells],
            dtype=numpy.int64).reshape(num_local_cells, cell_num_points)
        raw_coords = nav_coords[
            self._coord_rows_for_points(nav_dm, cell_vertices.ravel())].reshape(
                num_local_cells, cell_num_points, self.cdim)
        vertex_coords = self._localized_cell_vertices(
            nav_dm, cells, raw_coords)
        chart_moves = vertex_coords is not raw_coords

        for cell, cell_id in enumerate(range(cStart, cEnd)):
            cell_faces = nav_dm.getCone(cell_id)
            if chart_moves:
                # This cell's own chart. A vertex shared with a neighbouring
                # cell has two positions and only this one describes THIS cell,
                # so the face vertices are looked up here, never globally.
                cell_point_coords = vertex_coords[cell]
                row_of = {int(p): i for i, p in enumerate(cell_vertices[cell])}
            else:
                # Use raw internal array for internal mesh operations (avoid unit-aware wrapping)
                cell_point_coords = raw_coords[cell]

            for face in range(cell_num_faces):

                points = nav_dm.getTransitiveClosure(cell_faces[face])[0][-face_num_points:]
                if chart_moves:
                    point_coords = numpy.array(
                        [cell_point_coords[row_of[int(p)]] for p in points])
                else:
                    # Use raw internal array for internal mesh operations (avoid unit-aware wrapping)
                    point_coords = nav_coords[
                        self._coord_rows_for_points(nav_dm, points)]

                face_centroid = point_coords.mean(axis=0)
                cell_centroid = cell_point_coords.mean(axis=0)

                # Face normal from point coordinates (already plain numpy
                # arrays); dimension-case dispatch lives in the helper.
                normal = self._facet_outward_unit_normal(
                    point_coords, face_centroid, cell_centroid,
                    cell_point_coords=cell_point_coords,
                )

                # Compute control points (all arrays are already plain numpy, no units)
                outside_control_point = face_offset * normal + face_centroid
                inside_control_point = -face_offset * normal + face_centroid

                mesh_cell_outer_control_points[face, cell, :] = outside_control_point
                mesh_cell_inner_control_points[face, cell, :] = inside_control_point

        self.faces_inner_control_points = mesh_cell_inner_control_points
        self.faces_outer_control_points = mesh_cell_outer_control_points

        return

    def _get_owned_cells_mask(self):
        """Return a boolean array of length n_local_cells (NAV-DM
        cells) where True means the cell is owned by this rank, False
        means it's a ghost cell brought in by
        ``DMPlexDistributeOverlap``.

        On a non-overlapped DM (the default for volume meshes), every
        cell is owned and the mask is all True — the downstream filter
        is a no-op. On the nav DM of a manifold mesh, ghost cells
        appear as leaves of the point SF in the cell range
        ``[cStart, cEnd)``.

        Cached on the mesh; rebuilt only when ``_mesh_version`` changes.
        """
        version = self._mesh_version
        cache = getattr(self, "_owned_cells_mask_cache", None)
        if cache is not None and cache.get("version") == version:
            return cache["mask"]

        nav_dm = self._nav_dm if self._nav_dm is not None else self.dm
        cStart, cEnd = nav_dm.getHeightStratum(0)
        n_local = cEnd - cStart
        mask = numpy.ones(n_local, dtype=bool)

        sf = nav_dm.getPointSF()
        if sf is not None:
            try:
                _, leaves, _ = sf.getGraph()
            except Exception:
                leaves = None
            if leaves is not None and len(leaves) > 0:
                leaves = numpy.asarray(leaves)
                # Leaves are global point IDs; cells live in [cStart, cEnd).
                cell_leaves = leaves[
                    (leaves >= cStart) & (leaves < cEnd)
                ] - cStart
                if cell_leaves.size > 0:
                    mask[cell_leaves] = False

        self._owned_cells_mask_cache = {"version": version, "mask": mask}
        return mask

    def _test_if_points_in_cells_internal(self, points, cells,
                                          on_boundary=True, tol=0.0):
        """
        Determine if the given points lie in the suggested cells.
        Uses a mesh skeletonization array to determine whether the point is
        with the convex polygon / polyhedron defined by a cell.

        Exact if applied to a linear mesh, approximate otherwise.

        On an overlapped DM (manifold meshes), a query point may land in
        a *ghost* cell — a cell owned by another rank and present locally
        only as part of the partition halo. Ghost cells are explicitly
        rejected so a single rank claims each point cleanly; the migrate
        loop's iterative fallback then routes the rejected point to the
        actual owning rank (where the same cell is genuinely owned).

        Parameters
        ----------
        points : numpy.ndarray
            Coordinate array, assumed already in model units (this internal
            helper does not perform unit conversion — use the public
            `test_if_points_in_cells` for unit-aware input).
        cells : numpy.ndarray
            1-D cell indices to test, one per point.
        on_boundary : bool, default True
            If True (the default), a point exactly on a cell face counts as
            inside that cell — the natural semantics for FE evaluation,
            where the basis at a shared face/vertex is consistent across
            the adjacent cells. A query point lying on a face shared by N
            cells passes the test for any of those N cells.

            If False, a point exactly on a face is reported as NOT inside —
            strict-inside semantics. Use this when uniqueness matters (a
            strict-ownership scheme where a shared-face point being claimed
            by all adjacent cells would be a bug).

            The implementation compares the squared distance from the query
            to a mirrored inner/outer control-point pair placed ±1e-3 along
            the face normal; a point exactly on the face has zero distance
            difference. With on_boundary=True the test accepts diff >= -1e-12
            (well below the 1e-3 control-point offset, well above 64-bit
            float roundoff); with on_boundary=False the test requires diff > 0.
        tol : float, default 0.0
            Face-RELATIVE tolerance — overrides ``on_boundary``'s absolute
            -1e-12 floor when nonzero. The test becomes
            ``diff > -tol * |O - I|^2`` (i.e. relative to the
            control-point separation squared). With ``tol == 0`` (the
            default) ``on_boundary`` controls the test as documented above.
            With ``tol > 0`` the test is relaxed to admit points within
            roughly ``tol`` of the face (relative to the face-normal
            separation), while still rejecting points that lie inside a
            *different* cell (whose diff is strongly negative). The
            parallel evaluation locator
            (``Mesh._robust_owning_cells``) uses ``tol=1e-2`` to admit
            on-face / partition-seam node queries that ``on_boundary=True``'s
            absolute 1e-12 floor is too tight to accept — for query
            coordinates slightly off the face (e.g. RBF-shifted node
            points), the geometric scale of the test needs to match the
            *mesh* spacing, not float roundoff. See memory
            project_pr207_loose_boundary_clash.
        """
        # Internal version - points assumed to already be in model units
        self._mark_faces_inside_and_out()

        cells = cells.reshape(-1)
        assert points.shape[0] == cells.shape[0]

        cStart, cEnd = self.dm.getHeightStratum(0)
        num_cell_faces = self.dm.getConeSize(cStart)

        insiders = numpy.ndarray(shape=(cells.shape[0], num_cell_faces), dtype=bool)

        # One loop computes the per-face inside/outside discriminator
        # (squared distance to the outer control point minus squared
        # distance to the inner one — positive means the query is on the
        # cell's side of the face); the acceptance test then depends on
        # the tolerance mode. A non-zero tol takes precedence over
        # on_boundary: it expresses a geometric tolerance relative to the
        # face-normal separation² (parallel evaluation locator), far wider
        # than on_boundary=True's absolute -1e-12 on-face floor, while
        # on_boundary=False is the strict-inside test (diff > 0).
        for f in range(num_cell_faces):
            control_points_o = self.faces_outer_control_points[f, cells]
            control_points_i = self.faces_inner_control_points[f, cells]
            diff = (
                ((control_points_o - points) ** 2).sum(axis=1)
                - ((control_points_i - points) ** 2).sum(axis=1)
            )
            if tol > 0.0:
                sep2 = ((control_points_o - control_points_i) ** 2).sum(axis=1)
                insiders[:, f] = diff > -tol * sep2
            elif on_boundary:
                insiders[:, f] = diff >= -1e-12
            else:
                insiders[:, f] = diff > 0

        result = numpy.all(insiders, axis=1)

        # Reject ghost-cell claims so ownership remains unique. No-op on
        # non-overlapped DMs where every cell is owned.
        owned_mask = self._get_owned_cells_mask()
        valid_cell = (cells >= 0) & (cells < owned_mask.shape[0])
        result[valid_cell] = result[valid_cell] & owned_mask[cells[valid_cell]]

        return result

    def _mark_local_boundary_faces_inside_and_out(self):
        """
        Create a collection of control point pairs that are slightly inside
        and slightly outside each boundary-defining face (mirrors to each other). This
        allows a fast lookup of whether we on the inside or outside of the domain.
        We cannot ensure convexity, so this is approximate when close to the boundary
        """

        if (
            hasattr(self, "boundary_face_control_points_kdtree")
            and self.boundary_face_control_points_kdtree is not None
            and hasattr(self, "boundary_face_control_points_sign")
            and self.boundary_face_control_points_sign is not None
        ):
            return

        # Build boundary control points from the nav DM (sees the
        # ghost cells on manifold meshes). On volume meshes nav_dm is
        # self.dm.
        nav_dm = self._nav_dm if self._nav_dm is not None else self.dm
        nav_coords = self._nav_coords

        cStart, cEnd = nav_dm.getHeightStratum(0)
        fStart, fEnd = nav_dm.getHeightStratum(1)
        pStart, pEnd = nav_dm.getDepthStratum(0)
        cell_num_faces = self.element.entities[1]
        cell_num_points = self.element.entities[self.dim]
        face_num_points = self.element.face_entities[self.dim]

        # On an overlapped DM (manifold meshes with the partition halo),
        # the outer edge of the halo masquerades as a boundary: faces
        # there have ``getJoin(face).shape[0] == 1`` because only one
        # of the two adjacent cells is in this rank's local view —
        # and that one is a ghost. Filter to faces whose single
        # bounding cell is OWNED locally; otherwise we'd build
        # control points along the partition seam and reject legitimate
        # interior points. No-op on non-overlapped DMs.
        owned_mask = self._get_owned_cells_mask()
        boundary_faces = []
        for face in range(fStart, fEnd):
            join = nav_dm.getJoin(face)
            if join.shape[0] != 1:
                continue
            cell = int(join[0])
            if cell < cStart or cell >= cEnd:
                continue
            if not owned_mask[cell - cStart]:
                continue
            boundary_faces.append(face)

        boundary_faces = numpy.array(boundary_faces)

        # Closed manifolds (e.g. SphericalManifold) have no boundary
        # faces — the kdtree path is honestly empty. Let the caller's
        # closest-local-cell short-circuit handle on-surface queries.
        if len(boundary_faces) == 0:
            self.boundary_face_control_points_kdtree = None
            self.boundary_face_control_points_sign = None
            self._domain_radius_squared = float("inf")
            return

        control_points_list = []
        control_point_sign_list = []

        # Pick the right centroid source: _nav_centroids if it's been
        # built (set in _build_kd_tree_index from nav-DM cells), else
        # the main-DM _centroids. On volume meshes these are equal.
        nav_centroids = getattr(self, "_nav_centroids", None)
        if nav_centroids is None:
            nav_centroids = self._centroids

        # A periodic seam cell's boundary faces must be built from that cell's
        # own chart (see _localized_cell_vertices): on a mesh periodic in a
        # direction that carries boundary faces, the raw chart puts the face at
        # the wrong end of the period, so its normal and its control points
        # would sit a whole period away from the face they belong to.
        chart_moves = (nav_dm is self.dm
                        and bool(getattr(self, "_periodic_chart", False)))
        chart_row = None
        if chart_moves:
            boundary_cells = numpy.unique(numpy.array(
                [int(nav_dm.getJoin(face)[0]) for face in boundary_faces],
                dtype=numpy.int64))
            cell_vertices = numpy.array(
                [nav_dm.getTransitiveClosure(int(c))[0][-cell_num_points:]
                 for c in boundary_cells],
                dtype=numpy.int64).reshape(len(boundary_cells), cell_num_points)
            raw_coords = nav_coords[
                self._coord_rows_for_points(nav_dm, cell_vertices.ravel())].reshape(
                    len(boundary_cells), cell_num_points, self.cdim)
            vertex_coords = self._localized_cell_vertices(
                nav_dm, boundary_cells, raw_coords)
            chart_moves = vertex_coords is not raw_coords
            if chart_moves:
                chart_row = {int(c): i for i, c in enumerate(boundary_cells)}

        boundary_offset = _control_point_offset(1e-8, nav_coords)

        for face in boundary_faces:
            cell = nav_dm.getJoin(face)[0]
            points = nav_dm.getTransitiveClosure(face)[0][-face_num_points:]
            if chart_moves:
                row = chart_row[int(cell)]
                chart_index = {int(p): i
                               for i, p in enumerate(cell_vertices[row])}
                point_coords = numpy.array(
                    [vertex_coords[row][chart_index[int(p)]] for p in points])
                cell_centroid = vertex_coords[row].mean(axis=0)
            else:
                point_coords = nav_coords[self._coord_rows_for_points(nav_dm, points)]  # raw array for internal calculations
                cell_centroid = nav_centroids[cell - cStart]
            face_centroid = point_coords.mean(axis=0)

            # Dimension-case dispatch lives in _facet_outward_unit_normal;
            # only the tangent-plane case (bounded 2-manifold in 3-space,
            # e.g. a partial-surface patch) needs the owning cell's vertex
            # coordinates, fetched lazily to keep the common cases cheap.
            cell_point_coords = None
            if self.dim == 2 and self.cdim == 3:
                if chart_moves:
                    cell_point_coords = vertex_coords[row]
                else:
                    cell_points = nav_dm.getTransitiveClosure(cell)[0][-cell_num_points:]
                    cell_point_coords = nav_coords[self._coord_rows_for_points(nav_dm, cell_points)]

            normal = self._facet_outward_unit_normal(
                point_coords, face_centroid, cell_centroid,
                cell_point_coords=cell_point_coords,
            )

            # Control points near centroid

            outside_control_point = boundary_offset * normal + face_centroid
            control_points_list.append(outside_control_point)
            control_point_sign_list.append(-1)

            inside_control_point = -boundary_offset * normal + face_centroid
            control_points_list.append(inside_control_point)
            control_point_sign_list.append(1)

            # Control points closer to face nodes

            for pt in range(0, face_num_points):

                outside_control_point = boundary_offset * normal + 0.8 * point_coords[pt] + 0.2 * face_centroid
                control_points_list.append(outside_control_point)
                control_point_sign_list.append(-1)

                inside_control_point = -boundary_offset * normal + 0.8 * point_coords[pt] + 0.2 * face_centroid
                control_points_list.append(inside_control_point)
                control_point_sign_list.append(1)

        control_points_array = numpy.array(control_points_list)
        control_point_kdtree = uw.kdtree.KDTree(control_points_array)
        control_point_sign = numpy.array(control_point_sign_list)

        self.boundary_face_control_points_kdtree = control_point_kdtree
        self.boundary_face_control_points_sign = control_point_sign

        # Domain bounding radius (squared): distance from centroid to farthest
        # control point. Points beyond this distance from their nearest control
        # point cannot be inside the domain.
        domain_centroid = control_points_array.mean(axis=0)
        radii_sq = numpy.sum((control_points_array - domain_centroid) ** 2, axis=1)
        self._domain_radius_squared = float(radii_sq.max())

        return

    def points_in_domain(self, points, strict_validation=True):
        """
        Determine if the given points lie in this rank's part of the domain.
        On a straight-sided simplex mesh, a point is in it when a local cell
        contains it (the exact locator), or lies within the evaluation face
        tolerance of a local cell. Other meshes use a mesh-boundary
        skeletonization array to decide inside from outside, and check the
        points close to the boundary against the cells.

        The claim is not exclusive: a point on a partition seam lies in the
        cells of every rank on that seam, and each of them claims it. To give
        each point to one rank, use :meth:`_points_owned_here`, as
        :meth:`Swarm.add_particles_with_coordinates` does.

        Parameters
        ----------
        points : array-like
            Coordinate array in any physical unit system (will be auto-converted).
            Plain numbers are assumed to be in model coordinates.
        strict_validation : bool
            Whether to perform strict validation near boundaries. Only other
            meshes read it: on a straight-sided simplex mesh the claim is
            containment (or the face tolerance near the boundary) either way.

        """
        return self._classify_points_in_domain(points, strict_validation)[0]

    def _points_owned_here(self, points, strict_validation=True):
        """Which of ``points`` this rank owns, when every rank is given the
        same points: each point :meth:`points_in_domain` claims goes to the
        lowest rank that claims it, so exactly one rank owns it.

        Only a point in a cell on a partition seam can be claimed by more than
        one rank (the cells of different ranks meet only there), so only those
        are compared. Each rank gathers the claimed points in its seam cells,
        and a point is the same point on two ranks when its coordinates are
        identical: the ranks were given the same array. A rank given a point
        no other rank was given keeps it, so pre-partitioned input is kept as
        it was. A point no rank claims is owned by none, as before.

        Collective: every rank reaches the seam-point reduction and the gather,
        an empty rank included.
        """
        claimed, cells = self._classify_points_in_domain(points, strict_validation)
        claimed = numpy.asarray(claimed, dtype=bool)
        if self.dm.getComm().getSize() == 1:
            return claimed

        from underworld3.utilities._plex_topology import closure_points

        shared = self._seam_points()                             # collective
        v0, v1 = self.dm.getDepthStratum(0)
        seam_vertices = numpy.array(sorted(p for p in shared if v0 <= p < v1),
                                    dtype=numpy.int64)
        cells = numpy.asarray(cells, dtype=numpy.int64)
        # A claimed point whose cell this rank did not locate (the sign test of a
        # mesh that is not straight-sided simplices) is compared too.
        compared = claimed & (cells < 0)
        located = numpy.flatnonzero(claimed & (cells >= 0))
        if located.shape[0] > 0 and seam_vertices.shape[0] > 0:
            owning, where = numpy.unique(cells[located], return_inverse=True)
            vertices = closure_points(self.dm, owning, 0)
            on_seam = numpy.isin(vertices, seam_vertices).any(axis=1)
            compared[located[on_seam[where]]] = True

        # Shaped by the mesh, not the input: a rank given no points has an
        # empty array, and must still reach the gather below.
        mine = numpy.asarray(points, dtype=float).reshape(-1, self.cdim)[compared]
        counts = numpy.array(uw.mpi.comm.allgather(int(mine.shape[0])), dtype=int)
        if counts.sum() == 0:
            return claimed
        every = numpy.concatenate(uw.mpi.comm.allgather(mine), axis=0)
        rank_of = numpy.repeat(numpy.arange(counts.shape[0]), counts)
        _, group = numpy.unique(every, axis=0, return_inverse=True)
        group = group.reshape(-1)
        owner = numpy.full(group.max() + 1, counts.shape[0], dtype=int)
        numpy.minimum.at(owner, group, rank_of)
        offset = int(counts[:uw.mpi.rank].sum())
        here = group[offset:offset + mine.shape[0]]
        owned = claimed.copy()
        owned[numpy.flatnonzero(compared)] = owner[here] == uw.mpi.rank
        return owned

    def _classify_points_in_domain(self, points, strict_validation=True, exact_location=False):
        """In/out classification, keeping the owning cells it had to locate.

        ``points_in_domain`` located the near-boundary points and threw the
        owning cells away, leaving the interpolator to locate them a second
        time. This hands them over instead, so evaluation locates each point
        once (#551 item 2).

        Parameters
        ----------
        points : array-like
            Coordinate array in any physical unit system (will be
            auto-converted).
        strict_validation : bool
            Whether to perform strict validation near boundaries. Ignored on a
            straight-sided simplex mesh, where the claim is containment either
            way.
        exact_location : bool
            Evaluation's classification (passed by ``evaluate_nd``): on a
            simplex mesh in serial, the face tolerance is tested against the
            cell the walk left the mesh through.

        Returns
        -------
        in_or_not : numpy.ndarray of bool
            Exactly what :meth:`points_in_domain` returns.
        cells : numpy.ndarray of int
            On a straight-sided simplex mesh, every point is located, so this
            holds the owning cell of every claimed point (the containing cell,
            or the one the face tolerance claimed it for) and ``-1`` exactly
            where ``in_or_not`` is False; a caller need not locate those points
            again. On other meshes, the owning cell for the points the
            classification actually located, at the evaluation face tolerance
            (:meth:`_robust_owning_cells`), and ``-1`` everywhere else: for an
            EXTERIOR point that means "not in the local mesh"; for an INTERIOR
            point it means "not looked up", because the boundary-sign test
            settled it without a search.
        """
        # Convert points to model coordinates using the unified conversion function
        # This handles all coordinate formats: plain numbers, unit-aware coordinates, lists, tuples, arrays
        import underworld3 as uw
        from underworld3.function.unit_conversion import _convert_coords_to_si

        # _convert_coords_to_si now converts to model coordinates (despite the name)
        # and handles all the complexity of extracting values from unit-aware coordinates
        model_points = _convert_coords_to_si(points)

        # get_max_radius() is COLLECTIVE, so it must be reached by every rank
        # before any rank takes a short-circuit below — otherwise the starved
        # ranks skip the reduction their peers are sitting in (issue #405).
        max_radius = self.get_max_radius()

        self._mark_local_boundary_faces_inside_and_out()

        if model_points.shape[0] == 0:
            return (numpy.array([], dtype=bool),
                    numpy.array([], dtype=numpy.int64))

        cells = numpy.full(model_points.shape[0], -1, dtype=numpy.int64)

        # A rank owning no cells contains no points, so the honest answer is
        # False everywhere. Its local boundary skeleton is empty too, and the
        # closest-local-cell test below would otherwise have to interrogate a
        # cell set that does not exist.
        cStart, cEnd = self.dm.getHeightStratum(0)
        if cEnd == cStart:
            return numpy.zeros(model_points.shape[0], dtype=bool), cells

        # Cd-1 surface mesh: no boundary-face control points exist
        # (see _mark_local_boundary_faces_inside_and_out). Per the
        # surface-mesh contract, query points are assumed to lie on
        # the manifold; the closest-local-cell test is the right
        # filter, not an inside/outside split.
        if self._simplex_locator() is not None:
            # On a simplex mesh the exact locator decides, for evaluation and for
            # points_in_domain alike: a point is interior when a local cell
            # contains it, or the face tolerance of _robust_owning_cells claims
            # it. The boundary-face sign test below stood in for containment far
            # from the local boundary, and on a strongly sheared mesh it called a
            # contained point exterior (#1123): a swarm's migration then put that
            # particle on no rank, while global_evaluate's ownership had it.
            # Style Charter section 12: containment, not a sign test.
            if exact_location:
                # evaluation: the serial exit-cell tolerance test (#1175)
                cells = numpy.asarray(
                    self._robust_owning_cells(model_points, for_evaluation=True),
                    dtype=numpy.int64)
                return cells >= 0, cells
            # Claims: exact containment first. A point no local cell contains
            # takes the face tolerance development applied near the boundary,
            # so claims change only by contained points: in parallel the
            # evaluation tolerance (_robust_owning_cells), in serial the
            # cell-wall test's own (_get_closest_local_cells_internal).
            locator = self._simplex_locator()
            cells, _, _ = self._walk_to_owning_cells(locator, model_points)
            lost = numpy.flatnonzero(cells < 0)
            # Only near the local boundary, as development applied it: the face
            # tolerance cannot claim a point farther away, and testing every
            # point outside the domain cost 7.6 of 11 s on 1e6 points.
            if lost.shape[0] > 0 and self.boundary_face_control_points_kdtree is not None:
                dist2, _ = self.boundary_face_control_points_kdtree.query(
                    model_points[lost], k=1, sqr_dists=True)
                lost = lost[numpy.asarray(dist2).ravel() < 2 * max_radius ** 2]
            if lost.shape[0] > 0:
                if self._eval_use_robust_location():
                    # _robust_owning_cells' own tolerance search, without walking
                    # these points a second time
                    cells[lost] = numpy.asarray(
                        self._get_closest_local_cells_internal(
                            model_points[lost], tol=self._EVAL_FACE_TOL),
                        dtype=numpy.int64)
                else:
                    near = numpy.asarray(
                        self._get_closest_local_cells_internal(model_points[lost]),
                        dtype=numpy.int64)
                    cells[lost] = near
            return cells >= 0, cells
        if self.boundary_face_control_points_kdtree is None:
            in_or_not = self._get_closest_local_cells_internal(model_points) != -1
            return in_or_not, cells

        dist2, closest_control_points_ext = self.boundary_face_control_points_kdtree.query(
            model_points, k=1, sqr_dists=True
        )
        dist2 = numpy.asarray(dist2).ravel()  # kd-tree returns (n,1) for k=1
        in_or_not = self.boundary_face_control_points_sign[closest_control_points_ext] > 0

        # Points very far from the nearest boundary face are definitely exterior.
        # The sign heuristic only works for points within the domain's neighbourhood;
        # beyond that, "nearest control point" is arbitrary.
        far_from_domain = dist2 > self._domain_radius_squared
        in_or_not[far_from_domain] = False

        # Points close to the boundary need the expensive cell-location check.
        #
        # The plain cell-wall test (_get_closest_local_cells_internal) returns
        # -1 for points sitting exactly on a cell face/edge OR on the domain
        # boundary — even though an on-boundary point is in the (closed) domain.
        # That rejection is what strands on-face / partition-seam / domain-
        # boundary NODE points in swarm migration (they are never "claimed", so
        # the domain-centroid routing leaves them on a non-containing rank) and
        # what routes them to rank-local RBF in evaluation. On parallel simplex
        # / manifold meshes (mesh._eval_use_robust_location()) defer instead to
        # the bulletproof barycentric locator, which returns a valid adjacent
        # cell (>= 0) for any point genuinely in/on the mesh and -1 only for
        # true exterior. Serial / non-simplex keep the cell-wall test
        # (bit-identical to the validated baseline).
        #
        # Only the robust locator's answer is kept as a cell hint: it is the
        # same call the evaluation path makes, so keeping it saves a repeat.
        # The cell-wall test runs at a different face tolerance and its answer
        # is a classification, not a hint.
        near_boundary = numpy.where(dist2 < 2 * max_radius**2)[0]
        near_boundary_points = model_points[near_boundary]

        if self._eval_use_robust_location():
            cells[near_boundary] = self._robust_owning_cells(near_boundary_points)
            in_or_not[near_boundary] = cells[near_boundary] >= 0
        else:
            in_or_not[near_boundary] = (
                self._get_closest_local_cells_internal(near_boundary_points) != -1
            )

        if strict_validation:
            chosen_ones = numpy.where(in_or_not == True)[0]
            chosen_points = model_points[chosen_ones]
            if self._eval_use_robust_location():
                cells[chosen_ones] = self._robust_owning_cells(chosen_points)
                in_or_not[chosen_ones] = cells[chosen_ones] >= 0
            else:
                in_or_not[chosen_ones] = self._get_closest_local_cells_internal(chosen_points) != -1

        # A point demoted to exterior keeps no hint: it goes to RBF.
        cells[~in_or_not] = -1

        return in_or_not, cells

    @timing.routine_timer_decorator
    def get_closest_cells(self, coords: numpy.ndarray) -> numpy.ndarray:
        """
        This method uses a kd-tree algorithm to find the closest
        cells to the provided coords. For a regular mesh, this should
        be exactly the owning cell, but if the mesh is deformed, this
        is not guaranteed. Note, the nearest point may not be all
        that close by - use get_closest_local_cells to filter out points
        that are (probably) not within any local cell.

        Parameters:
        -----------
        coords:
            An array of the coordinates for which we wish to determine the
            closest cells. This should be a 2-dimensional array of
            shape (n_coords,dim) in any physical unit system (will be auto-converted).
            Plain numbers are assumed to be in model coordinates.

        Returns:
        --------
        closest_cells:
            An array of indices representing the cells closest to the provided
            coordinates. This will be a 1-dimensional array of
            shape (n_coords).
        """
        import numpy as np

        # Convert coords to model coordinates
        # Simply extract raw values - np.asarray handles unit-aware objects correctly
        model_coords = np.asarray(coords)

        self._build_kd_tree_index()

        if len(model_coords) > 0:
            dist, closest_points = self._index.query(model_coords, k=1, sqr_dists=False)
            # >= : valid indices are 0..n-1, and the empty-tree sentinel
            # (0 with n=0) must trip this guard, not index _indexMap (#399).
            if np.any(closest_points >= self._index.n):
                raise RuntimeError(
                    "An error was encountered attempting to find the closest cells to the provided coordinates."
                )
            return self._indexMap[closest_points]
        else:
            ### returns an empty 1D array if no coords are provided
            # CRITICAL: Must return 1D array, not 2D, for Cython buffer compatibility
            return numpy.array([], dtype=numpy.int64)

    # Safety factor on the local cell reach used to reject a query point
    # before the lost-point walk. See _get_closest_local_cells_internal.
    _LOCATOR_REACH_MARGIN = 2.0

    def _get_closest_local_cells_internal(
        self,
        coords: numpy.ndarray,
        on_boundary: bool = True,
        tol: float = 0.0,
    ) -> numpy.ndarray:
        """
        This method uses a kd-tree algorithm to find the closest
        cells to the provided coords. For a regular mesh, this should
        be exactly the owning cell, but if the mesh is deformed, this
        is not guaranteed. Also compares the distance from the cell to the
        point - if this is larger than the "cell size" then returns -1

        A point the first containment test rejects is looked for among the
        nearest cell centroids. Points too far from the local mesh to be in
        any of its cells are rejected before that walk starts, and a point
        leaves the walk as soon as a cell claims it, so the walk costs what is
        still lost rather than what was asked for.

        .. note:: **Which containing cell you get changed (#551).**

           A point on a shared vertex, edge or face is contained by several
           cells and this routine returns one of them; *which* one has never
           been part of the contract. It used to be the last cell to claim the
           point across up to 50 rounds of the walk — an order that depended
           on whether some unrelated point in the same batch was still lost.
           It is now the containing cell with the nearest centroid, which is
           batch-independent. Measured on a uniform 3-D simplex box, 35% of
           near-vertex queries (the population that actually enters the walk;
           exact vertices and centroids are answered before it) come back in a
           different — equally containing — cell.

           For a CONTINUOUS field that is invisible: the interpolants of the
           containing cells agree at the shared point. For a DISCONTINUOUS
           field (P0, or the P2/P0-discontinuous pressure space the fault work
           uses) the cell *is* the answer, so the evaluated value moves by
           O(jump) at such points — measured max 1.935 on a P0 field of range
           2. Both values are legitimate: each is the value of a cell that
           contains the query. Code that needs a specific side of a jump must
           say which side, not rely on the locator's tie-break.

        ``on_boundary`` and ``tol`` are forwarded to the in-cell
        containment test (see ``_test_if_points_in_cells_internal``).
        Default ``(on_boundary=True, tol=0.0)`` admits on-face queries
        at PR #207's absolute -1e-12 floor — the FE-evaluation-natural
        semantics. Pass ``on_boundary=False`` for strict-inside (a
        point exactly on a face returns -1). ``tol > 0`` admits on-face
        points at a face-relative tolerance, taking precedence over
        ``on_boundary``.

        Parameters:
        -----------
        coords:
            An array of the coordinates for which we wish to determine the
            closest cells. This should be a 2-dimensional array of
            shape (n_coords,dim), assumed already in model units (this
            internal helper does not perform unit conversion — use the
            public `get_closest_local_cells` for unit-aware input).
        on_boundary : bool, default True
            Forwarded to `_test_if_points_in_cells_internal`. If True (the
            default), queries exactly on a cell face count as inside that
            cell — the natural semantics for FE-evaluation hints (every mesh
            vertex sits on the faces of every cell containing it). If False,
            strict-inside semantics; boundary queries come back as -1.
        tol : float, default 0.0
            Face-relative tolerance, forwarded to
            `_test_if_points_in_cells_internal`. When > 0, the in-cell
            test becomes ``diff > -tol * |O-I|²`` and takes precedence
            over ``on_boundary``. Used by the parallel evaluation
            locator (`Mesh._robust_owning_cells`) to admit on-face /
            partition-seam node queries at a mesh-spacing-relative
            tolerance — wider than ``on_boundary=True``'s absolute
            -1e-12 floor.

        Returns:
        --------
        closest_cells:
            An array of indices representing the cells closest to the provided
            coordinates. This will be a 1-dimensional array of
            shape (n_coords).


        """
        import numpy as np

        # Internal version - coords assumed to already be in model units
        # Create index if required
        self._build_kd_tree_index()

        if len(coords) > 0:
            control_point_distance, closest_points = self._index.query(
                coords, k=1, sqr_dists=False)
            # >= : valid indices are 0..n-1, and the empty-tree sentinel
            # (0 with n=0) must trip this guard, not index _indexMap (#399).
            if np.any(closest_points >= self._index.n):
                raise RuntimeError(
                    "An error was encountered attempting to find the closest cells to the provided coordinates."
                )
        else:
            return np.zeros((0,))

        cells = self._indexMap[closest_points]
        cStart, cEnd = self.dm.getHeightStratum(0)

        # We need to filter points that lie outside the mesh but
        # still are allocated a nearby element by this distance-only check.
        # On a 2-manifold in 3-space the in-cell test is the
        # in-tangent-plane half-space rule (Site A in
        # _mark_faces_inside_and_out generalises the perpendicular
        # construction to ``cell_normal × edge``), so this works
        # uniformly on volume meshes and cd-1 manifolds.

        inside = self._test_if_points_in_cells_internal(
            coords, cells, on_boundary=on_boundary, tol=tol)
        cells[~inside] = -1
        lost_points = np.where(inside == False)[0]

        if lost_points.shape[0] == 0:
            return cells

        # Part 2 - try to find the lost points by walking nearby cells.
        #
        # Reject what cannot possibly be found, first. Every cell contributes
        # its centroid to the control-point kd-tree, so a point lying in cell c
        # is at most |p - centroid_c| from its NEAREST control point, and a
        # convex cell puts that within the cell's vertex reach. A lost point
        # whose nearest control point is beyond the largest local reach is in
        # no local cell and the walk has nothing to find for it. Without this
        # every genuinely foreign point pays the full 50-neighbour walk — 51
        # containment tests against 1 for an owned point — and the foreign
        # fraction is exactly what grows with rank count (#551).
        #
        # The margin is deliberately loose. The in-cell test admits a thin
        # slab outside each face (``tol``), and a badly shaped cell expands
        # further under that slab than a well-shaped one; a factor of two on
        # the reach covers both with room to spare while still rejecting
        # anything more than about one cell away from the local mesh.
        #
        # Note the two scales are set differently: the slab the containment
        # test admits is ``tol`` times the face control-point separation,
        # which _mark_faces_inside_and_out fixes at an ABSOLUTE 1e-3 in model
        # units, while the radius here is a fraction of the LOCAL cell size.
        # They only cross over when the largest local cell reach falls below
        # about 5e-6 in model units — a whole domain a few microns across, at
        # which scale the containment test's own absolute floors have already
        # gone. Measured: a mesh 1e-4 across (reach 6.9e-6) and one 6371
        # across both reject nothing they should have kept.
        reach = getattr(self, "_local_cell_reach", None)
        if reach is not None and reach > 0.0:
            reach = self._LOCATOR_REACH_MARGIN * reach
            lost_points = lost_points[control_point_distance[lost_points] <= reach]
            if lost_points.shape[0] == 0:
                return cells

        # Size by the nav-DM cell count, which is what _centroid_index
        # was built from (includes ghost cells on manifold meshes).
        nav_centroids = getattr(self, "_nav_centroids", None)
        if nav_centroids is None:
            nav_centroids = self._centroids
        num_local_cells = nav_centroids.shape[0]
        num_testable_neighbours = min(num_local_cells, 50)

        centroid_distance, closest_centroids = self._centroid_index.query(
            coords[lost_points], k=num_testable_neighbours, sqr_dists=False
        )
        # The kd-tree drops the neighbour axis at k == 1 (a rank owning a
        # single cell); the walk indexes it either way.
        centroid_distance = centroid_distance.reshape(lost_points.shape[0], -1)
        closest_centroids = closest_centroids.reshape(lost_points.shape[0], -1)

        # This number is close to the point-point coordination value in 3D unstructured
        # grids (by inspection)

        # The working set shrinks: a point drops out as soon as a neighbour
        # claims it, or as soon as the neighbour distances (sorted, so
        # monotonic in i) pass the rejection radius. The nearest containing
        # centroid therefore wins, which also makes the answer independent of
        # whether some OTHER point in the same batch is findable — previously
        # a single unlocatable point kept every already-found point in the
        # test set for all 50 rounds, and a shared-face point could be
        # reassigned to a further cell in a later round.
        working = np.arange(lost_points.shape[0])
        for i in range(0, num_testable_neighbours):

            if reach is not None and reach > 0.0:
                working = working[centroid_distance[working, i] <= reach]
                if working.shape[0] == 0:
                    break

            candidate_cells = closest_centroids[working, i]
            inside = self._test_if_points_in_cells_internal(
                coords[lost_points[working]], candidate_cells,
                on_boundary=on_boundary, tol=tol,
            )
            cells[lost_points[working[inside]]] = candidate_cells[inside]

            working = working[~inside]
            if working.shape[0] == 0:
                break

        return cells

    def test_if_points_in_cells(self, points, cells, on_boundary=True, tol=0.0):
        """
        Determine if the given points lie in the suggested cells.
        Uses a mesh skeletonization array to determine whether the point is
        with the convex polygon / polyhedron defined by a cell.

        Exact if applied to a linear mesh, approximate otherwise.

        Parameters
        ----------
        points : array-like
            Coordinate array in any physical unit system (will be auto-converted)
        cells : array-like
            Cell indices to test
        on_boundary : bool, default True
            If True (the default), points exactly on a cell face count as
            inside the cell (natural for FE evaluation, where the basis at
            a shared face/vertex is consistent across adjacent cells). If
            False, points on the closure of a cell are reported as NOT in
            it (strict-inside semantics — useful when uniqueness matters).
        tol : float, default 0.0
            Face-relative tolerance forwarded to
            `_test_if_points_in_cells_internal`. When ``> 0`` takes
            precedence over ``on_boundary``: the test admits points
            within ``tol`` of the face relative to the control-point
            separation² — used by the parallel evaluation locator
            for on-face / near-face queries at the mesh-spacing scale.

        Returns
        -------
        numpy.ndarray
            Boolean array indicating if points are in cells
        """
        # Convert points to model units using the elegant protocol
        import underworld3 as uw

        model = uw.get_default_model()
        model_quantity = model.to_model_units(points)

        # Extract numerical values for internal mesh operations
        if hasattr(model_quantity, "_pint_qty"):
            model_points = model_quantity._pint_qty.magnitude
        else:
            model_points = model_quantity

        # Coerce cells to a 1-D numpy array — accept list/tuple input as the
        # docstring promises ("array-like") even though the internal helper
        # calls cells.reshape(-1) directly.
        cells = numpy.asarray(cells).reshape(-1)

        # Call internal implementation
        return self._test_if_points_in_cells_internal(
            model_points, cells, on_boundary=on_boundary, tol=tol,
        )

    def get_closest_local_cells(
        self,
        coords: numpy.ndarray,
        on_boundary: bool = True,
        tol: float = 0.0,
    ) -> numpy.ndarray:
        """
        This method uses a kd-tree algorithm to find the closest
        cells to the provided coords. For a regular mesh, this should
        be exactly the owning cell, but if the mesh is deformed, this
        is not guaranteed. Also compares the distance from the cell to the
        point - if this is larger than the "cell size" then returns -1

        Parameters:
        -----------
        coords:
            An array of the coordinates for which we wish to determine the
            closest cells. This should be a 2-dimensional array of
            shape (n_coords,dim) in any physical unit system (will be auto-converted).
        on_boundary : bool, default True
            If True (the default), queries exactly on a cell face are
            treated as inside that cell (natural for FE-evaluation hints —
            mesh vertices sit on cell faces by definition). If False,
            strict-inside semantics; boundary queries return -1.
        tol : float, default 0.0
            Face-relative tolerance forwarded to
            `_test_if_points_in_cells_internal`. When ``> 0`` takes
            precedence over ``on_boundary``: the test admits points
            within ``tol`` of the face relative to the control-point
            separation² — used by the parallel evaluation locator
            for on-face / near-face queries at the mesh-spacing scale.

        Returns:
        --------
        closest_cells:
            An array of indices representing the cells closest to the provided
            coordinates. This will be a 1-dimensional array of
            shape (n_coords).
        """
        # Convert coords to model units using the elegant protocol
        import underworld3 as uw

        model = uw.get_default_model()
        model_quantity = model.to_model_units(coords)

        # Extract numerical values for internal mesh operations
        if hasattr(model_quantity, "_pint_qty"):
            model_coords = model_quantity._pint_qty.magnitude
        else:
            model_coords = model_quantity

        # Call internal implementation
        return self._get_closest_local_cells_internal(
            model_coords, on_boundary=on_boundary, tol=tol,
        )

    # Face tolerance for the parallel evaluation locator (relative to the
    # control-point separation): a point within a thin slab outside a local
    # cell's face (about 1e-2 of the separation, an absolute 1e-5 in model
    # units) counts as in that cell. It admits points genuinely on a face or
    # edge, and rejects points well inside a different cell. It does NOT make
    # ownership unique: a point within the slab of a partition seam is claimed
    # by the ranks on both sides (measured on #1175: 30 to 2,690 points
    # per run claimed twice), and the rank that does not contain it evaluates
    # it in a cell that does not (up to 2.8e-4 off, 1e-5 typical).
    # global_evaluate therefore hands each point it holds without containing it
    # to a rank that contains it, after its migration (#1178,
    # _hand_points_to_containing_rank in function/_function.pyx); the face
    # tolerance decides only for points no rank contains.
    _EVAL_FACE_TOL = 1.0e-2
    # Containment to rounding, relative like _EVAL_FACE_TOL. A point some local
    # cell contains to this tolerance is evaluated in that cell (#1115).
    _EVAL_CONTAIN_TOL = 1.0e-10

    def _robust_owning_cells(self, coords: numpy.ndarray, for_evaluation=False) -> numpy.ndarray:
        """Per-point owning cell for parallel evaluation (coords in model units).

        This is the strict barycentric/cell-wall locator
        (:meth:`_get_closest_local_cells_internal`) with a *tight* face
        tolerance (``_EVAL_FACE_TOL``): it returns the containing cell for
        interior points and a valid sharing cell for genuinely-on-face points,
        and ``-1`` for points that lie inside a *different* cell or outside the
        local mesh. Crucially it does **not** fall back to a bounding-sphere
        "nearest cell" — that earlier fallback let a rank claim a point that
        another rank actually owns, so the eval-swarm migration stranded it on
        the wrong rank and ξ-clamp-evaluated it in an adjacent cell (the
        partition-seam hotspots). With the strict+tol locator the point is
        found only by its true owner, the migration delivers it there, and it
        evaluates exactly.

        Never calls PETSc ``DMLocatePoints`` (slow, raises out-of-domain), and
        is purely kd-tree / Euclidean — manifold-safe, no manifold branch.

        For a point several cells share, the cell returned is the containing
        one with the nearest centroid — see the tie-break note on
        :meth:`_get_closest_local_cells_internal` for what that changed and
        why it is visible only to discontinuous fields.

        Two passes (#1115). A point that a local cell contains to rounding
        (``_EVAL_CONTAIN_TOL``) gets that cell. Only a point no local cell
        contains is given the face tolerance. With the face tolerance alone, a
        point just inside one cell, within 1e-2 of a face it shares, could come
        back in the neighbour: the evaluator then clamped it onto the shared
        face, an error of about |grad f| times its distance from the face,
        even for a field the element represents exactly. The set of points a
        rank claims is unchanged; only which of its cells evaluates them.
        """
        coords = numpy.asarray(coords)
        if coords.shape[0] == 0:
            return numpy.array([], dtype=numpy.int64)
        locator = self._simplex_locator()
        beyond_reach = None
        if locator is not None:
            cells, beyond_reach, exit_cell = self._walk_to_owning_cells(locator, coords)
            if for_evaluation and uw.mpi.size == 1:
                # Evaluation in serial only: a point the walk could not place in
                # a local cell is given the face tolerance against the cell it
                # left the mesh through, not the 50-centroid search, which costs
                # a point outside the domain 51 containment tests. In serial the
                # local boundary is the domain boundary, and the two agree on
                # every point measured (1.02e6, including points 1e-6 and 1e-8
                # off boundary vertices). In parallel a point within the
                # tolerance of a partition seam can be met by another cell than
                # the exit cell, so there the full pass below decides, as for
                # claims. The rank count is the same on every rank: no
                # collective depends on this branch.
                lost = numpy.flatnonzero((cells < 0) & (exit_cell >= 0))
                if lost.shape[0] > 0:
                    near = self._test_if_points_in_cells_internal(
                        coords[lost], exit_cell[lost], tol=self._EVAL_FACE_TOL)
                    cells[lost[near]] = exit_cell[lost[near]]
                return cells
        else:
            cells = numpy.asarray(
                self._get_closest_local_cells_internal(coords, tol=self._EVAL_CONTAIN_TOL),
                dtype=numpy.int64,
            )
        # A point no local cell contains keeps today's claim: the face
        # tolerance below decides whether this rank answers for it. The set of
        # points a rank claims is unchanged; only which cell holds a contained
        # point is decided exactly (the locator rework, #1175).
        # A point beyond every local cell's reach is not handed to the face
        # tolerance either: that pass rejects it by the same reach test, after
        # a kd-tree query and a containment test it does not need.
        if beyond_reach is None:
            lost = numpy.flatnonzero(cells < 0)
        else:
            # The face tolerance can only claim a point within its slab of a
            # local face, which is within that face's size of its control
            # point. A lost point farther than twice the local cell reach from
            # every local boundary face control point is not handed to it.
            # Rank-local on purpose: this runs only where points are lost, so
            # nothing here may be collective (get_max_radius is).
            candidate = (cells < 0) & ~beyond_reach
            tree = getattr(self, "boundary_face_control_points_kdtree", None)
            reach = getattr(self, "_local_cell_reach", None)
            if tree is not None and reach and candidate.any():
                which = numpy.flatnonzero(candidate)
                dist2, _ = tree.query(coords[which], k=1, sqr_dists=True)
                far = numpy.asarray(dist2).ravel() >= (2.0 * reach) ** 2
                candidate[which[far]] = False
            lost = numpy.flatnonzero(candidate)
        if lost.shape[0] > 0:
            cells[lost] = numpy.asarray(
                self._get_closest_local_cells_internal(coords[lost], tol=self._EVAL_FACE_TOL),
                dtype=numpy.int64,
            )
        return cells

    def _contained_in_local_cells(self, coords):
        """Whether a local cell contains each point (coords in model units),
        with no face tolerance: the exact walk on a simplex mesh
        (:meth:`_walk_to_owning_cells`), containment to rounding
        (``_EVAL_CONTAIN_TOL``) on other meshes. Rank-local."""
        coords = numpy.asarray(coords)
        cStart, cEnd = self.dm.getHeightStratum(0)
        if coords.shape[0] == 0 or cEnd == cStart:
            return numpy.zeros(coords.shape[0], dtype=bool)
        locator = self._simplex_locator()
        if locator is not None:
            cells, _, _ = self._walk_to_owning_cells(locator, coords)
        else:
            cells = self._get_closest_local_cells_internal(coords, tol=self._EVAL_CONTAIN_TOL)
        return numpy.asarray(cells) >= 0

    def _simplex_cell_vertices(self):
        """Per-cell vertex coordinates for the simplex locator, in each cell's
        own chart (see :meth:`_localized_cell_vertices`).

        A straight-sided simplex mesh has one chart per vertex, except at a
        periodic seam: a vertex identified across the seam has the raw position
        ``x = 0`` in every cell but the seam cell, which puts it at ``x = L``.
        Only a per-cell table describes the seam cell correctly, so the locator
        is fed this table instead of a per-vertex array. Returns the raw table
        unchanged on a mesh without a seam, and ``None`` on a rank holding no
        cells.
        """
        from underworld3.utilities._plex_topology import closure_points

        cStart, cEnd = self.dm.getHeightStratum(0)
        if cEnd <= cStart:
            return None
        cells = numpy.arange(cStart, cEnd, dtype=numpy.int64)
        verts = closure_points(self.dm, cells, 0)
        if verts.shape[1] != self.dm.getDimension() + 1 or (verts < 0).any():
            raise ValueError("SimplexLocator: the cells are not all simplices")
        raw = self._nav_coords[
            self._coord_rows_for_points(self.dm, verts.ravel())].reshape(
                verts.shape[0], verts.shape[1], self.cdim)
        return self._localized_cell_vertices(self.dm, cells, raw)

    def _simplex_locator(self):
        """The exact barycentric locator for this mesh's local cells, or None
        where it does not apply (quadrilaterals, hexahedra, curved cells,
        2-manifolds: they keep the cell-wall test). Rebuilt with the kd-tree,
        i.e. whenever the coordinates change.

        The locator is fed each cell's own chart (``_simplex_cell_vertices``),
        so on a periodic mesh its seam cells have the unwrapped geometry and the
        strip past the last raw vertex is contained. On a non-periodic mesh the
        helper returns the raw table, so the tables are the arrays they always
        were.
        """
        self._build_kd_tree_index()
        # Keyed on the OBJECTS themselves, held by reference: the kd-tree
        # identity, the chart state and the DM identity. An id() integer would
        # not do — the old tree can be freed when the coordinates move and a
        # new one allocated at the same address, so id() repeats and the cache
        # would answer from the previous geometry (the old-frame sampler and a
        # mesh mover both hit this, #1347 CI). Holding the references also
        # keeps the compared objects alive, which is what made the original
        # `is` comparison sound. _refresh_periodic_chart runs before every
        # kd-tree rebuild, but keying the chart too means a chart refresh that
        # somehow outlived its kd-tree cannot leave a locator answering from
        # the old geometry.
        chart_key = (
            bool(getattr(self, "_periodic_chart", False)),
            tuple(getattr(self, "_periodic_lengths", ())),
        )
        cached = getattr(self, "_simplex_locator_cache", None)
        if (cached is not None and cached[0][0] is self._index
                and cached[0][1] is self.dm and cached[0][2] == chart_key):
            return cached[1]
        locator = None
        # Decided from mesh-wide facts only (isSimplex is agreed over ranks at
        # construction), so every rank, an empty one included, takes the same
        # path: a rank with no cells gets a locator that locates nothing.
        if (self._nav_dm is None and self.dm.getDimension() == self.cdim
                and self.degree == 1 and self.isSimplex):
            from underworld3.discretisation._simplex_locator import SimplexLocator
            try:
                locator = SimplexLocator(
                    self.dm, None,
                    cell_vertex_coords=self._simplex_cell_vertices())
            except ValueError:
                # not simplices, or not straight-sided: the cell-wall test
                locator = None
        self._simplex_locator_cache = ((self._index, self.dm, chart_key), locator)
        return locator

    def _walk_to_owning_cells(self, locator, coords):
        """Containing cell per point by the face-crossing walk, from the cell of
        the nearest control point; a point still lost is walked again from its
        few nearest centroids (a non-convex local mesh can wall it off). -1 where
        no local cell contains the point. A point several cells contain gets the
        lowest-numbered cell in the star of the entity it lies on. Also returns
        which points are beyond every local cell's reach (not walked)."""
        if locator.n_cells == 0:
            return (numpy.full(coords.shape[0], -1, dtype=numpy.int64),
                    numpy.ones(coords.shape[0], dtype=bool),
                    numpy.full(coords.shape[0], -1, dtype=numpy.int64))
        distance, nearest = self._index.query(coords, k=1, sqr_dists=False)
        distance = numpy.asarray(distance).reshape(-1)
        start = numpy.asarray(self._indexMap[numpy.asarray(nearest).reshape(-1)],
                              dtype=numpy.int64) - locator.cStart
        cells = numpy.full(coords.shape[0], -1, dtype=numpy.int64)
        # A point farther from every control point than any local cell reaches
        # is in no local cell: it is not walked (the same rejection as the
        # cell-wall path's, _LOCATOR_REACH_MARGIN).
        reach = getattr(self, "_local_cell_reach", None)
        near = (numpy.ones(coords.shape[0], dtype=bool) if not reach
                else distance <= self._LOCATOR_REACH_MARGIN * reach)
        exit_cell = numpy.full(coords.shape[0], -1, dtype=numpy.int64)
        cells[near], exit_cell[near] = locator.locate(coords[near], start[near], return_exit=True)
        lost = numpy.flatnonzero((cells < 0) & near)
        if lost.shape[0] > 0:
            k = min(4, locator.n_cells)
            _, cc = self._centroid_index.query(coords[lost], k=k, sqr_dists=False)
            cc = numpy.asarray(cc, dtype=numpy.int64).reshape(lost.shape[0], -1)
            cells[lost] = locator.locate(coords[lost], cc[:, 0],
                                         restarts=[cc[:, j] for j in range(1, cc.shape[1])])
            # The walk and its restarts can still miss a contained point (on a
            # strongly sheared mesh a partition seam or the wall can wall it off:
            # #1183). The exact fallback tests every cell whose bounding box
            # holds the point, so a point some local cell contains is found.
            still = lost[cells[lost] < 0]
            if still.shape[0] > 0:
                cells[still] = locator.cells_containing(coords[still])
        found = cells >= 0
        cells[found] += locator.cStart
        exit_cell[cells >= 0] = -1
        has_exit = exit_cell >= 0
        exit_cell[has_exit] += locator.cStart
        return cells, ~near, exit_cell

    def _audit_cell_face_geometry(self):
        """Measure the two quantities that bound the cell-wall estimator's
        authority on quad/hex meshes: worst face non-planarity (sagitta) and
        worst outward half-space violation by a cell's own vertices, both
        relative to the face diameter.

        The in-cell test (:meth:`_test_if_points_in_cells_internal`) is a
        half-space intersection over the face planes the control points
        define. It is exact when every face is planar and every cell is
        convex; a warped face confines misclassification to a slab of
        thickness ~sagitta at that face (and the misassigned cell is the
        face-adjacent neighbour, where continuous FE interpolants agree).
        The violation term catches non-convex / tangled cells, whose
        half-space intersection no longer represents the cell at all.

        Returns ``(max_sagitta_rel, max_violation_rel)`` over local cells;
        ``(0.0, 0.0)`` on an empty local mesh.
        """
        nav_dm = self._nav_dm if self._nav_dm is not None else self.dm
        nav_coords = self._nav_coords

        cStart, cEnd = nav_dm.getHeightStratum(0)
        if cEnd == cStart:
            return 0.0, 0.0
        cell_num_faces = self.element.entities[1]
        cell_num_points = self.element.entities[self.dim]
        face_num_points = self.element.face_entities[self.dim]

        max_sag = 0.0
        max_viol = 0.0
        for cell_id in range(cStart, cEnd):
            cell_faces = nav_dm.getCone(cell_id)
            cpoints = nav_dm.getTransitiveClosure(cell_id)[0][-cell_num_points:]
            cell_point_coords = nav_coords[self._coord_rows_for_points(nav_dm, cpoints)]
            cell_centroid = cell_point_coords.mean(axis=0)
            for face in range(cell_num_faces):
                fpoints = nav_dm.getTransitiveClosure(cell_faces[face])[0][-face_num_points:]
                point_coords = nav_coords[self._coord_rows_for_points(nav_dm, fpoints)]
                face_centroid = point_coords.mean(axis=0)
                normal = self._facet_outward_unit_normal(
                    point_coords, face_centroid, cell_centroid,
                    cell_point_coords=cell_point_coords,
                )
                diam = float(numpy.linalg.norm(
                    point_coords.max(axis=0) - point_coords.min(axis=0)))
                if diam == 0.0:
                    continue
                sag = float(numpy.abs((point_coords - face_centroid) @ normal).max())
                viol = float(((cell_point_coords - face_centroid) @ normal).max())
                max_sag = max(max_sag, sag / diam)
                max_viol = max(max_viol, viol / diam)
        return max_sag, max_viol

    # Capability thresholds. EXACT demands machine-planar faces and convex
    # cells; CONTINUOUS admits face warp up to 5% of the face diameter (the
    # cubed sphere measures ~1e-2 on its spherical faces; a smoothly deformed
    # hex box ~1e-2). Beyond that the estimator's error bound is no longer
    # small against per-cell field variation and it loses authority entirely.
    _LOCATION_EXACT_TOL = 1.0e-9
    _LOCATION_CONTINUOUS_TOL = 5.0e-2

    def _location_capability(self) -> str:
        """Measured point-location capability of this mesh's cell-wall
        estimator: ``"exact"``, ``"continuous"``, or ``"none"``.

        * ``"exact"`` — the estimator is authoritative for every field type:
          simplex meshes, manifold meshes (dim != cdim, where PETSc's own
          in-cell test is the unreliable party), and any quad/hex mesh whose
          measured face sagitta and convexity violation are at machine level
          (rectilinear boxes, affine images, and *all valid 2-D quad meshes* —
          straight edges are always planar and convexity is equivalent to an
          untangled mesh).
        * ``"continuous"`` — authoritative for continuous fields only: warped
          hexes within the sagitta tolerance (cubed-sphere class). A point in
          the misclassification slab lands in the face-adjacent neighbour,
          where continuous FE interpolants agree to O(sagitta x gradient) —
          but a field with a face-aligned jump would see O(jump) errors, so
          discontinuous evaluation must not trust the estimator here.
        * ``"none"`` — badly warped or non-convex cells: the estimator carries
          no authority and dropped points take the RBF fallback.

        The audit is computed per rank over local cells and cached against
        ``(_mesh_version, _topology_version)`` — ``deform()`` and adaptation
        both bump these. It is deliberately NOT reduced across ranks: the
        evaluator runs on COMM_SELF, so a (pathological) capability split at
        a threshold is rank-local and safe, while a collective reduction here
        could deadlock (petsc_interpolate is reached only by ranks holding
        points).
        """
        key = (self._mesh_version, self._topology_version)
        cached = getattr(self, "_location_capability_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        if bool(self.isSimplex) or (self.dim != self.cdim):
            cap = "exact"
        else:
            sag_rel, viol_rel = self._audit_cell_face_geometry()
            worst = max(sag_rel, viol_rel)
            if worst < self._LOCATION_EXACT_TOL:
                cap = "exact"
            elif worst < self._LOCATION_CONTINUOUS_TOL:
                cap = "continuous"
            else:
                cap = "none"
        self._location_capability_cache = (key, cap)
        return cap

    def _hint_is_authoritative(self, all_fields_continuous: bool = True) -> bool:
        """Whether the cell-wall hint may bypass ``DMLocatePoints`` for an
        evaluation involving the given field continuity. See
        :meth:`_location_capability` for the regimes; ``"continuous"``
        capability is only authoritative when every interpolated variable is
        continuous.
        """
        cap = self._location_capability()
        return cap == "exact" or (cap == "continuous" and bool(all_fields_continuous))

    def _eval_use_robust_location(self) -> bool:
        """Single switch for the parallel evaluation cell-location strategy.

        Returns True when ``uw.function`` evaluation should locate cells with
        the bulletproof barycentric hint (:meth:`_robust_owning_cells`) and the
        ``DMLocatePoints`` bypass (``petsc_tools.c``), rather than PETSc's
        ``DMLocatePoints``. This is the *one place* the parallel policy lives;
        the evaluate_nd classifier, the petsc_interpolate hint, and the
        DMInterpolation wrapper all defer to it so the three stay consistent.

        Two conditions, both required:

        * **parallel only** (``uw.mpi.size > 1``) — in serial the on-face/edge
          node points go to RBF-at-node (exact) and PETSc/the cell-wall test
          are reliable with a single domain, so serial keeps the validated path
          bit-for-bit. The parallel-only failure is the rank-local RBF / wrong-
          region value at partition-seam node points.
        * **the estimator carries geometric authority** — measured capability
          ``"exact"`` or ``"continuous"`` (:meth:`_location_capability`). For
          in/out *classification* the continuous regime is sufficient: the
          only ambiguity is within the sagitta slab of the domain boundary,
          which is exactly the tolerance the classifier already accepts.
          Capability ``"none"`` (badly warped / non-convex quad meshes) keeps
          PETSc's DMLocatePoints search.
        """
        return (uw.mpi.size > 1) and (self._location_capability() != "none")

    def _get_cell_radii(self):
        """Each cell's characteristic length, and the cell centroids.

        The length is PETSc's ``volume**(1/dim)`` from
        ``DMPlexComputeGeometryFVM``. A cell's volume is a property of that
        cell, so this cannot depend on how the mesh was partitioned — which is
        the point.

        It replaces a kd-tree of THIS RANK's centroids queried with each cell's
        vertices. Near a partition boundary the true nearest centroid can belong
        to a cell owned by another rank and be absent from the tree, so the
        answer moved with the rank count: per-cell by 3.3e-03 at np=2 and
        4.1e-03 at np=4, `get_max_radius()` by 4.9% at np=8, `get_mean_radius()`
        at every rank count, and `mesh.cell_size()` with them -- which scales
        the Nitsche penalty under the DEFAULT ``local_h=True`` (#569, #687,
        #694).

        The FVM routine had been abandoned with a note that it "does not
        compute all cells". That does not reproduce: measured on 2-D simplex,
        2-D quad, 3-D tetrahedra, 3-D hexahedra and a deformed mesh, it returns
        one finite positive value per local cell and is bit-identical across
        rank counts in every case. (The note also named ``DMPlexGetMinRadius``,
        which is a different call and is not used here.)
        """
        from underworld3.cython import petsc_discretisation

        radii, _fvm_centroids = petsc_discretisation.petsc_fvm_get_local_cell_sizes(self)

        # The FVM centroids are discarded: `_get_coords_for_basis(0, False)` is
        # the degree-0 coordinate array the rest of the mesh indexes by cell,
        # and mixing the two orderings would misalign every per-cell lookup.
        centroids = self._get_coords_for_basis(0, False)

        return radii, centroids

    # ==========

    # Deprecated in favour of _get_cell_radii (above)
    def _get_mesh_centroids(self):
        """
        Obtain and cache the (local) mesh centroids using underworld swarm technology.
        This routine is called when the mesh is built / rebuilt

        The global cell number corresponding to a centroid is (supposed to be)
        self.dm.getCellNumbering().array.min() + index

        """

        # (
        #     sizes,
        #     centroids,
        # ) = petsc_discretisation.petsc_fvm_get_local_cell_sizes(self)

        centroids = self._get_coords_for_basis(0, False)

        return centroids

    def _get_domain_centroids(self):

        import numpy as np
        from underworld3.utilities import gather_data

        # A rank owning zero cells has no centroid; mean() of the empty
        # array is NaN. gather_data no longer strips NaN rows (issue #405
        # made that opt-in), but a NaN row would still poison the kd-tree
        # this table feeds, and _route_by_nearest_centroid would mis-route
        # particles (issue #399 review). A huge FINITE sentinel keeps the
        # row (row == rank) while a nearest-centroid search can never
        # select it, so starved ranks correctly receive no particles.
        # (Finite, not inf: infinities poison the kd-tree's bounding boxes.)
        if self._centroids.shape[0] > 0:
            domain_centroid = self._centroids.mean(axis=0)
        else:
            domain_centroid = np.full(self.cdim, 1.0e30)
        all_centroids = gather_data(domain_centroid, bcast=True).reshape(-1, self.cdim)
        return all_centroids

    def _get_domain_kdtree(self):
        import underworld3 as uw
        if (
            not hasattr(self, "_domain_kdtree")
            or self._domain_kdtree is None
            or getattr(self, "_domain_kdtree_geometry_version", -1) != self._geometry_version
        ):
            centroids = self._get_domain_centroids()
            self._domain_kdtree = uw.kdtree.KDTree(centroids)
            self._domain_kdtree_geometry_version = self._geometry_version
        return self._domain_kdtree

    @uw.collective_operation
    def _get_domain_boxes(self):
        """Every rank's vertex bounding box, padded: ``(lo, hi)``, each
        ``(size, cdim)``, the same on every rank. A point a rank's domain holds
        is inside its unpadded box; the pad covers a point just outside the
        mesh that the locator still gives a cell. That slab has a relative part
        (the face tolerance, ``_EVAL_FACE_TOL``, of a cell) and an absolute
        one, from the locator's 1e-3 control-point offset: about 1e-5 model
        units outside a wall, 3e-5 at a corner. So the pad is the larger of
        four face tolerances of the largest cell radius and an absolute floor
        of ten face tolerances of that offset (1e-4); without the floor, on
        cells finer than about 7.5e-4 a point some rank claims fell outside
        every box and a migrate that deletes lost points deleted it. A point
        outside all of them is in no rank's domain. A rank with no cells has
        an empty box (``lo = +inf``). Collective: one small allgather."""
        import underworld3 as uw

        # read-only: releasing a writable view moves the coordinate vector's state,
        # which caches and the exact-clamp flag key on, with no value changed
        coords = numpy.asarray(self.dm.getCoordinatesLocal().array_r).reshape(-1, self.cdim)
        if coords.size:
            lo, hi = coords.min(axis=0), coords.max(axis=0)
        else:
            lo, hi = numpy.full(self.cdim, numpy.inf), numpy.full(self.cdim, -numpy.inf)
        pad = max(4.0 * self._EVAL_FACE_TOL * self.get_max_radius(),
                  10.0 * self._EVAL_FACE_TOL * 1.0e-3)
        boxes = uw.mpi.comm.allgather((lo - pad, hi + pad))
        return (numpy.array([b[0] for b in boxes]), numpy.array([b[1] for b in boxes]))

    def get_min_radius_old(self) -> float:
        """
        This method returns the global minimum distance from any cell centroid to a face.
        It wraps to the PETSc `DMPlexGetMinRadius` routine. The petsc4py equivalent always
        returns zero.
        """

        ## Note: The petsc4py version of DMPlexComputeGeometryFVM does not compute all cells and
        ## does not obtain the minimum radius for the mesh.

        from underworld3.cython.petsc_discretisation import petsc_fvm_get_min_radius

        if (not hasattr(self, "_min_radius")) or (self._min_radius == None):
            self._min_radius = petsc_fvm_get_min_radius(self)

        return self._min_radius

    @uw.collective_operation
    def get_min_radius(self) -> float:
        """
        Global minimum of the characteristic cell length scale — the smallest
        cell anywhere in the mesh, not just on this rank. Parallel-safe via
        MPI allreduce of the local minimum.

        A rank owning zero cells contributes the identity element of the
        reduction (:math:`+\\infty`) and therefore returns the same global
        value as its populated peers. Taking ``min()`` of that rank's empty
        ``_radii`` array instead would raise on the starved rank alone, while
        its peers waited in the reduction — the rank-asymmetric raise that
        deadlocks the job (issue #405).
        """

        ## Note: The petsc4py version of DMPlexComputeGeometryFVM does not compute all cells and
        ## does not obtain the minimum radius for the mesh.

        import numpy as np
        from mpi4py import MPI

        radii = np.asarray(self._cell_radii).reshape(-1)
        local_min = float(radii.min()) if radii.size else float("inf")
        if uw.mpi.size > 1:
            local_min = uw.mpi.comm.allreduce(local_min, op=MPI.MIN)
        return local_min

    @uw.collective_operation
    def get_max_radius(self) -> float:
        """
        Global maximum of the characteristic cell length scale — the largest
        cell anywhere in the mesh. Parallel-safe via MPI allreduce of the
        local maximum; a rank owning zero cells contributes the identity
        element (:math:`-\\infty`) and still returns the global value.
        See :meth:`get_min_radius` for why the guard matters.
        """

        ## Note: The petsc4py version of DMPlexComputeGeometryFVM does not compute all cells and
        ## does not obtain the minimum radius for the mesh.

        import numpy as np
        from mpi4py import MPI

        radii = np.asarray(self._cell_radii).reshape(-1)
        local_max = float(radii.max()) if radii.size else float("-inf")
        if uw.mpi.size > 1:
            local_max = uw.mpi.comm.allreduce(local_max, op=MPI.MAX)
        return local_max

    @uw.collective_operation
    def get_mean_radius(self) -> float:
        """
        Global mean of the characteristic cell length scale
        (``volume^(1/dim)``, i.e. the equivalent radius derived from each
        cell's volume — the same quantity averaged by ``get_min_radius``
        and ``get_max_radius`` to obtain global min/max). Parallel-safe
        via MPI allreduce of the local sum and count.

        Together with :meth:`get_min_radius` / :meth:`get_max_radius`
        this is the canonical "mesh length" API. Use this anywhere you
        need a representative h0 (smoothing-length defaults, diffusion-
        stability heuristics, problem-scale normalisation) rather than
        reducing a per-rank array by hand, which gives different answers on
        different MPI ranks and leaks downstream (e.g. into JIT C source via
        per-rank pointwise-function inputs).

        The value is the same at every RANK COUNT as well as on every rank:
        ``self._cell_radii`` is PETSc's ``volume**(1/dim)``, a property of each
        cell rather than of the partition. That was not true while these
        reduced over a kd-tree of this rank's centroids -- an allreduce made
        the answer agree across ranks without making it agree across rank
        counts, and ``get_max_radius()`` moved 4.9% at np=8 (#694).
        """

        import numpy as np
        from mpi4py import MPI

        radii = np.asarray(self._cell_radii)
        local_sum = float(radii.sum())
        local_n = int(radii.size)
        if uw.mpi.size > 1:
            local_sum = uw.mpi.comm.allreduce(local_sum, op=MPI.SUM)
            local_n = uw.mpi.comm.allreduce(local_n, op=MPI.SUM)
        return local_sum / max(local_n, 1)

    # This should be deprecated in favour of using integrals
    def stats(self, uw_function, uw_meshVariable, basis=None):
        """
        Returns various norms on the mesh for the provided function.
          - size
          - mean
          - min
          - max
          - sum
          - L2 norm
          - rms

          NOTE: this currently assumes scalar variables !
        """

        #       This uses a private work MeshVariable and the various norms defined there but
        #       could either be simplified to just use petsc vectors, or extended to
        #       compute integrals over the elements which is in line with uw1 and uw2

        if basis is None:
            basis = self.N

        from petsc4py.PETSc import NormType

        tmp = uw_meshVariable
        tmp.data[...] = uw.function.evaluate(uw_function, tmp.coords, basis).reshape(-1, 1)

        vsize = tmp._gvec.getSize()
        vmean = tmp.mean()
        vmax = tmp.max()[1]
        vmin = tmp.min()[1]
        vsum = tmp.sum()
        vnorm2 = tmp.norm(NormType.NORM_2)
        vrms = vnorm2 / numpy.sqrt(vsize)

        return vsize, vmean, vmin, vmax, vsum, vnorm2, vrms

    # TODO(BUG): MeshVariable is not imported in this module, so this method raises
    # NameError when called.
    def meshVariable_mask_from_label(self, label_name, label_value):
        """Extract single label value and make a point mask - note: this produces a mask on the mesh points and
        assumes a 1st order mesh. Cell labels are not respected in this function."""

        from underworld3.discretisation import MeshVariable

        meshVar = MeshVariable(
            f"Mask_{label_name}_{label_value}",
            self,
            vtype=uw.VarType.SCALAR,
            degree=1,
            continuous=True,
            varsymbol=rf"\cal{{M}}^{{[{label_name:.4}]}}",
        )

        point_indices = petsc_dm_find_labeled_points_local(
            self.dm,
            label_name,
            label_value,
            sectionIndex=False,
        )

        meshVar.data[...] = 0.0
        if point_indices is not None:
            meshVar.data[point_indices] = 1.0

        return meshVar

    def register_swarm(self, swarm):
        """Register swarm as dependent on this mesh for coordinate change notifications"""
        self._registered_swarms.add(swarm)

    def unregister_swarm(self, swarm):
        """Unregister swarm (called during swarm cleanup)"""
        # WeakSet handles weak references internally, just remove the swarm directly
        self._registered_swarms.discard(swarm)

    def register_surface(self, surface):
        """Register surface as dependent on this mesh for adaptation notifications."""
        self._registered_surfaces.add(surface)

    def unregister_surface(self, surface):
        """Unregister surface (called during surface cleanup)."""
        self._registered_surfaces.discard(surface)

    def _increment_mesh_version(self):
        """
        Manually increment mesh version to notify swarms of coordinate changes.
        This is called automatically when mesh.points is modified, but can be
        called manually if coordinates are changed through other means.
        """
        with self._mesh_update_lock:
            self._mesh_version += 1
            print(f"Mesh version manually incremented to {self._mesh_version}")

    def OT_adapt(self, *args, **kwargs):
        """RETIRED (2026-07). The optimal-transport reset adapt was
        superseded by the variational MMPDE mover; calling this raises
        RuntimeError.

        Use ``uw.meshing.follow_metric(mesh, field, refinement=...)`` (the
        two-knob gradient-following adapter) or
        ``uw.meshing.smooth_mesh_interior(mesh, metric=..., method="mmpde")``
        for fixed-topology node redistribution; use :meth:`adapt` when more
        resolution than a fixed node budget can provide is needed.
        """
        raise RuntimeError(
            "mesh.OT_adapt was retired (2026-07): the OT reset adapt was "
            "superseded by the variational MMPDE mover. Use "
            "uw.meshing.follow_metric(mesh, field, refinement=...) or "
            "uw.meshing.smooth_mesh_interior(mesh, metric=..., "
            "method='mmpde'); for a topology change use mesh.adapt(...).")

    @timing.routine_timer_decorator
    def _wrap_coarse_level(self, dm):
        """Wrap a (static) coarse-hierarchy DM as a UW Mesh carrying this mesh's
        boundary labels — a coarse level for the custom-P geometric-MG hierarchy.

        The wrap keeps the partition the level has: it nests under the finer
        level. A level whose cells all sit on one rank reads as not distributed
        (``DMPlexIsDistributed``), and the constructor would distribute it
        afresh, so that the add-on levels are no longer co-partitioned
        (#1307)."""
        return Mesh(
            dm.clone(),
            simplex=self.dm.isSimplex(),
            coordinate_system_type=self.CoordinateSystem.coordinate_type,
            qdegree=self.qdegree,
            boundaries=self.boundaries,
            verbose=False,
            _preserve_partition=True,
        )

    def _cached_finest_wrap_is_stale(self, wrap):
        """Whether the cached wrap of the finest level predates a move. Collective."""
        stale = not numpy.array_equal(
            wrap.dm.getCoordinatesLocal().array,
            self.dm_hierarchy[-1].getCoordinatesLocal().array)
        if uw.mpi.size > 1:
            from mpi4py import MPI
            stale = uw.mpi.comm.allreduce(stale, op=MPI.LOR)
        return stale

    def _coarse_level_meshes(self):
        """The static coarse-mesh tail (one Mesh per base hierarchy level,
        coarsest..base-finest), built once and cached: the base hierarchy is
        static across adapts. Their coordinates move with this mesh's
        (:meth:`_move_coarse_levels_with_the_finest`), their cells never change.

        Each wrap is tagged with its ``(hierarchy token, level)`` slot — and so
        is this mesh itself, whose ``dm`` is the finest hierarchy level. Two
        levels whose slots are consecutive under the same token are a native
        ``refine()`` pair, which is what lets ``custom_mg`` give that pair the
        EXACT nested prolongation instead of a point-located one (#425/#629).
        The token is a plain sentinel object: identity ties the family together
        without a reference cycle back to this mesh."""
        self._move_coarse_levels_with_the_finest()
        cached = getattr(self, "_coarse_level_meshes_cache", None)
        if cached is not None and self._cached_finest_wrap_is_stale(cached[-1]):
            # A move since the cache was built gave dm_hierarchy[-1] new
            # coordinates (#1037). Re-wrap it in the same slot, so an adapt's
            # multigrid tail starts from the geometry the child is refined from.
            fresh = self._wrap_coarse_level(self.dm_hierarchy[-1])
            fresh._refine_slot = cached[-1]._refine_slot
            fresh._mg_static = True
            cached[-1] = fresh
        if cached is None:
            cached = [self._wrap_coarse_level(d) for d in self.dm_hierarchy]
            token = object()
            for k, w in enumerate(cached):
                w._refine_slot = (token, k)
                # the static background: never cut by a fault (add-on principle)
                w._mg_static = True
            self._refine_slot = (token, len(cached) - 1)
            self._coarse_level_meshes_cache = cached
            self._stamp_coarse_wraps_as_built(cached[:-1])
        return cached

    @property
    def multigrid_levels(self):
        """The levels of this mesh's multigrid hierarchy, coarsest first, with
        this mesh itself last.

        When this mesh owns a coarse tail, as an ``adapt()`` child does (the
        levels of the mesh it was made from, which its solvers pick up without a
        ``set_custom_fmg`` call), the levels are that tail followed by this mesh.
        Otherwise they are the mesh's own hierarchy: ``n + 1`` levels for
        ``refinement=n`` or ``coarsening=n`` (which needs a PETSc built with
        mmg), and the mesh alone when it was built with neither.

        The coarse levels of a refinement hierarchy are meshes in their own
        right, carrying this mesh's boundary labels; those of a coarsening
        hierarchy do not carry them. They are built on the first access, which
        is collective (every rank must make it), and reused: every access
        returns the same objects, and they are not rebuilt when this mesh is
        later deformed or remeshed.

        A solver on this mesh takes every level but the last, its own mesh being
        the finest level. A solver on a mesh placed on this one takes them all,
        followed by any intermediate levels of its own.

        Returns
        -------
        tuple of Mesh
            The levels, coarsest first; the last entry is this mesh.

        Examples
        --------
        >>> base = uw.meshing.UnstructuredSimplexBox(cellSize=1 / 8, refinement=2)
        >>> len(base.multigrid_levels)          # cell sizes 1/8, 1/16, 1/32
        3
        >>> poisson = uw.systems.Poisson(base)
        >>> poisson.set_custom_fmg(base.multigrid_levels[:-1])

        A fault ribbon placed in a 3-D base, with its unsplit intermediate level:

        >>> from underworld3.utilities.place_surface import place_fault_ribbon
        >>> base = uw.meshing.UnstructuredSimplexBox(
        ...     minCoords=(0, 0, 0), maxCoords=(1, 1, 1), cellSize=1 / 4, refinement=1)
        >>> mesh, mid, info = place_fault_ribbon(base, sheet_grid, width=0.06)
        >>> stokes = uw.systems.Stokes(mesh)
        >>> stokes.set_custom_fmg(base.multigrid_levels + (mid,), field_id=0)
        """
        own_tail = getattr(self, "_custom_mg_coarse_meshes", None)
        if own_tail is not None:
            return tuple(own_tail) + (self,)
        # a single-level mesh is its own hierarchy: wrapping it would build a
        # duplicate mesh and re-tag one that may already be a level of another
        # hierarchy, which loses that pair its exact nested transfer
        if len(self.dm_hierarchy) < 2:
            return (self,)
        return tuple(self._coarse_level_meshes()[:-1]) + (self,)

    def redistribute_nodes(self, metric, *, verbose=False, **kwargs):
        r"""Move this mesh's nodes so cell sizes follow ``metric``, with
        the topology fixed.

        Node **redistribution** concentrates the existing node budget
        where the metric demands resolution: vertex count, vertex ids,
        DOF layout and the parallel partition are all preserved — only
        coordinates move. Mesh variables (and solver / transport
        history) are transferred onto the moved nodes automatically.
        Contrast :meth:`adapt`, which *refines* (returns a child mesh
        with more cells), and :meth:`remesh`, which regenerates the
        mesh in place.

        This method is how each mesh type controls whether (and how) it
        can be modified: the base implementation supports **2D
        (triangle) and 3D (tetrahedral) simplex meshes**, where it
        drives the Huang–Kamenski variational MMPDE mover (non-folding
        by construction, parallel-safe; scalar metric → isotropic
        equidistribution, tensor metric → anisotropic clustering and
        alignment). Quadrilateral / hexahedral meshes and constrained
        manifolds raise ``NotImplementedError`` — no mover is
        implemented for them yet.

        Parameters
        ----------
        metric : sympy expression, MeshVariable, or sympy Matrix
            Target density :math:`\rho(x)` (scalar, larger ⇒ finer
            cells) or a full :math:`d \times d` SPD metric tensor
            (anisotropic: small across a feature, base along it).
        verbose : bool, default False
            Print mover progress.
        **kwargs
            Forwarded to
            :func:`underworld3.meshing.smooth_mesh_interior` — e.g.
            ``pinned_labels``, ``slip_surfaces``, ``skip_threshold``,
            ``method_kwargs`` (the mover tunables).

        Examples
        --------
        >>> x, y = mesh.CoordinateSystem.X
        >>> rho = 1 + 8 * sympy.exp(-(((x - 0.5)**2 + (y - 0.5)**2) / 0.05))
        >>> mesh.redistribute_nodes(rho)

        See Also
        --------
        underworld3.meshing.node_redistribution : The free-function
            spelling of this operation.
        underworld3.meshing.follow_metric : Two-knob adapter that
            builds the metric from a field gradient.
        adapt : Add resolution (topology change, returns a child mesh).
        """
        if self.dim != self.cdim:
            raise NotImplementedError(
                "node redistribution is not implemented for constrained-"
                f"manifold meshes (mesh.dim={self.dim} != mesh.cdim="
                f"{self.cdim}): every node would have to be constrained "
                "to the surface. Implemented today: 2D simplex (triangle) "
                "and 3D simplex (tetrahedral) meshes, via the MMPDE mover.")
        # self.isSimplex is agreed across ranks at construction. The DM's own
        # isSimplex() is rank-local and False on a rank with no cells, which
        # would raise there while the other ranks wait in the mover (#1082).
        if not self.isSimplex or self.cdim not in (2, 3):
            kind = "simplex" if self.isSimplex else "tensor-product (quad/hex)"
            raise NotImplementedError(
                f"node redistribution is not implemented for {self.cdim}D "
                f"{kind} meshes. Implemented today: 2D simplex (triangle) "
                "and 3D simplex (tetrahedral) meshes, via the MMPDE mover "
                "(no quad/hex discretization exists). To add resolution "
                "instead, use mesh.adapt(metric_field, max_levels=...) — "
                "a topology change.")
        from underworld3.meshing.smoothing import smooth_mesh_interior
        smooth_mesh_interior(self, metric=metric, method="mmpde",
                             verbose=verbose, **kwargs)

    def label_interface_band(self, surface, offset=0.0, halo=1, name=None):
        """Label the vertices of every cell an interface passes through.

        The interface is the level set ``distance(surface) == offset`` — the
        surface itself when ``offset`` is zero, or the margin of a weak zone of
        half-width ``offset``. Cells the level set cuts are the ones that cannot
        represent the material change across them, and their vertices are what
        :meth:`relax` must hold still if the refinement that placed small cells
        there is not to be undone.

        Parameters
        ----------
        surface : Surface
            Provides the exact distance field.
        offset : float, default 0.0
            Distance at which the interface sits.
        halo : int, default 1
            Extra rings of vertices to include. Pinning only the cut cells leaves
            the mover free to pull on their immediate neighbours, which drags the
            pinned ring out of shape from outside, so at least one ring is
            usually wanted.
        name : str, optional
            Label name. Defaults to ``"PinnedBand_<surface name>"``.

        Returns
        -------
        str
            The label name, ready to pass to :meth:`relax` or
            :meth:`redistribute_nodes` as part of ``pinned_labels``.

        Notes
        -----
        The test is purely geometric, so every rank labels its own copy of a
        shared vertex identically and the result does not depend on the partition.
        """
        import numpy

        dm = self.dm
        vS, vE = dm.getDepthStratum(0)
        cS, cE = dm.getHeightStratum(0)
        coords = numpy.asarray(dm.getCoordinatesLocal().array).reshape(
            -1, self.dim)
        # SIGNED distance for the surface itself, UNSIGNED for a margin. The
        # straddle test is "the level set passes between these vertices", and
        # against the unsigned distance that can never be true at offset zero
        # because the unsigned distance is never negative — the surface would
        # label nothing at all. At a non-zero offset the unsigned distance is the
        # right choice precisely because a weak zone has TWO margins, at +offset
        # and -offset, and it catches both.
        distance = (surface.signed_distance(coords) if offset == 0.0
                    else surface.unsigned_distance(coords))

        cell_vertices = [
            numpy.array([int(p) for p in dm.getTransitiveClosure(c)[0]
                         if vS <= p < vE])
            for c in range(cS, cE)]

        def _sync_across_ranks(pinned_set):
            """A vertex pinned on ANY rank is pinned on EVERY rank holding a copy.

            The straddle test and the ring growth both walk rank-LOCAL cells, and
            cells are partitioned disjointly — so a shared vertex whose cut (or
            ring) cell lives on the neighbour rank is pinned there but not here.
            If HERE is the owner, the mover moves it and the neighbour's pinned
            copy follows through the SF: measured at np=4 (review of PR #488,
            2026-08-06), two pinned leaves moved 4.2e-3 and 1.9e-3 while np=2/3
            passed on partition luck. Matching by coordinate (the same rounded
            key the parallel test uses) makes the set partition-independent.
            """
            if uw.mpi.size == 1:
                return pinned_set
            local_xy = (coords[[v - vS for v in pinned_set]]
                        if pinned_set else numpy.empty((0, self.dim)))
            global_keys = set()
            for arr in uw.mpi.comm.allgather(local_xy):
                for p in arr:
                    global_keys.add(tuple(numpy.round(p, 12)))
            out = set(pinned_set)
            for i in range(vE - vS):
                if tuple(numpy.round(coords[i], 12)) in global_keys:
                    out.add(vS + i)
            return out

        pinned = set()
        for verts in cell_vertices:
            d = distance[verts - vS]
            if d.min() < offset < d.max():
                pinned.update(int(v) for v in verts)
        pinned = _sync_across_ranks(pinned)
        for _ring in range(halo):
            grown = set()
            for verts in cell_vertices:
                vv = [int(v) for v in verts]
                if any(v in pinned for v in vv):
                    grown.update(vv)
            pinned |= grown
            pinned = _sync_across_ranks(pinned)

        # COLLECTIVE emptiness test. A rank whose subdomain the surface never
        # enters legitimately has an empty local band — only a GLOBALLY empty
        # band is a user error. The previous rank-local raise here deadlocked
        # np=4 (measured 2026-08-06, review of PR #488: a corner-confined
        # surface left three ranks raising while the fourth entered the
        # collective mover and hung to the 300 s timeout).
        n_global = uw.mpi.comm.allreduce(len(pinned))
        if n_global == 0:
            # Raised on EVERY rank, after the collective reduction.
            raise ValueError(
                f"no cell is cut by distance == {offset} on surface "
                f"{getattr(surface, 'name', surface)!r}, so there is no band to "
                f"pin. Check the offset lies inside the mesh and matches the "
                f"interface you meant (for a weak zone it is the HALF-WIDTH, not "
                f"zero).")

        # Every rank creates the label, including ranks whose local band is
        # empty: the downstream consumer (smoothing.graph._pinned_mask) is
        # documented to tolerate a present-but-empty label, and a label that
        # exists on some ranks only is the kind of asymmetry this method is
        # not allowed to produce.
        name = name or f"PinnedBand_{getattr(surface, 'name', 'surface')}"
        if not dm.hasLabel(name):
            dm.createLabel(name)
        label = dm.getLabel(name)
        for v in pinned:
            label.setValue(v, 1)
        return name

    def relax(self, metric=None, *, pin_bands=None, pin_halo=1, verbose=False,
              **kwargs):
        r"""Improve this mesh's element **shapes** without changing its
        size distribution or its topology.

        The companion to :meth:`adapt`. Refinement chooses where new
        nodes go from *combinatorics* — which edge the tagging rule
        nominated (bisection), or the cell centroid (Alfeld) — never
        from geometry, so a refined mesh carries needles and slivers
        that reflect the base mesh's arbitrary choices rather than
        anything about the problem. Relaxation moves those nodes to
        where the geometry wants them, keeping the resolution the
        refinement installed::

            child = mesh.adapt(metric, max_levels=3)
            child.relax()

        Implemented with the same MMPDE mover as
        :meth:`redistribute_nodes`, in its **ideal reference frame**
        (``reference="ideal"``): each cell's reference element is a
        regular simplex scaled to that cell's own current volume. Two
        consequences, and they are the whole point:

        * the size term starts and stays at its optimum, so the graded
          spacing is preserved rather than re-derived;
        * "distortion" is measured against *equilateral*, not against
          the mesh as supplied — so a distorted mesh is no longer its
          own optimum, which is exactly why
          ``redistribute_nodes(metric)`` cannot do this job (its
          reference IS the mesh it was handed, so under a uniform
          metric it moves nothing at all).

        Non-folding by construction, and the parallel partition, vertex
        count and DOF layout are unchanged.

        Moving the nodes can upset the custom-P geometric-MG transfers,
        which are built by geometric point location rather than from the
        refinement relation: the local-support ``barycentric`` builder can
        be left with a coarse DOF that has no fine image. The FMG build
        now retries with the global-support ``rbf`` builder before giving
        up, so the hierarchy survives (measured in 3D: GAMG at 23
        iterations before the retry, ``pc=mg`` at 2 after). See #424.

        **Two valid placements, neither dominant.** ``adapt(metric, ...,
        relax=True)`` relaxes once at the end — the recommended default.
        ``relax="per-generation"`` relaxes inside the refinement loop, so
        each generation marks from already-relaxed coordinates. Both beat
        no relaxation; which is *better* depends on which property you
        weight, and we deliberately do not rank them:

        =========================  ==========  ==========  ===============
        property                   unrelaxed   at end      per generation
        =========================  ==========  ==========  ===============
        P1 interpolation error     2.75e-2     2.56e-2     2.38e-2
        99th pct max angle         112 deg     110 deg     96 deg
        on-fault size spread       2.80        2.31        2.31
        far-field closure halo     42.8        27.7        43.9
        =========================  ==========  ==========  ===============

        Relaxing at the end keeps the cell count identical to the
        unrelaxed mesh and cuts the far-field halo most; relaxing per
        generation gives the cleanest element shapes and the lowest
        error, but spends ~3% more cells to do it.

        In **3D it improves mesh QUALITY but not interpolation error** —
        two different things, and worth keeping apart. On an adapted 3D
        mesh it halves the near-degenerate population (cells with q < 0.1:
        3.6% -> 1.8%), lifts median quality 0.32 -> 0.39 and pulls the 99th
        percentile dihedral angle back from 153 to 146 degrees; but the
        interpolation error of an isotropic feature is unchanged (+0.5%).
        That is consistent: relaxation holds the size distribution, and in
        2D the error gain came from cells ALIGNING onto the feature, which
        an isotropic metric gives no reason to do in 3D. Use it in 3D for
        conditioning and element quality, not expecting an accuracy win.

        Parameters
        ----------
        metric : sympy expression, MeshVariable, or sympy Matrix, optional
            Usually omitted, and **omitting it is what makes this a shape
            guarantee**. ``None`` (default) relaxes under a uniform metric
            — pure shape repair at fixed size.

            Passing a metric switches to the ideal-*metric* frame, which
            re-grades as well as reshapes, and it will trade element shape
            away to chase the size field. Measured on a 4-level graded box,
            the 99th-percentile max angle went 117.9 -> 113.8 degrees with
            no metric but 117.9 -> **127.4** with one. Pass a metric when
            you want the sizes corrected too, and accept that shape is no
            longer the objective.
        pin_bands : sequence, optional
            Interfaces whose cells must not move: each entry is a ``Surface``, or
            a ``(surface, offset)`` pair when the interface is a level set of the
            distance rather than the surface itself (a weak zone of half-width
            ``offset``). Their bands are labelled via
            :meth:`label_interface_band` and held fixed.

            This is the difference between relaxation helping and hurting when a
            mesh has been refined onto an interface. The mover optimises element
            shape against an equilateral reference and knows nothing about where
            the material changes, so it slides the small cells that refinement
            placed on the interface *off* it: measured on a step-edged fault, the
            manufactured stress across the interface rose 77 % and stopped being
            confined to the fault. Pinning the band leaves that quantity unchanged
            to five decimal places while the mover still reshapes everywhere else.
        pin_halo : int, default 1
            Rings of neighbouring vertices pinned alongside each band. Pinning the
            cut cells alone lets the mover pull on them from outside.
        verbose : bool, default False
            Print mover progress.
        **kwargs
            Forwarded to :meth:`redistribute_nodes` — e.g.
            ``pinned_labels``, ``slip_surfaces``, ``method_kwargs``
            (mover tunables such as ``n_outer``).

            Note that passing ``pinned_labels`` explicitly REPLACES the default,
            which is to pin every named boundary. ``pin_bands`` is merged with
            that default rather than replacing it, so it cannot silently release
            the domain boundary.

        See Also
        --------
        adapt : Add resolution (topology change, returns a child mesh).
        redistribute_nodes : Move nodes to follow a metric (changes the
            size distribution; the reference is the mesh as supplied).
        """
        import sympy

        if pin_bands:
            from underworld3.meshing.smoothing.graph import _auto_pinned_labels

            names = []
            for entry in pin_bands:
                surface, offset = entry if isinstance(entry, tuple) else (entry, 0.0)
                names.append(self.label_interface_band(
                    surface, offset=offset, halo=pin_halo))
            # MERGE with the caller's list, or with the auto default when there is
            # none. Replacing the default would quietly unpin the domain boundary.
            existing = kwargs.pop("pinned_labels", None)
            if existing is None:
                existing = list(_auto_pinned_labels(self))
            kwargs["pinned_labels"] = list(existing) + names

        method_kwargs = dict(kwargs.pop("method_kwargs", None) or {})
        # No metric  -> keep each cell's own size, repair shape only.
        # With one   -> the metric sets size (a uniform reference volume),
        #               so sizes that are themselves wrong can be fixed.
        default_ref = "ideal" if metric is None else "ideal-metric"
        ref = method_kwargs.setdefault("reference", default_ref)
        if ref not in ("ideal", "ideal-metric"):
            raise ValueError(
                "mesh.relax() is an ideal-reference-frame operation; "
                f"method_kwargs['reference']={ref!r} contradicts it. For "
                "the mesh-reference frame call "
                "mesh.redistribute_nodes(metric).")
        # A relax of a mesh that stands where its transfers are built is part
        # of making it, in the adapt that refined it or in a call of its own.
        # On a mesh that has moved it is one more move.
        where_made = not self._moved_off_transfer_geometry()
        result = self.redistribute_nodes(
            sympy.sympify(1) if metric is None else metric,
            verbose=verbose, method_kwargs=method_kwargs, **kwargs)
        if where_made:
            self._record_transfer_geometry()
        return result

    def _boundaries_with(self, name):
        """This mesh's boundary enum, extended with one more named boundary.

        An ``Enum`` carrying members cannot be subclassed, so the extended enum is
        built fresh from the existing members. The new value is the first free one
        past the largest ordinary boundary.

        Excluding the sentinels ``Null_Boundary`` (666) and ``All_Boundaries``
        (1001) from that maximum is NOT enough to keep off them: a mesh whose
        largest ordinary value is 665 lands the surface exactly on 666. So the
        candidate is stepped past anything already taken. ``Enum`` would not
        complain — it would alias the two names to one value, and every facet of
        the surface would answer to ``Null_Boundary``.
        """
        from enum import Enum

        members = {b.name: b.value for b in self.boundaries}
        if name in members:
            raise ValueError(
                f"this mesh already has a boundary called {name!r}; a conforming "
                "surface needs its own name so a solver can tell them apart.")
        taken = set(members.values())
        ordinary = [v for v in taken if v < 666]
        value = (max(ordinary) + 1) if ordinary else 1
        while value in taken:
            value += 1
        members[name] = value
        return Enum("boundaries", members)

    def cells_supporting(self, name):
        """The cells in the SUPPORT of the facets labelled ``name``.

        This is the **fault zone** of a conforming surface: not a geometrically
        bounded region but the set of cells the labelled facets belong to — one
        element each side of the surface, by construction.

        The definition is worth stating plainly because the obvious alternative
        does not work. A fault one element wide has an end cap (2-D) or an edge
        band (3-D) whose extent equals the THICKNESS, so resolving it would need
        `h` much smaller than `h`. Deriving the zone from the facets instead
        needs no cap, no band and no rim: it terminates automatically where the
        chain of facets ends, it says nothing about dimension, and the zone of a
        network is simply the union of its branches' zones, with no geometry to
        reconcile where they meet.

        The price is that thickness is no longer a physical parameter — it tracks
        `h` (measured: 0.13 `h` half-thickness, constant across a 4x refinement).
        Under adapt-on-top that is the point rather than a defect: the surface
        lives at the finest level, so the zone width is whatever the adapt metric
        asks for locally, which makes fault width a *refinement* parameter.

        Parameters
        ----------
        name : str
            A boundary of this mesh, normally one added by
            :meth:`add_conforming_surface`.

        Returns
        -------
        numpy.ndarray
            Boolean, one entry per cell, in **plex cell order** — which is also
            the DOF order of a ``degree=0`` :class:`MeshVariable`, so it can be
            assigned straight across.

        Examples
        --------
        >>> zone = mesh.cells_supporting("Fault")
        >>> eta = uw.discretisation.MeshVariable("eta", mesh, 1, degree=0)
        >>> eta.array[:, 0, 0] = numpy.where(zone, 1.0e-3, 1.0)

        See Also
        --------
        add_conforming_surface : add the surface whose facets these are.
        """
        from underworld3.utilities.edge_split import _cells_on_edge

        if name not in [b.name for b in self.boundaries]:
            raise ValueError(
                f"{name!r} is not a boundary of this mesh; the surface must be "
                f"added before its zone can be read. Have: "
                f"{[b.name for b in self.boundaries]}")

        dm = self.dm
        cS, cE = dm.getHeightStratum(0)
        zone = numpy.zeros(cE - cS, dtype=bool)

        value = self.boundaries[name].value
        # A boundary the DM holds no label for supports no cell; getLabel does
        # not return None for it (#1163). An empty stratum hands back a null IS
        # that segfaults in getIndices(), and a rank owning no part of the
        # surface is the normal case at np>2.
        if not dm.hasLabel(name) or dm.getLabel(name).getStratumSize(value) == 0:
            return zone
        label = dm.getLabel(name)

        fS, fE = dm.getHeightStratum(1)
        for f in label.getStratumIS(value).getIndices():
            p = int(f)
            if fS <= p < fE:
                # A FACET's support is the cells, in any dimension — a 2-D
                # facet is an edge, a 3-D facet is a face. (This method only
                # ever saw 2-D meshes before the 3-D conforming sheet, and
                # the edge walk below returns NOTHING from a 3-D face,
                # silently — the same trap `_cells_on_edge` documents, one
                # level up.)
                for c in dm.getSupport(p):
                    if cS <= c < cE:
                        zone[c - cS] = True
            else:
                # A labelled EDGE in 3-D (a trace chain): cells are one
                # level further up.
                for c in _cells_on_edge(dm, p):
                    zone[c - cS] = True
        return zone

    def cells_labelled(self, name, value=None):
        """The cells carrying DM label ``name`` (optionally stratum ``value``).

        The cell-label partner of :meth:`cells_supporting`: where that method
        derives a zone from a FACET label (a conforming surface's support),
        this one reads a CELL label directly — the region a placement call
        painted (:func:`~underworld3.utilities.place_surface.place_thin_volume`
        labels its layer's cells), an imported region marker, or any other
        authored cell stratum. It is the empty-safe way to build a fault-zone
        patch key for ``set_custom_fmg(..., fac_zone=...)`` (#629): an absent
        label or an empty stratum returns an all-``False`` mask rather than
        touching the null IS that segfaults ``getIndices()`` (#589).

        Parameters
        ----------
        name : str
            The DM label name (e.g. the ``label=`` given to a placement call).
        value : int or None
            The stratum value; ``None`` takes the union over every value the
            label carries.

        Returns
        -------
        numpy.ndarray
            Boolean, one entry per cell, in **plex cell order** — also the DOF
            order of a ``degree=0`` :class:`MeshVariable`. Points of the label
            that are not cells (faces, edges) are ignored.

        Examples
        --------
        >>> zone = mesh.cells_labelled("Band")
        >>> set_custom_fmg(stokes, tail, field_id=0, fac_zone=zone)
        """
        from underworld3.utilities.dm_labels import label_stratum_indices

        dm = self.dm
        cS, cE = dm.getHeightStratum(0)
        zone = numpy.zeros(cE - cS, dtype=bool)
        # hasLabel, not getLabel-against-None: petsc4py hands back a
        # wrapper around a NULL label for a missing name, and the first
        # query on it aborts the process rather than raising.
        if not dm.hasLabel(name):
            return zone
        label = dm.getLabel(name)
        if value is None:
            vis = label.getValueIS()
            values = [int(v) for v in vis.getIndices()] if vis is not None else []
        else:
            values = [int(value)]
        for v in values:
            pts = label_stratum_indices(label, v)
            pts = pts[(pts >= cS) & (pts < cE)]
            zone[pts - cS] = True
        return zone

    @staticmethod
    def _repair_cut(cut_dm, lines, info, reach, verbose):
        """Flip, then delete, the cells a conforming cut left thin.

        The order is measured, not assumed, and it does not commute — see
        :meth:`add_conforming_surface`. Deletion is offered only the vertices
        near the surface, because it removes degrees of freedom and the cut is
        what justifies removing these particular ones; flipping is offered the
        whole mesh, because it conserves the point set.

        ``info`` is restated rather than left as the cut wrote it: its
        ``min_angle`` describes the mesh before repair, and a caller reading it
        off a repaired mesh would be reading the wrong number.
        """
        from underworld3.utilities import reconnect
        from underworld3.utilities.line_cut import (_coords, _distance_to_lines,
                                                    _edge_vertices, _vertex_h,
                                                    min_angles)

        cut_dm, n_flips = reconnect.flip_to_reduce_max_angle(cut_dm)

        vS, vE = cut_dm.getDepthStratum(0)
        X = _coords(cut_dm)[: vE - vS]
        near = _distance_to_lines(X, lines) < reach * _vertex_h(
            X, _edge_vertices(cut_dm))
        cut_dm, n_removed = reconnect.remove_vertices(
            cut_dm, numpy.flatnonzero(near) + vS)

        angles = min_angles(cut_dm)
        info = dict(info, n_repair_flips=n_flips, n_repair_removals=n_removed,
                    min_angle=float(angles.min()) if len(angles) else 0.0)
        if verbose:
            uw.pprint(f"[surface repair] {n_flips} flips, {n_removed} vertices "
                      f"removed, min angle now {info['min_angle']:.2f} deg")
        return cut_dm, info

    def _adopt_cut_child(self, cut_dm, boundaries, info, mg_coarsening_ratio,
                         verbose):
        """Wrap a DM cut at the finest level as this mesh's child.

        Shared by :meth:`add_conforming_surface` (2-D line cut) and
        :meth:`add_conforming_sheet` (3-D placed sheet): the cut exists on
        the finest level only, so this mesh plus everything below it is the
        child's coarse multigrid tail. The coarse levels do not carry the
        surface and do not need to — see the measured note in
        :meth:`add_conforming_surface`.
        """
        child = Mesh(
            cut_dm,
            simplex=self.dm.isSimplex(),
            coordinate_system_type=self.CoordinateSystem.coordinate_type,
            qdegree=self.qdegree,
            boundaries=boundaries,
            verbose=False,
        )
        child.parent = self
        child._relationship_kind = "refinement"
        # ... but NOT a nested one. The cut moves or replaces parent vertices
        # (the 2-D cut snaps them onto the surface; the 3-D carve deletes and
        # refills), so a coarse DOF need not have a coincident fine DOF, and
        # the injection that a bisection child's restriction relies on would
        # quietly read the field at the displaced position instead.
        child._refine_dofs_coincide = False
        child.regions = self.regions
        child._parent_mesh_version = self._mesh_version
        child._inherit_rotation_modes(self)
        child._surface_info = info
        if getattr(self, "_embedded_surfaces", None):
            child._embedded_surfaces = set(self._embedded_surfaces)
        from underworld3.utilities.addon_partition import inherit_provenance
        inherit_provenance(child, self)

        # Mesh-owned custom-P geometric-MG tail. Adding a surface refines this
        # mesh, so this mesh plus everything below it is a valid coarse tail and
        # the solver appends the child as the finest level. The transfers are
        # coordinate-based and do not need the levels to nest — just as well,
        # since a cut vertex is not an edge midpoint and the exact 1/2,1/2
        # prolongation does not apply to it.
        #
        # A mesh that is ITSELF a child (a second surface, or an adapt child) has
        # to EXTEND its own tail rather than read `dm_hierarchy`, which for a child
        # holds only its own DM: reading it there would silently discard every
        # level below and leave a two-level hierarchy calling itself multigrid.
        #
        # Tested with `is not None`, not for truthiness. A child whose own tail
        # is EMPTY is still a child, and reading `dm_hierarchy` there returns
        # just its own DM — the two-level collapse this comment warns about,
        # reached by the one input the truth test cannot distinguish from a
        # parent.
        own_tail = getattr(self, "_custom_mg_coarse_meshes", None)
        tail = (list(own_tail) + [self]) if own_tail is not None \
            else self._coarse_level_meshes()

        # A cut is not necessarily a refinement. It re-represents the same grid
        # with the surface conformed, so `self` earns its place as a separate
        # level only if the child is genuinely finer — the same question `adapt`
        # asks of an engine pass, so ask it with the same routine rather than a
        # second rule that could drift from it.
        #
        # Measured on a box fault before this: nine levels, of which the two
        # added by the two cuts coarsened h by 1.11x and 1.17x on the 5th
        # percentile against a threshold of 1.8 — each costing a full Galerkin
        # RAP and smoother sweep for no correction. Worse, transfer 7->8, BETWEEN
        # those two, is where the barycentric builder ran out of coarse DOFs with
        # a fine image and fell back to the dense RBF one (#424).
        #
        # `_subsample_mg_levels` already does "replace the level below rather
        # than append to it" for its own finest generation; handing it the pair
        # (self, child) against the level beneath them puts that decision here
        # too. One level back means it kept only the child.
        if len(tail) >= 2:
            kept, _Ps, _pc = self._subsample_mg_levels(
                tail[-2].dm, [tail[-1].dm, cut_dm], [None, None], [],
                ratio=mg_coarsening_ratio, verbose=verbose)
            if len(kept) == 1:
                tail = tail[:-1]
        child._custom_mg_coarse_meshes = tail
        child._custom_mg_builder = self._custom_mg_builder

        self._registered_children.add(child)
        return child

    def add_conforming_surface(self, surface, snap_frac=0.10, verbose=False,
                               snap_quality=0.15, snap_dist=0.0,
                               mg_coarsening_ratio=2.0, repair=False,
                               repair_reach=0.6):
        r"""Add an internal surface that the mesh conforms to.

        The surface is added *on top of* an existing mesh rather than built into
        the mesh generator, so its position does not have to be known when the
        mesh is made. Every edge the surface crosses is split **at the crossing
        point**, so the surface becomes a chain of element edges: no element
        straddles it, each element lies cleanly on one side, and the edges along
        it carry a boundary label of the surface's name.

        Two things follow from conforming, and both need the surface to be a real
        mesh entity rather than a smooth field:

        * a material property can be assigned per **cell** and be exactly right.
          A property interpolated across a straddling element manufactures stress
          :math:`-2\,\mathrm{Cov}(\eta, \dot\varepsilon)` per cell, which
          refinement shrinks but never removes;
        * the surface is a **named, labelled** set of facets, so downstream passes
          can find it again: ``relax(pin_bands=[name])`` holds it, the reconnection
          pass refuses to flip across it, and the cells either side of it can be
          marked.

        .. warning::

           An **essential boundary condition** on the surface is not yet sound
           under the geometric multigrid hierarchy. The coarse levels do not carry
           the surface at all — by design, see above — so the condition constrains
           the fine level and **zero** coarse degrees of freedom, and the coarse
           operator is singular where custom-P needs it not to be. Surface
           integrals on an embedded surface do not work either, however the
           surface was created.

           A **material contrast** across the surface — a fault zone, or sticky
           air — is unaffected: it needs the surface labelled and the cells either
           side marked, and no condition applied on the facets at all. That is the
           use this method is for.

        **Nothing below the child is cut.** The surface exists on the finest level
        only; this mesh and every coarse multigrid level under it are untouched
        and are reused as the child's coarse tail. That is the whole point of the
        stack-on formulation — the surface's position is a design variable in an
        outer optimisation, so it has to be able to move and be re-added against a
        base and a hierarchy that never change.

        Nor does a coarse cut buy anything. The custom-P hierarchy sets
        ``pc_mg_galerkin=both``, so every coarse operator is
        :math:`P^\mathsf{T} A P` formed from the **fine** operator and inherits
        the material contrast whatever the coarse mesh looks like. Measured on
        SolCx at contrasts of :math:`10^2` and :math:`10^6`, cutting the coarse
        levels changed the error in the fifth significant figure and the solve
        time not at all.

        Parameters
        ----------
        surface : uw.meshing.Surface
            The surface to conform to. Its control points give the polyline and
            its ``name`` becomes a boundary of the returned mesh, so
            ``relax(pin_bands=[surface.name])`` holds it.

            A :class:`~underworld3.meshing.Surface` rather than a
            ``(points, name)`` pair because that is what the rest of the fault
            machinery already takes — ``fault_metric``, ``fault_metric_tensor``
            and ``refinement_metric_function`` all do — so the same object drives
            the refinement metric and the cut, instead of being unpacked and its
            name re-stated. It also carries ``signed_distance`` and ``director``,
            which is what a weak-plane constitutive model needs afterwards.

            The polyline must cross the mesh from boundary to boundary and must
            not cross itself.
        snap_frac : float
            A crossing landing within this fraction of an edge's length from
            either end moves that end onto the surface instead of splitting the
            edge. This is what keeps slivers out: without it an algebraic solver
            pays about 60 % more iterations on the slivers a cut leaves behind.
            The surface stays exactly where it was specified either way — a
            snapped vertex moves *onto* it, not the other way about.

            On a GRADED mesh the 0.10 default is not the best value: measured on
            a four-level adapted mesh, 0.30 took the worst angle from 4.96 to
            10.81 degrees and cells below 15 degrees from 231 to 31. The default
            is left alone because it was chosen on a uniform mesh, where the
            trade is different again — raise it deliberately, and measure.
        verbose : bool
            Report how many edges were split and the worst cell of the result.
        snap_quality : float
            Triangle-quality floor protecting the snap; see
            :func:`~underworld3.utilities.line_cut.cut_along_lines`. It does not
            bind at the recommended tolerances — it is what stops a large
            ``snap_frac`` from flattening cells onto the surface and silently
            breaking the chain.
        snap_dist : float
            Also snap any vertex within this multiple of its local h of the
            surface, whatever the crossings on its edges look like; see
            :func:`~underworld3.utilities.line_cut.cut_along_lines`.
        mg_coarsening_ratio : float
            How much finer the cut must be than the mesh it is cut from before
            that mesh is kept as a multigrid level in its own right rather than
            replaced by the child. Same meaning, and the same routine, as in
            :meth:`adapt`: a level is a coarsening ratio, not a record that an
            operation happened. A cut usually does not clear it, and should not.
        repair : bool, default False
            Repair the element shapes the cut leaves behind, by flipping and then
            deleting. Off by default for the same reason
            :meth:`adapt`'s ``repair`` is: the cut alone gives the same mesh at
            any rank count, and repair gives that up, because which cells may be
            touched depends on where the partitioner drew the seam.

            The cut can only **snap** a vertex onto the surface or **split** an
            edge it crosses, so a crossing landing near a vertex must either drag
            the vertex to it or carve a thin cell beside it — tightening
            ``snap_frac`` only trades one for the other. Repair adds the two
            operations the cut does not have. Measured on a box fault, counting
            cells whose smallest angle is under 15 degrees: 60 after the cut, 18
            after flipping, and **4** after deleting as well — while removing 242
            cells. A second round of either finds nothing.

            The order is fixed and is not symmetric: deleting first leaves the
            count at 60, because a cavity, once retriangulated, no longer
            presents the quad the flip pass was looking for.

            The surface itself is untouched — its vertex and facet counts are
            bit-identical through both passes, at every rank count, because both
            refuse to act on a labelled edge.
        repair_reach : float, default 0.6
            How far from the surface a vertex may be and still be offered for
            deletion, as a multiple of its own local h. This is the *policy*
            half of the repair and the cut is what justifies it: the vertices
            worth removing are the ones the cut had to work around. Deleting
            removes a degree of freedom, so a pass turned loose on the whole mesh
            would coarsen it wherever the shape happened to be poor. Flipping is
            not restricted this way — it conserves the point set.

        Returns
        -------
        Mesh
            A child mesh conforming to the surface, with ``surface.name`` among
            its ``boundaries``. Call again on the result to add a second,
            non-intersecting surface — that is also how a fault NETWORK is built,
            one branch at a time, since each branch wants its own label.

        Examples
        --------
        A weak fault zone one element wide, assigned per cell so the contrast
        falls exactly on the surface:

        >>> fault = uw.meshing.Surface("Fault", mesh,
        ...                            np.array([[0.5, -0.1], [0.5, 1.1]]))
        >>> mesh2 = mesh.add_conforming_surface(fault)
        >>> zone = mesh2.cells_supporting("Fault")          # boolean, per cell
        >>> eta = uw.discretisation.MeshVariable("eta", mesh2, 1, degree=0)
        >>> eta.array[:, 0, 0] = np.where(zone, 1.0e-3, 1.0)

        The same object drives the refinement, so the zone is one element wide at
        whatever resolution the metric asks for locally:

        >>> child = base.adapt(fault.refinement_metric_function(
        ...     h_near=0.01, h_far=0.08, width=0.05), max_levels=3)
        >>> cut = child.add_conforming_surface(fault)

        Notes
        -----
        Two dimensions only — in 3-D use :meth:`add_conforming_sheet`, where
        a free rim (a fault tip) is the normal case. Here a surface **ending
        inside** the mesh is refused rather than silently mis-meshed, as is a
        triangle the surface crosses three times.

        See Also
        --------
        cells_supporting : the fault zone — the cells these facets belong to.
        adapt : local refinement, which reduces the straddling error without
            removing it.
        """
        from underworld3.meshing.surfaces import Surface, _fault_collect_polylines
        from underworld3.utilities.line_cut import cut_along_lines as _cut

        if not isinstance(surface, Surface):
            raise TypeError(
                "add_conforming_surface takes a uw.meshing.Surface, not "
                f"{type(surface).__name__}. Build one with "
                "uw.meshing.Surface(name, mesh, control_points) — it is what the "
                "refinement metric takes too, so the same object can drive both.")

        name = surface.name
        boundaries = self._boundaries_with(name)
        value = boundaries[name].value
        # Reuse the machinery's own "normalise a fault argument" routine, which
        # reads control points in MODEL space — the space the DM's coordinates
        # are in. `surface.control_points` is the dimensionalised gateway and
        # would be the wrong space under an active units system.
        lines = [numpy.array([segs[0][0]] + [b for _a, b in segs])
                 for segs in _fault_collect_polylines(surface)]

        # the faults already split into this mesh keep their record through
        # the cut, or the cut is refused (fault_split.add_fault, #1099)
        from underworld3.utilities.fault_split import (
            _carried_fault_records, _hand_on_fault_records,
            _track_fault_records)
        dm, tracked = _track_fault_records(self)
        cut_dm, info = _cut(dm, lines, snap_frac=snap_frac,
                            label=name, label_value=value,
                            snap_quality=snap_quality, snap_dist=snap_dist)
        if repair:
            cut_dm, info = self._repair_cut(cut_dm, lines, info, repair_reach,
                                            verbose)
        # a cut that labelled nothing, or only part of the surface, is refused
        # rather than handed on
        from underworld3.utilities.fault_split import _refuse_an_empty_or_partial_cut
        for line in lines:
            _refuse_an_empty_or_partial_cut(cut_dm, name, value, line,
                                            caller="add_conforming_surface",
                                            domain=self, base_dm=dm)
        earlier = (None if tracked is None
                   else _carried_fault_records(cut_dm, tracked, [name]))
        if verbose:
            uw.pprint(f"[surface {name!r}] split {info['n_split']} edges, "
                      f"{info['n_on_surface']} vertices on the surface; "
                      f"{info['n_cut_edges']} surface facets, "
                      f"min angle {info['min_angle']:.2f} deg")

        child = self._adopt_cut_child(cut_dm, boundaries, info,
                                      mg_coarsening_ratio, verbose)
        if earlier is not None:
            _hand_on_fault_records(child, self, *earlier)
        return child

    def add_conforming_sheet(self, points, triangles, name, *,
                             clearance=0.6, setback=0.0, size=None,
                             verbose=False, mg_coarsening_ratio=2.0):
        r"""Add a triangulated sheet that the mesh conforms to (3-D).

        The 3-D twin of :meth:`add_conforming_surface`, and the Mesh-level
        form of :func:`~underworld3.utilities.place_surface.place_sheet`:
        the sheet's points become mesh vertices, every sheet triangle an
        interior face labelled ``name``, and the rim is free inside the
        mesh — a fault tip is the normal case here, not a refusal.

        The cut runs at the finest level ONLY. This mesh and every
        multigrid level under it are untouched and become the child's
        coarse tail, exactly as in 2-D: the coarse levels do not carry the
        sheet and do not need to (custom-P sets ``pc_mg_galerkin=both``,
        so every coarse operator is :math:`P^\mathsf{T} A P` from the fine
        operator — see the measured note in :meth:`add_conforming_surface`,
        whose warning about ESSENTIAL conditions on the surface applies
        here unchanged; a material contrast across the sheet is the
        supported use).

        Everything :func:`place_sheet` documents holds: the sheet may run
        PAST the domain (it is clipped against the mesh's own boundary,
        and an outcrop trace is labelled ``<name>_trace``); ``setback``
        stops it short as a BLIND fault with the would-be intersection
        returned in ``child._surface_info["surface_trace"]``; ``size``
        re-triangulates the sheet to match the mesh it cuts.

        Parameters
        ----------
        points, triangles : array_like
            The sheet: ``(N, 3)`` vertices and ``(M, 3)`` triangle
            indices. Explicit arrays rather than an object, because a
            sheet is DATA — a slab model, an authored parameter-space
            triangulation — whose connectivity must be embedded verbatim
            (:class:`~underworld3.meshing.FaultSurface` re-derives its
            triangulation, so it cannot carry an authored one).
        name : str
            Becomes a boundary of the returned mesh, so a solver can
            resolve the facets by name and :meth:`cells_supporting`
            marks the fault zone.
        clearance, setback, size, verbose
            Passed through to :func:`place_sheet`.
        mg_coarsening_ratio : float
            As in :meth:`add_conforming_surface`: the cut replaces this
            mesh in the tail unless it is genuinely finer.

        Returns
        -------
        Mesh
            A new mesh; this one is not modified. Placement metadata is
            on ``child._surface_info``. Call again on the result to add
            another sheet — a network is built one branch at a time.

        See Also
        --------
        add_conforming_surface : the 2-D form.
        add_fault : cut AND split, for a velocity discontinuity.
        cells_supporting : the fault zone of the labelled facets.
        """
        from underworld3.utilities.place_surface import place_sheet

        if self.dim != 3:
            raise NotImplementedError(
                "add_conforming_sheet is 3-D; in 2-D use "
                "add_conforming_surface.")

        # In parallel the add-on is partitioned for the sheet first — the
        # placement's own mask with two growth layers, on this level and on
        # every add-on level below it — so the carve and the fill run on a
        # rank-interior region and the placement gathers nothing; a split of
        # the sheet later moves nothing either.
        host = self
        if self.dm.getComm().getSize() > 1:
            from underworld3.utilities.addon_partition import (mark_sheets,
                                                               partition_addon)
            host = partition_addon(
                self, mark_sheets([(points, triangles)], clearance), layers=2,
                verbose=verbose)
        boundaries = host._boundaries_with(name)
        # the faults already split into this mesh keep their record through
        # the placement, or it is refused (fault_split.add_fault, #1099)
        from underworld3.utilities.fault_split import (
            _carried_fault_records, _hand_on_fault_records,
            _track_fault_records)
        dm, tracked = _track_fault_records(host)
        cut_dm, info = place_sheet(
            dm, points, triangles, label=name,
            label_value=boundaries[name].value, clearance=clearance,
            verbose=verbose, setback=setback, size=size,
            split_faults_are_interior=tracked is not None)
        earlier = (None if tracked is None
                   else _carried_fault_records(cut_dm, tracked, [name]))
        child = host._adopt_cut_child(cut_dm, boundaries, info,
                                      mg_coarsening_ratio, verbose)
        if earlier is not None:
            _hand_on_fault_records(child, host, *earlier)
        # a placed sheet is a fault surface to be: every later partition
        # keeps it whole (addon_partition.embedded_surface_names)
        child._embedded_surfaces = (
            set(getattr(host, "_embedded_surfaces", ()) or ()) | {name})
        return child

    def extrude(self, thickness, layers=2, base="Base", surface="Surface",
                qdegree=None, verbose=False):
        r"""The thick twin of this sheet mesh: a layer of tetrahedra
        ``thickness`` deep, centred on the sheet.

        The sheet's boundaries become the layer's walls under the same names,
        its two faces are ``base`` and ``surface``, and every split-node fault
        of the sheet becomes a vertical fault through the whole layer, with its
        side labels and pairing. A model written for ``ThinSheet`` on this mesh
        runs as ``Stokes`` on the result by changing the mesh and the solver
        class. See :func:`underworld3.meshing.extrude_sheet`.
        """
        from underworld3.meshing.extrude import extrude_sheet
        return extrude_sheet(self, thickness, layers=layers, base=base,
                             surface=surface, qdegree=qdegree, verbose=verbose)

    def add_fault(self, faults, verbose=False, cut=True, exclude=None,
                  blind=1, across_seams=False, split_levels=True,
                  **place_kwargs):
        """Cut AND split one or more faults; return the split mesh.

        The split-node fault pipeline in one call: each fault becomes a
        genuine velocity discontinuity — a conforming facet chain whose
        nodes are duplicated, with boundaries ``<name>Plus`` /
        ``<name>Minus`` and the coincident DOF pairing recorded. Interface
        conditions then go through ``solver.add_fault_bc(conds, name)``
        (``conds = 0`` frictionless, ``conds`` > 0 a viscous interface) and
        an ordinary ``solve()``.

        ``faults`` is a ``Surface``, a ``(name, points)`` pair, or a
        sequence of either (a network — cut all, then split all). Each
        fault is one open polyline with both tips strictly inside the
        domain; segments must not share vertices, so branches and
        crossings are represented as OFFSET segments (a one-to-two-cell
        ligament). The result inherits a MESH-OWNED geometric-MG tail (the
        parent's coarse levels, the cut mesh finest — a cut is the same
        grid re-represented): the parent's registered tail, or the coarse
        levels of a parent built with ``refinement >= 1``. In parallel the
        add-on is partitioned once for the faults before the cut
        (``utilities.addon_partition``), so nothing moves afterwards.

        A mesh that already carries split faults keeps them: the result
        holds the earlier faults with their pairing beside the new ones,
        and its add-on levels are cut for the new faults only. A new fault
        must keep clear of the earlier ones. One that crosses or touches an
        earlier fault is refused, and a 3-D sheet needs the clearance from
        an earlier fault that it needs from a domain wall. A solve warns
        about a split fault it gives no law and leaves free on a side.

        ``cut=False`` labels the mesh edges already on each polyline (the
        embedded spines of a placed band); ``across_seams=True`` then
        splits a spine THROUGH the partition seams it crosses (the band
        meshed through them, ``seams="conform"``) instead of
        redistributing — see ``fault_split.split_fault``.

        In 3-D a fault is a triangulated sheet: a ``FaultSurface`` or a
        ``(name, points, triangles)`` triple, placed as
        :meth:`add_conforming_sheet` places it and split; ``place_kwargs``
        are the placement's options (``clearance`` about 0.9 on a
        bisection-refined mesh, where the default cavity cannot be closed).

        ``split_levels`` (default True) carries the fault through the ADD-ON
        levels of the inherited multigrid tail — every level refined from the
        static background toward the fault is cut and split the same way, so
        the coarse spaces contain the discontinuity and the velocity solve
        stays mesh-independent as the fault is refined (the split-level
        multigrid of ``utilities.fault_mg``; measured 10 -> 5 velocity
        iterations over four halvings against 9 -> 32 with welded levels).
        The background levels are never cut. ``False`` keeps the welded tail.

        Implementation and design: ``underworld3.utilities.fault_split``,
        ``utilities.fault_mg``,
        ``docs/developer/design/FAULT_CONTACT_DEPLOYMENT_2026-08.md`` and
        ``docs/developer/design/FAULT_MULTIGRID_HIERARCHIES.md``.
        """
        from underworld3.utilities.fault_split import add_fault
        earlier = {spec[1] for spec in getattr(self, "_fault_specs", None) or []}
        child = add_fault(self, faults, verbose=verbose, cut=cut,
                          exclude=exclude, blind=blind,
                          across_seams=across_seams, **place_kwargs)
        # The split mesh INHERITS a mesh-owned geometric-MG tail: a cut
        # re-represents the same grid with the surface conformed (finer only
        # by the duplicated vertices), so the parent's coarse levels serve
        # with the cut mesh as the finest level (fault_split.add_fault hands
        # them to the cut child — partitioned with it in parallel). The static
        # background levels serve unchanged; the add-on levels are split too,
        # each on its own partition, which the add-on partition made the
        # finest's: nothing is moved here. The FAC zone is NOT inherited: a
        # split fault needs no patch (the keying ruling).
        tail = getattr(child, "_custom_mg_coarse_meshes", None)
        # a placed band's spines (cut=False) have no counterpart on the
        # levels, which were never placed: only a CUT fault is replayed
        if tail is not None and split_levels and cut:
            from underworld3.utilities.fault_mg import (
                addon_level_indices, split_tail_levels)
            tail = list(tail)
            idx = addon_level_indices(tail)
            if idx:
                # only the faults this call added: a level already carries the
                # earlier ones, and keeps them through the replay (#1099)
                split = split_tail_levels([tail[k] for k in idx],
                                          [spec for spec in child._fault_specs
                                           if spec[1] not in earlier],
                                          verbose=verbose)
                for k, m in zip(idx, split):
                    # the split level stands where the level it replaces stood
                    held = child._addon_reference
                    if held is not None and held[0] is tail[k]:
                        child._addon_reference = (m, held[1])
                    tail[k] = m
            child._custom_mg_coarse_meshes = tail
        return child


    def adapt(self, metric_field, max_levels=None, node_budget=None,
              builder=None, adapter=None, engine=None, verbose=False,
              relax=False, relax_kwargs=None, repair=False,
              mg_coarsening_ratio=2.0):
        r"""
        Nested **adapt-on-top**: return a refined **child** mesh.

        Locally refine the static base finest where the metric demands resolution,
        **on top of** the existing uniform hierarchy, and return a new child mesh
        (``child.parent is self``). The base mesh is **not modified** — this is
        *adapt / re-adapt*, not node movement: each call re-marks from the static
        base finest, so successive adapts are non-cumulative (cf. :meth:`remesh`,
        which regenerates the mesh in place via MMG and may redistribute).

        The default call needs no engine choice —
        ``mesh.adapt(metric, max_levels=...)`` refines with the graded
        newest-vertex-bisection engine, on **2D triangle and 3D tetrahedral
        meshes, serial and parallel** (the refined mesh is
        partition-independent: the same mesh at any communicator size).
        ``engine=`` remains available as an **advanced / internal selector**
        (the algorithm names live here, not in the everyday call):

        * ``"nvb"`` (default) — newest-vertex bisection, a **graded** engine with a
          *bounded* conforming closure: a marked cell adds O(1) cells locally, so
          successive levels grade (a level+1 ring around a finer core) and DOFs
          concentrate near the feature. Runs **in parallel** in both
          dimensions via the native ``uwnvb`` ``DMPlexTransform`` driver
          (in-place, co-partitioned with the parent, bit-confluent
          serial↔parallel; in 3D the per-cell refinement state is seeded
          identically on every rank from geometry). When the compiled
          extension is absent it falls back to the serial cell-list engines
          (``NVBMesh`` / ``TaggedBisectionMesh``; ``NotImplementedError`` at
          np>1). Bisects 1→2 (volume halves), so one isotropic-equivalent
          ``max_levels`` is run as **dim** bisection generations.
        * ``"sbr"`` — PETSc skeleton-based (longest-edge) bisection, **2D
          only** (PETSc's SBR transform cannot handle tetrahedra). Each
          pass refines marked cells isotropically (1→4). Its conforming closure is
          *unbounded for region marking*, so it produces a **uniform-finest patch**,
          not a graded mesh (a marked cell drains the longest-edge path to the patch
          edge). Robust and fine for the MG hierarchy.

        The child owns a custom-P geometric-MG hierarchy with **one level per
        refinement step** — ``[base L0 … base finest, refine-1, …, refine-n]`` —
        so every solver built on it drives geometric multigrid on the refined
        operator with no per-solver setup. (Each ``max_levels`` pass adds its
        own MG level; the transfers between consecutive levels each span a single
        refinement.)

        .. note::
            ``mesh.adapt(metric)`` with **no other keyword** raises a
            ``TypeError``: that call shape used to be the in-place MMG remesher
            (now :meth:`remesh`), and a legacy caller would silently discard
            the returned child. Pass any keyword — e.g.
            ``adapt(metric, max_levels=2)`` — to opt in to the new semantics.

        Parameters
        ----------
        metric_field : MeshVariable, sympy expression, or callable
            Scalar metric ``M = 1/h²`` (target edge length ``h``); larger ⇒ finer.
            A **MeshVariable** or **sympy/UWexpression** is sampled through
            ``uw.function.evaluate`` (so anything it references is interpolated
            from the *base* mesh). A **callable** ``metric(centroids) -> M`` is
            evaluated directly at each refined level's centroids — use this for a
            metric built from exact geometry (e.g.
            :meth:`Surface.refinement_metric_function`) so a thin feature refines
            to a clean, uniform-width band instead of a P1-aliased *patchy* one.
            Same interface as :meth:`remesh` / ``adaptivity.create_metric``.
        max_levels : int, default 2
            Maximum refinement depth applied on top of the base finest (bounds
            the on-rank imbalance). Each level re-marks against the metric.
        node_budget : int or None
            Optional cap on the number of *seed* cells marked per level (highest-
            metric first). The cap is for the whole mesh, not per rank, so the
            cells marked do not depend on the partition. Ties, including a flat
            metric, go to the smallest x, then y, then z, so on a plateau the
            budget is spent from the low-x end of the feature first. ``0`` marks
            nothing. **Caveat:** this caps the marked seeds, *not* the resulting
            DOFs — SBR's conforming closure re-refines the whole
            connected patch from any seed in it, so a seed cap does not bound the
            added DOFs and cannot, on its own, concentrate the finest level near a
            feature. To make the **finest level hug a feature** (a funnel) with
            bounded per-level growth, shape the **metric** so element size grows
            with distance (e.g. ``Surface.refinement_metric(..., profile="linear")``,
            a wedge), not this budget. A *flat-core* metric (e.g. a Gaussian)
            refines the whole core uniformly at every level (no funnel).
            ``None`` ⇒ uncapped.
        builder : {"barycentric", "rbf"}
            Per-level node-prolongation builder for the child's custom-P hierarchy.
        adapter : {"sbr", "mmg"}
            ``"sbr"`` (default) is the nested adapt-on-top path (the refinement
            engine is then chosen by ``engine``). ``"mmg"`` is a **deprecated shim**
            that forwards to :meth:`remesh` (in-place, returns ``self``).
        engine : {"nvb", "sbr", "edge_split"}, optional
            Advanced selector for the nested refinement engine (ignored when
            ``adapter="mmg"``). Default ``"nvb"`` — graded newest-vertex
            bisection; ``"sbr"`` is longest-edge bisection (uniform patch,
            still the right choice when a uniform-finest MG patch is wanted).
            See above.

            ``"edge_split"`` splits the **longest edge** of every cell coarser
            than the metric asks for, and needs no conforming closure at all
            because splitting an edge divides every cell incident on it at the
            same new vertex. Refinement therefore stays inside the marked region
            instead of a bounded halo around it, at the cost of giving up the
            similarity-class bound that makes bisection shape-safe at arbitrary
            depth. It marks on the cell **diameter** rather than
            ``(dim!·vol)^(1/dim)``; see
            :mod:`underworld3.utilities.edge_split`.
        mg_coarsening_ratio : float
            Target coarsening in cell size `h` between consecutive multigrid
            levels. A refinement engine takes as many passes as it needs to reach
            the size the metric asks for, so a pass is not a level: recording one
            level per pass gives a hierarchy of half-steps with a tail that
            coarsens nothing, which was measured 2.3-7.3x slower than one level
            per doubling at the same iteration count. ``2.0`` (halve `h` each
            level) is the standard choice and the measured default; raise it for
            fewer, cheaper levels or lower it if a problem needs a gentler
            sequence. The cell size of a generation is the 5th percentile of
            its cell diameters over the whole mesh, so the choice of levels
            does not depend on the partition: where the refinement gives the
            same generations at any rank count, the same levels are kept.
        repair : bool, default False
            Run a reconnection (Lawson flip) pass after each ``edge_split``
            generation, repairing the element shapes the split leaves behind. 2-D
            and ``engine="edge_split"`` only. Off by default for one specific
            reason: ``edge_split`` alone produces a **partition-independent** mesh,
            identical at any communicator size, and repair gives that up, because
            the flips it may perform depend on where the partitioner drew the seam
            (a cavity spanning two ranks cannot be flipped). Conformity,
            orientation, volume, labels and the star-forest stay exact at every
            rank count.

            Worth turning on when the base is poor — anisotropic, graded, relaxed
            or read from a file. Measured there: 41 degrees off the 99th-percentile
            maximum angle, slivers below q=0.1 from 3.84 % to 0.00 %, and 20-30 %
            lower interpolation error per degree of freedom. On a well-shaped gmsh
            base it costs a little time and changes little else. It also
            invalidates the cell-parent map used by the any-degree nested MG
            transfer (a flipped cell can straddle two coarse cells), so a degree-2
            or higher space falls back to the geometric prolongation builder; the
            exact vertex prolongation is unaffected because flips move no vertex.
            See :mod:`underworld3.utilities.reconnect`.
        verbose : bool

        Returns
        -------
        Mesh
            The refined child (or ``self`` when ``adapter='mmg'``).

        Notes
        -----
        **Controlling the grading (funnel toward a feature).** Each SBR pass
        refines every cell that is still coarser than the metric target, so the
        final grading *is* whatever the metric specifies. To make the **finest**
        level hug a feature (a funnel), use a metric whose target size grows with
        distance from the feature — a *wedge*, e.g.
        ``Surface.refinement_metric(h_near, h_far, width, profile="linear")`` with
        a small ``width``. A flat-core metric (Gaussian) instead refines the whole
        core uniformly at every level, so every level has the same width.

        SBR's conforming closure re-refines the whole connected patch from any
        marked seed, so the funnel must come from the metric shape, not from
        capping seed counts (see ``node_budget``). For a 1-D feature in 2-D the
        per-level DOFs still grow (the along-feature resolution doubles each
        level); the wedge keeps the total finite and feature-concentrated.
        """
        import warnings

        # Legacy-call guard. Before 2026-07 ``mesh.adapt(metric)`` was the
        # IN-PLACE MMG remesher (now :meth:`remesh`); the nested adapt-on-top
        # returns a NEW child mesh instead, which a legacy caller would silently
        # discard. A bare call with no new-API keyword is therefore ambiguous
        # and refused rather than redirected (the return semantics differ).
        if (max_levels is None and node_budget is None and builder is None
                and adapter is None and engine is None):
            raise TypeError(
                "mesh.adapt(metric) has changed meaning: the in-place metric "
                "adaptation this call shape used to perform is now "
                "mesh.remesh(metric). mesh.adapt(...) performs nested "
                "adapt-on-top refinement and RETURNS A NEW child mesh (the "
                "base mesh is not modified) — opt in explicitly by passing "
                "any of its keywords, e.g. mesh.adapt(metric, max_levels=2) "
                "or mesh.adapt(metric, engine='nvb'), and keep the returned "
                "child."
            )
        if max_levels is None:
            max_levels = 2
        if builder is None:
            builder = "barycentric"
        if adapter is None:
            adapter = "sbr"
        if engine is None:
            # NVB is the default refinement engine (2026-07 naming ruling):
            # graded, bounded conforming closure, parallel (2D) via the
            # native uwnvb transform. In 3D the serial tagged-simplex engine
            # serves np=1; an np>1 3D call raises honestly inside the engine
            # guard (the parallel tetrahedral transform is capstone stage
            # 1c). Note engine='sbr' is NOT a 3D fallback: PETSc's SBR
            # transform handles triangles only (error 56 on tetrahedra).
            engine = "nvb"

        if adapter == "mmg":
            warnings.warn(
                "mesh.adapt(adapter='mmg') is deprecated; the in-place MMG "
                "remesher is now mesh.remesh(). Call mesh.remesh(metric) instead.",
                DeprecationWarning, stacklevel=2,
            )
            self.remesh(metric_field, verbose=verbose)
            return self
        if adapter != "sbr":
            raise ValueError(f"adapter must be 'sbr' or 'mmg', got {adapter!r}")
        if engine not in ("sbr", "nvb", "edge_split"):
            raise ValueError(
                f"engine must be 'sbr', 'nvb' or 'edge_split', got {engine!r}")
        if repair:
            # Refuse rather than silently ignore: a caller asking for repair has a
            # badly shaped mesh, and quietly returning an unrepaired one sends them
            # looking for the problem somewhere else.
            if engine != "edge_split":
                raise ValueError(
                    f"repair=True needs engine='edge_split', got {engine!r}. The "
                    f"bisection engines carry a similarity-class bound that keeps "
                    f"child quality tied to the base, so there is nothing for a "
                    f"flip pass to repair.")
            if self.dim != 2:
                raise NotImplementedError(
                    "repair=True is 2-D only. In 3-D no single flip is enough — "
                    "the operator set has to become quality-gated edge removal. "
                    "See docs/developer/design/"
                    "mesh-reconnection-and-delaunay-adapt.md")

        return self._adapt_nested(
            metric_field, max_levels=max_levels, node_budget=node_budget,
            builder=builder, engine=engine, verbose=verbose,
            relax=relax, relax_kwargs=relax_kwargs, repair=repair,
            mg_coarsening_ratio=mg_coarsening_ratio,
        )

    def _adapt_nested(self, metric_field, max_levels=2, node_budget=None,
                      builder="barycentric", engine="nvb", verbose=False,
                      relax=False, relax_kwargs=None, repair=False,
                      mg_coarsening_ratio=2.0):
        """Core nested adapt-on-top (SBR or NVB engine). See :meth:`adapt`."""
        import math
        from underworld3.utilities import custom_mg

        if self.parent is not None:
            raise NotImplementedError(
                "adapt() refines a BASE mesh; chaining adapt on an already-adapted "
                "child is not yet supported."
            )
        if getattr(self, "dm_hierarchy", None) is None or len(self.dm_hierarchy) < 2:
            raise RuntimeError(
                "Nested adapt-on-top needs a base mesh built with refinement>=1 (a "
                "dm_hierarchy of coarse levels supplies the geometric-MG tail). "
                "Build the mesh with e.g. refinement=2."
            )
        # The native uwnvb DMPlexTransform (Route B) is the parallel NVB engine:
        # in-place (co-partitioned with the parent), graded, and bit-confluent
        # serial<->parallel. It bisects triangles only, so it serves the 2D
        # path; 3D (tetrahedra) runs the serial dimension-general tagged-
        # simplex engine until the native transform adopts the tagged rule
        # (adaptivity capstone stage 1c).
        _nvbx = None
        if engine == "nvb":
            if not bool(self.isSimplex) or self.dim not in (2, 3):
                raise NotImplementedError(
                    "adapt(engine='nvb') supports 2D triangle and 3D "
                    "tetrahedral meshes."
                )
            if self.dim == 2:
                try:
                    from underworld3.utilities import _nvb_transform as _nvbx
                except ImportError:
                    _nvbx = None
                if _nvbx is None and uw.mpi.size > 1:
                    raise NotImplementedError(
                        "adapt(engine='nvb') at np>1 needs the native uwnvb "
                        "transform (underworld3.utilities._nvb_transform), "
                        "which every underworld3 build compiles (setup.py) but "
                        "this one failed to import: rebuild (./uw build), or use "
                        "engine='sbr' at np>1."
                    )
            else:
                # 3D: prefer the native driver when built (same preference
                # order as 2D); the serial cell-list engine is the np=1
                # fallback. The native driver needs the per-cell refinement
                # state seeded on the base mesh first (partition-independent
                # by construction — see write_tagged_state_label).
                try:
                    from underworld3.utilities import _nvb_transform as _nvbx
                except ImportError:
                    _nvbx = None
                if _nvbx is None and uw.mpi.size > 1:
                    raise NotImplementedError(
                        "adapt(engine='nvb') at np>1 needs the native uwnvb "
                        "transform (underworld3.utilities._nvb_transform), "
                        "which every underworld3 build compiles (setup.py) but "
                        "this one failed to import: rebuild (./uw build)."
                    )
                if _nvbx is not None:
                    from underworld3.utilities.nvb import (
                        write_tagged_state_label)
                    write_tagged_state_label(self.dm_hierarchy[-1])

        dim = self.dim
        DM_ADAPT_REFINE = 1                  # PETSc DMAdaptFlag: refine this cell

        # The metric is normalised to a single callable `eval_metric(centroids)
        # -> M`, re-evaluated at each refined level's centroids. There is only one
        # code path; the metric *kind* just decides which callable we build:
        #
        #   * a plain CALLABLE metric(centroids) -> M is used as-is;
        #   * a MeshVariable (.sym) or sympy/UWexpression is wrapped in an
        #     `uw.function.(global_)evaluate` adapter — i.e. fn.evaluate IS a
        #     callable in this framework, just the default one for a field/expr.
        #
        # The distinction is about *where the metric resolves*. The evaluate
        # adapter samples the base-mesh interpolant, so anything the field/expr
        # references (e.g. a Surface.distance P1 field, or a peaked M = 1/h²)
        # aliases across a base cell → *patchy* levels along a thin feature. A
        # callable built from EXACT geometry (Surface.refinement_metric_function)
        # instead resolves itself at the refined resolution — a clean band — and,
        # being coordinate-driven, is partition-independent (no swarm-migration
        # global_evaluate). A user callable is free to call global_evaluate itself
        # when the metric genuinely depends on a base field (e.g. |∇T| for
        # convection); use global_evaluate, not evaluate, at np>1.
        import sympy as _sympy
        metric_is_callable = (
            callable(metric_field)
            and not hasattr(metric_field, "sym")
            and not isinstance(metric_field, _sympy.Basic)
        )

        if metric_is_callable:
            def eval_metric(centroids):
                return numpy.asarray(metric_field(centroids), dtype=float).reshape(-1)
        else:
            # Wrap the field/expression as a callable over the (global_)evaluate
            # sampler — the same framework, with fn.evaluate as the adapter.
            metric_sym = getattr(metric_field, "sym", metric_field)
            _sampler = (uw.function.global_evaluate if uw.mpi.size > 1
                        else uw.function.evaluate)

            def eval_metric(centroids):
                return numpy.asarray(_sampler(metric_sym, centroids)).reshape(-1)

        def marking_metric(centroids):
            """``eval_metric``, clipped, with "nobody has cells" decided together.

            Returns ``None`` when NO rank owns cells, which the marking loops
            read as "mark nothing". The point of routing the emptiness question
            through a reduction is that the loops below then have a collective
            fact to stop on, instead of each rank deciding for itself whether
            to leave — which is the defect this replaced (#512).

            Note on what this does NOT fix. #512 describes the rank-local
            ``if cur_h.size:`` guards as skipping a collective, on the grounds
            that ``eval_metric`` is ``global_evaluate`` for a field or
            expression metric. Measured at np=2, that is not so: with one rank
            asleep for 10 s, the other's ``global_evaluate`` returned in 0.06 s,
            both for in-domain points and for points that strand outside the
            mesh entirely. It does not wait for its peers on these shapes, so a
            cell-less rank skipping it does not hang. The guards are routed
            through here for uniformity with the stop below, not because they
            were hanging.
            """

            # mpi4py allreduce defaults to MPI.SUM, as at the collective stop
            # further down.
            if uw.mpi.comm.allreduce(int(centroids.shape[0])) == 0:
                return None

            return numpy.clip(eval_metric(centroids), 1e-30, None)

        def budget_cut(sel, M, centroids):
            """The ``node_budget`` cells of highest metric among the candidates
            ``sel``, over the whole mesh. Collective when a budget is set.

            One budget for the mesh, not one per rank: cut per rank, P ranks
            marked up to P budgets, and which cells depended on the seams
            (#1122). Ties go to the smaller centroid, which no partition moves.
            """
            if node_budget is None:
                return sel
            from underworld3.utilities import edge_split
            return sel[edge_split.top_over_ranks(M[sel], centroids[sel], node_budget)]

        def cell_geometry(dm):
            """Per-cell centroid and size for every cell of a simplicial DM.

            A simplex centroid is the vertex mean and its volume is
            |det(edge vectors)|/dim!, so h = (dim!·vol)^(1/dim) reduces to
            |det|^(1/dim) — one vectorised det over the cell list. (The
            per-cell petsc4py ``computeCellGeometryFVM`` calls this replaces
            dominated the marking cost at bisection depth ≥ 3.)
            """
            cs, ce = dm.getHeightStratum(0)
            n = ce - cs
            if n == 0:
                return numpy.empty((0, self.cdim)), numpy.empty(0), cs
            vS, vE = dm.getDepthStratum(0)
            verts = numpy.empty((n, dim + 1), dtype=numpy.int64)
            for i, c in enumerate(range(cs, ce)):
                verts[i] = [p for p in dm.getTransitiveClosure(c)[0]
                            if vS <= p < vE]
            X = dm.getCoordinatesLocal().array.reshape(-1, self.cdim)[
                verts - vS]
            e = X[:, 1:, :] - X[:, :1, :]
            if self.cdim == dim:
                vol_scaled = numpy.abs(numpy.linalg.det(e))
            else:                        # manifold: Gram determinant
                G = e @ e.transpose(0, 2, 1)
                vol_scaled = numpy.sqrt(numpy.abs(numpy.linalg.det(G)))
            return X.mean(axis=1), vol_scaled ** (1.0 / dim), cs

        # Analytic boundary surfaces to snap each generation onto. New
        # boundary vertices are CHORD midpoints, so without snapping the
        # boundary geometry of a curved domain stays frozen at base
        # resolution no matter how deep the refinement. Per the 2026-07
        # round-3b ruling, EVERY generation snaps (not just the returned
        # child): each intermediate level is a valid mesh in its own
        # right — extractable for solvers — and the metric marks on true
        # geometry. On plane surfaces (boxes) the chord midpoint already
        # lies in the plane, so the snap is exactly a no-op and the flat
        # confluence gates are untouched.
        # NOTE: surfaces must be disjoint or intersect only where each
        # projection is an exact no-op (concentric radial pairs; orthogonal
        # planes, whose corner vertices are fixed points of both). Sequential
        # restore does not converge to the intersection of two CURVED
        # surfaces — junction handling as in boundary_slip is a follow-up
        # for the day such a mesh registers surfaces.
        _snap_surfs = [s for s in dict(self.bounding_surfaces).values()
                       if getattr(s, "kind", None) in ("radial", "plane")
                       and not getattr(s, "is_free", False)]

        def snap_level_boundaries(dm):
            if not _snap_surfs:
                return
            from underworld3.meshing.smoothing import _pinned_mask

            def sync_mask(mask):
                # In 3D a boundary-edge midpoint can live on a rank whose
                # only cells containing it are INTERIOR members of the
                # edge's star — that rank sees no labelled face and would
                # skip the snap the face-owning rank applies, leaving one
                # global vertex with two coordinates. Reduce the mask over
                # the point SF (ADD ≡ logical-or here) so every rank
                # holding the vertex agrees; pre-snap coordinates are
                # rank-consistent and restore is a pure function of them,
                # so a consistent mask gives a consistent snap.
                if uw.mpi.size == 1:
                    return mask
                from underworld3.meshing.smoothing.graph import (
                    _build_scalar_dm)
                dm_s = _build_scalar_dm(dm)
                lvec = dm_s.createLocalVector()
                gvec = dm_s.createGlobalVector()
                lvec.array[:] = mask.astype(float)
                dm_s.localToGlobal(lvec, gvec, addv=True)
                dm_s.globalToLocal(gvec, lvec)
                out = numpy.asarray(lvec.array) > 0.5
                lvec.destroy(); gvec.destroy(); dm_s.destroy()
                return out

            vec = dm.getCoordinatesLocal()
            arr = vec.array.reshape(-1, self.cdim)
            pre = arr.copy()
            snapped_any = numpy.zeros(arr.shape[0], dtype=bool)
            for s in _snap_surfs:
                mask = sync_mask(_pinned_mask(dm, (s.label,)))
                if mask.any():
                    arr[mask] = s.restore(arr[mask])
                    snapped_any |= mask
            dm.setCoordinatesLocal(vec)
            # A snap moves boundary vertices by the chord sagitta
            # (~h²/8R); on a base coarse enough that h ≈ R this could
            # invert a sliver silently. Fail loudly instead: no cell
            # incident to a snapped vertex may flip orientation.
            flipped = 0
            if snapped_any.any():
                cs_, ce_ = dm.getHeightStratum(0)
                vS_, vE_ = dm.getDepthStratum(0)
                for c in range(cs_, ce_):
                    vs = [p - vS_ for p in dm.getTransitiveClosure(c)[0]
                          if vS_ <= p < vE_]
                    if not any(snapped_any[v] for v in vs):
                        continue
                    e0 = pre[vs[1:]] - pre[vs[0]]
                    e1 = arr[vs[1:]] - arr[vs[0]]
                    if (numpy.sign(numpy.linalg.det(e0))
                            != numpy.sign(numpy.linalg.det(e1))):
                        flipped += 1

            # The count is rank-local, so the REDUCTION must be reached
            # unconditionally: a rank whose partition holds no vertex on a
            # registered surface has an all-False `snapped_any`, and guarding
            # the reduction on it starves the peers that are already in it
            # (#627).
            if uw.mpi.size > 1:
                from mpi4py import MPI as _MPI
                flipped = uw.mpi.comm.allreduce(flipped, op=_MPI.SUM)
            if flipped:
                raise RuntimeError(
                    f"adapt: snapping boundary vertices to the analytic "
                    f"surfaces inverted {flipped} cell(s) — the base mesh "
                    "is too coarse for the boundary curvature (chord "
                    "sagitta ~ cell size). Refine the base mesh or adapt "
                    "without registered bounding surfaces.")

        # Refine from the mesh's current geometry. A move keeps the finest
        # hierarchy level in step with mesh.dm (#1037), so it is the geometry
        # the child is refined from, and the cached multigrid tail is re-wrapped
        # to match (_coarse_level_meshes).
        base_finest = self.dm_hierarchy[-1]

        markers_per_level = []
        # relax=True is the RECOMMENDED default: relax once, at the end.
        # relax="per-generation" relaxes inside the refinement loop instead.
        # Both measure better than no relaxation and neither dominates the
        # other across the properties we care about (element quality, size
        # uniformity along the feature, and refinement leakage away from
        # it), so this is a genuine choice rather than a ranking.
        if relax in (False, None):
            _relax_mode = None
        elif relax is True:
            _relax_mode = "end"
        elif str(relax).lower().replace("_", "-") in ("end", "at-end"):
            _relax_mode = "end"
        elif str(relax).lower().replace("_", "-") in ("per-generation",
                                                      "generation"):
            _relax_mode = "per-generation"
        else:
            raise ValueError(
                f"adapt(relax={relax!r}); use True (relax once at the end, "
                f"the recommended default), 'per-generation' (relax inside "
                f"the refinement loop) or False.")

        # The metric handed to the relaxation, resolved ONCE. A callable
        # (numpy) metric cannot go to the mover, so those relax in the pure
        # shape frame at fixed size; a sympy / MeshVariable metric gives the
        # ideal-metric frame. NB `relax` is a MODE, never a metric.
        _relax_metric = None if callable(metric_field) else metric_field

        def _relax_generation(engine_obj, carry, rcarry):
            """Relax THIS generation in place INSIDE the refinement engine.

            The engine's own coordinates feed the next generation's marking
            and its next midpoints, so a relaxation that only touched the
            exported DM would be discarded by the following generation (the
            same reason the boundary snap is applied inside the engine).

            Coordinates are matched by POSITION, not by index: ``to_dm``
            goes through ``createFromCellList`` and PETSc renumbers the
            vertices. The match is exact because it is taken before
            anything moves.
            """
            _dmg = engine_obj.to_dm(boundaries=carry, regions=rcarry,
                                    comm=self.dm.comm)
            _mg = Mesh(_dmg, simplex=self.dm.isSimplex(),
                       coordinate_system_type=(
                           self.CoordinateSystem.coordinate_type),
                       qdegree=self.qdegree, boundaries=self.boundaries,
                       verbose=False)
            _cd = _mg.cdim
            _pre = numpy.ascontiguousarray(
                _mg.dm.getCoordinatesLocal().array.reshape(-1, _cd))
            _src = numpy.ascontiguousarray(
                numpy.asarray([numpy.asarray(c, dtype=float)
                               for c in engine_obj.coords]))
            # EXACT identification: the DM was built from these very
            # coordinates, so byte equality is the correct test. No spatial
            # index, no tolerance, no nearest-neighbour guess.
            _key = {row.tobytes(): i for i, row in enumerate(_src)}
            _idx = numpy.asarray([_key[row.tobytes()] for row in _pre],
                                 dtype=numpy.int64)
            _mg.relax(_relax_metric, **(relax_kwargs or {}))
            _post = _mg.dm.getCoordinatesLocal().array.reshape(-1, _cd)
            for _k, _i in enumerate(_idx):
                engine_obj.coords[_i] = _post[_k]

        level_dms = []                       # one DM per refinement level
        # Nested (topological) MG prolongations, one per refinement generation.
        # `from_dm` numbers engine vertices as `DM point - vS`, so the base map
        # is that offset; each generation's map comes back from `to_dm`.
        _nested_Ps = []
        _nested_parent_cells = []
        # per pass: whether a repair flipped a cell (a global count, so the same on
        # every rank); no span through such a pass has a cell-parent map (#961)
        _repaired_passes = []
        _vS0, _vE0 = base_finest.getDepthStratum(0)
        _coarse_vmap = {i: _vS0 + i for i in range(_vE0 - _vS0)}

        if engine == "nvb" and _nvbx is not None:
            # Native uwnvb DMPlexTransform. Each pass marks the cells whose current
            # size still exceeds the metric target and bisects them once (with the
            # bounded newest-vertex conforming closure); the transform is in-place so
            # the output stays co-partitioned with the parent and carries the
            # boundary/region labels forward automatically. A single bisection halves
            # the cell volume (h shrinks by 2^(1/dim)), so one isotropic-equivalent
            # max_levels is dim bisection passes.
            current_dm = base_finest             # base finest, current geometry
            n_gen = dim * max_levels
            for level in range(n_gen):
                centroids, cur_h, cs = cell_geometry(current_dm)
                M = marking_metric(centroids)
                if M is not None and cur_h.size:
                    h_target = 1.0 / numpy.sqrt(M)
                    sel = numpy.where(cur_h > h_target)[0]
                else:
                    sel = numpy.empty(0, dtype=int)   # rank owns no cells this level
                if M is not None:
                    sel = budget_cut(sel, M, centroids)

                # Collective stop: refine while ANY rank still has cells to split
                # (a rank with none may still bisect via the cross-rank closure).
                # mpi4py allreduce defaults to MPI.SUM.
                if uw.mpi.comm.allreduce(int(sel.size)) == 0:
                    if verbose:
                        uw.pprint(0, f"[adapt] nvb pass {level}: nothing to refine")
                    break

                marked = [int(cs + j) for j in sel]
                markers_per_level.append(marked)
                d = current_dm.clone()
                d.createLabel("adapt")
                lab = d.getLabel("adapt")
                lab.setDefaultValue(0)
                for cidx in marked:
                    lab.setValue(cidx, DM_ADAPT_REFINE)
                _coarse_for_P = current_dm
                current_dm = _nvbx.refine(d, "adapt")
                # Capture the exact parent/child prolongation NOW, in the one
                # window where the coordinates are still pristine: the snap
                # below moves boundary midpoints off their parent edges, and
                # relaxation moves everything, after which the relation can no
                # longer be recovered by matching. See #425.
                from underworld3.utilities.nvb import (
                    nested_prolongation_from_dms as _nested_from_dms,
                    nested_cell_parents as _nested_parents)
                _vP = _nested_from_dms(_coarse_for_P, current_dm)
                _nested_Ps.append(_vP)
                # Parent CELL map as well: with it a fine DOF's weights are the
                # coarse basis evaluated inside its parent, which is exact at
                # ANY degree — the vertex map alone only covers P1. (#425)
                _nested_parent_cells.append(
                    None if _vP is None
                    else _nested_parents(_coarse_for_P, current_dm, _vP))
                snap_level_boundaries(current_dm)
                if _relax_mode == "per-generation":
                    # Relax THIS generation before the next one marks from it:
                    # the moved coordinates are what the next pass measures and
                    # bisects, which is the whole point of relaxing in the loop
                    # rather than once at the end. A clone keeps the plex
                    # numbering, so the coordinate vectors align index-for-index
                    # and no positional matching is needed.
                    _mg = Mesh(current_dm.clone(),
                               simplex=self.dm.isSimplex(),
                               coordinate_system_type=(
                                   self.CoordinateSystem.coordinate_type),
                               qdegree=self.qdegree,
                               boundaries=self.boundaries, verbose=False)
                    _mg.relax(_relax_metric, **(relax_kwargs or {}))
                    current_dm.setCoordinatesLocal(
                        _mg.dm.getCoordinatesLocal())
                level_dms.append(current_dm)
                if verbose:
                    fs, fe = current_dm.getHeightStratum(0)
                    uw.pprint(0, f"[adapt] nvb pass {level}: marked {len(marked)} "
                                 f"-> {fe - fs} cells (rank-local)")
            if not level_dms:
                current_dm = base_finest.clone()
        elif engine == "edge_split":
            # Longest-edge refinement with NO conforming closure: splitting an
            # edge divides every cell incident on it at the same new vertex, so
            # there is no hanging node to repair and refinement cannot escape the
            # marked region. Marking is on the cell DIAMETER, not (dim!·vol)^(1/dim)
            # — for bisection the two shrink together, but this engine shortens
            # the longest edge directly and the volume proxy would report the
            # target met while the mesh is still coarse across the feature.
            from underworld3.utilities import edge_split
            # Independence caps a pass (no cell may carry two split edges), so a
            # generation satisfies only some marked cells and the loop re-marks.
            # 3D needs more passes than 2D: an edge is shared by more cells there,
            # so fewer edges are independent per pass.
            n_pass = 8 * dim * max_levels
            current_dm = base_finest
            _size_of_dm = {}
            for level in range(n_pass):
                centroids, _proxy_h, cs = cell_geometry(current_dm)
                # The topology tables are read ONCE per pass and shared
                # with the split — the per-cell closure walk is the
                # loop's dominant cost and was paid twice (#610). The
                # metric goes through marking_metric: the "nobody has
                # cells" verdict is COLLECTIVE (rank-local branching on
                # the raw metric is the np>1 deadlock class).
                _edge_tables = None
                diameter = numpy.empty(0)
                M = marking_metric(centroids)
                if M is not None and centroids.shape[0]:
                    h_target = 1.0 / numpy.sqrt(M)
                    diameter, _edge_tables = edge_split.cell_diameters(
                        current_dm, return_tables=True)
                    sel = numpy.where(diameter > h_target)[0]
                else:
                    sel = numpy.empty(0, dtype=int)   # rank owns no cells
                if M is not None:
                    sel = budget_cut(sel, M, centroids)
                    # The marking pass has just measured this dm, and the MG
                    # level selection sizes each generation from the same
                    # diameters, so the size is taken here rather than by
                    # re-walking every level's topology. Collective: a rank
                    # with no cells joins with none.
                    _size_of_dm[id(current_dm)] = edge_split.resolved_cell_size(
                        current_dm, diameters=diameter)

                marked = [int(cs + j) for j in sel]
                _coarse_for_P = current_dm
                current_dm, n_split = edge_split.bisect_longest_edges(
                    current_dm, marked, tables=_edge_tables)
                # n_split is global, so this stop is collective without a further
                # reduction — a rank with nothing marked still enters the split.
                if n_split == 0:
                    if verbose:
                        uw.pprint(0, f"[adapt] edge_split pass {level}: "
                                     f"nothing to refine")
                    break
                markers_per_level.append(marked)
                # Every inserted vertex is the exact float midpoint of a parent
                # edge, so the exact parent/child prolongation applies unchanged.
                # Capture it BEFORE the snap and any relaxation move it out of
                # reach of coordinate matching (#425).
                from underworld3.utilities.nvb import (
                    nested_prolongation_from_dms as _nested_from_dms,
                    nested_cell_parents as _nested_parents)
                _vP = _nested_from_dms(_coarse_for_P, current_dm)
                _nested_Ps.append(_vP)
                if repair:
                    # Reconnection repairs the cells the split left thin. It
                    # rebuilds the DM on the SAME point chart, so the vertex
                    # prolongation just captured stays valid (a P1 section numbers
                    # DOFs from the point numbering, which is preserved) — but the
                    # cell-parent map does not: a flipped cell can straddle two
                    # coarse cells, so the any-degree transfer has to fall back to
                    # the geometric builder.
                    from underworld3.utilities import reconnect
                    current_dm, n_flips = reconnect.flip_to_reduce_max_angle(
                        current_dm)
                    _nested_parent_cells.append(None)
                    _repaired_passes.append(n_flips > 0)
                    if verbose:
                        uw.pprint(0, f"[adapt] edge_split pass {level}: repaired "
                                     f"with {n_flips} flip(s)")
                else:
                    # Parent maps are DEFERRED to the retained MG levels:
                    # the subsampler discarded every per-pass map whose
                    # span was more than one pass, so building ~76 of
                    # them to keep 3-4 was almost entirely wasted work —
                    # and the retained multi-pass spans now get EXACT
                    # parents from the composed vertex transfer instead
                    # of falling back to the geometric builder.
                    _nested_parent_cells.append(None)
                    _repaired_passes.append(False)
                snap_level_boundaries(current_dm)
                if _relax_mode == "per-generation":
                    _mg = Mesh(current_dm.clone(),
                               simplex=self.dm.isSimplex(),
                               coordinate_system_type=(
                                   self.CoordinateSystem.coordinate_type),
                               qdegree=self.qdegree,
                               boundaries=self.boundaries, verbose=False)
                    _mg.relax(_relax_metric, **(relax_kwargs or {}))
                    current_dm.setCoordinatesLocal(
                        _mg.dm.getCoordinatesLocal())
                level_dms.append(current_dm)
                if verbose:
                    fs, fe = current_dm.getHeightStratum(0)
                    uw.pprint(0, f"[adapt] edge_split pass {level}: split "
                                 f"{n_split} edge(s) -> {fe - fs} cells "
                                 f"(rank-local)")
            else:
                # Ran out of passes with cells still coarser than the metric.
                # Silence here would look like a satisfied size field.
                uw.pprint(0, f"[adapt] edge_split: stopped at the {n_pass}-pass "
                             f"cap with the metric not yet satisfied; raise "
                             f"max_levels if the feature needs to be finer.")
            if not level_dms:
                current_dm = base_finest.clone()
        elif engine == "nvb":
            # Serial cell-list engines: the slot-based NVBMesh in 2D (until
            # the native transform adopts the tagged rule — capstone stage
            # 1e) and the dimension-general TaggedBisectionMesh in 3D. The
            # refinement-edge state propagates parent→child across
            # generations, preserving the similarity-class (shape-regularity)
            # bound. A bisection halves the cell volume, so h shrinks by
            # 2^(1/dim) per generation and one isotropic-equivalent
            # ``max_levels`` is dim generations.
            from underworld3.utilities.nvb import (NVBMesh, TaggedBisectionMesh,
                                                   nested_prolongation)
            _Engine = TaggedBisectionMesh if self.dim == 3 else NVBMesh
            carry = [(b.name, b.value) for b in self.boundaries
                     if b.name not in ("Null_Boundary", "All_Boundaries")]
            rcarry = ([(r.name, r.value) for r in self.regions]
                      if self.regions is not None else [])
            nvb = _Engine.from_dm(base_finest, boundaries=carry,
                                  regions=rcarry)
            n_gen = dim * max_levels
            for level in range(n_gen):
                # Rank-local marking and a rank-local break, deliberately: this
                # is the pure-Python cell-list engine, reached only when the
                # native uwnvb transform is absent, and that combination raises
                # NotImplementedError at np>1 further up. It is serial by
                # construction, so the collective discipline the other engines
                # need here (#512) has nothing to protect. Port it before
                # porting this loop.
                centroids, cur_h, cids = nvb.centroids_h()
                M = numpy.clip(eval_metric(centroids), 1e-30, None)
                h_target = 1.0 / numpy.sqrt(M)
                sel = numpy.where(cur_h > h_target)[0]
                if sel.size == 0:
                    if verbose:
                        uw.pprint(0, f"[adapt] nvb gen {level}: nothing to refine")
                    break
                sel = budget_cut(sel, M, centroids)   # serial path (see above)
                marked = [int(cids[j]) for j in sel]
                markers_per_level.append(marked)
                _n_coarse_verts = len(nvb.coords)   # before this generation
                nvb.refine(set(marked))
                # Snap INSIDE the engine: its own coordinates feed the next
                # generation's marking AND the next midpoints, so snapping
                # only the exported DM would leave the engine's geometry on
                # the chords.
                if _snap_surfs:
                    _val2surf = {v: s for s in _snap_surfs
                                 for (nm, v) in carry if nm == s.label}
                    _sv = {}
                    for _fkey, _val in nvb.facet_label.items():
                        _s = _val2surf.get(_val)
                        if _s is not None:
                            _sv.setdefault(id(_s), (_s, set()))[1].update(_fkey)
                    for _s, _vs in _sv.values():
                        _idx = numpy.fromiter(_vs, dtype=numpy.int64)
                        _snapped = _s.restore(
                            numpy.array([nvb.coords[i] for i in _idx]))
                        for _k, _i in enumerate(_idx):
                            nvb.coords[_i] = _snapped[_k]
                if _relax_mode == "per-generation":
                    _relax_generation(nvb, carry, rcarry)
                _gen_dm = nvb.to_dm(boundaries=carry, regions=rcarry,
                                    comm=self.dm.comm)
                level_dms.append(_gen_dm)
                # Record the EXACT prolongation for this generation while the
                # engine still knows the parent/child relation. Built from
                # `edge2mid`, not by point location, so it is full rank by
                # construction and survives any later node motion (relax /
                # snap / deformation). See design/nested-vs-geometric-mg-transfers.
                _vSg, _vEg = _gen_dm.getDepthStratum(0)
                _fine_map = dict(nvb.dm_vertex_of_engine)
                _nested_Ps.append(nested_prolongation(
                    nvb, _coarse_vmap, _fine_map, _n_coarse_verts,
                    _vSg, _vEg - _vSg))
                _coarse_vmap = _fine_map
                if verbose:
                    uw.pprint(0, f"[adapt] nvb gen {level}: marked {len(marked)} "
                                 f"-> {len(nvb.cells)} cells")
            current_dm = level_dms[-1] if level_dms else base_finest.clone()
        else:
            current_dm = base_finest             # base finest, current geometry
            for level in range(max_levels):
                centroids, cur_h, cs = cell_geometry(current_dm)

                # Metric M = 1/h_target² at the cell centroids (parent field).
                # A callable is evaluated directly on the centroids; a field/expr
                # goes through global_evaluate (parallel) or evaluate (serial).
                M = marking_metric(centroids)
                if M is None:
                    break                     # no rank has cells: leaving together

                if cur_h.size:
                    h_target = 1.0 / numpy.sqrt(M)
                    refine = numpy.where(cur_h > h_target)[0]
                else:
                    refine = numpy.empty(0, dtype=int)

                # Collective stop. `refine.size == 0` is a rank-local fact: this
                # rank's cells are all fine enough, which says nothing about its
                # peers'. Breaking on it alone takes the rank out of the loop for
                # good while the others go round again into the DM refinement,
                # which IS collective — so the job hangs, and not latently.
                # Measured at np=2 with a callable metric demanding h=0.01 inside
                # r<0.15 of one corner and nothing elsewhere: the rank holding no
                # corner cells left at the first level and `mpirun` reached its
                # timeout with neither rank returning. See test_0873.
                if uw.mpi.comm.allreduce(int(refine.size)) == 0:
                    if verbose:
                        uw.pprint(0, f"[adapt] level {level}: no cells need refinement")
                    break

                refine = budget_cut(refine, M, centroids)

                cell_ids = [int(cs + j) for j in refine]
                markers_per_level.append(cell_ids)
                if verbose:
                    uw.pprint(0, f"[adapt] level {level}: refining {len(cell_ids)} "
                                 f"of {ncells} cells")
                current_dm = custom_mg.sbr_refine(current_dm, cell_ids)
                snap_level_boundaries(current_dm)
                level_dms.append(current_dm)

        if verbose:
            base_n = base_finest.getHeightStratum(0)
            fin_n = current_dm.getHeightStratum(0)
            uw.pprint(0, f"[adapt] base finest {base_n[1]-base_n[0]} -> "
                         f"child {fin_n[1]-fin_n[0]} cells "
                         f"({len(markers_per_level)} {engine} level(s))")

        # Wrap the refined finest as the child mesh (on-rank; no redistribute).
        # With every cell on one rank the DM reads as not distributed and the
        # constructor would distribute it afresh, unnesting it from its
        # levels (#1319): the partition is kept.
        child = Mesh(
            current_dm.clone(),
            simplex=self.dm.isSimplex(),
            coordinate_system_type=self.CoordinateSystem.coordinate_type,
            qdegree=self.qdegree,
            boundaries=self.boundaries,
            verbose=False,
            _preserve_partition=True,
        )

        if _relax_mode == "end":
            # A sympy/MeshVariable metric gives the ideal-metric frame (the
            # metric sets size); a plain callable cannot be handed to the
            # mover, so those fall back to pure shape repair at fixed size.
            child.relax(_relax_metric, **(relax_kwargs or {}))

        # Lineage (parent/child DAG) and mesh-owned custom-P hierarchy.
        child.parent = self
        child._relationship_kind = "refinement"
        child.regions = self.regions
        child._parent_mesh_version = self._mesh_version
        child._inherit_rotation_modes(self)
        # Markers per refinement level (in each level's cell numbering) — the
        # checkpoint-by-marker payload (design only; storage is a follow-up).
        child._adapt_markers = markers_per_level
        child._adapt_engine = engine
        # One multigrid level per DOUBLING OF RESOLUTION, not one per engine
        # pass. This has to happen BEFORE the prolongations are recorded on the
        # child: custom_mg indexes that list BY LEVEL, so a per-pass list against
        # a subsampled hierarchy lines the transfers up against the wrong levels.
        if level_dms:
            level_dms, _nested_Ps, _nested_parent_cells = self._subsample_mg_levels(
                base_finest, level_dms, _nested_Ps, _nested_parent_cells,
                ratio=mg_coarsening_ratio, verbose=verbose,
                resolution_hint=(_size_of_dm if engine == "edge_split"
                                 else None),
                repaired=_repaired_passes)

        # Exact per-generation prolongations when the engine could supply them
        # (cell-list path). Empty for the native transform path, which falls
        # back to the geometric builder. See #425.
        child._adapt_prolongation = _nested_Ps
        child._adapt_parent_cells = _nested_parent_cells
        # Mesh-owned custom-P geometric-MG tail: the tail is
        #   [base L0 … base finest]  +  [refine level 1 … refine level n-1]
        # and the solver appends its own mesh (the finest level = child). Each
        # intermediate level is wrapped here (transient, lives on the child); the
        # static base levels reuse the parent's cached wraps. (NVB snapshots and
        # SBR levels are both just coordinate sets — the custom-P transfers are
        # coordinate-based, so the hierarchy is engine-agnostic.)
        intermediate = [
            self._wrap_coarse_level(d) for d in level_dms[:-1]
        ]
        # A mesh that is ITSELF a child — an adapt child, or one carrying a
        # conforming surface — owns its tail; `dm_hierarchy` for such a mesh holds
        # only its own DM, so reading it here discards every level below and
        # leaves a two-level hierarchy calling itself multigrid. Tested with
        # `is not None`: an empty own-tail is still an own-tail.
        own_tail = getattr(self, "_custom_mg_coarse_meshes", None)
        coarse_tail = (list(own_tail) + [self]) if own_tail is not None \
            else self._coarse_level_meshes()
        child._custom_mg_coarse_meshes = coarse_tail + intermediate
        child._custom_mg_builder = builder

        self._registered_children.add(child)
        return child

    _MG_RATIO_SLACK = 0.9      # a step of 1.92 counts as a doubling

    def _subsample_mg_levels(self, base_finest, level_dms, nested_Ps,
                             nested_parent_cells, ratio=2.0, verbose=False,
                             resolution_hint=None, repaired=None):
        """Keep one multigrid level per DOUBLING OF RESOLUTION, not one per pass.

        A refinement engine takes as many passes as it needs to reach the size
        the metric asks for — independence caps how many edges one pass may
        split, and a conforming closure cascades — so a pass is an implementation
        detail of *reaching* a size, while a multigrid level is a *coarsening
        ratio*. Recording one level per pass conflates them, and the tail of the
        iteration becomes levels that coarsen nothing: measured, ``edge_split``
        produced ten levels whose last three grew the mesh by 4 %, 1 % and 0.7 %,
        each costing a full Galerkin RAP and smoother sweep for no correction,
        and that hierarchy stopped SolCx converging at all.

        **The measure is resolution, not element count.** Under adapt-on-top the
        mesh only grows where the feature is, so a genuine halving of `h` shows up
        as a global cell-count ratio near 1: measured on a thin band, NVB grew the
        mesh by 1.06-1.11x per generation while the in-band `h` went 0.125 ->
        0.0626 -> 0.0313 -> 0.0157. A count-based rule keeps nothing and collapses
        the hierarchy; the whole-mesh median `h` is likewise flat and useless. So
        the resolution of the refined region is what decides a level.

        **The measure belongs to the mesh, not to its partition.** It is one
        percentile over every rank's cells together
        (:func:`edge_split.resolved_cell_size`), so the generations kept do
        not depend on how the cells are dealt out.

        The exact per-generation prolongations are COMPOSED across the generations
        a level skips, so the recorded transfer stays exact rather than falling
        back to the geometric builder.

        A level's parent-cell map survives only if that level is ONE generation.
        A composed span crosses several, so a cell no longer has a single parent
        and the any-degree transfer has to fall back to the geometric builder —
        but that is a property of the individual level, not of the call. Dropping
        every map whenever any subsampling happened discards maps that are still
        valid, and it tautologised the test that told ``repair=True`` from
        ``repair=False``.
        """
        from underworld3.utilities import edge_split

        def resolution(dm):
            """The size of the cells this level actually resolves with.

            A caller that already measured a dm during its own pass loop
            supplies the size through ``resolution_hint`` instead of paying a
            second topology walk. Every rank holds the same keys.
            """
            if resolution_hint is not None and id(dm) in resolution_hint:
                return resolution_hint[id(dm)]
            return edge_split.resolved_cell_size(dm)

        # An engine lands near the target, not on it (1.92, 1.97, 2.19 measured),
        # so the test is against a slightly slack ratio; without it a 1.99 step is
        # rejected and two real levels fuse into one.
        threshold = ratio * self._MG_RATIO_SLACK
        h_ref = resolution(base_finest)
        keep = []
        for i, dm in enumerate(level_dms):
            h = resolution(dm)
            if h <= h_ref / threshold:
                keep.append(i)
                h_ref = h
        # The finest generation IS the child, so it is always a level. If the
        # level below it is within `ratio`, that level is a near-duplicate of the
        # child rather than a coarsening of it, and REPLACING it is right —
        # appending would reintroduce exactly the pair this routine exists to
        # remove (measured: a last ratio of 1.04).
        last = len(level_dms) - 1
        if not keep:
            keep = [last]
        elif keep[-1] != last:
            if resolution(level_dms[keep[-1]]) <= resolution(level_dms[last]) * threshold:
                keep[-1] = last
            else:
                keep.append(last)

        composed, parent_cells = [], []
        start = 0
        level_coarse = base_finest
        for i in keep:
            span = [P for P in nested_Ps[start:i + 1]]
            if any(P is None for P in span) or not span:
                composed.append(None)
            elif len(span) == 1:
                composed.append(span[0])
            else:
                # x_fine = P_i ... P_start x_coarse, so the product runs
                # fine-most first.
                M = span[0]
                for P in span[1:]:
                    M = _compose_prolongations(P, M)
                composed.append(M)
            # The parent-cell map, for the RETAINED pair only. A map the
            # engine recorded per pass (a single-pass span) is used as
            # recorded; otherwise it is derived from the composed vertex
            # transfer — nested_cell_parents is topological through the
            # transfer, and a descendant's referenced coarse vertices are
            # all corners of its ancestor at any depth, so multi-pass
            # spans now carry exact parents instead of None.
            recorded = (nested_parent_cells[i]
                        if i == start and i < len(nested_parent_cells)
                        else None)
            # A repair flips cells after the split, so a fine cell can straddle two
            # coarse cells; the map is then dropped for the whole span, on every
            # rank. Deriving it anyway found a parent wherever the local flips
            # happened not to straddle, so ranks disagreed (#961).
            if repaired is not None and any(repaired[start:i + 1]):
                parent_cells.append(None)
            elif recorded is not None:
                parent_cells.append(recorded)
            elif composed[-1] is not None:
                from underworld3.utilities.nvb import (
                    nested_cell_parents as _parents_of)
                parent_cells.append(
                    _parents_of(level_coarse, level_dms[i], composed[-1]))
            else:
                parent_cells.append(None)
            level_coarse = level_dms[i]
            start = i + 1

        if verbose:
            uw.pprint(f"[adapt] {len(level_dms)} engine pass(es) -> "
                      f"{len(keep)} multigrid level(s) "
                      f"(kept {keep}, one per {ratio:.2g}x in h)")
        return [level_dms[i] for i in keep], composed, parent_cells

    def remesh(self, metric_field, verbose=False):
        r"""
        Re-mesh (regenerate) the discretization in place from a metric field.

        This is the **MMG / topology-changing** remesher: it regenerates the
        mesh in place (cells are created/destroyed and the partition may change),
        automatically transferring all attached MeshVariables, updating Surfaces,
        and marking Solvers for rebuild on their next solve() call.

        .. warning::
           ``remesh`` is an **external opt-in**. It needs a PETSc built with the
           mmg remesher (``--download-mmg``, and ``--download-parmmg`` for
           parallel), which the conda-forge PETSc does not have, and no internal
           path, default or test set depends on it. Its reach is limited: mmg
           remeshes in serial in 2-D and 3-D, and parmmg in parallel in 3-D only,
           so a 2-D mesh cannot be remeshed in parallel this way.

        The supported ways to change a mesh's resolution need no extra build:
        :meth:`adapt`, which refines on top of the static base and **returns a
        refined child** with a parent/child geometric-MG hierarchy, in 2-D and
        3-D and in parallel; node redistribution
        (:func:`underworld3.meshing.node_redistribution`), which moves the nodes
        to follow a metric with the topology and partition kept; and
        :meth:`deform`. ``remesh`` is the in-place, redistributing path for when
        the cells themselves must be regenerated.

        This method was formerly called ``adapt``; ``adapt`` now performs the
        nested SBR adapt-on-top.

        Parameters
        ----------
        metric_field : MeshVariable
            A scalar MeshVariable containing metric values (1/h² where h is
            target edge length). Larger values mean finer mesh (smaller elements).
            Use Surface.refinement_metric() to create this field from distance.
        verbose : bool, optional
            If True, print progress and statistics during adaptation.

        Notes
        -----
        The adaptation is PETSc's ``DMAdaptMetric`` with the mmg (serial) or
        parmmg (parallel, 3-D) backend; without one it raises and says so.

        **What happens automatically:**

        - MeshVariables are interpolated to the new mesh
        - Surfaces recompute their distance fields
        - Swarms are marked as stale (particle-element associations invalidated)
        - Solvers are marked for rebuild (happens lazily on next solve())

        Examples
        --------
        >>> # Define metric from fault distance
        >>> metric = uw.discretisation.MeshVariable("H", mesh, 1)
        >>> # Smaller H near fault, larger far away
        >>> metric.data[:, 0] = 0.01 + 0.09 * fault.distance_from(mesh.X.coords)
        >>> mesh.remesh(metric, verbose=True)
        >>> stokes.solve()  # Solver rebuilds automatically
        """
        import underworld3 as uw
        from underworld3 import adaptivity

        # Store old state for transfer
        old_dm = self.dm

        # Notify surfaces (their variable proxies go stale); their distance
        # fields are reinitialized with all other variables and refilled below
        for surface_ref in list(self._registered_surfaces):
            surface = surface_ref() if callable(surface_ref) else surface_ref
            if surface is not None:
                if hasattr(surface, '_on_mesh_adapted'):
                    if verbose:
                        print(f"[{uw.mpi.rank}] Notifying surface '{surface.name}' (marking proxies stale)...", flush=True)
                    surface._on_mesh_adapted(self)

        # Capture all user-supplied variables for reinitialization on the new mesh.
        # The metric field is included — it's a user-created variable that may
        # have external references and be reused in subsequent adaptation cycles.
        old_vars_data = {}
        for var_name, var in self._vars.items():
            if var is not None:
                old_vars_data[var_name] = var

        # Stack boundary labels for adaptation
        adaptivity._dm_stack_bcs(self.dm, self.boundaries, "CombinedBoundaries")

        # Create cell region label if regions exist — this tells MMG to
        # preserve the interface between regions during adaptation
        rgLabel_name = None
        if self.regions is not None:
            depth_label = self.dm.getLabel("depth")
            cell_is = depth_label.getStratumIS(self.dim)
            # TODO(BUG): rank-local. A rank holding no cells skips this branch,
            # so it neither creates _CellRegions_ nor sets rgLabel_name, while
            # the others pass rgLabel="_CellRegions_" to adaptMetric. It matters
            # only once a parallel remesher is in the build (none of ours adapts
            # on more than one rank); the label and the name must then be made
            # on every rank (review of #1287).
            if cell_is:
                cells = cell_is.getIndices()
                self.dm.createLabel("_CellRegions_")
                rg = self.dm.getLabel("_CellRegions_")
                for region in self.regions:
                    lab = self.dm.getLabel(region.name)
                    if lab:
                        region_is = lab.getStratumIS(region.value)
                        if region_is:
                            region_cells = set(region_is.getIndices()) & set(cells)
                            for c in region_cells:
                                rg.setValue(c, region.value)
                rgLabel_name = "_CellRegions_"

        # Create the metric from the field, on every rank in step: a rank with
        # no cells otherwise falls a tag behind and the next distribute hangs
        # (#975)
        hvec = metric_field._lvec
        metric_vec = adaptivity._isotropic_metric(self.dm, hvec, metric_field.field_id)

        if verbose:
            n_nodes_old = self.dm.getChart()[1] - self.dm.getChart()[0]
            print(f"[{uw.mpi.rank}] Mesh adaptation starting (nodes: ~{n_nodes_old})...", flush=True)

        # Perform the actual mesh adaptation
        try:
            new_dm = self.dm.adaptMetric(
                metric_vec,
                bdLabel="CombinedBoundaries",
                rgLabel=rgLabel_name,
            )
        except PETSc.Error as err:
            _require_metric_remesher("mesh.remesh", err)
            raise

        # Unstack boundary labels on the new dm
        adaptivity._dm_unstack_bcs(new_dm, self.boundaries, "CombinedBoundaries")

        # Reconstruct region labels from cell tags on the adapted mesh
        if rgLabel_name and self.regions is not None:
            rg_new = new_dm.getLabel(rgLabel_name)
            if rg_new:
                for region in self.regions:
                    new_dm.createLabel(region.name)
                    region_label = new_dm.getLabel(region.name)
                    region_is = rg_new.getStratumIS(region.value)
                    if region_is:
                        region_label.setStratumIS(region.value, region_is)

        if verbose:
            n_nodes_new = new_dm.getChart()[1] - new_dm.getChart()[0]
            print(f"[{uw.mpi.rank}] Mesh adapted (nodes: ~{n_nodes_new})", flush=True)

        # A temporary Mesh on the new DM: it supplies the new variables' DOF
        # coordinates for the global_evaluate transfer below.
        temp_mesh = Mesh(
            new_dm,
            simplex=self.dm.isSimplex(),
            coordinate_system_type=self.CoordinateSystem.coordinate_type,
            qdegree=self.qdegree,
            refinement=None,
            refinement_callback=self.refinement_callback,
            boundaries=self.boundaries,
        )

        # Transfer variable data from old mesh to new mesh via global_evaluate.
        # The old variables are still on ``self`` (old DM). Evaluate each old
        # variable's symbol at the *new mesh's DOF coords for that variable's
        # degree/continuity*, not at the new mesh's vertex set. The vertex
        # set only matches degree-1 continuous variables; for degree>=2 or
        # discontinuous variables the DOF count differs and the resulting
        # array would not fit into ``new_var.data``.
        #
        # Every rank takes part whether or not it holds DOFs of the old
        # variable. The new node coordinates and the evaluation are both
        # collective, and a rank's new nodes need not lie in its old cells: it
        # may have had no old cells at all, so each node has to be evaluated on
        # whichever rank holds it (#909).
        #
        # Cache target coords by (degree, continuous) so meshes with many
        # variables of the same basis don't pay for repeated cloned
        # CoordinateDMs inside ``_get_coords_for_basis``.
        transferred_data = {}
        target_coords_cache = {}

        for var_name, old_var in old_vars_data.items():
            if old_var._lvec is None:
                continue
            failure = None
            try:
                if verbose:
                    print(f"[{uw.mpi.rank}] Transferring '{var_name}'...", flush=True)
                basis_key = (old_var.degree, old_var.continuous)
                if basis_key not in target_coords_cache:
                    target_coords_cache[basis_key] = (
                        temp_mesh._get_coords_for_basis(*basis_key)
                    )
                target_coords = target_coords_cache[basis_key]
                # TODO(BUG): global_evaluate extrapolates a few nodes at np 8 on strip
                # partitions, with or without an empty rank and with no flag here:
                # worst on the wall x = 0 at 2 to 8 cells per rank (5 of 138 nodes,
                # error 3.6e-2 on a field with values up to 3), and at interior
                # points up to 50 cells per rank (error 1.1e-2). See issue #976.
                # A library resampling at the new mesh's nodes: no far-point refusal.
                from underworld3.function.functions_unit_system import _internal_resampling
                with _internal_resampling():
                    transferred_data[var_name] = uw.function.global_evaluate(
                        old_var.sym, target_coords
                    )
            except Exception as e:
                # Sanctioned swallow (verbose-only report): a variable that
                # cannot be transferred comes back zeroed, which the reset path
                # below reports, rather than losing the adaptation.
                failure = e
                if verbose:
                    print(f"[{uw.mpi.rank}] Warning: transfer of '{var_name}' failed: {e}", flush=True)

            # Restoring a variable below is collective, so every rank has to make
            # the same choice: a raise on any rank after the collectives above
            # resets the variable on all of them. A raise on one rank BEFORE them
            # still hangs its peers there, since this exchange is never reached.
            if self._any_rank_failed(failure):
                transferred_data.pop(var_name, None)

        del temp_mesh

        # Now update this mesh's internal state
        with self._mesh_update_lock:
            # Update the DM
            self.dm = new_dm
            self.dm.setName(f"uw_{self.name}")

            # Update coordinates array with the shared coordinate-update
            # callback. The unified callback adds the teardown guard and the
            # canonical-array identity gate this site's inline copy had
            # silently dropped (READ-16).
            self._install_coords_array(verbose=verbose)

            # Increment mesh version (marks swarms as stale)
            self._mesh_version += 1
            self._topology_version += 1

            # Rebuild coordinate navigation
            self.nuke_coords_and_rebuild(verbose=False)
            # another topology: what this mesh was made with is its new grid
            self._record_as_built()

        # Destroy ALL old vectors upfront before reinitializing any variable.
        # This is critical because _setup_ds() iterates mesh._vars to backup/restore
        # data — if some variables still hold lvecs with stale field_ids from the
        # pre-adaptation DM, createSubDM will fail on the new DM.  (Fixes #48)
        for old_var in old_vars_data.values():
            self._destroy_variable_petsc_state(old_var)

        from underworld3.discretisation.discretisation_mesh_variables import _evaluated_in_storage_layout

        # Rebuild each MeshVariable on the new mesh and write back the values
        # interpolated above; a variable whose transfer failed is left at zero.
        for var_name, old_var in old_vars_data.items():
            try:
                self._reinit_variable_on_new_dm(old_var)

                # Restore transferred data if available. Packing is collective, so
                # whether to pack is agreed first: laying out the values can fail
                # where a rank has nodes and succeed where it has none.
                if var_name in transferred_data:
                    failure = None
                    try:
                        data_flat = _evaluated_in_storage_layout(
                            old_var, transferred_data[var_name])
                    except Exception as e2:
                        # Sanctioned swallow (verbose-only report): as for the
                        # transfer above, the variable comes back zeroed.
                        failure = e2

                    if self._any_rank_failed(failure):
                        if verbose:
                            print(f"[{uw.mpi.rank}] Variable '{var_name}' reset (transfer failed: {failure})", flush=True)
                    else:
                        old_var.pack_raw_data_to_petsc(data_flat, sync=True)
                        if verbose:
                            print(f"[{uw.mpi.rank}] Variable '{var_name}' transferred to adapted mesh", flush=True)
                else:
                    if verbose:
                        print(f"[{uw.mpi.rank}] Variable '{var_name}' reset on adapted mesh", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[{uw.mpi.rank}] Warning: Failed to reinitialize '{var_name}': {e}", flush=True)

        # Surfaces whose distance is in use refill it on the new mesh now that
        # its variables are rebuilt; collective, in the order they began to
        # use it (the same list on every rank)
        for surface in list(self._distance_surfaces):
            surface._distance_changed()

        # Refresh the local cell-size field from the adapted geometry. The
        # generic variable transfer above re-interpolates it (meaningless for
        # a geometric size); re-fill it from the new mesh's per-cell radii so
        # the Nitsche penalty scales correctly after re-refinement.
        if getattr(self, "_cell_size_variable", None) is not None:
            try:
                self._assemble_cell_size(self._cell_size_variable)
            except Exception as e:
                # Sanctioned swallow (verbose-only report): the adaptation is
                # already committed; a failed size re-fill leaves the Nitsche
                # penalty scaling one geometry behind rather than losing the
                # adapted mesh. The next deform/adapt re-fills it.
                if verbose:
                    print(f"[{uw.mpi.rank}] Warning: cell-size refresh failed: {e}", flush=True)

        # Mark solvers for rebuild and clear geometry-keyed caches
        self._invalidate_caches_after_dm_change(reason="mesh_adaptation")

        # Re-extract registered submeshes from the re-meshed parent. Only true
        # subset submeshes (extract_region) can be re-filtered; SBR refinement
        # children (adapt) have a different lineage and are skipped.
        for submesh in list(self._registered_submeshes):
            if getattr(submesh, "_relationship_kind", "submesh") != "submesh":
                continue
            try:
                submesh._re_extract_from_parent(verbose=verbose)
            except Exception as e:
                # Sanctioned swallow (verbose-only report): one submesh
                # failing to re-extract must not abort the parent's completed
                # adaptation or the other submeshes' re-extraction; the failed
                # submesh keeps its pre-adapt DM and will loudly mismatch on
                # first parent-version check.
                if verbose:
                    print(f"[{uw.mpi.rank}] Warning: submesh re-extraction failed: {e}", flush=True)

        if verbose:
            print(f"[{uw.mpi.rank}] Mesh adaptation complete", flush=True)

        return


def _write_xdmf_field(mesh, var, var_h5_path, mesh_h5_path):
    """Replace native remap arrays with dimensional field output for XDMF.

    P1, P2 triangles/tetrahedra, DG0, and simplex DG1 are represented directly
    under ``/fields``. DG1 uses exact element-corner values and shares one
    disconnected geometry under ``/viz/dg1`` in the mesh file. Unsupported
    higher-order layouts retain exact physical values under ``/fields`` and
    receive one compact visualization reduction: continuous fields use P1 and
    discontinuous fields use DG0.

    Parameters
    ----------
    mesh : Mesh
        The parent mesh.
    var : MeshVariable
        The variable whose data has already been written to *var_h5_path*
        by ``var.write()`` (so ``var._gvec`` is up-to-date).
    var_h5_path : str
        Path to the HDF5 file. Native restart data, when requested, has already
        been written under ``/restart/petsc``.
    mesh_h5_path : str
        Path to the shared mesh HDF5 file that owns DG1 visualization geometry.
    """
    import h5py
    import underworld3 as uw
    from underworld3.function.field_projection import (
        _dg1_corner_data,
        _physical_visualisation_values,
        _write_index_array_to_group,
        _write_vec_to_group,
        write_field_coordinates_to_viewer,
        write_field_to_viewer,
        write_p2_simplex_topology_to_viewer,
        write_projected_field_to_viewer,
    )

    direct_p2 = (
        var.continuous
        and var.degree == 2
        and mesh.isSimplex
        and mesh.dim in (2, 3)
        and mesh.cdim == mesh.dim
    )
    direct_dg1 = (
        not var.continuous
        and var.degree == 1
        and mesh.isSimplex
        and mesh.dim in (2, 3)
        and mesh.cdim == mesh.dim
    )
    needs_projection = (var.continuous and var.degree > 2) or (
        var.continuous and var.degree == 2 and not direct_p2
    ) or (not var.continuous and var.degree > 0 and not direct_dg1)

    if uw.mpi.rank == 0:
        with h5py.File(var_h5_path, "a") as f:
            for group in ("fields", "vertex_fields", "cell_fields", "dg1", "visualization"):
                if group in f:
                    del f[group]
    uw.mpi.barrier()

    with _short_io_path(var_h5_path) as io_filename:
        viewer = PETSc.ViewerHDF5().create(
            io_filename,
            "a",
            comm=PETSc.COMM_WORLD,
        )

        if direct_dg1:
            corner_rows, corner_values, corner_cells = _dg1_corner_data(
                var, repack_tensors=False
            )
            _write_vec_to_group(
                viewer, corner_values, var.clean_name, "/fields", PETSc.COMM_WORLD
            )
        else:
            write_field_to_viewer(var, viewer, "/fields", var.clean_name)
            write_field_coordinates_to_viewer(var, viewer, "/fields")
            if direct_p2:
                write_p2_simplex_topology_to_viewer(var, viewer, group="/fields")
            elif needs_projection:
                target_degree = 1 if var.continuous else 0
                write_projected_field_to_viewer(
                    var,
                    viewer,
                    target_degree=target_degree,
                    continuous=var.continuous,
                    group="/visualization",
                    name=var.clean_name,
                )

        viewer.destroy()

    if direct_dg1:
        if uw.mpi.rank == 0:
            with h5py.File(mesh_h5_path, "r") as mesh_handle:
                has_dg1_geometry = "viz/dg1/coordinates" in mesh_handle
        else:
            has_dg1_geometry = None
        has_dg1_geometry = uw.mpi.comm.bcast(has_dg1_geometry, root=0)
        if not has_dg1_geometry:
            with _short_io_path(mesh_h5_path) as io_filename:
                mesh_viewer = PETSc.ViewerHDF5().create(
                    io_filename,
                    "a",
                    comm=PETSc.COMM_WORLD,
                )
                _write_vec_to_group(
                    mesh_viewer,
                    corner_rows,
                    "coordinates",
                    "/viz/dg1",
                    PETSc.COMM_WORLD,
                )
                _write_index_array_to_group(
                    mesh_viewer,
                    corner_cells,
                    "cells",
                    "/viz/dg1",
                    PETSc.COMM_WORLD,
                )
                mesh_viewer.destroy()

    field_scale, field_units = _physical_visualisation_values(numpy.ones(1), var.units)
    coordinate_scale, coordinate_units = _physical_visualisation_values(numpy.ones(1), mesh.units)
    with uw.selective_ranks(0) as should_execute:
        if should_execute:
            with h5py.File(var_h5_path, "a") as handle:
                handle.attrs["storage_frame"] = "physical"
                field = handle[f"fields/{var.clean_name}"]
                field.attrs["units"] = field_units or "dimensionless"
                field.attrs["storage_frame"] = "physical"
                field.attrs["model_to_physical_scale"] = float(field_scale[0])
                field.attrs["degree"] = var.degree
                field.attrs["continuous"] = var.continuous
                field.attrs["representation"] = (
                    "dg1_corner_nodal" if direct_dg1 else "exact"
                )
                if direct_dg1:
                    handle.attrs["dg1_mesh_file"] = os.path.basename(mesh_h5_path)
                    handle.attrs["dg1_geometry_path"] = "/viz/dg1"
                else:
                    coordinates = handle["fields/coordinates"]
                    coordinates.attrs["units"] = coordinate_units or "dimensionless"
                    coordinates.attrs["storage_frame"] = "physical"
                    coordinates.attrs["model_to_physical_scale"] = float(coordinate_scale[0])
                if needs_projection:
                    projected = handle[f"visualization/{var.clean_name}"]
                    projected.attrs["units"] = field_units or "dimensionless"
                    projected.attrs["source_degree"] = var.degree
                    projected.attrs["visualization_degree"] = 1 if var.continuous else 0
                    projected.attrs["representation"] = "projection"
            if direct_dg1:
                with h5py.File(mesh_h5_path, "a") as mesh_handle:
                    coordinates = mesh_handle["viz/dg1/coordinates"]
                    coordinates.attrs["units"] = coordinate_units or "dimensionless"
                    coordinates.attrs["storage_frame"] = "physical"
                    coordinates.attrs["model_to_physical_scale"] = float(coordinate_scale[0])
                    mesh_handle["viz/dg1/cells"].attrs["representation"] = (
                        "disconnected_simplex"
                    )
    uw.mpi.barrier()


def _write_visualisation_geometry(mesh, mesh_h5_path):
    """Write physical mesh coordinates without changing restart geometry."""
    import h5py
    import underworld3 as uw
    from underworld3.function.field_projection import (
        _physical_visualisation_enabled,
        _physical_visualisation_values,
    )

    if not _physical_visualisation_enabled(mesh.units):
        return

    with uw.selective_ranks(0) as should_execute:
        if should_execute:
            with h5py.File(mesh_h5_path, "a") as handle:
                if "viz/geometry" in handle:
                    del handle["viz/geometry"]
    uw.mpi.barrier()

    with _short_io_path(mesh_h5_path) as io_filename:
        viewer = PETSc.ViewerHDF5().create(io_filename, "a", comm=PETSc.COMM_WORLD)
        uw.function.write_coordinates_to_viewer(
            mesh,
            viewer,
            group="/viz/geometry",
            name="vertices",
        )
        viewer.destroy()

    _, unit_label = _physical_visualisation_values(numpy.ones(1), mesh.units)
    with uw.selective_ranks(0) as should_execute:
        if should_execute:
            with h5py.File(mesh_h5_path, "a") as handle:
                handle.attrs["checkpoint_units"] = "nondimensional"
                handle.attrs["visualisation_units"] = unit_label
                handle["geometry/vertices"].attrs["units"] = "nondimensional"
                physical = handle["viz/geometry/vertices"]
                physical.attrs["units"] = unit_label
    uw.mpi.barrier()


def checkpoint_xdmf(
    filename: str,
    meshUpdates: bool = True,
    meshVars: Optional[list] = [],
    swarmVars: Optional[list] = [],
    index: Optional[int] = 0,
):
    import h5py
    import os
    import warnings
    from xml.sax.saxutils import escape

    """Create xdmf file for checkpoints"""

    ## Identify the mesh file. Use the
    ## zeroth one if this option is turned off

    if not meshUpdates:
        mesh_filename = filename + ".mesh.00000.h5"
    else:
        mesh_filename = filename + f".mesh.{index:05}.h5"

    ## Obtain the mesh information

    h5 = h5py.File(mesh_filename, "r")
    if "viz" in h5 and "geometry" in h5["viz"]:
        geomPath = "viz/geometry"
        geom = h5["viz"]["geometry"]
    else:
        geomPath = "geometry"
        geom = h5["geometry"]

    if "viz" in h5 and "topology" in h5["viz"] and "cells" in h5["viz"]["topology"]:
        topoPath = "viz/topology"
        topo = h5["viz"]["topology"]
    elif "topology" in h5 and "cells" in h5["topology"]:
        topoPath = "topology"
        topo = h5["topology"]
    else:
        h5.close()
        raise RuntimeError(
            f"Cannot generate XDMF for {mesh_filename}: no direct cell "
            "connectivity dataset found at /viz/topology/cells."
        )

    vertices = geom["vertices"]
    geometry_units = vertices.attrs.get("units")
    numVertices = vertices.shape[0]
    spaceDim = vertices.shape[1]
    cells = topo["cells"]
    if len(cells.shape) != 2:
        h5.close()
        raise RuntimeError(
            f"Cannot generate XDMF for {mesh_filename}: {topoPath}/cells has "
            f"shape {cells.shape}. XDMF requires a 2D direct cell-to-vertex "
            "connectivity dataset."
        )
    numCells = cells.shape[0]
    numCorners = cells.shape[1]
    topology_precision = cells.dtype.itemsize
    # The cell's own dimension, which PETSc records on the cells dataset. The
    # embedding dimension alone cannot tell a manifold's cells from a volume's:
    # triangles in three-space have three corners, a quadrilateral surface in
    # three-space four, like a tetrahedron (#869).
    cell_dim = cells.attrs.get("cell_dim")
    cell_dim = int(cell_dim) if cell_dim is not None else spaceDim

    if numCorners <= 1:
        h5.close()
        raise RuntimeError(
            f"Cannot generate XDMF for {mesh_filename}: {topoPath}/cells has "
            f"shape {cells.shape}. XDMF requires direct cell-to-vertex "
            "connectivity, not PETSc DMPlex internal topology."
        )

    if topoPath == "topology":
        warnings.warn(
            "Using raw '/topology/cells' for XDMF. This may not be Paraview-compatible. "
            "Expected '/viz/topology/cells'.",
            stacklevel=2,
        )

        cells_data = cells[...]
        c_min, c_max = cells_data.min(), cells_data.max()
        if c_min < 0 or c_max >= numVertices:
            warnings.warn(
                f"XDMF connectivity is invalid! cells max {c_max} >= "
                f"numVertices {numVertices} or min {c_min} < 0. ParaView will likely crash. "
                f"Ensure cell-to-vertex connectivity is written.",
                stacklevel=2,
            )

    h5.close()

    def units_information(units, indent):
        """Return an XDMF Information element for an optional unit label."""
        if units is None:
            return ""
        if isinstance(units, bytes):
            units = units.decode()
        value = escape(str(units), {'"': "&quot;"})
        return f'\n{indent}<Information Name="Units" Value="{value}"/>'

    geometry_information = units_information(geometry_units, "          ")

    # We only use a subset of the possible cell types: chosen by the cell's
    # own dimension and corner count, the geometry by the embedding dimension
    cell_types = {(2, 3): "Triangle", (2, 4): "Quadrilateral",
                  (3, 4): "Tetrahedron", (3, 8): "Hexahedron"}
    topology_type = cell_types.get((cell_dim, numCorners))
    if topology_type is None:
        fallback = "Quadrilateral" if cell_dim == 2 else "Hexahedron"
        warnings.warn(
            f"Unexpected numCorners={numCorners} for {cell_dim}-D cells in "
            f"{spaceDim}-D space; writing {fallback}.", stacklevel=2)
        topology_type = fallback
    geomType = "XY" if spaceDim == 2 else "XYZ"

    ## Create the header

    header = f"""<?xml version="1.0" ?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" [
<!ENTITY MeshData "{os.path.basename(mesh_filename)}">
"""
    for var in meshVars:
        var_filename = filename + f".mesh.{var.clean_name}.{index:05}.h5"
        header += f"""
<!ENTITY {var.clean_name}_Data "{os.path.basename(var_filename)}">"""

    for var in swarmVars:
        var_filename = filename + f".proxy.{var.clean_name}.{index:05}.h5"
        header += f"""
<!ENTITY {var.clean_name}_Data "{os.path.basename(var_filename)}">"""

    header += """
]>"""

    def direct_p2(var):
        return (
            var.continuous
            and var.degree == 2
            and var.mesh.isSimplex
            and var.mesh.dim in (2, 3)
            and var.mesh.cdim == var.mesh.dim
        )

    def direct_dg1(var):
        return (
            not var.continuous
            and var.degree == 1
            and var.mesh.isSimplex
            and var.mesh.dim in (2, 3)
            and var.mesh.cdim == var.mesh.dim
        )

    p2_vars = [var for var in meshVars if direct_p2(var)]
    dg1_vars = [var for var in meshVars if direct_dg1(var)]
    special_vars = p2_vars + dg1_vars
    collection_start = (
        '<Grid Name="fields" GridType="Collection" CollectionType="Spatial">'
        f'<Time Value="{index}"/>'
        if special_vars else ""
    )
    collection_end = "</Grid>" if special_vars else ""
    xdmf_start = f"""
<Xdmf>
  <Domain Name="domain">
    <DataItem Name="cells"
              ItemType="Uniform"
              Format="HDF"
              NumberType="Int" Precision="{topology_precision}"
              Dimensions="{numCells} {numCorners}">
      &MeshData;:/{topoPath}/cells
    </DataItem>
    <DataItem Name="vertices"
              Format="HDF"
              Dimensions="{numVertices} {spaceDim}">
      &MeshData;:/{geomPath}/vertices
    </DataItem>
    <!-- ============================================================ -->
      {collection_start}
      <Grid Name="domain" GridType="Uniform">
        <Topology
           TopologyType="{topology_type}"
           NumberOfElements="{numCells}">
          <DataItem Format="HDF" NumberType="Int"
                    Precision="{topology_precision}"
                    Dimensions="{numCells} {numCorners}">
            &MeshData;:/{topoPath}/cells
          </DataItem>
        </Topology>
        <Geometry GeometryType="{geomType}">
          <DataItem Format="HDF" NumberType="Float" Precision="8"
                    Dimensions="{numVertices} {spaceDim}">
            &MeshData;:/{geomPath}/vertices
          </DataItem>{geometry_information}
        </Geometry>
"""

    ## The mesh Var attributes

    def get_field_info(h5_filename, dataset_path):
        """Return item/component counts and units for one stored field."""
        with h5py.File(h5_filename, "r") as f:
            shp = f[dataset_path].shape
            units = f[dataset_path].attrs.get("units")
            if len(shp) == 1:
                return shp[0], 1, units
            return shp[0], shp[1], units

    def attribute_kind(var, components):
        if var.vtype in (uw.VarType.TENSOR, uw.VarType.SYM_TENSOR) and components == 9:
            return "Tensor"
        if var.vtype in (uw.VarType.TENSOR, uw.VarType.SYM_TENSOR, uw.VarType.MATRIX):
            return "Matrix"
        return "Scalar" if components == 1 else "Vector"

    attributes = ""
    for var in meshVars:
        if direct_p2(var) or direct_dg1(var):
            continue
        var_filename = filename + f".mesh.{var.clean_name}.{index:05}.h5"
        projected = (var.continuous and var.degree > 1) or (
            not var.continuous and var.degree > 0
        )
        dataset_path = (
            f"visualization/{var.clean_name}"
            if projected
            else f"fields/{var.clean_name}"
        )
        if not var.continuous or var.degree == 0:
            center = "Cell"
        else:
            center = "Node"
        numItems, numComponents, field_units = get_field_info(var_filename, dataset_path)

        if center == "Node" and numItems != numVertices:
            warnings.warn(
                f"Attribute '{var.clean_name}' Center is 'Node' but numItems "
                f"({numItems}) != numVertices ({numVertices}).",
                stacklevel=2,
            )
        elif center == "Cell" and numItems != numCells:
            warnings.warn(
                f"Attribute '{var.clean_name}' Center is 'Cell' but numItems "
                f"({numItems}) != numCells ({numCells}).",
                stacklevel=2,
            )

        variable_type = attribute_kind(var, numComponents)

        data_dimensions = f"{numItems}" if numComponents == 1 else f"{numItems} {numComponents}"
        var_attribute = f"""
        <Attribute
           Name="{var.clean_name}"
           Type="{variable_type}"
           Center="{center}">
          <DataItem
             DataType="Float" Precision="8"
             Dimensions="{data_dimensions}"
             Format="HDF">
            &{var.clean_name+"_Data"};:/{dataset_path}
          </DataItem>{units_information(field_units, "          ")}
        </Attribute>
        """
        attributes += var_attribute

    for var in swarmVars:
        var_filename = filename + f".proxy.{var.clean_name}.{index:05}.h5"
        if var.num_components == 1:
            variable_type = "Scalar"
        else:
            variable_type = "Vector"
        # We should add a tensor type here ...

        var_attribute = f"""
        <Attribute
           Name="{var.clean_name}"
           Type="{variable_type}"
           Center="Node">
          <DataItem ItemType="HyperSlab"
        	    Dimensions="1 {numVertices} {var.num_components}"
        	    Type="HyperSlab">
            <DataItem
               Dimensions="3 3"
               Format="XML">
              0 0 0
              1 1 1
              1 {numVertices} {var.num_components}
            </DataItem>
            <DataItem
               DataType="Float" Precision="8"
               Dimensions="1 {numVertices} {var.num_components}"
               Format="HDF">
              &{var.clean_name+"_Data"};:/vertex_fields/{var.clean_name+"_P"+str(var._meshVar.degree)}
            </DataItem>
          </DataItem>
        </Attribute>
    """
        attributes += var_attribute

    special_grids = ""
    for var in p2_vars:
        var_filename = filename + f".mesh.{var.clean_name}.{index:05}.h5"
        storage_group = "fields"
        with h5py.File(var_filename, "r") as f:
            cells_shape = f[f"{storage_group}/cells"].shape
            points_shape = f[f"{storage_group}/coordinates"].shape
            values_shape = f[f"{storage_group}/{var.clean_name}"].shape
            special_geometry_units = f[f"{storage_group}/coordinates"].attrs.get(
                "units"
            )
            field_units = f[f"{storage_group}/{var.clean_name}"].attrs.get("units")
        special_topology = "Triangle_6" if var.mesh.dim == 2 else "Tetrahedron_10"
        components = values_shape[1] if len(values_shape) == 2 else 1
        kind = attribute_kind(var, components)
        dimensions = " ".join(str(value) for value in values_shape)
        special_grids += f"""
    <Grid Name="{var.clean_name}" GridType="Uniform">
      <Topology TopologyType="{special_topology}" NumberOfElements="{cells_shape[0]}">
        <DataItem Format="HDF" NumberType="Int"
                  Precision="{numpy.dtype(PETSc.IntType).itemsize}"
                  Dimensions="{cells_shape[0]} {cells_shape[1]}">
          &{var.clean_name}_Data;:/{storage_group}/cells
        </DataItem>
      </Topology>
      <Geometry GeometryType="{geomType}">
        <DataItem Format="HDF" NumberType="Float" Precision="8"
                  Dimensions="{points_shape[0]} {points_shape[1]}">
          &{var.clean_name}_Data;:/{storage_group}/coordinates
        </DataItem>{units_information(special_geometry_units, "        ")}
      </Geometry>
      <Attribute Name="{var.clean_name}" AttributeType="{kind}" Center="Node">
        <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{dimensions}">
          &{var.clean_name}_Data;:/{storage_group}/{var.clean_name}
        </DataItem>{units_information(field_units, "        ")}
      </Attribute>
    </Grid>"""

    if dg1_vars:
        with h5py.File(mesh_filename, "r") as mesh_handle:
            dg1_cells = mesh_handle["viz/dg1/cells"]
            dg1_coordinates = mesh_handle["viz/dg1/coordinates"]
            dg1_cells_shape = dg1_cells.shape
            dg1_points_shape = dg1_coordinates.shape
            dg1_topology_precision = dg1_cells.dtype.itemsize
            dg1_geometry_units = dg1_coordinates.attrs.get("units")

        dg1_attributes = ""
        for var in dg1_vars:
            var_filename = filename + f".mesh.{var.clean_name}.{index:05}.h5"
            with h5py.File(var_filename, "r") as field_handle:
                values = field_handle[f"fields/{var.clean_name}"]
                values_shape = values.shape
                field_units = values.attrs.get("units")
            components = values_shape[1] if len(values_shape) == 2 else 1
            kind = attribute_kind(var, components)
            dimensions = " ".join(str(value) for value in values_shape)
            dg1_attributes += f"""
      <Attribute Name="{var.clean_name}" AttributeType="{kind}" Center="Node">
        <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{dimensions}">
          &{var.clean_name}_Data;:/fields/{var.clean_name}
        </DataItem>{units_information(field_units, "        ")}
      </Attribute>"""

        special_grids += f"""
    <Grid Name="DG1" GridType="Uniform">
      <Topology TopologyType="{topology_type}" NumberOfElements="{dg1_cells_shape[0]}">
        <DataItem Format="HDF" NumberType="Int"
                  Precision="{dg1_topology_precision}"
                  Dimensions="{dg1_cells_shape[0]} {dg1_cells_shape[1]}">
          &MeshData;:/viz/dg1/cells
        </DataItem>
      </Topology>
      <Geometry GeometryType="{geomType}">
        <DataItem Format="HDF" NumberType="Float" Precision="8"
                  Dimensions="{dg1_points_shape[0]} {dg1_points_shape[1]}">
          &MeshData;:/viz/dg1/coordinates
        </DataItem>{units_information(dg1_geometry_units, "        ")}
      </Geometry>
{dg1_attributes}
    </Grid>"""
    xdmf_end = f"""
    </Grid>
    {special_grids}
    {collection_end}
  </Domain>
</Xdmf>
    """

    xdmf_filename = filename + f".mesh.{index:05}.xdmf"
    with open(xdmf_filename, "w") as fp:
        fp.write(header)
        fp.write(xdmf_start)
        fp.write(attributes)
        fp.write(xdmf_end)

    return


def meshVariable_lookup_by_symbol(mesh, sympy_object):
    """Given a sympy object, scan the mesh variables in `mesh` to find the
    location (meshvariable, component in the data array) corresponding to the symbol
    or return None if not found
    """

    for meshvar in mesh.vars.values():
        if meshvar.sym == sympy_object:
            return meshvar, -1
        else:
            for comp, subvar in enumerate(meshvar.sym_1d):
                if subvar == sympy_object:
                    return meshvar, comp

    return None


def petsc_dm_find_labeled_points_local(
    dm, label_name, label_value, sectionIndex=False, verbose=False
):
    """Identify local points associated with "Label"

    dm -> expects a petscDM object
    label_name -> "String Name for Label"
    sectionIndex -> False: leave points as indexed by the relevant section on the dm
                    True: index into the local coordinate array

    NOTE: Assumes uniform element types
    """

    import numpy as np

    pStart, pEnd = dm.getDepthStratum(0)
    eStart, eEnd = dm.getDepthStratum(1)
    fStart, fEnd = dm.getDepthStratum(2)

    # print(f"Label: {label_name} / {label_value}")
    # print(f"points: {pStart}: {pEnd}")
    # print(f"edges : {eStart}: {eEnd}")
    # print(f"faces : {fStart}: {fEnd}")
    # print(f"", flush=True)

    label = dm.getLabel(label_name)
    if not label:
        # no points: callers index coordinates with the result, and [0] would
        # move vertex 0 (#903); the Cython copy of this lookup does the same
        print(f"{uw.mpi.rank} Label {label_name} is not present on the dm", flush=True)
        return np.array([], dtype=np.int64)

    pointIS = dm.getStratumIS("depth", 0)
    edgeIS = dm.getStratumIS("depth", 1)
    faceIS = dm.getStratumIS("depth", 2)

    point_indices = pointIS.getIndices()
    edge_indices = edgeIS.getIndices()
    face_indices = faceIS.getIndices()

    # _, iset_lab = label.convertToSection()
    iset_lab = label.getStratumIS(label_value)
    if not iset_lab:
        return None

    # We need to associate edges and faces with their point indices to
    # build a field representation

    IndicesP = np.intersect1d(iset_lab.getIndices(), pointIS.getIndices())
    IndicesE = np.intersect1d(iset_lab.getIndices(), edgeIS.getIndices())
    IndicesF = np.intersect1d(iset_lab.getIndices(), faceIS.getIndices())

    # print(f"Label {label_name}")
    # print(f"P -> {len(IndicesP)}, E->{len(IndicesE)}, F->{len(IndicesF)},")

    IndicesFe = np.empty((IndicesF.shape[0], dm.getConeSize(fStart)), dtype=int)
    for f in range(IndicesF.shape[0]):
        IndicesFe[f] = dm.getCone(IndicesF[f])

    IndicesFE = np.union1d(IndicesE, IndicesFe)

    # All faces are now recorded as edges

    IndicesFEP = np.empty((IndicesFE.shape[0], dm.getConeSize(eStart)), dtype=int)

    for e in range(IndicesFE.shape[0]):
        IndicesFEP[e] = dm.getCone(IndicesFE[e])

    # all faces / edges are now points

    if sectionIndex:
        Indices = np.union1d(IndicesP, IndicesFEP)
    else:
        Indices = np.union1d(IndicesP, IndicesFEP) - pStart

    return Indices
