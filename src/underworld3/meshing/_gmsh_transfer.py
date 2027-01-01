"""Transfer first-order Gmsh cells and physical groups to PETSc."""

import os
from contextlib import contextmanager

import numpy as np
from petsc4py import PETSc

import underworld3 as uw
from ._mesh_files import write_gmsh


def _initialize_gmsh(gmsh):
    # Some binary SDKs link a private serial PETSc. Only its initialisation
    # needs to allow an MPI launcher; the UW3 PETSc remains parallel.
    key = "PETSC_OPTIONS"
    previous = os.environ.get(key)
    try:
        if uw.mpi.size > 1 and gmsh.GMSH_API_VERSION_MAJOR >= 5:
            os.environ[key] = (previous or "") + " -mpiuni-allow-multiprocess-launch"
        gmsh.initialize()
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _configure_volume(gmsh, algorithm=None, threads=None):
    if algorithm is not None:
        if algorithm not in (1, 10, 11) or (
            algorithm == 11 and gmsh.GMSH_API_VERSION_MAJOR < 5
        ):
            raise ValueError(
                "Use 1 (Delaunay), 10 (HXT) or 11 (Gmsh 5 Parallel Delaunay)"
            )
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
    if threads is not None:
        if int(threads) != threads or threads < 1:
            raise ValueError("gmsh_threads must be a positive integer")
        gmsh.option.setNumber("General.NumThreads", threads)
        gmsh.option.setNumber("Mesh.MaxNumThreads3D", threads)


def _configure_box_volume(gmsh, partition, algorithm, threads):
    """Morton import remaps node tags and ignores Gmsh element numbers."""
    _configure_volume(gmsh, algorithm, threads)
    if partition == "morton":
        gmsh.option.setNumber("Mesh.Renumber", 0)


# Gmsh element numbers for the homogeneous first-order cells supported by UW3.
_CELLS = {2: (2, 3), 3: (2, 4), 4: (3, 4), 5: (3, 8)}
_ENTITY_TYPES = {0: (15,), 1: (1,), 2: (2, 3)}


def _indices(sorted_ids, tags):
    """Resolve sparse Gmsh tags without assuming contiguous numbering."""
    rows = sorted_ids.searchsorted(tags)
    if np.any(rows >= len(sorted_ids)) or not np.array_equal(sorted_ids[rows], tags):
        raise ValueError("Physical group or cell references a missing Gmsh entity")
    return rows


def _extract(gmsh, coordinate_dim, label_mode):
    """Read the cell connectivity and physical groups on the generating rank."""
    api = gmsh.model.mesh
    dim = gmsh.model.getDimension()
    types = api.getElementTypes(dim)
    if len(types) != 1 or types[0] not in _CELLS:
        raise ValueError(
            "In-memory transfer requires one linear triangle, quad, tetrahedron or hex cell type"
        )
    kind = int(types[0])
    dim, width = _CELLS[kind]
    cell_ids, connectivity = api.getElementsByType(kind)
    # Construction points outside the mesh must not become isolated DM vertices.
    used, indices = np.unique(connectivity, return_inverse=True)
    node_ids, flat, _ = api.getNodes()
    order = node_ids.argsort()
    rows = order[_indices(node_ids[order], used)]
    xyz = np.ascontiguousarray(
        flat.reshape(-1, 3)[rows, : coordinate_dim or dim], dtype=PETSc.RealType
    )
    if kind == 2 and xyz.shape[1] == 2:
        # Planar triangle refinement compares nearly equal edge lengths. Gmsh
        # writes 16 significant digits to ASCII MSH. Match that input before
        # refining so a round-off tie cannot change subsequent split passes.
        # Bound temporary string storage independently of mesh size.
        for start in range(0, len(xyz), 16384):
            block = xyz[start:start + 16384]
            block.flat = np.fromiter(
                (float(format(x, ".16g")) for x in block.flat),
                dtype=xyz.dtype, count=block.size,
            )
    if len(used) > np.iinfo(PETSc.IntType).max:
        raise OverflowError("Too many vertices for PETSc indices")
    cells = indices.reshape(-1, width).astype(PETSc.IntType)
    # Match DMPlexInvertCell exactly. Other valid orientations renumber edges and faces.
    if kind == 4:
        for start in range(0, len(cells), 65536):
            block = cells[start : start + 65536]
            a, b, c, d = xyz[block].transpose(1, 0, 2)
            signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
            if not np.all(signed > 0):
                raise ValueError("Degenerate or inverted Gmsh tetrahedron")
            block[:, [0, 1]] = block[:, [1, 0]]
    elif kind == 5:
        cells[:, [1, 3]] = cells[:, [3, 1]]

    groups = []
    order = cell_ids.argsort()
    sorted_cells = cell_ids[order]
    for depth, value in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(depth, value)
        if label_mode in ("sets", "cell_sets"):
            name = "Cell Sets" if depth == dim else "Face Sets"
        if not name:
            raise ValueError(f"Unnamed Gmsh physical group {depth}, {value}")
        for entity in gmsh.model.getEntitiesForPhysicalGroup(depth, value):
            # PETSc's Gmsh reader marks vertices classified on the entity.
            # Boundary nodes classified on a different entity have their own tags.
            if label_mode in ("regions", "sets") and depth > 0:
                classified = api.getNodes(depth, entity, includeBoundary=False)[0]
                if len(classified):
                    vertex_label = "Vertex Sets" if label_mode == "sets" else name
                    groups.append((vertex_label, int(value), 0, _indices(used, classified)))
            kinds, tags, nodes = api.getElements(depth, entity)
            for element, ids, points in zip(kinds, tags, nodes):
                if depth == dim:
                    mapped = order[_indices(sorted_cells, ids)]
                else:
                    if element not in _ENTITY_TYPES[depth]:
                        raise ValueError(
                            f"Unsupported Gmsh element {element} in {name}"
                        )
                    mapped = _indices(used, points).reshape(len(ids), -1)
                groups.append((name, int(value), int(depth), mapped))
    return dim, xyz, cells, groups


def _plex(arrays, label_mode):
    # DMPlexCreateFromCellListPetsc is collective. Only rank zero has input
    # cells. Even empty ranks must supply the same cell and coordinate widths.
    layout = None
    if uw.mpi.rank == 0:
        dim, xyz, cells, groups = arrays
        layout = dim, xyz.shape[1], cells.shape[1], sorted({g[0] for g in groups})
    dim, cdim, width, names = uw.mpi.comm.bcast(layout, root=0)
    if uw.mpi.rank != 0:
        xyz = np.empty((0, cdim), dtype=PETSc.RealType)
        cells = np.empty((0, width), dtype=PETSc.IntType)
        groups = []
    dm = PETSc.DMPlex().createFromCellList(
        dim, cells, xyz, interpolate=True, comm=PETSc.COMM_WORLD
    )
    dm.setAttr("_uw_gmsh_tets", dim == 3 and width == 4)
    dm.setName("uw_mesh")
    dm.markBoundaryFaces("All_Boundaries", 1001)
    for name in names:
        dm.createLabel(name)
    vertex = dm.getDepthStratum(0)[0]
    first = dm.getHeightStratum(0)[0]
    problem = None
    try:
        for name, value, depth, mapped in groups:
            if depth == dim:
                for i in mapped:
                    dm.setLabelValue(name, first + int(i), value)
            elif depth == 0:
                for i in mapped.ravel():
                    dm.setLabelValue(name, vertex + int(i), value)
            else:
                for nodes in mapped:
                    (point,) = dm.getFullJoin((nodes + vertex).astype(PETSc.IntType))
                    if label_mode == "shell":
                        # Preserve the complete wall closures of the original tetrahedral shells.
                        for member in dm.getTransitiveClosure(point)[0]:
                            dm.setLabelValue(name, int(member), value)
                    else:
                        dm.setLabelValue(name, int(point), value)
    except Exception as exc:
        problem = f"Cannot reconstruct Gmsh physical groups: {exc}"
    uw.mpi.collective_raise(problem)
    return dm


def _generate_mesh(
    build, filename, in_memory, *, coordinate_dim=None, label_mode="regions", parallel_partition=None
):
    """Run a geometry builder on rank zero, then return a filename or collective DM."""
    with _generation(
        filename, in_memory, coordinate_dim=coordinate_dim, label_mode=label_mode, parallel_partition=parallel_partition
    ) as result:
        if uw.mpi.rank == 0:
            build()
    return result[0]


def _composite_source(source, in_memory, boundaries, seams, walls):
    """Combine radial walls with spokes or slices before distribution."""
    if not in_memory:
        from underworld3.discretisation import _from_gmsh
    problem = None
    try:
        if in_memory:
            dm = source
        elif uw.mpi.rank == 0:
            _, dm = _from_gmsh(
                source,
                useMultipleTags=True,
                useRegions=True,
                markVertices=True,
                comm=PETSc.COMM_SELF,
            )
        if in_memory or uw.mpi.rank == 0:
            for wall in walls:
                both = boundaries[wall.name + "Plus"]
                dm.createLabel(both.name)
                for part in (wall, seams):
                    points = dm.getStratumIS(part.name, part.value)
                    if points:
                        for point in points.getIndices():
                            dm.setLabelValue(both.name, int(point), both.value)
        if not in_memory and uw.mpi.rank == 0:
            viewer = PETSc.ViewerHDF5().create(
                source + ".h5", "w", comm=PETSc.COMM_SELF
            )
            try:
                viewer(dm)
            finally:
                viewer.destroy()
    except Exception as exc:
        problem = f"Cannot combine mesh boundary labels: {exc}"
    uw.mpi.collective_raise(problem)
    return source if in_memory else source + ".h5"


@contextmanager
def _generation(filename, in_memory, *, coordinate_dim=None, label_mode="regions", parallel_partition=None):
    """Finish root-only Gmsh work before collective DMPlex construction."""
    import gmsh

    problem = None
    if parallel_partition is not None:
        if not in_memory or parallel_partition not in ("contiguous", "morton", "parmetis"):
            raise ValueError("parallel_partition requires in_memory=True and contiguous, morton or parmetis")
        from ._parallel_tets import extract_tets, parallel_plex
    result = []
    arrays = None
    try:
        if uw.mpi.rank == 0:
            _initialize_gmsh(gmsh)
        with PETSc.Log.Event("UW_GmshGenerate"):
            yield result
        if uw.mpi.rank == 0:
            if in_memory:
                with PETSc.Log.Event("UW_GmshExtract"):
                    arrays = (_extract(gmsh, coordinate_dim, label_mode) if parallel_partition is None
                              else extract_tets(gmsh, label_mode))
            else:
                if gmsh.GMSH_API_VERSION_MAJOR >= 5:
                    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
                with PETSc.Log.Event("UW_GmshWrite"):
                    write_gmsh(filename)
    except Exception as exc:
        if uw.mpi.size == 1:
            raise
        problem = f"Gmsh mesh generation failed: {exc}"
    finally:
        if uw.mpi.rank == 0 and gmsh.isInitialized():
            gmsh.finalize()
    if parallel_partition == "morton" and uw.mpi.size > 1:
        # Avoid busy-polling on the other ranks during root-only generation.
        # Every rank enters this barrier even when Gmsh reports an error.
        import time
        ready = uw.mpi.comm.Ibarrier()
        delay = 0.00005
        while not ready.Test():
            time.sleep(delay)
            delay = min(0.002, 2 * delay)
    uw.mpi.collective_raise(problem)
    with PETSc.Log.Event("UW_GmshPlex"):
        if parallel_partition is None:
            result.append(_plex(arrays, label_mode) if in_memory else filename)
        else:
            result.append(parallel_plex(arrays, label_mode, parallel_partition))
