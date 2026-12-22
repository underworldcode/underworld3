"""Transfer first-order spherical tetrahedra and physical groups to PETSc."""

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


def _extract(gmsh):
    # Sizing fields may leave unattached nodes. Only vertices belonging to
    # volume elements should become points of the interpolated DMPlex.
    api = gmsh.model.mesh
    if set(api.getElementTypes(3)) != {4}:
        raise ValueError("In-memory transfer requires linear tetrahedra")
    cell_ids, connectivity = api.getElementsByType(4)
    used, indices = np.unique(connectivity, return_inverse=True)
    node_ids, flat, _ = api.getNodes()
    order = node_ids.argsort()
    positions = node_ids[order].searchsorted(used)
    if np.any(positions >= len(order)):
        raise ValueError("Missing Gmsh vertex")
    rows = order[positions]
    if not np.array_equal(node_ids[rows], used):
        raise ValueError("Missing Gmsh vertex")
    xyz = np.ascontiguousarray(flat.reshape(-1, 3)[rows], dtype=PETSc.RealType)
    if len(used) > np.iinfo(PETSc.IntType).max:
        raise OverflowError("Too many vertices for PETSc indices")
    cells = indices.reshape(-1, 4).astype(PETSc.IntType)
    # DMPlex expects the base normal pointing away from the fourth vertex.
    for start in range(0, len(cells), 65536):
        block = cells[start : start + 65536]
        a, b, c, d = xyz[block].transpose(1, 0, 2)
        signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
        if not np.all(signed > 0):
            raise ValueError("Degenerate or inverted Gmsh tetrahedron")
        block[:, [2, 3]] = block[:, [3, 2]]
    groups = []
    for dim, value in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(dim, value)
        if dim not in (0, 2, 3) or not name:
            raise ValueError(f"Unsupported shell physical group {dim}, {value}")
        for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, value):
            tags, nodes = api.getElementsByType({0: 15, 2: 2, 3: 4}[dim], entity)
            if dim == 3:
                loc = np.argsort(cell_ids)
                mapped = loc[cell_ids[loc].searchsorted(tags)]
            else:
                mapped = used.searchsorted(nodes)
                if np.any(mapped >= len(used)) or not np.array_equal(
                    used[mapped], nodes
                ):
                    raise ValueError(f"{name} has nodes outside the volume")
                mapped = mapped.reshape(-1, dim + 1)
            groups.append((name, int(value), dim, mapped))
    return xyz, cells, groups


def _plex(arrays):
    xyz, cells, groups = arrays
    dm = PETSc.DMPlex().createFromCellList(
        3, cells, xyz, interpolate=True, comm=PETSc.COMM_WORLD
    )
    dm.setName("uw_mesh")
    dm.markBoundaryFaces("All_Boundaries", 1001)
    names = uw.mpi.comm.bcast(sorted({g[0] for g in groups}), root=0)
    for name in names:
        dm.createLabel(name)
    vertex = dm.getDepthStratum(0)[0]
    first = dm.getHeightStratum(0)[0]
    problem = None
    try:
        for name, value, dim, mapped in groups:
            if dim == 3:
                for i in mapped:
                    dm.setLabelValue(name, first + int(i), value)
            elif dim == 0:
                for i in mapped.ravel():
                    dm.setLabelValue(name, vertex + int(i), value)
            else:
                for tri in mapped:
                    (face,) = dm.getFullJoin((tri + vertex).astype(PETSc.IntType))
                    for point in dm.getTransitiveClosure(face)[0]:
                        dm.setLabelValue(name, int(point), value)
    except Exception as exc:
        problem = f"Cannot reconstruct spherical physical groups: {exc}"
    uw.mpi.collective_raise(problem)
    return dm


@contextmanager
def _generation(filename, in_memory):
    """Finish root-only Gmsh work before collective DMPlex construction."""
    import gmsh

    problem = None
    result = []
    arrays = (
        np.empty((0, 3), dtype=PETSc.RealType),
        np.empty((0, 4), dtype=PETSc.IntType),
        [],
    )
    try:
        if uw.mpi.rank == 0:
            _initialize_gmsh(gmsh)
        with PETSc.Log.Event("UW_GmshGenerate"):
            yield result
        if uw.mpi.rank == 0:
            if in_memory:
                with PETSc.Log.Event("UW_GmshExtract"):
                    arrays = _extract(gmsh)
            else:
                if gmsh.GMSH_API_VERSION_MAJOR >= 5:
                    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
                with PETSc.Log.Event("UW_GmshWrite"):
                    write_gmsh(filename)
    except Exception as exc:
        if uw.mpi.size == 1:
            raise
        problem = f"Gmsh shell generation failed: {exc}"
    finally:
        if uw.mpi.rank == 0 and gmsh.isInitialized():
            gmsh.finalize()
    uw.mpi.collective_raise(problem)
    with PETSc.Log.Event("UW_GmshPlex"):
        result.append(_plex(arrays) if in_memory else filename)
