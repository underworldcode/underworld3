"""Distributed construction for tetrahedral Gmsh meshes with fitted interfaces."""

import ctypes as ct
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

I = PETSc.IntType
P = ct.c_void_p


def extract_tets(gmsh, mode):
    """Pack Gmsh arrays once. Surface memberships fit in one byte per vertex."""
    model = gmsh.model
    api = model.mesh
    if model.getDimension() != 3 or list(api.getElementTypes(3)) != [4]:
        raise ValueError("parallel_partition requires linear tetrahedra")
    tags, coords, _ = api.getNodes()
    _, nodes = api.getElementsByType(4)
    if len(nodes) > np.iinfo(np.int32).max or tags.max() > 4 * len(tags):
        raise ValueError(
            "Parallel transfer requires dense tags and MPI-sized connectivity"
        )
    used = np.zeros(int(tags.max()) + 1, bool)
    used[nodes] = True
    ids = np.cumsum(used, dtype=I) - 1
    keep = used[tags]
    xyz = np.empty((int(used.sum()), 3), PETSc.RealType)
    xyz[ids[tags[keep]]] = coords.reshape(-1, 3)[keep]
    # Avoid a large indirect gather when the referenced tags are consecutive.
    # Sparse tags and unused construction points still use the compact map.
    if len(xyz) == len(used) - 1 and not used[0]:
        cells = np.empty((len(nodes) // 4, 4), dtype=I)
        np.subtract(nodes, 1, out=cells.ravel(), casting="unsafe")
    else:
        cells = ids[nodes].reshape(-1, 4)
    del nodes
    groups = []
    interfaces = {}
    embedded = {
        tag
        for _, volume in model.getEntities(3)
        for dim, tag in api.getEmbedded(3, volume)
        if dim == 2
    }
    next_bit = 1
    flags = np.zeros(len(xyz), np.uint8)
    classified = np.zeros(len(xyz), I)
    for depth, tag in model.getPhysicalGroups():
        name = model.getPhysicalName(depth, tag)
        entities = model.getEntitiesForPhysicalGroup(depth, tag)
        layer = mode == "sets" and name in ("Inner", "Outer")
        if depth == 3 and name != "Elements" and not layer:
            raise ValueError(f"Unexpected volume group {name}")
        # An embedded patch or shared interface is not an exterior face.
        # Preserve its actual triangles, including the open rim of a patch.
        internal = depth == 2 and (
            name == "Internal" or any(e in embedded for e in entities)
        )
        bit = 0
        if internal:
            interfaces[name] = np.concatenate(
                [ids[api.getElementsByType(2, e)[1]].reshape(-1, 3) for e in entities]
            )
        elif depth != 3:
            bit = next_bit
            next_bit <<= 1
        if bit > 255:
            raise ValueError("Too many boundary groups")
        for entity in entities:
            if bit:
                v = api.getNodes(depth, entity, includeBoundary=True)[0]
                flags[ids[v[used[v]]]] |= bit
            # For the layered box retain each volume's specific tag. The
            # overlapping Elements group covers both layers.
            if mode == "regions" or (mode == "sets" and name != "Elements"):
                v = api.getNodes(depth, entity, includeBoundary=False)[0]
                classified[ids[v[used[v]]]] = tag
        groups.append((name, int(tag), int(depth), bit))
    return cells, xyz, flags, classified, groups, interfaces


def _morton(comm, cells, xyz, *, global_ids=None, bounds=None):
    """Distributed sample sort of 30-bit centroid Morton keys."""
    lo, hi = (xyz.min(axis=0),xyz.max(axis=0)) if bounds is None else bounds
    scale = 1023 / (hi - lo)
    keys = np.empty(len(cells), np.uint32)
    for start in range(0, len(cells), 65536):
        block = cells[start : start + 65536]
        q = ((xyz[block].mean(axis=1) - lo) * scale).astype(np.uint32)
        for shift, mask in [
            (16, 0x030000FF),
            (8, 0x0300F00F),
            (4, 0x030C30C3),
            (2, 0x09249249),
        ]:
            q = (q | (q << shift)) & mask
        keys[start : start + len(block)] = q[:, 0] | (q[:, 1] << 1) | (q[:, 2] << 2)
    order = keys.argsort(kind="stable")
    sorted_keys = keys[order]
    # A common stride weights each block by its tet count. Equal numbers
    # of samples per block over-represent small inner shell sectors.
    stride = max(1, len(cells) // (32 * comm.size))
    if global_ids is not None and comm.size >= 64:
        total = comm.allreduce(len(cells))
        stride = max(1, total // (32 * comm.size**2))
    samples = sorted_keys[stride//2::stride] if global_ids is not None and comm.size >= 64 else sorted_keys[::stride]
    pool = np.sort(np.concatenate(comm.allgather(samples)))
    cuts = pool[np.arange(1, comm.size) * len(pool) // comm.size]
    send = np.diff(np.r_[0, sorted_keys.searchsorted(cuts), len(cells)]) * 4
    recv = np.empty_like(send)
    comm.Alltoall(send, recv)
    out = np.empty((int(recv.sum()) // 4, 4), I)
    typ = MPI.INT32_T if I == np.int32 else MPI.INT64_T
    payload = cells[order]
    if global_ids is not None:
        payload = global_ids[payload]
    comm.Alltoallv([payload, send, typ], [out, recv, typ])
    return out


def _build(comm, cells, xyz, *, total_vertices=None):
    """Use the two PETSc parallel builders missing from petsc4py 3.25."""
    lib = ct.CDLL(PETSc.__file__)
    integer = ct.c_int32 if I == np.int32 else ct.c_int64

    def call(fn, types, *args):
        fn.argtypes = types
        fn.restype = ct.c_int
        ierr = fn(*args)
        if ierr:
            raise PETSc.Error(ierr)

    dm = PETSc.DMPlex().create(comm=comm)
    dm.setDimension(3)
    sf = P()
    if total_vertices is None:
        total_vertices = len(xyz)
        a, b = (len(xyz) * i // comm.size for i in (comm.rank, comm.rank + 1))
    else:
        a,b=0,len(xyz)
    try:
        call(
            lib.DMPlexBuildFromCellListParallel,
            [P] + [integer] * 4 + [P] * 3,
            dm.handle,
            len(cells),
            b - a,
            total_vertices,
            4,
            cells.ctypes.data,
            ct.byref(sf),
            None,
        )
        dm.interpolate()
        call(
            lib.DMPlexBuildCoordinatesFromCellListParallel,
            [P, integer, P, P],
            dm.handle,
            3,
            sf,
            xyz[a:b].ctypes.data,
        )
    finally:
        if sf:
            call(lib.PetscSFDestroy, [P], ct.byref(sf))
    dm.setAttr("_uw_gmsh_tets", True)
    dm.setName("uw_mesh")
    return dm


def _interface_faces(dm, vertices, triangles, first):
    """Match the exact Gmsh triples to locally present DMPlex faces."""
    lo, hi = dm.getHeightStratum(1)
    points = []
    for start in range(0, len(triangles), 32768):
        block = triangles[start : start + 32768]
        local = np.minimum(vertices.searchsorted(block), len(vertices) - 1)
        present = np.all(vertices[local] == block, axis=1)
        for ids in (local[present] + first).astype(I):
            # All three nodes may occur locally without this triangle.
            points.extend(int(p) for p in dm.getFullJoin(ids) if lo <= p < hi)
    return np.asarray(points, dtype=I)


def _labels(dm, vertices, flags, classified, groups, mode, comm, interfaces):
    from underworld3.utilities._plex_topology import closure_points

    dm.markBoundaryFaces("All_Boundaries", 1001)
    boundary = dm.getStratumIS("All_Boundaries", 1001)
    faces = boundary.getIndices() if boundary else np.empty(0, I)
    first = dm.getDepthStratum(0)[0]
    masks = np.empty(0, np.uint8)
    if len(faces):
        corners = closure_points(dm, faces, 0) - first
        masks = np.bitwise_and.reduce(flags[vertices[corners]], axis=1)
    if comm.allreduce(int(np.count_nonzero(masks == 0))):
        raise ValueError("Unclassified physical boundary faces")
    if mode == "sets":
        tags = classified[vertices]
        volumes = [v for _, v, depth, _ in groups if depth == 3]
        dm.createLabel("Vertex Sets")
        for name, value, _, _ in groups:
            selected = np.isin(tags, volumes) if name == "Elements" else tags == value
            points = np.asarray(first + np.flatnonzero(selected), dtype=I)
            index = PETSc.IS().createGeneral(points, comm=PETSc.COMM_SELF)
            dm.getLabel("Vertex Sets").setStratumIS(value, index)
            index.destroy()
    for name, value, depth, bit in groups:
        # BoxInternalBoundary reconstructs the layer cells after refinement.
        if mode == "sets" and depth == 3 and name != "Elements":
            continue
        if depth == 3:
            points = np.arange(*dm.getHeightStratum(0), dtype=I)
        elif name in interfaces:
            points = _interface_faces(dm, vertices, interfaces[name], first)
        elif depth == 2:
            points = faces[(masks & bit) != 0]
        else:
            points = first + np.flatnonzero(flags[vertices] & bit)
        if mode == "regions":
            points = np.r_[
                points, first + np.flatnonzero(classified[vertices] == value)
            ]
        index = PETSc.IS().createGeneral(np.asarray(points, I), comm=PETSc.COMM_SELF)
        if mode == "sets":
            stack = "Cell Sets" if depth == 3 else "Face Sets"
            dm.createLabel(stack)
            dm.getLabel(stack).setStratumIS(value, index)
        if mode != "sets" or depth != 3:
            dm.createLabel(name)
            label = dm.getLabel(name)
            label.setStratumIS(value, index)
        index.destroy()
        if mode == "shell" and depth == 2:
            complete = ct.CDLL(PETSc.__file__).DMPlexLabelComplete
            complete.argtypes = [P, P]
            ierr = complete(dm.handle, label.handle)
            if ierr:
                raise PETSc.Error(ierr)


def parallel_plex(arrays, mode, method):
    comm = MPI.COMM_WORLD
    meta = None
    if comm.rank == 0:
        source, xyz, flags, classified, groups, interfaces = arrays
        meta = len(source), len(xyz), groups, {k: len(v) for k, v in interfaces.items()}
    nc, nv, groups, sizes = comm.bcast(meta)
    if nc < comm.size:
        raise ValueError("Need at least one tetrahedron per rank")
    if method == "parmetis" and not PETSc.Sys.hasExternalPackage("parmetis"):
        raise RuntimeError("PETSc needs ParMETIS for this partition")
    with PETSc.Log.Event("UW_CellScatter"):
        if comm.rank:
            source = None
            xyz = np.empty((nv, 3), PETSc.RealType)
            flags, classified = np.empty(nv, np.uint8), np.empty(nv, I)
            interfaces = {k: np.empty((n, 3), I) for k, n in sizes.items()}
        for buf in (xyz, flags, classified, *interfaces.values()):
            comm.Bcast(buf)
        counts = np.diff(np.arange(comm.size + 1, dtype=np.int64) * nc // comm.size)
        cells = np.empty((counts[comm.rank], 4), I)
        typ = MPI.INT32_T if I == np.int32 else MPI.INT64_T
        comm.Scatterv([source, counts * 4, typ] if not comm.rank else None, cells)
    with PETSc.Log.Event("UW_CellPartition"):
        if method != "contiguous" and comm.size > 1:
            cells = _morton(comm, cells, xyz)
        if not comm.allreduce(len(cells), op=MPI.MIN):
            raise ValueError("Empty Morton partition, reduce the number of ranks")
        bad = 0
        for start in range(0, len(cells), 65536):
            block = cells[start : start + 65536]
            a, b, c, d = xyz[block].transpose(1, 0, 2)
            bad += np.count_nonzero(
                ~(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0)
            )
            block[:, [0, 1]] = block[:, [1, 0]]
        if comm.allreduce(int(bad)):
            raise ValueError("Invalid Gmsh tetrahedra")
    with PETSc.Log.Event("UW_ParallelBuild"):
        dm = _build(comm, cells, xyz)
    with PETSc.Log.Event("UW_ParallelLabels"):
        _labels(dm, np.unique(cells), flags, classified, groups, mode, comm, interfaces)
    if method == "parmetis" and comm.size > 1:
        with PETSc.Log.Event("UW_GraphPartition"):
            dm.getPartitioner().setType("parmetis")
            dm.distribute(overlap=0)
    return dm
