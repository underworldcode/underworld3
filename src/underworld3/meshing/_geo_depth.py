"""Conforming HXT depth intervals for RegionalGeographicBox."""

import time

import numpy as np
from mpi4py.util import pkl5
from petsc4py import PETSc
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import _parallel_tets as pt
from ._gmsh_transfer import _initialize_gmsh

# Independent Gmsh curve parametrisations incur small integration errors.
# Compare already identified vertices relative to the full box extent.
_WALL_RTOL = 2e-8


def _grid(triangles, edges, shape):
    """Index a transfinite face by graph distance from two adjacent edges."""
    # Every triangle edge advances by at most one row and one column.
    # The shortest path to an edge therefore gives the exact grid index.
    nodes, local = np.unique(triangles.ravel(), return_inverse=True)
    if len(nodes) != np.prod(shape) or len(triangles) != 2 * (shape[0] - 1) * (
        shape[1] - 1
    ):
        raise ValueError("HXT changed the transfinite wall grid")
    rows = local.reshape(-1, 3)
    graph = csr_matrix(
        (np.ones(len(local)), (local, np.roll(rows, 1, axis=1).ravel())),
        shape=(len(nodes), len(nodes)),
    )
    coords = [
        dijkstra(
            graph,
            directed=False,
            indices=nodes.searchsorted(edge),
            unweighted=True,
            min_only=True,
        )
        for edge in edges
    ]
    grid = np.full(shape, -1, dtype=pt.I)
    grid[tuple(np.asarray(coords, dtype=pt.I))] = nodes
    if np.any(grid < 0):
        raise ValueError("Nonconforming geographic wall grid")
    return grid


def _extract(api, counts, volume):
    nx, ny, nz = counts
    tags, coords, _ = api.getNodes()
    lookup = np.full(int(tags.max()) + 1, -1, pt.I)
    lookup[tags] = np.arange(len(tags))
    walls = {}
    # Gmsh curve pairs at the origin of each wall's transfinite grid.
    layout = (
        (4, 1, nx, ny),
        (8, 5, nx, ny),
        (9, 1, nx, nz),
        (10, 2, ny, nz),
        (11, 3, nx, nz),
        (12, 4, ny, nz),
    )
    for tag, (u, v, nu, nv) in enumerate(layout, 1):
        tri = lookup[api.getElementsByType(2, tag)[1]].reshape(-1, 3)
        edges = [lookup[api.getNodes(1, e, includeBoundary=True)[0]] for e in (u, v)]
        walls[tag] = (_grid(tri, edges, (nu + 1, nv + 1)), tri)
    cells = None
    if volume:
        cells = lookup[api.getElementsByType(4)[1]].reshape(-1, 4)
        if not len(cells) or cells.min() < 0:
            raise ValueError("Incomplete HXT tetrahedra")
    return cells, coords.reshape(-1, 3), walls


def _canonical(tri):
    t = np.sort(tri, axis=1)
    return t[np.lexsort(t.T)]


def _join(pieces, reference, boundaries):
    """Weld matching horizontal faces and verify all six exterior grids."""
    _, wall, expected = reference
    tol = _WALL_RTOL * np.ptp(wall, axis=0).max()
    mapping = np.full(len(wall), -1, pt.I)
    exterior = {i: [] for i in expected}
    blocks, points = [], []
    offset = 0
    for i, (tet, xyz, faces) in enumerate(pieces):
        top, tri = faces[1]
        keep = np.ones(len(xyz), bool)
        if i:
            keep[top] = False
        ids = np.empty(len(xyz), pt.I)
        ids[keep] = np.arange(offset, offset + keep.sum(), dtype=pt.I)
        if i:
            ids[top] = base_ids
            if np.max(abs(xyz[top] - base_coords)) > tol or not np.array_equal(
                _canonical(ids[tri]), base_tri
            ):
                raise ValueError("Incompatible depth interface triangles")
        base, tri = faces[2]
        base_coords, base_ids = xyz[base], ids[base]
        base_tri = _canonical(ids[tri])
        for tag, (grid, tri) in faces.items():
            if (tag == 1 and i) or (tag == 2 and i < len(pieces) - 1):
                continue
            ref = expected[tag][0]
            if tag > 2:
                layers = grid.shape[1] - 1
                ref = ref[:, i * layers : (i + 1) * layers + 1]
            old = mapping[ref]
            if np.any((old >= 0) & (old != ids[grid])):
                raise ValueError("Inconsistent geographic edge connectivity")
            mapping[ref] = ids[grid]
            exterior[tag].append(ids[tri])
        points.append(xyz[keep])
        offset += int(keep.sum())
        blocks.append(ids[tet])
    xyz = np.concatenate(points)
    if (
        np.any(mapping < 0)
        or len(np.unique(mapping)) != len(wall)
        or np.max(abs(xyz[mapping] - wall)) > tol
    ):
        raise ValueError("Geographic exterior does not match the original walls")
    xyz[mapping] = wall
    flags = np.zeros(offset, np.uint8)
    classified = np.zeros(offset, pt.I)
    groups = []
    names = ("Surface", "Bottom", "South", "East", "North", "West")
    for tag, name in enumerate(names, 1):
        value = boundaries[name].value
        tri = np.concatenate(exterior[tag])
        if not np.array_equal(_canonical(tri), _canonical(mapping[expected[tag][1]])):
            raise ValueError(f"Changed exterior triangulation on {name}")
        bit = 1 << (value - 1)
        verts = np.unique(tri)
        flags[verts] |= bit
        classified[verts] = value
        groups.append((name, value, 2, bit))
    # Gmsh classifies edge and corner nodes on lower-dimensional entities.
    classified[flags == 0] = 99999
    classified[(flags & (flags - 1)) != 0] = 0
    groups.append(("Elements", 99999, 3, 0))
    return np.concatenate(blocks), xyz, flags, classified, groups, {}


def _generate(build, rank, count, counts):
    import gmsh

    reference = None
    try:
        _initialize_gmsh(gmsh)
        with PETSc.Log.Event("UW_GmshGenerate"):
            if rank == 0:
                build(dim=2)
                reference = _extract(gmsh.model.mesh, counts, False)
                gmsh.clear()
            build(rank)
        nx, ny, nz = counts
        with PETSc.Log.Event("UW_GmshExtract"):
            return _extract(gmsh.model.mesh, (nx, ny, nz // count), True), reference
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def _assemble(build, count, counts, boundaries):
    """Generate concurrently, then join on rank zero before Morton distribution."""
    import underworld3 as uw

    comm = uw.mpi.comm
    problem = arrays = part = None
    if comm.rank < count:
        try:
            part, reference = _generate(build, comm.rank, count, counts)
        except Exception as exc:
            problem = f"Geographic block {comm.rank} failed: {exc}"
    # Idle ranks must reach the same error check before exchanging any cells.
    ready = comm.Ibarrier()
    while not ready.Test():
        time.sleep(0.001)
    uw.mpi.collective_raise(problem)
    with PETSc.Log.Event("UW_DepthJoin"):
        # Transfer large connectivity buffers separately from the Python metadata.
        pieces = pkl5.Intracomm(comm).gather(part, root=0)
        if comm.rank == 0:
            try:
                arrays = _join(pieces[:count], reference, boundaries)
            except Exception as exc:
                problem = f"Geographic assembly failed: {exc}"
        del pieces, part
    uw.mpi.collective_raise(problem)
    with PETSc.Log.Event("UW_GmshPlex"):
        return pt.parallel_plex(arrays, "regions", "morton")
