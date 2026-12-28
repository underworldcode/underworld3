"""Distributed CAD skins, HXT tetrahedra and Morton DMPlex assembly."""

from collections import defaultdict
from itertools import chain

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from petsc4py import PETSc

from . import _parallel_tets as pt
from ._gmsh_transfer import _initialize_gmsh
from ._hxt_blocks import _Walls, _brick_grid, _volume, _wait
from ._sphere_surface import _flip_creased_sphere_edges


def _geographic(w, corners, counts):
    import gmsh

    ranks = len(w.blocks)
    shape = (1, 1, ranks) if ranks <= 32 else (ranks // 16, 4, 4)
    if any(n < b for n, b in zip(counts, shape)):
        raise ValueError("Each geographic block needs at least one interval per axis")
    cuts = [np.arange(b + 1) * n // b for n, b in zip(counts, shape)]
    top, bottom = corners.reshape(2, 4, 3)

    def position(i, j, k):
        u, v, t = i / counts[0], j / counts[1], k / counts[2]
        a, b, c, d = top + (bottom - top) * t
        if u == 0 or u == 1:
            start, end = (a, d) if u == 0 else (b, c)
            return start if v == 0 else end if v == 1 else start + v * (end - start)
        return (1 - v) * (a + u * (b - a)) + v * (d + u * (c - d))

    subdivisions = _brick_grid(
        w,
        cuts,
        position,
        ("South", "East", "North", "West"),
        ("Surface", "Bottom"),
        lambda i, j, k: None,
        [np.diff(a) for a in cuts],
    )
    w.geo.synchronize()
    api = gmsh.model.mesh
    for tag, n in subdivisions.items():
        api.setTransfiniteCurve(tag, int(n) + 1)
    for f in w.faces.values():
        api.setTransfiniteSurface(f)


def _phase(comm, work):
    """Propagate worker exceptions before starting another exchange."""
    problem = result = None
    try:
        result = work()
    except Exception as exc:
        problem = f"Distributed HXT rank {comm.rank}, {work.__name__}: {exc}"
    _wait(comm, problem)
    return result


def _curves(gmsh, shape, args, h, ranks, rank, threads):
    _initialize_gmsh(gmsh)
    m = gmsh.model
    m.add("Shared surfaces")
    for key, value in (
        ("General.Terminal", 0),
        ("Mesh.Renumber", 0),
        ("General.NumThreads", threads),
        ("Mesh.MeshOnlyVisible", 1),
        ("Mesh.MeshOnlyEmpty", 1),
    ):
        gmsh.option.setNumber(key, value)
    w = _Walls(m.geo, h, ranks)
    shape(w, *args)
    if shape is not _geographic:
        w.geo.synchronize()
    # Small CAD incidence tables are identical on the generating ranks.
    users = defaultdict(set)
    for i, block in enumerate(w.blocks):
        for skin, sheets in block:
            for f in skin + sheets:
                users[f].add(i)
    owners = {f: (f - 1) % ranks for f in users}
    edge_users = defaultdict(set)
    for f in users:
        for _, e in m.getBoundary([(2, f)], oriented=False):
            edge_users[e].add(owners[f])
    edges = {e: min(group) for e, group in edge_users.items()}
    m.setVisibility(m.getEntities(1) + m.getEntities(2), 0)
    owned = [e for e, owner in edges.items() if owner == rank]
    if owned:
        m.setVisibility([(1, e) for e in owned], 1)
    m.mesh.generate(1)
    out = [{} for _ in range(ranks)]
    for e in owned:
        _, x, t = m.mesh.getNodes(1, e)
        for dest in edge_users[e] - {rank}:
            out[dest][e] = (x, t)
    return w, users, owners, edges, out


def _nodes(api, entity):
    tags, x, t = api.getNodes(*entity)
    if entity[0] == 1:
        order = np.argsort(t)
        return tags[order], x.reshape(-1, 3)[order]
    return tags, x.reshape(-1, 3)


def _faces(gmsh, w, owners, edges, incoming, rank):
    m = gmsh.model
    api = m.mesh
    next_id = int(api.getNodes()[0].max()) + 1
    # Use the owner's parametric order, including the original CAD end points.
    ends = {e: (a, b) for (a, b), e in w.edges.items() if e > 0}
    for packet in incoming:
        for e, (x, t) in packet.items():
            u, v = [int(api.getNodes(0, p)[0][0]) for p in ends[e]]
            ids = np.arange(next_id, next_id + len(t))
            next_id += len(t)
            if len(t):
                api.addNodes(1, e, ids, x, t)
            line = np.r_[u, ids[np.argsort(t)], v]
            api.addElementsByType(
                e, 1, [], np.column_stack([line[:-1], line[1:]]).ravel()
            )
    mine = [f for f in owners if owners[f] == rank]
    m.setVisibility([(2, f) for f in mine], 1, recursive=True)
    api.generate(2)
    if w.centre is not None:
        _flip_creased_sphere_edges(w.centre)
    # Only topological counts are exchanged globally, never the full coordinates.
    entities = [
        (0, p)
        for p in set(chain.from_iterable(ends.values()))
        if (p - 1) % len(w.blocks) == rank
    ]
    entities.extend((1, e) for e in edges if edges[e] == rank)
    entities.extend((2, f) for f in mine)
    return {key: len(api.getNodes(*key)[0]) for key in entities}


def _surface_data(gmsh, w, owners, users, edges, ranges, rank):
    m = gmsh.model
    api = m.mesh
    count = int(api.getNodes()[0].max()) + 1
    ids = np.full(count, -1, pt.I)
    xyz = np.empty((count, 3))
    owned = []
    incidence = defaultdict(set)
    for name, faces in w.names.items():
        for f in faces:
            incidence[2, f].add(name)
            for edge in m.getBoundary([(2, f)], oriented=False):
                incidence[edge].add(name)
                for vertex in m.getBoundary([edge], oriented=False):
                    incidence[vertex].add(name)
    for entity, (owner, start, n) in ranges.items():
        if not n:
            continue
        tags, x = _nodes(api, entity)
        if not len(tags) and owner != rank:
            continue
        if len(tags) != n:
            raise ValueError(f"Inconsistent node count on {entity}")
        ids[tags] = np.arange(start, start + n, dtype=pt.I)
        xyz[tags] = x
        if owner == rank:
            owned.append(x)
    labels = {name: [] for name in w.names}
    out = [{} for _ in w.blocks]
    for f, owner in owners.items():
        if rank != owner:
            continue
        tri = api.getElementsByType(2, f)[1].reshape(-1, 3)
        nodes, local = np.unique(tri.ravel(), return_inverse=True)
        if not len(nodes) or ids[nodes].min() < 0:
            raise ValueError(f"Incomplete triangulation on face {f}")
        for dest in users[f]:
            out[dest][f] = (ids[nodes], xyz[nodes], local.reshape(-1, 3).astype(pt.I))
        for name in incidence[2, f]:
            labels[name].append(ids[tri])
    return out, np.concatenate(owned), labels, incidence


def _planar_skin_cells(tet, wall, exterior):
    """Peel roundoff-thick caps on planar geographic walls before assembly.

    Two wall triangles are replaced by the opposite diagonal of the same
    convex quadrilateral. Never peel a shared cut or move a vertex.
    """
    from ._tetrahedral_quality import _signed_quality

    mask = np.zeros(len(wall) + 1, np.uint8)
    for i, tri in enumerate(exterior):
        mask[tri] |= 1 << i
    remove = []
    for start in range(0, len(tet), 65536):
        chunk = tet[start : start + 65536]
        flags = np.bitwise_and.reduce(mask[np.minimum(chunk, len(wall))], axis=1)
        candidates = np.flatnonzero(flags)
        if not len(candidates):
            continue
        q = _signed_quality(wall[chunk[candidates]])
        for j in candidates[np.abs(q) < 1.0e-10]:
            ids = chunk[j]
            for i, tri in enumerate(exterior):
                if not flags[j] & (1 << i):
                    continue
                faces = tri[np.isin(tri, ids).all(axis=1)]
                if len(faces) != 2 or len(np.unique(faces)) != 4:
                    continue
                edge = np.intersect1d(*faces)
                opposite = np.setdiff1d(ids, edge)
                a, b, c, d = wall[np.r_[edge, opposite]]
                # Both diagonals must lie inside the same flat patch.
                normal = np.cross(b - a, c - a)
                length = np.linalg.norm(normal)
                scale = max(np.linalg.norm(b - a), np.linalg.norm(d - c))
                if not length or abs(normal @ (d - a)) > 1.0e-10 * length * scale:
                    continue
                if (
                    normal @ np.cross(b - a, d - a) >= 0
                    or np.cross(d - c, a - c) @ np.cross(d - c, b - c) >= 0
                ):
                    continue
                remove.append(start + j)
                break
    return np.delete(tet, remove, axis=0) if remove else tet


def _volumes(gmsh, block, packets, h, threads, exterior=()):
    pieces = {f: part for packet in packets for f, part in packet.items()}
    result = []
    for skin, embedded in block:
        faces = [pieces[f] for f in skin + embedded]
        nodes, first = np.unique(
            np.concatenate([p[0] for p in faces]), return_index=True
        )
        wall = np.concatenate([p[1] for p in faces])[first]
        triangles = [nodes.searchsorted(ids)[tri] + 1 for ids, _, tri in faces]
        surfaces = [np.concatenate(triangles[: len(skin)]), *triangles[len(skin) :]]
        ids, interior, tet = _volume(gmsh, (nodes, wall, surfaces), h, threads)
        if exterior:
            physical = [tri - 1 for f, tri in zip(skin, triangles) if f in exterior]
            tet = _planar_skin_cells(tet, wall, physical)
        result.append(((ids, interior, tet), wall))
    return result


def _local_cells(parts, start):
    cells, ids, points = [], [], []
    shift = 0
    for (nodes, interior, tet), wall in parts:
        ids.extend((nodes, np.arange(start, start + len(interior), dtype=pt.I)))
        points.extend((wall, interior))
        cells.append(tet + shift)
        shift += len(wall) + len(interior)
        start += len(interior)
    if not parts:
        return np.empty((0, 4), pt.I), np.empty((0, 3)), np.empty(0, pt.I)
    return np.concatenate(cells), np.concatenate(points), np.concatenate(ids)


def _coordinates(comm, transfer, owned, total):
    """Rebalance contiguous vertex ownership separately from Morton cell ownership."""
    cuts = np.arange(comm.size + 1, dtype=np.int64) * total // comm.size
    send = [[] for _ in range(comm.size)]
    for start, x in owned:
        for r in range(comm.size):
            a, b = max(start, cuts[r]), min(start + len(x), cuts[r + 1])
            if a < b:
                send[r].append((a, x[a - start : b - start]))
    packets = transfer.alltoall(send)
    chunks = sorted(chain.from_iterable(packets), key=lambda item: item[0])
    end = cuts[comm.rank]
    for start, x in chunks:
        if start != end:
            end = -1
            break
        end += len(x)
    if comm.allreduce(int(end != cuts[comm.rank + 1])):
        raise RuntimeError("Incomplete distributed vertex ownership")
    return np.ascontiguousarray(
        np.concatenate([x for _, x in chunks]), dtype=PETSc.RealType
    )


def _interfaces(comm, transfer, vertices, triangles, nwall):
    """Route exact internal triples by their smallest global vertex ID."""

    def bucket(ids):
        return (ids.astype(np.int64) * comm.size) // nwall

    anchor = triangles.min(axis=1)
    order = anchor.argsort()
    cuts = np.searchsorted(bucket(anchor[order]), np.arange(1, comm.size))
    directory = np.concatenate(transfer.alltoall(np.split(triangles[order], cuts)))
    keys = directory.min(axis=1)
    surface_vertices = vertices[vertices < nwall]
    subsets = np.split(
        surface_vertices,
        np.searchsorted(bucket(surface_vertices), np.arange(1, comm.size)),
    )
    queries = transfer.alltoall(subsets)
    nearby = np.concatenate(
        transfer.alltoall([directory[np.isin(keys, v)] for v in queries])
    )
    indices = vertices.searchsorted(nearby)
    present = np.all(vertices[np.minimum(indices, len(vertices) - 1)] == nearby, axis=1)
    return indices[present].astype(pt.I)


def _assemble(comm, transfer, parts, owned, ranges, meta, mode):
    groups, bands, internal, expected = meta
    nwall = sum(n for _, _, n in ranges.values())
    sizes = comm.allgather(sum(len(part[0][1]) for part in parts))
    start = nwall + sum(sizes[: comm.rank])
    total = nwall + sum(sizes)
    cells, xyz, gids = _local_cells(parts, start)
    lower = xyz.min(axis=0, initial=np.inf)
    upper = xyz.max(axis=0, initial=-np.inf)
    comm.Allreduce(MPI.IN_PLACE, lower, op=MPI.MIN)
    comm.Allreduce(MPI.IN_PLACE, upper, op=MPI.MAX)
    with PETSc.Log.Event("UW_CellPartition"):
        bad = 0
        for i in range(0, len(cells), 32768):
            chunk = cells[i : i + 32768]
            a, b, c, d = xyz[chunk].transpose(1, 0, 2)
            bad += np.count_nonzero(
                ~(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0)
            )
            chunk[:, [2, 3]] = chunk[:, [3, 2]]
        if comm.allreduce(int(bad)):
            raise ValueError("Invalid HXT tetrahedra")
        local = pt._morton(comm, cells, xyz, global_ids=gids, bounds=(lower, upper))
        if comm.allreduce(int(not len(local))):
            raise ValueError("Empty Morton partition")
        del cells, xyz, gids
        if parts:
            del chunk
    with PETSc.Log.Event("UW_HXTCoordinates"):
        if parts:
            owned.append((start, np.concatenate([p[0][1] for p in parts])))
        parts.clear()
        coords = _coordinates(comm, transfer, owned, total)
        owned.clear()
    with PETSc.Log.Event("UW_ParallelBuild"):
        dm = pt._build(comm, local, coords, total_vertices=total)
    with PETSc.Log.Event("UW_ParallelLabels"):
        vertices = np.unique(local)
        ends, mask, values = map(np.asarray, zip(*bands))
        index = np.searchsorted(ends, vertices, side="right")
        flags = mask[index].astype(np.uint8)
        classified = values[index].astype(pt.I)
        interfaces = {
            name: _interfaces(comm, transfer, vertices, tri, nwall)
            for name, tri in internal.items()
        }
        pt._labels(
            dm,
            np.arange(len(vertices), dtype=pt.I),
            flags,
            classified,
            groups,
            mode,
            comm,
            interfaces,
        )
        first, last = dm.getHeightStratum(1)
        unique = dm.createPointNumbering().getIndices().copy() >= 0
        for name, (value, count) in expected.items():
            label = dm.getStratumIS(name, value)
            faces = label.getIndices() if label else np.empty(0, dtype=pt.I)
            actual = int(unique[faces[(faces >= first) & (faces < last)]].sum())
            if comm.allreduce(actual) != count:
                raise RuntimeError(
                    f"Distributed HXT lost or duplicated faces on {name}"
                )
    return dm


def _distributed(shape, args, h, boundaries, mode, ranks, threads):
    import underworld3 as uw
    import gmsh

    comm = uw.mpi.comm
    rank = comm.rank
    active = rank < ranks
    transfer = pkl5.Intracomm(comm)
    owned = []

    def exchange(out):
        return transfer.alltoall(out + [{} for _ in range(comm.size - len(out))])

    try:
        with PETSc.Log.Event("UW_HXTCurves"):
            state = _phase(
                comm,
                lambda: (
                    _curves(gmsh, shape, args, h, ranks, rank, threads)
                    if active
                    else None
                ),
            )
            if active:
                w, users, owners, edges, out = state
            packets = exchange(out if active else [])
        with PETSc.Log.Event("UW_HXTSurface"):
            counts = _phase(
                comm,
                lambda: _faces(gmsh, w, owners, edges, packets, rank) if active else {},
            )
            ranges = {}
            offset = 0
            for worker, group in enumerate(comm.allgather(counts)):
                for key, n in sorted(group.items()):
                    ranges[key] = (worker, offset, n)
                    offset += n
            result = _phase(
                comm,
                lambda: (
                    _surface_data(gmsh, w, owners, users, edges, ranges, rank)
                    if active
                    else None
                ),
            )
            if active:
                faces, points, labels, incidence = result
                owned.append(
                    (
                        min(
                            start
                            for worker, start, n in ranges.values()
                            if worker == rank
                        ),
                        points,
                    )
                )
            packets = exchange(faces if active else [])
            del result, state
            if active:
                del faces, out, points
        with PETSc.Log.Event("UW_HXTVolume"):
            parts = _phase(
                comm,
                lambda: (
                    _volumes(
                        gmsh,
                        w.blocks[rank],
                        packets,
                        h,
                        threads,
                        (
                            set(chain.from_iterable(w.names.values()))
                            if shape is _geographic
                            else ()
                        ),
                    )
                    if active
                    else []
                ),
            )
            del packets
    finally:
        if active and gmsh.isInitialized():
            gmsh.finalize()
    # Only per-entity ranges, names and counts are shared by all ranks.
    definition = None
    if rank == 0:
        groups = []
        bits = {}
        for name in sorted(w.names):
            bit = 0 if name in w.internal else 1 << len(bits)
            if bit:
                bits[name] = bit
            groups.append((name, boundaries[name].value, 2, bit))
        groups.append(("Elements", 99999, 3, 0))
        bands = []
        for key, (_, start, n) in ranges.items():
            names = incidence[key]
            mask = sum(bits.get(name, 0) for name in names)
            value = (
                boundaries[next(iter(names))].value
                if len(names) == 1
                else (0 if names else 99999)
            )
            bands.append((start + n, mask, value))
        bands.append((np.iinfo(pt.I).max, 0, 99999))
        definition = groups, bands, sorted(w.internal)
    groups, bands, names = comm.bcast(definition)
    internal = {}
    expected = {}
    exterior = 0
    for name, value, dim, bit in groups:
        if dim != 2:
            continue
        tris = labels[name] if active else []
        count = comm.allreduce(sum(map(len, tris)))
        expected[name] = (value, count)
        if name in names:
            internal[name] = np.concatenate(tris) if tris else np.empty((0, 3), pt.I)
        else:
            exterior += count
    expected["All_Boundaries"] = (1001, exterior)
    with PETSc.Log.Event("UW_GmshPlex"):
        return _assemble(
            comm,
            transfer,
            parts,
            owned,
            ranges,
            (groups, bands, internal, expected),
            mode,
        )
