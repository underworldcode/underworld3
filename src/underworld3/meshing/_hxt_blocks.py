"""Parallel HXT volumes with a single triangulation for each shared wall."""

from collections import defaultdict
from itertools import product
import time

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from petsc4py import PETSc

from . import _parallel_tets as pt
from ._gmsh_transfer import _initialize_gmsh, _configure_volume
from ._sphere_surface import _flip_creased_sphere_edges


def _validate(count, memory, partition, simplex, algorithm, minimum, ranks=None):
    if ranks is not None:
        import underworld3 as uw

        if (
            count != 1
            or not isinstance(ranks, (int, np.integer))
            or ranks not in (8, 16, 32, 64, 128)
            or ranks > uw.mpi.size
        ):
            raise ValueError(
                "hxt_ranks requires 8, 16, 32, 64 or 128 available ranks and single-block defaults"
            )
        count = 8
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or count not in (1, 8)
    ):
        raise ValueError("gmsh_blocks must be 1 or 8")
    if count == 1:
        return minimum
    import underworld3 as uw

    if (
        not memory
        or partition != "morton"
        or not simplex
        or algorithm not in (None, 10)
    ):
        raise ValueError(
            "gmsh_blocks=8 requires 3D in-memory Morton tetrahedra and HXT"
        )
    if uw.mpi.size < count:
        raise ValueError("gmsh_blocks=8 requires at least eight MPI ranks")
    return max(0.2, minimum or 0.2)


def _check_quality(mesh, minimum):
    from ._tetrahedral_quality import _owned_cells, _signed_quality

    dm = mesh.dm
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    cells = _owned_cells(dm)
    worst = np.inf
    for start in range(0, len(cells), 32768):
        q = _signed_quality(xyz[cells[start : start + 32768]])
        worst = min(worst, float(q.min())) if np.isfinite(q).all() else -np.inf
    worst = dm.comm.tompi4py().allreduce(worst, op=MPI.MIN)
    if not worst > minimum:
        raise RuntimeError(
            f"HXT minimum scaled Jacobian {worst:g} must exceed {minimum:g}"
        )


class _Walls:
    """Reuse CAD curves and surfaces by their topological point tags."""

    def __init__(self, geo, h, count=8):
        self.geo = geo
        self.h = h
        self.edges = {}
        self.faces = {}
        self.names = defaultdict(set)
        self.blocks = [[] for _ in range(count)]
        self.internal = set()
        self.centre = None

    def point(self, x):
        return self.geo.addPoint(*x, self.h)

    def face(self, ring, name=None, arcs=(), sphere=False):
        key = frozenset(ring)
        if key not in self.faces:
            lines = []
            for i, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
                if (a, b) not in self.edges:
                    edge = (
                        self.geo.addCircleArc(a, self.origin, b)
                        if i in arcs
                        else self.geo.addLine(a, b)
                    )
                    self.edges[a, b] = edge
                    self.edges[b, a] = -edge
                lines.append(self.edges[a, b])
            loop = self.geo.addCurveLoop(lines)
            self.faces[key] = (
                self.geo.addSurfaceFilling([loop], sphereCenterTag=self.origin)
                if sphere
                else self.geo.addPlaneSurface([loop])
            )
        tag = self.faces[key]
        if name:
            self.names[name].add(tag)
        return tag

    def layer(self, rank, lo, hi, lower, upper, sides):
        curved = self.centre is not None
        arcs = range(len(lo)) if curved else ()
        faces = [self.face(lo, lower, arcs, curved), self.face(hi, upper, arcs, curved)]
        for i, name in enumerate(sides):
            j = (i + 1) % len(lo)
            faces.append(
                self.face([lo[i], lo[j], hi[j], hi[i]], name, (0, 2) if curved else ())
            )
        self.blocks[rank].append((faces, []))


def _brick_grid(w, axes, position, sides, ends, label, counts=None):
    """Share every edge and face of a structured partition of the CAD domain."""
    nx, ny, nz = [len(a) - 1 for a in axes]
    points = {}
    subdivisions = {}
    for key in product(range(nx + 1), range(ny + 1), range(nz + 1)):
        points[key] = w.point(position(*(a[i] for a, i in zip(axes, key))))
    for rank, (i, j, k) in enumerate(product(range(nx), range(ny), range(nz))):
        rings = []
        for z in (k, k + 1):
            rings.append(
                [
                    points[x, y, z]
                    for x, y in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                ]
            )
        walls = [
            sides[0] if not j else None,
            sides[1] if i + 1 == nx else None,
            sides[2] if j + 1 == ny else None,
            sides[3] if not i else None,
        ]
        w.layer(
            rank,
            *rings,
            ends[0] if not k else label(i, j, k),
            ends[1] if k + 1 == nz else label(i, j, k + 1),
            walls,
        )
    if counts is not None:
        # Include the far edges of the outermost blocks.
        for key, tag in points.items():
            for dim, index in enumerate(key):
                if index < len(counts[dim]):
                    other = list(key)
                    other[dim] += 1
                    subdivisions[abs(w.edges[tag, points[tuple(other)]])] = counts[dim][
                        index
                    ]
    return subdivisions


def _tiled_box(w, lo, hi, interface, patches):
    """Use compact blocks when internal planes and patch rims fit the grid."""
    nz = len(w.blocks) // 16
    axes = [np.linspace(a, b, n + 1) for a, b, n in zip(lo, hi, (4, 4, nz))]
    if interface is not None:
        if not lo[2] < interface < hi[2]:
            raise ValueError("Internal plane must lie inside the box")
        k = int(np.clip(round(nz * (interface - lo[2]) / (hi[2] - lo[2])), 1, nz - 1))
        axes[2] = np.r_[
            np.linspace(lo[2], interface, k + 1),
            np.linspace(interface, hi[2], nz - k + 1)[1:],
        ]
        w.internal.add("Internal")
    labels = {}
    for name, poly, _ in patches:
        if len(poly) != 4 or np.ptp(poly[:, 2]) != 0:
            return False
        # Require an exact axis-aligned rectangle with its rim on block edges.
        if not np.all(np.count_nonzero(poly != np.roll(poly, 1, axis=0), axis=1) == 1):
            return False
        bounds = []
        for axis, coords in zip(axes, poly.T):
            if not np.isin(coords, axis).all():
                return False
            bounds.append(np.searchsorted(axis, [coords.min(), coords.max()]))
        (a, b), (c, d), (z, _) = bounds
        if a == b or c == d or z in (0, nz):
            return False
        for i, j in product(range(a, b), range(c, d)):
            labels[i, j, z] = name
    w.internal.update(labels.values())

    def label(i, j, k):
        if axes[2][k] == interface:
            return "Internal"
        return labels.get((i, j, k))

    _brick_grid(
        w,
        axes,
        lambda x, y, z: (x, y, z),
        ("Front", "Right", "Back", "Left"),
        ("Bottom", "Top"),
        label,
    )
    return True


def _box(w, lo, hi, interface=None, patches=()):
    if len(w.blocks) >= 64 and _tiled_box(w, lo, hi, interface, patches):
        return
    x, y, z = lo
    X, Y, Z = hi
    count = len(w.blocks)
    cuts = np.linspace(z, Z, count + 1)
    if interface is not None:
        if not z < interface < Z:
            raise ValueError("Internal plane must lie inside the box")
        k = int(np.clip(round(count * (interface - z) / (Z - z)), 1, count - 1))
        cuts = np.r_[
            np.linspace(z, interface, k + 1),
            np.linspace(interface, Z, count + 1 - k)[1:],
        ]
        w.internal.add("Internal")
    # Keep each open patch wholly inside one block, including its rim.
    spans = [(p[:, 2].min(), p[:, 2].max()) for _, p, _ in patches]
    for i in range(1, count):
        if any(a <= cuts[i] <= b for a, b in spans):
            choices = cuts[i] + (Z - z) / count * np.array([-0.5, 0.5, -0.75, 0.75])
            valid = [
                v
                for v in choices
                if cuts[i - 1] < v < cuts[i + 1]
                and all(v < a or v > b for a, b in spans)
            ]
            if not valid:
                raise ValueError("Patch crosses HXT depth cuts. Use gmsh_blocks=1.")
            cuts[i] = valid[0]
    rings = [
        [w.point(p) for p in ((x, y, d), (X, y, d), (X, Y, d), (x, Y, d))] for d in cuts
    ]
    names = (
        ["Bottom"]
        + ["Internal" if d == interface else None for d in cuts[1:-1]]
        + ["Top"]
    )
    for i in range(count):
        w.layer(
            i,
            rings[i],
            rings[i + 1],
            names[i],
            names[i + 1],
            ["Front", "Right", "Back", "Left"],
        )
    for name, poly, _ in patches:
        w.internal.add(name)
        r = int(np.searchsorted(cuts, poly[0, 2]) - 1)
        w.blocks[r][0][1].append(w.face([w.point(p) for p in poly], name))


def _shell(w, inner, outer, internal=None):
    if not 0 < inner < outer:
        raise ValueError("Eight shell octants require positive inner radius")
    w.centre = np.zeros(3)
    w.origin = w.point(w.centre)
    radii = [inner, outer] if internal is None else [inner, internal, outer]
    sectors = 32 if len(w.blocks) >= 64 else 8
    layers = len(w.blocks) // sectors
    if layers > 1:

        def bands(a, b, n):
            if sectors == 8:
                return np.linspace(a, b, n + 1)
            # Equal volumes balance the inner and outer HXT workloads.
            return np.r_[a, np.cbrt(np.linspace(a**3, b**3, n + 1)[1:-1]), b]

        radii = bands(inner, outer, layers)
        if internal is not None:
            cut = int(
                np.clip(
                    round(layers * (internal - inner) / (outer - inner)), 1, layers - 1
                )
            )
            radii = np.r_[
                bands(inner, internal, cut),
                bands(internal, outer, layers - cut)[1:],
            ]
    if internal is not None:
        w.internal.add("Internal")
    rings = [
        {
            (axis, s): w.point(s * r * np.eye(3)[axis])
            for axis in range(3)
            for s in (-1, 1)
        }
        for r in radii
    ]
    midpoints = {}

    def triangles(level, signs):
        vertices = [rings[level][i, s] for i, s in enumerate(signs)]
        if sectors == 8:
            return [vertices]
        mid = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            key = (level, i, signs[i], j, signs[j])
            if key not in midpoints:
                direction = signs[i] * np.eye(3)[i] + signs[j] * np.eye(3)[j]
                midpoints[key] = w.point(radii[level] * direction / np.sqrt(2))
            mid.append(midpoints[key])
        return [[vertices[i], mid[i], mid[i - 1]] for i in range(3)] + [mid]

    for octant, signs in enumerate(product((-1, 1), repeat=3)):
        sections = [triangles(level, signs) for level in range(len(rings))]
        for i, (lower, upper) in enumerate(zip(sections, sections[1:])):
            for piece, (lo, hi) in enumerate(zip(lower, upper)):
                rank = octant + 8 * piece + sectors * (i if layers > 1 else 0)
                w.layer(
                    rank,
                    lo,
                    hi,
                    (
                        "Lower"
                        if not i
                        else ("Internal" if radii[i] == internal else None)
                    ),
                    (
                        "Upper"
                        if i == len(radii) - 2
                        else ("Internal" if radii[i + 1] == internal else None)
                    ),
                    [None] * 3,
                )


def _segment(w, inner, outer, lon, lat, centre):
    if not (0 < inner < outer and 0 < lon < 180 and 0 < lat < 180):
        raise ValueError(
            "HXT requires positive shell radii and extents below 180 degrees"
        )
    w.centre = np.asarray(centre)
    w.origin = w.point(w.centre)
    grid = {}
    nx, ny, nz = {
        8: (2, 2, 2),
        16: (4, 2, 2),
        32: (4, 4, 2),
        64: (4, 4, 4),
        128: (8, 4, 4),
    }[len(w.blocks)]
    for i, j in product(range(nx + 1), range(ny + 1)):
        direction = np.r_[
            np.tan(np.radians([(i / nx - 0.5) * lon, (j / ny - 0.5) * lat])), 1.0
        ]
        for k, r in enumerate(np.linspace(inner, outer, nz + 1)):
            grid[i, j, k] = w.point(
                w.centre + r * direction / np.linalg.norm(direction)
            )
    for rank, (i, j, k) in enumerate(product(range(nx), range(ny), range(nz))):
        lo, hi = [
            [grid[a, b, t] for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            for t in (k, k + 1)
        ]
        sides = [
            None if j else "South",
            "East" if i == nx - 1 else None,
            "North" if j == ny - 1 else None,
            None if i else "West",
        ]
        w.layer(
            rank,
            lo,
            hi,
            None if k else "Lower",
            "Upper" if k + 1 == nz else None,
            sides,
        )


def _surfaces(gmsh, shape, h, args):
    gmsh.model.add("Shared HXT surfaces")
    w = _Walls(gmsh.model.geo, h)
    shape(w, *args)
    w.geo.synchronize()
    api = gmsh.model.mesh
    api.generate(2)
    if w.centre is not None:
        _flip_creased_sphere_edges(w.centre)
    tags, x, _ = api.getNodes()
    index = np.full(int(tags.max()) + 1, -1, pt.I)
    index[tags] = np.arange(len(tags))
    faces = {
        f: index[api.getElementsByType(2, f)[1]].reshape(-1, 3)
        for f in w.faces.values()
    }
    # Discard construction points such as the centre of a circular arc.
    used = np.zeros(len(tags), bool)
    for tri in faces.values():
        used[tri] = True
    ids = used.cumsum(dtype=pt.I) - 1
    xyz = x.reshape(-1, 3)[used].copy()
    faces = {f: ids[t] for f, t in faces.items()}
    labels = {
        name: np.concatenate([faces[f] for f in sorted(group)])
        for name, group in w.names.items()
    }
    inputs = []
    for block in w.blocks:
        volumes = []
        for outer, embedded in block:
            skin = np.concatenate([faces[f] for f in outer])
            sheets = [faces[f] for f in embedded]
            nodes, local = np.unique(
                np.concatenate([skin, *sheets]).ravel(), return_inverse=True
            )
            offsets = np.cumsum([len(skin)] + [len(t) for t in sheets])
            volumes.append(
                (nodes, xyz[nodes], np.split(local.reshape(-1, 3) + 1, offsets[:-1]))
            )
        inputs.append(volumes)
    return inputs, (xyz, labels, w.internal)


def _volume(gmsh, part, h, threads):
    nodes, wall, surfaces = part
    gmsh.clear()
    m = gmsh.model
    m.add("HXT block")
    _configure_volume(gmsh, 10, threads)
    gmsh.option.setNumber("Mesh.Renumber", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    api = m.mesh
    faces = []
    for tri in surfaces:
        f = m.addDiscreteEntity(2)
        if not faces:
            api.addNodes(2, f, np.arange(1, len(nodes) + 1), wall.ravel())
        api.addElementsByType(f, 2, [], tri.ravel())
        faces.append(f)
    v = m.geo.addVolume([m.geo.addSurfaceLoop(faces[:1])])
    m.geo.synchronize()
    if len(faces) > 1:
        api.embed(2, faces[1:], 3, v)
    api.generate(3)
    for f, tri in zip(faces, surfaces):
        if not np.array_equal(api.getElementsByType(2, f)[1], tri.ravel()):
            raise ValueError("HXT changed a shared triangle")
    tags, x, _ = api.getNodes()
    lookup = np.full(int(tags.max()) + 1, -1, pt.I)
    lookup[tags] = np.arange(len(tags))
    xyz = x.reshape(-1, 3)
    if not np.array_equal(xyz[lookup[1 : len(nodes) + 1]], wall):
        raise ValueError("HXT moved a shared vertex")
    inside = tags > len(nodes)
    lookup[tags[inside]] = len(nodes) + np.arange(inside.sum(), dtype=pt.I)
    lookup[1 : len(nodes) + 1] = np.arange(len(nodes), dtype=pt.I)
    tet = lookup[api.getElementsByType(4)[1]].reshape(-1, 4)
    if not len(tet) or tet.min() < 0:
        raise ValueError("Missing HXT volume connectivity")
    return nodes, xyz[inside], tet


def _join(parts, surface, boundaries):
    xyz, labels, internal = surface
    points = [xyz]
    cells = []
    offset = len(xyz)
    for volumes in parts:
        for nodes, interior, tet in volumes:
            mapping = np.r_[
                nodes, np.arange(offset, offset + len(interior), dtype=pt.I)
            ]
            cells.append(mapping[tet])
            points.append(interior)
            offset += len(interior)
    flags = np.zeros(offset, np.uint8)
    classified = np.zeros(offset, pt.I)
    classified[len(xyz) :] = 99999
    groups = []
    interfaces = {}
    bit = 1
    for name, tri in labels.items():
        value = boundaries[name].value
        if name in internal:
            interfaces[name] = tri
            groups.append((name, value, 2, 0))
        else:
            flags[tri.ravel()] |= bit
            groups.append((name, value, 2, bit))
            bit <<= 1
        classified[tri.ravel()] = value
    classified[(flags & (flags - 1)) != 0] = 0
    groups.append(("Elements", 99999, 3, 0))
    return (
        np.concatenate(cells),
        np.concatenate(points),
        flags,
        classified,
        groups,
        interfaces,
    )


def _wait(comm, problem):
    import underworld3 as uw

    ready = comm.Ibarrier()
    while not ready.Test():
        time.sleep(0.001)
    uw.mpi.collective_raise(problem)


def _generate(shape, args, h, boundaries, mode, threads=1, *, ranks=None):
    if ranks is not None:
        from ._distributed_hxt import _distributed

        return _distributed(shape, args, h, boundaries, mode, ranks, threads or 1)
    import gmsh
    import underworld3 as uw

    comm = uw.mpi.comm
    rank = comm.rank
    transfer = pkl5.Intracomm(comm)
    problem = arrays = parts = local = None
    try:
        if rank < 8:
            _initialize_gmsh(gmsh)
            gmsh.option.setNumber("General.Terminal", 0)
        if rank == 0:
            with PETSc.Log.Event("UW_HXTSurface"):
                parts, surface = _surfaces(gmsh, shape, h, args)
                parts.extend([None] * (comm.size - 8))
    except Exception as exc:
        problem = f"HXT surface generation failed: {exc}"
    try:
        _wait(comm, problem)
        with PETSc.Log.Event("UW_HXTVolume"):
            block = transfer.scatter(parts, root=0)
            del parts
            if rank < 8:
                local = [_volume(gmsh, v, h, threads or 1) for v in block]
    except Exception as exc:
        problem = f"HXT rank {rank}: {exc}"
    finally:
        if rank < 8 and gmsh.isInitialized():
            gmsh.finalize()
    _wait(comm, problem)
    with PETSc.Log.Event("UW_HXTJoin"):
        pieces = transfer.gather(local, root=0)
        if rank == 0:
            try:
                arrays = _join(pieces[:8], surface, boundaries)
            except Exception as exc:
                problem = f"HXT join failed: {exc}"
        del pieces, local
    uw.mpi.collective_raise(problem)
    # Each physical surface must survive exactly once. Artificial cuts must
    # have two adjacent cells, so none may appear on the exterior.
    expected = None
    if rank == 0:
        expected = {
            name: (boundaries[name].value, len(tri)) for name, tri in surface[1].items()
        }
        expected["All_Boundaries"] = (
            1001,
            sum(len(tri) for name, tri in surface[1].items() if name not in surface[2]),
        )
        del surface
    expected = comm.bcast(expected)
    with PETSc.Log.Event("UW_GmshPlex"):
        dm = pt.parallel_plex(arrays, mode, "morton")
    first, last = dm.getHeightStratum(1)
    owned = dm.createPointNumbering().getIndices().copy() >= 0
    for name, (value, count) in expected.items():
        label = dm.getStratumIS(name, value)
        faces = label.getIndices() if label else np.empty(0, dtype=pt.I)
        actual = int(owned[faces[(faces >= first) & (faces < last)]].sum())
        if comm.allreduce(actual) != count:
            raise RuntimeError(f"HXT lost or duplicated faces on {name}")
    return dm
