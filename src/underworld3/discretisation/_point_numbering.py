"""A digest of a mesh's point numbering (#1477).

A PETSc reload file stores each variable's values point by point, in the
writing mesh's point numbers. They land on the right points of the reading mesh
only if its point numbers name the same points. DMPlex numbers edges and faces
from the order of the cells and of their vertices, so a mesh built from the same
geometry by another route (another gmsh version, the cells or their vertices
listed in another order) has the same point counts and a different numbering.

The digest is computed from every point's cone and cone orientations, written
in a given numbering of the points. Two meshes with the same digest in the
same numbering have the same edges, faces and cells on the same point numbers,
so values stored by point land where they were written. Coordinates are left
out on purpose: a mesh that has moved keeps its numbering, and its values still
belong to the same points.

The digest is a sum of one 64-bit hash per owned point, so it does not depend
on how the points are shared among the ranks, and every rank gets the same
answer from one reduction.
"""

import numpy as np
from mpi4py import MPI

#: The file attribute holding the writing mesh's digest.
ATTRIBUTE = "uw_numbering_digest"

_U = np.uint64


def _mix(x):
    """splitmix64's finaliser, on an array of uint64."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> _U(30))) * _U(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> _U(27))) * _U(0x94D049BB133111EB)
        return x ^ (x >> _U(31))


def _comm(dm):
    return dm.getComm().tompi4py()


def _owned_points(dm):
    """The local points this rank owns (not leaves of the point SF)."""
    p_start, p_end = dm.getChart()
    owned = np.ones(p_end - p_start, dtype=bool)
    if _comm(dm).size > 1:
        leaves = dm.getPointSF().getGraph()[1]
        if leaves is not None and len(leaves):
            owned[np.asarray(leaves) - p_start] = False
    return np.flatnonzero(owned) + p_start


def numbering_digest(dm, numbers):
    """``"<points>:<hex>"``, the digest of ``dm``'s cones written in
    ``numbers`` (the number of each local point, chart order). Collective."""
    p_start, _ = dm.getChart()
    points = _owned_points(dm)
    cones = [dm.getCone(int(p)) for p in points]
    orientations = [dm.getConeOrientation(int(p)) for p in points]
    sizes = np.fromiter((len(c) for c in cones), dtype=np.int64, count=len(cones))
    numbers = np.asarray(numbers, dtype=np.int64)
    total = _U(0)
    with np.errstate(over="ignore"):
        for size in np.unique(sizes):
            rows = np.flatnonzero(sizes == size)
            h = _mix(numbers[points[rows] - p_start].astype(_U) + _U(1))
            if size:
                cone = np.array([cones[i] for i in rows], dtype=np.int64).reshape(-1, size)
                ornt = np.array([orientations[i] for i in rows],
                                dtype=np.int64).reshape(-1, size)
                for j in range(size):
                    h = _mix(h ^ (numbers[cone[:, j] - p_start].astype(_U) * _U(64)
                                  + (ornt[:, j] + 32).astype(_U)))
            total = total + h.sum(dtype=_U)
    comm = _comm(dm)
    total = comm.allreduce(int(total), op=MPI.SUM) % (1 << 64)
    count = comm.allreduce(len(points), op=MPI.SUM)
    return f"{count}:{total:016x}"


def own_point_numbers(dm):
    """The number of every local point in the numbering PETSc writes a section
    in (``DMPlexCreatePointNumbering``, the saved ``order``). Collective."""
    numbers = np.asarray(dm.createPointNumbering().getIndices(), dtype=np.int64)
    return np.where(numbers < 0, -numbers - 1, numbers)


def file_point_numbers(dm, sf):
    """The number of every local point in the file ``sf`` maps from: its roots
    are the file's points, shared out in order, rank by rank. A point the SF
    does not reach gets -1. Collective."""
    p_start, p_end = dm.getChart()
    n_roots, leaves, remotes = sf.getGraph()
    starts = np.concatenate([[0], np.cumsum(_comm(dm).allgather(int(n_roots)))])
    numbers = np.full(p_end - p_start, -1, dtype=np.int64)
    remotes = np.asarray(remotes, dtype=np.int64).reshape(-1, 2)
    # no leaf list: the leaves are points 0 .. n-1
    leaves = (np.arange(len(remotes), dtype=np.int64) if leaves is None
              else np.asarray(leaves, dtype=np.int64))
    numbers[leaves - p_start] = starts[remotes[:, 0]] + remotes[:, 1]
    return numbers
