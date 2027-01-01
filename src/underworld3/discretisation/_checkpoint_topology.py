"""Match tetrahedral checkpoint entities across different MPI partitions."""

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from scipy.spatial import cKDTree

from underworld3.utilities._plex_topology import closure_points
from .discretisation_mesh import _point_sf, _rows_as_keys, _vertex_coordinates


def _exchange(comm, rows, owners):
    """Route rows to their lookup ranks, retaining the order for the reply."""
    order = np.argsort(owners, kind="stable")
    cuts = np.cumsum(np.bincount(owners, minlength=comm.size))[:-1]
    parts = comm.alltoall(np.split(rows[order], cuts))
    return np.concatenate(parts), order, np.cumsum([len(p) for p in parts])[:-1]


def _reply(comm, ids, order, cuts):
    result = np.empty_like(order)
    result[order] = np.concatenate(comm.alltoall(np.split(ids, cuts)))
    return result


def _vertex_ids(comm, saved, ids, current):
    """Match unique vertices within roundoff, including across slab boundaries."""
    bounds = comm.allgather((saved.min(axis=0, initial=np.inf),
                             saved.max(axis=0, initial=-np.inf)))
    lower = np.min([a for a, b in bounds], axis=0)
    span = np.max([b for a, b in bounds], axis=0) - lower
    axis = span.argmax()
    tolerance = 256 * np.finfo(saved.dtype).eps * span[axis]
    cuts = np.linspace(lower[axis], lower[axis] + span[axis], comm.size + 1)[1:-1]
    # A saved vertex within roundoff of a cut belongs in both search trees.
    left = np.searchsorted(cuts, saved[:, axis] - tolerance)
    right = np.searchsorted(cuts, saved[:, axis] + tolerance)
    shared = left != right
    owners = np.concatenate([left, right[shared]])
    indices = np.concatenate([np.arange(len(saved)), np.flatnonzero(shared)])
    xyz, _, _ = _exchange(comm, saved[indices], owners)
    numbers, _, _ = _exchange(comm, ids[indices], owners)
    queries, order, splits = _exchange(comm, current, np.searchsorted(cuts, current[:, axis]))
    distances, matches = cKDTree(xyz).query(queries, k=2)
    unique = (distances[:, 0] <= tolerance) & (distances[:, 1] > tolerance)
    if not comm.allreduce(bool(unique.all()), op=MPI.LAND):
        raise RuntimeError("Checkpoint vertices differ or are ambiguous. The point map may not apply.")
    return _reply(comm, numbers[matches[:, 0]], order, splits)


def _entities(dm, depth, vertices):
    points = np.arange(*dm.getDepthStratum(depth))
    first = dm.getDepthStratum(0)[0]
    rows = closure_points(dm, points, 0)
    valid = not len(points) or (rows.shape[1] == depth + 1 and np.all(rows >= first))
    if not dm.getComm().tompi4py().allreduce(bool(valid), op=MPI.LAND):
        raise RuntimeError("Expected a tetrahedral checkpoint. The point map may not apply.")
    return vertices[rows - first].reshape(len(points), depth + 1)


def _entity_ids(comm, saved, ids, current):
    """Use all closure vertices as the key. Preserve edge direction for P3."""
    source = np.sort(saved, axis=1)
    target = np.sort(current, axis=1)
    owners = source[:, 0] % comm.size
    directory, _, _ = _exchange(comm, np.column_stack((source, ids, saved[:, 0])), owners)
    queries, order, cuts = _exchange(comm, np.column_stack((target, current[:, 0])),
                                      target[:, 0] % comm.size)
    keys = _rows_as_keys(directory[:, :-2])
    wanted = _rows_as_keys(queries[:, :-1])
    index = np.argsort(keys)
    table = keys[index]
    pos = np.searchsorted(table, wanted)
    valid = (np.all(pos < len(table)) and np.array_equal(table[pos], wanted)
             and not np.any(table[:-1] == table[1:]))
    if not comm.allreduce(bool(valid), op=MPI.LAND):
        raise RuntimeError("Checkpoint connectivity differs. The point map may not apply.")
    found = directory[index[pos]]
    result = _reply(comm, found[:, -2], order, cuts)
    reverse = None
    if current.shape[1] == 2:
        reverse = _reply(comm, found[:, -1] != queries[:, -1], order, cuts).astype(bool)
    return result, reverse


def _owned(dm):
    numbering = dm.createPointNumbering()
    try:
        return numbering.indices >= 0
    finally:
        numbering.destroy()


def _match_tetrahedra(loaded, source, mesh):
    """Build the file-to-mesh SF without replicating the fine mesh on each rank."""
    dm = mesh.dm
    comm = pkl5.Intracomm(dm.getComm().tompi4py())
    nroots, local, remote = source.getGraph()
    offsets = np.cumsum([0, *comm.allgather(nroots)], dtype=np.int64)
    remote = np.asarray(remote).reshape(-1, 2)
    saved = np.full(loaded.getChart()[1], -1, dtype=np.int64)
    if local is None:
        local = np.arange(len(remote))
    saved[local] = offsets[remote[:, 0]] + remote[:, 1]
    if not comm.allreduce(loaded.getDimension() == 3 and bool(np.all(saved >= 0)), op=MPI.LAND):
        raise RuntimeError("Incomplete 3-D checkpoint topology. The point map may not apply.")
    owned = _owned(loaded)
    vertices = slice(*loaded.getDepthStratum(0))
    keep = owned[vertices]
    ids = np.full(dm.getChart()[1], -1, dtype=np.int64)
    target = slice(*dm.getDepthStratum(0))
    ids[target] = _vertex_ids(comm, _vertex_coordinates(loaded)[keep],
                              saved[vertices][keep], _vertex_coordinates(dm))
    for depth in (1, 2, 3):
        points = slice(*loaded.getDepthStratum(depth))
        keep = owned[points]
        rows = _entities(loaded, depth, saved[vertices])[keep]
        current = _entities(dm, depth, ids[target])
        matched, reverse = _entity_ids(comm, rows, saved[points][keep], current)
        ids[slice(*dm.getDepthStratum(depth))] = matched
        if depth == 1:
            reversed_edges = np.flatnonzero(reverse) + dm.getDepthStratum(1)[0]

    # Check a bijection on owned entities. Ghosts may occur on several ranks.
    unique = ids[_owned(dm)]
    owner = np.searchsorted(offsets, unique, side="right") - 1
    received, _, _ = _exchange(comm, unique, owner)
    expected = np.arange(offsets[comm.rank], offsets[comm.rank + 1])
    if not comm.allreduce(np.array_equal(np.sort(received), expected), op=MPI.LAND):
        raise RuntimeError("Checkpoint topology is not one-to-one. The point map may not apply.")
    return _point_sf(dm, ids, offsets), reversed_edges
