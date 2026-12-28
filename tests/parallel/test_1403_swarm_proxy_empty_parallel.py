"""A sparse swarm's proxy at np > 1: empty ranks, one-particle ranks, and cells or
nodes beside them read the stated value or their fit, the same from every rank.

The nodal proxy fits each node from this rank's particles and the shadow
particles (other ranks' particles near this rank's nodes), so its values do not
depend on how the mesh is split: they equal the fit to all the particles, which
is what one rank computes.

``proxy_empty`` sets the cells of a rank that holds no particles to the stated
value. That rank skips the fit but makes the same collective calls as the rest
(the proxy read and write), so nothing hangs. A rank with exactly one particle now
reaches the fit, which gives that particle's cell the particle's value.

Every assertion is on values gathered from all ranks (via global_evaluate), so
every rank asserts the same thing.

Run: mpirun -n 4 python -m pytest --with-mpi tests/parallel/test_1403_swarm_proxy_empty_parallel.py
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.cell_polynomial_projection import cell_affine_maps

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

EMPTY = -2.5
_REF = np.array([[0.3, 0.3], [0.8, 0.3], [0.3, 0.8], [0.55, 0.55], [0.9, 0.6], [0.6, 0.9]])


def field(xy):
    return 1.0 + 2.0 * xy[:, 0] + 3.0 * xy[:, 1]


def local_cells(mesh):
    v0, invJ, _ = cell_affine_maps(mesh.dm)
    if v0.shape[0] == 0:
        return v0, invJ, np.zeros((0, 2))
    J = np.linalg.inv(invJ)
    return v0, J, v0 + np.einsum("cij,j->ci", J, np.full(2, 2.0 / 3.0))


def points_in(mesh, select):
    """Six interior points in every local cell whose centroid ``select`` picks."""
    v0, J, centroids = local_cells(mesh)
    pick = np.flatnonzero(select(centroids)) if len(centroids) else np.zeros(0, dtype=int)
    if len(pick) == 0:
        return np.zeros((0, 2))
    return (v0[pick][:, None, :] + np.einsum("cij,pj->cpi", J[pick], _REF)).reshape(-1, 2)


def all_centroids(mesh):
    _, _, c = local_cells(mesh)
    return np.concatenate(uw.mpi.comm.allgather(c))


def read(var, X):
    """The proxy at points X, the same on every rank (collective)."""
    return np.asarray(uw.function.global_evaluate(var.sym[0], X)).reshape(-1)


def band(c, half_width=0.12, offset=0.0):
    return np.abs(c[:, 1] - c[:, 0] - offset) < half_width


@pytest.fixture
def mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 16, regular=False)


def _swarm(mesh, points, empty):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1,
                                 proxy_empty=empty)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    var.array[:, 0, 0] = field(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    return swarm, var


def test_a_rank_left_without_particles_reads_the_stated_value(mesh):
    """The band is filled on every rank, read, then every particle off rank 0 is moved
    into one of rank 0's band cells: the other ranks now hold none, and their cells
    must read the stated value, not the fit they held a moment ago."""
    swarm, var = _swarm(mesh, points_in(mesh, band), EMPTY)
    C = all_centroids(mesh)
    first = read(var, C)
    in_band = band(C)
    assert np.allclose(first[in_band], field(C[in_band]), atol=1e-8)
    assert np.allclose(first[~in_band], EMPTY, rtol=0, atol=1e-12)

    # rank 0's first band cell: a target inside it, known on every rank
    mine = points_in(mesh, band)[:1] if uw.mpi.rank == 0 else np.zeros((0, 2))
    target = uw.mpi.comm.bcast(mine, root=0)
    with swarm.migration_control():
        if uw.mpi.rank != 0:
            swarm._particle_coordinates.data[...] = target[0]
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert held[0] > 0 and all(h == 0 for h in held[1:]), held

    second = read(var, C)
    centroids_by_rank = uw.mpi.comm.allgather(local_cells(mesh)[2])
    for r in range(1, uw.mpi.size):
        others = read(var, centroids_by_rank[r]) if len(centroids_by_rank[r]) else np.zeros(0)
        assert np.allclose(others, EMPTY, rtol=0, atol=1e-12), (r, np.unique(others)[:5])
    assert np.isfinite(second).all()


def test_one_particle_on_rank_zero_only(mesh):
    """The reported case: particles per rank [1, 0, ...], value 7. Its cell reads 7; every other
    cell, on every rank, reads the stated value (here 0)."""
    # one interior point of rank 0's first local cell (add_particles_with_coordinates keeps local points only)
    p = points_in(mesh, lambda c: np.arange(len(c)) == 0)[3:4] if uw.mpi.rank == 0 else np.zeros((0, 2))
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1,
                                 proxy_empty=0.0)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(p))
    var.array[:, 0, 0] = 7.0
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert sum(held) == 1, held
    C = all_centroids(mesh)
    values = read(var, C)
    nonzero = np.flatnonzero(np.abs(values) > 1e-12)
    assert len(nonzero) == 1, len(nonzero)
    assert values[nonzero[0]] == pytest.approx(7.0, abs=1e-9)


def test_cells_beside_an_empty_rank_read_the_same_everywhere(mesh):
    """Particles only in rank 0's band cells. Rank 0's cells on its partition boundary
    keep their fit, the neighbouring ranks' cells read the stated value, and every rank
    reads the same numbers (the mesh has no overlap: a cell's particles are on its owner)."""
    pts = points_in(mesh, band) if uw.mpi.rank == 0 else np.zeros((0, 2))
    swarm, var = _swarm(mesh, pts, EMPTY)
    centroids_by_rank = uw.mpi.comm.allgather(local_cells(mesh)[2])
    C0 = centroids_by_rank[0]
    v0 = read(var, C0)
    b0 = band(C0)
    assert np.allclose(v0[b0], field(C0[b0]), atol=1e-8)
    assert np.allclose(v0[~b0], EMPTY, rtol=0, atol=1e-12)
    for r in range(1, uw.mpi.size):
        if len(centroids_by_rank[r]):
            assert np.allclose(read(var, centroids_by_rank[r]), EMPTY, rtol=0, atol=1e-12), r
    # the same values on every rank
    agree = uw.mpi.comm.allgather(np.round(v0, 12).tobytes())
    assert all(a == agree[0] for a in agree)


# --- the nodal proxy -------------------------------------------------------------

RADIUS = 0.08


def wavy(xy):
    """Not reproduced by a linear fit, so a node fitted from other particles shows."""
    return 2.0 + np.sin(6 * xy[:, 0]) * np.cos(5 * xy[:, 1])


def lattice_band(half_width, per_edge=27, offset=0.0):
    """The same global points on every rank: a jittered lattice kept in a diagonal band."""
    g = (np.arange(per_edge) + 0.5) / per_edge
    P = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    rng = np.random.default_rng(1403)
    P = np.clip(P + rng.uniform(-0.3, 0.3, P.shape) / per_edge, 1e-6, 1 - 1e-6)
    return P[np.abs(P[:, 1] - P[:, 0] - offset) < half_width]


def _nodal(mesh, points, values_of, empty=EMPTY, name="damage_n", **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable(name, swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_empty=empty, proxy_empty_radius=RADIUS, **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    var.array[:, 0, 0] = values_of(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    return swarm, var


def local_nodes(var):
    """Refresh (collective), then this rank's proxy nodes and values."""
    uw.function.global_evaluate(var.sym[0], np.array([[0.5, 0.5]]))
    mv = var._meshVar
    return np.asarray(mv.coords).reshape(-1, 2), np.asarray(mv.data).reshape(-1)


def one_rank_fit(var, nodes, empty, order=1, radius=RADIUS):
    """What one rank computes from ALL the particles (gathered), node by node, reading only
    particles within the radius: the full stencil inside -> the fit; some inside -> their
    inverse-distance mean (a particle on the node gives its value); none -> the stated value."""
    X = np.asarray(var.swarm._particle_coordinates.data).reshape(-1, 2)
    D = np.asarray(var.array).reshape(-1, 1)
    X = np.concatenate(uw.mpi.comm.allgather(X))
    D = np.concatenate(uw.mpi.comm.allgather(D))
    out = np.full(len(nodes), float(empty))
    if len(X) == 0 or len(nodes) == 0:
        return out
    k_full = 2 * (var.swarm.mesh.dim + 1)          # the same stencil size on every rank
    nnn, order = var._resolve_stencil(k_full, order, max(len(X), k_full))
    kdt = uw.kdtree.KDTree(np.ascontiguousarray(X))
    c = np.ascontiguousarray(nodes)
    dist, idx = kdt.query(c, k=min(k_full, len(X)), sqr_dists=False)
    dist = np.asarray(dist, dtype=float).reshape(len(c), -1)
    idx = np.asarray(idx).reshape(len(c), -1)
    full = (dist[:, k_full - 1] <= radius) if len(X) >= k_full else np.zeros(len(c), dtype=bool)
    partial = (dist[:, 0] <= radius) & ~full
    if full.any():
        out[full] = np.asarray(kdt.rbf_interpolator_local(c[full], np.ascontiguousarray(D), nnn,
                                                          order=order, monotone=False)).reshape(-1)
    for i in np.flatnonzero(partial):
        inside = dist[i] <= radius
        di, vi = dist[i][inside], D[idx[i][inside], 0]
        out[i] = vi[np.argmin(di)] if di.min() <= 1e-14 * radius else np.sum(vi / di) / np.sum(1.0 / di)
    return out


def worst_everywhere(x):
    """The largest |x| over every rank (the same number on every rank)."""
    return max(uw.mpi.comm.allgather(float(np.max(np.abs(x))) if len(x) else 0.0))


@pytest.mark.parametrize("order", [1, 0])
def test_the_nodal_proxy_does_not_depend_on_the_split(mesh, order):
    """A thin band crossing the rank seams, carrying a field a linear fit does not
    reproduce: every node, on every rank, equals the fit to all the particles (one
    rank's answer), for either proxy_order. Fitting from a rank's own particles alone
    leaves nodes at a seam reading the stated value, or a fit to the far side's
    particles only."""
    swarm, var = _nodal(mesh, lattice_band(0.06), wavy, proxy_order=order)
    nodes, values = local_nodes(var)
    expect = one_rank_fit(var, nodes, EMPTY, order=order)
    worst = worst_everywhere(values - expect)
    assert worst < 1e-10, worst


def test_a_band_move_that_empties_ranks_reads_the_stated_value_there(mesh):
    """The band on every rank, then every particle off rank 0 moved into rank 0's
    part of the mesh: the other ranks hold none. Every node beyond the radius of all
    the particles reads the stated value, on every rank; every node within it is
    fitted. (Whether a fitted node equals one rank's fit is the isolated-particle
    case below.)"""
    swarm, var = _nodal(mesh, lattice_band(0.06), field)
    local_nodes(var)
    total = uw.mpi.comm.allreduce(swarm.local_size)
    # distinct points inside rank 0's cells, one per moved particle (coincident
    # particles would make even one rank's fit depend on their order)
    pool = uw.mpi.comm.bcast(points_in(mesh, lambda c: np.ones(len(c), dtype=bool))
                             if uw.mpi.rank == 0 else None, root=0)
    counts = uw.mpi.comm.allgather(swarm.local_size)
    start = sum(counts[1:uw.mpi.rank]) if uw.mpi.rank else 0
    with swarm.migration_control():
        if uw.mpi.rank != 0 and counts[uw.mpi.rank]:
            mine = pool[(start + np.arange(counts[uw.mpi.rank])) % len(pool)]
            swarm._particle_coordinates.data[...] = mine
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert sum(held) == total and all(h == 0 for h in held[1:]), held   # moved, none lost
    var.array[:, 0, 0] = field(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    nodes, values = local_nodes(var)
    X = np.concatenate(uw.mpi.comm.allgather(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)))
    near = np.sqrt(((nodes[:, None, :] - X[None, :, :]) ** 2).sum(-1)).min(axis=1) <= RADIUS \
        if len(nodes) else np.zeros(0, dtype=bool)
    wrong_far = uw.mpi.comm.allgather(int(np.sum(values[~near] != EMPTY)))
    unfitted_near = uw.mpi.comm.allgather(int(np.sum(values[near] == EMPTY)))
    assert sum(wrong_far) == 0 and sum(unfitted_near) == 0, (wrong_far, unfitted_near)


def test_an_isolated_particle_reads_the_same_at_every_np(mesh):
    """One particle deep inside rank 1's part of the mesh, five more in rank 0's
    part beyond rank 1's halo. One rank fits rank 1's nodes near the lone particle
    from all six; rank 1 sees only the lone one. Every node must equal one rank's fit."""
    cells = uw.mpi.comm.allgather(local_cells(mesh)[2])
    nodes1 = uw.mpi.comm.allgather(np.asarray(mesh.X.coords).reshape(-1, 2))[1]
    lo, hi = nodes1.min(axis=0) - 2 * RADIUS, nodes1.max(axis=0) + 2 * RADIUS
    others = np.concatenate([c for r, c in enumerate(cells) if r != 1])
    # the lone particle: the rank-1 centroid farthest from every other rank's cells
    gap = np.sqrt(((cells[1][:, None, :] - others[None, :, :]) ** 2).sum(-1)).min(axis=1)
    lone = cells[1][np.argmax(gap)][None, :]
    # five rank-0 centroids outside rank 1's widened box
    outside = cells[0][~np.all((cells[0] >= lo) & (cells[0] <= hi), axis=1)]
    if len(outside) < 5:
        pytest.skip("this partition leaves no rank-0 cells beyond rank 1's halo")
    far = outside[:5]
    mine = lone if uw.mpi.rank == 1 else (far if uw.mpi.rank == 0 else np.zeros((0, 2)))
    swarm, var = _nodal(mesh, mine, field)
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert held[0] == 5 and held[1] == 1, held
    nodes, values = local_nodes(var)
    expect = one_rank_fit(var, nodes, EMPTY)
    assert worst_everywhere(values - expect) < 1e-10


def test_one_particle_on_rank_zero_reaches_nodes_on_other_ranks(mesh):
    """Per-rank counts [1, 0, ...], value 7, the particle at the centroid of the
    rank-0 cell nearest another rank's cells: every node within the radius reads 7
    on whichever rank holds it, and every other node reads 0."""
    by_rank = uw.mpi.comm.allgather(local_cells(mesh)[2])
    c0, rest = by_rank[0], np.concatenate(by_rank[1:])
    gap = np.sqrt(((c0[:, None, :] - rest[None, :, :]) ** 2).sum(-1)).min(axis=1)
    p = c0[np.argmin(gap)][None, :]
    swarm, var = _nodal(mesh, p if uw.mpi.rank == 0 else np.zeros((0, 2)), lambda xy: np.full(len(xy), 7.0),
                        empty=0.0)
    held = uw.mpi.comm.allgather(swarm.local_size)
    assert held[0] == 1 and sum(held) == 1, held
    nodes, values = local_nodes(var)
    near = np.sqrt(((nodes - p) ** 2).sum(-1)) <= RADIUS
    assert np.allclose(values[near], 7.0, atol=1e-12)
    assert np.all(values[~near] == 0.0)
    reached = uw.mpi.comm.allgather(int(near.sum()))
    assert sum(reached[1:]) > 0, reached     # the particle's value reached another rank's nodes


def test_clusters_smaller_than_the_stencil_read_the_same_at_every_np():
    """Two 4-particle clusters, fewer than the 6-particle stencil, on a 16 x 16 box with
    radius 0.09. A rank that sees one cluster used to take its own particle count as the
    stencil size and fit its nodes, where one rank, seeing both clusters, averages them:
    the size that makes a node "full" must be the same on every rank."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 16), minCoords=(0, 0), maxCoords=(1, 1))
    pts = []
    for cx, cy in [(0.12, 0.5), (0.88, 0.5)]:
        for dx, dy in [(-0.02, -0.02), (0.02, -0.02), (-0.02, 0.02), (0.03, 0.025)]:
            pts.append([cx + dx, cy + dy])
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("clusters", swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_empty=0.0, proxy_empty_radius=0.09)
    swarm.add_particles_with_coordinates(np.array(pts))
    xy = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    var.array[:, 0, 0] = 1.0 + 3.0 * xy[:, 0] + 5.0 * xy[:, 1]
    nodes, values = local_nodes(var)
    expect = one_rank_fit(var, nodes, 0.0, radius=0.09)
    assert worst_everywhere(values - expect) < 1e-10


# --- proxy_sampling="project" ------------------------------------------------------


def assembled_by_hand(swarm, var, side_of=None):
    """The lumped projection assembled independently of the library's DMPlex path:
    each rank's particles give barycentric weights at their cell's three vertices
    (by coordinate); every rank's contributions are gathered and summed per vertex."""
    mesh = swarm.mesh
    X = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    D = np.asarray(var.array).reshape(-1)
    v0, invJ, _ = cell_affine_maps(mesh.dm)
    contrib = []
    if len(X):
        cells = np.asarray(mesh._robust_owning_cells(X))
        ok = cells >= 0
        c = cells[ok]
        J = np.linalg.inv(invJ[c])
        s = np.einsum("cij,cj->ci", invJ[c], X[ok] - v0[c]) / 2.0          # in [0, 1] simplex coordinates
        N = np.c_[1 - s[:, 0] - s[:, 1], s[:, 0], s[:, 1]]
        corners = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        centroid = v0[c] + np.einsum("cij,j->ci", J, np.full(2, 2.0 / 3.0))
        side = side_of(centroid) if side_of is not None else np.zeros(len(c))
        for k in range(3):
            V = v0[c] + np.einsum("cij,j->ci", J, corners[k])
            contrib.append(np.c_[V, N[:, k] * D[ok], N[:, k], side])
    contrib = np.concatenate(contrib) if contrib else np.zeros((0, 5))
    allc = np.concatenate(uw.mpi.comm.allgather(contrib))
    keys = [tuple(k) for k in np.round(allc[:, [0, 1, 4]], 9)]
    num, wt = {}, {}
    for k, a, w in zip(keys, allc[:, 2], allc[:, 3]):
        num[k] = num.get(k, 0.0) + a
        wt[k] = wt.get(k, 0.0) + w
    return num, wt


@pytest.mark.parametrize("split", [False, True], ids=["box", "split_by_a_fault"])
def test_project_equals_the_assembly_of_every_ranks_particles(mesh, split):
    """Every node, on every rank, is sum(N d) / sum(N) over all the particles of the
    cells around it, whichever rank holds them: assembled here by hand from the
    gathered contributions (each weight placed on its vertex by geometry, not by the
    closure order), to round-off. On a mesh split by a fault, each copy of a split node
    holds its own side's assembly: the two copies at a position match the two sides."""
    side_of = None
    if split:
        mesh = mesh.add_fault(("F", np.array([[0.5, 0.2], [0.5, 0.8]])))
        side_of = lambda cxy: np.where(cxy[:, 0] < 0.5, -1.0, 1.0)
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("proj_p", swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_sampling="project", proxy_empty=EMPTY)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(lattice_band(0.06)))
    var.array[:, 0, 0] = wavy(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    nodes, values = local_nodes(var)
    num, wt = assembled_by_hand(swarm, var, side_of)
    # by position: the values the copies of a node hold (ghost copies collapse), against
    # its sides' assemblies (one side away from the fault, two at a split node)
    def distinct(vals):
        out = []
        for v in sorted(vals):
            if not out or abs(v - out[-1]) > 1e-9:
                out.append(v)
        return out
    held = {}
    for xy, val in zip(np.round(np.concatenate(uw.mpi.comm.allgather(nodes)), 9),
                       np.concatenate(uw.mpi.comm.allgather(values))):
        held.setdefault(tuple(xy), []).append(float(val))
    expect = {}
    for (x, y, side), w in wt.items():
        expect.setdefault((x, y), []).append(num[(x, y, side)] / w if w > 0 else EMPTY)
    if split:
        # an interior node on the trace is split: each side's copy holds that side's
        # assembly, or the stated value where no particle on that side reaches it
        for k in held:
            x, y = k
            if abs(x - 0.5) < 1e-9 and 0.2 + 1e-9 < y < 0.8 - 1e-9:
                expect[k] = [num[(x, y, sd)] / wt[(x, y, sd)] if wt.get((x, y, sd), 0.0) > 0 else EMPTY
                             for sd in (-1.0, 1.0)]
    bad = []
    for k, vals in held.items():
        h, e = distinct(vals), distinct(expect.get(k, [EMPTY]))
        if len(h) != len(e) or not np.allclose(h, e, rtol=0, atol=1e-12):
            bad.append((k, h, e))
    assert not bad, (len(bad), bad[:3])

