r"""Split-level geometric multigrid for split-node faults.

A split-node fault lives on the finest mesh. The coarse levels under it come from
the add-on hierarchy: the static background, which is never cut, and the add-on
levels refined from it toward the fault. This module carries the fault through
the add-on levels — every add-on level is split the same way as the finest — so
the coarse spaces contain the discontinuity and the velocity solve stays
mesh-independent as the fault is refined (iterations fall from 10 to 5 over four
halvings, against 9 to 32 with welded levels; see
``docs/developer/design/FAULT_MULTIGRID_HIERARCHIES.md``).

Three pieces make a split level usable as a multigrid level:

* **A side-aware transfer.** For each fine node one fine cell containing it is
  taken and that cell's CENTROID is located in the coarse mesh. A centroid is
  never on the fault, so the coarse cell is on the node's own side, and a node on
  the slit interpolates from its own side. The coarse cell's Lagrange interpolant
  is evaluated at the node by the dual-basis identity :math:`W = BM^{-1}` (as in
  :func:`custom_mg.nested_refine_pair_prolongation`). The levels are conforming
  but not nested near the trace (each cut pulls vertices onto it), so a fine node
  can lie a little outside its located coarse cell: the evaluation point is
  clamped into the cell (barycentric coordinates clipped and renormalised), which
  keeps every weight bounded by the Lagrange basis inside the simplex.
* **A per-level pair frame.** Each split level carries its own pair rotation
  :math:`Q_l` (mean and jump in the fault frame) and its opening rows are removed:
  :math:`\hat P_l = Q_{l+1} P_l Q_l^T` restricted to the admissible unknowns.
* **Unreached coarse unknowns dropped.** A coarse unknown no fine unknown reaches
  (a few near the tips) is a null mode of the Galerkin coarse operator; it is
  removed from the level rather than repaired by injection.

Parallel: each split level is redistributed so its fault star is rank-interior
(the split's own rule), so pair blocks are rank-local on every level. The transfer
locates each owned fine node in the rank's own coarse cells (the solver DMs carry
no overlap); the nodes whose coarse cell lives elsewhere are gathered as query
points and answered by the rank that holds the cell, with global column indices.
"""

import itertools

import numpy as np
from types import SimpleNamespace
from mpi4py import MPI
import scipy.sparse as sp
from petsc4py import PETSc
from scipy.spatial import cKDTree

import underworld3 as uw

# Barycentric slack for "inside": a fine node this far outside (in reference
# coordinates) still counts as located in the cell; beyond it the clamp acts.
_INSIDE_TOL = 1e-8
# Chunk size for the batched weight evaluation (bounds the (n, nb, nb) temporaries).
_CHUNK = 1 << 16
# The last parallel transfer's hit-rate record (see cell_located_transfer_parallel);
# CustomMGHierarchy.build copies it per level into ``level_transfer_stats``.
last_transfer_stats = None


# --------------------------------------------------------------------------- #
#  Geometry
# --------------------------------------------------------------------------- #
def is_split_level(mesh):
    """Does this level carry a split-node fault (a coincident DOF pairing)?"""
    return bool(getattr(mesh, "_fault_point_pairs", None))


def _cell_vertex_table(mesh, as_built=False):
    """Vertex coordinates ``(n_v, cdim)`` and the ``(n_cells, dim + 1)`` table of
    vertex rows per cell.

    Read straight from the DM: the vertex coordinates through the coordinate
    section and each cell's vertices from its closure, with no interpolation
    built. A periodic mesh carries its coordinates cell by cell, so there the
    P1 node table of the mesh is used, which handles them.

    ``as_built``: a coarse level that moved with the finest
    (``Mesh._move_coarse_levels_with_the_finest``) is read where it was made, for
    a caller that reads the level above it there too (``reference_vertices``, a
    fine level read as built): the parents and weights of that level are those
    of the geometry it was made in, as when the coarse levels stood still. The
    caller then reads the coarse nodes as built as well, so the cells and the
    nodes are one geometry."""
    from underworld3.discretisation.discretisation_mesh import _holds_cell_coordinates
    from underworld3.utilities._plex_topology import closure_points, section_offsets
    dm = mesh.dm
    if _holds_cell_coordinates(dm):
        return (np.asarray(mesh._get_coords_for_basis(1, True)),
                np.asarray(mesh._cell_node_indices(1, True)))
    cdim = dm.getCoordinateDim()
    vS, vE = dm.getDepthStratum(0)
    cS, cE = dm.getHeightStratum(0)
    X = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, cdim)
    rows = section_offsets(dm.getCoordinateSection(), np.arange(vS, vE)) // cdim
    vxy = X[rows]
    if (as_built and getattr(mesh, "_moves_with_the_finest", False)
            and mesh._transfer_vertices is not None):
        vxy = np.asarray(mesh._transfer_vertices)
    cv = (closure_points(dm, np.arange(cS, cE), 0) - vS).reshape(
        cE - cS, dm.getDimension() + 1)
    return vxy, cv


def reference_vertices(mesh, below):
    """Where the vertices of ``mesh`` sit in the geometry of ``below``, the
    level under it: ``(n_v, cdim)`` in the rows of :func:`_cell_vertex_table`,
    or ``None`` when the current coordinates are that geometry.

    A move (``mesh.deform``, a mover) changes the coordinates of the mesh it
    is applied to. The levels below it move too only for a refined hierarchy
    (``Mesh._move_coarse_levels_with_the_finest``), and the callers of this
    record then read such a level where it was made (``_cell_vertex_table``
    with ``as_built``). The parent of a cell on the level
    below, and the weights of a node there, are still those of the geometry
    the mesh was made in, so they are read on that geometry and not on the
    moved one (#1091). Two records hold it. ``_as_built_vertices`` is the
    coordinates the mesh was built with (``Mesh._record_as_built``), read
    once the mesh has moved. ``_addon_reference`` is
    for a mesh made on one that had already moved (the add-on partition's
    moved copy, a cut, a placement, a split): the pair ``(level, vertices)``,
    its vertices taken back through that mesh to the geometry of the level
    under it, and valid against that level only. A mesh that keeps the moved
    one as its own level below is in that mesh's geometry already, and is
    asked about another level than the one its pair names."""
    held = mesh._addon_reference
    if held is not None and held[0] is below:
        return held[1]
    # TODO(BUG): a periodic mesh keeps no record (Mesh._record_as_built takes
    # none where the coordinates are held cell by cell), so a moved periodic
    # mesh is still read on its moved coordinates. See issue #1091.
    return mesh._as_built_vertices if mesh._moved_since_built else None


def _barycentric(P, V):
    """Barycentric coordinates of points ``P (n, cdim)`` in the simplices
    ``V (n, dim + 1, cdim)``. For an embedded surface (``cdim > dim``) the point is
    projected onto the simplex plane first (normal equations)."""
    A = V[:, 1:] - V[:, :1]                     # (n, dim, cdim)
    b = P - V[:, 0]                             # (n, cdim)
    dim, cdim = A.shape[1], A.shape[2]
    if dim == cdim:
        lam = np.linalg.solve(np.transpose(A, (0, 2, 1)), b[..., None])[..., 0]
    else:
        G = np.einsum("nik,njk->nij", A, A)
        rhs = np.einsum("nik,nk->ni", A, b)
        lam = np.linalg.solve(G, rhs[..., None])[..., 0]
    return np.concatenate([1.0 - lam.sum(axis=1, keepdims=True), lam], axis=1)


def locate_in_cells(points, vxy, cv, k=16):
    """Locate ``points`` among the simplices ``cv`` (vertex rows into ``vxy``).

    Returns ``(cell, lam)``: the best candidate cell per point (the one whose
    minimum barycentric coordinate is largest among the ``k`` nearest by centroid)
    and its barycentric coordinates there. A point is INSIDE its cell when
    ``lam.min() >= -_INSIDE_TOL``; otherwise the caller clamps or asks another rank.
    Empty ``cv`` returns cells of -1."""
    n = points.shape[0]
    dim1 = cv.shape[1]
    best = np.full(n, -1, dtype=np.int64)
    lam_best = np.full((n, dim1), -np.inf)
    if n == 0 or cv.shape[0] == 0:
        return best, lam_best
    cent = vxy[cv].mean(axis=1)
    kk = min(k, cv.shape[0])
    _, cand = cKDTree(cent).query(points, k=kk)
    cand = np.asarray(cand).reshape(n, kk)
    bestmin = np.full(n, -np.inf)
    for j in range(kk):
        c = cand[:, j]
        lam = _barycentric(points, vxy[cv[c]])
        m = lam.min(axis=1)
        better = m > bestmin
        best[better] = c[better]
        lam_best[better] = lam[better]
        bestmin[better] = m[better]
    return best, lam_best


def _clamp(lam):
    """Clip barycentric coordinates into the simplex and renormalise — the
    nearest point of the cell in reference coordinates for a node a little
    outside it (non-nested levels near a pulled tip). Every weight then stays
    bounded by the Lagrange basis inside the simplex."""
    out = lam.copy()
    bad = (out < 0).any(axis=1)
    if bad.any():
        b = np.clip(out[bad], 0.0, None)
        out[bad] = b / b.sum(axis=1, keepdims=True)
    return out


def _monomial_exponents(degree, dim):
    return np.asarray([e for e in itertools.product(range(degree + 1), repeat=dim)
                       if sum(e) <= degree])


def _vander(L, E):
    """Monomials ``E`` of the pulled-back coordinates ``L (n, dim)``: ``(n, nb)``."""
    return np.prod(L[:, None, :] ** E[None, :, :], axis=2)


def _pullback(X, V):
    """Reference coordinates of points ``X (n, cdim)`` in simplices ``V (n, dim + 1,
    cdim)`` — the barycentric vector without its first entry."""
    return _barycentric(X, V)[:, 1:]


def _node_weights(Xf, cells, lam, Xc, cn, vxy_c, cv_c, degree):
    """Weights of the fine nodes ``Xf`` on the nodes of their located coarse
    ``cells`` (barycentric ``lam`` there, clamped): ``(n, nb)``.

    Batched dual-basis evaluation: per distinct coarse cell the inverse nodal
    Vandermonde ``M^{-1}`` (nodes pulled back through the cell's own affine map),
    then ``W = B M^{-1}`` row by row in chunks."""
    dim = cv_c.shape[1] - 1
    E = _monomial_exponents(degree, dim)
    nb = E.shape[0]
    if cn.shape[1] != nb:
        raise RuntimeError(
            f"fault_mg: {cn.shape[1]} nodes per cell against {nb} monomials "
            f"of degree {degree} in {dim}-D")
    used, inv = np.unique(cells, return_inverse=True)
    Vc = vxy_c[cv_c[used]]                                   # (nu, dim+1, cdim)
    # coarse nodes of each used cell, pulled back through that cell's map
    Xn = Xc[cn[used]]                                        # (nu, nb, cdim)
    Lc = _pullback(Xn.reshape(-1, Xn.shape[-1]),
                   np.repeat(Vc, nb, axis=0)).reshape(len(used), nb, dim)
    M = _vander(Lc.reshape(-1, dim), E).reshape(len(used), nb, nb)
    Minv = np.linalg.inv(M)
    Lf = _clamp(lam)[:, 1:]                                  # (n, dim)
    W = np.empty((Xf.shape[0], nb))
    for s in range(0, Xf.shape[0], _CHUNK):
        e = min(s + _CHUNK, Xf.shape[0])
        B = _vander(Lf[s:e], E)                              # (m, nb)
        W[s:e] = np.einsum("tm,tmk->tk", B, Minv[inv[s:e]])
    return W


def _fine_cell_of_node(fn, n_nodes):
    """One fine cell containing each fine node (the last cell listing it). A
    node on the slit is listed only by cells on its own side."""
    owner = np.full(n_nodes, -1, dtype=np.int64)
    for k in range(fn.shape[0]):
        owner[fn[k]] = k
    return owner


def as_built_nodes(mesh, degree, continuous):
    """Where the nodes of ``mesh`` at ``degree`` sat when the mesh was made:
    ``(n_nodes, cdim)`` in the rows of ``mesh._get_coords_for_basis``, or
    ``None`` when the mesh stands where it was made. Collective.

    A move that keeps the topology keeps every node's place in its cell, so
    the nodes are read on the vertices the mesh was made with
    (``Mesh._transfer_vertices``: the as-built ones, or those a relax of the
    mesh where it was made left) by the interpolation that gives the mesh its
    nodes where it stands. That is the same operator on the same vertex
    coordinates as before the move, and the nodes come back bit for bit, at
    any degree and for a discontinuous space as well. The transfer between
    the mesh and the level under it is built there
    (``CustomMGHierarchy.build``), and is then the transfer the pair had
    before the move. The node-cloud builder needs the nodes to the bit: a
    node on a face of its triangulation is read in either neighbour, so a
    change in the last digit can change the row.

    Whether the mesh has moved is read off its coordinates, on every rank at
    once (``Mesh._moved_off_transfer_geometry``). Coordinates that were
    written and put back (``ephemeral_coords``, a restore, a deform back to
    rest) are those the mesh was made with, and the mesh is read on them as
    one that was never touched.

    Only the record of the mesh's own moves is read. A mesh made on a moved one
    (a cut, a placement) was built on the moved geometry: a fault cut into it
    lies on the trace there, as it does on the split level under it, and
    taking the mesh back through its host's move (``_addon_reference``, which
    serves the parent lookup) would part the two slits. A quadrilateral or
    hexahedral mesh answers ``None`` moved or not: the transfers of such a
    level follow its coordinates. So does a periodic mesh, which keeps no
    record (#1091)."""
    if (not mesh._moved_since_built or not mesh.isSimplex
            or not mesh._moved_off_transfer_geometry()):
        return None
    return np.asarray(mesh._get_coords_for_basis(
        degree, continuous, vertices=mesh._transfer_vertices))


# --------------------------------------------------------------------------- #
#  The recorded parent of a split cell (#1120)
# --------------------------------------------------------------------------- #
# A fault copy's column of the located transfer is "weak" when its norm (the sum
# of |weight| over the fine rows that read it) is below this fraction of the
# median fault-copy column norm. It bounds how little fine image a coarse fault
# copy may have before the recorded parent's rows are taken for it. It scales
# with the copies' own norms, so it does not depend on the mesh size or the
# degree's weight scale; it is dimensionless.
#
# Measured on the #1120 fixture (the transfer between the two finest split
# levels, degree 2), as a fraction of the median copy column:
#   at rest:                    flagged 4 copies, all 0;      smallest kept 0.255
#   every add-on level moved
#     by 0.002 across the fault: flagged 5, all 0;            smallest kept 0.221
#     by 0.015 across the fault: flagged 13, largest 0.069;   smallest kept 0.379
# so 0.1 sits in the gap 0.069 to 0.221 (1.45x above its lower edge, 2.2x below
# its upper edge). Over 13 split pairs on 8 variants of the fixture (other
# amplitudes, two other traces, a three-level add-on) the pooled gap is 0.069 to
# 0.182 (1.8x below the upper edge). Every weak copy's rows come from its own side of the fault,
# so the side alone does not tell a weak copy from a sound one.
# tests/test_1120_split_transfer_fault_copies.py fails if the value leaves that
# gap.
_WEAK_COPY = 0.1

# The hybrid's record of its last build (``cell_located_prolongation`` and the
# parallel transfer): weak copy columns found, rows taken from the recorded
# parent, and fine nodes whose star held no same-side candidate.
last_parent_rows = None
# cells of the last recorded-parent pair, both levels, that touch both copies of
# one fault (rank-local; summed over the ranks in ``last_parent_rows``)
last_side_conflicts = 0


def _split_record(mesh):
    """``(host_cell_of_each_cell, host)`` that ``fault_split.add_fault`` recorded
    on a cut-and-split mesh, or None."""
    record = getattr(mesh, "_cut_parent", None)
    host = getattr(mesh, "_cut_host", None)
    if record is None or host is None:
        return None
    return np.asarray(record, dtype=np.int64), host


def _moved_off_build(mesh):
    """Whether ``mesh`` sits off the geometry it was made in. Collective (the
    move check reads every rank's coordinates)."""
    return bool(mesh._moved_since_built and mesh.isSimplex
                and mesh._moved_off_transfer_geometry())


def _built_cell_table(mesh, moved=None):
    """:func:`_cell_vertex_table` on the geometry ``mesh`` was made in: the
    nesting of two adapt levels is that of their built grids. Collective unless
    ``moved`` (from :func:`_moved_off_build`, read on every rank) is given;
    rank-local then."""
    if moved is None:
        moved = _moved_off_build(mesh)
    vxy, cv = _cell_vertex_table(mesh)
    if moved:
        vxy = np.asarray(mesh._transfer_vertices)
    return vxy, cv


def _cell_fault_sides(mesh):
    """``(side, names, conflicts)``. ``side`` is ``(n_cells, n_faults)``: +1 for a
    cell touching the Plus copy of a point of that fault, -1 the Minus copy, 0
    neither (topological, from ``_fault_point_pairs``: keys Minus, values Plus).

    A cell touching both copies of one fault has no side: it is given 0, so the
    side filter excludes nothing for it, and is counted in ``conflicts`` (summed
    over the faults). No such cell has been seen; one could arise at a tip or a
    junction, where the order the copies were visited in decided its side.
    Rank-local."""
    dm = mesh.dm
    cS, cE = dm.getHeightStratum(0)
    pairs = getattr(mesh, "_fault_point_pairs", None) or {}
    names = sorted(pairs)
    side = np.zeros((cE - cS, len(names)), dtype=np.int64)
    conflicts = 0
    for j, name in enumerate(names):
        touches = {-1: np.zeros(cE - cS, dtype=bool), 1: np.zeros(cE - cS, dtype=bool)}
        for q_minus, q_plus in pairs[name].items():
            for q, sign in ((q_minus, -1), (q_plus, 1)):
                star = np.asarray(dm.getTransitiveClosure(int(q), useCone=False)[0])
                touches[sign][star[(star >= cS) & (star < cE)] - cS] = True
        both = touches[-1] & touches[1]
        side[touches[1], j] = 1
        side[touches[-1], j] = -1
        side[both, j] = 0
        conflicts += int(both.sum())
    return side, names, conflicts


def _fault_copy_nodes(mesh, degree, continuous):
    """Rows of ``mesh``'s nodes (as :meth:`Mesh._cell_node_indices` numbers them)
    that sit on a split fault point, either copy: read from the section of the
    paired points, not from coordinates."""
    pairs = getattr(mesh, "_fault_point_pairs", None) or {}
    points = sorted({int(q) for pp in pairs.values() for kv in pp.items() for q in kv})
    # built on every rank, a rank holding no fault point too: making the
    # basis DM is collective
    dmb = mesh._basis_coordinate_dm(degree, continuous)
    sec = dmb.getLocalSection()
    cdim = mesh.cdim
    rows = []
    for q in points:
        dof = sec.getDof(q)
        if dof:
            off = sec.getOffset(q)
            rows.extend(range(off // cdim, (off + dof) // cdim))
    dmb.destroy()
    return np.unique(np.asarray(rows, dtype=np.int64))


def _recorded_parent_cells(coarse, fine, Xf, fn, vxy_c, cv_c, vxy_f, cv_f,
                           host_tables=None):
    """Per fine node, the coarse cell its row is read in under the recorded
    parent rule, or -1; and the number of fine cells whose own candidates were
    all across the fault and whose face neighbours lent none. ``None`` when the
    pair carries no record.

    A fine cell's parent is one of the cut pieces of the coarse host cell that
    its host cell nests in (the two hosts are adapt levels, nested in the grids
    they were built on). Pieces on the other side of a fault are not
    candidates. A cell left with none borrows the candidates of its face
    neighbours (which never lie across the split fault). A fine node takes,
    among the candidates of every fine cell in its star, the one that holds it
    best: the largest smallest barycentric coordinate.

    ``host_tables`` are the two hosts' :func:`_built_cell_table`, which is
    collective: a parallel caller reads them on every rank first."""
    rf, rc = _split_record(fine), _split_record(coarse)
    if rf is None or rc is None:
        return None
    pf, host_f = rf
    pc, host_c = rc
    (vh_f, ch_f), (vh_c, ch_c) = (host_tables if host_tables is not None
                                  else (_built_cell_table(host_f),
                                        _built_cell_table(host_c)))
    if pf.shape[0] != cv_f.shape[0] or pc.shape[0] != cv_c.shape[0]:
        return None
    nest = np.full(ch_f.shape[0], -1, dtype=np.int64)
    if ch_f.shape[0] and ch_c.shape[0]:
        cell, lam = locate_in_cells_exhaustive(vh_f[ch_f].mean(axis=1), vh_c, ch_c)
        nest = np.where(lam.min(axis=1) < -_INSIDE_TOL, -1, cell)
    # the cut pieces of each coarse host cell
    order = np.argsort(pc, kind="stable")
    sorted_pc = pc[order]
    global last_side_conflicts
    side_f, names_f, conflicts_f = _cell_fault_sides(fine)
    side_c, names_c, conflicts_c = _cell_fault_sides(coarse)
    last_side_conflicts = conflicts_f + conflicts_c
    common = [n for n in names_f if n in names_c]
    sf = side_f[:, [names_f.index(n) for n in common]]
    sc = side_c[:, [names_c.index(n) for n in common]]

    def pieces(host_cell):
        lo = np.searchsorted(sorted_pc, host_cell, side="left")
        hi = np.searchsorted(sorted_pc, host_cell, side="right")
        return order[lo:hi]

    def same_side(k, cand):
        if not common or not cand.size:
            return cand
        across = (sf[k][None, :] * sc[cand] == -1).any(axis=1)
        return cand[~across]

    n_fine = cv_f.shape[0]
    cands = []
    for k in range(n_fine):
        h = pf[k]
        cand = pieces(nest[h]) if h >= 0 and nest[h] >= 0 else np.zeros(0, np.int64)
        cands.append(same_side(k, cand))
    # a cell whose candidates are all across the fault borrows its face
    # neighbours' (W1's rule): the split separates the two sides, so a face
    # neighbour is on the same side
    dm = fine.dm
    cS = dm.getHeightStratum(0)[0]
    stranded = 0
    for k in [k for k in range(n_fine) if not cands[k].size]:
        lent = []
        for f in dm.getCone(k + cS):
            for other in dm.getSupport(f):
                o = int(other) - cS
                if o != k and 0 <= o < n_fine and cands[o].size:
                    lent.append(cands[o])
        cands[k] = same_side(k, np.unique(np.concatenate(lent))) if lent else cands[k]
        stranded += not cands[k].size
    # each node: the candidate of its star that holds it best
    nb = fn.shape[1]
    kk = np.repeat(np.arange(n_fine), [c.size for c in cands])
    cc = np.concatenate(cands) if kk.size else np.zeros(0, np.int64)
    n_nodes = Xf.shape[0]
    best = np.full(n_nodes, -np.inf)
    cells = np.full(n_nodes, -1, dtype=np.int64)
    if kk.size:
        nodes = fn[kk].ravel()                                 # (npair * nb,)
        cand = np.repeat(cc, nb)
        lam = _barycentric(Xf[nodes], vxy_c[cv_c[cand]])
        score = lam.min(axis=1)
        # the highest score per node: sort by (node, score), keep the last
        o = np.lexsort((score, nodes))
        last = np.r_[nodes[o][1:] != nodes[o][:-1], True]
        best[nodes[o][last]] = score[o][last]
        cells[nodes[o][last]] = cand[o][last]
    return cells, stranded


_warned_unrepaired = False


def _warn_unrepaired(remaining, weak):
    """Once per Python session: fault copies the repair left weak. COLLECTIVE
    callers pass agreed counts; rank 0 prints."""
    global _warned_unrepaired
    if not remaining or _warned_unrepaired or uw.mpi.rank != 0:
        return
    _warned_unrepaired = True
    import warnings

    warnings.warn(
        f"fault_mg: {remaining} of {weak} weak coarse fault copies in a split-level "
        f"transfer have no recorded-parent row to repair them, so they keep a "
        f"(nearly) empty column and the coarse level may have null directions "
        f"(#1120). This happens when the coarse levels do not follow a move of "
        f"the finest; the count is in solve_report.config['multigrid_hierarchy']"
        f"['unrepaired_fault_copies'].", stacklevel=4)


def _weak_copy_columns(norms):
    """The copies whose column norm is below ``_WEAK_COPY`` of the median."""
    if not norms.size:
        return np.zeros(0, dtype=bool)
    med = float(np.median(norms))
    return norms < _WEAK_COPY * med


# --------------------------------------------------------------------------- #
#  Serial transfer
# --------------------------------------------------------------------------- #
def cell_located_prolongation(coarse, fine, degree, continuous=True,
                              coarse_coords=None, fine_coords=None,
                              fine_vertices=None):
    """Side-aware, cell-located node prolongation ``(n_fine_nodes, n_coarse_nodes)``
    as scipy CSR (serial). Exact for nested pairs; on non-nested pairs it
    reproduces the located coarse cell's polynomial, with the evaluation point
    clamped into the cell.

    ``fine_vertices`` are the fine level's vertices where they are not the
    DM's: a moved level is located on the geometry it was made in
    (``Mesh._transfer_vertices``), and ``fine_coords`` are then its nodes on
    that geometry (:func:`as_built_nodes`)."""
    cn = np.asarray(coarse._cell_node_indices(degree, continuous))
    fn = np.asarray(fine._cell_node_indices(degree, continuous))
    Xc = (np.asarray(coarse_coords) if coarse_coords is not None
          else np.asarray(coarse._get_coords_for_basis(degree, continuous)))
    Xf = (np.asarray(fine_coords) if fine_coords is not None
          else np.asarray(fine._get_coords_for_basis(degree, continuous)))
    vxy_c, cv_c = _cell_vertex_table(coarse, as_built=fine_vertices is not None)
    vxy_f, cv_f = _cell_vertex_table(fine)
    if fine_vertices is not None:
        vxy_f = fine_vertices
    owner = _fine_cell_of_node(fn, Xf.shape[0])
    if (owner < 0).any():
        raise RuntimeError("fault_mg: a fine node belongs to no cell")
    fcent = vxy_f[cv_f].mean(axis=1)
    pcell, _lam_c = locate_in_cells(fcent, vxy_c, cv_c)
    cells = pcell[owner]
    lam = _barycentric(Xf, vxy_c[cv_c[cells]])
    W = _node_weights(Xf, cells, lam, Xc, cn, vxy_c, cv_c, degree)
    nb = W.shape[1]
    cells, W = _recorded_rows_where_weak(coarse, fine, degree, continuous, Xf, Xc,
                                         cn, fn, vxy_c, cv_c, vxy_f, cv_f, cells, W)
    rows = np.repeat(np.arange(Xf.shape[0]), nb)
    cols = cn[cells].ravel()
    vals = W.ravel()
    keep = np.abs(vals) > 1e-13
    P = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])),
                      shape=(Xf.shape[0], Xc.shape[0]))
    P.sum_duplicates()
    return P


def _recorded_rows_where_weak(coarse, fine, degree, continuous, Xf, Xc, cn, fn,
                              vxy_c, cv_c, vxy_f, cv_f, cells, W):
    """The located rows, with the recorded parent's rows taken where the located
    rule leaves a fault copy (nearly) without a fine image (#1120): a coarse
    fault-pair node whose copy has no fine image on its own side makes the
    rotated pair's mean and jump columns proportional, and the Galerkin level
    singular. Only those rows change: the parent rule everywhere puts nodes in
    the thin pieces the coarse cut leaves, which costs smoother work for no
    gain (W1's decision on #1120). Serial."""
    global last_parent_rows
    last_parent_rows = None
    copies = _fault_copy_nodes(coarse, degree, continuous)
    if not copies.size:
        return cells, W
    norms = np.zeros(Xc.shape[0])
    np.add.at(norms, cn[cells].ravel(), np.abs(W).ravel())
    weak = copies[_weak_copy_columns(norms[copies])]
    if not weak.size:
        last_parent_rows = dict(weak_copies=0, rows=0, stranded_cells=0, remaining=0)
        return cells, W
    rec = _recorded_parent_cells(coarse, fine, Xf, fn, vxy_c, cv_c, vxy_f, cv_f)
    if rec is None:
        # no record (a label-embedded fault, a 3-D sheet): nothing to repair with
        last_parent_rows = dict(weak_copies=int(weak.size), rows=0,
                                stranded_cells=None, remaining=int(weak.size))
        _warn_unrepaired(int(weak.size), int(weak.size))
        return cells, W
    pcells, stranded = rec
    have = np.flatnonzero(pcells >= 0)
    lam = _barycentric(Xf[have], vxy_c[cv_c[pcells[have]]])
    Wp = _node_weights(Xf[have], pcells[have], lam, Xc, cn, vxy_c, cv_c, degree)
    is_weak = np.zeros(Xc.shape[0], dtype=bool)
    is_weak[weak] = True
    reach = (is_weak[cn[pcells[have]]] & (np.abs(Wp) > 1e-13)).any(axis=1)
    rows = have[reach]
    cells = cells.copy()
    W = W.copy()
    cells[rows] = pcells[rows]
    W[rows] = Wp[reach]
    # the copies still weak afterwards, against the same bar
    after = np.zeros(Xc.shape[0])
    np.add.at(after, cn[cells].ravel(), np.abs(W).ravel())
    bar = _WEAK_COPY * float(np.median(norms[copies]))
    remaining = int((after[weak] < bar).sum())
    last_parent_rows = dict(weak_copies=int(weak.size), rows=int(rows.size),
                            stranded_cells=int(stranded), remaining=remaining,
                            side_conflicts=int(last_side_conflicts))
    _warn_unrepaired(remaining, int(weak.size))
    return cells, W


# --------------------------------------------------------------------------- #
#  Parallel transfer
# --------------------------------------------------------------------------- #
def cell_located_transfer_parallel(coarse, fine, degree, continuous,
                                   coarse_coords, fine_coords, coarse_layout,
                                   fine_layout, ncomp, comm, fine_vertices=None):
    """The same transfer as :func:`cell_located_prolongation`, reduced->reduced,
    as an MPIAIJ matrix.

    Every rank locates its OWNED fine rows in its LOCAL coarse mesh (owned plus
    ghost cells, whose nodes carry the owner's global index through the layout).
    A fine node whose coarse cell is not local is a MISS: the misses are
    all-gathered as (centroid, node position) queries, every rank answers the
    ones it finds in its own cells, and the asker takes the best answer (the
    largest minimum barycentric coordinate). A query nobody finds — a node outside
    every coarse cell, as at a curved boundary — keeps the asker's own clamped
    best. ``coarse_layout`` / ``fine_layout`` are :class:`custom_mg.LevelLayout`.
    ``fine_vertices`` and ``fine_coords`` are a moved level's vertices and
    nodes on the geometry it was made in, as in
    :func:`cell_located_prolongation`.
    """
    from underworld3.utilities.custom_mg import CollectiveBuildError
    from underworld3.utilities.fault_contact import _collective_raise

    m4 = comm.tompi4py()
    # The node tables build a basis DM, which is collective, so they are read
    # on every rank first (and cached on the mesh); the rest of the opening is
    # rank-local and read under one guard, raised on every rank (#874)
    cn = np.asarray(coarse._cell_node_indices(degree, continuous))
    fn = np.asarray(fine._cell_node_indices(degree, continuous))
    problem = None
    try:
        Xc = np.asarray(coarse_coords)
        Xf = np.asarray(fine_coords)
        vxy_c, cv_c = _cell_vertex_table(coarse, as_built=fine_vertices is not None)
        vxy_f, cv_f = _cell_vertex_table(fine)
        if fine_vertices is not None:
            vxy_f = fine_vertices
        l2g_c = np.asarray(coarse_layout.l2g, dtype=np.int64).reshape(-1, ncomp)
        l2g_f = np.asarray(fine_layout.l2g, dtype=np.int64).reshape(-1, ncomp)
        fstart, fend = fine_layout.rstart, fine_layout.rend
        cstart, cend = coarse_layout.rstart, coarse_layout.rend
        n_f = Xf.shape[0]
        nb = cn.shape[1]
        owner = _fine_cell_of_node(fn, n_f)
        # the fine nodes with at least one owned row (ghost nodes are another
        # rank's)
        mine = np.flatnonzero(((l2g_f >= fstart) & (l2g_f < fend)).any(axis=1))
        fcent = vxy_f[cv_f].mean(axis=1)
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the cell-located transfer failed to read the level "
                   f"tables: {type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)

    # A failure on one rank is raised on every rank, at the next collective
    # (fault_contact._collective_raise), never alone: a rank-local raise left
    # the others waiting in the stats allreduce (#874).
    problem = ("fault_mg: a fine node belongs to no cell"
               if (owner < 0).any() else None)
    pcell = np.full(mine.size, -1)
    lam_c = np.full((mine.size, cv_c.shape[1]), -np.inf)
    if cv_c.shape[0] and problem is None:
        try:
            pcell, lam_c = locate_in_cells(fcent[owner[mine]], vxy_c, cv_c)
        except Exception as err:   # sanctioned: raised on every rank just below
            problem = (f"fault_mg: the cell-located transfer failed: "
                       f"{type(err).__name__}: {err}")
    inside = lam_c.min(axis=1) >= -_INSIDE_TOL

    # --- local hits ------------------------------------------------------- #
    hit = mine[inside]
    cells = pcell[inside]
    gcols = np.empty((0, nb, ncomp), dtype=np.int64)
    W = np.empty((0, nb))
    if hit.size and problem is None:
        try:
            lam = _barycentric(Xf[hit], vxy_c[cv_c[cells]])
            W = _node_weights(Xf[hit], cells, lam, Xc, cn, vxy_c, cv_c, degree)
            gcols = l2g_c[cn[cells]]                         # (nh, nb, ncomp)
        except Exception as err:   # sanctioned: raised on every rank just below
            problem = (f"fault_mg: the cell-located transfer failed: "
                       f"{type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    hit_nodes, hit_W, hit_cols = [hit], [W], [gcols]

    # --- misses: ask the other ranks -------------------------------------- #
    miss = mine[~inside]
    # a record of the rank-local hit rate, for the hierarchy's report
    global last_transfer_stats
    last_transfer_stats = {
        "owned_nodes": int(m4.allreduce(int(mine.size))),
        "misses": int(m4.allreduce(int(miss.size))),
        "local_coarse_cells": m4.allgather(int(cv_c.shape[0])),
        "local_fine_cells": m4.allgather(int(cv_f.shape[0])),
    }
    q_cent = fcent[owner[miss]]
    q_node = Xf[miss]
    all_cent = m4.allgather(q_cent)
    all_node = m4.allgather(q_node)
    counts = np.array([a.shape[0] for a in all_cent])
    total = int(counts.sum())
    if total:
        Qc = (np.vstack(all_cent) if total else
              np.zeros((0, Xf.shape[1])))
        Qn = np.vstack(all_node)
        offs = np.concatenate([[0], np.cumsum(counts)])
        qcell = np.full(total, -1)
        qlam = np.full((total, cv_c.shape[1]), -np.inf)
        answer_problem = None
        if cv_c.shape[0]:
            try:
                qcell, qlam = locate_in_cells(Qc, vxy_c, cv_c)
            except Exception as err:   # sanctioned: raised on every rank below
                answer_problem = (f"fault_mg: the cell-located transfer failed: "
                                  f"{type(err).__name__}: {err}")
        qin = qlam.min(axis=1) >= -_INSIDE_TOL
        found = np.flatnonzero(qin) if answer_problem is None else np.zeros(0, dtype=np.int64)
        Wq = np.zeros((0, nb))
        colsq = np.zeros((0, nb, ncomp), dtype=np.int64)
        score = np.zeros(0)
        if found.size:
            try:
                lamn = _barycentric(Qn[found], vxy_c[cv_c[qcell[found]]])
                Wq = _node_weights(Qn[found], qcell[found], lamn, Xc, cn,
                                   vxy_c, cv_c, degree)
                colsq = l2g_c[cn[qcell[found]]]
                score = qlam[found].min(axis=1)
            except Exception as err:   # sanctioned: raised on every rank below
                answer_problem = (f"fault_mg: the cell-located transfer failed: "
                                  f"{type(err).__name__}: {err}")
                found = found[:0]
        _collective_raise(answer_problem, error=CollectiveBuildError)
        # answers travel back to every rank; each keeps those for its own queries
        ans_idx = m4.allgather(found)
        ans_W = m4.allgather(Wq)
        ans_cols = m4.allgather(colsq)
        ans_score = m4.allgather(score)
        lo, hi = offs[m4.rank], offs[m4.rank + 1]
        best_score = np.full(miss.size, -np.inf)
        best_W = np.zeros((miss.size, nb))
        best_cols = np.full((miss.size, nb, ncomp), -1, dtype=np.int64)
        answered = np.zeros(miss.size, dtype=bool)
        for idx, Wa, ca, sa in zip(ans_idx, ans_W, ans_cols, ans_score):
            sel = (idx >= lo) & (idx < hi)
            if not sel.any():
                continue
            local = idx[sel] - lo
            better = sa[sel] > best_score[local]
            local = local[better]
            best_score[local] = sa[sel][better]
            best_W[local] = Wa[sel][better]
            best_cols[local] = ca[sel][better]
            answered[local] = True
        # nobody found it: this rank's own clamped best (if it has coarse cells)
        rest = np.flatnonzero(~answered)
        rest_problem = None
        if rest.size and cv_c.shape[0]:
            try:
                cells_r = pcell[~inside][rest]
                lam_r = _barycentric(Xf[miss[rest]], vxy_c[cv_c[cells_r]])
                best_W[rest] = _node_weights(Xf[miss[rest]], cells_r, lam_r, Xc, cn,
                                             vxy_c, cv_c, degree)
                best_cols[rest] = l2g_c[cn[cells_r]]
                answered[rest] = True
            except Exception as err:   # sanctioned: raised on every rank below
                rest_problem = (f"fault_mg: the cell-located transfer failed: "
                                f"{type(err).__name__}: {err}")
        if rest_problem is None and not answered.all():
            rest_problem = ("fault_mg: a fine node could not be located in any "
                            "coarse cell on any rank")
        _collective_raise(rest_problem, error=CollectiveBuildError)
        hit_nodes.append(miss)
        hit_W.append(best_W)
        hit_cols.append(best_cols)

    nodes = np.concatenate(hit_nodes)
    Wall = np.vstack(hit_W)
    Call = np.concatenate(hit_cols) if len(hit_cols) > 1 else hit_cols[0]

    # --- the recorded parent's rows where a fault copy is left weak (#1120) -- #
    Wall, Call = _recorded_rows_where_weak_parallel(
        coarse, fine, degree, continuous, Xf, Xc, cn, fn, vxy_c, cv_c, vxy_f, cv_f,
        nodes, Wall, Call, l2g_c, l2g_f, fstart, fend, ncomp, m4)

    # --- assemble owned rows ---------------------------------------------- #
    return _assemble_owned_rows(nodes, Wall, Call, l2g_f, fstart, fend, cstart,
                                cend, ncomp, nb, comm)


def _recorded_rows_where_weak_parallel(coarse, fine, degree, continuous, Xf, Xc, cn,
                                       fn, vxy_c, cv_c, vxy_f, cv_f, nodes, Wall,
                                       Call, l2g_c, l2g_f, fstart, fend, ncomp, m4):
    """:func:`_recorded_rows_where_weak` for the parallel transfer, on its
    reduced global columns. A copy column's norm sums the owned rows of every
    rank (one allreduce over the copies' global columns, which every rank
    learns by one allgather), so every rank agrees which copies are weak. The
    record and the parent rows are rank-local: the add-on partition makes the
    fault region rank-interior, so the cut, the split and the nesting of the
    two hosts are. COLLECTIVE: every rank reaches every exchange, and a
    rank-local failure is raised on every rank."""
    from underworld3.utilities.custom_mg import CollectiveBuildError
    from underworld3.utilities.fault_contact import _collective_raise

    global last_parent_rows
    problem = None
    copy_cols = np.zeros(0, dtype=np.int64)
    copy_nodes = np.zeros((0, ncomp), dtype=np.int64)
    try:
        copies = _fault_copy_nodes(coarse, degree, continuous)
        # each copy node by its global columns (one per component): the counts
        # below are of nodes, as in serial, not of columns (#1206 review)
        copy_nodes = l2g_c[copies]
        copy_nodes = copy_nodes[(copy_nodes >= 0).any(axis=1)]
        copy_cols = np.unique(copy_nodes.ravel())
        copy_cols = copy_cols[copy_cols >= 0]
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: reading the coarse fault copies failed: "
                   f"{type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    every = np.unique(np.concatenate(m4.allgather(copy_cols)))
    node_table = np.unique(np.vstack(m4.allgather(copy_nodes)), axis=0) \
        if every.size else np.zeros((0, ncomp), dtype=np.int64)

    def nodes_touching(cols):
        """How many copy nodes have a column in ``cols`` (every rank agrees)."""
        return int(np.isin(node_table, cols).any(axis=1).sum()) if cols.size else 0
    if not every.size:
        last_parent_rows = None
        return Wall, Call
    owned_row = (l2g_f[nodes] >= fstart) & (l2g_f[nodes] < fend)     # (n, ncomp)

    def column_norms(W, C):
        """This rank's owned rows' share of each copy column's norm."""
        local = np.zeros(every.size)
        for c in range(ncomp):
            cols = C[:, :, c]                                          # (n, nb)
            use = owned_row[:, c][:, None] & (cols >= 0)
            pos = np.searchsorted(every, cols[use])
            hit = (pos < every.size) & (every[np.minimum(pos, every.size - 1)]
                                        == cols[use])
            np.add.at(local, pos[hit], np.abs(W)[use][hit])
        return local

    problem = None
    local = np.zeros(every.size)
    try:
        local = column_norms(Wall, Call)
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: summing the fault-copy columns failed: "
                   f"{type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    norms = np.empty_like(local)
    m4.Allreduce(local, norms)
    weak_mask = _weak_copy_columns(norms)
    weak_cols = every[weak_mask]
    n_weak = int(weak_cols.size)
    rows_taken = 0
    stranded = None
    side_conflicts = 0
    # the hosts' built geometry is read collectively, on every rank, before
    # anything rank-local can fail: the record is on every rank or on none
    tables = None
    have_record = bool(m4.allreduce(int(_split_record(fine) is not None
                                        and _split_record(coarse) is not None),
                                    op=MPI.MIN)) if n_weak else False
    if have_record:
        problem = None
        try:
            hosts = (_split_record(fine)[1], _split_record(coarse)[1])
        except Exception as err:   # sanctioned: raised on every rank just below
            problem = (f"fault_mg: reading the split record failed: "
                       f"{type(err).__name__}: {err}")
        _collective_raise(problem, error=CollectiveBuildError)
        # the move check is collective, so it runs on every rank before the
        # guard; the tables themselves are rank-local and read inside it
        moved = (_moved_off_build(hosts[0]), _moved_off_build(hosts[1]))
    problem = None
    if have_record:
        try:
            tables = (_built_cell_table(hosts[0], moved[0]),
                      _built_cell_table(hosts[1], moved[1]))
            rec = _recorded_parent_cells(coarse, fine, Xf, fn, vxy_c, cv_c, vxy_f, cv_f,
                                         host_tables=tables)
            if rec is not None:
                pcells, stranded = rec
                side_conflicts = last_side_conflicts
                pc_nodes = pcells[nodes]
                have = np.flatnonzero(pc_nodes >= 0)
                if have.size:
                    at = nodes[have]
                    lam = _barycentric(Xf[at], vxy_c[cv_c[pc_nodes[have]]])
                    Wp = _node_weights(Xf[at], pc_nodes[have], lam, Xc, cn, vxy_c,
                                       cv_c, degree)
                    Cp = l2g_c[cn[pc_nodes[have]]]                     # (h, nb, ncomp)
                    reach = (np.isin(Cp, weak_cols)
                             & (np.abs(Wp) > 1e-13)[:, :, None]).any(axis=(1, 2))
                    take = have[reach]
                    Wall = Wall.copy()
                    Call = Call.copy()
                    Wall[take] = Wp[reach]
                    Call[take] = Cp[reach]
                    rows_taken = int(take.size)
        except Exception as err:   # sanctioned: raised on every rank just below
            problem = (f"fault_mg: the recorded-parent rows failed: "
                       f"{type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    # the copies still weak afterwards, against the same bar
    remaining = 0
    if n_weak:
        problem = None
        after_local = np.zeros(every.size)
        try:
            after_local = column_norms(Wall, Call)
        except Exception as err:   # sanctioned: raised on every rank just below
            problem = (f"fault_mg: summing the fault-copy columns failed: "
                       f"{type(err).__name__}: {err}")
        _collective_raise(problem, error=CollectiveBuildError)
        after = np.empty_like(after_local)
        m4.Allreduce(after_local, after)
        bar = _WEAK_COPY * float(np.median(norms))
        remaining = nodes_touching(every[weak_mask][after[weak_mask] < bar])
    n_weak = nodes_touching(weak_cols)
    last_parent_rows = dict(
        weak_copies=n_weak,
        rows=int(m4.allreduce(rows_taken)),
        stranded_cells=int(m4.allreduce(int(stranded or 0))),
        remaining=remaining,
        side_conflicts=int(m4.allreduce(int(side_conflicts))))
    _warn_unrepaired(remaining, n_weak)
    return Wall, Call


def locate_in_cells_exhaustive(points, vxy, cv):
    """:func:`locate_in_cells`, widening the search for every point still outside
    its candidate. On a graded mesh a large cell's centroid can be farther from a
    point inside it than many small neighbours' centroids are, so the nearest
    sixteen can all miss: the misses are retried against the nearest 128 and
    1024, and what still misses is tested against every cell, one point at a
    time (memory one cell table, not points times cells). Returns
    ``(cell, lam)``; a point inside no cell keeps its best candidate with
    ``lam.min() < -_INSIDE_TOL``."""
    cell, lam = locate_in_cells(points, vxy, cv)
    if cv.shape[0] == 0:
        return cell, lam
    for k in (128, 1024):
        miss = np.flatnonzero(lam.min(axis=1) < -_INSIDE_TOL)
        if miss.size == 0:
            return cell, lam
        c2, l2 = locate_in_cells(points[miss], vxy, cv, k=k)
        better = l2.min(axis=1) > lam[miss].min(axis=1)
        cell[miss[better]] = c2[better]
        lam[miss[better]] = l2[better]
    V = vxy[cv]
    for k in np.flatnonzero(lam.min(axis=1) < -_INSIDE_TOL):
        lam_all = _barycentric(np.repeat(points[k][None, :], cv.shape[0], axis=0), V)
        best = int(np.argmax(lam_all.min(axis=1)))
        if lam_all[best].min() > lam[k].min():
            cell[k], lam[k] = best, lam_all[best]
    return cell, lam


# --------------------------------------------------------------------------- #
#  The provenance transfer: the one pair the add-on partition moved
# --------------------------------------------------------------------------- #
def provenance_source(coarse, fine):
    """The mesh that records, per cell, where its parent on ``coarse`` lives —
    ``fine`` itself or an ancestor of it (the add-on level as the add-on
    partition left it, before the cut and the split re-represented it; see
    ``addon_partition``). ``None`` when the pair carries no such record."""
    m = fine
    while m is not None:
        if (getattr(m, "_addon_below", None) is coarse
                and getattr(m, "_addon_parent", None) is not None):
            return m
        m = getattr(m, "parent", None)
    return None


def provenance_transfer_parallel(coarse, fine, pre, degree, continuous,
                                 coarse_coords, fine_coords, coarse_layout,
                                 fine_layout, ncomp, comm):
    """The cell-located transfer for a pair the add-on partition moved apart,
    built from the recorded parent relation instead of a search.

    ``pre`` carries the record (``provenance_source``): every cell of ``pre``
    knows the rank and local index of its parent on ``coarse``. It is ``fine``
    itself whenever the record was inherited when ``fine`` was made (the cut,
    the placement and the split call ``addon_partition.inherit_provenance``),
    and then a node's own cell is the recorded cell. Otherwise the fine cell's
    centroid is located in ``pre`` (rank-local, since the surgery was, and a
    centroid is never on the fault). The recorded parent is then fetched — its node columns and vertex and node
    coordinates — through one star forest. Co-resident parents are a local
    copy; the moved units' parents come from their ranks. Nothing is
    all-gathered. ``coarse_layout`` / ``fine_layout`` are
    :class:`custom_mg.LevelLayout`.

    A node is weighted in its parent where it sits in the geometry of
    ``coarse``. That is its own position unless ``pre`` has moved since it was
    made (:func:`reference_vertices`); then the node is taken back through its
    cell of ``pre``, which is affine, so the pair has the transfer it had
    before the move (#1091).
    """
    # Every failure below is raised on every rank together, as a
    # CollectiveBuildError, so the hierarchy build degrades on all of them
    # (#886, #874): the checks on allreduced counts directly, the rank-local
    # reads, location and weighting through fault_contact._collective_raise.
    # None passes builder_failure: another builder cannot change a location or
    # a weight that failed, so a retry would fail the same way.
    from underworld3.utilities.custom_mg import CollectiveBuildError
    from underworld3.utilities.fault_contact import _collective_raise
    m4 = comm.tompi4py()
    # The node tables build a basis DM, which is collective, so they are read
    # on every rank first (and cached on the mesh); everything else the
    # transfer opens with is rank-local and read under one guard.
    cn = np.asarray(coarse._cell_node_indices(degree, continuous))
    fn = np.asarray(fine._cell_node_indices(degree, continuous))
    # The fine nodes are taken back to the geometry of ``coarse`` they were made
    # in when ``pre`` holds a reference (below). A coarse level that moved with
    # the finest is then read where it was made, its nodes and its cells, so the
    # pair stands on one geometry. The reference is read rank-locally under a
    # guard, and the move check (as_built_nodes, collective) is entered by
    # every rank when any rank's coarse side follows the finest.
    reference, follows, problem = None, False, None
    try:
        reference = reference_vertices(pre, coarse)
        follows = (reference is not None
                   and getattr(coarse, "_moves_with_the_finest", False))
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the provenance transfer failed to read the "
                   f"reference vertices: {type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    if m4.allreduce(bool(follows), op=MPI.LOR):
        built = as_built_nodes(coarse, degree, continuous)
        if follows and built is not None:
            coarse_coords = built
    problem = None
    try:
        Xc = np.asarray(coarse_coords)
        Xf = np.asarray(fine_coords)
        vxy_c, cv_c = _cell_vertex_table(coarse, as_built=reference is not None)
        vxy_f, cv_f = _cell_vertex_table(fine)
        vxy_p, cv_p = _cell_vertex_table(pre)
        l2g_c = np.asarray(coarse_layout.l2g, dtype=np.int64).reshape(-1, ncomp)
        l2g_f = np.asarray(fine_layout.l2g, dtype=np.int64).reshape(-1, ncomp)
        fstart, fend = fine_layout.rstart, fine_layout.rend
        cstart, cend = coarse_layout.rstart, coarse_layout.rend
        n_f = Xf.shape[0]
        nb = cn.shape[1]
        nv = cv_c.shape[1]
        dim = Xc.shape[1]
        owner = _fine_cell_of_node(fn, n_f)
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the provenance transfer failed to read the level "
                   f"tables: {type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    if m4.allreduce(int((owner < 0).sum())):
        raise CollectiveBuildError("fault_mg: a fine node belongs to no cell")
    mine = np.flatnonzero(((l2g_f >= fstart) & (l2g_f < fend)).any(axis=1))
    fcent = vxy_f[cv_f].mean(axis=1)
    if pre is fine:
        # the record is on this very mesh: a node's cell IS the recorded cell
        pcell = owner[mine]
        plam = np.zeros((mine.size, nv))
    else:
        # A rank-local failure is raised on every rank (#874): a rank that
        # raised alone left the others waiting in the allreduce below.
        pcell = np.zeros(mine.size, dtype=np.int64)
        plam = np.zeros((mine.size, nv))
        problem = None
        if mine.size:
            try:
                pcell, plam = locate_in_cells_exhaustive(fcent[owner[mine]],
                                                         vxy_p, cv_p)
            except Exception as err:   # sanctioned: raised on every rank just below
                problem = (f"fault_mg: the provenance transfer failed to locate "
                           f"the fine cells: {type(err).__name__}: {err}")
        # the same class as the checks beside it, so the build retries or
        # degrades on every rank together (#886)
        _collective_raise(problem, error=CollectiveBuildError)
    n_out = int(m4.allreduce(int((plam.min(axis=1) < -_INSIDE_TOL).sum())
                             if mine.size else 0))
    if n_out:
        raise CollectiveBuildError(
            f"fault_mg: {n_out} fine node(s) lie in no cell of the level as the "
            f"add-on partition left it; the surgery was not rank-local.")
    # The record is read, and each address checked, before the star forest is
    # built on it: one cell per cell of ``pre``, each a (rank, local cell) that
    # exists. A short or stale record on one rank raised an IndexError there
    # alone, or built an SF with an address out of range, while the other
    # ranks waited (#874). Every rank-local step up to the SF is under the
    # guard, and a failure is raised on every rank together.
    width = nb * ncomp + nb * dim + nv * dim
    nc_loc = cv_c.shape[0]
    coarse_cells = np.asarray(m4.allgather(int(nc_loc)), dtype=np.int64)
    uniq = np.zeros((0, 2), dtype=np.int32)
    inv = np.zeros(0, dtype=np.int64)
    root = np.zeros((nc_loc, width))
    problem = None
    try:
        record = np.asarray(pre._addon_parent)
        if record.ndim != 2 or record.shape != (cv_p.shape[0], 2):
            problem = (f"fault_mg: the add-on record of the level holds "
                       f"{tuple(record.shape)} entries for {cv_p.shape[0]} cells; "
                       f"it does not describe this mesh")
        else:
            parent = record.astype(np.int64)[pcell]                      # (nm, 2)
            rank_ok = (parent[:, 0] >= 0) & (parent[:, 0] < m4.size)
            cell_ok = rank_ok & (parent[:, 1] >= 0) & (
                parent[:, 1] < coarse_cells[np.where(rank_ok, parent[:, 0], 0)])
            if not cell_ok.all():
                problem = (f"fault_mg: {int((~cell_ok).sum())} recorded parent(s) "
                           f"name a rank or a cell that does not exist")
            else:
                # one fetch per distinct parent: node columns, node coordinates
                # and vertex coordinates, packed as doubles (indices exact
                # below 2**53)
                uniq, inv = np.unique(parent.astype(np.int32), axis=0,
                                      return_inverse=True)
                inv = inv.ravel()
                # explicit widths: a rank can own no cell of the coarse
                # level, and reshape(0, -1) cannot infer one
                root[:, : nb * ncomp] = l2g_c[cn].reshape(nc_loc, nb * ncomp)
                root[:, nb * ncomp: nb * ncomp + nb * dim] = (
                    Xc[cn].reshape(nc_loc, nb * dim))
                root[:, nb * ncomp + nb * dim:] = vxy_c[cv_c].reshape(nc_loc, nv * dim)
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the provenance transfer failed to read the "
                   f"add-on record: {type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    sf = PETSc.SF().create(comm=comm)
    sf.setGraph(nc_loc, None, np.ascontiguousarray(uniq, dtype=np.int32))
    sf.setUp()
    got = np.zeros((uniq.shape[0], width))
    unit = MPI.DOUBLE.Create_contiguous(width)
    unit.Commit()
    sf.bcastBegin(unit, root, got, MPI.REPLACE)
    sf.bcastEnd(unit, root, got, MPI.REPLACE)
    unit.Free()
    sf.destroy()
    # Everything from the fetched parents to the weights is rank-local, and
    # every rank enters the guard, a rank with no owned node too: a failure is
    # raised on every rank just below (#874)
    W = np.zeros((mine.size, nb))
    gcols = np.zeros((mine.size, nb, ncomp), dtype=np.int64)
    problem = None
    try:
        cols_u = np.rint(got[:, : nb * ncomp]).astype(np.int64).reshape(-1, nb, ncomp)
        Xn_u = got[:, nb * ncomp: nb * ncomp + nb * dim].reshape(-1, dim)
        V_u = got[:, nb * ncomp + nb * dim:].reshape(-1, dim)
        # the fetched parents as a virtual coarse mesh: cell k has nodes
        # k*nb .. and vertices k*nv ..
        nu = uniq.shape[0]
        cn_u = np.arange(nu * nb).reshape(nu, nb)
        cv_u = np.arange(nu * nv).reshape(nu, nv)
        Xw = Xf[mine]
        if mine.size:
            if reference is not None:
                at = _barycentric(Xw, vxy_p[cv_p[pcell]])
                Xw = np.einsum("nv,nvd->nd", at, reference[cv_p[pcell]])
            lam = _barycentric(Xw, V_u[cv_u[inv]])
            W = _node_weights(Xw, inv, lam, Xn_u, cn_u, V_u, cv_u, degree)
        gcols = cols_u[inv]                                    # (nm, nb, ncomp)
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the provenance transfer failed to weight "
                   f"the fine nodes: {type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)

    global last_transfer_stats
    last_transfer_stats = {
        "owned_nodes": int(m4.allreduce(int(mine.size))),
        "fetched_remote": int(m4.allreduce(int((uniq[:, 0] != m4.rank).sum()))),
        "local_coarse_cells": m4.allgather(int(nc_loc)),
        "local_fine_cells": m4.allgather(int(cv_f.shape[0])),
    }
    return _assemble_owned_rows(mine, W, gcols, l2g_f, fstart, fend, cstart,
                                cend, ncomp, nb, comm)


def _assemble_owned_rows(nodes, Wall, Call, l2g_f, fstart, fend, cstart, cend,
                         ncomp, nb, comm):
    """The owned rows of a reduced->reduced MPIAIJ transfer from per-node
    weights ``Wall (n, nb)`` on global coarse columns ``Call (n, nb, ncomp)``."""
    m4 = comm.tompi4py()
    nloc_f = fend - fstart
    nloc_c = cend - cstart
    rows_l, cols_l, vals_l = [], [], []
    for c in range(ncomp):
        grow = l2g_f[nodes, c]
        own = (grow >= fstart) & (grow < fend)
        if not own.any():
            continue
        gr = np.repeat(grow[own], nb)
        gc = Call[own][:, :, c].ravel()
        gv = Wall[own].ravel()
        keep = (gc >= 0) & (np.abs(gv) > 1e-13)
        rows_l.append(gr[keep] - fstart)
        cols_l.append(gc[keep])
        vals_l.append(gv[keep])
    if rows_l:
        rows_l = np.concatenate(rows_l)
        cols_l = np.concatenate(cols_l)
        vals_l = np.concatenate(vals_l)
    else:
        rows_l = np.zeros(0, dtype=np.int64)
        cols_l = np.zeros(0, dtype=np.int64)
        vals_l = np.zeros(0)
    loc = sp.csr_matrix((vals_l, (rows_l, cols_l)),
                        shape=(nloc_f, int(m4.allreduce(nloc_c))))
    loc.sum_duplicates()
    loc.sort_indices()
    P = PETSc.Mat().createAIJ(
        size=((nloc_f, None), (nloc_c, None)),
        csr=(loc.indptr.astype(PETSc.IntType), loc.indices.astype(PETSc.IntType),
             loc.data), comm=comm)
    P.assemble()
    return P


# --------------------------------------------------------------------------- #
#  Splitting the add-on levels
# --------------------------------------------------------------------------- #
def _resample_for_level(dm, P):
    """The 2-D trace ``P`` resampled at the cell size of the level ``dm``.

    ``add_fault`` pulls a vertex onto every sample of a 2-D trace. The finest
    trace is sampled at about the finest cell, so on a coarser level two or
    three vertices of one cell were pulled onto the line: the cell went flat,
    or the snapping inverted cells, and the level stayed welded.
    Here each piece of the trace between kept points (the tips, and the turns
    of more than 45 degrees that ``add_fault`` keeps a vertex on) gets
    ``floor(L / h)`` equal steps along its arc length ``L``, at least one,
    where ``h`` is the level's cell size along the piece (the median of
    :func:`fault_split._base_cell_size` at its samples): no two samples closer
    than the level's cell. The kept points are the trace's own, exactly, and
    every new sample lies on the trace. A piece sampled no finer than that is
    left as it is, so a trace no finer than the level comes back unchanged
    (the same object). COLLECTIVE (the cell size is agreed over the ranks).
    """
    from underworld3.utilities.fault_split import _base_cell_size, _turns

    P = np.asarray(P, dtype=float)
    if len(P) < 3:
        return P
    h = _base_cell_size(dm, P)
    keep = _turns(P)
    keep[[0, -1]] = True
    anchors = np.flatnonzero(keep)
    out = [P[:1]]
    changed = False
    for a, b in zip(anchors[:-1], anchors[1:]):
        piece = P[a:b + 1]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(piece, axis=0), axis=1))])
        n = max(1, int(np.floor(s[-1] / float(np.median(h[a:b + 1])))))
        if n >= len(piece) - 1:
            out.append(piece[1:])
            continue
        changed = True
        t = np.linspace(0.0, s[-1], n + 1)[1:-1]
        inner = np.column_stack([np.interp(t, s, piece[:, d]) for d in range(P.shape[1])])
        out.append(np.vstack([inner, piece[-1:]]))
    return np.vstack(out) if changed else P


def split_tail_levels(levels, fault_specs, verbose=False):
    """Replay the finest mesh's faults on each add-on level; return the levels
    (same order), split where the replay succeeds.

    ``fault_specs`` is the list ``fault_split.add_fault`` records on its child:
    ``("line", name, polyline)`` in 2-D, ``("sheet", name, points, triangles,
    placement options)`` in 3-D. Each level is cut and split exactly as the
    finest was, so its slit lies on the same geometry and the centroid rule of
    the transfer assigns sides consistently across levels. A level carries no
    tail of its own.

    The replay runs from the finest level down. A level the faults cannot be
    carried onto — a network whose one-cell ligament closes at the coarser
    spacing, so two labels meet; a sheet the placement refuses — is left WELDED
    there (it keeps the faults an earlier call split into it), and so is every
    level beneath it (a split level under a welded one would
    hand the welded level's single trace node one side's value). The hierarchy
    then has split levels down to the finest coarsening the geometry allows,
    and a warning says where the replay stopped and why.

    A 2-D trace is replayed resampled at each level's own cell size
    (:func:`_resample_for_level`: its tips and turns kept), not at the finest
    level's sampling, which pulled several vertices of one coarse cell onto
    the line and left a straight fault welded.
    """
    import warnings

    from underworld3.utilities.fault_contact import _collective_raise
    from underworld3.utilities.fault_split import add_fault

    entries = [tuple(spec[1:4]) for spec in fault_specs]
    kwargs = {}
    for spec in fault_specs:
        if spec[0] == "sheet" and len(spec) > 4:
            kwargs.update(spec[4])
    out = list(levels)
    if not entries:
        return out
    for k in range(len(levels) - 1, -1, -1):
        level = levels[k]
        problem = None
        # a 2-D trace at this level's own cell size; collective, so before the
        # try, on every rank alike
        here = [(entry[0], _resample_for_level(level.dm, entry[1]))
                if spec[0] == "line" else entry
                for spec, entry in zip(fault_specs, entries)]
        try:
            # the level arrives partitioned with the finest (the add-on
            # partition ran once, for every level): no second partition
            # the trace may still be sampled finer than this level where its
            # turns are close: control points sharing a vertex are recorded
            # on the level, not warned
            split = add_fault(level, here, verbose=verbose, partition=False,
                              on_shared="note", **kwargs)
        except Exception as exc:   # sanctioned: agreed below, the level stays welded
            problem = f"{type(exc).__name__}: {exc}"
        # the split's refusals are collective; a failure on one rank after its
        # last collective is not, and every rank must stop at the same level or
        # the ranks hold different hierarchies. Any exception is caught, so an
        # IndexError on one rank meets the same verdict (#886). A rank-local
        # raise inside the split, before its own collectives, still hangs: the
        # raising rank waits in the verdict, which has its own communicator so
        # it cannot pair with the split's collectives, and the others wait in
        # the split (issue #874)
        try:
            _collective_raise(problem)
        except RuntimeError as exc:
            warnings.warn(
                f"fault_mg: the fault(s) {[e[0] for e in entries]} could "
                f"not be carried onto add-on level {k} of {len(levels)} "
                f"({exc}); that level and the levels beneath it stay welded "
                f"there, the {len(levels) - 1 - k} finer add-on level(s) are "
                f"split.")
            break
        split._custom_mg_coarse_meshes = None
        out[k] = split
    return out


# --------------------------------------------------------------------------- #
#  Per-level pair rotation
# --------------------------------------------------------------------------- #
def level_pair_rotation(level, solver, field_id, cdm=None, layout=None):
    """The pair rotation of a split coarse level in the level's reduced
    velocity layout: ``(Q, Qt, normal_rows, layout)`` with ``Q`` an AIJ matrix
    (identity except one orthogonal ``2 dim`` block per coincident pair, mean rows
    on the Plus point and jump rows on the Minus point — the same construction as
    ``rotated_bc.build_rotation``) and ``normal_rows`` the global rows constrained
    out of the level (the opening jump; on a surface mesh also the jump and mean
    along the surface normal). The level's DOF layout is derived from the solver's
    discretisation copied onto the level DM (no throwaway solver). Not cached:
    the layout depends on the solver's essential conditions, and the rotated
    solve already keeps the composed prolongations across its Newton steps."""
    from underworld3.utilities import custom_mg, fault_contact

    if cdm is None:
        cdm = custom_mg._clone_dm_with_solver_discretisation(solver, level)
    if layout is None:
        layout = custom_mg._level_dof_layout(cdm, field_id)
    sub = custom_mg._field_subdm(cdm, field_id)
    lsec_sub = sub.getLocalSection()
    lsec = cdm.getLocalSection()
    dim = level.cdim
    manifold = level.dim < level.cdim
    l2g = np.asarray(layout.l2g, dtype=np.int64)
    rstart, rend = layout.rstart, layout.rend
    nloc = rend - rstart
    comm = cdm.getComm()
    N = int(comm.tompi4py().allreduce(nloc))

    # identity rows, replaced block by block
    rows = [np.arange(rstart, rend)]
    cols = [np.arange(rstart, rend)]
    vals = [np.ones(nloc)]
    is_block_row = np.zeros(nloc, dtype=bool)
    normal_rows = []
    s2 = 1.0 / np.sqrt(2.0)
    radial = fault_contact._radial_fn(level) if manifold else None
    problem = None
    try:
        for fname in level._fault_point_pairs:
            pairs = fault_contact._fault_pair_nodes_on(
                level, cdm, lsec, fname, field=field_id or 0)
            for q_plus, q_minus, nrm in pairs:
                frame = fault_contact._pair_frame_on(level, cdm, q_plus, nrm,
                                                     radial)
                op, om = lsec_sub.getOffset(q_plus), lsec_sub.getOffset(q_minus)
                gp = [int(l2g[op + c]) for c in range(dim)]
                gm = [int(l2g[om + c]) for c in range(dim)]
                if any(g < 0 for g in gp + gm):
                    continue
                owned_p = rstart <= gp[0] < rend
                owned_m = rstart <= gm[0] < rend
                if owned_p != owned_m:
                    raise RuntimeError(
                        "fault_mg: a coincident pair straddles ranks on a "
                        "coarse level — the split's redistribution should "
                        "make this impossible.")
                if not owned_p:
                    continue
                is_block_row[np.array(gp + gm) - rstart] = True
                for i, e in enumerate(frame):
                    for row, sgn in ((gp[i], 1.0), (gm[i], -1.0)):
                        rows.append(np.full(2 * dim, row))
                        cols.append(np.array(gp + gm))
                        vals.append(np.concatenate([s2 * e, sgn * s2 * e]))
                normal_rows.append(gm[0])
                if manifold:
                    normal_rows.append(gm[2])
                    normal_rows.append(gp[2])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        # drop the identity entry of every block row (the first nloc entries)
        keep = np.ones(len(rows), dtype=bool)
        keep[:nloc] = ~is_block_row
        loc = sp.csr_matrix((vals[keep], (rows[keep] - rstart, cols[keep])),
                            shape=(nloc, N))
        loc.sum_duplicates()
        loc.sort_indices()
    except Exception as err:   # sanctioned: raised on every rank just below
        # any exception, not only the straddle refusal: an IndexError from an
        # offset on one rank left the others waiting (#874)
        problem = (str(err) if isinstance(err, RuntimeError)
                   else f"fault_mg: the pair rotation failed: "
                        f"{type(err).__name__}: {err}")
    from underworld3.utilities.custom_mg import CollectiveBuildError
    fault_contact._collective_raise(problem, error=CollectiveBuildError)

    Q = PETSc.Mat().createAIJ(
        size=((nloc, None), (nloc, None)),
        csr=(loc.indptr.astype(PETSc.IntType), loc.indices.astype(PETSc.IntType),
             loc.data), comm=comm)
    Q.assemble()
    Qt = Q.transpose(PETSc.Mat())
    return Q, Qt, np.array(sorted(set(normal_rows)), dtype=np.int64), layout


class _LevelMeshProxy:
    """The level mesh wearing the solver mesh's coordinate symbols, so the
    solver's analytic wall normals (expressions in ``solver.mesh.X``) evaluate
    on the level's nodes through the finest-level helpers unchanged."""

    def __init__(self, level, X):
        self._level = level
        self.X = X

    def __getattr__(self, name):
        return getattr(self._level, name)


def level_wall_rotation(level, solver, field_id, cdm=None, layout=None):
    """The rotated free-slip wall rotation of a coarse level in the level's
    reduced velocity layout: ``(Q, Qt, normal_rows, layout)`` with one
    orthonormal ``dim x dim`` block per velocity node on each of the solver's
    rotated boundaries (the same frame rule as ``rotated_bc.build_rotation``,
    on the level's own nodes and normals) and ``normal_rows`` the rows of the
    rotated normal components, which the level constrains out. ``None`` when
    the solver has no rotated walls.

    Why the coarse levels need it: with Cartesian coarse levels under a
    rotated finest whose normal rows take no coarse correction, a coarse wall
    node's normal Cartesian component is reached only through the fine
    tangential rows, weighted by the sine of the angle between the two
    nodes' normals. Its Galerkin block is then nearly singular (measured
    1e-3 against 2.5 on an annulus at a node near an axis), the inode SOR
    smoother's 2x2 block inversion reports a zero pivot, and the velocity
    solve fails before its first iteration. Rotating the level and removing
    the normal rows gives the coarse space exactly the constrained motion.
    """
    from underworld3.utilities import custom_mg, rotated_bc

    specs = list(getattr(solver, "_rotated_freeslip_bcs", None) or [])
    if not specs:
        return None
    if cdm is None:
        cdm = custom_mg._clone_dm_with_solver_discretisation(solver, level)
    if layout is None:
        layout = custom_mg._level_dof_layout(cdm, field_id)
    sub = custom_mg._field_subdm(cdm, field_id)
    lsec_sub = sub.getLocalSection()
    dim = level.cdim
    manifold = level.dim < level.cdim
    proxy = SimpleNamespace(dm=cdm, mesh=_LevelMeshProxy(level, solver.mesh.X),
                            snes=None)

    node_normals = {}
    for spec in specs:
        name, normal = rotated_bc._boundary_spec(spec)
        if name == rotated_bc.SHEET_TANGENCY:
            nodes = rotated_bc._manifold_velocity_nodes(proxy, normal)
        else:
            nodes = rotated_bc._boundary_velocity_nodes(proxy, name, normal=normal)
        for q, nrm in nodes:
            node_normals.setdefault(q, []).append(nrm)
    if manifold and is_split_level(level):
        # a paired node takes the sheet tangency through its pair block
        for pairs in level._fault_point_pairs.values():
            for q_plus, q_minus in (pairs.items() if isinstance(pairs, dict)
                                    else pairs):
                node_normals.pop(int(q_plus), None)
                node_normals.pop(int(q_minus), None)

    l2g = np.asarray(layout.l2g, dtype=np.int64)
    rstart, rend = layout.rstart, layout.rend
    nloc = rend - rstart
    comm = cdm.getComm()
    N = int(comm.tompi4py().allreduce(nloc))
    normal_rows = []
    # The blocks are built rank-locally (an offset and an SVD per node) before
    # the collective createAIJ: a failure on one rank is raised on every rank
    # (#874)
    from underworld3.utilities.custom_mg import CollectiveBuildError
    from underworld3.utilities.fault_contact import _collective_raise
    problem = None
    loc = None
    try:
        rows = [np.arange(rstart, rend)]
        cols = [np.arange(rstart, rend)]
        vals = [np.ones(nloc)]
        is_block_row = np.zeros(nloc, dtype=bool)
        for q, nrms in node_normals.items():
            off = lsec_sub.getOffset(q)
            g = [int(l2g[off + c]) for c in range(dim)]
            if any(gi < 0 for gi in g):
                # a component pinned by an essential condition on the level:
                # the wall meets an essential wall there; left Cartesian, as
                # the finest's partially constrained nodes are handled
                # separately
                continue
            if not (rstart <= g[0] < rend):
                continue
            M = np.array(nrms, dtype=float)
            _u, sv, Vt = np.linalg.svd(M)
            r = int((sv > 1e-8 * (sv[0] if sv.size else 1.0)).sum())
            is_block_row[np.array(g) - rstart] = True
            for i in range(dim):
                rows.append(np.full(dim, g[i]))
                cols.append(np.array(g))
                vals.append(np.asarray(Vt[i], dtype=float))
            normal_rows.extend(g[:r])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        keep = np.ones(len(rows), dtype=bool)
        keep[:nloc] = ~is_block_row
        loc = sp.csr_matrix((vals[keep], (rows[keep] - rstart, cols[keep])),
                            shape=(nloc, N))
        loc.sum_duplicates()
        loc.sort_indices()
    except Exception as err:   # sanctioned: raised on every rank just below
        problem = (f"fault_mg: the wall rotation failed: "
                   f"{type(err).__name__}: {err}")
    _collective_raise(problem, error=CollectiveBuildError)
    Q = PETSc.Mat().createAIJ(
        size=((nloc, None), (nloc, None)),
        csr=(loc.indptr.astype(PETSc.IntType), loc.indices.astype(PETSc.IntType),
             loc.data), comm=comm)
    Q.assemble()
    Qt = Q.transpose(PETSc.Mat())
    return Q, Qt, np.array(sorted(set(normal_rows)), dtype=np.int64), layout


def level_rotation(level, solver, field_id):
    """The full rotation of a coarse level: its fault pairs (a split level)
    and its rotated walls, composed. The two act on disjoint node blocks (a
    paired node is never a wall node on a volume mesh; on a surface mesh the
    paired nodes are removed from the wall set), so the product is a single
    orthogonal matrix. Returns ``(Q, Qt, normal_rows)`` or ``None`` when the
    level has neither."""
    from underworld3.utilities import custom_mg

    split = is_split_level(level)
    walls = bool(getattr(solver, "_rotated_freeslip_bcs", None))
    if not split and not walls:
        return None
    cdm = custom_mg._clone_dm_with_solver_discretisation(solver, level)
    layout = custom_mg._level_dof_layout(cdm, field_id)
    parts = []
    if split:
        parts.append(level_pair_rotation(level, solver, field_id, cdm=cdm, layout=layout))
    if walls:
        w = level_wall_rotation(level, solver, field_id, cdm=cdm, layout=layout)
        if w is not None:
            parts.append(w)
    if not parts:
        return None
    if len(parts) == 1:
        Q, Qt, nr, _lay = parts[0]
        return Q, Qt, nr
    Q = parts[0][0].matMult(parts[1][0])
    Qt = Q.transpose(PETSc.Mat())
    nr = np.array(sorted(set(parts[0][2].tolist()) | set(parts[1][2].tolist())),
                  dtype=np.int64)
    return Q, Qt, nr


# --------------------------------------------------------------------------- #
#  Static / add-on levels
# --------------------------------------------------------------------------- #
def addon_level_indices(tail):
    """Indices of the ADD-ON levels of a mesh-owned tail — every level that is
    not a static background wrap (``_mg_static``). These are the levels a fault
    is carried through; the background is never cut."""
    return [k for k, m in enumerate(tail) if not getattr(m, "_mg_static", False)]


# A coarse unknown whose transfer column carries less than this fraction of
# the level's largest column (squared 2-norms) is UNREACHED: its Galerkin
# diagonal is that fraction of the fine operator's, and SOR divides by it.
# Exactly-zero columns are the orphans of a split tip; the near-zero ones
# arise under rotation, where a coarse wall node on an axis has its normal
# Cartesian component reached only through fine tangential rows weighted by
# the sine of a vanishing angle (measured 1e-10 on an annulus, NaN at the
# first sweep).
UNREACHED_REL = 1e-8


def _reached_columns(T, rel=None):
    rel = UNREACHED_REL if rel is None else rel
    n2 = np.asarray(_column_norms_sq(T).array)
    big = T.comm.tompi4py().allreduce(float(n2.max()) if n2.size else 0.0, op=MPI.MAX)
    return n2 > rel * big


_SMALL_SUPPORT = 4      # columns with at most this many fine images are checked
_DEPENDENT_REL = 1e-10  # a column within this relative residual of the span is dependent


import scipy.linalg


def _route(m4, dest, *arrays):
    """Send row ``k`` of each array to rank ``dest[k]``; returns the arrays
    each rank received, concatenated (one alltoall)."""
    size = m4.Get_size()
    order = np.argsort(dest, kind="stable")
    bounds = np.searchsorted(dest[order], np.arange(size + 1))
    send = [[a[order[bounds[r]:bounds[r + 1]]] for a in arrays] for r in range(size)]
    got = m4.alltoall(send)
    return [np.concatenate([g[k] for g in got]) for k in range(len(arrays))]


def _dependent_columns(T):
    """Coarse columns of ``T`` that another column makes redundant. Collective;
    returns the same ``(drop, keep, ratio)`` arrays on every rank: global
    column ``drop[i]`` of ``T`` is ``ratio[i]`` times column ``keep[i]``.

    Columns with the same small support (the same fine rows, at most
    ``_SMALL_SUPPORT`` of them) span at most as many dimensions as there are
    rows; when there are more columns than that, or they are otherwise
    dependent, their Galerkin rows are too, and the coarse operator is
    singular: SOR's inode blocks then hit a zero pivot (#1101). It can happen
    whenever a coarse level and the level above it are not nested (a placed,
    cut or add-on level over a base it was not refined from; any pair whose
    transfer is built by locating one level's nodes in the other); a mesh move
    under coarse levels that are not moved with it makes it more likely. Seen:
    two columns on one fine row, and (rotated transfers, which mix a node's
    components) three columns on one fine node's two component rows.

    In each group (columns ordered largest norm first, ties to the lowest
    global column) a pivoted QR keeps the most independent columns, as many as
    the group's rank (a pivot's residual above ``_DEPENDENT_REL`` of its own
    norm), never more than its rows; every other column is dropped and written
    as their combination, ``ratio`` holding each coefficient. On one row the
    largest column is kept. The range of P is
    unchanged, and :func:`_fold_rows` folds each dropped unknown's row of the
    level below into the kept ones with the same coefficients, so the
    composite transfer is unchanged. A group is decided on one rank, so every
    rank applies the same decision.

    This removes the dependent groups with small support; it does not make
    the Galerkin operator nonsingular in general. Dependent columns with
    different or wider supports are not detected and can remain (on a fault
    cut into a moved child: +-1-proportional pairs with 5 to 54 fine rows), and
    the solve tolerates them as it did before the guard.

    Distributed: each entry goes to its column's owner, which finds the small
    columns; each small column's support goes to the owner of its first row,
    which groups them. Only the (rare) decisions are gathered to every rank.
    """
    comm = T.comm
    m4 = comm.tompi4py()
    indptr, indices, data = T.getValuesCSR()
    rstart = T.getOwnershipRange()[0]
    rows = (rstart + np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))).astype(np.int64)
    nz = data != 0.0
    cols, rows, data = indices[nz].astype(np.int64), rows[nz], data[nz]

    # 1. every entry to its column's owner: (column, row, weight)
    col_ranges = np.asarray(T.getOwnershipRangesColumn(), dtype=np.int64)
    dest = np.searchsorted(col_ranges, cols, side="right") - 1
    cols, rows, data = _route(m4, dest, cols, rows, data)
    order = np.lexsort((rows, cols))
    cols, rows, data = cols[order], rows[order], data[order]
    ucol, start, count = np.unique(cols, return_index=True, return_counts=True)
    small = (count >= 1) & (count <= _SMALL_SUPPORT)
    ucol, start, count = ucol[small], start[small], count[small]
    # each small column's support, padded with -1, and its weights (0-padded)
    keys = np.full((ucol.size, _SMALL_SUPPORT), -1, dtype=np.int64)
    weight = np.zeros((ucol.size, _SMALL_SUPPORT))
    for k in range(_SMALL_SUPPORT):
        has = count > k
        keys[has, k] = rows[start[has] + k]
        weight[has, k] = data[start[has] + k]

    # 2. every small column's support to the owner of its first row
    row_ranges = np.asarray(T.getOwnershipRanges(), dtype=np.int64)
    dest = np.searchsorted(row_ranges, keys[:, 0], side="right") - 1
    keys, ucol, count, weight = _route(m4, dest, keys, ucol, count, weight)
    keys = keys.reshape(-1, _SMALL_SUPPORT)
    weight = weight.reshape(-1, _SMALL_SUPPORT)

    drop, keep, ratio = [], [], []
    if keys.size:
        _, group, members = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        group = np.ravel(group)
        for g in np.flatnonzero(members > 1):
            sel = np.flatnonzero(group == g)
            nrows = int(count[sel[0]])
            W = weight[sel, :nrows].T                    # nrows x columns
            norms = np.linalg.norm(W, axis=0)
            order = np.lexsort((ucol[sel], -norms))      # largest first, then lowest column
            if nrows == 1:
                # one row: every column is a multiple of the first
                for k in order[1:]:
                    drop.append(int(ucol[sel[k]]))
                    keep.append(int(ucol[sel[order[0]]]))
                    ratio.append(float(W[0, k] / W[0, order[0]]))
                continue
            # Pivoted QR picks the most independent columns, so a column that
            # is dropped is written in a well-conditioned basis: greedy by
            # norm could keep two nearly parallel columns and write the third
            # with coefficients of 1/(their angle). Rank: the leading pivots
            # whose residual is above _DEPENDENT_REL of their own norm; never
            # more than the rows.
            _q, R, piv = scipy.linalg.qr(W[:, order], mode="economic", pivoting=True)
            rank = 0
            while rank < min(R.shape) and \
                    abs(R[rank, rank]) > _DEPENDENT_REL * norms[order[piv[rank]]]:
                rank += 1
            kept = order[piv[:rank]]
            for k in order[piv[rank:]]:
                coef = np.linalg.lstsq(W[:, kept], W[:, k], rcond=None)[0]
                for kk, c in zip(kept, coef):
                    if c != 0.0:
                        drop.append(int(ucol[sel[k]]))
                        keep.append(int(ucol[sel[kk]]))
                        ratio.append(float(c))
    found = [d for part in m4.allgather(list(zip(drop, keep, ratio))) for d in part]
    if not found:
        return (np.zeros(0, dtype=np.int64),) * 2 + (np.zeros(0),)
    found.sort()
    drop, keep, ratio = zip(*found)
    return (np.asarray(drop, dtype=np.int64), np.asarray(keep, dtype=np.int64),
            np.asarray(ratio))


def _drop_dependent_columns(T, comm, level, repairs=None):
    """Merge the :func:`_dependent_columns` of one level into the columns they
    are combinations of, and warn when it fires. Collective.

    The dropped columns leave ``T``; the level below must fold each dropped
    unknown's row into the kept ones' (:func:`_fold_rows`), so the composite
    coarse functions, and the constants they reproduce through the shared fine
    rows, are unchanged. Returns ``(T, keep_mask, fold)``: ``keep_mask`` over
    ``T``'s owned columns and ``fold`` the ``(drop, keep, ratio)`` arrays in
    ``T``'s global column numbering, both None when nothing is dropped (``T``
    untouched, so a hierarchy that needs no repair is unchanged)."""
    drop, keep, ratio = _dependent_columns(T)
    if not drop.size:
        return T, None, None
    merged = int(np.unique(drop).size)
    if repairs is not None:
        repairs.append((level, merged))
    if comm.getRank() == 0:
        import warnings

        warnings.warn(
            f"custom_mg: coarse level {level} and the level above it are not "
            f"nested, and {merged} coarse unknown(s) on level {level} were "
            f"combinations of others with the same fine images; each was merged "
            f"into them, which keeps the coarse space (#1101). Only coarse "
            f"unknowns with at most {_SMALL_SUPPORT} fine images are checked; "
            f"dependent ones with wider support can remain.",
            stacklevel=3)
    cols = np.arange(*T.getOwnershipRangeColumn())
    keep_mask = ~np.isin(cols, drop)
    T = T.createSubMatrix(_owned_is(np.arange(*T.getOwnershipRange()), comm),
                          _owned_is(cols[keep_mask], comm))
    return T, keep_mask, (drop, keep, ratio)


def _renumber_fold(fold, owned, comm):
    """``fold`` with its indices mapped through ``owned`` (each rank's owned
    original indices, in order: the renumbered column ``g`` is the ``g``-th
    entry of their concatenation over ranks)."""
    if fold is None or owned is None:
        return fold
    full = np.concatenate(comm.tompi4py().allgather(np.asarray(owned, dtype=np.int64)))
    drop, keep, ratio = fold
    return full[drop], full[keep], ratio


def _fold_rows(T, fold, comm):
    """``F T`` with ``F`` the identity plus ``ratio`` at ``(keep, drop)``: each
    dropped unknown's row of ``T`` added, scaled, to its kept twin's. ``fold``
    is in ``T``'s global row numbering. Collective."""
    if fold is None:
        return T
    drop, keep, ratio = fold
    rstart, rend = T.getOwnershipRange()
    F = PETSc.Mat().createAIJ((T.getSizes()[0], T.getSizes()[0]), comm=comm)
    F.setPreallocationNNZ(1 + len(drop))
    F.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    for i in range(rstart, rend):
        F.setValue(i, i, 1.0, addv=PETSc.InsertMode.ADD_VALUES)
    for d, k, r in zip(drop, keep, ratio):
        if rstart <= k < rend:
            F.setValue(int(k), int(d), float(r), addv=PETSc.InsertMode.ADD_VALUES)
    F.assemble()
    out = F.matMult(T)
    F.destroy()
    return out


def record_repairs(solver, repairs, hierarchy=None):
    """Record what one install's #1101 merges did, on the solver.

    Not a preconditioner fallback: the merge is an exact change of basis, and
    the hierarchy requested is the one installed. ``solver.solve_report``
    reports it under ``config["multigrid_hierarchy"]`` (the merged unknowns by
    coarse level for the latest install, and how many installs of this solver
    merged any). An install with nothing to merge clears the per-level counts.
    The warning is printed once per Python session; this is per install.
    ``repairs`` is the ``(level, unknowns)`` list the transfer builders filled,
    the same on every rank."""
    previous = getattr(solver, "_mg_merged_coarse_unknowns", None) or {}
    installs = previous.get("installs_with_merges", 0) + (1 if repairs else 0)
    solver._mg_merged_coarse_unknowns = {
        "levels": {int(level): int(n) for level, n in sorted(repairs)},
        "installs_with_merges": installs}
    # the split-level fault-copy repair's leftovers (#1120): per coarse level,
    # the fault copies still weak after it, the same on every rank. The coarse
    # level of transfer l is level l - 1.
    stats = getattr(hierarchy, "level_parent_rows", None) or []
    solver._mg_unrepaired_fault_copies = {
        int(l) - 1: int(rec["remaining"]) for l, rec in enumerate(stats)
        if rec and rec.get("remaining")}


def restrict_unreached(Ps, comm, repairs=None):
    """The prolongation list with every coarse unknown no fine unknown reaches
    dropped, fine to coarse, each level's rows restricted to the set the level
    above kept. The unrotated twin of :func:`rotated_split_transfers`, for the
    standard (non-rotated) install of a hierarchy with split levels. "Reaches"
    is relative (``UNREACHED_REL``), so a vanishing column counts as none.
    Coarse unknowns left with the same single fine image as another are merged
    into it (#1101, :func:`_drop_dependent_columns`)."""
    nlev = len(Ps) + 1
    kept = [None] * nlev
    fold = [None] * nlev            # level l's merges, in its original numbering
    out = [None] * (nlev - 1)
    for l in range(nlev - 2, -1, -1):
        T = _fold_rows(Ps[l], fold[l + 1], comm)
        if kept[l + 1] is not None:
            T = T.createSubMatrix(
                _owned_is(kept[l + 1], comm),
                _owned_is(np.arange(*T.getOwnershipRangeColumn()), comm))
        reached = _reached_columns(T)
        cols = np.arange(*T.getOwnershipRangeColumn())
        if comm.tompi4py().allreduce(int((~reached).sum())):
            T = T.createSubMatrix(
                _owned_is(np.arange(*T.getOwnershipRange()), comm),
                _owned_is(cols[reached], comm))
            kept[l] = cols[reached]
        T, keep_mask, merged = _drop_dependent_columns(T, comm, l, repairs)
        if keep_mask is not None:
            fold[l] = _renumber_fold(merged, kept[l], comm)
            kept[l] = (kept[l] if kept[l] is not None else cols)[keep_mask]
        out[l] = T
    return out


# --------------------------------------------------------------------------- #
#  Composition for the rotated solve
# --------------------------------------------------------------------------- #
def _owned_is(indices, comm):
    return PETSc.IS().createGeneral(np.asarray(indices, dtype=PETSc.IntType),
                                    comm=comm)


def _column_norms_sq(P):
    """Squared 2-norm of every column of ``P``, in the column layout (a Vec)."""
    v = P.createVecRight()
    v.set(0.0)
    _indptr, indices, data = P.getValuesCSR()
    if indices.size:
        v.setValues(indices.astype(PETSc.IntType), data * data,
                    addv=PETSc.InsertMode.ADD_VALUES)
    v.assemblyBegin()
    v.assemblyEnd()
    return v


def rotated_split_transfers(solver, hierarchy, Ps, Q, normal_rows):
    r"""The rotated prolongation list for a hierarchy with split levels.

    Level by level from the finest down: :math:`\hat P_l = Q_{l+1} P_l Q_l^T`
    with the finest's opening rows zeroed (its size is the operator's) and every
    coarse level restricted to its admissible unknowns — the level's own opening
    rows removed, then the unknowns no fine unknown reaches dropped. Welded levels
    (the background) have no rotation; their columns are still restricted to the
    reached set. Returns the list ``[P_hat_0, ..., P_hat_{n-2}]`` and records the
    kept index sets on the hierarchy (``hierarchy.level_kept``)."""
    from underworld3.utilities import custom_mg

    levels = hierarchy.level_meshes
    nlev = len(levels)
    comm = solver.dm.comm
    vel_is = solver._subdict["velocity"][0]
    vis = np.asarray(vel_is.getIndices())
    Qv = Q.createSubMatrix(vel_is, vel_is)
    rstart = Qv.getOwnershipRange()[0]
    g2blk = {int(g): rstart + k for k, g in enumerate(vis)}
    fine_normal = sorted({g2blk[g] for g in normal_rows if g in g2blk})

    rot = [None] * nlev
    for l in range(nlev - 1):
        rot[l] = level_rotation(levels[l], solver, hierarchy.field_id)

    kept = [None] * nlev              # owned kept global indices per coarse level
    repairs = []                      # the #1101 merges, (level, unknowns)
    fold = [None] * nlev              # merges per coarse level, in its full numbering
    out = [None] * (nlev - 1)
    for l in range(nlev - 2, -1, -1):
        T = Ps[l]
        if l + 1 == nlev - 1:
            T = Qv.matMult(T)
        elif rot[l + 1] is not None:
            T = rot[l + 1][0].matMult(T)
        if rot[l] is not None:
            T = T.matMult(rot[l][1])
        if l + 1 == nlev - 1:
            T.zeroRows(fine_normal, diag=0.0)
            row_is = None
        else:
            # the unknowns merged at level l + 1 (#1101) fold their rows in
            T = _fold_rows(T, fold[l + 1], comm)
            row_is = _owned_is(kept[l + 1], comm)
        # admissible columns at level l: owned, minus the opening rows
        cs, ce = T.getOwnershipRangeColumn()
        adm = np.arange(cs, ce)
        if rot[l] is not None and rot[l][2].size:
            adm = np.setdiff1d(adm, rot[l][2])
        col_is = _owned_is(adm, comm)
        T = T.createSubMatrix(row_is, col_is) if row_is is not None \
            else T.createSubMatrix(_owned_is(np.arange(*T.getOwnershipRange()), comm),
                                   col_is)
        # drop the coarse unknowns no fine unknown reaches
        reached = _reached_columns(T)
        n_drop = int(comm.tompi4py().allreduce(int((~reached).sum())))
        if n_drop:
            adm = adm[reached]
            T = T.createSubMatrix(
                _owned_is(np.arange(*T.getOwnershipRange()), comm),
                _owned_is(np.arange(*T.getOwnershipRangeColumn())[reached], comm))
        # and merge the unknowns that share a single fine image with another (#1101)
        T, keep_mask, merged = _drop_dependent_columns(T, comm, l, repairs)
        if keep_mask is not None:
            fold[l] = _renumber_fold(merged, adm, comm)
            adm = adm[keep_mask]
        kept[l] = adm
        out[l] = T
    Qv.destroy()                    # only the products are kept
    record_repairs(solver, repairs, hierarchy)
    hierarchy.level_kept = kept
    # The restriction renumbers every coarse level, so any FAC patch rows the
    # builder recorded for them (keyed to the unrestricted layouts) no longer
    # apply; the finest's layout is untouched and its patch rows stay.
    rows = getattr(hierarchy, "level_patch_rows", None)
    hierarchy.level_patch_rows = ([None] * (nlev - 1) + [rows[-1]]
                                  if rows is not None else [None] * nlev)
    return out
