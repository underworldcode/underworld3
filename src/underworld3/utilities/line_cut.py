"""Make a line a chain of mesh edges, on a mesh that already exists.

A weak zone whose boundary runs *through* elements cannot be represented by a
linear element: inside such an element the discrete stress is the interpolated
viscosity times the interpolated strain rate, whose cell average differs from the
honest one by

.. math::  -2\\,\\mathrm{Cov}(\\eta, \\dot\\varepsilon)

per cell. That covariance is zero for any element lying wholly inside or wholly
outside the zone and positive only for elements that **straddle** it, so the
artefact is not a resolution problem — refining shrinks the straddling band but
never empties it. The cure is to stop straddling: split each edge the line crosses
**at the crossing point**, so the line becomes a chain of element edges and every
element lies cleanly on one side.

The point of doing this *on top of* an existing mesh, rather than building the
line into the mesh generator, is that the line's position may be a design variable
in an outer optimisation: the base mesh — and the multigrid hierarchy resting on
it — has to stay fixed while the line moves. Nothing here modifies the mesh it is
given; the cut is a new mesh.

Mechanism
---------
No new topology code is needed. The ``uwnvb_bisect`` transform inserts a vertex on
every marked edge, and for a triangle carrying **two** marks it emits the segment
joining the two inserted vertices — which is exactly the cut. A triangle carrying
one mark emits the segment from the inserted vertex to the **opposite** vertex,
which is the cut for a triangle the line enters through an edge and leaves through
a corner. Marking every crossed edge and applying the transform once therefore
produces the whole chain. The transform places each new vertex at the edge
midpoint; moving it to the true crossing is a coordinate write, and the topology
does not care.

Snap or cut
-----------
A crossing landing close to an existing vertex leaves a sliver — in the worst case
measured here, a cell of area 1e-24 and a zero interior angle. So a crossing
within ``snap_frac`` of an edge's end, *measured along that edge*, moves the
vertex onto the line instead of splitting beside it (in the cut mesh; the mesh
passed in is untouched).

The along-edge measure is the one that matters: it is exactly the short side of
the sliver that would otherwise be created, and unlike an absolute distance it
carries no length scale, so the same tolerance works on any mesh. Note this is a
*discrete* switch — as a line sweeps across the mesh the topology changes in
jumps, which anything optimising over the line's position has to live with.
:func:`sliver_report` measures what a given tolerance buys.

Cutting without snapping costs about 60 % more iterations of an algebraic solver
on the slivers it leaves behind, and snapping buys that back — which is where the
0.10 default comes from. A Lawson flip pass
(:func:`~underworld3.utilities.reconnect.flip_to_reduce_max_angle`, which locks
the cut automatically because :data:`CUT_LABEL` is an edge label) helps less, so
raising the snap fraction is the better lever and repair is a second-order
touch-up rather than a requirement. The measurements behind all of that are in
``docs/developer/subsystems/conforming-surfaces-and-fault-zones.md``.

Scope
-----
Two dimensions, and lines that cross the mesh from boundary to boundary. A line
*ending* inside the mesh (a fault tip) leaves a triangle the line enters but does
not leave, which bisects without cutting; that is refused rather than silently
mis-meshed, as are triangles crossed three times.

Parallel
--------
Two rules hold everywhere in this module, and both are load-bearing rather than
defensive.

**Every refusal is global.** A rank-local ``raise`` aborts one rank while its
peers walk on into the next collective and block there, so what should be a clear
error message becomes a hang. Every condition tested here is a property of one
rank's cells, so each is reduced *before* it is tested: either every rank raises
or none does. The happy path is not evidence — a parallel test that never takes an
error path cannot see this class of defect at all, and nine of them have been
found this way so far. np=1 and np=2 both pass every one; np=3 is what exposes
them.

**Every tolerance is built from a GLOBAL length.** The cut is partition
independent because each quantity is a pure function of the coordinates and the
line, so every rank holding a shared edge computes the same crossing — which is
what ``uwnvb_bisect`` needs to keep the child point star-forest conforming. A
rank-local coordinate extent is not that: it varies with the partition (measured
0.58-0.67 against 1.0 in serial), and it raises outright on a rank owning no
vertices. :func:`_global_extent` is the one source of that number.
"""

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw
from underworld3.utilities.edge_split import (_independent_edges, _owned_count,
                                              _sf_logical_or)

_BISECT_LABEL = "uwnvb_bisect_edges"

#: Default name for the label marking the mesh edges along a cut. Callers adding a
#: NAMED surface pass their own name instead, so the label doubles as the boundary
#: label a solver applies conditions on. Downstream passes read whatever it is
#: called: ``relax(pin_bands=...)`` holds it, and the reconnection pass refuses to
#: flip across it (it locks every non-topology EDGE label).
CUT_LABEL = "uw_cut_edges"


def _edge_vertices(dm):
    """(n_edges, 2) local vertex indices of every edge, in cone order."""
    vS, _vE = dm.getDepthStratum(0)
    eS, eE = dm.getDepthStratum(1)
    # (0, 2) on a rank that holds no edge, so the edge arithmetic still applies
    return np.array([dm.getCone(e) for e in range(eS, eE)],
                    dtype=np.int64).reshape(-1, 2) - vS


def _coords(dm):
    return np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dm.getCoordinateDim())


def _global_extent(dm):
    """Longest side of the mesh's bounding box, reduced over every rank.

    COLLECTIVE. Every tolerance in this module is a fraction of this length, and
    the module's central invariant is that the crossings are a pure function of
    the coordinates and the line — so the length has to be the same number on
    every rank. A local ``np.ptp`` is not: it measures this rank's piece of the
    mesh, which spread 0.58-0.67 against 1.0 in serial on a three-way partition,
    and it raises on a rank owning no vertices, which is where the small coarse
    levels of a cut hierarchy end up.

    Reduced as a bounding BOX rather than as each rank's own longest side: the
    maximum of local extents is not the extent of the union.
    """
    cdim = dm.getCoordinateDim()
    X = _coords(dm)
    # Pack as [lo, -hi] so one MIN reduction serves both ends. An empty rank
    # contributes the identity, +inf, and must still take part in the reduce.
    box = (np.concatenate([X.min(axis=0), -X.max(axis=0)]) if len(X)
           else np.full(2 * cdim, np.inf))
    uw.mpi.comm.Allreduce(MPI.IN_PLACE, box, op=MPI.MIN)
    return float((-box[cdim:] - box[:cdim]).max())


class _Chord:
    """A straight segment A -> B of a planar polyline."""

    def __init__(self, A, B):
        self.A, self.B = A, B
        self.d = B - A
        self.dd = float(self.d @ self.d)
        self.nrm = np.array([-self.d[1], self.d[0]])

    def foot(self, X):
        u = np.clip(((X - self.A) @ self.d) / self.dd, 0.0, 1.0)
        return self.A + u[:, None] * self.d

    def distance(self, X):
        return np.linalg.norm(X - self.foot(X), axis=1)

    def side(self, X):
        """Zero on the line, opposite signs either side."""
        return (X - self.A) @ self.nrm

    def within(self, F):
        """Points of the line between A and B, not on its infinite extension:
        a polyline is a chain of finite segments."""
        u = ((F - self.A) @ self.d) / self.dd
        return (u >= 0.0) & (u <= 1.0)


class _GreatCircleArc:
    """The short great-circle arc A -> B about the origin: a segment of a
    polyline on a sphere. A polyline given with three coordinates is read this
    way — the surface meshes this module cuts are spheres centred on the
    origin (``SphericalManifold``). The plane through A, B and the origin plays
    the part of the chord's line; a point is on the arc when it lies in that
    plane between the end points."""

    def __init__(self, A, B):
        self.A, self.B = A, B
        m = np.cross(A, B)
        self.m = m / np.linalg.norm(m)

    def within(self, F):
        return ((np.cross(self.A, F) @ self.m) >= 0.0) & ((np.cross(F, self.B) @ self.m) >= 0.0)

    def foot(self, X):
        # drop the out-of-plane component and keep the point's own radius, so
        # a vertex moved onto the arc stays on its sphere
        Fp = X - np.outer(X @ self.m, self.m)
        radius = np.linalg.norm(X, axis=1) / np.maximum(np.linalg.norm(Fp, axis=1), 1e-300)
        Fp = Fp * radius[:, None]
        inside = self.within(Fp)
        nearer_A = np.linalg.norm(X - self.A, axis=1) <= np.linalg.norm(X - self.B, axis=1)
        end = np.where(nearer_A[:, None], self.A, self.B)
        return np.where(inside[:, None], Fp, end)

    def distance(self, X):
        return np.linalg.norm(X - self.foot(X), axis=1)

    def side(self, X):
        return X @ self.m


def _segments(lines):
    """Every segment of every polyline: chords of a planar polyline, great-circle
    arcs of one given on a sphere (three coordinates)."""
    for pts in lines:
        pts = np.asarray(pts, dtype=float)
        kind = _GreatCircleArc if pts.shape[1] == 3 else _Chord
        for A, B in zip(pts[:-1], pts[1:]):
            if np.any(B != A):
                yield kind(A, B)


def _distance_to_lines(X, lines):
    """Distance from each point to the nearest point of the polylines.

    Measured to the *segments*, not to their infinite extensions, so a line stops
    attracting vertices beyond its own end.
    """
    best = np.full(len(X), np.inf)
    for seg in _segments(lines):
        best = np.minimum(best, seg.distance(X))
    return best


def _project_onto_lines(X, lines):
    """The nearest point of the polylines to each point."""
    best = np.full(len(X), np.inf)
    out = X.copy()
    for seg in _segments(lines):
        foot = seg.foot(X)
        dist = np.linalg.norm(X - foot, axis=1)
        closer = dist < best
        best = np.where(closer, dist, best)
        out[closer] = foot[closer]
    return out


def _crossing_parameters(X, ends, lines, on_line):
    """Parameter along each edge where a line crosses it.

    ``NaN`` where the edge is not crossed. An edge with an endpoint already on a
    line is never counted: the line meets it at that vertex, and splitting it as
    well would put two cut vertices a hair apart.

    Every quantity here is a function of the coordinates and the line alone, so
    every rank holding a shared edge computes the same crossing. That is what
    makes the cut partition-independent, and what ``uwnvb_bisect`` needs to keep
    the child point star-forest conforming.
    """
    P, Q = X[ends[:, 0]], X[ends[:, 1]]
    t = np.full(len(P), np.nan)
    multiply_crossed = np.zeros(len(P), dtype=bool)
    # "Already on a line" is per line: an edge with an endpoint on line A is
    # still crossed by line B, and skipping it left B's chain with a gap where
    # the two lines run within an edge of each other (#494). A vertex on both
    # (a junction) counts for both. Snapped vertices lie exactly on their line.
    tol = 1e-12 * max(float(np.ptp(X, axis=0).max()) if len(X) else 1.0, 1.0)
    for pts in lines:
        on_this = on_line & (_distance_to_lines(X, [pts]) < tol)
        touches = on_this[ends[:, 0]] | on_this[ends[:, 1]]
        for seg in _segments([pts]):
            t, multiply_crossed = _cross_one_segment(seg, P, Q, touches, t,
                                                     multiply_crossed)
    return t, np.flatnonzero(multiply_crossed)


def _cross_one_segment(seg, P, Q, touches, t, multiply_crossed):
    """One segment's crossings of the edges ``P-Q`` (see
    :func:`_crossing_parameters`)."""
    sP, sQ = seg.side(P), seg.side(Q)
    straddles = (sP * sQ < 0.0) & ~touches
    with np.errstate(invalid="ignore", divide="ignore"):
        tk = np.where(straddles, sP / (sP - sQ), np.nan)
    # The crossing must lie between the segment's ends, not merely on the
    # infinite line (or great circle) through them.
    foot = P + np.where(straddles, tk, 0.0)[:, None] * (Q - P)
    hit = straddles & seg.within(foot)
    multiply_crossed = multiply_crossed | (hit & np.isfinite(t))
    t = np.where(hit, tk, t)
    return t, multiply_crossed


def _vertex_h(X, ends):
    """Mean length of the edges meeting each vertex: the local h AT a vertex."""
    L = np.linalg.norm(X[ends[:, 0]] - X[ends[:, 1]], axis=1)
    total = np.zeros(len(X))
    count = np.zeros(len(X))
    for k in (0, 1):
        np.add.at(total, ends[:, k], L)
        np.add.at(count, ends[:, k], 1.0)
    return total / np.maximum(count, 1.0)


_UNPROTECTED_LABELS = {"depth", "celltype", "dim", "Elements", "Cell Sets",
                       "Face Sets", "Vertex Sets", "Edge Sets"}


def _owned_vertices(dm):
    """This rank's owned vertices (not leaves of the point star-forest)."""
    vS, vE = dm.getDepthStratum(0)
    owned = np.ones(vE - vS, dtype=bool)
    if dm.getComm().getSize() == 1:
        return owned                     # serial: the point SF has no graph
    leaves = dm.getPointSF().getGraph()[1]
    if leaves is not None and len(leaves):
        lv = np.asarray(leaves)
        lv = lv[(lv >= vS) & (lv < vE)]
        owned[lv - vS] = False
    return owned


def _internal_label_vertices(dm, exclude):
    """Vertices on a labelled facet inside the domain: a region boundary such
    as a placed band's skin (#595). Snapping one onto a cut moves that
    boundary, silently, so the snap is refused. An interface is a label
    stratum holding facets only; a stratum that also holds cells (a region
    label, gmsh's ``Elements``) marks no interface and is skipped, as are the
    topology and set labels and the cut's own label. Facets on the domain
    boundary are left out (PETSc's boundary marking skips partition-seam
    facets, so this is the same on any partition). COLLECTIVE: the mask is
    OR-reduced over the ranks sharing each vertex."""
    vS, vE = dm.getDepthStratum(0)
    fS, fE = dm.getHeightStratum(1)
    bname = "__line_cut_domain_boundary__"
    dm.createLabel(bname)
    dm.markBoundaryFaces(bname, 1)
    bnd = dm.getLabel(bname)
    mask = np.zeros(vE - vS, dtype=bool)
    cS, cE = dm.getHeightStratum(0)
    names = [dm.getLabelName(i) for i in range(dm.getNumLabels())]
    names = [n for n in names
             if n not in _UNPROTECTED_LABELS and n != exclude and n != bname]

    def strata(name):
        lab = dm.getLabel(name)
        values = lab.getValueIS()
        for v in (values.getIndices() if values.getSize() else []):
            pts = lab.getStratumIS(int(v))
            yield (np.asarray(pts.getIndices()) if pts is not None and pts.getSize()
                   else np.zeros(0, dtype=np.int64))

    # A label that holds cells on ANY rank is a region, not an interface; the
    # verdict is agreed over the ranks so every rank protects the same set.
    region = {n for n in names
              if any(((pts >= cS) & (pts < cE)).any() for pts in strata(n))}
    region = set().union(*uw.mpi.comm.allgather(region))
    for name in names:
        if name in region:
            continue
        for pts in strata(name):
            for p in pts:
                p = int(p)
                if not fS <= p < fE or bnd.getValue(p) == 1:
                    continue
                for q in dm.getTransitiveClosure(p)[0]:
                    if vS <= q < vE:
                        mask[q - vS] = True
    dm.removeLabel(bname)
    pStart, pEnd = dm.getChart()
    flag = np.zeros(pEnd - pStart, dtype=np.int32)
    flag[np.flatnonzero(mask) + vS - pStart] = 1
    _sf_logical_or(dm, flag)
    return flag[np.arange(vE - vS) + vS - pStart] == 1


def _resolve_snapping(dm, X, ends, lines, snap_frac, scale, snap_quality=0.5,
                      snap_dist=0.0, protected=None):
    """Which vertices to move onto the line, and where the crossings then land.

    A crossing at parameter ``t`` on an edge sits ``t`` of the way along it, so
    ``t < snap_frac`` means the split would carve off a sliver whose short side is
    that fraction of an edge. In that case the edge's endpoint is moved onto the
    line instead and the edge is left whole.

    Snapping a vertex changes the crossings on every edge that touches it, which
    can bring a further crossing close to a vertex, so this repeats until the set
    settles. It settles quickly — each round only ever adds vertices, and the mesh
    is finite — but the loop is capped rather than trusted.

    The VETO is what lets ``snap_frac`` be large. Without it the tolerance does
    two jobs at once: it decides which crossings are near enough to snap, and — by
    having no say in the matter afterwards — how much damage is acceptable. A cell
    thinner than the tolerance band has every corner pulled onto the line from
    both sides and is flattened; measured on a graded mesh, every collapsed cell
    at ``snap_frac=0.4`` had all three corners snapped, and the cut was refused
    outright. So a proposed move that would drive an incident cell's quality below
    ``snap_quality`` is rejected, and that crossing falls back to being split —
    the path that already works. The tolerance then chooses, and the guard vetoes.

    An offending cell vetoes ALL of its moving corners at once rather than
    searching for the cheapest one to give up. Over-vetoing costs splits, which is
    the conservative direction, and it makes the outcome independent of the order
    cells are visited — which a partition would otherwise change.

    The chosen set is reconciled over the point star-forest EVERY round. The
    decision "this crossing is too close to that end" is read off one edge, and a
    rank holding only one side of a shared vertex can decide differently from its
    neighbour. The vertex then moves on one rank and not the other, the two ranks
    disagree about which edges are crossed, and the caller's split loop never
    empties its crossing set — measured, at np=3, as a cut that converged at
    snap_frac=0 and never converged at snap_frac=0.1.

    The veto is reconciled the same way and for a sharper reason: a vertex's
    incident cells are spread across the ranks that share it, so a rank can hold
    the ruined cell that another rank cannot see. Vetoes are OR-reduced, so one
    rank objecting stops the move everywhere.
    """
    cell_verts = _cell_vertices(dm)
    # The floor a cell must not drop below: the absolute one, or its own current
    # quality if it already sits under that. "Never below the floor, and never
    # worse if already below it" — which, unlike a floor expressed as a FRACTION
    # of the current quality, does not compound when this routine is applied
    # repeatedly. Measured: a relative 0.5 over six refine-and-snap rounds
    # licenses 0.5**6 of the original, and the worst angle duly fell 15.4 -> 2.3
    # degrees while every individual round looked well behaved.
    # The winding convention, voted over every rank once (#874).
    flip = _global_flip(X[np.asarray(cell_verts, dtype=np.int64).reshape(-1, 3)],
                        dm.getComm())
    floor = (None if snap_quality is None else
             np.minimum(snap_quality, np.abs(_cell_quality(X, cell_verts, flip))))
    # Vertices ALREADY on the line — a tip or junction placed by
    # `pull_vertex_onto` — do not move, so they cannot ruin anything and must
    # never be vetoed. Vetoing one would unplace the very point that makes a
    # terminating chain legal.
    fixed = _distance_to_lines(X, lines) < 1e-12 * scale
    vetoed = np.zeros(len(X), dtype=bool)
    # A vertex on a labelled internal boundary (a band's skin) never moves: its
    # crossings are split instead (#595). `refused` records the ones snapping
    # wanted, for the caller's warning.
    if protected is not None:
        vetoed |= protected & ~fixed
    refused = np.zeros(len(X), dtype=bool)
    # Distance from each vertex to the line, in units of the local h. The
    # along-edge criterion cannot see this: a vertex can sit a fraction of an
    # element from the line while every edge meeting it is crossed near its
    # MIDPOINT, so no crossing is ever "close to an end" and nothing proposes it.
    # The cut then runs past it and leaves a cell with one edge on the surface
    # and its apex a fraction of h away. Measured: every cell below 15 degrees
    # had exactly that shape — two corners on the cut, elongated along it, apex
    # 0.45 W off — and no value of snap_frac touched a single one of them.
    reach = snap_dist * _vertex_h(X, ends) if snap_dist > 0.0 else None
    # Seed with the vertices that are ALREADY on the surface, not just the ones
    # snapping will move. A junction or a tip placed on a vertex lies exactly on
    # the line, so the edges radiating from it show `s == 0` and register no
    # strict sign change — nothing proposes them for snapping, and they would be
    # invisible here. The validation then reads such a cell as "entered but not
    # left" and refuses a perfectly legal branch: measured on a three-way (Y)
    # junction, which this makes work.
    on_line = fixed.copy()
    vS, _vE = dm.getDepthStratum(0)
    pStart, pEnd = dm.getChart()

    def reconcile(mask):
        """OR the mask over every rank sharing each vertex."""
        flag = np.zeros(pEnd - pStart, dtype=np.int32)
        flag[np.flatnonzero(mask) + vS - pStart] = 1
        _sf_logical_or(dm, flag)
        return flag[np.arange(len(X)) + vS - pStart] == 1

    # Rounds are spent on vetoes as well as on proposals now, and a veto can
    # re-open a crossing that had settled, so the cap is larger than the ten a
    # pure proposal loop needed.
    for _ in range(30):
        X_snapped = X.copy()
        if on_line.any():
            X_snapped[on_line] = _project_onto_lines(X[on_line], lines)

        t, multiply_crossed = _crossing_parameters(X_snapped, ends, lines, on_line)
        near = np.isfinite(t) & ((t < snap_frac) | (t > 1.0 - snap_frac))

        # The end the crossing is nearest is the one that would form the sliver.
        rows = np.flatnonzero(near)
        pick = ends[rows, np.where(t[rows] < 0.5, 0, 1)]
        proposed = on_line.copy()
        proposed[pick[~vetoed[pick]]] = True
        if protected is not None:
            refused[pick[protected[pick] & ~fixed[pick]]] = True
        if reach is not None:
            close_any = _distance_to_lines(X, lines) < reach
            if protected is not None:
                refused |= close_any & protected & ~fixed
            proposed |= close_any & ~vetoed

        # COLLECTIVE, so every rank must reach it — including one that proposes
        # nothing. An early `if not near.any(): return` here deadlocked at np=3:
        # the rank owning no part of the line walked out while its peers waited
        # in the reduce.
        proposed = reconcile(proposed) & ~vetoed

        # Would the proposal ruin a cell? Test it on the fully moved coordinates
        # rather than one vertex at a time: it is the cell with several corners
        # coming in from both sides that collapses, and no single move of that set
        # looks bad on its own.
        X_try = X.copy()
        if proposed.any():
            X_try[proposed] = _project_onto_lines(X[proposed], lines)
        fresh = np.zeros(len(X), dtype=bool)
        quality = _cell_quality(X_try, cell_verts, flip)
        ruined = (np.zeros(len(cell_verts), dtype=bool) if floor is None
                  else (quality <= 0.0) | (quality < floor))
        if ruined.any():
            corners = np.unique(cell_verts[ruined].ravel())
            fresh[corners[proposed[corners] & ~fixed[corners]]] = True
        # Reduced whether or not this rank found anything: a rank seeing no
        # ruined cell still has to reach the exchange, and a vertex whose bad
        # cell lives on a neighbour must be vetoed here too.
        fresh = reconcile(fresh)
        if uw.mpi.comm.allreduce(int(fresh.any()), op=MPI.MAX):
            vetoed |= fresh
            continue

        # Settled is a GLOBAL property: one rank still moving means another round
        # for everyone, or the reconcile above goes unmatched.
        settled = uw.mpi.comm.allreduce(
            int(np.array_equal(proposed, on_line)), op=MPI.MIN)
        if settled:
            if protected is not None:
                _resolve_snapping.refused = int(uw.mpi.comm.allreduce(
                    int((refused & _owned_vertices(dm)).sum())))
            return on_line, X_snapped, t, multiply_crossed
        on_line = proposed

    raise RuntimeError(
        "snapping did not settle in 30 rounds; snap_frac is large enough that "
        "moving one vertex keeps dragging the next crossing into tolerance.")


def _cell_vertices(dm):
    """(n_cells, 3) local vertex indices of every triangle."""
    vS, vE = dm.getDepthStratum(0)
    cS, cE = dm.getHeightStratum(0)
    return np.array([[int(p) - vS for p in dm.getTransitiveClosure(c)[0]
                      if vS <= p < vE] for c in range(cS, cE)],
                    dtype=np.int64).reshape(cE - cS, 3)


def _minimal_face_vertices(X, cell_verts, point):
    """Vertices of the smallest mesh face whose closure contains ``point``.

    A point sits in the relative interior of exactly one face: a triangle, an
    edge, or a vertex. This returns that face's vertices — the three corners
    of the cell holding it, the two ends of the edge it lies on, or the single
    vertex it coincides with. Empty when the point lies outside the mesh.

    The face is read off the BARYCENTRIC coordinates of the containing cell: a
    coordinate is zero exactly when the point lies on the opposite edge, so
    keeping the corners with a nonzero coordinate drops the corners the point
    is not "on". Doing it this way means one cell answers the question. Taking
    the union of the corners of every containing cell does NOT: a point on an
    edge lies in two cells, and the union then offers each cell's opposite
    apex, which belongs to one of them and not the other. Moving such an apex
    leaves the other cell without a corner on the point, which is the defect
    this whole path exists to avoid (issue #542).

    The coordinates are scale-free, so one relative tolerance serves cells of
    any size — which embedded meshes need, their cell sizes differing by an
    order of magnitude either side of a zone skin.
    """
    A = X[cell_verts[:, 0]]
    B = X[cell_verts[:, 1]]
    C = X[cell_verts[:, 2]]
    point = np.asarray(point, dtype=float)
    tol = 1e-9
    if X.shape[1] == 2:
        v0, v1, v2 = C - A, B - A, point[:2] - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        alive = np.abs(den) > 0.0
        den = np.where(alive, den, 1.0)
        lc = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        lb = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        la = 1.0 - lb - lc
        inside = np.flatnonzero(alive & (la >= -tol) & (lb >= -tol) & (lc >= -tol))
    else:
        # a surface cell in three dimensions: barycentric coordinates of the
        # point's projection onto the cell's plane, the point no further from
        # that plane than the cell's own size
        e1, e2, v = B - A, C - A, point - A
        g11, g12, g22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        r1, r2 = (v * e1).sum(1), (v * e2).sum(1)
        den = g11 * g22 - g12 * g12
        alive = den > 0.0
        den = np.where(alive, den, 1.0)
        lb = (r1 * g22 - r2 * g12) / den
        lc = (r2 * g11 - r1 * g12) / den
        la = 1.0 - lb - lc
        n = np.cross(e1, e2)
        area2 = np.maximum(np.linalg.norm(n, axis=1), 1e-300)
        height = np.abs((v * n).sum(1)) / area2
        near = height < 0.5 * np.sqrt(area2)
        inside = np.flatnonzero(alive & near & (la >= -tol) & (lb >= -tol) & (lc >= -tol))
    if not len(inside):
        return np.empty(0, dtype=np.int64)
    # One containing cell settles it; the first keeps the answer independent
    # of how the cells happen to be ordered, since every containing cell names
    # the same face.
    c = int(inside[0])
    on = np.array([la[c] > tol, lb[c] > tol, lc[c] > tol])
    return cell_verts[c][on]


def _face_is_on_the_domain_boundary(dm, face, on_wall, shared):
    """Whether a mesh face, given by its vertices, lies on the domain boundary.

    A vertex is on the boundary when ``on_wall`` says so. An edge is on it
    when it has one cell and is not ``shared``: an edge of a partition seam
    also has one cell locally, and an interior edge can join two boundary
    vertices across a corner of the domain. A cell never is.
    """
    if len(face) == 1:
        return bool(on_wall[face[0]])
    if len(face) != 2 or not on_wall[face].all():
        return False
    vS, _vE = dm.getDepthStratum(0)
    pStart, _pEnd = dm.getChart()
    edge = int(dm.getJoin([int(v) + vS for v in face])[0])
    return len(dm.getSupport(edge)) == 1 and not shared[edge - pStart]


def _cell_quality(X, cell_verts, flip=None):
    """Scale-free triangle quality: 1 equilateral, 0 degenerate, <0 inverted.

    ``4 sqrt(3) A / sum(l^2)``, signed through the area. The sign matters: an
    inverted cell reports a negative number instead of a small positive one, and
    a *flattened* cell reports ~0 either way. Testing area > 0 does neither — a
    cell snapping flat onto the line lands at area 1e-19 of random sign, which
    passes an inversion test about half the time. Measured: guarding on inversion
    alone still left a zero interior angle.
    """
    P = X[cell_verts]
    e = np.stack([P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0]],
                 axis=1)
    twice_area = _signed_twice_areas(P, flip)
    return 2.0 * np.sqrt(3.0) * twice_area / np.maximum(
        (e ** 2).sum(axis=(1, 2)), np.finfo(float).tiny)


def _flatness(X, cell_verts):
    """Each cell's area over its longest edge squared, unsigned: the measure
    the cut refuses a flat cell by (``_DEGENERATE_AREA_FRACTION``)."""
    P = X[cell_verts]
    longest = np.max(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
    return 0.5 * np.abs(_signed_twice_areas(P)) / np.maximum(longest * longest, 1e-300)


def _outward_signed(P):
    """On a surface mesh in three dimensions: each cell's normal against the
    outward direction (the centroid's, the surface being a sphere about the
    origin), before any orientation convention is applied."""
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    c = P.sum(axis=1)
    return (n * c).sum(axis=1) / np.maximum(np.linalg.norm(c, axis=1), 1e-300)


def _global_flip(P, comm):
    """The winding convention, voted over EVERY rank of ``comm`` (the mesh's
    communicator; ``P`` is this rank's cells): True when most cells are wound
    against the positive sense (inward on a surface mesh, clockwise in the
    plane). A count, not a distance: each cell votes with the sign of its
    own area. A tie or no cells at all gives no flip. Every rank gets the
    same answer, so a rank whose own cells are mostly wound against the
    majority still reads them as inverted, and a mesh wound clockwise
    throughout reads none as inverted (#874). COLLECTIVE on ``comm``: only on
    the collective paths (the snapping loop, the inversion count after a cut,
    pull_vertex_onto)."""
    if not len(P):
        signed = np.zeros(0)
    elif P.shape[2] == 2:
        signed = _planar_signed(P)
    else:
        signed = _outward_signed(P)
    neg, total = comm.tompi4py().allreduce(
        np.array([int((signed < 0.0).sum()), len(signed)]), op=MPI.SUM)
    return bool(neg > 0.5 * total)


def _planar_signed(P):
    """Twice each planar triangle's signed area (positive anticlockwise)."""
    return ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
            - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0]))


def _signed_twice_areas(P, flip=None):
    """Twice the signed area of each triangle ``P[:, 0:3]``: the planar cross
    product in two dimensions; on a surface mesh in three, the cell normal
    against the outward direction. A mesh is wound one way throughout, so the
    convention is read off the majority and an inverted cell is one against
    it: the global majority when ``flip`` is given (:func:`_global_flip`, on
    a collective path), else this array's own (a rank-local caller). In the
    plane a rank-local caller keeps the planar sign as it is."""
    if P.shape[2] == 2:
        signed = _planar_signed(P)
        return -signed if flip else signed
    signed = _outward_signed(P)
    if flip is None:
        flip = (signed < 0.0).sum() > 0.5 * len(signed)
    return -signed if flip else signed


def _cell_edge_counts(dm, crossed_edges, on_line_vertices):
    """Per cell: how many of its edges are crossed, how many corners are on a line."""
    cS, cE = dm.getHeightStratum(0)
    vS, vE = dm.getDepthStratum(0)
    pEnd = dm.getChart()[1]

    is_crossed = np.zeros(pEnd, dtype=bool)
    is_crossed[crossed_edges] = True
    is_on = np.zeros(pEnd, dtype=bool)
    is_on[np.flatnonzero(on_line_vertices) + vS] = True

    n_cross = np.zeros(cE - cS, dtype=np.int64)
    n_corner = np.zeros(cE - cS, dtype=np.int64)
    for c in range(cS, cE):
        edges = np.asarray(dm.getCone(c), dtype=np.int64)
        n_cross[c - cS] = is_crossed[edges].sum()
        verts = np.array([int(p) for p in dm.getTransitiveClosure(c)[0]
                          if vS <= p < vE], dtype=np.int64)
        n_corner[c - cS] = is_on[verts].sum()
    return n_cross, n_corner


def _child_vertex_of(child, positions, scale):
    """Child vertices nearest the given positions, and how many did not match.

    Parent vertices keep their coordinates through the transform and inserted
    vertices land on their parent edge's midpoint, so position identifies both.
    petsc4py does not expose ``DMPlexTransformGetTargetPoint``, so this is the
    available route, and matching on geometry keeps it independent of the
    transform's internal point numbering.

    The mismatch COUNT is returned rather than raised on. Raising here would be
    rank-local, and it would sit inside the caller's rank-local "did this rank
    split anything?" guard as well — two ways for one rank to leave while its
    peers wait in the next reduce. The caller reduces the count and raises for
    everyone. A rank with nothing to look up returns empty and zero, which is a
    result, not a special case.
    """
    if not len(positions):
        return np.empty(0, dtype=np.int64), 0

    Xc = _coords(child)
    vS, vE = child.getDepthStratum(0)
    tree = uw.kdtree.KDTree(np.ascontiguousarray(Xc[: vE - vS]))
    idx, dist_sqr, found = tree.find_closest_point(np.ascontiguousarray(positions))

    bad = (~np.asarray(found).ravel()
           | (np.asarray(dist_sqr).ravel() > (1e-9 * scale) ** 2))
    return np.asarray(idx, dtype=np.int64).ravel(), int(bad.sum())


def _set_coordinates(dm, indices, values):
    """Move a set of vertices. The coordinate vector is written whole."""
    vec = dm.getCoordinatesLocal()
    arr = np.asarray(vec.array).reshape(-1, dm.getCoordinateDim()).copy()
    arr[indices] = values
    new = vec.duplicate()
    new.array[:] = arr.reshape(-1)
    dm.setCoordinatesLocal(new)


# An edge between two points of a line is the line's when its chord is at least
# this fraction of the line's length between them. A chord across one kink of
# turn theta keeps cos(theta / 2) of the arc when the kink is midway between its
# ends, so 0.5 admits a kink of up to 120 degrees there and less when it sits
# nearer one end (a 110-degree kink off-centre is refused); a hairpin, or two
# stretches of the line that pass close to each other, give a short chord over a
# long arc and are refused.
_CHORD_TO_ARC = 0.5


def _segment_length_to(seg, F):
    """Length along ``seg`` from its start to the points ``F`` on it: along the
    chord of a planar segment, along the great circle of a spherical one."""
    if isinstance(seg, _GreatCircleArc):
        r = np.linalg.norm(seg.A)
        return r * np.arctan2(np.linalg.norm(np.cross(seg.A, F), axis=1), F @ seg.A)
    return np.linalg.norm(F - seg.A, axis=1)


def _line_parameters(X, line):
    """Distance of each point to the polyline (as the cut measures it: chords in
    the plane, great-circle arcs on a sphere), and its arc-length parameter there."""
    best = np.full(len(X), np.inf)
    t = np.full(len(X), np.nan)
    start = 0.0
    for seg in _segments([line]):
        F = seg.foot(X)
        d = np.linalg.norm(X - F, axis=1)
        closer = d < best
        best = np.where(closer, d, best)
        t = np.where(closer, start + _segment_length_to(seg, F), t)
        start += float(_segment_length_to(seg, seg.B[None, :])[0])
    return best, t


def _label_cut_edges(dm, lines, tol, name, value):
    """Mark the edges lying along the cut; return the edge points marked.

    An edge is on the cut when, for some line, both its endpoints lie on that
    line, they are CONSECUTIVE along it (no other vertex on the line lies
    between their arc-length parameters), and the edge's chord is at least
    ``_CHORD_TO_ARC`` of the line's length between them. The chord rule is what
    keeps out an edge that is not part of the line: two vertices of a hairpin, or
    of two stretches that pass close to each other, are near in space and far
    along the line. A first rule asked for the edge's MIDPOINT on the line, which
    also dropped the cut's edge across a kink inside a cell (a sample of the
    trace with no vertex on it), so a curved surface came back partial or empty.

    The points are returned rather than counted here because a shared edge is held
    by every rank on the seam: counting locally and summing would report it once
    per sharer. The caller counts the OWNED ones. Consecutiveness is judged among
    the vertices this rank holds; a vertex between two ends along the line lies
    in a cell the line passes through between them, which the edge's rank holds.
    """
    X = _coords(dm)
    eS, _eE = dm.getDepthStratum(1)
    ends = _edge_vertices(dm)
    keep = np.zeros(len(ends), dtype=bool)
    for line in lines:
        d, t = _line_parameters(X, line)
        on = d < tol
        both = on[ends[:, 0]] & on[ends[:, 1]] & ~keep
        if not both.any():
            continue
        cand = np.flatnonzero(both)
        ta, tb = t[ends[cand, 0]], t[ends[cand, 1]]
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        arc = hi - lo
        chord = np.linalg.norm(X[ends[cand, 0]] - X[ends[cand, 1]], axis=1)
        ts = np.sort(t[on])
        between = (np.searchsorted(ts, hi - tol, side="left")
                   - np.searchsorted(ts, lo + tol, side="right"))
        ok = (between <= 0) & (chord >= _CHORD_TO_ARC * arc - tol)
        keep[cand[ok]] = True

    if not dm.hasLabel(name):
        dm.createLabel(name)
    label = dm.getLabel(name)
    label.setDefaultValue(0)
    marked = np.flatnonzero(keep) + eS
    for e in marked:
        label.setValue(int(e), int(value))
    return marked


def cell_areas(dm, global_vote=False):
    """Signed area of every triangle. Negative means the cell is inverted.

    A cell's cone holds its edges together with an orientation saying which way
    the cell traverses each; taking the first vertex of every edge regardless
    returns a ring that is not the cell, and reports zero area for perfectly good
    cells — so an inversion check built that way always passes.
    """
    X = _coords(dm)
    vS, _vE = dm.getDepthStratum(0)
    cS, cE = dm.getHeightStratum(0)
    rings = []
    for c in range(cS, cE):
        ring = []
        for e, o in zip(dm.getCone(c), dm.getConeOrientation(c)):
            a, b = (int(v) - vS for v in dm.getCone(e))
            ring.append(a if o >= 0 else b)
        rings.append(ring[:3])
    P = X[np.asarray(rings, dtype=np.int64)] if rings else np.empty((0, 3, X.shape[1]))
    # global_vote is for a caller every rank reaches (it is collective): the
    # inversion count after a cut. Rank-local callers keep their own vote.
    return 0.5 * _signed_twice_areas(P, _global_flip(P, dm.getComm()) if global_vote else None)


# A cut cell is FLAT when its area is below this fraction of its own longest
# edge squared (0.433 for an equilateral cell). It is a flatness guard, not a
# quality guard: a flat cell gives the finite-element map a zero Jacobian, and
# the inverted-cell check above misses it. Measured over every mesh add_fault
# returned in a search (about 1060 meshes, three pull rules), the flat
# ones sit below 1e-14 (round-off) and the sound ones at 5.7e-5 and above
# (development's worst; nearly all at 1e-2 and above), with nothing between. The
# threshold is the log-middle of that gap. Being relative to the cell's own
# size, it reads alike on a graded mesh. A poor but not flat cell (development
# returns one at 5.7e-5) passes; a quality limit would be a separate decision.
_DEGENERATE_AREA_FRACTION = 1.0e-9


def _refuse_degenerate_cells(dm, areas, lines):
    """Raise on every rank when the cut leaves a flat cell, naming the worst
    cell and the turn of the trace nearest it. COLLECTIVE."""
    from underworld3.utilities._plex_topology import closure_points

    X = _coords(dm)
    vS, _vE = dm.getDepthStratum(0)
    cS, cE = dm.getHeightStratum(0)
    worst = (np.inf, np.inf, *([np.inf] * X.shape[1]))
    n_bad = 0
    if cE > cS:
        cv = (np.asarray(closure_points(dm, np.arange(cS, cE), 0)) - vS).reshape(cE - cS, -1)
        P = X[cv]                                            # (n, 3, cdim)
        longest = np.max(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
        ratio = np.abs(np.asarray(areas, dtype=float)) / np.maximum(longest * longest, 1e-300)
        bad = np.flatnonzero(ratio < _DEGENERATE_AREA_FRACTION)
        n_bad = int(bad.size)
        if n_bad:
            k = int(bad[np.argmin(ratio[bad])])
            worst = (float(ratio[k]), float(longest[k]), *P[k].mean(axis=0))
    n_bad = uw.mpi.comm.allreduce(n_bad, op=MPI.SUM)
    if not n_bad:
        return
    ratio, size, *where = uw.mpi.comm.allreduce(worst, op=MPI.MIN)
    where = np.array(where)
    # the trace's nearest sample, and its sharpest turn within three of the
    # worst cell's longest edge (the same on every rank: lines are replicated)
    near_d, near_p, sharp = np.inf, None, (0.0, None)
    for line in lines:
        L = np.asarray(line, dtype=float)
        for i in range(len(L)):
            d = float(np.linalg.norm(L[i] - where))
            if d < near_d:
                near_d, near_p = d, L[i]
            if 0 < i < len(L) - 1 and d <= 3.0 * size:
                a, b = L[i] - L[i - 1], L[i + 1] - L[i]
                cos = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
                turn = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
                if turn > sharp[0]:
                    sharp = (turn, L[i])
    fmt = lambda q: tuple(round(float(x), 6) for x in q)
    turn_text = (f"; the trace turns {sharp[0]:.0f} degrees at {fmt(sharp[1])}, "
                 f"within three cells of it" if sharp[1] is not None and sharp[0] > 10.0
                 else "; the trace runs straight there")
    raise RuntimeError(
        f"the cut leaves {n_bad} flat cell(s) (area below "
        f"{_DEGENERATE_AREA_FRACTION:g} of the cell's longest edge squared), the "
        f"worst at {fmt(where)}, beside the trace's sample at {fmt(near_p)}"
        f"{turn_text}. A sharp turn needs a mesh vertex of its own, and so do the "
        f"samples just beside it (add_fault puts one on each sample it pulls); "
        f"reduce the turn's angle, or resample the trace near it about a cell apart.")


def min_angles(dm):
    """Smallest interior angle of every triangle, in degrees.

    Area alone does not identify a sliver — a small cell near a refined feature is
    not one. A collapsing angle is what costs the solver.
    """
    X = _coords(dm)
    vS, vE = dm.getDepthStratum(0)
    cS, cE = dm.getHeightStratum(0)
    out = np.empty(cE - cS)
    for c in range(cS, cE):
        v = np.array([int(p) - vS for p in dm.getTransitiveClosure(c)[0]
                      if vS <= p < vE])
        P = X[v]
        e = np.array([P[2] - P[1], P[0] - P[2], P[1] - P[0]])
        L = np.linalg.norm(e, axis=1)
        cosines = [(L[1] ** 2 + L[2] ** 2 - L[0] ** 2) / (2 * L[1] * L[2]),
                   (L[2] ** 2 + L[0] ** 2 - L[1] ** 2) / (2 * L[2] * L[0]),
                   (L[0] ** 2 + L[1] ** 2 - L[2] ** 2) / (2 * L[0] * L[1])]
        out[c - cS] = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0))).min()
    return out


def cut_along_lines(dm, lines, snap_frac=0.10, label=CUT_LABEL, label_value=1,
                    snap_quality=0.15, snap_dist=0.0):
    """Split every edge the given lines cross, at the crossing point.

    Parameters
    ----------
    dm : PETSc.DMPlex
        A 2-D simplex mesh. **Not modified** — the cut is returned as a new mesh,
        so a line can be moved and re-cut against the same fixed base.
    lines : sequence of array_like
        One or more polylines, each an ``(N, 2)`` array of points. They must not
        intersect one another or themselves, and each must cross the mesh from
        boundary to boundary.
    snap_frac : float
        A crossing landing within this fraction of an edge's length from either
        end moves that end onto the line instead of splitting the edge. This is
        what keeps slivers out; ``0.0`` disables it and will produce degenerate
        cells wherever a line passes near a vertex. The default is the smallest
        value measured to bring an algebraic solver back within about 15 % of the
        uncut mesh's cost (see the table above). The cut stays exactly on the
        line either way — a snapped vertex is moved *onto* the line, not the line
        onto the vertex — so what a larger value costs is displacement of the
        surrounding mesh, not accuracy of the interface. See :func:`sliver_report`.
    snap_quality : float
        Floor on triangle quality (``4 sqrt(3) A / sum(l^2)``: 1 equilateral, 0
        degenerate). A snap is refused if it would drive any cell touching it
        below this — or below that cell's present quality, if it is already worse
        — and the crossing is split instead. Roughly, 0.75 is a 30 degree worst
        angle, 0.43 is 15 degrees and 0.15 is 5 degrees.

        This is what makes a large ``snap_frac`` safe: without it, a cell thinner
        than the tolerance band has every corner pulled onto the line and is
        flattened. ``0.0`` leaves only the inversion veto, which is measurably
        *not* enough: a flattened cell lands at quality ~1e-16 of either sign, so
        half of them survive an inversion test, the worst interior angle still
        reaches zero, and — worse than the refusal it replaces — the returned mesh
        looks fine while the cut chain has silently broken. ``None`` removes the
        guard altogether, restoring the behaviour from before it existed — where
        a tolerance this large refuses the cut outright, which is the refusal
        the guard was written to avoid.

        Keep it LOW. The guard protects the SNAPPED mesh, which is not the mesh
        that comes back: every snap it vetoes becomes a split, and the splits are
        what make the cut's slivers. Measured on one graded cut, raising the floor
        from 0.15 to 0.55 held the snapped mesh's worst angle up (15.6 -> 24.5
        degrees) while driving the CUT's down (10.9 -> 0.16) and the split count
        up (139 -> 359). This is a backstop against flattening, not a quality
        target.
    snap_dist : float
        Also snap any vertex lying within this multiple of its own local h of the
        line, whatever the crossings on its edges look like. ``snap_frac`` is
        measured ALONG an edge and is blind to a vertex that sits close to the
        line while every edge meeting it is crossed near its midpoint — which is
        the configuration that produces the cut's worst cells, and which no value
        of ``snap_frac`` reaches. The quality guard applies to these proposals
        too, so a vertex whose move would flatten a cell is split around instead.
    label, label_value : str, int
        Name and stratum value of the label put on the cut edges. Naming it after
        the surface lets a solver apply a boundary condition there directly; the
        default is a generic name for callers that only want the geometry.

    Returns
    -------
    cut : PETSc.DMPlex
        A new mesh in which every segment of every line between consecutive
        crossings is an edge. Those edges carry ``label`` with value
        ``label_value``.
    info : dict
        ``n_split`` edges split, ``n_on_surface`` vertices lying on a line,
        ``n_cut_edges`` edges labelled, ``min_area`` and ``min_angle`` of the
        result. Every entry is GLOBAL, and counts are over owned points, so the
        numbers are the same at any communicator size.

        ``n_on_surface`` counts vertices moved onto a line by snapping AND
        vertices that were already on one — a tip or a junction placed on a
        vertex, which is how those are represented. Both are cut vertices; the
        distinction does not survive into the result.

    Raises
    ------
    ValueError
        If a line ends inside the mesh, if a triangle is crossed three times, or
        if an edge is crossed more than once. Each is a case this routine cannot
        cut correctly, and each would otherwise give a mesh that looks plausible
        and still leaks stress.
    RuntimeError
        If snapping inverts a cell or fails to settle, which means ``snap_frac``
        is too large for this mesh.

    Examples
    --------
    A single line crossing the mesh cuts ONE chain, so its facets number one
    fewer than the vertices along it — and every vertex along it is either one
    this routine inserted or one already on the line:

    >>> cut, info = cut_along_lines(mesh.dm, [np.array([[0.5, -0.1], [0.5, 1.1]])])
    >>> info["n_cut_edges"] == info["n_split"] + info["n_on_surface"] - 1
    True
    """
    if dm.getDimension() != 2:
        raise ValueError(
            f"cut_along_lines is 2-D; this mesh is {dm.getDimension()}-D. Cutting "
            "tetrahedra along a surface is a different pattern problem.")

    from underworld3.utilities import _nvb_transform  # noqa: F401  (registers the type)

    X = _coords(dm)
    ends = _edge_vertices(dm)
    # One global length, computed once and threaded through every tolerance
    # below. Cutting never moves a vertex outside the bounding box, so the same
    # number is valid for the child meshes the pass loop produces.
    scale = _global_extent(dm)

    protected = _internal_label_vertices(dm, label)
    _resolve_snapping.refused = 0
    on_line, X_snapped, t, multiply_crossed = _resolve_snapping(
        dm, X, ends, lines, snap_frac, scale, snap_quality, snap_dist,
        protected=protected)
    if _resolve_snapping.refused and uw.mpi.rank == 0:
        import warnings

        warnings.warn(
            f"cut_along_lines: {_resolve_snapping.refused} vertex(es) on a labelled "
            f"internal boundary were not snapped onto the cut; their crossings are "
            f"split instead, so the boundary keeps its shape (#595).", stacklevel=2)
    eS, _eE = dm.getDepthStratum(1)
    crossed = np.flatnonzero(np.isfinite(t)) + eS

    n_cross, n_corner = _cell_edge_counts(dm, crossed, on_line)
    # A triangle the line passes through leaves by an edge (two crossings) or by a
    # corner (one crossing, one on-line vertex). Anything else it cannot cut.
    #
    # Every one of these is REDUCED before it is tested. Each condition is a
    # property of one rank's cells, so a rank-local raise would abort that rank
    # while its peers walked on into the next collective and hung — which is
    # exactly what a three-way partition produced. Reducing first means every rank
    # raises, or none does.
    faults = np.array([len(multiply_crossed),
                       int(((n_cross == 1) & (n_corner == 0)).sum()),
                       int((n_cross == 3).sum())], dtype=np.int64)
    n_multi, n_tip, n_triple = uw.mpi.comm.allreduce(faults, op=MPI.SUM)

    if n_multi:
        raise ValueError(
            f"{n_multi} edge(s) are crossed more than once; an edge can only be "
            "split at one point. Refine the mesh near the line, or simplify the "
            "line.")
    if n_tip:
        raise ValueError(
            f"{n_tip} triangle(s) are entered but not left, which means a line "
            "ends inside the mesh. A line must cross from boundary to boundary; a "
            "terminating tip needs a vertex placed at the tip and is not "
            "supported.")
    if n_triple:
        raise ValueError(
            f"{n_triple} triangle(s) are crossed three times. The transform "
            "splits these into four rather than cutting them. Refine the mesh "
            "near the line so no triangle sees more than one line segment.")

    # Both reduced before either is tested: a rank that owns no part of the line
    # must not take a different branch from one that does. Counted over OWNED
    # points only — a shared edge or vertex sits on every rank of the seam, and
    # summing local counts would report it once per sharer.
    vS, _vE = dm.getDepthStratum(0)
    totals = np.array([_owned_count(dm, crossed),
                       _owned_count(dm, np.flatnonzero(on_line) + vS)],
                      dtype=np.int64)
    n_crossed_total, n_on_surface = uw.mpi.comm.allreduce(totals, op=MPI.SUM)
    if n_crossed_total == 0 and n_on_surface == 0:
        raise ValueError("no mesh edge is crossed by any line: nothing to cut.")

    # Apply the snapping to a WORKING COPY. The caller's mesh is never touched, so
    # a line can be moved and re-cut against the same fixed base. Unconditional:
    # an empty index set is a no-op, and a rank-local guard around mesh surgery is
    # the shape every deadlock in this module has had.
    work = dm.clone()
    _set_coordinates(work, np.flatnonzero(on_line), X_snapped[on_line])

    # Split in PASSES of pairwise-INDEPENDENT edges, never two edges of one cell
    # at once.
    #
    # The transform can split two edges of a triangle in one go, and doing so
    # emits the segment joining the two inserted vertices — the cut, in a single
    # pass. That works perfectly in serial and is WRONG IN PARALLEL: the
    # double-split path leaves the child's point star-forest inconsistent, and
    # wrapping the result as a Mesh dies in PetscSectionCreateGlobalSection
    # ("Global dof 0 for point N is not the unconstrained 2") at np>=3. Its own
    # source calls those tables "a safety net", and nothing had exercised them
    # across a partition.
    #
    # Independent single splits are the validated path, and they still build the
    # cut: splitting the entry edge inserts a vertex, and the SECOND pass splits
    # the exit edge and joins its new vertex to the OPPOSITE vertex of the cell —
    # which is the first vertex. The cut segment appears as an edge either way; it
    # just takes two passes rather than one.
    n_split, cut = 0, work
    for _pass in range(12):
        X_now = _coords(cut)
        ends_now = _edge_vertices(cut)
        on_now = _distance_to_lines(X_now, lines) < 1e-12 * scale
        t_now, _multi = _crossing_parameters(X_now, ends_now, lines, on_now)

        eS_now = cut.getDepthStratum(1)[0]
        want = np.flatnonzero(np.isfinite(t_now)) + eS_now
        chosen = _independent_edges(cut, want)

        n_this = uw.mpi.comm.allreduce(int(_owned_count(cut, chosen)), op=MPI.SUM)
        if n_this == 0:
            break
        n_split += n_this

        work_pass = cut.clone()
        work_pass.createLabel(_BISECT_LABEL)
        bisect_label = work_pass.getLabel(_BISECT_LABEL)
        bisect_label.setDefaultValue(0)
        for e in chosen:
            bisect_label.setValue(int(e), 1)

        transform = PETSc.DMPlexTransform().create(comm=work_pass.comm)
        transform.setType("uwnvb_bisect")
        transform.setDM(work_pass)
        transform.setUp()
        child = transform.apply(work_pass)
        transform.destroy()
        if child.hasLabel(_BISECT_LABEL):
            child.removeLabel(_BISECT_LABEL)

        # Move each inserted vertex from the midpoint, where the transform put it,
        # to the crossing. Everything else is already where it belongs.
        #
        # No `if len(chosen):` guard. A pass is entered by GLOBAL agreement, so a
        # rank that happens to have split nothing still has to reach the reduce
        # below; guarding the block would walk it straight past.
        ce = ends_now[chosen - eS_now]
        tc = t_now[chosen - eS_now][:, None]
        midpoints = 0.5 * (X_now[ce[:, 0]] + X_now[ce[:, 1]])
        targets, n_missing = _child_vertex_of(child, midpoints, scale)
        if uw.mpi.comm.allreduce(n_missing, op=MPI.SUM):
            raise RuntimeError(
                "expected vertex position(s) have no child vertex; the transform "
                "did not place points where this routine assumes it does.")
        _set_coordinates(child, targets,
                         (1.0 - tc) * X_now[ce[:, 0]] + tc * X_now[ce[:, 1]])
        cut = child
    else:
        raise RuntimeError(
            "the cut did not converge in 12 passes; every pass must split at "
            "least one edge and remove it from the crossing set.")

    # Reduced before it is tested. Whether a rank holds an inverted cell depends
    # on the partition, so this raise was rank-local at np>1 while its peers went
    # on into `Mesh(cut_dm, ...)` and waited there. Measured: snap_frac=0.49 on a
    # 1/12 box inverts a cell.
    areas = cell_areas(cut, global_vote=True)
    n_inverted = uw.mpi.comm.allreduce(int((areas <= 0.0).sum()), op=MPI.SUM)
    if n_inverted:
        raise RuntimeError(
            f"snapping inverted {n_inverted} cell(s); snap_frac={snap_frac} is "
            "too large for this mesh.")

    _refuse_degenerate_cells(cut, areas, lines)

    marked = _label_cut_edges(cut, lines, 1e-9 * scale, label, label_value)

    # Every reported number is GLOBAL. They are printed together as one summary,
    # so a mix of rank-local and reduced values would be read as agreeing when
    # they do not — and the documented identity between them cannot hold.
    # `min_angles` is O(cells), so it is computed once and reduced with the rest.
    # An empty rank contributes the identity of each reduction, never a raise.
    angles = min_angles(cut)
    worst = np.array([areas.min() if areas.size else np.inf,
                      angles.min() if angles.size else np.inf])
    uw.mpi.comm.Allreduce(MPI.IN_PLACE, worst, op=MPI.MIN)
    return cut, {
        "n_split": int(n_split),
        "n_on_surface": int(n_on_surface),
        "n_cut_edges": int(uw.mpi.comm.allreduce(_owned_count(cut, marked),
                                                 op=MPI.SUM)),
        "min_area": float(worst[0]),
        "min_angle": float(worst[1]),
    }


# The targets of the last pull_vertex_onto call left without a vertex because a
# later target of the call took theirs (#559): ``{"count": n, "first": [target,
# ...]}``, the first five. The same on every rank.
last_shared_targets = {"count": 0, "first": []}


def pull_vertex_onto(dm, targets, min_quality=0.1, on_shared="warn"):
    """Move the nearest mesh vertex onto each target point; return a new mesh.

    COLLECTIVE. This is how a fault TIP or a network JUNCTION is placed, and both
    are the same problem: a distinguished point of the geometry that has to
    coincide with a mesh vertex. Once it does, every branch meeting there arrives
    at the already-legal "one crossed edge, one on-surface corner" case, and
    :func:`cut_along_lines` terminates the chain cleanly instead of refusing it.

    Prefer this to snapping the tip to the nearest vertex. Moving the MESH keeps
    the tip exactly where it was asked for — measured on a 1/12 box, tip error
    0.0000 against 0.0306, and a better worst angle (8.79 deg against 5.29) — and
    it costs mesh displacement rather than geometric accuracy, the same trade as
    ``snap_frac``. The tip is where the stress concentrates, so accuracy there is
    worth more than tidiness.

    Parameters
    ----------
    dm : PETSc.DMPlex
        **Not modified.** The pull is returned as a new mesh.
    targets : array_like
        An ``(N, cdim)`` array of points, or one point — three coordinates on
        a sphere surface mesh.
    min_quality : float or None
        Floor on the quality (1 equilateral, 0 flat) of the cells around an
        interior vertex that is taken IN PLACE OF a nearer boundary vertex.
        Such a corner is passed over when it would invert a cell or leave one
        below the floor (or below its present quality, when that is already
        lower), and the next nearest interior corner of the cell is tried;
        the call raises when none is left. Any other corner is passed over
        only when it would invert a cell or leave one flat by the measure the
        cut refuses (area below ``_DEGENERATE_AREA_FRACTION`` of its longest
        edge squared, and below its present value), and the next nearest is
        tried; when every corner is passed over the nearest is taken (#1352).
        The test reads the mesh as the earlier targets of the call left it.
        A later target can move a corner of the same cell and undo the
        inversion, so a mesh the cut accepted before can change: 3 of 3495
        random traces at 0.5 to 1.6 cells per sample changed, none to a
        mesh the cut refuses, and 307 the cut refused are now cut. A target
        that loses its corner this way can be left without a vertex (#559),
        more often than before at one sample per cell. ``None`` disables both
        tests.
    on_shared : {"warn", "note"}
        What to say when a later target takes the vertex an earlier target of
        the call was put on, leaving the earlier one without (the trace is
        sampled finer than the mesh there). Either way the earlier targets
        left without are recorded in ``line_cut.last_shared_targets``;
        ``"warn"`` also warns, once per call. ``"note"`` is for the replay of
        a fault on the coarse levels of its multigrid tail, where the fine
        trace's points are 0.25 to 0.5 of a coarse cell apart and sharing is
        expected.

    Returns
    -------
    PETSc.DMPlex
        A copy with one vertex moved onto each target.

    Raises
    ------
    ValueError
        A target inside the mesh that no vertex can be put on: every corner
        of the cell or edge holding it is on the boundary of the mesh, or
        each interior corner that could take it would ruin a cell (see
        ``min_quality``). Raised on every rank.
    ValueError
        The mesh is distributed with an overlap. Raised on every rank.

    Notes
    -----
    Which vertex gets chosen JUMPS as the target moves, so this is a discrete
    switch in what may be a continuous design variable — the same class of
    behaviour as ``snap_frac``, and anything optimising over fault geometry has
    to live with it.

    The vertex is chosen from the corners of the cells CONTAINING the target,
    not from the mesh at large. The globally nearest vertex can belong to a
    neighbouring cell, and moving that one leaves the containing cell with no
    corner on the line, so :func:`cut_along_lines` refuses the very tip this
    call was made to place (issue #542). Restricting the candidates ties the
    choice to the containment relation the cut actually tests. A target outside
    the mesh falls back to the nearest vertex anywhere.

    A target INSIDE the mesh never takes a vertex of the mesh boundary.
    For a target on a boundary edge the candidates are that edge's two ends,
    and the one taken slides along the edge; for a target inside the mesh
    they are the INTERIOR corners of the face holding it, however close a
    boundary corner is. Moving a boundary vertex inward dents the domain, and
    turns a fault tip that is clear of the boundary into a boundary vertex,
    which the split refuses. A target whose face has no interior corner is
    refused with ``ValueError``.

    The boundary is every edge with one cell, so the two sides of a fault
    already split into the mesh are boundary as the walls of the domain are.
    A target beside an earlier fault takes an interior vertex and leaves the
    fault's own vertices where they are, or is refused as it would be under a
    wall.

    The mesh must be distributed WITHOUT overlap, as ``Mesh.dm`` is. In an
    overlap a boundary edge is held by two ranks and cannot be told from an
    edge of a partition seam, and the call raises. Measured before the
    refusal, on two ranks with an overlap of one cell: 91 of 2376 interior
    targets took a boundary vertex, where none did on one rank.

    A target is read as ON an edge when it is within 1e-9 of the cell's
    height of it (the containment tolerance, in barycentric coordinates), so
    a target that close under a boundary edge takes one of the edge's ends.

    An interior corner pulled close under the boundary leaves a thin cell
    between itself and the boundary, as thin as the target is close: the
    quality is 1.1 to 2.3 times the target's height above the boundary edge
    as a fraction of the cell's. ``min_quality`` is the limit: at the default
    0.1 a target in a cell with an edge on the boundary is refused when it is
    closer to that edge than about a twentieth to a tenth of the cell's
    height. Measured over every such cell: 0.043 to 0.068 on a regular 1/12
    box, 0.045 to 0.083 on an irregular one, 0.047 to 0.087 on an annulus of
    cell size 0.1.

    In a cell that touches the boundary at one corner the two interior
    corners are tried in turn, and the target is refused only close beside
    that corner (within 0.16 of the shorter edge from it, on the same
    meshes). A cell at a corner of the domain can have two boundary corners
    and no boundary edge: the edge joining them is interior and runs from one
    wall to the other, and a target close to it is refused wherever it is
    along that edge, since the one interior corner put there flattens the
    cell against it.

    On a curved boundary the boundary is the mesh's own chords. A point of
    the true curve on a concave wall falls inside a cell, a sagitta from the
    chord, and is an interior target, refused on the same ground where the
    sagitta is below that limit. On an inner radius of 0.5 every point of
    the circle tried was refused at cell size 0.15 and finer; at 0.175 to
    0.25 the point over the middle of each chord was placed, by the interior
    corner, and those over its quarter points refused; at 0.3 the quarter
    points were placed too. The cells left had a quality of 0.10 to 0.15.

    Where a split fault has to end closer under the boundary than this, a
    welded fault zone with a transverse-isotropic rheology carries it with
    no vertex at the tip.

    Two cases still move a boundary vertex off the boundary. A target OUTSIDE
    the mesh takes the nearest vertex anywhere, which is usually a boundary
    vertex. And a vertex where the boundary turns slides along one boundary
    edge and off the other when it is the nearer end of the edge holding the
    target. A box corner is such a vertex, and so is every vertex of a curved
    wall: a target on a chord moves an end of that chord off the curve, and
    the domain gains or loses the sliver between the old chord and the new.

    Two targets of one call can still choose the same vertex, and the later one
    then takes it from the earlier, which is left with no vertex (issue #559).
    The earlier target is recorded and, on the user's path, named in a warning
    (``on_shared``). The placement itself is unchanged. A rule that kept the
    vertex on the earlier target and sent the later one to another free corner
    of its cell broke the cut on the thin-sheet sphere faults of the test
    suite (the snap inverted cells); this rule cuts them, with the trace in
    either direction. Which of two such targets the cut needs the vertex at,
    and why, is open.
    The boundary rule makes this easier to reach beside a boundary: two targets
    in neighbouring boundary cells that share their one interior corner collide
    at one cell spacing, and a target whose nearer interior corner is passed
    over takes the further one, which an earlier or a later target may hold.
    Keep targets further apart than the longest edge of the cells they sit
    in: of 1375 calls so spaced, each of four to six random targets beside
    the boundary of the three meshes above, none left a target without a
    vertex, where 14 to 25 of 150 calls did at one cell spacing on the
    irregular box.

    The choice is made from the coordinates alone and reduced globally, so every
    rank moves the same vertex: a rank-local nearest-vertex search picks a
    different one on each rank, which is how the mesh stops being
    partition-independent. Exact ties in distance are broken by coordinate order;
    two distinct vertices at bit-identical distance would be arbitrary, and that
    is measure-zero rather than handled.
    """
    # place_surface imports this module, so its boundary mask is imported here
    from underworld3.utilities.place_surface import _true_wall_vertex_mask
    from underworld3.utilities.reconnect import _shared_points

    X = _coords(dm)
    arr = X.copy()
    scale = _global_extent(dm)
    cell_verts = _cell_vertices(dm)
    on_wall = _true_wall_vertex_mask(dm, len(X))
    shared = _shared_points(dm)
    # A boundary edge is one with a single cell that no other rank holds. In
    # an overlap a boundary edge is held by two ranks and reads as interior,
    # so the boundary cannot be told from a partition seam there. Cells are
    # held by more than one rank only when the mesh has an overlap.
    cS, cE = dm.getHeightStratum(0)
    pStart, _pEnd = dm.getChart()
    if uw.mpi.comm.allreduce(int(shared[cS - pStart:cE - pStart].any()),
                             op=MPI.MAX):
        raise ValueError(
            "pull_vertex_onto: the mesh is distributed with an overlap (some "
            "cell is held by more than one rank). The domain boundary is read "
            "from the edges that have one cell and are held by one rank, and "
            "in an overlap a boundary edge is held by two, so a target inside "
            "the mesh could take a boundary vertex. Pass the mesh without "
            "overlap; `Mesh.dm` has none.")
    # the way each cell is wound, read from the mesh as given: a cell that an
    # earlier target of this call turned over is inverted, not wound backwards.
    # On a surface mesh the sign is read under ONE convention for the whole
    # call, voted over every rank (_global_flip, #874): a rank-local majority
    # could change between the readings below and flip every cell's sign.
    flip = _global_flip(X[np.asarray(cell_verts, dtype=np.int64).reshape(-1, 3)],
                        dm.getComm())
    wound = np.where(_cell_quality(X, cell_verts, flip) < 0.0, -1.0, 1.0)

    if on_shared not in ("warn", "note"):
        raise ValueError(f"on_shared must be 'warn' or 'note', not {on_shared!r}")
    cdim = X.shape[1]
    placed_from = np.empty((0, cdim))            # where each moved vertex was
    placed_on = []                               # and the target it was put on
    for t in np.atleast_2d(np.asarray(targets, dtype=float))[:, :cdim]:
        # Candidates are the vertices of the smallest face CONTAINING the
        # target, not every vertex in the mesh. The nearest vertex overall can
        # belong to a neighbouring cell, and moving it leaves the containing
        # cell without a corner on the line — precisely the "entered but not
        # left" state cut_along_lines refuses, reported for a tip that does
        # have a vertex on it (issue #542). Measured inside a ribbon zone of
        # width 0.02: the target sat on an edge whose two ends were at exactly
        # 1.000e-02, being the ribbon's own edge vertices, and the apex of one
        # of the two cells sharing that edge won by 0.4% at 9.963e-03.
        face = _minimal_face_vertices(X, cell_verts, t)
        held = len(face) > 0
        # A boundary vertex may take a target on the boundary, and no other:
        # moved inward it dents the domain. Every rank holding the target
        # reads the same face, so they agree on which corners are left.
        # TODO(BUG): a boundary vertex where the boundary turns (a box corner,
        # any vertex of a curved wall) still slides along one boundary edge
        # and off the other when it is the nearer end of the edge holding the
        # target. See issue #1089.
        if not held:
            candidates = np.arange(len(X))
        elif _face_is_on_the_domain_boundary(dm, face, on_wall, shared):
            candidates = face
        else:
            candidates = face[~on_wall[face]]
        # Reduced as (flag, distance, x, y, note) so every decision rides one
        # reduction: tuples compare lexicographically, so MIN takes the lowest
        # flag, then the closest corner, then the one lowest in coordinate
        # order. The flags, in the order they must win:
        #
        #    0  the target is held and a corner may take it. The note is 0
        #       when that corner is interior and a boundary corner of the
        #       face is strictly nearer: it stands in for the boundary corner.
        #       It is 1 when no boundary corner of the face is nearer: the
        #       nearest corner, or the next one when the nearest was passed
        #       over (#1352) and no boundary corner is nearer. Two ranks
        #       can read the face differently within the containment
        #       tolerance, and MIN then keeps the reading that is tested.
        #    1  the target is held and every corner of its face is on the
        #       domain boundary: the refusal. It carries the nearest of them
        #       for the message. It ranks after 0 so that a rank reading the
        #       target inside a cell is believed over one reading it on that
        #       cell's edge, the two differing only within the containment
        #       tolerance.
        #    2  this rank holds no cell containing the target. A rank with no
        #       part of the containing cell proposes its own nearest vertex,
        #       which can easily be closer than the right answer, so the flag
        #       has to lead the distance. All ranks flagging 2 means the
        #       target lies outside the mesh, and the fallback is the nearest
        #       vertex anywhere — the behaviour before the containment rule,
        #       kept because a target off the mesh still has to land
        #       somewhere.
        #
        # An interior corner that stands in for a boundary corner is taken
        # only when the cells around it stay sound (min_quality). One that
        # fails is set aside, on every rank, and the next nearest interior
        # corner of the face is proposed: the target can lie close to an edge
        # of its own cell and well clear of the boundary, where one corner
        # flattens a cell and another does not.
        refused = []
        # the nearest corner, kept for when every corner is passed over and
        # the target is not standing in for a boundary corner (#1352)
        nearest_first = None
        while True:
            for corner, _n, _worst in refused:
                candidates = candidates[
                    np.linalg.norm(X[candidates] - corner, axis=1)
                    >= 1e-12 * scale]
            if candidates.size:
                d = np.linalg.norm(X[candidates] - t, axis=1)
                # the nearest boundary corner of the face: a candidate further
                # away than one stands in for it
                walls = face[on_wall[face]] if held else face[:0]
                nearest_wall = (np.linalg.norm(X[walls] - t, axis=1).min()
                                if walls.size else np.inf)
                local = (0 if held else 2, float(d.min()),
                         *X[candidates[int(d.argmin())]],
                         int(d.min() <= nearest_wall + 1e-12 * scale))
            elif held:
                d = np.linalg.norm(X[face] - t, axis=1)
                local = (1, float(d.min()), *X[face[int(d.argmin())]], 0)
            else:
                local = (2, np.inf, *([np.inf] * cdim), 0)
            flag, distance, *where, is_nearest = uw.mpi.comm.allreduce(
                local, op=MPI.MIN)
            where = np.array(where)
            # a corner taken in place of a nearer boundary corner is held to
            # min_quality; any other only to leaving no cell inverted or flat
            # (#1352). Read on every pass: the corner tried after the nearest
            # is passed over can be further away than a boundary corner.
            standing_in = flag == 0 and not is_nearest
            if not refused and flag == 0 and is_nearest:
                nearest_first = where
            # Every corner of the cell would ruin one: take the nearest, the
            # placement before the test applied to it (#1352). The three
            # values are the same on every rank (each comes from a reduction),
            # but the decision is reduced anyway, so the `break` below cannot
            # come to depend on a rank-local value through a later edit:
            # reduce first, then branch. COLLECTIVE, reached every pass.
            fall_back = uw.mpi.comm.allreduce(
                int(bool(refused) and flag != 0 and nearest_first is not None),
                op=MPI.MIN)       # MIN: only where every rank holds nearest_first
            if fall_back:
                where = nearest_first
                hit = np.flatnonzero(np.linalg.norm(X - where, axis=1) < 1e-12 * scale)
                break
            if refused and flag != 0:
                # every interior corner of the face has been set aside
                corner, n_ruined, worst = refused[0]
                raise ValueError(
                    f"pull_vertex_onto: the target {tuple(float(x) for x in t)} "
                    "is inside the mesh and the nearest corner of its cell is "
                    "a boundary vertex, which a target inside the mesh never "
                    f"takes. None of the {len(refused)} interior corner(s) of "
                    "the cell can take it: the nearest, at "
                    f"{tuple(float(x) for x in corner)}, would leave "
                    f"{n_ruined} cell(s) below min_quality={min_quality} "
                    f"(worst {worst:.3g}; negative is inverted). The "
                    "boundary here is the domain boundary or a side of a "
                    "fault already split into the mesh. The target is too "
                    "close to it, or to an edge of its cell that runs to it, "
                    "to carry a vertex of its own, or an earlier target of "
                    "this call has already moved a corner. Put the target on "
                    "the boundary, move it further from the boundary, or "
                    "refine the mesh there. A fault that has to end this "
                    "close under the boundary need not be split there: a "
                    "welded fault zone with a transverse-isotropic rheology "
                    "carries it.")
            if flag == 1:
                raise ValueError(
                    f"pull_vertex_onto: the target {tuple(float(x) for x in t)} is "
                    "inside the mesh and every corner of the cell or edge holding "
                    "it is on the domain boundary or on a side of a fault already "
                    "split into the mesh (the nearest, "
                    f"{tuple(float(x) for x in where)}, is {distance:.3e} away). A "
                    "target inside the mesh never takes a boundary vertex, so no "
                    "vertex can be put on this target. Move the target further "
                    "from the boundary, or refine the mesh there.")

            # Move it by POSITION, not by index: the chosen vertex may be a
            # ghost here and an owned point there, and both copies have to end
            # up in the same place without a star-forest exchange.
            hit = np.flatnonzero(np.linalg.norm(X - where, axis=1) < 1e-12 * scale)
            if min_quality is None:
                break
            if flag != 0:
                break
            # The test is made on the mesh as the earlier targets of this call
            # have left it. An interior corner standing in for a boundary
            # corner comes from further away and can land close under the
            # boundary. The nearest corner needs a test too: at a sample per
            # cell, three samples of a straight trace took the three corners
            # of one cell and left it flat, and the cut refused it (#1352).
            # The cells around a vertex are spread across the ranks sharing
            # it, so the count is reduced, on every rank: the note is the same
            # on all.
            before = _cell_quality(arr, cell_verts, flip) * wound
            moved = arr.copy()
            moved[hit] = t
            after = _cell_quality(moved, cell_verts, flip) * wound
            if standing_in:
                worse = after < np.minimum(min_quality, before)
            else:
                # refused only where the cut would refuse the cell at this
                # step (inverted, or flat by the cut's own measure)
                worse = (_flatness(moved, cell_verts)
                         < np.minimum(_DEGENERATE_AREA_FRACTION,
                                      _flatness(arr, cell_verts)))
            ruined = (np.isin(cell_verts, hit).any(axis=1)
                      & ((after <= 0.0) | worse))
            n_ruined = uw.mpi.comm.allreduce(int(ruined.sum()), op=MPI.SUM)
            if not n_ruined:
                break
            worst = uw.mpi.comm.allreduce(
                float(after[ruined].min()) if ruined.any() else np.inf,
                op=MPI.MIN)
            refused.append((where, n_ruined, worst))
        arr[hit] = t
        # the vertex goes to this target; an earlier target it was on is left
        # without one (#559). `where` is the same on every rank (reduced).
        if placed_from.size:
            again = np.flatnonzero(np.linalg.norm(placed_from - where, axis=1)
                                   < 1e-12 * scale)
            for k in again:
                placed_on[k] = (placed_on[k][0], True)
        placed_from = np.vstack([placed_from, where[None]])
        placed_on.append((tuple(float(x) for x in t), False))

    global last_shared_targets
    left = [target for target, taken in placed_on if taken]
    last_shared_targets = {"count": len(left), "first": left[:5]}
    if left and on_shared == "warn":
        import warnings
        with uw.selective_ranks(0) as selected:
            if selected:
                warnings.warn(
                    f"pull_vertex_onto: {len(left)} of the call's {len(placed_on)} "
                    f"target(s) were left without a "
                    f"vertex, the first at {left[0]}: a later target of the call "
                    f"chose the same vertex and took it. The trace is sampled finer "
                    f"than the mesh there; thin it to the cell spacing "
                    f"(line_cut.resample) or refine the mesh (#559).", UserWarning)
    out = dm.clone()
    _set_coordinates(out, np.arange(len(arr)), arr)
    return out


def sliver_report(dm, lines, snap_fracs):
    """How the cut's worst cell varies with the snap tolerance.

    The tolerance trades slivers against a perturbed mesh, and neither cost is
    knowable in advance — it depends on how the line happens to fall relative to
    this mesh's vertices. Measure it rather than guess.

    Returns a list of ``(snap_frac, info)``; entries where the cut failed carry the
    exception message under ``"error"`` instead.
    """
    out = []
    for frac in snap_fracs:
        try:
            _cut, info = cut_along_lines(dm, lines, snap_frac=frac)
            out.append((frac, info))
        except (ValueError, RuntimeError) as exc:
            # A tolerance can legitimately be unusable on a given mesh: too small
            # leaves a triple crossing, too large inverts a cell. Both are results.
            out.append((frac, {"error": str(exc)}))
    return out
