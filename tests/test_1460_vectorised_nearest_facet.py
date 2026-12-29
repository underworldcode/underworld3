"""The nearest-facet search, vectorised over points, gives the per-point loop's answers bit for bit.

The facet restore finds, for each point, the nearest point on the boundary
facets, the facet it lies on, and which of that facet's vertices span it. It
looped over the points in Python, each against its own candidate facets, and
took seconds for a few thousand points near a curved wall (#1460). It now takes
a table of points at a time. The answers must not change in any bit: the
facet index decides ties, and the span decides which normal the side test uses.
The reference below is the per-point loop as it was, verbatim.

The cost is checked by counting, not timing: the kernels are called once per
block of a candidate table, not once per point, and no block holds more than
its budget of 250,000 pairs.
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.discretisation import discretisation_mesh as dm_mod
from underworld3.meshing.smoothing import graph

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


# --- the per-point loop as it was (reference) --------------------------------

def _loop_2d(pts, seg, with_facet=False):
    a = seg[:, 0]; b = seg[:, 1]
    ab = b - a
    ab2 = np.einsum('fi,fi->f', ab, ab)
    ab2 = np.where(ab2 > 1.0e-30, ab2, 1.0)
    out = np.empty_like(pts)
    facet = np.empty(len(pts), dtype=int)
    span = np.empty((len(pts), 2), dtype=bool)
    for i, p in enumerate(pts):
        da = ((p - a) * ab).sum(axis=1)
        db = ((p - b) * ab).sum(axis=1)
        at_a = da <= 0.0
        at_b = ~at_a & (db >= 0.0)
        t = np.where(at_a | at_b, 0.0, da / ab2)
        proj = a + t[:, None] * ab
        proj[at_b] = b[at_b]
        d2 = ((proj - p) ** 2).sum(axis=1)
        f = facet[i] = d2.argmin()
        out[i] = proj[f]
        span[i] = (not at_b[f], not at_a[f])
    return (out, facet, span) if with_facet else out


def _loop_3d(pts, tri, with_facet=False):
    A = tri[:, 0]; B = tri[:, 1]; C = tri[:, 2]
    AB = B - A; AC = C - A; BC = C - B
    out = np.empty_like(pts)
    facet = np.empty(len(pts), dtype=int)
    span = np.empty((len(pts), 3), dtype=bool)

    def ratio(num, den):
        return num / np.where(den != 0.0, den, 1.0)

    for i, p in enumerate(pts):
        AP = p - A; BP = p - B; CP = p - C
        d1 = np.einsum('fi,fi->f', AB, AP)
        d2 = np.einsum('fi,fi->f', AC, AP)
        d3 = np.einsum('fi,fi->f', AB, BP)
        d4 = np.einsum('fi,fi->f', AC, BP)
        d5 = np.einsum('fi,fi->f', AB, CP)
        d6 = np.einsum('fi,fi->f', AC, CP)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        at_A = (d1 <= 0.0) & (d2 <= 0.0)
        at_B = ~at_A & (d3 >= 0.0) & (d4 <= d3)
        rest = ~(at_A | at_B)
        on_AB = rest & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        rest &= ~on_AB
        at_C = rest & (d6 >= 0.0) & (d5 <= d6)
        rest &= ~at_C
        on_AC = rest & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        rest &= ~on_AC
        on_BC = rest & (va <= 0.0) & (d4 - d3 >= 0.0) & (d5 - d6 >= 0.0)
        inside = rest & ~on_BC

        proj = np.empty_like(A)
        proj[at_A] = A[at_A]
        proj[at_B] = B[at_B]
        proj[at_C] = C[at_C]
        t = ratio(d1, d1 - d3)
        proj[on_AB] = A[on_AB] + t[on_AB, None] * AB[on_AB]
        t = ratio(d2, d2 - d6)
        proj[on_AC] = A[on_AC] + t[on_AC, None] * AC[on_AC]
        t = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
        proj[on_BC] = B[on_BC] + t[on_BC, None] * BC[on_BC]
        denom = va + vb + vc
        v = ratio(vb, denom); w = ratio(vc, denom)
        proj[inside] = (A[inside] + v[inside, None] * AB[inside]
                        + w[inside, None] * AC[inside])

        dd = ((proj - p) ** 2).sum(axis=1)
        f = facet[i] = dd.argmin()
        out[i] = proj[f]
        span[i] = (at_A[f] | on_AB[f] | on_AC[f] | inside[f],
                   at_B[f] | on_AB[f] | on_BC[f] | inside[f],
                   at_C[f] | on_AC[f] | on_BC[f] | inside[f])
    return (out, facet, span) if with_facet else out


_LOOP = {2: _loop_2d, 3: _loop_3d}
_VEC = {2: graph._nearest_on_facets_2d, 3: graph._nearest_on_facets_3d}


def _same(got, want):
    for g, w in zip(got, want):
        assert g.dtype == w.dtype or (g.dtype.kind == w.dtype.kind == "i")
        assert np.array_equal(g, w), np.flatnonzero(
            np.any((g != w).reshape(len(g), -1), axis=1))[:10]


def _hard_cases(d, rng):
    """Facets and points that land on every region boundary: points at vertices,
    on edges and on the lines through them, on facet planes, between facets that
    tie (repeated facets), and degenerate facets (zero length, collinear)."""
    nv = d
    fac = rng.uniform(-1.0, 1.0, size=(40, nv, d))
    fac[5] = fac[3]                          # a repeated facet: ties
    fac[7, 1] = fac[7, 0]                    # a degenerate facet
    if d == 3:
        fac[9, 2] = 0.5 * (fac[9, 0] + fac[9, 1])   # collinear triangle
    pts = [rng.uniform(-1.5, 1.5, size=(300, d))]
    pts.append(fac.reshape(-1, d))                       # every vertex
    for i in range(nv):                                  # edge midpoints, and
        j = (i + 1) % nv                                 # beyond either end
        e = fac[:, j] - fac[:, i]
        pts += [fac[:, i] + 0.5 * e, fac[:, i] - 0.25 * e, fac[:, j] + 0.25 * e]
    pts.append(fac.mean(axis=1))                         # on every plane
    return fac, np.ascontiguousarray(np.concatenate(pts))


@pytest.fixture
def small_blocks(monkeypatch):
    # blocks of a few points, so block boundaries fall everywhere
    original = graph._point_blocks
    monkeypatch.setattr(graph, "_point_blocks",
                        lambda n, k, budget=None: original(n, k, budget=7 * k))


@pytest.mark.parametrize("d", [2, 3])
def test_the_kernels_match_the_per_point_loop_bit_for_bit(d, small_blocks):
    rng = np.random.default_rng(1460 + d)
    fac, pts = _hard_cases(d, rng)
    want = _LOOP[d](pts, fac, with_facet=True)

    # the same facets for every point
    _same(_VEC[d](pts, fac, with_facet=True), want)
    assert np.array_equal(_VEC[d](pts, fac), want[0])

    # each point's own facets, as an index into the facets and as gathered
    # arrays: every facet, in a shuffled order, padded with repeats of the first
    # entry as the candidate table pads its rows
    k = len(fac) + 5
    index = np.empty((len(pts), k), dtype=np.int64)
    for i in range(len(pts)):
        row = np.sort(rng.permutation(len(fac)))
        index[i] = np.concatenate([row, np.full(5, row[0])])
    near, which, held = _VEC[d](pts, fac, with_facet=True, index=index)
    _same((near, index[np.arange(len(pts)), which], held), want)
    near, which, held = _VEC[d](pts, fac[index], with_facet=True)
    _same((near, index[np.arange(len(pts)), which], held), want)

    # a subset per point against the loop over that subset
    sub = np.sort(rng.choice(len(fac), size=(len(pts), 6), replace=True), axis=1)
    near, which, held = _VEC[d](pts, fac, with_facet=True, index=sub)
    for i in range(0, len(pts), 37):
        n1, w1, h1 = _LOOP[d](pts[i:i + 1], fac[sub[i]], with_facet=True)
        assert np.array_equal(near[i], n1[0]) and which[i] == w1[0]
        assert np.array_equal(held[i], h1[0])


def _annulus():
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=1.0 / 16)


def _dented_box():
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=1.0 / 5)
    X = np.asarray(mesh.X.coords, dtype=float).copy()
    X[:, 0] *= 1.0 - 0.1 * np.sin(np.pi * X[:, 1]) * np.sin(np.pi * X[:, 2])
    mesh.deform(X)
    return mesh


def _points_near_the_walls(mesh, fpts, rng):
    lo, hi = fpts.reshape(-1, mesh.cdim).min(axis=0), fpts.reshape(-1, mesh.cdim).max(axis=0)
    pad = 0.1 * (hi - lo)
    pts = [rng.uniform(lo - pad, hi + pad, size=(1500, mesh.cdim)),
           fpts.reshape(-1, mesh.cdim),          # the vertices
           fpts.mean(axis=1)]                    # on every facet
    c = fpts.mean(axis=1)
    pts.append(c + 1.0e-3 * (c - c.mean(axis=0)))  # just outside, curved or not
    return np.ascontiguousarray(np.concatenate(pts))


@pytest.mark.parametrize("make", [_annulus, _dented_box], ids=["annulus", "dented_box"])
def test_the_restore_finds_what_the_loop_over_every_facet_finds(make):
    mesh = make()
    fpts, nrm, corners = mesh._boundary_facet_geometry(with_corner_normals=True)
    pts = _points_near_the_walls(mesh, fpts, np.random.default_rng(7))

    closest, found, nvec, outside = mesh._nearest_boundary_facets(pts)

    # the loop over every facet: the candidate set is exact, so this is the
    # answer the search must give, ties and spans included
    near, which, held = _LOOP[mesh.cdim](pts, fpts, with_facet=True)
    near, n_ref = dm_mod._outward_normals_at_nearest_points(near, nrm, corners, which, held)
    out_ref = np.einsum("ij,ij->i", pts - near, n_ref) > 0.0
    assert np.array_equal(found, which)
    assert np.array_equal(closest, near)
    assert np.array_equal(nvec, n_ref)
    assert np.array_equal(outside, out_ref)


@pytest.mark.parametrize("make", [_annulus, _dented_box], ids=["annulus", "dented_box"])
def test_the_search_calls_its_kernel_per_table_not_per_point(make, monkeypatch):
    mesh = make()
    fpts, _, _ = mesh._boundary_facet_geometry(with_corner_normals=True)
    # tiled, so that the tables are wider than one block and must split
    pts = np.tile(_points_near_the_walls(mesh, fpts, np.random.default_rng(11)), (24, 1))
    name = "_nearest_on_facets_2d" if mesh.cdim == 2 else "_nearest_on_facets_3d"

    calls, blocks = [], []
    kernel, block_gen = getattr(graph, name), graph._facet_blocks

    def counted_kernel(p, *args, **kwargs):
        calls.append(len(p))
        return kernel(p, *args, **kwargs)

    def counted_blocks(p, fac, index=None):
        for s0, s1, pb, F in block_gen(p, fac, index):
            blocks.append(F.shape[:-2])          # (b, k) pairs, or (nf,) shared
            yield s0, s1, pb, F

    monkeypatch.setattr(graph, name, counted_kernel)
    monkeypatch.setattr(graph, "_facet_blocks", counted_blocks)
    mesh._nearest_boundary_facets(pts)

    widths = int(np.ceil(np.log2(max(1, len(fpts)) / 16))) + 1
    pairs = [int(np.prod(b)) for b in blocks]
    budget = 250_000
    assert sum(calls) == len(pts)
    assert sum(pairs) > 2 * budget, sum(pairs)          # the blocks are exercised
    assert max(pairs) <= budget, max(pairs)
    # one call per block: a table splits into ceil(its pairs / budget) blocks
    assert len(calls) <= widths + sum(pairs) // budget, (len(calls), widths, sum(pairs))
    # each point against its own candidates, not against every facet
    assert sum(pairs) < 0.5 * len(pts) * len(fpts), (sum(pairs), len(pts), len(fpts))
