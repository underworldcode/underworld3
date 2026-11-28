"""add_fault refuses a cut that labels no facet, or a chain that misses part of the trace (UNFILED 68).

The cut labels an edge only when both its ends and its midpoint lie on the trace. A trace
sampled finer than the mesh can leave a sample without a vertex, and the edge joining its
neighbours is then a chord, not on the trace, and unlabelled. add_fault used to return such
a fault with no facet at all, or with a chain that stopped short of the trace's end, and say
nothing. On an irregular 1/12 box, 8 of 40 smooth traces sampled 0.3 cells apart came back
with no facet.

Those shortfalls were at the START of the trace: the first tip and the next sample chose
the same vertex, the later target kept it, and the tip went without. The tips are now pulled
last, and the chain must end on the vertices they were put on (exact, by mesh point).

The traces here are on the regular 1/12 box: six cells long, from the measurement's
generator. Two sampled 0.3 cells apart came back empty and 0.6 cells short; both are now
split whole. The refusals are checked on chains labelled by hand.
"""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

H = 1 / 12


def _trace(k, ds):
    rng = np.random.default_rng(22)
    for i in range(k + 1):
        ang = rng.uniform(0, np.pi)
        turn = rng.uniform(-1, 1) if i % 2 else 0.0
        c = 0.5 + rng.uniform(-0.05, 0.05, 2)
    L = 6 * H
    s = np.linspace(-L / 2, L / 2, max(2, int(round(6 / ds))) + 1)
    th = ang + turn * s / L
    d = np.column_stack([np.cos(th), np.sin(th)])
    return c + np.cumsum(np.vstack([[0, 0], d[1:] * np.diff(s)[:, None]]), axis=0) - L / 2 * d[0]


@pytest.fixture(scope="module")
def box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                             cellSize=H, regular=True)


def _plus_chain(m2):
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    dm = m2.dm
    X = _coords(dm)
    ends = _edge_vertices(dm)
    eS, _ = dm.getDepthStratum(1)
    b = [bb for bb in m2.boundaries if bb.name == "FPlus"][0]
    mk = np.asarray(dm.getLabel("FPlus").getStratumIS(b.value).getIndices()) - eS
    mk = mk[(mk >= 0) & (mk < len(ends))]
    return X, ends[mk]


@pytest.mark.parametrize("k", [3, 4], ids=["was_empty", "was_short"])
def test_a_trace_that_came_back_short_is_split_whole(box, k):
    # measured: one piece each, 0.081 and 0 cells from the trace
    Q = _trace(k, 0.3)
    X, E = _plus_chain(box.add_fault(("F", Q)))
    V = X[np.unique(E.ravel())]
    for tip in (Q[0], Q[-1]):
        assert np.linalg.norm(V - tip, axis=1).min() < 1e-12
    dense = np.vstack([Q[:-1] + x * (Q[1:] - Q[:-1]) for x in np.linspace(0, 1, 11)])
    d = np.full(len(dense), np.inf)
    for a, c in zip(X[E[:, 0]], X[E[:, 1]]):
        e = c - a
        u = np.clip(((dense - a) @ e) / (e @ e), 0, 1)
        d = np.minimum(d, np.linalg.norm(dense - (a + u[:, None] * e), axis=1))
    assert d.max() < 0.25 * H


def test_a_whole_cut_is_added(box):
    m2 = box.add_fault(("F", _trace(0, 1.0)))
    b = [bb for bb in m2.boundaries if bb.name == "F"][0]
    assert m2.dm.getLabel("F").getStratumSize(b.value) > 0


def test_a_tip_keeps_its_vertex(box):
    # sampled half a cell apart, the first tip and the next sample chose the same
    # vertex, and the later target kept it: the fault was added half a cell short
    # of its first tip (all 36 short faults of the 480-trace box grid were short
    # at the start)
    Q = _trace(4, 0.5)
    X, E = _plus_chain(box.add_fault(("F", Q)))
    V = X[np.unique(E.ravel())]
    for tip in (Q[0], Q[-1]):
        assert np.linalg.norm(V - tip, axis=1).min() < 1e-12


# a 120-degree kink, two arms of 2.5 cells sampled half a cell apart, from the
# measurement's kink generator (box_reg, kink120_2)
KINK120 = np.array([
    [0.35894532226677367, 0.5335026620957273], [0.39229729161262283, 0.5085275294261167],
    [0.425649260958472, 0.4835523967565061], [0.45900123030432116, 0.45857726408689553],
    [0.4923531996501703, 0.43360213141728493], [0.5257051689960195, 0.4086269987476744],
    [0.5306582836778643, 0.44999821780222493], [0.5356113983597092, 0.4913694368567754],
    [0.540564513041554, 0.5327406559113259], [0.5455176277233988, 0.5741118749658765],
    [0.5504707424052436, 0.615483094020427]])


def test_a_turn_keeps_its_vertex(box):
    # the turn (sample 5) and the next sample chose the same vertex, and the later
    # target kept it: the chain cut the corner by half a cell and the fault's slip
    # was 33 % low. The turns are now pulled after the other samples.
    X, E = _plus_chain(box.add_fault(("F", KINK120)))
    V = X[np.unique(E.ravel())]
    for p in (KINK120[0], KINK120[5], KINK120[-1]):
        assert np.linalg.norm(V - p, axis=1).min() < 1e-12
    Q = KINK120
    dense = np.vstack([Q[:-1] + x * (Q[1:] - Q[:-1]) for x in np.linspace(0, 1, 11)])
    d = np.full(len(dense), np.inf)
    for a, c in zip(X[E[:, 0]], X[E[:, 1]]):
        e = c - a
        u = np.clip(((dense - a) @ e) / (e @ e), 0, 1)
        d = np.minimum(d, np.linalg.norm(dense - (a + u[:, None] * e), axis=1))
    assert d.max() < 0.25 * H


def _label_edges_on_y(dm, name, y, x0, x1):
    """Label the mesh edges lying on the line y = const between x0 and x1."""
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    X = _coords(dm)
    eS, _ = dm.getDepthStratum(1)
    ends = _edge_vertices(dm)
    tol = 1e-9
    on = ((np.abs(X[ends[:, 0], 1] - y) < tol) & (np.abs(X[ends[:, 1], 1] - y) < tol)
          & (np.minimum(X[ends[:, 0], 0], X[ends[:, 1], 0]) >= x0 - tol)
          & (np.maximum(X[ends[:, 0], 0], X[ends[:, 1], 0]) <= x1 + tol))
    dm.createLabel(name)
    lab = dm.getLabel(name)
    for e in np.flatnonzero(on) + eS:
        lab.setValue(int(e), 7)
    return int(on.sum())


def test_the_check_on_chains_labelled_by_hand(box):
    """The check itself, on a straight trace along the box's row of edges at y = 0.5,
    independent of how any mesher places a cut."""
    from underworld3.utilities.fault_split import _refuse_an_empty_or_partial_cut
    poly = np.array([[0.25, 0.5], [0.75, 0.5]])
    dm = box.dm.clone()
    dm.createLabel("E")
    with pytest.raises(ValueError, match="labelled no facet"):
        _refuse_an_empty_or_partial_cut(dm, "E", 7, poly)
    dm = box.dm.clone()
    assert _label_edges_on_y(dm, "Half", 0.5, 0.25, 0.5) > 0
    with pytest.raises(ValueError, match="misses part of the trace"):
        _refuse_an_empty_or_partial_cut(dm, "Half", 7, poly)
    dm = box.dm.clone()
    assert _label_edges_on_y(dm, "Whole", 0.5, 0.25, 0.75) > 0
    _refuse_an_empty_or_partial_cut(dm, "Whole", 7, poly)
    # two pieces with a one-edge gap: every point of the trace is within half an
    # edge of the chain, so only the count of pieces sees the gap
    dm = box.dm.clone()
    _label_edges_on_y(dm, "Gap", 0.5, 0.25, 0.5)
    lab = dm.getLabel("Gap")
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    X = _coords(dm)
    eS, _ = dm.getDepthStratum(1)
    ends = _edge_vertices(dm)
    for e in np.flatnonzero((np.abs(X[ends[:, 0], 1] - 0.5) < 1e-9) & (np.abs(X[ends[:, 1], 1] - 0.5) < 1e-9)
                            & (np.minimum(X[ends[:, 0], 0], X[ends[:, 1], 0]) >= 7 / 12 - 1e-9)
                            & (np.maximum(X[ends[:, 0], 0], X[ends[:, 1], 0]) <= 0.75 + 1e-9)) + eS:
        lab.setValue(int(e), 7)
    with pytest.raises(ValueError, match="pieces"):
        _refuse_an_empty_or_partial_cut(dm, "Gap", 7, poly)

    # a chain whose end is not a tip's vertex: the tips' label marks x = 0.25 and
    # x = 2/3, the chain runs 0.25 to 0.75
    from underworld3.utilities.fault_split import _TIP_LABEL
    dm = box.dm.clone()
    _label_edges_on_y(dm, "Ends", 0.5, 0.25, 0.75)
    X = _coords(dm)
    vS, _ = dm.getDepthStratum(0)
    dm.createLabel(_TIP_LABEL)
    for x in (0.25, 2 / 3):
        v = int(np.argmin(np.linalg.norm(X - [x, 0.5], axis=1)))
        dm.getLabel(_TIP_LABEL).setValue(v + vS, 1)
    with pytest.raises(ValueError, match="does not end at the trace's tips"):
        _refuse_an_empty_or_partial_cut(dm, "Ends", 7, poly)

    # a turn's vertex off the chain: the turns' label marks a vertex a row above
    from underworld3.utilities.fault_split import _TURN_LABEL
    dm = box.dm.clone()
    _label_edges_on_y(dm, "Turn", 0.5, 0.25, 0.75)
    X = _coords(dm)
    vS, _ = dm.getDepthStratum(0)
    dm.createLabel(_TURN_LABEL)
    v = int(np.argmin(np.linalg.norm(X - [0.5, 0.5 + 1 / 12], axis=1)))
    dm.getLabel(_TURN_LABEL).setValue(v + vS, 1)
    with pytest.raises(ValueError, match="does not pass through the trace's turns"):
        _refuse_an_empty_or_partial_cut(dm, "Turn", 7, poly)


def test_a_label_named_like_a_slit_is_not_one(box):
    """Only the sides of a fault already split into the mesh are slits: a user's
    label that merely ends in 'Plus' once switched the chain checks off."""
    from underworld3.utilities.fault_split import _TIP_LABEL, _refuse_an_empty_or_partial_cut
    from underworld3.utilities.line_cut import _coords
    poly = np.array([[0.25, 0.5], [0.75, 0.5]])
    dm = box.dm.clone()
    _label_edges_on_y(dm, "Ends", 0.5, 0.25, 0.75)
    _label_edges_on_y(dm, "UserPlus", 0.5, 0.25, 0.75)
    X = _coords(dm)
    vS, _ = dm.getDepthStratum(0)
    dm.createLabel(_TIP_LABEL)
    for x in (0.25, 2 / 3):
        v = int(np.argmin(np.linalg.norm(X - [x, 0.5], axis=1)))
        dm.getLabel(_TIP_LABEL).setValue(v + vS, 1)
    with pytest.raises(ValueError, match="does not end at the trace's tips"):
        _refuse_an_empty_or_partial_cut(dm, "Ends", 7, poly)


def test_a_crossing_of_an_unrecorded_fault_is_named(box):
    """The sides of a fault this mesh does not record as split (a mesh read back
    from a file carries the labels, not the record): a chain cut in two there is
    refused as a crossing, not with advice to resample."""
    from underworld3.utilities.fault_split import _refuse_an_empty_or_partial_cut
    poly = np.array([[0.25, 0.5], [0.75, 0.5]])
    dm = box.dm.clone()
    # the first piece ends ON the old fault (x = 1/2), as a chain cut by its slit does
    _label_edges_on_y(dm, "Gap", 0.5, 0.25, 0.5)
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    X = _coords(dm)
    eS, _ = dm.getDepthStratum(1)
    ends = _edge_vertices(dm)
    lab = dm.getLabel("Gap")
    for e in np.flatnonzero((np.abs(X[ends[:, 0], 1] - 0.5) < 1e-9) & (np.abs(X[ends[:, 1], 1] - 0.5) < 1e-9)
                            & (np.minimum(X[ends[:, 0], 0], X[ends[:, 1], 0]) >= 7 / 12 - 1e-9)
                            & (np.maximum(X[ends[:, 0], 0], X[ends[:, 1], 0]) <= 0.75 + 1e-9)) + eS:
        lab.setValue(int(e), 7)
    # the old fault's two sides, on the vertical row of edges at x = 1/2 through the gap
    for side in ("OldPlus", "OldMinus"):
        dm.createLabel(side)
        on = ((np.abs(X[ends[:, 0], 0] - 0.5) < 1e-9) & (np.abs(X[ends[:, 1], 0] - 0.5) < 1e-9)
              & (np.minimum(X[ends[:, 0], 1], X[ends[:, 1], 1]) >= 0.25 - 1e-9)
              & (np.maximum(X[ends[:, 0], 1], X[ends[:, 1], 1]) <= 0.75 + 1e-9))
        for e in np.flatnonzero(on) + eS:
            dm.getLabel(side).setValue(int(e), 1)
    # the crossing leads, the piece count follows as its consequence
    with pytest.raises(ValueError, match=r"the cut along 'Gap' crosses or touches the sides "
                                         r"of an existing fault \('Old'\), and so it is in 2 pieces"):
        _refuse_an_empty_or_partial_cut(dm, "Gap", 7, poly)
