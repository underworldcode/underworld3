"""add_fault's empty-or-partial refusal in parallel (UNFILED 68).

The refusal is collective: every count and distance is reduced, the cell size is
taken from the k nearest owned base-mesh edges gathered over the ranks, and the
chain's pieces are joined at global vertex numbers over the gathered labelled
edges. So every rank raises the same message or none does, and a chain that
crosses a partition seam counts as one piece.

What is asserted, at any rank count, with add_fault both gathered onto one rank
(the add-on partition) and distributed (cut across the seams):

* every rank reaches the same outcome and the same message;
* gathered, the traces of tests/test_0897 are added, including the three whose
  first tip once lost its vertex, both tips are vertices of the fault on some
  rank, and a 120-degree kink keeps its turn. Distributed, most of these traces
  run along a partition seam somewhere and the split across the seams refuses
  them first, so for those cases the distributed layout checks only that the
  ranks agree; where one is added, its tips and turn are checked as gathered;
* a chain labelled by hand along y = 0.5 across most of the distributed box is
  one piece and passes; the same chain with one edge left out is refused as two
  pieces on every rank;
* a chain whose stray end lies on an edge held by two ranks is refused.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0897_add_fault_refusal_agrees_across_ranks_parallel.py
    mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_0897_add_fault_refusal_agrees_across_ranks_parallel.py
"""
import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(900)]

H = 1 / 12


def _trace(k, ds):
    # the generator of tests/test_0897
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


def _outcome(fn):
    # any exception, so every rank still reaches the gather below
    try:
        fn()
        return "passed"
    except Exception as e:      # noqa: BLE001 - compared across the ranks
        return f"{type(e).__name__}: {e}"


def _same_everywhere(outcome):
    every = uw.mpi.comm.allgather(outcome)
    assert all(o == every[0] for o in every), every
    return every[0]


# the add-on partition gathers a fault's neighbourhood onto one rank; without it,
# and cut across the seams, the chain is distributed
LAYOUTS = {"addon": {}, "distributed": {"partition": False, "across_seams": True}}


# distributed, a chain that runs ALONG a seam is refused by the split across the
# seams (it needs the seam transversal to the fault); the ranks must still agree
SEAM_ALONG = "a fault facet lies ON the partition seam"


def _added_or_along_a_seam(out, layout):
    assert out == "passed" or (layout == "distributed" and SEAM_ALONG in out), out


def _on_the_chain(m2, points):
    """For each point, whether it is a vertex of the fault's Plus chain on some
    rank: reduced, so the same answer on every rank."""
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    dm = m2.dm
    X = _coords(dm)
    ends = _edge_vertices(dm)
    eS, _ = dm.getDepthStratum(1)
    b = [bb for bb in m2.boundaries if bb.name == "FPlus"][0]
    lab = dm.getLabel("FPlus")
    mine = np.zeros(len(points), dtype=np.int64)
    if lab is not None and lab.getStratumSize(b.value):
        mk = np.asarray(lab.getStratumIS(b.value).getIndices()) - eS
        mk = mk[(mk >= 0) & (mk < len(ends))]
        V = X[np.unique(ends[mk].ravel())]
        if len(V):
            mine = np.array([int(np.linalg.norm(V - p, axis=1).min() < 1e-12) for p in points])
    uw.mpi.comm.Allreduce(MPI.IN_PLACE, mine, op=MPI.MAX)
    return mine.tolist()


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("k, ds", [(3, 0.3), (4, 0.3), (4, 0.5), (0, 1.0)],
                         ids=["was_empty", "was_short", "tip_shared", "whole"])
def test_a_cut_is_added_alike_on_every_rank(box, k, ds, layout):
    # the first three once lost a tip's vertex to the next sample (see test_0897):
    # added, both tips must be vertices of the fault
    Q = _trace(k, ds)
    held = {}

    def add():
        held["mesh"] = box.add_fault(("F", Q), **LAYOUTS[layout])

    out = _same_everywhere(_outcome(add))
    _added_or_along_a_seam(out, layout)
    if out == "passed":
        assert _on_the_chain(held["mesh"], [Q[0], Q[-1]]) == [1, 1]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_kink_keeps_its_turn_on_every_rank(box, layout):
    # its turn once lost its vertex to the next sample (see test_0897): the turn
    # must be a vertex of the chain, wherever the chain's vertices are held
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).parents[1] / "test_0897_add_fault_refuses_an_empty_or_partial_cut.py"
    spec = importlib.util.spec_from_file_location("t0897", path)
    t0897 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0897)
    Q = t0897.KINK120
    held = {}

    def add():
        held["mesh"] = box.add_fault(("F", Q), **LAYOUTS[layout])

    out = _same_everywhere(_outcome(add))
    _added_or_along_a_seam(out, layout)
    if out != "passed":
        return
    assert _on_the_chain(held["mesh"], [Q[5]]) == [1]


def _label_on_y(dm, name, y, spans):
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    X = _coords(dm)
    eS, _ = dm.getDepthStratum(1)
    ends = _edge_vertices(dm)
    lo = np.minimum(X[ends[:, 0], 0], X[ends[:, 1], 0])
    hi = np.maximum(X[ends[:, 0], 0], X[ends[:, 1], 0])
    on = (np.abs(X[ends[:, 0], 1] - y) < 1e-9) & (np.abs(X[ends[:, 1], 1] - y) < 1e-9)
    keep = np.zeros(len(ends), dtype=bool)
    for x0, x1 in spans:
        keep |= on & (lo >= x0 - 1e-9) & (hi <= x1 + 1e-9)
    dm.createLabel(name)
    lab = dm.getLabel(name)
    for e in np.flatnonzero(keep) + eS:
        lab.setValue(int(e), 7)


def test_a_chain_across_the_seams_is_one_piece(box):
    from underworld3.utilities.fault_split import _refuse_an_empty_or_partial_cut
    poly = np.array([[1 / 12, 0.5], [11 / 12, 0.5]])
    dm = box.dm.clone()
    _label_on_y(dm, "Whole", 0.5, [(1 / 12, 11 / 12)])
    assert _same_everywhere(_outcome(lambda: _refuse_an_empty_or_partial_cut(dm, "Whole", 7, poly))) == "passed"
    dm = box.dm.clone()
    _label_on_y(dm, "Gap", 0.5, [(1 / 12, 6 / 12), (7 / 12, 11 / 12)])
    out = _same_everywhere(_outcome(lambda: _refuse_an_empty_or_partial_cut(dm, "Gap", 7, poly)))
    assert "is in 2 pieces" in out


def _a_seam_edge_on_a_row(dm):
    """A row y = k/12 and an edge of it held by two ranks (a ghost on one of
    them), from the actual partition; the same answer on every rank."""
    from underworld3.utilities.line_cut import _coords, _edge_vertices
    if uw.mpi.size == 1:
        return None
    X = _coords(dm)
    ends = _edge_vertices(dm)
    eS, eE = dm.getDepthStratum(1)
    _nroots, leaves, _remote = dm.getPointSF().getGraph()
    ghost = {int(p) - eS for p in (leaves if leaves is not None else []) if eS <= int(p) < eE}
    mine = []
    for e in sorted(ghost):
        a, c = X[ends[e, 0]], X[ends[e, 1]]
        if abs(a[1] - c[1]) < 1e-9 and 2 / 12 - 1e-9 < a[1] < 10 / 12 + 1e-9:
            lo, hi = sorted((float(a[0]), float(c[0])))
            if lo > 3 / 12 - 1e-9 and hi < 11 / 12 + 1e-9:
                mine.append((float(a[1]), lo, hi))
    every = sorted({t for found in uw.mpi.comm.allgather(mine) for t in found})
    return every[0] if every else None


def test_a_stray_end_on_a_seam_is_refused(box):
    # a chain whose far end is not a tip's vertex, ending on an edge the
    # partition gives to two ranks: counted twice, that edge's ends looked
    # interior and the stray end was accepted (0006, Linux workstation review)
    from underworld3.utilities.fault_split import _TIP_LABEL, _refuse_an_empty_or_partial_cut
    from underworld3.utilities.line_cut import _coords
    found = _a_seam_edge_on_a_row(box.dm)
    if found is None:
        pytest.skip("no row edge lies on a seam in this partition")
    y, _lo, hi = found
    poly = np.array([[1 / 12, y], [hi, y]])
    dm = box.dm.clone()
    _label_on_y(dm, "Stray", y, [(1 / 12, hi)])
    X = _coords(dm)
    vS, _ = dm.getDepthStratum(0)
    dm.createLabel(_TIP_LABEL)
    for x in (1 / 12, 2 / 12):          # the far end (on the seam edge) is NOT a tip
        for v in np.flatnonzero(np.all(np.abs(X - [x, y]) < 1e-9, axis=1)):
            dm.getLabel(_TIP_LABEL).setValue(int(v) + vS, 1)
    out = _same_everywhere(_outcome(lambda: _refuse_an_empty_or_partial_cut(dm, "Stray", 7, poly)))
    assert "does not end at the trace's tips" in out
