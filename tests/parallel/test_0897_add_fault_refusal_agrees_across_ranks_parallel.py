"""add_fault's empty-or-partial refusal in parallel (UNFILED 68).

The refusal is collective: every count and distance is reduced, the cell size is
taken from the k nearest owned base-mesh edges gathered over the ranks, and the
chain's pieces are joined at global vertex numbers over the gathered labelled
edges. So every rank raises the same message or none does, and a chain that
crosses a partition seam counts as one piece.

What is asserted, at any rank count:

* the traces of tests/test_0897 are added on every rank, including the three
  whose first tip once lost its vertex;
* a chain labelled by hand along y = 0.5 across most of the distributed box is
  one piece and passes; the same chain with one edge left out is refused as two
  pieces on every rank.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0897_add_fault_refusal_agrees_across_ranks_parallel.py
    mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_0897_add_fault_refusal_agrees_across_ranks_parallel.py
"""
import numpy as np
import pytest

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


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("k, ds", [(3, 0.3), (4, 0.3), (4, 0.5), (0, 1.0)],
                         ids=["was_empty", "was_short", "tip_shared", "whole"])
def test_a_cut_is_added_alike_on_every_rank(box, k, ds, layout):
    # the first three once lost a tip's vertex to the next sample (see test_0897)
    out = _same_everywhere(_outcome(lambda: box.add_fault(("F", _trace(k, ds)), **LAYOUTS[layout])))
    assert out == "passed"


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_kink_is_added_alike_on_every_rank(box, layout):
    # its turn once lost its vertex to the next sample (see test_0897)
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).parents[1] / "test_0897_add_fault_refuses_an_empty_or_partial_cut.py"
    spec = importlib.util.spec_from_file_location("t0897", path)
    t0897 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0897)
    assert _same_everywhere(_outcome(lambda: box.add_fault(("F", t0897.KINK120), **LAYOUTS[layout]))) == "passed"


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


def test_a_stray_end_on_a_seam_is_refused(box):
    # a chain across the distributed box whose far end is not a tip's vertex: an
    # edge on a seam is held by two ranks, and counted twice its ends looked
    # interior, so the stray end was accepted on most layouts (Linux workstation
    # review). The edges are counted once now.
    from underworld3.utilities.fault_split import _TIP_LABEL, _refuse_an_empty_or_partial_cut
    from underworld3.utilities.line_cut import _coords
    poly = np.array([[1 / 12, 0.5], [11 / 12, 0.5]])
    dm = box.dm.clone()
    _label_on_y(dm, "Stray", 0.5, [(1 / 12, 11 / 12)])
    X = _coords(dm)
    vS, _ = dm.getDepthStratum(0)
    dm.createLabel(_TIP_LABEL)
    for x in (1 / 12, 6 / 12):          # the far tip is NOT at the chain's end
        hit = np.flatnonzero(np.all(np.abs(X - [x, 0.5]) < 1e-9, axis=1))
        for v in hit:
            dm.getLabel(_TIP_LABEL).setValue(int(v) + vS, 1)
    out = _same_everywhere(_outcome(lambda: _refuse_an_empty_or_partial_cut(dm, "Stray", 7, poly)))
    assert "does not end at the trace's tips" in out
