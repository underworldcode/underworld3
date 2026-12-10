"""The fault replay on a coarser add-on level cuts the trace resampled at that
level's own cell size, so a straight fault is split there.

``fault_mg.split_tail_levels`` replays the finest mesh's faults on each add-on
level with ``add_fault``. In 2-D, ``add_fault`` pulls a vertex onto every sample
of the trace. The finest trace is sampled at about the finest cell, so on a
level twice as coarse two or three vertices of one cell were pulled onto the
line: the cell went flat (refused as a flat cell; before the cut checked its
cells, its three edges were labelled and the chain "met itself at a
junction"), or the snapping inverted cells. Either way the level was left
welded, for a fault that is one straight segment.

The replay now hands ``add_fault`` the trace resampled at the level's cell
size, between the tips and the turns (more than 45 degrees), which it keeps.
A trace sampled no finer than the level is handed on unchanged.
"""
import warnings

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities import fault_mg
from underworld3.utilities.fault_split import _base_cell_size

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

H = 0.1


@pytest.fixture(scope="module")
def level():
    # an unstructured box: the regular box's cells line up with these traces
    # and split at any sampling
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=H, qdegree=2)


def _straight(angle_deg, offset, spacing, length=0.6):
    a = np.deg2rad(angle_deg)
    c = np.array([0.5 + offset, 0.5 + 0.7 * offset])
    s = np.arange(-length / 2, length / 2 + 1e-12, spacing)
    return c + s[:, None] * np.array([np.cos(a), np.sin(a)])


CASES = [(angle, offset) for angle in (5.0, 10.0, 15.0, 20.0) for offset in (0.0, 0.013)]


# split_tail_levels takes its levels as the add-on partition left them
# (partition=False): this plain box is not, so at np > 1 its trace crosses an
# ordinary rank seam and the replay is refused there by design. The parallel
# route, through add_fault's partition, is
# tests/parallel/test_0913_addon_replay_splits_the_levels_parallel.py.
@pytest.mark.skipif(uw.mpi.size > 1, reason="the level is not add-on partitioned; "
                    "see test_0913_addon_replay_splits_the_levels_parallel")
def test_a_straight_trace_sampled_at_half_a_cell_is_split_on_the_level(level):
    welded = []
    for angle, offset in CASES:
        P = _straight(angle, offset, 0.5 * H)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            out = fault_mg.split_tail_levels([level], [("line", "F", P)])
        stayed = [str(w.message) for w in got if "could not be carried" in str(w.message)]
        names = {b.name for b in out[0].boundaries}
        if stayed or out[0] is level or "FPlus" not in names:
            welded.append((angle, offset, stayed[:1]))
    assert not welded, f"levels left welded for a straight trace: {welded}"


def test_the_resampled_trace_keeps_tips_and_turns_and_lies_on_the_trace(level):
    # an L-shaped trace sampled at a quarter cell: a 90-degree turn in the middle
    leg = np.arange(0.0, 0.3 + 1e-12, 0.25 * H)
    P = np.vstack([np.column_stack([0.3 + leg, np.full_like(leg, 0.35)]),
                   np.column_stack([np.full_like(leg[1:], 0.6), 0.35 + leg[1:]])])
    Q = fault_mg._resample_for_level(level.dm, P)
    turn = P[len(leg) - 1]
    assert np.array_equal(Q[0], P[0]) and np.array_equal(Q[-1], P[-1])
    assert any(np.array_equal(q, turn) for q in Q)
    assert len(Q) < len(P)
    # every sample on the trace (one of its two legs), to round-off
    on_first = np.abs(Q[:, 1] - 0.35) < 1e-12
    on_second = np.abs(Q[:, 0] - 0.6) < 1e-12
    assert np.all(on_first | on_second)
    # no two consecutive samples closer than the level's cell there
    h = _base_cell_size(level.dm, Q)
    gaps = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    assert np.all(gaps >= np.minimum(h[:-1], h[1:]) * (1 - 1e-12))


def test_a_trace_no_finer_than_the_level_is_handed_on_unchanged(level):
    for P in (np.array([[0.3, 0.45], [0.7, 0.55]]), _straight(10.0, 0.0, 2.0 * H)):
        Q = fault_mg._resample_for_level(level.dm, P)
        assert Q is P or np.array_equal(Q, P)
