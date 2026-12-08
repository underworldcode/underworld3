"""A fault cut into an adapt child is split on every add-on level, at any rank count.

``Mesh.add_fault`` on an adapt child partitions the child and its add-on levels
once (``addon_partition.partition_addon`` with ``mark_polylines``: every vertex
within one cell diameter of the trace, on each level at its own resolution),
cuts the finest, and replays the fault on each add-on level with
``fault_mg.split_tail_levels``. The replay cuts the trace resampled at the
level's cell size (test_0913_addon_replay_resamples_the_trace), and it takes
the level as partitioned (``partition=False``).

The trace here is sampled at one and a half of the child's finest cells, so
on the add-on level (about twice as coarse) it is sampled at under a cell: the
case the resampling fixes. This test asserts that every add-on level comes
back split, with no "could not be carried" warning, for seven straight
traces (four shallow angles, two offsets) and for a circular arc. Before the
resampling, five of the eight were left welded, serially.

On an arc the resampled chord leaves the trace by its sag,
h^2 / (8 R), about 1e-4 here. A cell the chord crosses has its corners within
a cell diameter plus that sag of the trace; ``mark_polylines`` marks one
diameter, and the partition grows the marked star by a layer of cells
(``layers=1``), which holds the rest.

Two fixtures are left out because the snapping inverts a cell, a separate
cause: at 20 degrees with the offset the finest cut itself, and on an arc of
radius 0.45 the coarse level's replay (that level stays welded, serially too).
This test is about the replay through the add-on partition, not the snap.

The file carries no ``mpi(min_size=2)`` mark: at np 1 it checks the serial
baseline, and in the parallel batches the partition.

    python -m pytest tests/parallel/test_0913_addon_replay_splits_the_levels_parallel.py
    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0913_addon_replay_splits_the_levels_parallel.py
"""
import warnings

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.fault_mg import addon_level_indices

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b, pytest.mark.timeout(900)]

H_FINE = 0.05 / 4      # the child's finest cell near the trace
SPACING = 1.5 * H_FINE


def _straight(angle_deg, offset, length=0.6):
    a = np.deg2rad(angle_deg)
    c = np.array([0.5 + offset, 0.5 + 0.7 * offset])
    s = np.arange(-length / 2, length / 2 + 1e-12, SPACING)
    return c + s[:, None] * np.array([np.cos(a), np.sin(a)])


def _arc(radius=0.9, span_deg=35.0):
    # centred below the box, so the arc crosses its middle bowed upwards
    centre = np.array([0.5, 0.5 - radius])
    n = int(np.ceil(np.deg2rad(span_deg) * radius / SPACING))
    t = np.deg2rad(90.0) + np.linspace(-0.5, 0.5, n + 1) * np.deg2rad(span_deg)
    return centre + radius * np.column_stack([np.cos(t), np.sin(t)])


CASES = ([pytest.param(_straight(a, o), id=f"straight-{a:g}-{o:g}")
          for a in (5.0, 10.0, 15.0, 20.0) for o in (0.0, 0.013) if (a, o) != (20.0, 0.013)]
         + [pytest.param(_arc(), id="arc")])


@pytest.mark.parametrize("trace", CASES)
def test_every_addon_level_is_split(trace):
    base = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=2)
    pts = np.column_stack([trace, np.zeros(len(trace))])
    guide = uw.meshing.Surface("guide_0913", base, pts)
    guide.discretize()
    child = base.adapt(guide.refinement_metric_function(
        h_near=H_FINE, h_far=0.05, width=0.08, profile="linear"), max_levels=2)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        mesh = child.add_fault([("F", trace)])
    carried = [str(w.message) for w in got if "could not be carried" in str(w.message)]
    tail = list(mesh._custom_mg_coarse_meshes)
    idx = addon_level_indices(tail)
    assert idx, "the adapt made no add-on level: the replay was never tried"
    welded = [k for k in idx if "FPlus" not in {b.name for b in tail[k].boundaries}]
    assert not carried and not welded, (
        f"add-on levels {welded} of {idx} left welded on rank {uw.mpi.rank}: {carried[:1]}")
