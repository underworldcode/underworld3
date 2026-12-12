"""A fault traced at one sample per finest cell is cut on every level (#1352).

``Mesh.add_fault`` pulls a mesh vertex onto every sample of a 2-D trace
(``line_cut.pull_vertex_onto``), then cuts along the trace. At one sample per
cell, three consecutive samples of a straight trace can take the three corners
of one cell. That cell is then flat: its corners lie on one line, its area is
about 1e-19, and the cut refuses the mesh as inverted or flat. On an arc the
same pull inverts a cell. Measured on development, through this route: all six
straight traces below and the three arcs failed the finest cut at one sample
per cell; at one and a half cells per sample the straight trace at 20 degrees
with the offset failed the finest cut, and the arc of span 120 degrees failed
the replay on its add-on level, which stayed welded.

This test asserts that ``add_fault`` cuts each trace, that the finest level
carries the fault's two sides, and that every add-on level does too, with no
"could not be carried" warning. It goes through the public route (an adapt
child, the add-on partition at np > 1, the cut, the replay), as the fault is
built in practice.

The file carries no ``mpi(min_size=2)`` mark: at np 1 it checks the serial
cut, and in the parallel batches the cut through the add-on partition.

    python -m pytest tests/parallel/test_1352_add_fault_cut_at_one_sample_per_cell_parallel.py
    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1352_add_fault_cut_at_one_sample_per_cell_parallel.py
"""
import warnings

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.fault_mg import addon_level_indices

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b, pytest.mark.timeout(900)]

H_FINE = 0.05 / 4      # the child's finest cell near the trace


def _straight(angle_deg, offset, spacing, length=0.6):
    a = np.deg2rad(angle_deg)
    c = np.array([0.5 + offset, 0.5 + 0.7 * offset])
    s = np.arange(-length / 2, length / 2 + 1e-12, spacing)
    return c + s[:, None] * np.array([np.cos(a), np.sin(a)])


def _arc(span_deg, spacing, radius=0.45):
    # centred below the box, so the arc crosses its middle bowed upwards
    centre = np.array([0.5, 0.5 - radius])
    n = int(np.ceil(np.deg2rad(span_deg) * radius / spacing))
    t = np.deg2rad(90.0) + np.linspace(-0.5, 0.5, n + 1) * np.deg2rad(span_deg)
    return centre + radius * np.column_stack([np.cos(t), np.sin(t)])


CASES = ([pytest.param(_straight(a, o, H_FINE), id=f"straight-{a:g}-{o:g}-one-cell")
          for a in (10.0, 15.0, 20.0) for o in (0.0, 0.013)]
         + [pytest.param(_arc(s, H_FINE), id=f"arc-{s:g}-one-cell")
            for s in (60.0, 90.0, 120.0)]
         + [pytest.param(_straight(20.0, 0.013, 1.5 * H_FINE),
                         id="straight-20-0.013-one-and-a-half-cells"),
            pytest.param(_arc(120.0, 1.5 * H_FINE), id="arc-120-one-and-a-half-cells")])


@pytest.mark.parametrize("trace", CASES)
def test_every_level_is_cut(trace):
    base = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=2)
    pts = np.column_stack([trace, np.zeros(len(trace))])
    guide = uw.meshing.Surface("guide_1352", base, pts)
    guide.discretize()
    child = base.adapt(guide.refinement_metric_function(
        h_near=H_FINE, h_far=0.05, width=0.08, profile="linear"), max_levels=2)

    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        mesh = child.add_fault([("F", trace)])

    names = {b.name for b in mesh.boundaries}
    assert {"FPlus", "FMinus"} <= names, f"the finest level was not split: {sorted(names)}"
    carried = [str(w.message) for w in got if "could not be carried" in str(w.message)]
    tail = list(mesh._custom_mg_coarse_meshes)
    idx = addon_level_indices(tail)
    assert idx, "the adapt made no add-on level: the replay was never tried"
    welded = [k for k in idx if "FPlus" not in {b.name for b in tail[k].boundaries}]
    assert not carried and not welded, (
        f"add-on levels {welded} of {idx} left welded on rank {uw.mpi.rank}: {carried[:1]}")
