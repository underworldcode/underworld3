"""A refined BoxInternalBoundary labels every level on every rank (#1490).

The serial file's checks, run in parallel: each rank's points of every level hold
the labels a labelling of that level gives, and a Stokes solve with geometric
multigrid converges with the walls held (error 63 on every rank before).
"""

import importlib.util
from pathlib import Path

import pytest

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(600)]

_spec = importlib.util.spec_from_file_location(
    "levels_0869",
    Path(__file__).resolve().parents[1] / "test_0869_refined_box_internal_boundary_level_labels.py")
levels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(levels)


@pytest.mark.parametrize("kind", ["simplex", "quad", "3d", "3d-morton", "3d-file"])
def test_every_level_carries_the_labels_on_every_rank(kind):
    assert levels.every_level_faults(levels.box(kind, 1)) == []


@pytest.mark.parametrize("kind", ["simplex", "quad", "3d", "3d-morton", "3d-file"])
def test_geometric_multigrid_solves_on_every_rank(kind):
    reason, wall_v, v_max = levels.fmg_stokes(levels.box(kind, 1))
    assert reason > 0, f"Stokes did not converge (reason {reason})"
    assert v_max > 1e-6, "the solve moved nothing: the check measures nothing"
    assert wall_v == 0.0, f"the walls moved by {wall_v}"
