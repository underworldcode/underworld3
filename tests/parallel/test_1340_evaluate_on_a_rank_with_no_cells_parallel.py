"""``uw.function.evaluate`` on a rank with no cells returns NaN for its points
(UNFILED 140).

``evaluate`` is rank-local: a point this rank cannot locate is flagged and
answered by extrapolation, with a warning. A rank that holds cells extrapolates
from its nearest cell, which is documented and stays. A rank that holds no cells
has nothing to extrapolate from, and returned exactly 0.0 for every flagged
point: a value that reads as a real zero. It now returns NaN there, and still
warns.

A 2 x 2 quad mesh at np 3 leaves one rank with no cells. The field 1 + x + y is
never zero, so a 0.0 is not an answer.
"""
import warnings

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(300)]


def test_a_rank_with_no_cells_answers_nan_and_warns():
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    cells = uw.mpi.comm.allgather(mesh.dm.getHeightStratum(0)[1] - mesh.dm.getHeightStratum(0)[0])
    if 0 not in cells:
        pytest.skip(f"no rank is empty at np {uw.mpi.size}: cells per rank {cells}")
    T = uw.discretisation.MeshVariable("T1340", mesh, 1, degree=1)
    c = np.asarray(T.coords).reshape(-1, 2)
    T.array[:, 0, 0] = 1.0 + c[:, 0] + c[:, 1]          # collective: every rank assigns
    points = np.array([[0.25, 0.25], [0.75, 0.25], [0.5, 0.75]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = np.asarray(uw.function.evaluate(T.sym[0], points)).reshape(-1)
    warned = any("extrapolat" in str(w.message).lower() for w in caught)
    empty = cells[uw.mpi.rank] == 0
    # gathered first, asserted after: a rank failing alone must not leave the
    # others waiting in a collective
    rows = uw.mpi.comm.allgather((bool(empty), values.tolist(), bool(warned)))
    for rank, (is_empty, vals, did_warn) in enumerate(rows):
        vals = np.asarray(vals)
        if is_empty:
            assert np.isnan(vals).all(), (rank, vals)      # 0.0 on development
            assert did_warn, (rank, "no warning")
        else:
            assert np.isfinite(vals).all(), (rank, vals)   # extrapolation, as before


def test_a_field_plus_a_coordinate_is_nan_on_a_rank_with_no_cells():
    """T + x mixes a field with a coordinate: the empty rank still has nothing
    to extrapolate T from, so the sum is NaN there, not x."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    cells = uw.mpi.comm.allgather(mesh.dm.getHeightStratum(0)[1] - mesh.dm.getHeightStratum(0)[0])
    if 0 not in cells:
        pytest.skip(f"no rank is empty at np {uw.mpi.size}: cells per rank {cells}")
    T = uw.discretisation.MeshVariable("T1340b", mesh, 1, degree=1)
    c = np.asarray(T.coords).reshape(-1, 2)
    T.array[:, 0, 0] = 1.0 + c[:, 0] + c[:, 1]          # collective: every rank assigns
    x, _y = mesh.X
    points = np.array([[0.25, 0.25], [0.75, 0.25], [0.5, 0.75]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = np.asarray(uw.function.evaluate(T.sym[0] + x, points)).reshape(-1)
    rows = uw.mpi.comm.allgather((cells[uw.mpi.rank] == 0, values.tolist()))
    for rank, (is_empty, vals) in enumerate(rows):
        vals = np.asarray(vals)
        if is_empty:
            assert np.isnan(vals).all(), (rank, vals)
        else:
            assert np.isfinite(vals).all(), (rank, vals)
