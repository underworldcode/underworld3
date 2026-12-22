"""The split-fault stress-history guard (#871, #1314) at np >= 2: every rank takes
the same decision, refuses together, and the default discontinuous store solves; the
faulted-mesh notice takes its decisions together.

Run:
    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1107_stress_history_fault_guard_parallel.py
"""
import os
import sys

import numpy as np
import pytest

import underworld3 as uw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_1107_stress_history_fault_guard import faulted_box, ve_stokes  # noqa: E402

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.timeout(300)]


@pytest.mark.mpi(min_size=2)
def test_every_rank_defaults_to_the_discontinuous_store_and_solves():
    uw.reset_default_model()
    stokes = ve_stokes(faulted_box())
    history = stokes.Unknowns.DFDt
    kinds = uw.mpi.comm.allgather((type(history).__name__, history.transport_on_update,
                                   history.psi_star[0].continuous))
    assert set(kinds) == {("EulerianSUPG", False, False)}
    stokes.solve(timestep=0.1)
    local = np.asarray(stokes.Unknowns.DFDt.psi_star[0].data)
    peak = uw.mpi.comm.allreduce(float(np.abs(local).max()) if local.size else 0.0, op=uw.MPI.MAX)
    assert np.isfinite(peak) and peak > 1.0e-3


@pytest.mark.mpi(min_size=2)
def test_every_rank_refuses_a_tracing_history():
    uw.reset_default_model()
    refused = 0
    try:
        ve_stokes(faulted_box(), "semi_lagrangian")
    except ValueError as err:
        refused = int("#871" in str(err))
    assert uw.mpi.comm.allreduce(refused, op=uw.MPI.MIN) == 1


@pytest.mark.mpi(min_size=2)
def test_every_rank_refuses_when_only_one_rank_holds_the_fault_record():
    """The decision is a MAX over ranks: a rank whose fault record is empty
    still refuses with the rest."""
    uw.reset_default_model()
    mesh = faulted_box()
    if uw.mpi.rank != 0:
        mesh._fault_point_pairs = {}
    refused = 0
    try:
        ve_stokes(mesh, "semi_lagrangian", fault_bc=False)
    except ValueError as err:
        refused = int("#871" in str(err))
    assert uw.mpi.comm.allreduce(refused, op=uw.MPI.MIN) == 1


@pytest.mark.mpi(min_size=2)
def test_every_rank_refuses_the_continuous_store():
    uw.reset_default_model()
    refused = 0
    try:
        ve_stokes(faulted_box(), "eulerian")
    except ValueError as err:
        refused = int("#1314" in str(err))
    assert uw.mpi.comm.allreduce(refused, op=uw.MPI.MIN) == 1


@pytest.mark.mpi(min_size=2)
def test_every_rank_builds_the_discontinuous_store_when_only_one_rank_holds_the_fault_record():
    """The store's continuity follows the reduced decision, not the rank's own record."""
    uw.reset_default_model()
    mesh = faulted_box()
    if uw.mpi.rank != 0:
        mesh._fault_point_pairs = {}
    history = ve_stokes(mesh, fault_bc=False).Unknowns.DFDt
    kinds = uw.mpi.comm.allgather((history.transport_on_update, history.psi_star[0].continuous))
    assert set(kinds) == {(False, False)}


# The notice reads the cell sizes through a sub-DM, which is collective, so its
# decisions are reduced over the ranks first. A count sized for another mesh on one
# rank only stands in for a vector that changed size there alone.

@pytest.mark.mpi(min_size=2)
def test_the_notice_restarts_on_every_rank_when_one_rank_changes_size():
    uw.reset_default_model()
    stokes = ve_stokes(faulted_box())
    stokes.solve(timestep=1.0e-3)
    if uw.mpi.rank == 0:
        stokes._net_displacement = np.zeros((3, 2))
    stokes.solve(timestep=1.0e-3)
    rows = stokes.u.vec.array.size // 2
    shapes = uw.mpi.comm.allgather(stokes._net_displacement.shape == (rows, 2))
    assert all(shapes)


@pytest.mark.mpi(min_size=2)
def test_the_notice_waits_on_every_rank_when_one_rank_has_no_step():
    uw.reset_default_model()
    stokes = ve_stokes(faulted_box())
    stokes.solve(timestep=1.0e-3)
    held = stokes._net_displacement.copy()
    if uw.mpi.rank == 0:
        stokes.DFDt._dt = None
    stokes._notice_material_moved_off_the_store()
    unchanged = uw.mpi.comm.allgather(bool(np.array_equal(stokes._net_displacement, held)))
    assert all(unchanged)
