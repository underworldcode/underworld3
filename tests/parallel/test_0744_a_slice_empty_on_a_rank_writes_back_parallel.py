"""A slice of ``.array`` that is empty on some ranks writes back on every rank.

A slice of a variable's ``.array`` writes back through the variable when it is
modified (UNFILED 106). The write-back is collective (it packs the data to
PETSc, an Allreduce), and it ran only where the modified array shared memory
with the slice; for a slice that is empty on a rank, numpy reports no shared
memory, so that rank skipped the write-back and the others waited in the
Allreduce: a deadlock, bare and inside ``uw.synchronised_array_update``.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0744_a_slice_empty_on_a_rank_writes_back_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_0744_a_slice_empty_on_a_rank_writes_back_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]

q = uw.quantity


@pytest.fixture(params=[(4, 4), (2, 2)], ids=["4x4", "2x2"])
def temperature(request):
    """A 2x2 mesh at np 3 leaves a rank with no nodes at all."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"), temperature=q(1000, "K"))
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=request.param, minCoords=(q(0, "km"), q(0, "km")),
        maxCoords=(q(1000, "km"), q(1000, "km")))
    T = uw.discretisation.MeshVariable("T_esl", mesh, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    yield T
    uw.reset_default_model()


def _empty_on_rank_0(T):
    """The first two local nodes, except on rank 0, where it is empty."""
    local = np.asarray(T.data).shape[0]
    return slice(0, 0) if uw.mpi.rank == 0 else slice(0, min(2, local))


def _check(T):
    data = np.asarray(T.data).ravel()
    if uw.mpi.rank != 0 and data.size:
        assert data[:2] == pytest.approx(0.8)            # 800 K, non-dimensional
    if uw.mpi.rank == 0 and data.size:
        assert data[0] == pytest.approx(0.5)             # untouched


def test_a_slice_empty_on_one_rank_writes_back(temperature):
    T = temperature
    v = T.array[_empty_on_rank_0(T)]
    v[...] = q(800, "K")
    _check(T)


def test_a_slice_empty_on_one_rank_writes_back_in_a_synchronised_update(temperature):
    T = temperature
    with uw.synchronised_array_update():
        v = T.array[_empty_on_rank_0(T)]
        v[...] = q(800, "K")
    _check(T)


def test_a_whole_slice_on_a_rank_with_no_nodes(temperature):
    """T.array[:] is empty on a rank that holds no nodes (2x2 at np 3)."""
    T = temperature
    v = T.array[:]
    v[...] = q(800, "K")
    data = np.asarray(T.data).ravel()
    assert np.allclose(data, 0.8)
