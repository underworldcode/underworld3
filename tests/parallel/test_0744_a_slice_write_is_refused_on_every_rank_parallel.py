"""A write into a held converted slice of ``.array`` is refused on every rank,
with no hang; one into a held view of the stored numbers lands, rank-local.

With units, a slice of a variable's ``.array`` is a converted copy, so a write
into it is refused with a hint to write through the variable (#1332). The
refusal is local: no rank waits for another, also where the slice is empty on a
rank, bare or inside ``uw.synchronised_array_update``. Writing through the
variable, ``T.array[sel] *= 2``, is collective and works with ``sel`` empty on a
rank.

    python scripts/mpi_supervisor.py --silence 60 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0744_a_slice_write_is_refused_on_every_rank_parallel.py
    python scripts/mpi_supervisor.py --silence 60 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_0744_a_slice_write_is_refused_on_every_rank_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]

q = uw.quantity
_HINT = "write through the variable"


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


def _unchanged(T):
    assert np.allclose(np.asarray(T.data).ravel(), 0.5)  # 500 K, non-dimensional


def test_a_write_into_a_slice_empty_on_one_rank_is_refused(temperature):
    T = temperature
    v = T.array[_empty_on_rank_0(T)]
    with pytest.raises(ValueError, match=_HINT):
        v[...] = q(800, "K")
    _unchanged(T)


def test_the_refusal_inside_a_synchronised_update(temperature):
    T = temperature
    with pytest.raises(ValueError, match=_HINT):
        with uw.synchronised_array_update():
            v = T.array[_empty_on_rank_0(T)]
            v[...] = q(800, "K")
    _unchanged(T)


def test_a_whole_slice_on_a_rank_with_no_nodes_is_refused(temperature):
    """T.array[:] is empty on a rank that holds no nodes (2x2 at np 3)."""
    T = temperature
    v = T.array[:]
    with pytest.raises(ValueError, match=_HINT):
        v[...] = q(800, "K")
    _unchanged(T)


def test_an_augmented_write_through_the_variable_empty_on_one_rank(temperature):
    T = temperature
    sel = _empty_on_rank_0(T)
    T.array[sel] *= 2
    data = np.asarray(T.data).ravel()
    # The doubled rows this rank owns are 1000 K. A doubled row this rank holds
    # as a ghost is a copy of a node another rank owns and, once synchronised,
    # holds that owner's value (0.5 if the owner is rank 0, which wrote nothing),
    # so only owned rows are judged (at np 4 one rank's second local row was a ghost).
    from mpi4py import MPI
    owned = np.asarray(getattr(T, "_base_var", T)._owned_row_mask(), dtype=bool)          # collective
    doubled = np.zeros(data.size, dtype=bool)
    doubled[sel] = True
    mine = owned & doubled
    checked = uw.mpi.comm.allreduce(int(np.count_nonzero(mine)), op=MPI.SUM)
    assert uw.mpi.size == 1 or checked > 0, "no doubled row is owned by its writer: nothing checked"
    ok = bool(np.allclose(data[mine], 1.0))                       # 1000 K, non-dimensional
    assert uw.mpi.comm.allreduce(ok, op=MPI.LAND), (uw.mpi.rank, data[mine])
    # every value is the old or the doubled one: a node rank 0 shares with a
    # rank that doubled it is doubled there too (ghost update)
    assert np.all(np.isclose(data, 0.5) | np.isclose(data, 1.0))


@pytest.fixture(params=[(4, 4), (2, 2)], ids=["4x4", "2x2"])
def si_temperature(request):
    """Without references a K field is stored as shown: a slice is a view."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=request.param, minCoords=(q(0, "km"), q(0, "km")),
        maxCoords=(q(1000, "km"), q(1000, "km")))
    T = uw.discretisation.MeshVariable("T_si", mesh, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    yield T
    uw.use_strict_units(strict)
    uw.reset_default_model()


def test_a_write_into_an_si_view_lands_locally_with_no_collective(si_temperature):
    """A write into a held view is rank-local, as numpy's is: no rank waits,
    with the slice empty on rank 0."""
    T = si_temperature
    v = T.array[_empty_on_rank_0(T)]
    v *= 2
    v += q(1000, "mK")
    data = np.asarray(T.data).ravel()
    if uw.mpi.rank != 0 and data.size:
        assert data[:2] == pytest.approx(1001.0)
    if uw.mpi.rank == 0 and data.size:
        assert data == pytest.approx(500.0)
