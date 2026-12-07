"""A write through a held view of ``.array`` reaches the other ranks' ghost
copies at the next canonical point (UNFILED 148).

Without reference quantities, a field with units is stored as it is shown, so
``v = T.array[...]`` is a view of the stored numbers and a write into it lands
in the owning rank's local values. That write never reached the other ranks'
ghost copies, not even across a solve, where ``T.array[sel] = x`` does: the
direct write packs and synchronises the variable at once (collectively), while
the view had no route to that synchronisation.

A view write now marks the variable (rank-local, no collective); the next
canonical point (``mesh.update_lvec()``, which every solve and every evaluate
calls on all ranks) agrees the marks across ranks in one reduction and runs the
variable's ordinary pack-and-synchronise once. The writes may be uneven across
ranks, including none at all on a rank.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1348_a_view_write_reaches_other_ranks_ghosts_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1348_a_view_write_reaches_other_ranks_ghosts_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(180, method="thread")]

q = uw.quantity


@pytest.fixture(params=[(4, 4), (2, 2)], ids=["4x4", "2x2"])
def si_temperature(request):
    """A K field without references: ``T.array[...]`` is a view of the stored
    numbers. A 2x2 mesh at np 3 leaves a rank with no nodes at all."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=request.param, minCoords=(q(0, "km"), q(0, "km")),
        maxCoords=(q(1000, "km"), q(1000, "km")))
    T = uw.discretisation.MeshVariable("T_vw", mesh, 1, degree=1, units="K")
    T.array[...] = q(500, "K")
    yield T
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _owners_and_ghosts_agree(T):
    """True on every rank when each rank's local copy of T (owned entries and
    ghosts) holds its owner's value: a fresh owner-to-ghost scatter of the
    local values changes nothing."""
    indexset, subdm = T.mesh.dm.createSubDM(T.field_id)
    g = subdm.createGlobalVec()
    fresh = subdm.createLocalVec()
    subdm.localToGlobal(T.vec, g, addv=False)
    subdm.globalToLocal(g, fresh, addv=False)
    agree = bool(np.allclose(fresh.array, T.vec.array))
    for obj in (g, fresh, indexset, subdm):
        obj.destroy()
    return uw.mpi.comm.allreduce(agree, op=_land())


def _land():
    from mpi4py import MPI
    return MPI.LAND


def _global_sum(T):
    """The sum of the owned values, as a solve sees them (the global vector)."""
    T._sync_lvec_to_gvec()
    return T._gvec.sum()


def _canonical_point(T, which):
    if which == "update_lvec":
        T.mesh.update_lvec()
    elif which == "evaluate":
        uw.function.evaluate(T.sym[0], np.array([[0.25, 0.25]]))
    elif which == "projection":
        P = uw.discretisation.MeshVariable(f"P_vw_{id(T)}", T.mesh, 1, degree=1)
        projection = uw.systems.Projection(T.mesh, P)
        projection.uw_function = T.sym[0]
        projection.solve()


_POINTS = ["update_lvec", "evaluate", "projection"]


@pytest.mark.parametrize("point", _POINTS)
def test_every_rank_writes_its_own_value_through_a_view(si_temperature, point):
    T = si_temperature
    v = T.array[...]
    v[...] = q(1000 + 100 * uw.mpi.rank, "K")      # a different value on each rank
    _canonical_point(T, point)
    assert _owners_and_ghosts_agree(T)


@pytest.mark.parametrize("point", _POINTS)
def test_one_rank_writes_through_a_view_and_the_others_do_not(si_temperature, point):
    T = si_temperature
    v = T.array[...]
    if uw.mpi.rank == 0:
        v[...] = q(900, "K")
    _canonical_point(T, point)
    assert _owners_and_ghosts_agree(T)


def test_an_in_place_view_write_on_the_last_rank_reaches_the_owners(si_temperature):
    T = si_temperature
    before = _global_sum(T)
    v = T.array[...]
    if uw.mpi.rank == uw.mpi.size - 1:
        v *= 2
    _canonical_point(T, "update_lvec")
    assert _owners_and_ghosts_agree(T)
    if uw.mpi.size == 1:
        assert _global_sum(T) == pytest.approx(2 * before)


def test_a_direct_write_still_synchronises_at_once(si_temperature):
    T = si_temperature
    T.array[...] = q(700 + 10 * uw.mpi.rank, "K")
    assert _owners_and_ghosts_agree(T)


def test_no_view_write_leaves_the_canonical_point_as_it_was(si_temperature):
    T = si_temperature
    _canonical_point(T, "update_lvec")
    assert _owners_and_ghosts_agree(T)
    assert np.allclose(np.asarray(T.data), 500.0)


def test_a_view_write_inside_a_synchronised_update(si_temperature):
    """Inside the context the mark is replayed rank-locally at exit (no
    collective); the next canonical point synchronises it."""
    T = si_temperature
    with uw.synchronised_array_update():
        v = T.array[...]
        if uw.mpi.rank == 0:
            v[...] = q(950, "K")
    _canonical_point(T, "update_lvec")
    assert _owners_and_ghosts_agree(T)


def test_a_slice_of_a_held_view_marks_too(si_temperature):
    T = si_temperature
    v = T.array[...]
    part = v[: max(0, v.shape[0] // 2)]
    part[...] = q(600 + 50 * uw.mpi.rank, "K")
    _canonical_point(T, "evaluate")
    assert _owners_and_ghosts_agree(T)


def test_a_direct_write_after_a_view_write_packs_once(si_temperature):
    """The direct write packs and synchronises the whole variable on every rank,
    the view's values with it, so it clears the mark: the next canonical point
    does not pack the variable again."""
    T = si_temperature
    v = T.array[...]
    if uw.mpi.rank == 0:
        v[...] = q(800, "K")
    T.array[...] = q(810 + uw.mpi.rank, "K")          # direct, on every rank
    packs = []
    var = T.mesh.vars[T.name]                          # the variable the mesh holds
    flush = var._flush_canonical_to_petsc
    var._flush_canonical_to_petsc = lambda array: (packs.append(1), flush(array))
    try:
        _canonical_point(T, "update_lvec")
    finally:
        del var._flush_canonical_to_petsc
    assert uw.mpi.comm.allreduce(len(packs)) == 0
    assert _owners_and_ghosts_agree(T)
