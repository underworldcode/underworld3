"""A write through a held basic slice of a tensor variable's ``.array`` is
rank-local (no hang, with writes on one rank only) and reaches the other ranks'
ghost copies at the next canonical point (UNFILED 152, with UNFILED 148).

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1352_a_tensor_slice_write_reaches_other_ranks_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1352_a_tensor_slice_write_reaches_other_ranks_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(180, method="thread")]


@pytest.fixture(params=["TENSOR", "SYM_TENSOR"])
def tensor(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4))
    S = uw.discretisation.MeshVariable(f"S_tp_{request.param}", mesh, mesh.dim, degree=1,
                                       vtype=getattr(uw.VarType, request.param))
    S.array[...] = 1.0
    yield S
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _owners_and_ghosts_agree(S):
    indexset, subdm = S.mesh.dm.createSubDM(S.field_id)
    g = subdm.createGlobalVec()
    fresh = subdm.createLocalVec()
    subdm.localToGlobal(S.vec, g, addv=False)
    subdm.globalToLocal(g, fresh, addv=False)
    agree = bool(np.allclose(fresh.array, S.vec.array))
    for obj in (g, fresh, indexset, subdm):
        obj.destroy()
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(agree, op=MPI.LAND)


def test_a_slice_write_on_one_rank_only(tensor):
    S = tensor
    v = S.array[...]
    if uw.mpi.rank == 0:
        v[...] = 3.0
    S.mesh.update_lvec()
    assert _owners_and_ghosts_agree(S)
    shown = np.asarray(S.array[...])                # a read is collective: every rank
    if uw.mpi.rank == 0 and shown.size:
        assert np.allclose(shown[:1], 3.0)


def test_every_rank_writes_its_own_value_through_a_slice(tensor):
    S = tensor
    v = S.array[...]
    v *= 1 + uw.mpi.rank
    uw.function.evaluate(S.sym[0, 0], np.array([[0.25, 0.25]]))
    assert _owners_and_ghosts_agree(S)
    shown = np.asarray(S.array[...])                # the writes landed (not all 1)
    from mpi4py import MPI
    largest = uw.mpi.comm.allreduce(float(shown.max()) if shown.size else 0.0, op=MPI.MAX)
    if uw.mpi.size > 1:
        assert largest > 1.0


def test_a_slice_write_inside_a_synchronised_update(tensor):
    S = tensor
    with uw.synchronised_array_update():
        v = S.array[...]
        if uw.mpi.rank == uw.mpi.size - 1:
            v[...] = 2.0
    S.mesh.update_lvec()
    assert _owners_and_ghosts_agree(S)
