"""#1436 in parallel: a file snapshot of two meshes that share a name.

Each stored mesh's variables are read collectively, so every rank must read a
stored mesh into the same registered mesh. Where names are shared the match
can rest on instance numbers, and an object made on one rank only shifts that
rank's numbers. The load must then restore every rank's values, or refuse on
every rank; it must never hang or read one mesh's values into another.

Run with at least two ranks.
"""
import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(180, method="thread")]


def _faulted():
    base = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1 / 8, regular=False)
    return base.add_fault(("Flt", np.array([[0.3, 0.45], [0.7, 0.55]])))


def _saved_pair(tmp_path):
    uw.reset_default_model()
    ma, mb = _faulted(), _faulted()
    Ta = uw.discretisation.MeshVariable("T", ma, 1, degree=1)
    Tb = uw.discretisation.MeshVariable("T", mb, 1, degree=1)
    Ta.array[...] = 1.0
    Tb.array[...] = 2.0
    model = uw.get_default_model()
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "state.h5"), root=0)
    model.save_state(file=path)
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    return model, path, ma, mb, Ta, Tb


def test_each_of_two_meshes_with_one_name_is_restored_on_every_rank(tmp_path):
    model, path, ma, mb, Ta, Tb = _saved_pair(tmp_path)
    model.load_state(path)
    assert np.all(np.array(Ta.array) == 1.0)
    assert np.all(np.array(Tb.array) == 2.0)


def test_ranks_that_match_the_meshes_differently_refuse_together(tmp_path):
    """Rank 1 alone sees the two meshes' instance numbers swapped, as an object
    made on one rank only would shift them: the ranks would read each stored
    mesh into different meshes."""
    model, path, ma, mb, Ta, Tb = _saved_pair(tmp_path)
    if MPI.COMM_WORLD.rank == 1:
        ma._uw_id, mb._uw_id = mb._uw_id, ma._uw_id
    with pytest.raises(ValueError, match="different registered meshes"):
        model.load_state(path)
    assert np.all(np.array(Ta.array) == 10.0)
    assert np.all(np.array(Tb.array) == 20.0)
