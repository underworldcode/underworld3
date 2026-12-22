"""#1436 in parallel: a file snapshot of two meshes that share a name.

Each stored mesh's variables are read collectively, so every rank must read a
stored mesh into the same registered mesh, or every rank must refuse. The
match uses only what the file records and what every rank sees alike (names,
components, degree, global sizes), so the ranks agree by construction; these
tests hold that at np >= 2.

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


def _saved_pair(tmp_path, names):
    uw.reset_default_model()
    ma, mb = _faulted(), _faulted()
    Ta = uw.discretisation.MeshVariable(names[0], ma, 1, degree=1)
    Tb = uw.discretisation.MeshVariable(names[1], mb, 1, degree=1)
    Ta.array[...] = 1.0
    Tb.array[...] = 2.0
    model = uw.get_default_model()
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "state.h5"), root=0)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.save_state(file=path)
    warned = [w for w in caught if "share a name" in str(w.message)]
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    return model, path, Ta, Tb, warned


def test_two_meshes_of_one_name_told_apart_by_their_variables_restore(tmp_path):
    model, path, Ta, Sb, warned = _saved_pair(tmp_path, ("T", "S"))
    assert not warned
    model.load_state(path)
    assert np.all(np.array(Ta.array) == 1.0)
    assert np.all(np.array(Sb.array) == 2.0)


def test_two_meshes_it_cannot_tell_apart_are_refused_on_every_rank(tmp_path):
    model, path, Ta, Tb, warned = _saved_pair(tmp_path, ("T", "T"))
    # the save warns, once, on one rank
    assert len(warned) == (1 if MPI.COMM_WORLD.rank == 0 else 0)
    with pytest.raises(ValueError, match="fit 2 of them"):
        model.load_state(path)
    assert np.all(np.array(Ta.array) == 10.0)
    assert np.all(np.array(Tb.array) == 20.0)
