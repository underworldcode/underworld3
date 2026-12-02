"""With units, a write into a held fancy-index slice of ``.array`` is refused on
every rank, with no hang; without units the slice is NumPy's plain, writable
copy. A fancy-index write through the variable works with an index set that
differs by rank, empty on one (UNFILED 149).

    python scripts/mpi_supervisor.py --silence 60 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1349_a_fancy_slice_write_is_refused_on_every_rank_parallel.py
    python scripts/mpi_supervisor.py --silence 60 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1349_a_fancy_slice_write_is_refused_on_every_rank_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]

q = uw.quantity
_HINT = "write through the variable"


@pytest.fixture(params=["no-units", "units-without-references"])
def field(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4))
    units = None if request.param == "no-units" else "K"
    T = uw.discretisation.MeshVariable(f"T_fxp_{request.param[:2]}", mesh, 1, degree=1,
                                       units=units)
    T.array[...] = 5.0 if units is None else q(5, "K")
    yield T
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _value(T, x):
    return x if T.units is None else q(x, "K")


def _rank_indices(T):
    """Two local nodes, except on rank 0, where the index list is empty."""
    n = np.asarray(T.data).shape[0]
    return [] if uw.mpi.rank == 0 else [i for i in (0, 1) if i < n]


def test_a_write_into_a_fancy_slice_is_refused_on_every_rank(field):
    T = field
    if T.units is None:                 # NumPy's copy: writable, the variable unchanged
        v = T.array[_rank_indices(T)]
        v[...] = 9.0
        assert np.allclose(np.asarray(T.data), 5.0)
        return
    v = T.array[_rank_indices(T)]
    with pytest.raises(ValueError, match=_HINT):
        v[...] = _value(T, 9.0)
    assert np.allclose(np.asarray(T.data), 5.0)


def test_the_refusal_inside_a_synchronised_update(field):
    T = field
    if T.units is None:
        pytest.skip("without units the slice is a writable NumPy copy")
    with pytest.raises(ValueError, match=_HINT):
        with uw.synchronised_array_update():
            v = T.array[_rank_indices(T)]
            v[...] = _value(T, 9.0)
    assert np.allclose(np.asarray(T.data), 5.0)


def test_a_fancy_write_through_the_variable_with_uneven_indices(field):
    T = field
    idx = _rank_indices(T)
    T.array[idx] = _value(T, 9.0)
    T.array[idx] *= 2
    data = np.asarray(T.data).ravel()
    if idx:                     # (ghost copies of these nodes on other ranks follow them)
        assert data[idx] == pytest.approx(18.0)
