"""Parallel reductions on a mesh variable's ``.array`` (#1374).

161: the view's ``.min() / .max() / .mean() / .sum()`` are rank-local (they were
     documented as global) and stay so: no collective, so a call from code that
     only one rank runs does not hang. The view now has collective
     ``global_min / global_max / global_sum / global_mean`` too, and
     ``np.min(T.array)`` works (it raised TypeError).
164: ``global_sum / global_mean`` counted a node shared by several ranks once per
     rank that holds it (a field of ones summed to 56 at np 2 and 61 at np 3 for
     49 nodes); they reduce over the nodes each rank owns.
163: ``uw.utilities.gather_data`` counted rows, not elements, for a (k, 2) input,
     read int64 values as float64 bits, and let one rank fail while the others
     waited at a barrier; it gathers elements, keeps the dtype and checks the
     inputs on every rank before any exchange.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1361_parallel_reductions_on_mesh_variable_arrays_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1361_parallel_reductions_on_mesh_variable_arrays_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(180, method="thread")]

rank, size = uw.mpi.rank, uw.mpi.size
q = uw.quantity


@pytest.fixture(params=[None, "K"], ids=["no-units", "K"])
def fields(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    units = request.param
    mesh = uw.meshing.StructuredQuadBox(elementRes=(6, 6), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    tag = "u" if units else "p"
    T = uw.discretisation.MeshVariable(f"T_red_{tag}", mesh, 1, degree=1, units=units)
    ONE = uw.discretisation.MeshVariable(f"ONE_red_{tag}", mesh, 1, degree=1, units=units)
    V = uw.discretisation.MeshVariable(f"V_red_{tag}", mesh, 2, degree=1, units=units)
    xy = np.asarray(T.coords, dtype=float).reshape(-1, 2)
    T.data[:, 0] = 1.0 + xy[:, 0]
    ONE.data[:, 0] = 1.0
    V.data[:, 0] = 1.0
    V.data[:, 1] = 2.0
    yield T, ONE, V
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _value(x):
    return float(getattr(x, "magnitude", x))


def _nodes(var):
    """The number of distinct nodes: the variable's global vector length."""
    var._sync_lvec_to_gvec() if var._gvec is not None else None
    return var._gvec.getSize() // var.num_components


def _true_values(T):
    """The values at the distinct nodes, from the owners (the global vector)."""
    T._sync_lvec_to_gvec()
    local = np.asarray(T._gvec.array).copy()
    return np.concatenate(uw.mpi.comm.allgather(local))


# --- 164: owned nodes only ------------------------------------------------------

def test_a_global_sum_of_ones_counts_each_node_once(fields):
    T, ONE, V = fields
    n = _nodes(ONE)
    assert _value(ONE.array[:, 0, 0].global_sum()) == pytest.approx(n)
    assert _value(ONE.array[:, 0, 0].global_mean()) == pytest.approx(1.0)


def test_a_global_mean_is_the_mean_over_the_nodes(fields):
    T, ONE, V = fields
    truth = _true_values(T)
    assert _value(T.array[:, 0, 0].global_mean()) == pytest.approx(truth.mean())
    assert _value(T.array[:, 0, 0].global_sum()) == pytest.approx(truth.sum())


# --- 161: the view's own global reductions; local ones stay local ----------------

def test_the_view_has_global_reductions(fields):
    T, ONE, V = fields
    truth = _true_values(T)
    assert _value(T.array.global_min()) == pytest.approx(truth.min())
    assert _value(T.array.global_max()) == pytest.approx(truth.max())
    assert _value(T.array.global_sum()) == pytest.approx(truth.sum())
    assert _value(T.array.global_mean()) == pytest.approx(truth.mean())
    assert _value(ONE.array.global_sum()) == pytest.approx(_nodes(ONE))


def test_the_view_global_reductions_of_a_vector_are_per_component(fields):
    T, ONE, V = fields
    n = _nodes(V)
    sums = V.array.global_sum()
    assert [_value(s) for s in sums] == pytest.approx([n, 2.0 * n])
    assert [_value(m) for m in V.array.global_mean()] == pytest.approx([1.0, 2.0])


def test_the_view_local_reductions_are_this_ranks(fields):
    T, ONE, V = fields
    local = np.asarray(T.data).ravel()
    if local.size:
        assert _value(T.array.min()) == pytest.approx(local.min())
        assert _value(T.array.max()) == pytest.approx(local.max())
        assert _value(np.min(T.array)) == pytest.approx(local.min())
        assert _value(np.max(T.array)) == pytest.approx(local.max())


def test_a_local_reduction_on_one_rank_only_does_not_hang(fields):
    T, ONE, V = fields
    if rank == 0 and np.asarray(T.data).size:
        T.array.min()
        T.array.max()
        T.array.mean()
        T.array.sum()
    uw.mpi.comm.barrier()


# --- 163: gather_data -------------------------------------------------------------

def test_gather_data_of_rows_gathers_every_element():
    k = rank + 2
    rows = np.stack([np.arange(k, dtype=np.float64) + 100 * rank,
                     -(np.arange(k) + 100.0 * rank)], axis=1)
    got = uw.utilities.gather_data(rows, bcast=True)
    expected = np.concatenate(uw.mpi.comm.allgather(rows))
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def test_gather_data_keeps_an_integer_dtype():
    k = rank + 2
    values = np.arange(k, dtype=np.int64) + 100 * rank
    got = uw.utilities.gather_data(values, bcast=True)
    expected = np.concatenate(uw.mpi.comm.allgather(values))
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, expected)


def test_gather_data_takes_an_empty_contribution():
    values = np.zeros((0, 2)) if rank == 0 else np.ones((rank, 2))
    got = uw.utilities.gather_data(values, bcast=True)
    assert got.shape == (sum(range(size)), 2)


def test_gather_data_refuses_mismatched_inputs_on_every_rank():
    if size == 1:
        pytest.skip("a mismatch needs two ranks")
    values = np.ones((2, 3)) if rank == size - 1 else np.ones((2, 2))
    with pytest.raises(ValueError, match="gather_data"):
        uw.utilities.gather_data(values, bcast=True)
    uw.mpi.comm.barrier()                      # every rank got here: no hang


def test_gather_data_on_root_only():
    got = uw.utilities.gather_data(np.full(2, float(rank)))
    if rank == 0:
        np.testing.assert_array_equal(got, np.repeat(np.arange(size, dtype=float), 2))
    else:
        assert got is None


# --- review: arrays derived from a slice keep counting each node once --------------
# A sub-slice of a slice, arithmetic on a slice and T.data lost the slice's tag
# but kept global_*, so they counted the ghosts again (48 for 35 nodes, 98 for
# 72, 49 at np > 1 for T.data). The tag now follows basic slicing and
# shape-preserving elementwise arithmetic, and T.data carries it; any other
# array with no tag refuses a global sum / mean / size / norm / rms / var at
# np > 1 (min and max are unaffected by ghosts and stay allowed).

def _owned_count(var, rows=slice(None)):
    held = var.mesh.vars[var.name]                 # the variable the mesh holds
    mask = np.asarray(held._owned_row_mask())[rows]
    return uw.mpi.comm.allreduce(int(np.count_nonzero(mask)))


def test_a_sub_slice_of_a_slice_counts_each_node_once(fields):
    T, ONE, V = fields
    s = ONE.array[:, 0, 0]
    assert _value(s[1:].global_sum()) == pytest.approx(_owned_count(ONE, slice(1, None)))
    assert _value(s[::2].global_mean()) == pytest.approx(1.0)


def test_arithmetic_on_a_slice_counts_each_node_once(fields):
    T, ONE, V = fields
    n = _nodes(ONE)
    s = ONE.array[:, 0, 0]
    doubled, summed = s * 2, s + s
    if not hasattr(doubled, "global_sum"):
        # without units the result is a plain numpy array: no global
        # reduction to count wrongly
        return
    assert _value(doubled.global_sum()) == pytest.approx(2 * n)
    assert _value(summed.global_mean()) == pytest.approx(2.0)


def test_the_data_array_counts_each_node_once(fields):
    T, ONE, V = fields
    n = _nodes(ONE)
    assert _value(ONE.data.global_sum()) == pytest.approx(n)
    assert _value(ONE.data[:, 0].global_mean()) == pytest.approx(1.0)


def test_an_array_of_this_ranks_own_values_reduces_as_before(fields):
    """An array never taken from a mesh variable: its rows are taken as this
    rank's own, as before."""
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    local = UnitAwareArray(np.full(rank + 2, 1.0), units="m")
    assert _value(local.global_sum()) == pytest.approx(sum(r + 2 for r in range(size)))
    assert _value(local.global_mean()) == pytest.approx(1.0)


def test_a_reshaped_slice_refuses_a_counting_reduction(fields):
    T, ONE, V = fields
    lost = ONE.data.reshape(1, -1)                       # the rows are gone
    if size == 1:
        assert float(lost.global_sum()) == pytest.approx(_nodes(ONE))
        return
    with pytest.raises(ValueError, match=r"\.array"):
        lost.global_sum()
    assert float(lost.global_max()) == pytest.approx(1.0)          # min / max: allowed
    uw.mpi.comm.barrier()


def test_re_wrapping_a_variables_values_keeps_their_rows(fields):
    T, ONE, V = fields
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    n = _nodes(ONE)
    assert _value(UnitAwareArray(ONE.data, units="K").global_sum()) == pytest.approx(n)
    assert _value(UnitAwareArray(ONE.array[:, 0, 0], units="K").global_sum()) == pytest.approx(n)


def test_gather_data_refuses_bool_input_in_its_own_words():
    with pytest.raises(ValueError, match="gather_data"):
        uw.utilities.gather_data(np.array([True, False]), bcast=True)
    uw.mpi.comm.barrier()


# --- review: a join of tagged arrays ---------------------------------------------
# np.concatenate([a, a]) of slices of a variable's .array kept counting through
# the join (98 for 49 nodes): a join's rows are no longer the variable's rows.

@pytest.mark.parametrize("join", [
    lambda a: np.concatenate([a, a]), lambda a: np.stack([a, a]),
    lambda a: np.hstack([a, a]), lambda a: np.vstack([a, a]),
    lambda a: np.column_stack([a, a]),
], ids=["concatenate", "stack", "hstack", "vstack", "column_stack"])
def test_a_join_of_a_variables_values_refuses_a_counting_reduction(fields, join):
    T, ONE, V = fields
    joined = join(ONE.array[:, 0, 0])
    if not hasattr(joined, "global_sum"):
        return                               # a plain numpy array: nothing to count
    if size == 1:
        assert float(getattr(joined.global_sum(), "magnitude", joined.global_sum())) \
            == pytest.approx(2 * _nodes(ONE))
        return
    with pytest.raises(ValueError, match=r"\.array"):
        joined.global_sum()
    uw.mpi.comm.barrier()


# --- a row tag that can no longer be used -------------------------------------------
# An array tagged with a mesh's or a variable's rows whose owner no longer exists,
# or whose rows no longer match the owner's ownership mask, was counted with its
# ghosts at more than one rank. Without its ownership it cannot count each node
# once, so its counting global reductions refuse; min / max stay.

class _GoneOwner:
    def _owned_row_mask(self):
        return np.ones(3, dtype=bool)


def test_values_whose_owner_is_gone_refuse_a_counting_reduction():
    import gc
    import weakref
    from underworld3.utilities import NDArray_With_Callback
    owner = _GoneOwner()
    values = NDArray_With_Callback(np.ones(3))
    values._row_owner = (weakref.ref(owner), (slice(None),))
    del owner
    gc.collect()
    if size == 1:
        assert float(values.global_sum()) == pytest.approx(3.0)
        return
    with pytest.raises(ValueError, match="no longer"):
        values.global_sum()
    assert float(values.global_max()) == pytest.approx(1.0)
    uw.mpi.comm.barrier()


def test_values_whose_rows_do_not_match_the_owner_refuse_a_counting_reduction(fields):
    import weakref
    from underworld3.utilities import NDArray_With_Callback
    T, ONE, V = fields
    held = ONE.mesh.vars[ONE.name]
    rows = np.asarray(held._owned_row_mask()).shape[0]
    values = NDArray_With_Callback(np.ones(rows + 1))          # one row too many
    values._row_owner = (weakref.ref(held), (slice(None),))
    if size == 1:
        assert float(values.global_sum()) == pytest.approx(rows + 1)
        return
    with pytest.raises(ValueError, match="rows"):
        values.global_sum()
    with pytest.raises(ValueError, match="rows"):
        values.global_mean()
    uw.mpi.comm.barrier()
