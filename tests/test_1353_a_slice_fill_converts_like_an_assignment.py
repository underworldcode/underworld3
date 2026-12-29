r"""A slice's fill() converts a value with units, as an assignment does.

Without reference quantities a slice of a variable's ``.array`` is a view of the
stored numbers, and ``fill`` wrote the value's magnitude as it was: on a 1/s
variable ``fill(2 1/ms)`` stored 2 (an assignment stores 2000), and ``fill(2 m)``
was taken without a word (an assignment refuses it). ``fill`` now converts and
refuses as the assignment does. With reference quantities a slice is a converted
copy and a write into it is refused, as before.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(params=["no-references", "references"])
def variable(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    if request.param == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"), temperature=q(1000, "K"))
    else:
        uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3))
    S = uw.discretisation.MeshVariable(f"S_fill_{request.param[:2]}", mesh, 1, degree=1,
                                       units="1/s")
    S.array[...] = q(1, "1/s")
    yield request.param, S
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _owned_rows_hold(S, inside, outside, n=2):
    """The rows this rank owns hold ``inside`` in ``.array[:n]`` and ``outside``
    elsewhere, in 1/s. A write through the variable is rank-local by local row
    and is then synchronised, so a ghost copy of a node owned elsewhere takes
    its owner's value; only owned rows are checked (every row in serial).
    Reduced over the ranks (LAND) so they pass or fail together."""
    owned = np.asarray(getattr(S, "_base_var", S)._owned_row_mask(), dtype=bool)  # collective
    values = np.asarray(S.array.to("1/s")).ravel()
    first = np.arange(values.size) < n
    ok = bool(np.all(np.isclose(values[owned & first], inside))
              and np.all(np.isclose(values[owned & ~first], outside)))
    comm = uw.mpi.comm
    checked = comm.allreduce(int(np.count_nonzero(owned & first)), op=uw.mpi._MPI.SUM)
    assert checked > 0, "no rank owns a row of the slice: nothing was checked"
    return comm.allreduce(ok, op=uw.mpi._MPI.LAND)


@pytest.mark.parametrize("value, expected", [
    (q(2, "1/s"), 2.0),
    (q(2, "1/ms"), 2000.0),
    (q(120, "1/min"), 2.0),
], ids=["own-units", "mixed-units", "per-minute"])
def test_a_slice_fill_converts_a_value_with_units(variable, value, expected):
    mode, S = variable
    if mode == "references":
        with pytest.raises(ValueError, match="write through the variable"):
            S.array[0:2].fill(value)
        return
    S.array[0:2].fill(value)
    assert _owned_rows_hold(S, expected, 1.0)               # the rest untouched
    S.array[0:2] = value                                     # the assignment agrees
    assert _owned_rows_hold(S, expected, 1.0)


def test_a_slice_fill_refuses_a_different_dimension(variable):
    mode, S = variable
    match = "write through the variable" if mode == "references" else "cannot write a value in"
    with pytest.raises(ValueError, match=match):
        S.array[0:2].fill(q(2, "m"))
    assert _owned_rows_hold(S, 1.0, 1.0)


def test_a_slice_fill_with_a_plain_number_is_as_before(variable):
    mode, S = variable
    if mode == "references":
        with pytest.raises(ValueError, match="write through the variable"):
            S.array[0:2].fill(2.0)
        return
    S.array[0:2].fill(2.0)
    assert _owned_rows_hold(S, 2.0, 1.0)
