"""A held basic slice of a tensor variable's ``.array`` writes through (UNFILED 152).

A tensor variable (TENSOR or SYM_TENSOR) stores its components packed, in an
order that is not the (N, dim, dim) one ``.array`` shows, so ``.array`` is
unpacked into a new array and every slice of it was a copy: a write into a
held basic slice, ``v = S.array[0:2]; v[...] = x``, changed the copy and was
lost without a word. That happened without units and where a unit is shown as
stored (its SI form). A basic slice is a view in numpy, and a basic slice of a
scalar or vector variable's ``.array`` is one.

A held basic slice now writes through: each write into it (setitem, an in-place
operator, ``out=``, a view of it) is stored in the variable by the variable's
own assignment (units, a symmetric tensor's mirrored pair) and the slice is
refreshed from the stored values. The store is rank-local and marks the
variable; the next solve or evaluate synchronises it (UNFILED 148).

Unchanged: a fancy-index slice (NumPy's copy without units, read-only with
units: UNFILED 149) and a converted slice with reference quantities (read-only:
#1332).
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_VTYPES = ["TENSOR", "SYM_TENSOR"]
_UNITS = [None, "1/s"]          # 1/s is its own SI form: shown as stored


@pytest.fixture(params=[(v, u) for v in _VTYPES for u in _UNITS],
                ids=lambda p: f"{p[0]}-{p[1] or 'no-units'}")
def tensor(request):
    vtype, units = request.param
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3))
    S = uw.discretisation.MeshVariable(
        f"S_bs_{vtype}_{'u' if units else 'p'}", mesh, mesh.dim, degree=1,
        vtype=getattr(uw.VarType, vtype), units=units)
    S.array[...] = _v(S, 1.0)
    yield S
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _v(S, x):
    return x if S.units is None else q(x, "1/s")


def _shown(S, key=Ellipsis):
    a = S.array[key]
    return np.asarray(a.to("1/s") if hasattr(a, "to") else a)


def test_a_write_into_a_held_slice_lands(tensor):
    S = tensor
    v = S.array[0:2]
    v[...] = _v(S, 7.0)
    np.testing.assert_allclose(_shown(S, slice(0, 2)), 7.0)
    np.testing.assert_allclose(_shown(S, slice(2, None)), 1.0)


def test_a_component_write_into_a_held_slice_lands(tensor):
    S = tensor
    v = S.array[:, 0, 0]
    v[1] = _v(S, 3.0)
    assert _shown(S)[1, 0, 0] == pytest.approx(3.0)
    assert _shown(S)[0, 0, 0] == pytest.approx(1.0)


def test_a_helper_changing_the_slice_it_was_given_changes_the_variable(tensor):
    """numpy view semantics: a *= 0 on the held slice reaches the variable."""
    S = tensor
    v = S.array[0:2]

    def zero(a):
        a *= 0

    zero(v)
    np.testing.assert_allclose(_shown(S, slice(0, 2)), 0.0)
    np.testing.assert_allclose(np.asarray(v.to("1/s") if hasattr(v, "to") else v), 0.0)
    np.testing.assert_allclose(_shown(S, slice(2, None)), 1.0)


def test_a_view_of_the_held_slice_writes_through_too(tensor):
    S = tensor
    v = S.array[0:3]
    w = v[1:2]
    w[...] = _v(S, 4.0)
    np.testing.assert_allclose(_shown(S, slice(1, 2)), 4.0)
    np.testing.assert_allclose(_shown(S, slice(0, 1)), 1.0)


def test_augmented_assignment_through_the_variable_is_applied_once(tensor):
    S = tensor
    S.array[0:2] *= 2
    np.testing.assert_allclose(_shown(S, slice(0, 2)), 2.0)
    np.testing.assert_allclose(_shown(S, slice(2, None)), 1.0)


def test_one_half_of_a_symmetric_pair_written_through_a_slice_sets_both(tensor):
    S = tensor
    if S.vtype != uw.VarType.SYM_TENSOR:
        pytest.skip("a symmetric tensor's pair")
    v = S.array[0:2]
    v[:, 0, 1] = _v(S, 5.0)
    shown = _shown(S, slice(0, 2))
    np.testing.assert_allclose(shown[:, 0, 1], 5.0)
    np.testing.assert_allclose(shown[:, 1, 0], 5.0)
    np.testing.assert_allclose(np.asarray(v.to("1/s") if hasattr(v, "to") else v)[:, 1, 0], 5.0)


def test_a_fancy_index_slice_is_as_before(tensor):
    S = tensor
    v = S.array[[0, 2]]
    if S.units is None:                       # numpy's plain copy (UNFILED 149)
        v[...] = 9.0
        np.testing.assert_allclose(_shown(S), 1.0)
    else:                                     # read-only with units (UNFILED 149)
        with pytest.raises(ValueError, match="write through the variable"):
            v[...] = _v(S, 9.0)


def test_with_reference_quantities_a_converted_slice_stays_read_only():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"))
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
        S = uw.discretisation.MeshVariable("S_bs_refs", mesh, mesh.dim, degree=1,
                                           vtype=uw.VarType.SYM_TENSOR, units="Pa")
        S.array[...] = q(1.0, "Pa")
        v = S.array[0:2]
        if uw.is_nondimensional_scaling_active():
            with pytest.raises(ValueError, match="write through the variable"):
                v[...] = q(7.0, "Pa")
    finally:
        uw.reset_default_model()


# --- review: a stale held slice, copyto, and the units rule -------------------------
# The store covered the whole slice, so a slice held across a change made
# through the variable wrote its old values back over the newer ones when one
# element was written. Only the touched elements (and a symmetric pair's
# mirror) are stored now, and an in-place operation on a held slice starts from
# the stored values, as on a numpy view.

def test_a_stale_slice_stores_only_the_element_written(tensor):
    S = tensor
    s = S.array[0:2]                                # held
    S.array[...] = _v(S, 2.0)                       # a newer value, through the variable
    s[0, 0, 0] = _v(S, 9.0)                         # one element, through the stale slice
    shown = _shown(S)
    assert shown[0, 0, 0] == pytest.approx(9.0)
    others = np.ones(shown.shape, dtype=bool)
    others[0, 0, 0] = False
    np.testing.assert_allclose(shown[others], 2.0)


def test_a_stale_slice_stores_one_symmetric_pair(tensor):
    S = tensor
    if S.vtype != uw.VarType.SYM_TENSOR:
        pytest.skip("a symmetric tensor's pair")
    s = S.array[0:2]
    S.array[...] = _v(S, 2.0)
    s[1, 0, 1] = _v(S, 9.0)
    shown = _shown(S)
    assert shown[1, 0, 1] == pytest.approx(9.0) and shown[1, 1, 0] == pytest.approx(9.0)
    others = np.ones(shown.shape, dtype=bool)
    others[1, 0, 1] = others[1, 1, 0] = False
    np.testing.assert_allclose(shown[others], 2.0)


def test_a_stale_slice_writing_the_old_value_still_stores_it(tensor):
    S = tensor
    s = S.array[0:2]                                # shows 1
    S.array[...] = _v(S, 2.0)
    s[0, 0, 0] = _v(S, 1.0)                         # the value the stale slice already shows
    assert _shown(S)[0, 0, 0] == pytest.approx(1.0)
    assert _shown(S)[0, 1, 1] == pytest.approx(2.0)


def test_an_in_place_op_on_a_stale_slice_starts_from_the_stored_values(tensor):
    S = tensor
    s = S.array[0:2]
    S.array[...] = _v(S, 2.0)
    s *= 3
    np.testing.assert_allclose(_shown(S, slice(0, 2)), 6.0)
    np.testing.assert_allclose(_shown(S, slice(2, None)), 2.0)


def test_copyto_into_a_held_slice_writes_through(tensor):
    S = tensor
    s = S.array[0:2]
    if S.units is not None:
        with pytest.raises((TypeError, ValueError)):     # a function with units: refused
            np.copyto(s, 4.0)
        np.testing.assert_allclose(_shown(S), 1.0)
        return
    np.copyto(s, 4.0)
    np.testing.assert_allclose(_shown(S, slice(0, 2)), 4.0)
    np.testing.assert_allclose(_shown(S, slice(2, None)), 1.0)


def test_one_units_rule_for_vectors_and_tensors():
    """Without references a unit shown as stored (its SI form, 1/s) gives a
    writable slice and any other unit (Pa) a converted, read-only one, for a
    vector as for a tensor."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
        for vtype, ncomp in ((uw.VarType.VECTOR, mesh.dim), (uw.VarType.TENSOR, mesh.dim)):
            for units, writable in (("1/s", True), ("Pa", False)):
                V = uw.discretisation.MeshVariable(
                    f"V_rule_{vtype.name}_{units.replace('/', '_')}", mesh, ncomp, degree=1,
                    vtype=vtype, units=units)
                V.array[...] = q(1.0, units)
                v = V.array[0:2]
                if writable:
                    v[...] = q(3.0, units)
                    assert np.asarray(V.array[0:1]).ravel()[0] == pytest.approx(3.0)
                else:
                    with pytest.raises(ValueError, match="write through the variable"):
                        v[...] = q(3.0, units)
    finally:
        uw.use_strict_units(strict)
        uw.reset_default_model()


# --- review: element writes followed by an in-place op, inside the context --------
# Inside uw.synchronised_array_update the element writes through a held slice
# are stored at context exit, but an in-place op's refresh from the stored
# values ran at once and wrote over them: v[i, 0, 0] = 10 + i; v[..., 0, 1] *= 2
# left [:, 0, 0] at 1. A refresh before an in-place op keeps the elements the
# slice has touched since its last store.

def _element_then_in_place(v, S):
    for i in range(2):
        v[i, 0, 0] = _v(S, 10.0 + i)
    v[..., 0, 1] *= 2


def _in_place_then_element(v, S):
    v[..., 0, 1] *= 2
    for i in range(2):
        v[i, 0, 0] = _v(S, 10.0 + i)


def _two_in_place(v, S):
    v[..., 0, 1] *= 2
    v[..., 0, 0] += _v(S, 9.0)


_EXPECTED = {
    "element-then-in-place": ([10.0, 11.0], [2.0, 2.0]),
    "in-place-then-element": ([10.0, 11.0], [2.0, 2.0]),
    "two-in-place": ([10.0, 10.0], [2.0, 2.0]),
}


@pytest.mark.parametrize("inside", [True, False], ids=["inside-the-context", "bare"])
@pytest.mark.parametrize("sequence, write", [
    ("element-then-in-place", _element_then_in_place),
    ("in-place-then-element", _in_place_then_element),
    ("two-in-place", _two_in_place),
])
def test_element_writes_and_in_place_ops_through_one_slice(tensor, inside, sequence, write):
    S = tensor
    if inside:
        with uw.synchronised_array_update():
            v = S.array[0:2]
            write(v, S)
    else:
        v = S.array[0:2]
        write(v, S)
    shown = _shown(S)
    diagonal, off_diagonal = _EXPECTED[sequence]
    np.testing.assert_allclose(shown[0:2, 0, 0], diagonal)
    np.testing.assert_allclose(shown[0:2, 0, 1], off_diagonal)
    if S.vtype == uw.VarType.SYM_TENSOR:
        np.testing.assert_allclose(shown[0:2, 1, 0], off_diagonal)
    np.testing.assert_allclose(shown[2:], 1.0)


# --- review: a direct write after a slice write, inside the context -----------------
# Inside uw.synchronised_array_update a held slice's writes are stored at the
# context exit, after any direct write made later in the context, so
# s[0, 0, 0] = 2; S.array[0, 0, 0] = 9 ended at 2. The last write wins: at the
# exit the slice stores an element only where the stored value is still the one
# it saw when it wrote.

def test_inside_the_context_a_later_direct_write_wins(tensor):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        s[0, 0, 0] = _v(S, 2.0)
        S.array[0, 0, 0] = _v(S, 9.0)
        s[1, 0, 0] = _v(S, 3.0)                 # an element only the slice writes
    shown = _shown(S)
    assert shown[0, 0, 0] == pytest.approx(9.0)
    assert shown[1, 0, 0] == pytest.approx(3.0)
    np.testing.assert_allclose(shown[2:], 1.0)


def test_inside_the_context_a_later_slice_write_wins(tensor):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        S.array[0, 0, 0] = _v(S, 9.0)
        s[0, 0, 0] = _v(S, 2.0)
    assert _shown(S)[0, 0, 0] == pytest.approx(2.0)


def test_inside_the_context_a_slice_held_from_before_still_stores(tensor):
    """The slice was taken before a change through the variable (as across a
    solve); its write inside the context is the newest and is stored."""
    S = tensor
    s = S.array[0:2]
    S.array[...] = _v(S, 4.0)
    with uw.synchronised_array_update():
        s[0, 0, 0] = _v(S, 2.0)
    shown = _shown(S)
    assert shown[0, 0, 0] == pytest.approx(2.0)
    others = np.ones(shown.shape, dtype=bool)
    others[0, 0, 0] = False
    np.testing.assert_allclose(shown[others], 4.0)


def test_inside_the_context_an_in_place_op_then_a_direct_write(tensor):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        s *= 3
        S.array[1, 0, 0] = _v(S, 9.0)
    shown = _shown(S)
    assert shown[1, 0, 0] == pytest.approx(9.0)
    assert shown[0, 0, 0] == pytest.approx(3.0)
    assert shown[1, 1, 1] == pytest.approx(3.0)


def test_inside_the_context_a_slice_write_after_a_direct_write_after_a_slice_write(tensor):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        s[0, 0, 0] = _v(S, 2.0)
        S.array[0, 0, 0] = _v(S, 9.0)
        s[0, 0, 0] = _v(S, 5.0)                 # the newest write
    assert _shown(S)[0, 0, 0] == pytest.approx(5.0)


# --- review: two held slices, other mutators, a write back to the old value -------
# Inside the context the store of a held slice waited for the exit and compared
# stored values: a[0] = 2; b[0] = 3 through two slices ended at 2 (b's store
# saw a's value and took itself as overtaken), and fill / put were not
# recorded at all. A held slice's store is rank-local, so it now happens at
# once, inside the context as outside it: writes land in the order made.

@pytest.mark.parametrize("order", ["a-then-b", "b-then-a"])
def test_inside_the_context_two_held_slices_the_last_write_wins(tensor, order):
    S = tensor
    with uw.synchronised_array_update():
        a, b = S.array[0:2], S.array[0:3]
        first, second = (a, b) if order == "a-then-b" else (b, a)
        first[0, 0, 0] = _v(S, 2.0)
        second[0, 0, 0] = _v(S, 3.0)
    assert _shown(S)[0, 0, 0] == pytest.approx(3.0)
    np.testing.assert_allclose(_shown(S)[3:], 1.0)


@pytest.mark.parametrize("mutate", [
    lambda s, S: s.fill(_v(S, 2.0)),
    lambda s, S: np.copyto(s, 2.0) if S.units is None else s.fill(_v(S, 2.0)),
    lambda s, S: s.put([0], 2.0) if S.units is None else s.fill(_v(S, 2.0)),
], ids=["fill", "copyto", "put"])
def test_inside_the_context_other_mutators_then_a_direct_write(tensor, mutate):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        mutate(s, S)
        S.array[0, 0, 0] = _v(S, 9.0)
    assert _shown(S)[0, 0, 0] == pytest.approx(9.0)


def test_inside_the_context_a_direct_write_back_to_the_old_value_wins(tensor):
    S = tensor
    with uw.synchronised_array_update():
        s = S.array[0:2]
        s[0, 0, 0] = _v(S, 2.0)
        S.array[0, 0, 0] = _v(S, 1.0)              # the value the element had before
    assert _shown(S)[0, 0, 0] == pytest.approx(1.0)


def test_a_slice_write_in_an_aborted_context_is_stored(tensor):
    """The slice shows the write; the variable keeps it too."""
    S = tensor
    with pytest.raises(RuntimeError):
        with uw.synchronised_array_update():
            s = S.array[0:2]
            s[0, 0, 0] = _v(S, 2.0)
            raise RuntimeError("abort")
    assert _shown(S)[0, 0, 0] == pytest.approx(2.0)


def test_resizing_a_held_slice_is_refused(tensor):
    S = tensor
    s = S.array[0:2]
    with pytest.raises(ValueError, match="resize"):
        s.resize((1,) + s.shape[1:], refcheck=False)
