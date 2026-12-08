"""A fancy-index slice of a variable's ``.array`` refuses writes (UNFILED 149).

``T.array[[i, j]]`` and ``T.array[mask]`` are NumPy copies, so a write into a
held one, ``v = T.array[[0, 2]]; v[...] = x``, changed the copy and was lost
without a word: without units, and with units but no reference quantities
(where a basic slice IS a view of the stored numbers and a write into it
lands). With reference quantities every slice is a converted copy and was
already refused (#1332).

With units, a fancy-index slice is now read-only in both cases, with the hint
to write through the variable (or take ``.copy()`` for a scratch array), as
#1332's converted slices are. Without units it stays NumPy's plain, writable
copy, exactly as before: NumPy users know fancy indexing copies, and a helper
that changes the copy it was passed in place must keep doing so. Writing
through the variable, ``T.array[[0, 2]] = x`` and ``T.array[[0, 2]] *= 2``,
works as before, and a basic slice stays what it was (a writable view, except
with references).
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_HINT = "write through the variable"
_MODES = ["no-units", "units-without-references", "units-with-references"]
_UNITS_MODES = ["units-without-references", "units-with-references"]


def _make_field(mode):
    uw.reset_default_model()
    uw.use_strict_units(False)          # a reset restores strict mode
    if mode == "units-with-references":
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
            temperature=q(1000, "K"))
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3))
    T = uw.discretisation.MeshVariable(
        f"T_fx_{mode.replace('-', '_')}", mesh, 1, degree=1,
        units=None if mode == "no-units" else "K")
    T.array[...] = _value(T, 5.0)
    return T


@pytest.fixture
def _no_strict_units():
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    yield
    uw.use_strict_units(strict)
    uw.reset_default_model()


@pytest.fixture(params=_MODES)
def field(request, _no_strict_units):
    return _make_field(request.param)


@pytest.fixture(params=_UNITS_MODES)
def units_field(request, _no_strict_units):
    return _make_field(request.param)


def _value(T, x):
    return x if T.units is None else q(x, "K")


def _shown(T):
    """The values as T.array shows them (K when T has units)."""
    a = T.array[...]
    return np.asarray(a.to("K") if hasattr(a, "to") else a).ravel()


_KEYS = {"list": [0, 2], "array": np.array([1, 3]), "mask": None}


def _key(T, kind):
    if kind == "mask":
        n = np.asarray(T.data).shape[0]
        return np.arange(n) % 2 == 0
    return _KEYS[kind]


@pytest.mark.parametrize("kind", list(_KEYS))
def test_a_write_into_a_held_fancy_slice_is_refused(units_field, kind):
    T = units_field
    v = T.array[_key(T, kind)]
    with pytest.raises(ValueError, match=_HINT):
        v[...] = _value(T, 9.0)
    with pytest.raises(ValueError, match=_HINT):
        v[0] = _value(T, 9.0)
    np.testing.assert_allclose(_shown(T), 5.0)


@pytest.mark.parametrize("write", [
    lambda v, x: v.fill(1.0),
    lambda v, x: np.copyto(v, np.ones(v.shape)),
    lambda v, x: np.add(v, v, out=v),
    lambda v, x: np.add.at(v, [0], v[:1]),
], ids=["fill", "copyto", "out=", "ufunc.at"])
def test_every_write_path_into_a_fancy_slice_is_refused(units_field, write):
    T = units_field
    v = T.array[[0, 2]]
    with pytest.raises(ValueError, match=_HINT):
        write(v, _value(T, 9.0))
    np.testing.assert_allclose(_shown(T), 5.0)


def test_writing_through_the_variable_with_a_fancy_index_works(field):
    T = field
    T.array[[0, 2]] = _value(T, 9.0)
    T.array[[0, 2]] *= 2
    shown = _shown(T)
    np.testing.assert_allclose(shown[[0, 2]], 18.0)
    np.testing.assert_allclose(np.delete(shown, [0, 2]), 5.0)


def test_a_fancy_slice_reads_the_values_and_its_results_are_ordinary(units_field):
    T = units_field
    v = T.array[[0, 2]]
    np.testing.assert_allclose(np.asarray(v.to("K") if hasattr(v, "to") else v).ravel(), 5.0)
    held = v                                        # in place: a new array, rebound
    held *= 2
    np.testing.assert_allclose(_shown(T), 5.0)
    scratch = v.copy()
    scratch[...] = _value(T, 1.0)                    # a copy is a scratch array
    result = v + v
    result[...] = _value(T, 2.0)                     # a result is an ordinary array
    np.testing.assert_allclose(_shown(T), 5.0)


def test_a_basic_slice_is_unchanged(field):
    T = field
    v = T.array[0:2]
    if T.units is not None and uw.get_default_model().has_units() \
            and uw.is_nondimensional_scaling_active():
        with pytest.raises(ValueError, match=_HINT):    # a converted copy (#1332)
            v[...] = _value(T, 9.0)
        return
    v[...] = _value(T, 9.0)                         # a view: the write lands
    np.testing.assert_allclose(_shown(T)[:2], 9.0)


# Without units a fancy-index slice is NumPy's plain copy, as on development.

@pytest.fixture
def plain_field(_no_strict_units):
    return _make_field("no-units")


@pytest.mark.parametrize("kind", list(_KEYS))
def test_without_units_a_fancy_slice_is_a_plain_writable_copy(plain_field, kind):
    T = plain_field
    v = T.array[_key(T, kind)]
    assert v.flags.writeable
    v[...] = 9.0                                 # the copy changes ...
    np.testing.assert_allclose(np.asarray(v), 9.0)
    np.testing.assert_allclose(_shown(T), 5.0)   # ... and the variable does not


def test_without_units_an_in_place_op_changes_the_copy_it_was_given(plain_field):
    """A helper that zeroes the array it was passed, a *= 0, keeps changing
    that array (no rebinding to a new one)."""
    T = plain_field
    v = T.array[[0, 2]]

    def zero(a):
        a *= 0

    zero(v)
    np.testing.assert_allclose(np.asarray(v), 0.0)
    np.testing.assert_allclose(_shown(T), 5.0)
