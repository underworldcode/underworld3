"""UnitAwareArray: the known refusals and limits left by #1333 (UNFILED 151).

* joins (concatenate, stack, vstack, hstack, column_stack, dstack) of
  compatible units were refused ([m, km]); they convert to the first array's
  units. A join of an array with units and a plain one was labelled with the
  units; it is refused, as ``+`` refuses it;
* np.where, np.clip and np.isclose were refused on arrays with units; they
  convert to one unit (a plain operand is read in it). np.allclose and
  np.array_equal compared the raw magnitudes (1 km "close to" 1 m); they
  convert too;
* np.multiply.at by a dimensionless quantity (200 percent) was refused; it
  scales by its value (2);
* degC == delta_degC answered False; a comparison of a temperature (degC,
  K) with a temperature difference is refused.

One rule for a plain operand, as in a join (and in +): a plain nonzero number
or array mixed with an array with units is refused, since it does not say its
units (a plain atol=2 meant 2 km). Zero is allowed (it is zero in any unit), and
so is rtol (dimensionless); np.isclose's default atol is in the array's units.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _ua(values, units):
    return UnitAwareArray(np.asarray(values, dtype=float), units=units)


def _q(value, units):
    return uw.scaling.units.Quantity(value, units)


def _in(x, units):
    """x's values in ``units``."""
    return _q(np.asarray(x), x.units).to(units).magnitude


# --- joins ---------------------------------------------------------------------

@pytest.mark.parametrize("join, shape", [
    (np.concatenate, (4,)), (np.hstack, (4,)), (np.stack, (2, 2)), (np.vstack, (2, 2)),
    (np.column_stack, (2, 2)), (np.dstack, (1, 2, 2)),
], ids=["concatenate", "hstack", "stack", "vstack", "column_stack", "dstack"])
def test_a_join_of_compatible_units_converts_to_the_first(join, shape):
    result = join([_ua([1.0, 2.0], "m"), _ua([1.0, 2.0], "km")])
    assert isinstance(result, UnitAwareArray) and result.shape == shape
    assert result.units == uw.scaling.units.m
    np.testing.assert_allclose(np.sort(np.asarray(result).ravel()), [1.0, 2.0, 1000.0, 2000.0])


@pytest.mark.parametrize("join", [np.concatenate, np.stack, np.column_stack],
                         ids=["concatenate", "stack", "column_stack"])
def test_a_join_of_incompatible_or_plain_operands_is_refused(join):
    with pytest.raises(ValueError, match="units"):
        join([_ua([1.0, 2.0], "m"), _ua([1.0, 2.0], "s")])
    with pytest.raises(ValueError, match="units"):
        join([_ua([1.0, 2.0], "m"), np.array([1.0, 2.0])])


def test_a_join_of_arrays_without_units_is_plain():
    result = np.concatenate([UnitAwareArray(np.array([1.0])), np.array([2.0])])
    np.testing.assert_allclose(np.asarray(result), [1.0, 2.0])
    assert getattr(result, "units", None) is None


# --- where, clip ---------------------------------------------------------------

def test_where_converts_its_branches():
    a, b = _ua([1.0, 2.0, 3.0], "m"), _ua([0.001, 0.001, 0.001], "km")
    result = np.where(np.array([True, False, True]), a, b)
    assert isinstance(result, UnitAwareArray) and result.units == uw.scaling.units.m
    np.testing.assert_allclose(np.asarray(result), [1.0, 1.0, 3.0])
    zeroed = np.where(np.asarray(a) > 1.5, a, 0.0)        # zero: allowed
    assert zeroed.units == uw.scaling.units.m
    np.testing.assert_allclose(np.asarray(zeroed), [0.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="units"):       # a plain nonzero branch
        np.where(np.asarray(a) > 1.5, a, 7.0)
    with pytest.raises(ValueError, match="units"):
        np.where(np.array([True, False, True]), a, _ua([1.0, 1.0, 1.0], "s"))


def test_where_with_a_condition_only_gives_indices():
    a = _ua([1.0, 2.0, 3.0], "m")
    (idx,) = np.where(a > _q(1.5, "m"))
    np.testing.assert_array_equal(idx, [1, 2])


def test_clip_takes_bounds_in_any_compatible_units():
    a = _ua([1.0, 500.0, 3000.0], "m")
    result = np.clip(a, _q(2.0, "m"), _q(1.0, "km"))
    assert result.units == uw.scaling.units.m
    np.testing.assert_allclose(np.asarray(result), [2.0, 500.0, 1000.0])
    np.testing.assert_allclose(np.asarray(np.clip(a, 0.0, _q(100.0, "m"))), [1.0, 100.0, 100.0])
    with pytest.raises(ValueError, match="units"):       # a plain nonzero bound
        np.clip(a, 0.0, 100.0)
    with pytest.raises(ValueError, match="units"):
        np.clip(a, _q(1.0, "s"), None)


# --- isclose, allclose, array_equal ------------------------------------------------

def test_isclose_and_allclose_convert_first():
    m, km = _ua([1000.0, 2000.0], "m"), _ua([1.0, 2.001], "km")
    np.testing.assert_array_equal(np.isclose(m, km, rtol=0.0, atol=_q(0.1, "m")), [True, False])
    np.testing.assert_array_equal(np.isclose(m, km, rtol=0.0, atol=_q(2.0, "m")), [True, True])
    assert np.allclose(m, _ua([1.0, 2.0], "km"))
    assert not np.allclose(_ua([1.0], "km"), _ua([1.0], "m"))       # 1 km is not 1 m
    with pytest.raises(ValueError, match="units"):                     # plain nonzero
        np.allclose(m, [1000.0, 2000.0])
    with pytest.raises(ValueError, match="units"):
        np.array_equal(m, [1000.0, 2000.0])
    with pytest.raises(ValueError, match="units"):                     # a plain atol
        np.isclose(m, km, atol=2.0)
    assert np.allclose(_ua([0.0, 0.0], "m"), 0.0)                      # zero: allowed
    np.testing.assert_array_equal(np.isclose(m, km, rtol=1e-3), [True, True])  # rtol plain
    assert np.array_equal(_ua([1.0, 2.0], "km"), _ua([1000.0, 2000.0], "m"))
    assert not np.array_equal(_ua([1.0], "km"), _ua([1.0], "m"))
    with pytest.raises(ValueError, match="units"):
        np.isclose(m, _ua([1.0, 2.0], "s"))


def test_isclose_of_temperatures_takes_atol_as_a_difference():
    c = _ua([20.0, 30.0], "degC")
    f = _ua([68.0, 86.5], "degF")                       # 20, 30.28 degC
    np.testing.assert_array_equal(
        np.isclose(c, f, rtol=0.0, atol=_q(0.1, "delta_degC")), [True, False])
    np.testing.assert_array_equal(
        np.isclose(c, f, rtol=0.0, atol=_q(0.5, "delta_degC")), [True, True])


# --- multiply.at by a dimensionless quantity ---------------------------------------

def test_multiply_at_by_a_dimensionless_quantity_scales():
    a = _ua([1.0, 2.0, 3.0], "m")
    np.multiply.at(a, [0, 2], _q(200.0, "percent"))
    np.testing.assert_allclose(np.asarray(a), [2.0, 2.0, 6.0])
    assert a.units == uw.scaling.units.m
    with pytest.raises(ValueError, match="units"):
        np.multiply.at(a, [0], _q(2.0, "m"))


# --- a temperature compared with a temperature difference ---------------------------

@pytest.mark.parametrize("op", [lambda a, b: a == b, lambda a, b: a < b, lambda a, b: a != b,
                                lambda a, b: np.isclose(a, b)],
                         ids=["eq", "lt", "ne", "isclose"])
def test_a_temperature_and_a_temperature_difference_do_not_compare(op):
    with pytest.raises(ValueError, match="difference"):
        op(_ua([20.0], "degC"), _ua([20.0], "delta_degC"))


def test_temperatures_on_different_scales_still_compare():
    np.testing.assert_array_equal(_ua([20.0], "degC") == _ua([293.15], "K"), [True])


def test_the_clip_method_keeps_the_units():
    a = _ua([1.0, 500.0, 3000.0], "m")
    result = a.clip(None, _q(0.1, "km"))
    assert isinstance(result, UnitAwareArray) and result.units == uw.scaling.units.m
    np.testing.assert_allclose(np.asarray(result), [1.0, 100.0, 100.0])
    np.testing.assert_allclose(np.asarray(a.clip(min=_q(2.0, "m"))), [2.0, 500.0, 3000.0])


@pytest.mark.parametrize("units", ["K", "degC", "degF"])
def test_any_temperature_and_a_temperature_difference_do_not_compare(units):
    with pytest.raises(ValueError, match="difference"):
        _ua([20.0], units) == _ua([20.0], "delta_degC")
    with pytest.raises(ValueError, match="difference"):
        np.isclose(_ua([20.0], units), _q(20.0, "delta_degC"))


def test_differences_compare_with_differences():
    np.testing.assert_array_equal(_ua([2.0], "delta_degC") == _ua([2.0], "delta_degC"), [True])


def test_an_atol_in_an_offset_unit_is_a_difference():
    c, f = _ua([20.0], "degC"), _ua([68.9], "degF")            # 20.5 degC
    np.testing.assert_array_equal(np.isclose(c, f, rtol=0.0, atol=_q(0.6, "degC")), [True])
    np.testing.assert_array_equal(np.isclose(c, f, rtol=0.0, atol=_q(0.4, "degC")), [False])
