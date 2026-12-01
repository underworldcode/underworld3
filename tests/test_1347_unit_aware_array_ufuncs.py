"""Elementwise ufuncs and powers on a UnitAwareArray carry its units (UNFILED 147).

np.sqrt, square, cbrt, reciprocal, abs, negative, positive, np.power with a
scalar exponent and the ** operator all returned a plain ndarray: the units
were dropped, so a length's square root or square read as a bare number. The
array now dispatches by ufunc class:

* powers (sqrt, cbrt, square, reciprocal, power or ** with a scalar exponent):
  the units are raised to that power. Offset units (degC) refuse, as pint does;
* sign and magnitude (absolute, fabs, negative, positive): the same units;
* transcendental (exp, log, sin, ...): a dimensionless input only, converted to
  plain numbers first (a ratio of lengths, degrees to radians); anything else
  is refused.

Arithmetic between arrays keeps its own handling; plain ndarrays are not
touched.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _ua(values, units):
    return UnitAwareArray(np.asarray(values, dtype=float), units=units)


def _units(x):
    return getattr(x, "units", None)


def _same(units, expected):
    return units is not None and (1 * units).to(expected).magnitude == pytest.approx(1.0)


@pytest.mark.parametrize("op, values, units, expected_values, expected_units", [
    (np.sqrt, [1.0, 4.0, 9.0], "m**2", [1.0, 2.0, 3.0], "m"),
    (np.cbrt, [1.0, 8.0, 27.0], "m**3", [1.0, 2.0, 3.0], "m"),
    (np.square, [1.0, 2.0, 3.0], "m", [1.0, 4.0, 9.0], "m**2"),
    (np.reciprocal, [1.0, 2.0, 4.0], "s", [1.0, 0.5, 0.25], "1/s"),
    (lambda a: np.power(a, 0.5), [1.0, 4.0, 9.0], "m**2", [1.0, 2.0, 3.0], "m"),
    (lambda a: a ** 2, [1.0, 2.0, 3.0], "m/s", [1.0, 4.0, 9.0], "m**2/s**2"),
    (lambda a: a ** 0.5, [4.0, 9.0], "m**2", [2.0, 3.0], "m"),
], ids=["sqrt", "cbrt", "square", "reciprocal", "power-scalar", "pow-operator-2", "pow-operator-half"])
def test_a_power_raises_the_units_to_it(op, values, units, expected_values, expected_units):
    result = op(_ua(values, units))
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), expected_units), _units(result)
    np.testing.assert_allclose(np.asarray(result), expected_values)


@pytest.mark.parametrize("op", [np.abs, np.fabs, np.negative, np.positive,
                                lambda a: -a, lambda a: +a, abs],
                         ids=["abs", "fabs", "negative", "positive", "neg-operator",
                              "pos-operator", "builtin-abs"])
def test_sign_and_magnitude_keep_the_units(op):
    a = _ua([-1.0, 2.0, -3.0], "kg")
    result = op(a)
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), "kg")
    np.testing.assert_allclose(np.asarray(result), op(np.asarray(a)))


def test_a_transcendental_takes_a_dimensionless_input():
    ratio = _ua([1.0, 2.0], "m/km")                     # dimensionless: 0.001, 0.002
    np.testing.assert_allclose(np.asarray(np.exp(ratio)), np.exp([0.001, 0.002]))
    angle = _ua([90.0, 180.0], "degree")
    np.testing.assert_allclose(np.asarray(np.sin(angle)), [1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("op", [np.exp, np.log, np.sin, np.tanh],
                         ids=["exp", "log", "sin", "tanh"])
def test_a_transcendental_of_a_dimensioned_input_is_refused(op):
    with pytest.raises(ValueError, match="dimensionless"):
        op(_ua([1.0, 2.0], "m"))


@pytest.mark.parametrize("op", [np.sqrt, np.square, lambda a: a ** 2, np.reciprocal],
                         ids=["sqrt", "square", "pow-operator", "reciprocal"])
def test_an_offset_unit_refuses_a_power(op):
    with pytest.raises(ValueError, match="offset"):
        op(_ua([10.0, 20.0], "degC"))


def test_an_exponent_with_units_or_varying_is_refused():
    a = _ua([1.0, 2.0], "m")
    with pytest.raises(ValueError, match="exponent"):
        np.power(a, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="exponent"):
        2.0 ** a


def test_an_array_without_units_is_left_alone():
    a = UnitAwareArray(np.array([1.0, 4.0]))
    result = np.sqrt(a)
    assert _units(result) is None
    np.testing.assert_allclose(np.asarray(result), [1.0, 2.0])
