"""Unit-aware arrays follow the offset-temperature rule of uw.quantity (#1376).

A temperature on an offset scale (degC, degF) is a point; a ``delta_`` unit is a
difference; kelvin is an absolute temperature. The rule (as for uw.quantity):
follow pint where its answer does not depend on the offset scale the point was
written on and is what the expression means, and refuse otherwise:

- point - point is a difference; point +/- difference is a point;
- absolute - point is a difference, in the point's ``delta_`` unit;
- refused: point + point, difference - point, point + absolute, point - absolute
  (``T - 5 K`` means a step down, where pint reads 5 K as absolute), and
  negating a point.

A uw.quantity in degC is stored in kelvin and marked as a point. An array read it
as an absolute temperature: delta_degC_array + q(20 degC) gave 294.15 labelled
delta_degC, and K_array + q(20 degC) added two absolute temperatures. A marked
quantity is now read as the point it is.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _ua(values, units):
    return UnitAwareArray(np.asarray(values, dtype=float), units=units)


def _in(result, units):
    return uw.scaling.units.Quantity(np.asarray(result), result.units).to(units).magnitude


_OTHER = {
    "array": lambda v, u: _ua([v, v], u),
    "pint": lambda v, u: uw.scaling.units.Quantity(v, u),
    "uw-quantity": lambda v, u: uw.quantity(v, u),
}


@pytest.mark.parametrize("kind", list(_OTHER))
def test_a_point_less_a_point_is_a_difference(kind):
    d = _ua([30.0, 40.0], "degC") - _OTHER[kind](10.0, "degC")
    assert str(d.units).startswith("delta_"), d.units
    np.testing.assert_allclose(_in(d, "delta_degC"), [20.0, 30.0])


@pytest.mark.parametrize("kind", list(_OTHER))
def test_a_point_and_a_difference_give_a_point(kind):
    later = _ua([20.0, 30.0], "degC") + _OTHER[kind](5.0, "delta_degC")
    assert later.units == uw.scaling.units.degC
    np.testing.assert_allclose(np.asarray(later), [25.0, 35.0])
    earlier = _ua([20.0, 30.0], "degC") - _OTHER[kind](5.0, "delta_degC")
    np.testing.assert_allclose(np.asarray(earlier), [15.0, 25.0])


@pytest.mark.parametrize("kind", list(_OTHER))
def test_a_difference_plus_a_point_is_a_point(kind):
    """Row 194: delta_degC + q(20 degC) gave 294.15 labelled delta_degC."""
    result = _ua([1.0, 2.0], "delta_degC") + _OTHER[kind](20.0, "degC")
    assert result.units == uw.scaling.units.degC, result.units
    np.testing.assert_allclose(np.asarray(result), [21.0, 22.0])


@pytest.mark.parametrize("kind", list(_OTHER))
def test_an_absolute_temperature_less_a_point_is_a_difference_on_its_scale(kind):
    d = _ua([300.0, 310.0], "K") - _OTHER[kind](20.0, "degC")        # 293.15 K
    assert str(d.units).startswith("delta_"), d.units
    np.testing.assert_allclose(_in(d, "delta_degC"), [6.85, 16.85])


@pytest.mark.parametrize("kind", list(_OTHER))
@pytest.mark.parametrize("op, a_units, b_units", [
    ("+", "degC", "degC"),            # point + point
    ("-", "delta_degC", "degC"),      # difference - point
    ("+", "degC", "K"),               # point + absolute
    ("+", "K", "degC"),               # absolute + point (row 194: added absolutes)
    ("-", "degC", "K"),               # point - absolute: a step down is meant
], ids=["point+point", "difference-point", "point+absolute", "absolute+point",
        "point-absolute"])
def test_the_refused_combinations(kind, op, a_units, b_units):
    a, b = _ua([20.0, 30.0], a_units), _OTHER[kind](5.0, b_units)
    with pytest.raises(ValueError):
        a + b if op == "+" else a - b


@pytest.mark.parametrize("negate", [lambda a: -a, np.negative, lambda a: 0 - a],
                         ids=["minus", "np.negative", "zero-minus"])
def test_negating_a_point_is_refused_and_a_difference_negates(negate):
    with pytest.raises(ValueError):
        negate(_ua([20.0], "degC"))
    d = negate(_ua([5.0], "delta_degC"))
    np.testing.assert_allclose(np.asarray(d), [-5.0])


def test_a_point_on_the_left_as_a_uw_quantity():
    q = uw.quantity(20.0, "degC")
    d = q - _ua([10.0, 15.0], "degC")
    assert str(d.units).startswith("delta_"), d.units
    np.testing.assert_allclose(_in(d, "delta_degC"), [10.0, 5.0])
    with pytest.raises(ValueError):
        q + _ua([10.0], "degC")
    with pytest.raises(ValueError):
        q - _ua([5.0], "K")


def test_an_absolute_quantity_is_not_a_point():
    """uw.quantity(..., "K") is absolute; .to("K") of a point is absolute too."""
    absolute = uw.quantity(20.0, "degC").to("K")
    d = _ua([300.0], "K") - absolute
    np.testing.assert_allclose(_in(d, "K"), [6.85])


@pytest.mark.parametrize("op", [lambda a: a + 0, lambda a: 0 + a, lambda a: a - 0,
                                lambda a: a + 0.0, lambda a: np.add(a, 0)],
                         ids=["a+0", "0+a", "a-0", "a+0.0", "np.add(a,0)"])
def test_a_plain_zero_keeps_the_point(op):
    """As q + 0 keeps a uw.quantity's mark (#1385): the same temperatures."""
    a = _ua([20.0, 30.0], "degC")
    result = op(a)
    assert result.units == uw.scaling.units.degC, result.units
    np.testing.assert_allclose(np.asarray(result), [20.0, 30.0])


def test_zero_less_a_point_stays_refused():
    with pytest.raises(ValueError):
        0 - _ua([20.0], "degC")
