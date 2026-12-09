r"""Offset temperatures and comparisons with pint quantities (#1376).

- ``uw.quantity(20, "degC") * 2`` gave 586.3 K: the quantity is stored in
  kelvin, so scaling a point on the Celsius scale doubled the absolute
  temperature, where pint refuses ``(20 degC) * 2``. It is now refused, with
  the two fixes named. A difference of such temperatures is a plain kelvin
  quantity and scales.
- ``uw.quantity(20, "K") == 20 * uw.units.K`` read False, and ``<`` raised,
  with the pint quantity on either side. Comparisons now go through pint,
  offset units included.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


@pytest.mark.parametrize("operation", ["q * 2", "2 * q", "q / 2", "2 / q", "q ** 2",
                                       "q * uw.quantity(3, 'm')"])
def test_scaling_an_offset_temperature_is_refused(operation):
    q = uw.quantity(20, "degC")
    with pytest.raises(ValueError, match=r'q.to\("K"\)'):
        eval(operation)


def test_an_absolute_or_difference_temperature_scales():
    q = uw.quantity(20, "degC")
    assert float((q.to("K") * 2).to("K").magnitude) == pytest.approx(586.3)
    dT = uw.quantity(30, "degC") - q                    # a difference: 10 K
    assert float((dT * 2).to("K").magnitude) == pytest.approx(20.0)
    assert float((uw.quantity(3e-5, "1/K") * dT).magnitude) == pytest.approx(3e-4)


@pytest.mark.parametrize("pint_on_the_left", [False, True])
def test_comparisons_with_a_pint_quantity_agree_with_pint(pint_on_the_left):
    a, b, c = uw.quantity(20, "K"), 20 * uw.units.K, 30 * uw.units.K
    if pint_on_the_left:
        assert b == a and not (b != a)
        assert b < uw.quantity(30, "K") and c > a and b <= a and c >= a
    else:
        assert a == b and not (a != b)
        assert a < c and not (a > c) and a <= b and a >= b


def test_comparisons_across_offset_units():
    assert uw.quantity(20, "degC") == uw.units.Quantity(20, "degC")
    assert uw.quantity(20, "degC") == uw.quantity(293.15, "K")
    assert uw.quantity(20, "degC") < uw.units.Quantity(30, "degC")


@pytest.mark.parametrize("operation, verb", [("q * 2", "multiplied"), ("q / 2", "divided"),
                                             ("q ** 2", "raised to a power")])
def test_the_refusal_reads_as_english(operation, verb):
    q = uw.quantity(20, "degC")
    with pytest.raises(ValueError, match=f"cannot be {verb}"):
        eval(operation)


@pytest.mark.parametrize("operation", [
    lambda a, q: a * q,
    lambda a, q: q * a,
    lambda a, q: a / q,
    lambda a, q: q / a,
    lambda a, q: np.multiply(a, q),
    lambda a, q: np.divide(a, q),
], ids=["array*q", "q*array", "array/q", "q/array", "np.multiply", "np.divide"])
def test_scaling_an_offset_temperature_by_an_array_is_refused_on_either_side(operation):
    """UnitAwareArray(m) * uw.quantity(20, "degC") gave 586.3 K m: the array
    saw the stored kelvin, not the point. Refused with the array on either
    side, as with a number."""
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    a = UnitAwareArray(np.array([1.0, 2.0]), units="m")
    with pytest.raises(ValueError, match=r'q.to\("K"\)'):
        operation(a, uw.quantity(20, "degC"))
    absolute = a * uw.quantity(20, "degC").to("K")
    assert np.allclose(np.asarray(absolute), [293.15, 586.3])
    difference = a * uw.quantity(5, "delta_degC")
    assert np.allclose(np.asarray(difference), [5.0, 10.0])
