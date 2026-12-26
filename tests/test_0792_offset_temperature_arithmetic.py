r"""Adding to, scaling and negating a temperature: in kelvin only.

A quantity given in degC or degF is stored in kelvin, but in arithmetic it was
read by a set of offset rules (#1376): a point plus a difference was a point,
a point less a point a difference, a point and 5 K refused, a point scaled
refused, and so on. The rule now: arithmetic with a temperature needs kelvin.
Every form with an unconverted degC or degF temperature is refused with one
message, which says to convert it first, ``uw.quantity(20, "degC").to("K")``,
and to give a temperature difference in K. Converted, each form is ordinary
kelvin arithmetic. A raw pint temperature in degC is taken as a uw quantity
(stored in kelvin), so it is refused the same way.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

_REFUSED = r'needs kelvin.*\.to\("K"\)'
q = uw.quantity


def _K(magnitude):
    return float(magnitude.to("K").magnitude)


@pytest.mark.parametrize("form", [
    lambda c: -c,
    lambda c: c + c,
    lambda c: c + q(50, "degF"),
    lambda c: c + q(5, "delta_degC"),
    lambda c: q(5, "delta_degC") + c,
    lambda c: c - q(5, "delta_degC"),
    lambda c: q(5, "delta_degC") - c,
    lambda c: c + q(5, "K"),
    lambda c: c - q(5, "K"),
    lambda c: q(5, "K") + c,
    lambda c: q(300, "K") - c,
    lambda c: q(30, "degC") - c,
    lambda c: c * 2,
    lambda c: c + 5 * uw.units.delta_degC,
    lambda c: 5 * uw.units.delta_degC + c,
    lambda c: 5 * uw.units.K + c,
    lambda c: uw.units.Quantity(30, "degC") - c,
    lambda c: c - uw.units.Quantity(30, "degC"),
    lambda c: c + 0,
    lambda c: 0 + c,
    lambda c: c - 0,
    lambda c: np.float64(0) + c,
    lambda c: sum([c]),
    lambda c: 0 - c,
], ids=["negated", "plus-itself", "plus-degF", "plus-a-difference", "a-difference-plus",
        "less-a-difference", "a-difference-less", "plus-kelvin", "less-kelvin",
        "kelvin-plus", "kelvin-less", "degC-less", "times-2", "plus-a-pint-difference",
        "a-pint-difference-plus", "pint-kelvin-plus", "a-pint-degC-less", "less-a-pint-degC",
        "plus-zero", "zero-plus", "less-zero", "numpy-zero-plus", "sum", "zero-less"])
@pytest.mark.parametrize("unit, value", [("degC", 20), ("degF", 68)])
def test_arithmetic_with_an_unconverted_temperature_is_refused(form, unit, value):
    with pytest.raises(ValueError, match=_REFUSED):
        form(q(value, unit))


def test_a_raw_pint_degC_temperature_is_refused_too():
    with pytest.raises(ValueError, match=_REFUSED):
        q(300, "K") - uw.units.Quantity(20, "degC")
    with pytest.raises(ValueError, match=_REFUSED):
        uw.units.Quantity(20, "degC") + q(5, "K")


def test_converted_to_kelvin_each_form_is_kelvin_arithmetic():
    T = q(20, "degC").to("K")                                   # 293.15 K
    assert _K(-T) == pytest.approx(-293.15)
    assert _K(T + q(5, "delta_degC")) == pytest.approx(298.15)
    assert _K(q(5, "delta_degC") + T) == pytest.approx(298.15)
    assert _K(T - q(5, "delta_degC")) == pytest.approx(288.15)
    assert _K(T - 5 * uw.units.delta_degC) == pytest.approx(288.15)
    assert _K(T + q(5, "K")) == pytest.approx(298.15)
    assert _K(q(300, "K") - T) == pytest.approx(6.85)
    assert _K(q(68, "degF").to("K") - T) == pytest.approx(0.0, abs=1e-12)
    assert _K((q(30, "degC").to("K") - T) * 2) == pytest.approx(20.0)
    assert _K(T * 2) == pytest.approx(586.3)
    assert _K(sum([T])) == pytest.approx(293.15)
    assert (T + q(5, "K")).to("degC").magnitude == pytest.approx(25.0)   # read in degC


def test_a_difference_alone_still_scales_and_negates():
    dT = q(5, "delta_degC")
    assert _K(-dT) == pytest.approx(-5.0)
    assert _K(dT * 2) == pytest.approx(10.0)


def test_an_array_in_degC_is_refused_and_converted_works():
    a = q(np.array([20.0, 30.0]), "degC")
    with pytest.raises(ValueError, match=_REFUSED):
        a * 2
    with pytest.raises(ValueError, match=_REFUSED):
        a + a
    k = a.to("K")
    assert np.allclose(np.asarray((k * 2).to("K").magnitude), [586.3, 606.3])


@pytest.mark.parametrize("expr", [lambda: uw.quantity(2) + 3 * uw.units.m,
                                  lambda: 3 * uw.units.m + uw.quantity(2),
                                  lambda: uw.quantity(2) - 3 * uw.units.m,
                                  lambda: 3 * uw.units.m - uw.quantity(2),
                                  lambda: uw.quantity(2) + 3 * uw.units.K,
                                  lambda: 3 * uw.units.K + uw.quantity(2),
                                  lambda: uw.quantity(2) + uw.units.Quantity(3, "degC"),
                                  lambda: uw.quantity(2) - uw.units.Quantity(3, "degC")],
                         ids=["uw+pint-m", "pint-m+uw", "uw-pint-m", "pint-m-uw",
                              "uw+pint-K", "pint-K+uw", "uw+pint-degC", "uw-pint-degC"])
def test_a_number_and_a_raw_pint_quantity_do_not_add(expr):
    """A raw pint quantity takes the uw.quantity path only when the other side
    has units and it is a temperature: 2 + 3 m gave 5 m, 2 + 3 K gave 5 K, and
    2 + 3 degC 278.15 K, unmarked."""
    import pint
    with pytest.raises((pint.DimensionalityError, TypeError, ValueError)):
        expr()
