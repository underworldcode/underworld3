r"""A point less a temperature difference is a temperature, and is labelled so
(row 128).

``T - uw.quantity(5, "delta_degC")``, with T a named 20 degC, is 288.15 K but was
labelled ``delta_degree_Celsius``; ``T - dT`` with dT a named difference was too.
A difference label on an absolute temperature turns into a wrong conversion later
(``.to("degC")`` of 288.15 delta_degC is not 15 degC). The sum is now labelled by
what it is: a temperature (kelvin) when its absolute terms' coefficients sum to 1,
a difference when they sum to 0, labelled kelvin too (the size of the value).
Each result is converted from its value and its label.
"""
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(autouse=True)
def fresh_model():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _expr(name, value):
    return uw.expression(name, value, name)


def _as_quantity(e):
    """The result as a quantity, from its value and its label alone."""
    value = float(uw.unwrap(e, keep_constants=False))
    return uw.quantity(value, str(uw.get_units(e)))


@pytest.mark.parametrize("make, kelvin", [
    (lambda T, dT, T2: T - q(5, "delta_degC"), 288.15),
    (lambda T, dT, T2: T - q(9, "delta_degF"), 288.15),
    (lambda T, dT, T2: T + q(5, "delta_degC"), 298.15),
    (lambda T, dT, T2: T - dT, 288.15),
    (lambda T, dT, T2: T + dT, 298.15),
    (lambda T, dT, T2: dT + T, 298.15),
], ids=["point-less-bare-delta-degC", "point-less-bare-delta-degF", "point-plus-bare-delta",
        "point-less-named-delta", "point-plus-named-delta", "named-delta-plus-point"])
def test_a_point_and_a_difference_make_a_temperature(make, kelvin):
    T, dT, T2 = _expr("T_lbl", q(20, "degC")), _expr("dT_lbl", q(5, "delta_degC")), \
        _expr("T2_lbl", q(30, "degC"))
    result = _as_quantity(make(T, dT, T2))
    assert result.to("K")._pint_qty.magnitude == pytest.approx(kelvin)
    assert result.to("degC").value == pytest.approx(kelvin - 273.15)


@pytest.mark.parametrize("make, kelvin", [
    (lambda T, dT, T2: T2 - T, 10.0),
    (lambda T, dT, T2: q(30, "degC") - T, 10.0),
    (lambda T, dT, T2: T - q(10, "degC"), 10.0),
], ids=["point-less-named-point", "bare-point-less-point", "point-less-bare-point"])
def test_a_point_less_a_point_is_a_kelvin_sized_difference(make, kelvin):
    T, dT, T2 = _expr("T_d", q(20, "degC")), _expr("dT_d", q(5, "delta_degC")), \
        _expr("T2_d", q(30, "degC"))
    assert abs(_as_quantity(make(T, dT, T2)).to("K")._pint_qty.magnitude) == pytest.approx(kelvin)


def _degF():
    return (_expr("F_f", q(68, "degF")), _expr("F2_f", q(86, "degF")),
            _expr("T2_f", q(30, "degC")), _expr("K1_f", q(300, "K")))


@pytest.mark.parametrize("make, kelvin", [
    (lambda F, F2, T2, K1: F2 - F, 10.0),
    (lambda F, F2, T2, K1: T2 - F, 10.0),
    (lambda F, F2, T2, K1: K1 - F, 6.85),
    (lambda F, F2, T2, K1: F - K1, -6.85),
], ids=["degF-less-degF", "degC-less-degF", "kelvin-less-degF", "degF-less-kelvin"])
def test_a_difference_with_a_degF_point_is_kelvin_sized(make, kelvin):
    """Its value is in kelvin; labelled delta_degF it read at 5/9 of its size."""
    d = _as_quantity(make(*_degF()))
    assert d.to("K")._pint_qty.magnitude == pytest.approx(kelvin)
    assert d.to("delta_degF")._pint_qty.magnitude == pytest.approx(kelvin * 9 / 5)


@pytest.mark.parametrize("make, kelvin", [
    (lambda F, F2, T2, K1: F - q(9, "delta_degF"), 288.15),
    (lambda F, F2, T2, K1: F + q(9, "delta_degF"), 298.15),
    (lambda F, F2, T2, K1: F + _expr("dC_f", q(5, "delta_degC")), 298.15),
], ids=["degF-less-bare-delta", "degF-plus-bare-delta", "degF-plus-named-delta"])
def test_a_degF_point_and_a_difference_make_a_temperature(make, kelvin):
    t = _as_quantity(make(*_degF()))
    assert t.to("K")._pint_qty.magnitude == pytest.approx(kelvin)
    assert t.to("degC").value == pytest.approx(kelvin - 273.15)
    assert t.to("degF").value == pytest.approx((kelvin - 273.15) * 9 / 5 + 32)
