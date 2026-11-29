r"""A point less a temperature difference is a temperature, and is labelled so
(row 128).

``T - uw.quantity(5, "delta_degC")``, with T a named 20 degC, is 288.15 K but was
labelled ``delta_degree_Celsius``; ``T - dT`` with dT a named difference was too.
A difference label on an absolute temperature turns into a wrong conversion later
(``.to("degC")`` of 288.15 delta_degC is not 15 degC). The sum is now labelled by
what it is: a temperature (kelvin) when its absolute terms' coefficients sum to 1,
a difference when they sum to 0. Each result is converted with ``.to("K")`` and
``.to("degC")`` from its value and its label.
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


@pytest.mark.parametrize("make", [
    lambda T, dT, T2: T2 - T,
    lambda T, dT, T2: q(30, "degC") - T,
    lambda T, dT, T2: T - q(10, "degC"),
], ids=["point-less-named-point", "bare-point-less-point", "point-less-bare-point"])
def test_a_point_less_a_point_is_a_difference(make):
    T, dT, T2 = _expr("T_d", q(20, "degC")), _expr("dT_d", q(5, "delta_degC")), \
        _expr("T2_d", q(30, "degC"))
    e = make(T, dT, T2)
    assert "delta" in str(uw.get_units(e))
    assert abs(_as_quantity(e).to("K")._pint_qty.magnitude) == pytest.approx(10.0)
