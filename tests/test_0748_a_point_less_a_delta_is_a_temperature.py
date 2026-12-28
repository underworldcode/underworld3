r"""A point less a temperature difference is a temperature, and is labelled so.

``T - uw.quantity(5, "delta_degC")``, with T a named 20 degC, is 288.15 K but was
labelled ``delta_degree_Celsius``; ``T - dT`` with dT a named difference was too.
A difference label on an absolute temperature turns into a wrong conversion later
(``.to("degC")`` of 288.15 delta_degC is not 15 degC). The sum is now labelled by
what it is: a temperature (kelvin) when its absolute terms' coefficients sum to 1,
a difference when they sum to 0, labelled kelvin too (the size of the value).
Each result is converted from its value and its label.

A sum or difference of a named temperature and a temperature stays lazy, so a
later reassignment of the named one is seen. ``T + q`` and ``T + dT`` were folded
into a new quantity when built, and kept the old value after ``T`` was
reassigned. A point plus a point is still refused when it is built. Every case
runs without reference quantities and with them (scaling on).
"""
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_T_REF = 100.0   # the reference temperature, in kelvin, when references are on


@pytest.fixture(autouse=True, params=["no-references", "references"])
def model(request):
    uw.reset_default_model()
    if request.param == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"),
            temperature=q(_T_REF, "K"))
    yield request.param
    uw.reset_default_model()


def _expr(name, value):
    return uw.expression(name, value, name)


def _as_quantity(e):
    """The result as a quantity, from its value and its label alone."""
    value = float(uw.unwrap(e, keep_constants=False))
    if uw.get_default_model().has_units_active():
        value *= _T_REF      # unwrap's value is scaled by the reference temperature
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


@pytest.mark.parametrize("make, new_T, new_dT, kelvin", [
    (lambda T, dT: T - q(5, "delta_degC"), q(40, "degC"), None, 308.15),
    (lambda T, dT: T - q(9, "delta_degF"), q(40, "degC"), None, 308.15),
    (lambda T, dT: T - q(10, "degC"), q(40, "degC"), None, 30.0),
    (lambda T, dT: T + q(5, "delta_degC"), q(40, "degC"), None, 318.15),
    (lambda T, dT: q(5, "delta_degC") + T, q(40, "degC"), None, 318.15),
    (lambda T, dT: T + dT, q(40, "degC"), q(7, "delta_degC"), 320.15),
    (lambda T, dT: dT + T, q(40, "degC"), q(7, "delta_degC"), 320.15),
    (lambda T, dT: T - dT, q(40, "degC"), q(7, "delta_degC"), 306.15),
], ids=["point-less-bare-delta", "point-less-bare-delta-degF", "point-less-bare-point",
        "point-plus-bare-delta", "bare-delta-plus-point", "point-plus-named-delta",
        "named-delta-plus-point", "point-less-named-delta"])
def test_a_temperature_sum_follows_a_reassignment(make, new_T, new_dT, kelvin):
    """Built, then the named temperature (and the named difference) reassigned:
    the result is the new value, labelled as before (a point, or a difference)."""
    T, dT = _expr("T_re", q(20, "degC")), _expr("dT_re", q(5, "delta_degC"))
    result = make(T, dT)
    T.sym = new_T
    if new_dT is not None:
        dT.sym = new_dT
    assert _as_quantity(result).to("K")._pint_qty.magnitude == pytest.approx(kelvin)


@pytest.mark.parametrize("make", [
    lambda T, T2: T + q(10, "degC"),
    lambda T, T2: q(10, "degC") + T,
    lambda T, T2: T + T2,
], ids=["point-plus-bare-point", "bare-point-plus-point", "point-plus-named-point"])
def test_a_point_plus_a_point_is_still_refused(make):
    """Its answer depends on the scale's offset; kept lazy, it is still refused
    when it is built."""
    T, T2 = _expr("T_pp", q(20, "degC")), _expr("T2_pp", q(30, "degC"))
    with pytest.raises(ValueError, match="addition of two temperatures in an offset unit"):
        make(T, T2)
