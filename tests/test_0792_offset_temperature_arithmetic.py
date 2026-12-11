r"""Adding to and negating a temperature in an offset unit (#1376).

A quantity given in degC or degF is a point on that scale, stored in kelvin and
marked as such (#1376). The rule: follow pint where its answer does not
depend on the offset scale the point was written on, and refuse where it would
(20 degC and 68 degF are the same temperature).

- ``-q`` gave -293.15 K. Negating a point depends on the scale (-20 degC and
  -20 degF are different temperatures), so it is refused.
- ``q + q`` gave 586.3 K; pint refuses adding two points, and so does this.
- ``q + 5 delta_degC`` lost the mark, so ``(q + 5 delta_degC) * 2`` scaled the
  absolute temperature silently; the sum is a point and keeps it, also when the
  difference is a raw pint quantity (``5 * uw.units.delta_degC``).
- A point plus or minus an absolute temperature (``5 K``) is refused.
- A point less a point is a difference (``delta_degC``), which scales.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _degC(q):
    return float(q.to("degC").magnitude)


def test_negating_a_point_is_refused():
    with pytest.raises(ValueError, match="cannot be negated"):
        -uw.quantity(20, "degC")
    dT = uw.quantity(5, "delta_degC")
    assert float((-dT).to("K").magnitude) == pytest.approx(-5.0)    # a difference negates


def test_two_points_do_not_add():
    q = uw.quantity(20, "degC")
    with pytest.raises(ValueError, match="does not add"):
        q + q
    with pytest.raises(ValueError, match="does not add"):
        q + uw.quantity(50, "degF")


@pytest.mark.parametrize("make", [lambda: uw.quantity(5, "delta_degC"),
                                  lambda: 5 * uw.units.delta_degC],
                         ids=["uw-delta", "pint-delta"])
def test_a_point_and_a_difference_give_a_point(make):
    q = uw.quantity(20, "degC")
    for later in (q + make(), make() + q):
        assert _degC(later) == pytest.approx(25.0)
        with pytest.raises(ValueError, match="offset unit"):
            later * 2
    earlier = q - make()
    assert _degC(earlier) == pytest.approx(15.0)
    with pytest.raises(ValueError, match="offset unit"):
        earlier * 2


def test_a_point_and_an_absolute_temperature_are_refused():
    q = uw.quantity(20, "degC")
    with pytest.raises(ValueError, match="do not add: pint refuses it.*delta_deg"):
        q + uw.quantity(5, "K")
    with pytest.raises(ValueError, match="do not subtract: pint reads 5 K as an absolute "
                                         "temperature.*288.15"):
        q - uw.quantity(5, "K")
    with pytest.raises(ValueError, match="518.67"):       # the same, on the degF scale
        uw.quantity(68, "degF") - uw.quantity(5, "K")
    with pytest.raises(ValueError, match=r"^5 K \+ 20 deg.*delta_deg"):
        uw.quantity(5, "K") + q
    with pytest.raises(ValueError, match=r"^5 K \+ 20 deg"):    # pint on the left:
        5 * uw.units.K + q                                       # operands as written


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


def test_a_point_less_a_point_is_a_difference():
    dT = uw.quantity(30, "degC") - uw.quantity(20, "degC")
    assert "delta_degree_Celsius" in str(dT.units) or "delta_degC" in str(dT.units)
    assert float(dT.to("K").magnitude) == pytest.approx(10.0)
    assert float((dT * 2).to("K").magnitude) == pytest.approx(20.0)
    q0 = uw.quantity(20, "degC")
    assert _degC(q0 + dT) == pytest.approx(30.0)         # a point plus its difference
    # a point shown on another scale is the same point
    for shown in (q0.to("degC"), q0.to("degF")):
        for d in (q0 - shown, shown - q0):
            assert float(d.to("K").magnitude) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="offset unit"):
        q0.to("degF") * 2
    assert float((q0.to("K") * 2).to("K").magnitude) == pytest.approx(586.3)  # absolute


@pytest.mark.parametrize("make", [lambda: uw.quantity(5, "delta_degC"),
                                  lambda: 5 * uw.units.delta_degC],
                         ids=["uw-delta", "pint-delta"])
def test_a_difference_less_a_point_is_refused(make):
    with pytest.raises(ValueError, match=r"not a temperature on any.*\(q - dT\).*\(q2 - q1\)"):
        make() - uw.quantity(20, "degC")


@pytest.mark.parametrize("expr, outcome", [
    (lambda q, P: 5 * P.delta_degC + q, 25.0),               # __radd__, a point
    (lambda q, P: q + 5 * P.delta_degC, 25.0),
    (lambda q, P: q - 5 * P.delta_degC, 15.0),
    (lambda q, P: 5 * P.delta_degC - q, "refused"),          # __rsub__
    (lambda q, P: P.Quantity(30, "degC") - q, "10 delta"),   # __rsub__, a point
    (lambda q, P: q - P.Quantity(30, "degC"), "-10 delta"),
    (lambda q, P: P.Quantity(30, "degC") + q, "refused"),    # __radd__, two points
    (lambda q, P: q + P.Quantity(30, "degC"), "refused"),
], ids=["pint-delta+q", "q+pint-delta", "q-pint-delta", "pint-delta-q",
        "pint-point-q", "q-pint-point", "pint-point+q", "q+pint-point"])
def test_raw_pint_temperatures_on_either_side(expr, outcome):
    q, P = uw.quantity(20, "degC"), uw.units
    if outcome == "refused":
        with pytest.raises(ValueError):
            expr(q, P)
        return
    result = expr(q, P)
    if isinstance(outcome, str):                              # a difference
        assert float(result.to("K").magnitude) == pytest.approx(float(outcome.split()[0]))
    else:                                                     # a marked point
        assert _degC(result) == pytest.approx(outcome)
        with pytest.raises(ValueError, match="offset unit"):
            result * 2


def test_an_absolute_temperature_less_a_point_is_a_difference_on_its_scale():
    d = uw.quantity(300, "K") - uw.quantity(20, "degC")
    assert "delta" in str(d.units)
    assert float(d.to("K").magnitude) == pytest.approx(6.85)
    f = uw.quantity(300, "K") - uw.quantity(68, "degF")
    assert "delta" in str(f.units)
    assert float(f.to("K").magnitude) == pytest.approx(6.85)


def test_a_refusal_of_an_array_is_a_message():
    import numpy as np
    q = uw.quantity(np.array([20.0, 30.0]), "degC")
    with pytest.raises(ValueError, match="offset unit"):
        q * 2
    with pytest.raises(ValueError, match="does not add"):
        q + q


@pytest.mark.parametrize("make", [
    lambda q: q + 0, lambda q: 0 + q, lambda q: q - 0, lambda q: q + 0.0,
    lambda q: np.float64(0) + q, lambda q: sum([q]),
], ids=["q+0", "0+q", "q-0", "q+0.0", "numpy-0+q", "sum"])
def test_a_plain_zero_keeps_the_point(make):
    """pint takes a plain zero beside a quantity; the result dropped the point's
    mark, so sum([q]) * 2 gave 586.3 K. It is the same point, still marked."""
    kept = make(uw.quantity(20, "degC"))
    assert float(kept.to("degC").magnitude) == pytest.approx(20.0)
    with pytest.raises(ValueError, match="cannot be multiplied"):
        kept * 2
    with pytest.raises(ValueError, match="cannot be negated"):
        -kept


@pytest.mark.parametrize("zero", [0, 0.0, np.float64(0)], ids=["int", "float", "numpy"])
def test_zero_less_a_point_is_refused_as_a_negation(zero):
    """0 - q is -q, which is refused: it gave -293.15 K."""
    with pytest.raises(ValueError, match="cannot be negated"):
        zero - uw.quantity(20, "degC")
