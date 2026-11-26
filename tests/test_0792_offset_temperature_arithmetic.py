r"""Adding to and negating a temperature in an offset unit (UNFILED 74).

A quantity given in degC or degF is a point on that scale, stored in kelvin and
marked as such (UNFILED 69). Its arithmetic follows pint's:

- ``-q`` gave -293.15 K; pint gives -20 degC, the point on the same scale.
- ``q + q`` gave 586.3 K; pint refuses adding two points.
- ``q + 5 delta_degC`` lost the mark, so ``(q + 5 delta_degC) * 2`` scaled the
  absolute temperature silently; the sum is a point and keeps it.
- A point less a point is a difference, which scales.
"""
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _degC(q):
    return float(q.to("degC").magnitude)


def test_negating_a_point_is_the_point_on_the_same_scale():
    q = uw.quantity(20, "degC")
    assert _degC(-q) == pytest.approx(-20.0)
    with pytest.raises(ValueError, match="offset unit"):
        (-q) * 2


def test_two_points_do_not_add():
    q = uw.quantity(20, "degC")
    with pytest.raises(ValueError, match="does not add"):
        q + q
    with pytest.raises(ValueError, match="does not add"):
        q + uw.quantity(50, "degF")


@pytest.mark.parametrize("step", [uw.quantity(5, "delta_degC"), uw.quantity(5, "K")],
                         ids=["delta_degC", "K"])
def test_a_point_and_a_difference_give_a_point(step):
    q = uw.quantity(20, "degC")
    for later in (q + step, step + q):
        assert _degC(later) == pytest.approx(25.0)
        with pytest.raises(ValueError, match="offset unit"):
            later * 2
    earlier = q - step
    assert _degC(earlier) == pytest.approx(15.0)
    with pytest.raises(ValueError, match="offset unit"):
        earlier * 2


def test_a_point_less_a_point_is_a_difference():
    dT = uw.quantity(30, "degC") - uw.quantity(20, "degC")
    assert float(dT.to("K").magnitude) == pytest.approx(10.0)
    assert float((dT * 2).to("K").magnitude) == pytest.approx(20.0)


def test_a_difference_less_a_point_is_refused():
    with pytest.raises(ValueError, match="no meaning"):
        uw.quantity(5, "delta_degC") - uw.quantity(20, "degC")


def test_an_absolute_temperature_less_a_point_is_in_kelvin():
    d = uw.quantity(300, "K") - uw.quantity(20, "degC")
    assert float(d.to("K").magnitude) == pytest.approx(6.85)
    assert float((d * 2).to("K").magnitude) == pytest.approx(13.7)
