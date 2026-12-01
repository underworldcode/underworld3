r"""Arithmetic with a pint quantity on the left of a uw.quantity.

pint read a UWQuantity on its right as a bare number, so
``(6 * uw.units.m) / uw.quantity(2, "m")`` gave 3 [1/m] m,
``(6 m) * uw.quantity(2, "m")`` gave 12 m, and ``(6 m) + uw.quantity(2, "m")``
raised. The thermal-convection units example computed its Rayleigh number from
raw pint inputs over a uw.quantity diffusivity and printed 1.26e6 [s/m**2],
beside "Dimensionless: True". Each result is checked against the same
arithmetic with the uw.quantity on the left.
"""
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


@pytest.mark.parametrize("op", ["/", "*", "+", "-"])
def test_pint_on_the_left_gives_what_uw_quantity_on_the_left_gives(op):
    a, b = 6 * uw.units.m, uw.quantity(2, "m")
    left = {"/": a / b, "*": a * b, "+": a + b, "-": a - b}[op]
    right = {"/": uw.quantity(6, "m") / b, "*": uw.quantity(6, "m") * b,
             "+": uw.quantity(6, "m") + b, "-": uw.quantity(6, "m") - b}[op]
    assert (1 * uw.units(str(left.units))).dimensionality == (1 * uw.units(str(right.units))).dimensionality
    assert float(left.to(str(right.units)).magnitude) == pytest.approx(float(right.magnitude))


def test_a_rayleigh_number_from_mixed_forms_is_dimensionless():
    rho = 3300 * uw.units.kg / uw.units.m**3
    g = 9.81 * uw.units.m / uw.units.s**2
    alpha = 3e-5 / uw.units.K
    dT = 1000 * uw.units.K
    L = 1000 * uw.units.km
    eta = 1e21 * uw.units.Pa * uw.units.s
    kappa = uw.quantity(1e-6, "m**2/s")
    Ra = rho * g * alpha * dT * L**3 / (eta * kappa)
    assert not dict((1 * uw.units(str(Ra.units))).dimensionality)
    assert float(Ra.to("dimensionless").magnitude) == pytest.approx(
        3300 * 9.81 * 3e-5 * 1000 * 1e18 / (1e21 * 1e-6))
