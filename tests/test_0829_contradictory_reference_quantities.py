"""Reference quantities that contradict each other are refused (#1468).

Three quantities fix the length, time and mass scales of a mechanical model.
A fourth whose dimensions the first three already cover (a density beside a
depth, a viscosity and a velocity) was folded into a least-squares fit that
matched none of them: the mesh was stored in a length of 6.99e10 m while the
viscosity and velocity kept their own values, and a Stokes solve failed.

``set_reference_quantities`` now walks the quantities in the order given. A
quantity whose dimensions are covered by the ones before it is an extra one:
it is accepted when it agrees with the value they imply, within a relative
tolerance of ``REFERENCE_QUANTITY_RTOL``, and refused otherwise, before
anything on the model changes. The message names the extra quantity, gives the
value the others imply, and says to set it as an ordinary parameter. A
quantity that sets no scale (dimensionless, or with a dimension other than
length, time, mass and temperature) is refused too.
"""
import numpy as np
import pytest
import underworld3 as uw
from underworld3 import model as uw_model
from underworld3.scaling import _scaling

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity

DEPTH = q(500, "km")
ETA = q(1e21, "Pa*s")
VEL = q(5, "cm/yr")


def _implied_density():
    """The density the depth, viscosity and velocity imply: M / L**3 with
    M = eta L T and T = L / v, so eta / (L v)."""
    L = DEPTH.to("m").magnitude
    v = VEL.to("m/s").magnitude
    return ETA.to("Pa*s").magnitude / (L * v)          # kg/m**3


@pytest.fixture(autouse=True)
def _clean():
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    _scaling.COEFFICIENTS = None
    yield
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    _scaling.COEFFICIENTS = None


def _scales(model):
    return {k: float(v.to_base_units().magnitude) for k, v in model._fundamental_scales.items()}


def _three(model):
    model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                   plate_velocity=VEL)


# --- a contradictory extra is refused, naming it and the implied value ------

def test_a_density_the_others_do_not_imply_is_refused():
    model = uw.get_default_model()
    with pytest.raises(ValueError) as info:
        model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL,
                                       material_density=q(3300, "kg/m**3"))
    message = str(info.value)
    assert "material_density" in message
    assert f"{_implied_density():.4g}" in message, message
    assert "ordinary parameter" in message
    for name in ("domain_depth", "material_viscosity", "plate_velocity"):
        assert name in message


def test_a_refused_call_leaves_a_model_without_references_unchanged():
    model = uw.get_default_model()
    with pytest.raises(ValueError):
        model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL,
                                       material_density=q(3300, "kg/m**3"))
    assert not model.has_units()
    assert not getattr(model, "_reference_quantities", None)
    assert not getattr(model, "_fundamental_scales", None)
    assert "reference_quantities" not in model.metadata
    assert uw.scaling.non_dimensionalise(q(1, "km")) == pytest.approx(1000.0)


def test_a_refused_second_call_keeps_the_first_calls_scales():
    model = uw.get_default_model()
    _three(model)
    before = _scales(model)
    names_before = set(model._reference_quantities)
    with pytest.raises(ValueError, match="material_density"):
        model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL,
                                       material_density=q(3300, "kg/m**3"))
    assert _scales(model) == before
    assert set(model._reference_quantities) == names_before
    assert set(model.metadata["reference_quantities"]) == names_before


# --- an extra that agrees is accepted -------------------------------------

def test_a_density_the_others_imply_is_accepted_in_other_units():
    model = uw.get_default_model()
    _three(model)
    three = _scales(model)
    uw.reset_default_model()
    model = uw.get_default_model()
    model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                   plate_velocity=VEL,
                                   material_density=q(_implied_density() / 1000, "g/cm**3"))
    for k, v in three.items():
        assert _scales(model)[k] == pytest.approx(v, rel=1e-9)


@pytest.mark.parametrize("factor, refused", [(1 + 1e-7, False), (1 - 1e-7, False),
                                             (1 + 1e-5, True), (1 - 1e-5, True)])
def test_the_tolerance_is_the_stated_one(factor, refused):
    assert uw_model.REFERENCE_QUANTITY_RTOL == 1e-6
    model = uw.get_default_model()
    call = lambda: model.set_reference_quantities(
        domain_depth=DEPTH, material_viscosity=ETA, plate_velocity=VEL,
        material_density=q(_implied_density() * factor, "kg/m**3"))
    if refused:
        with pytest.raises(ValueError, match="material_density"):
            call()
    else:
        call()
        assert model.has_units()


# --- which quantity is the extra one: the one whose dimensions the earlier
# ones already cover, so the last given ---------------------------------------

def test_the_extra_is_the_quantity_given_last():
    model = uw.get_default_model()
    with pytest.raises(ValueError) as info:
        model.set_reference_quantities(material_density=q(3300, "kg/m**3"),
                                       domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL)
    message = str(info.value)
    assert message.startswith("plate_velocity"), message


def test_two_lengths_that_differ_are_refused():
    model = uw.get_default_model()
    with pytest.raises(ValueError) as info:
        model.set_reference_quantities(length=q(1000, "km"), domain_depth=q(2900, "km"),
                                       material_viscosity=ETA, plate_velocity=VEL)
    message = str(info.value)
    assert message.startswith("domain_depth") and "1000 kilometer" in message, message


def test_two_lengths_that_agree_in_different_units_are_accepted():
    model = uw.get_default_model()
    model.set_reference_quantities(length=q(1000, "km"), domain_depth=q(1e6, "m"),
                                   material_viscosity=ETA, plate_velocity=VEL)
    assert _scales(model)["length"] == pytest.approx(1e6, rel=1e-12)


# --- temperature is a dimension of its own ---------------------------------

def test_a_temperature_beside_the_mechanical_three_is_not_an_extra():
    model = uw.get_default_model()
    model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                   plate_velocity=VEL, temperature_difference=q(1300, "K"))
    assert _scales(model)["temperature"] == pytest.approx(1300.0)


def test_two_temperatures_that_differ_are_refused():
    model = uw.get_default_model()
    with pytest.raises(ValueError) as info:
        model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL, temperature_difference=q(1300, "K"),
                                       surface_temperature=q(273, "K"))
    message = str(info.value)
    assert message.startswith("surface_temperature") and "1300 kelvin" in message, message


# --- a quantity that sets no scale ------------------------------------------

@pytest.mark.parametrize("value", [q(0.5, "dimensionless"), q(1, "mol"),
                                   q(8.3, "J/mol/K")], ids=["dimensionless", "mol", "J/mol/K"])
def test_a_quantity_that_sets_no_scale_is_refused(value):
    model = uw.get_default_model()
    with pytest.raises(ValueError) as info:
        model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                       plate_velocity=VEL, extra_quantity=value)
    message = str(info.value)
    assert message.startswith("extra_quantity") and "ordinary parameter" in message, message
    assert not model.has_units()


# --- a second call replaces the first ---------------------------------------

def test_a_second_call_replaces_the_first_in_the_stored_metadata():
    """Each call gives the whole set. The scales already followed the second
    call; the stored metadata kept names from the first call too."""
    model = uw.get_default_model()
    model.set_reference_quantities(domain_depth=DEPTH, material_viscosity=ETA,
                                   plate_velocity=VEL, temperature_difference=q(1300, "K"))
    model.set_reference_quantities(domain_depth=q(1000, "km"), material_viscosity=ETA,
                                   plate_velocity=VEL)
    assert set(model._reference_quantities) == {"domain_depth", "material_viscosity",
                                                "plate_velocity"}
    assert set(model.metadata["reference_quantities"]) == set(model._reference_quantities)
    assert "temperature" not in model._fundamental_scales
    assert _scales(model)["length"] == pytest.approx(1e6)
