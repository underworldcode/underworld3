r"""The source-term dimension check in a model without reference quantities.

A source term's dimension is that of its flux's divergence. The check read the
flux's units and divided by a length. In a model without reference quantities
the coordinates carry no units, so the flux of a field with units read as the
coefficient times the field's units, with no 1/m from the gradient: a heating
rate ``q(2, "K/s")`` on a Poisson equation with a diffusivity in m**2/s was
refused, and the check asked for [length]*[temperature]/[time]. With reference
quantities it was accepted.

The coefficient is now read as the flux over the gradient, both read the same
way, and the source as the coefficient times the field's units over a length
squared, a coordinate counting as metres as in the rest of such a model. The same
heating rate is accepted with and without reference quantities, and a source of
the wrong dimension is refused in both.
"""
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(params=[False, True], ids=["no-references", "references"])
def poisson(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)          # a field with units without references
    if request.param:
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
            temperature=q(1000, "K"))
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
            maxCoords=(q(1000, "km"), q(1000, "km")))
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
    T = uw.discretisation.MeshVariable("T_sc", mesh, 1, degree=1, units="K")
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.constitutive_model.Parameters.diffusivity = q(1.0e-6, "m**2/s")
    yield s, request.param
    uw.use_strict_units(strict)
    uw.reset_default_model()


def test_a_heating_rate_is_accepted(poisson):
    s, references = poisson
    s.f = q(2, "K/s")
    if not references:
        assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0)      # SI


def test_a_heating_rate_in_other_units_is_its_si_value_without_references(poisson):
    s, references = poisson
    if references:
        pytest.skip("the value is non-dimensional with reference quantities")
    s.f = q(7.2, "K/hour")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(7.2 / 3600.0)


@pytest.mark.parametrize("wrong", ["K", "K*m/s", "Pa"])
def test_a_source_of_the_wrong_dimension_is_refused(poisson, wrong):
    s, _references = poisson
    with pytest.raises(ValueError, match="divergence of its flux"):
        s.f = q(2, wrong)


def test_a_named_source_is_checked(poisson):
    s, _references = poisson
    s.f = uw.expression("S_ok", q(2, "K/s"), "a heating rate")
    with pytest.raises(ValueError, match="divergence of its flux"):
        s.f = uw.expression("S_wrong", q(2, "K*m/s"), "a wrong source")


def test_a_named_source_of_a_named_source_is_checked(poisson):
    s, _references = poisson
    inner = uw.expression("S_in", q(2, "K*m/s"), "a wrong source")
    with pytest.raises(ValueError, match="divergence of its flux"):
        s.f = uw.expression("S_out", 2 * inner, "twice a wrong source")


def test_a_diffusivity_without_units_is_not_compared_without_references():
    """The source's dimension is unknown, and not compared: any source is taken."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        T = uw.discretisation.MeshVariable("T_nu", mesh, 1, degree=1, units="K")
        s = uw.systems.Poisson(mesh, u_Field=T)
        s.constitutive_model = uw.constitutive_models.DiffusionModel
        s.constitutive_model.Parameters.diffusivity = 1.0
        for source in (q(2, "K/s"), q(2, "K*m/s"), q(2, "Pa")):
            s.f = source
    finally:
        uw.use_strict_units(strict)
        uw.reset_default_model()


def test_a_named_source_holding_a_field_is_not_compared(poisson):
    """A quantity times a field reads without the field's units (1/s for a K/s
    source), so a named source that holds a field is taken, not compared."""
    s, _references = poisson
    T = s.Unknowns.u
    s.f = uw.expression("S_T", q(2, "1/s") * T, "a rate times the field")
