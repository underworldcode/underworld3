r"""A body force is a force per unit volume.

``Stokes.bodyforce`` took a quantity of any dimension: m/s**2 (gravity without
the density), Pa and N were each non-dimensionalised by their own dimension and
used, with and without reference quantities. A quantity component, or a named
expression, or a sum of named quantities, of a dimension other than
[pressure]/[length] is now refused. A dimensionless quantity, a plain number and
any other expression are taken as before; with reference quantities, a plain
constant is taken in model units (a test relies on that; it is not refused as a
plain boundary value is).
"""
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(params=[False, True], ids=["no-references", "references"])
def stokes(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)          # fields with units without references
    if request.param:
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), viscosity=q(1e21, "Pa*s"),
            velocity=q(5, "cm/yr"), temperature=q(1500, "K"))
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
            maxCoords=(q(1000, "km"), q(1000, "km")))
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
    v = uw.discretisation.MeshVariable("v_bf", mesh, 2, degree=2, units="cm/yr")
    p = uw.discretisation.MeshVariable("p_bf", mesh, 1, degree=1, units="Pa")
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = q(1e21, "Pa*s")
    yield s
    uw.use_strict_units(strict)
    uw.reset_default_model()


@pytest.mark.parametrize("units", ["Pa/m", "N/m**3"])
def test_a_force_per_volume_is_taken(stokes, units):
    stokes.bodyforce = (q(0, units), q(-3.0e4, units))
    assert float(stokes.bodyforce.sym[1]) < 0


def test_a_density_times_gravity_is_taken(stokes):
    stokes.bodyforce = (0, q(3300, "kg/m**3") * q(-9.8, "m/s**2"))
    assert float(stokes.bodyforce.sym[1]) < 0


@pytest.mark.parametrize("units", ["m/s**2", "Pa", "N"])
def test_another_dimension_is_refused(stokes, units):
    with pytest.raises(ValueError, match="force per unit volume"):
        stokes.bodyforce = (q(0, units), q(-3.0e4, units))


def test_a_raw_pint_gravity_is_refused(stokes):
    with pytest.raises(ValueError, match="force per unit volume"):
        stokes.bodyforce = (0, -9.8 * uw.units("m/s**2"))


def test_a_named_component_is_checked(stokes):
    stokes.bodyforce = (0, uw.expression("F_ok", q(-3.0e4, "Pa/m"), "a body force"))
    with pytest.raises(ValueError, match="force per unit volume"):
        stokes.bodyforce = (0, uw.expression("F_g", q(-9.8, "m/s**2"), "gravity"))


def test_plain_numbers_and_expressions_are_taken_as_before(stokes):
    stokes.bodyforce = (0, -1.0)
    assert float(stokes.bodyforce.sym[1]) == -1.0
    y = stokes.mesh.X[1]
    stokes.bodyforce = sympy.Matrix([0, -y])
    assert stokes.bodyforce.sym[1] == -y


def test_a_buoyancy_holding_a_field_is_taken(stokes):
    """A quantity times a field reads without the field's units (rho*alpha*g*T
    reads per kelvin), so a buoyancy that holds a field is not compared."""
    T = uw.discretisation.MeshVariable("T_bf", stokes.mesh, 1, degree=1, units="K")
    buoyancy = q(3300, "kg/m**3") * q(3e-5, "1/K") * q(9.8, "m/s**2") * (T - q(500, "K"))
    stokes.bodyforce = [0, buoyancy]
    stokes.bodyforce = (0, uw.expression("F_T", buoyancy, "a buoyancy"))


@pytest.mark.parametrize("make", [
    lambda g1, g2: g1 + g2,
    lambda g1, g2: -(g1 + g2),
    lambda g1, g2: 2 * (g1 + g2),
], ids=["sum", "negated-sum", "scaled-sum"])
def test_a_lazy_sum_of_another_dimension_is_refused(stokes, make):
    """A sum of named quantities stays a sum (it is not folded into one
    quantity), and is compared by its terms' units: gravity alone, in m/s**2,
    is refused, as the folded sum was."""
    g1 = uw.expression("g1_bf", q(-9.0, "m/s**2"), "gravity")
    g2 = uw.expression("g2_bf", q(-0.8, "m/s**2"), "more gravity")
    with pytest.raises(ValueError, match="force per unit volume"):
        stokes.bodyforce = (0, make(g1, g2))


def test_a_lazy_sum_of_forces_per_volume_is_taken(stokes):
    f1 = uw.expression("f1_bf", q(-3.0e4, "Pa/m"), "a body force")
    f2 = uw.expression("f2_bf", q(-1.0e4, "N/m**3"), "another")
    stokes.bodyforce = (0, f1 + f2)
    stokes.bodyforce = (0, -(f1 + f2))
