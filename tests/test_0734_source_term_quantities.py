r"""A source term given as a quantity (UNFILED 53, 76; #1306).

``Poisson.f = uw.quantity(2, "K/s")`` took the value in its own units and divided
it by the field's scaling coefficient. A source term's dimension is not its
field's: the time scale was ignored, so the same heating rate given in K/s and in
K/Myr gave different fields, both wrong. The other solvers' ``f`` took no quantity
at all.

Each source setter now non-dimensionalises a quantity by its own dimension. A
dimensionless quantity is its number. A quantity of another dimension than the
flux's divergence is refused, where that dimension is known: a constitutive
coefficient without units leaves it unknown, and it is not compared.

The sources here have the dimension their equations give them: K/s for heat
equations with a diffusivity in m**2/s, 1/s for Darcy's head equation, a force
per volume for the momentum equation.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

_YEAR = 365.25 * 24 * 3600
_L0 = 1.0e6                         # 1000 km
_V0 = 5.0e-2 / _YEAR                # 5 cm/yr
_T0 = _L0 / _V0                     # the time scale, s
_ETA0 = 1.0e21
_THETA0 = 1500.0                    # K


@pytest.fixture
def units_model():
    model = uw.get_default_model()
    model.set_reference_quantities(
        length=uw.quantity(1000, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(5, "cm/yr"), temperature=uw.quantity(1500, "K"))
    yield model
    uw.reset_default_model()


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.25)


def _diffusive(s):
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.constitutive_model.Parameters.diffusivity = uw.quantity(1.0e-6, "m**2/s")
    return s


# kind -> (the solver, the units of a source of the right dimension, the model
# value of one of those units)
def _make(kind, mesh, name):
    if kind == "SteadyStateDarcy":
        h = uw.discretisation.MeshVariable(name, mesh, 1, degree=1, units="m")
        return uw.systems.SteadyStateDarcy(mesh, h_Field=h), "1/s", _T0
    if kind == "NavierStokesSLCN":
        v = uw.discretisation.MeshVariable(name, mesh, 2, degree=2, units="cm/yr")
        p = uw.discretisation.MeshVariable(name + "p", mesh, 1, degree=1, units="Pa")
        s = uw.systems.NavierStokesSLCN(mesh, velocityField=v, pressureField=p,
                                        rho=uw.quantity(3300, "kg/m**3"))
        s.constitutive_model = uw.constitutive_models.ViscousFlowModel
        s.constitutive_model.Parameters.shear_viscosity_0 = uw.quantity(1e21, "Pa*s")
        return s, "Pa/m", _L0 ** 2 / (_ETA0 * _V0)        # 1 / (eta V / L**2)
    T = uw.discretisation.MeshVariable(name, mesh, 1, degree=1, units="K")
    if kind == "Poisson":
        s = uw.systems.Poisson(mesh, u_Field=T)
    elif kind == "Diffusion":
        s = uw.systems.Diffusion(mesh, u_Field=T)
    else:
        v = uw.discretisation.MeshVariable(name + "v", mesh, 2, degree=2, units="cm/yr")
        s = getattr(uw.systems, kind)(mesh, u_Field=T, V_fn=v.sym)
    return _diffusive(s), "K/s", _T0 / _THETA0


_KINDS = ["Poisson", "SteadyStateDarcy", "AdvDiffusion", "AdvDiffusionSLCN", "Diffusion",
          "NavierStokesSLCN"]


@pytest.mark.parametrize("kind", _KINDS)
def test_a_source_quantity_is_recorded_by_its_own_dimension(units_model, kind):
    s, units, scale = _make(kind, _box(), f"T_{kind}")
    s.f = uw.quantity(2.0, units)
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 * scale, rel=1e-9)
    s.f = 2.0 * uw.units(units)                        # the raw pint form, the same
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 * scale, rel=1e-9)


@pytest.mark.parametrize("kind", [k for k in _KINDS if k != "Poisson"])
def test_a_dimensionless_source_is_its_number(units_model, kind):
    """A ratio of two raw quantities is a dimensionless pint quantity; it was
    refused (SympifyError)."""
    s, _units, _scale = _make(kind, _box(), f"T_d{kind}")
    s.f = 2.0 * uw.units.dimensionless
    assert float(sympy.Matrix(s.f)[0]) == 2.0
    s.f = (4.0 * uw.units.m) / (2.0 * uw.units.m)
    assert float(sympy.Matrix(s.f)[0]) == 2.0


def test_poisson_takes_a_dimensionless_source_as_a_plain_number(units_model):
    """Poisson refuses a nonzero plain number in a model with reference quantities;
    a dimensionless quantity is that number, and is refused alike (it was scaled
    by the field's scale, 0.00133). Zero is taken; without references it is taken."""
    s, _units, _scale = _make("Poisson", _box(), "T_dP")
    for value in (2.0 * uw.units.dimensionless, uw.quantity(2000.0, "dimensionless")):
        with pytest.raises(ValueError, match="requires units"):
            s.f = value
    s.f = 0.0 * uw.units.dimensionless
    assert float(sympy.Matrix(s.f)[0]) == 0.0


def test_poisson_takes_a_dimensionless_source_without_references():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_dn", mesh, 1, degree=1)
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.f = 2.0 * uw.units.dimensionless
    assert float(sympy.Matrix(s.f)[0]) == 2.0


@pytest.mark.parametrize("kind", ["Poisson", "AdvDiffusion", "Diffusion"])
def test_a_source_of_the_wrong_dimension_is_refused(units_model, kind):
    s, _units, _scale = _make(kind, _box(), f"T_w{kind}")
    for wrong in (uw.quantity(2.0, "Pa"), uw.quantity(2.0, "K/m**2")):
        with pytest.raises(ValueError, match="divergence of its flux"):
            s.f = wrong


def test_a_coefficient_without_units_is_not_compared(units_model):
    """With the default diffusivity (a plain 1) the flux's units are the field's
    gradient alone, so the source's dimension is unknown, and not compared."""
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_nc", mesh, 1, degree=1, units="K")
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.f = uw.quantity(2.0, "K/s")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 * _T0 / _THETA0, rel=1e-9)


def test_without_reference_quantities_the_si_magnitude_is_the_value():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_si", mesh, 1, degree=1)
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.f = uw.quantity(2.0, "K/Myr")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 / (1.0e6 * _YEAR), rel=1e-12)


def _solve_poisson(source):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_sv", mesh, 1, degree=1, units="K")
    s = _diffusive(uw.systems.Poisson(mesh, u_Field=T))
    s.f = source
    for wall in ("Top", "Bottom", "Left", "Right"):
        s.add_dirichlet_bc(uw.quantity(0.0, "K"), wall)
    s.solve()
    return np.array(T.data)


def test_a_quantity_source_solves_as_the_same_source_given_as_an_expression(units_model):
    as_quantity = _solve_poisson(uw.quantity(2.0e-12, "K/s"))
    as_expression = _solve_poisson(uw.expression("f_s", uw.quantity(2.0e-12, "K/s"), "source"))
    assert np.abs(as_expression).max() > 0
    assert np.allclose(as_quantity, as_expression, rtol=1e-10, atol=0)


def test_a_heating_rate_gives_the_same_field_in_any_time_unit(units_model):
    """UNFILED 76: K/s and K/Myr gave fields 1e12 apart."""
    per_second = _solve_poisson(uw.quantity(2.0e-12, "K/s"))
    per_myr = _solve_poisson(uw.quantity(2.0e-12 * 1.0e6 * _YEAR, "K/Myr"))
    assert np.abs(per_second).max() > 0
    assert np.allclose(per_myr, per_second, rtol=1e-10, atol=0)


def test_a_heating_rate_on_a_celsius_field_is_taken(units_model):
    """The units read from a degC field's gradient carry no length, so the expected
    dimension is not known there and is not compared: a correct K/s or
    delta_degC/s source was refused (and m/s taken)."""
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_c", mesh, 1, degree=1, units="degC")
    s = _diffusive(uw.systems.Poisson(mesh, u_Field=T))
    for rate in (uw.quantity(2.0, "K/s"), uw.quantity(2.0, "delta_degC/s")):
        s.f = rate
        assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 * _T0 / _THETA0, rel=1e-9)


def test_darcys_source_is_taken_with_a_model_set(units_model):
    """Darcy's flux units, read from a permeability in m**2, do not agree with its
    declared ones, so its source is not compared: the 1/s head source was refused."""
    mesh = _box()
    h = uw.discretisation.MeshVariable("h_dm", mesh, 1, degree=1, units="m")
    s = uw.systems.SteadyStateDarcy(mesh, h_Field=h)
    s.constitutive_model = uw.constitutive_models.DarcyFlowModel
    s.constitutive_model.Parameters.permeability = uw.quantity(1e-12, "m**2")
    s.f = uw.quantity(2.0, "1/s")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0 * _T0, rel=1e-9)
