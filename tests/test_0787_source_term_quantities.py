r"""A source term given as a quantity, in a model with reference quantities (UNFILED 53).

``Poisson.f = uw.quantity(2, "K/m**2")`` took the value in its own units and
divided it by the field's scaling coefficient. A source term's dimension is not
its field's: with a 1000 km length and a 1500 K temperature reference it
recorded 0.00133 (2/1500), where 2 K/m**2 is 1.33e9 in model units, a factor
of 1e12, silently. AdvDiffusion's, Darcy's and Diffusion's ``f`` took no
quantity at all.

Each source setter now non-dimensionalises a quantity by its own dimension,
checked against the hand value and against a solve with the same source given
as a named expression, whose value the solver reads through unwrap.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

# 2 K/m**2 against a 1000 km length and 1500 K: 2 * (1e6)**2 / 1500
_HAND = 2.0 * 1.0e12 / 1500.0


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


def _solver(kind, mesh, name):
    T = uw.discretisation.MeshVariable(name, mesh, 1, degree=1, units="K")
    if kind == "Poisson":
        return uw.systems.Poisson(mesh, u_Field=T)
    if kind == "Darcy":
        return uw.systems.SteadyStateDarcy(mesh, h_Field=T)
    v = uw.discretisation.MeshVariable(name + "v", mesh, 2, degree=2)
    return uw.systems.AdvDiffusion(mesh, u_Field=T, V_fn=v.sym)


@pytest.mark.parametrize("kind", ["Poisson", "Darcy", "AdvDiffusion"])
def test_a_source_quantity_is_recorded_by_its_own_dimension(units_model, kind):
    mesh = _box()
    s = _solver(kind, mesh, f"T_{kind}")
    s.f = uw.quantity(2.0, "K/m**2")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(_HAND, rel=1e-9)
    s.f = 2.0 * uw.units("K/m**2")                     # the raw pint form, the same
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(_HAND, rel=1e-9)


def test_without_reference_quantities_the_si_magnitude_is_the_value():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_si", mesh, 1, degree=1)
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.f = uw.quantity(2.0, "K/km**2")
    assert float(sympy.Matrix(s.f)[0]) == pytest.approx(2.0e-6)


def test_a_quantity_source_solves_as_the_same_source_given_as_an_expression(units_model):
    def solve(source):
        mesh = _box()
        T = uw.discretisation.MeshVariable("T_sv", mesh, 1, degree=1, units="K")
        s = uw.systems.Poisson(mesh, u_Field=T)
        s.constitutive_model = uw.constitutive_models.DiffusionModel
        s.constitutive_model.Parameters.diffusivity = uw.quantity(1.0, "m**2/s")
        s.f = source
        for wall in ("Top", "Bottom", "Left", "Right"):
            s.add_dirichlet_bc(uw.quantity(0.0, "K"), wall)
        s.solve()
        return np.array(T.data)
    as_quantity = solve(uw.quantity(2.0, "K/(m**2*s)"))
    as_expression = solve(uw.expression("f_s", uw.quantity(2.0, "K/(m**2*s)"), "source"))
    assert np.abs(as_expression).max() > 0
    assert np.allclose(as_quantity, as_expression, rtol=1e-10, atol=0)
