r"""Elasticity with units: the same answer in SI and with reference quantities.

A 2-D plane-strain block, 2 km on a side, fixed at its base and loaded by its
own weight (:math:`\rho g = 3\times10^4` Pa/m) with :math:`\mu = 30` GPa and
:math:`K = 50` GPa. Solved in SI (no reference quantities) and with reference
quantities of 1 km, 10 GPa and 1 kyr (a length, a modulus and a time: the
pattern of the elasticity guide), which differ from the problem's scales by
real factors. The two displacements agree to the solver's tolerance.

A uniform initial stress given in MPa, on rollers, relaxes to the same
closed-form strain in both modes.

Values of another dimension are refused when they are set, in either mode: a
modulus in Pa s or Pa/m, an initial stress in Pa s, a body force in Pa. In a
model with reference quantities a plain nonzero number is refused for a load
when the displacement has units, and a quantity without units for a modulus,
as a bare number is.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

_L, _MU, _K, _RHO_G = 2000.0, 30.0e9, 50.0e9, 3.0e4


@pytest.fixture(autouse=True)
def reset_model_state():
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)
    yield
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)


def _plain(a, units):
    return np.asarray(a.to(units).magnitude if hasattr(a, "to") else a, dtype=float)


def _block(mode):
    # each mode in a model of its own: a model's units lock with its first mesh
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    q = uw.quantity
    if mode == "references":
        uw.get_default_model().set_reference_quantities(
            domain_size=q(1, "km"), rock_rigidity=q(10, "GPa"), loading_time=q(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        corners = dict(minCoords=(q(0, "m"), q(0, "m")), maxCoords=(q(_L, "m"), q(_L, "m")))
        mu, K, rho_g = q(_MU, "Pa"), q(_K, "Pa"), q(_RHO_G, "Pa/m")
    else:
        corners = dict(minCoords=(0.0, 0.0), maxCoords=(_L, _L))
        mu, K, rho_g = _MU, _K, _RHO_G
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), **corners)
    u = uw.discretisation.MeshVariable("u", mesh, mesh.dim, degree=2,
                                       units="m" if mode == "references" else None)
    solver = uw.systems.Elasticity(mesh, displacementField=u)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.bodyforce = (0.0 * rho_g, -rho_g)
    solver.add_essential_bc((0.0, 0.0), "Bottom")
    solver.tolerance = 1.0e-10
    solver.solve()
    return _plain(u.array, "m") if mode == "references" else np.asarray(u.array, dtype=float)


@pytest.mark.tier_b
def test_si_and_reference_quantities_give_the_same_displacement():
    """Displacements in metres agree to 1e-6 of their size, and are of the size
    the load implies: a fraction of :math:`\\rho g L^2/\\mu = 4` m (the largest is
    0.74 m)."""
    u_si = _block("SI")
    u_ref = _block("references")
    scale = np.max(np.abs(u_si))
    assert 0.1 * _RHO_G * _L**2 / _MU < scale < 10.0 * _RHO_G * _L**2 / _MU
    assert np.allclose(u_si, u_ref, rtol=0, atol=1.0e-6 * scale), \
        f"differs by {np.max(np.abs(u_si - u_ref)):.3e} m against {scale:.3e} m"


@pytest.mark.tier_b
@pytest.mark.parametrize("mode", ["SI", "references"])
@pytest.mark.parametrize("wrong", ["Pa*s", "Pa/m"])
def test_a_modulus_of_another_dimension_is_refused(mode, wrong):
    """A shear or bulk modulus is a pressure; a viscosity or a stress gradient
    given in its place is refused when set."""
    q = uw.quantity
    if mode == "references":
        uw.get_default_model().set_reference_quantities(
            domain_size=q(1, "km"), rock_rigidity=q(10, "GPa"), loading_time=q(1, "kyr"))
        uw.use_nondimensional_scaling(True)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    solver = uw.systems.Elasticity(mesh, degree=1)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    for name in ("shear_modulus", "bulk_modulus"):
        with pytest.raises(ValueError, match="dimension"):
            setattr(solver.constitutive_model.Parameters, name, q(1.0, wrong))


def _references():
    q = uw.quantity
    uw.get_default_model().set_reference_quantities(
        domain_size=q(1, "km"), rock_rigidity=q(10, "GPa"), loading_time=q(1, "kyr"))
    uw.use_nondimensional_scaling(True)


def _prestressed(mode):
    """A 2 km block on rollers with a uniform initial stress diag(30, -50) MPa and
    free faces; returns the displacement in metres at its nodes, and their
    coordinates in metres."""
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    q = uw.quantity
    if mode == "references":
        _references()
        corners = dict(minCoords=(q(0, "m"), q(0, "m")), maxCoords=(q(_L, "m"), q(_L, "m")))
        mu, K = q(_MU, "Pa"), q(_K, "Pa")
        sigma0 = [[q(30, "MPa"), q(0, "MPa")], [q(0, "MPa"), q(-50, "MPa")]]
    else:
        corners = dict(minCoords=(0.0, 0.0), maxCoords=(_L, _L))
        mu, K = _MU, _K
        sigma0 = [[30.0e6, 0.0], [0.0, -50.0e6]]
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), **corners)
    u = uw.discretisation.MeshVariable("u", mesh, mesh.dim, degree=1,
                                       units="m" if mode == "references" else None)
    solver = uw.systems.Elasticity(mesh, displacementField=u)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.initial_stress = sigma0
    solver.add_essential_bc((0.0, None), "Left")
    solver.add_essential_bc((None, 0.0), "Bottom")
    solver.tolerance = 1.0e-10
    solver.solve()
    if mode == "references":
        return _plain(u.array, "m").reshape(-1, 2), _plain(u.coords, "m")
    return np.asarray(u.array, dtype=float).reshape(-1, 2), np.asarray(u.coords, dtype=float)


@pytest.mark.tier_b
@pytest.mark.parametrize("mode", ["SI", "references"])
def test_an_initial_stress_in_megapascal_relaxes_to_the_closed_form(mode):
    """Plane strain, traction-free: :math:`\\operatorname{tr}\\boldsymbol\\varepsilon =
    -(s_x + s_y)/(2(\\lambda + \\mu))` and :math:`\\varepsilon_{ii} = -(s_i +
    \\lambda\\operatorname{tr}\\boldsymbol\\varepsilon)/(2\\mu)`, to 1e-8 of the field."""
    lam = _K - 2.0 * _MU / 3.0
    s_x, s_y = 30.0e6, -50.0e6
    tr = -(s_x + s_y) / (2 * (lam + _MU))
    e_xx, e_yy = -(s_x + lam * tr) / (2 * _MU), -(s_y + lam * tr) / (2 * _MU)
    u, x = _prestressed(mode)
    want = np.column_stack([e_xx * x[:, 0], e_yy * x[:, 1]])
    assert np.abs(u - want).max() < 1.0e-8 * np.abs(want).max()


@pytest.mark.tier_b
@pytest.mark.parametrize("mode", ["SI", "references"])
@pytest.mark.parametrize("what,value", [("initial_stress", "Pa*s"), ("bodyforce", "Pa")])
def test_a_load_of_another_dimension_is_refused(mode, what, value):
    """An initial stress in Pa s, a body force in Pa: refused when set."""
    if mode == "references":
        _references()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    solver = uw.systems.Elasticity(mesh, degree=1)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    q = uw.quantity(1.0, value)
    with pytest.raises(ValueError, match="dimension"):
        if what == "initial_stress":
            solver.initial_stress = [[q, 0.0], [0.0, q]]
        else:
            solver.bodyforce = (0.0 * q, q)


@pytest.mark.tier_b
@pytest.mark.parametrize("what", ["initial_stress", "bodyforce"])
def test_a_plain_load_is_refused_with_reference_quantities(what):
    """With reference quantities and a displacement in metres, a plain nonzero
    number for a load is ambiguous (model units, or SI?) and is refused; zero
    needs no units."""
    _references()
    q = uw.quantity
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(q(0, "m"), q(0, "m")),
                                        maxCoords=(q(1, "km"), q(1, "km")))
    u = uw.discretisation.MeshVariable("u", mesh, mesh.dim, degree=1, units="m")
    solver = uw.systems.Elasticity(mesh, displacementField=u)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    with pytest.raises(ValueError, match="ambiguous"):
        if what == "initial_stress":
            solver.initial_stress = [[1.0e6, 0.0], [0.0, 0.0]]
        else:
            solver.bodyforce = (0.0, -3.0e4)


@pytest.mark.tier_b
def test_a_modulus_without_units_is_refused_with_reference_quantities():
    """A quantity without units for a modulus, with reference quantities, is
    refused as a bare number is."""
    _references()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    solver = uw.systems.Elasticity(mesh, degree=1)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    with pytest.raises(ValueError, match="dimension"):
        solver.constitutive_model.Parameters.shear_modulus = uw.quantity(3.0e10)


@pytest.mark.tier_b
def test_an_initial_stress_field_of_another_dimension_is_refused():
    """A stress field held in a mesh variable in Pa s is refused, as a constant
    in Pa s is."""
    _references()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    solver = uw.systems.Elasticity(mesh, degree=1)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    eta = uw.discretisation.MeshVariable("eta_wrong", mesh, 1, degree=1, units="Pa*s")
    with pytest.raises(ValueError, match="dimension"):
        solver.initial_stress = [[eta.sym[0], 0.0], [0.0, eta.sym[0]]]
