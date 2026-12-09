r"""Elasticity with units: the same answer in SI and with reference quantities.

A 2-D plane-strain block, 2 km on a side, fixed at its base and loaded by its
own weight (:math:`\rho g = 3\times10^4` Pa/m) with :math:`\mu = 30` GPa and
:math:`K = 50` GPa. Solved in SI (no reference quantities) and with reference
quantities of 1 km, 10 GPa and 1 kyr (a length, a modulus and a time: the
pattern of the elasticity guide), which differ from the problem's scales by
real factors. The two displacements agree to the solver's tolerance.

A modulus of another dimension (a viscosity in Pa s, a modulus per metre) is
refused when it is set, in either mode.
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
    the load implies, :math:`\\rho g L^2/\\mu \\approx 4` cm."""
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
