#!/usr/bin/env python3
"""
Validation tests for non-dimensional Stokes solver (Phase 3).

Tests that a Stokes problem solved in SI (no reference quantities) and solved with
reference quantities and non-dimensional scaling on give the same answer,
validating the scaling system with coupled velocity-pressure systems. (Reference
quantities with scaling off is refused, so the dimensional baseline is the SI
model.)

Key aspects:
- Velocity scale: U_0 (from plate_velocity or other reference)
- Length scale: L_0 (from domain_depth)
- Viscosity scale: η_0 (from mantle_viscosity)
- Pressure scale: P_0 = η_0 * U_0 / L_0 (derived automatically)

Validation: with every reference scale 1, the scaled solve works in the same
numbers as the SI one, so the two agree to the solver's tolerance.

STATUS (2025-12-01):
- All 5 tests PASSING ✅
- Fixed: _handle_under_determined_system() now properly solves sub-system for
  covered dimensions (L, M, T) when temperature is not needed.
- Isothermal Stokes problems work correctly without requiring temperature scale.
"""

import os
import pytest

# Physics solver tests - full solver execution
pytestmark = pytest.mark.level_3
import numpy as np
import sympy

# DISABLE SYMPY CACHE
os.environ["SYMPY_USE_CACHE"] = "no"

import underworld3 as uw
from _units_helpers import model_units

# Module-level markers for all tests
pytestmark = [
    pytest.mark.level_3,  # Physics - full Stokes solver validation
    pytest.mark.tier_b,   # Validated - tests pass in isolation, need isolation fix
]


@pytest.fixture(autouse=True)
def reset_model_state():
    """Reset model state before and after each test to prevent pollution."""
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)
    yield
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)


def _stokes(mode, resolution, kind):
    """Solve a Stokes problem on the unit square (1 m) in ``mode``: "SI" (no
    reference quantities, scaling off) or "references" (every reference scale
    1, scaling on). ``kind``: "shear" (top moving at 1 m/s), "buoyancy" (a body
    force of -1 Pa/m, free slip) or "variable" (shear, viscosity 1 + 10 y).
    Returns velocity and pressure as plain arrays in m/s and Pa."""
    q = uw.quantity
    uw.reset_default_model()
    uw.use_strict_units(False)          # fields with units without references
    if mode == "references":
        uw.get_default_model().set_reference_quantities(
            domain_depth=q(1, "m"), plate_velocity=q(1, "m/s"),
            mantle_viscosity=q(1, "Pa*s"))
        uw.use_nondimensional_scaling(True)
    else:
        uw.use_nondimensional_scaling(False)
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(resolution, resolution), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    v = uw.discretisation.MeshVariable("v", mesh, mesh.dim, degree=2, units="m/s")
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1, units="Pa")
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel(stokes.Unknowns)
    if kind == "variable":
        x, y = mesh.X
        stokes.constitutive_model.Parameters.viscosity = 1.0 + 10.0 * y
    else:
        stokes.constitutive_model.Parameters.viscosity = q(1.0, "Pa*s")
    if kind == "buoyancy":
        stokes.bodyforce = (q(0.0, "Pa/m"), q(-1.0, "Pa/m"))
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Top")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Bottom")
        stokes.add_dirichlet_bc((0.0, sympy.oo), "Left")
        stokes.add_dirichlet_bc((0.0, sympy.oo), "Right")
    else:
        stokes.add_dirichlet_bc((q(1.0, "m/s"), 0.0), "Top")
        stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Left")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Right")
    stokes.solve()

    def plain(a, units):
        return np.asarray(a.to(units).magnitude if hasattr(a, "to") else a, dtype=float)

    return plain(v.array, "m/s"), plain(p.array, "Pa")


def _same_answer(resolution, kind):
    """The SI and scaled solves agree, velocity and mean-free pressure, to the
    solver's tolerance (1e-8 of the scale)."""
    v_si, p_si = _stokes("SI", resolution, kind)
    v_ref, p_ref = _stokes("references", resolution, kind)
    # a uniform body force with free slip is hydrostatic: velocity near zero,
    # so its comparison has an absolute floor, and the pressure carries the test
    v_scale = max(np.max(np.abs(v_si)), 1e-2)
    assert np.allclose(v_si, v_ref, rtol=0, atol=1e-8 * v_scale), \
        f"{kind}: velocity differs by {np.max(np.abs(v_si - v_ref)):.3e} m/s"
    p_si, p_ref = p_si - p_si.mean(), p_ref - p_ref.mean()
    p_scale = np.max(np.abs(p_si))
    assert p_scale > 0, f"{kind}: no pressure variation"
    assert np.allclose(p_si, p_ref, rtol=0, atol=1e-8 * p_scale), \
        f"{kind}: pressure differs by {np.max(np.abs(p_si - p_ref)):.3e} Pa"


@pytest.mark.parametrize("resolution", [8, 16])
def test_stokes_dimensional_vs_nondimensional(resolution):
    """Simple shear: the top moves at 1 m/s, the bottom is fixed."""
    _same_answer(resolution, "shear")


def test_stokes_buoyancy_driven():
    """A body force of -1 Pa/m (given with its units: a plain body force in a
    model with reference quantities is not used here), free slip all round."""
    _same_answer(8, "buoyancy")


def test_stokes_variable_viscosity():
    """Simple shear with a viscosity of 1 + 10 y."""
    _same_answer(8, "variable")


def test_stokes_scaling_derives_pressure_scale():
    """
    Verify that pressure scale is correctly derived from velocity, viscosity, and length.

    P_0 = η_0 * U_0 / L_0
    """
    uw.reset_default_model()

    model = uw.get_default_model()

    # Set known reference quantities
    eta_0 = 1e21  # Pa*s
    U_0 = 1.585e-9  # m/s (≈ 5 cm/year)
    L_0 = 1e5  # m (100 km)

    model.set_reference_quantities(
        domain_depth=uw.quantity(L_0, "m"),
        plate_velocity=uw.quantity(U_0, "m/s"),
        mantle_viscosity=uw.quantity(eta_0, "Pa*s"),
    )

    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4),
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
    )

    v = uw.discretisation.MeshVariable("v", mesh, mesh.dim, degree=2, units="m/s")
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1, units="Pa")

    # Expected pressure scale
    expected_P_0 = eta_0 * U_0 / L_0

    print(f"\nPressure scale derivation:")
    print(f"  Viscosity scale η_0: {eta_0:.3e} Pa*s")
    print(f"  Velocity scale U_0: {U_0:.3e} m/s")
    print(f"  Length scale L_0: {L_0:.3e} m")
    print(f"  Expected P_0 = η_0*U_0/L_0: {expected_P_0:.3e} Pa")
    print(f"  Actual pressure scale: {p.scaling_coefficient:.3e} Pa")

    assert p.scaling_coefficient == pytest.approx(
        expected_P_0, rel=1e-10
    ), f"Pressure scale should be η_0*U_0/L_0 = {expected_P_0:.3e}, got {p.scaling_coefficient:.3e}"


if __name__ == "__main__":
    # Run tests if executed directly
    pytest.main([__file__, "-v"])
