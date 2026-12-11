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

Validation: the problem's scales (2 km, 0.5 mm/s, 1e4 Pa s) differ from the
reference quantities (1 km, 1 mm/s, 1e3 Pa s), so the scaled solve works in
numbers that differ from the SI ones by real factors; the two agree to the
solver's tolerance.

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


# Scales away from 1 in both modes: a 2 km box, 0.5 mm/s, 1e4 Pa s, 10 Pa/m. The
# reference quantities (1 km, 1 mm/s, 1e3 Pa s) differ from the problem's, so the
# scaled solve works in 2, 0.5 and 10, and the SI one in 2000, 5e-4 and 1e4. (A
# geophysical viscosity cannot be solved in raw SI: the pressure block's
# preconditioner has pivots below PETSc's zero, #1059.)
_L, _U, _ETA, _F = 2000.0, 5.0e-4, 1.0e4, 10.0


def _stokes(mode, resolution, kind):
    """Solve a Stokes problem on a square of side 2 km in ``mode``: "SI" (no
    reference quantities, scaling off) or "references" (1 km, 1 mm/s,
    1e3 Pa s; scaling on). ``kind``: "shear" (top moving at 0.5 mm/s), "buoyancy"
    (a body force of -10 Pa/m, free slip) or "variable" (shear, viscosity
    1e4 (1 + 10 y/L) Pa s). Returns velocity and pressure as plain arrays in m/s
    and Pa."""
    q = uw.quantity
    uw.reset_default_model()
    uw.use_strict_units(False)          # fields with units without references
    if mode == "references":
        uw.get_default_model().set_reference_quantities(
            domain_depth=q(1, "km"), plate_velocity=q(1, "mm/s"),
            mantle_viscosity=q(1.0e3, "Pa*s"))
        uw.use_nondimensional_scaling(True)
        corners = dict(minCoords=(q(0, "m"), q(0, "m")), maxCoords=(q(_L, "m"), q(_L, "m")))
    else:
        uw.use_nondimensional_scaling(False)
        corners = dict(minCoords=(0.0, 0.0), maxCoords=(_L, _L))     # metres
    mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **corners)
    v = uw.discretisation.MeshVariable("v", mesh, mesh.dim, degree=2, units="m/s")
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1, units="Pa")
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel(stokes.Unknowns)
    if kind == "variable":
        eta = uw.discretisation.MeshVariable("eta", mesh, 1, degree=1, units="Pa*s")
        y = _plain(eta.coords, "m")[:, 1] / _L
        eta.array[:, 0, 0] = q(_ETA * (1.0 + 10.0 * y), "Pa*s")
        stokes.constitutive_model.Parameters.viscosity = eta.sym[0]
    else:
        stokes.constitutive_model.Parameters.viscosity = q(_ETA, "Pa*s")
    if kind == "buoyancy":
        stokes.bodyforce = (q(0.0, "Pa/m"), q(-_F, "Pa/m"))
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Top")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Bottom")
        stokes.add_dirichlet_bc((0.0, sympy.oo), "Left")
        stokes.add_dirichlet_bc((0.0, sympy.oo), "Right")
    else:
        stokes.add_dirichlet_bc((q(_U * 1000, "mm/s"), 0.0), "Top")
        stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Left")
        stokes.add_dirichlet_bc((sympy.oo, 0.0), "Right")
    stokes.solve()
    return _plain(v.array, "m/s"), _plain(p.array, "Pa")


def _plain(a, units):
    return np.asarray(a.to(units).magnitude if hasattr(a, "to") else a, dtype=float)


def _same_answer(resolution, kind):
    """The SI and scaled solves agree, velocity and mean-free pressure, to 1e-6
    of the scale."""
    v_si, p_si = _stokes("SI", resolution, kind)
    v_ref, p_ref = _stokes("references", resolution, kind)
    # a uniform body force with free slip is hydrostatic: velocity near zero,
    # so its comparison has an absolute floor (the shear speed), and the
    # pressure carries the test
    v_scale = max(np.max(np.abs(v_si)), _U)
    assert np.allclose(v_si, v_ref, rtol=0, atol=1e-6 * v_scale), \
        f"{kind}: velocity differs by {np.max(np.abs(v_si - v_ref)):.3e} m/s"
    p_si, p_ref = p_si - p_si.mean(), p_ref - p_ref.mean()
    p_scale = np.max(np.abs(p_si))
    assert p_scale > 0, f"{kind}: no pressure variation"
    assert np.allclose(p_si, p_ref, rtol=0, atol=1e-6 * p_scale), \
        f"{kind}: pressure differs by {np.max(np.abs(p_si - p_ref)):.3e} Pa"


@pytest.mark.parametrize("resolution", [8, 16])
def test_stokes_dimensional_vs_nondimensional(resolution):
    """Simple shear: the top moves at 0.5 mm/s, the bottom is fixed."""
    _same_answer(resolution, "shear")


def test_stokes_buoyancy_driven():
    """A body force of -10 Pa/m (given with its units: a plain body force in a
    model with reference quantities is not used here), free slip all round."""
    _same_answer(8, "buoyancy")


def test_stokes_variable_viscosity():
    """Simple shear with a viscosity of 1e4 (1 + 10 y/L) Pa s, held in a field."""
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
