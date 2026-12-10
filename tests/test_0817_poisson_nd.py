#!/usr/bin/env python3
"""
Validation tests for non-dimensional Poisson solver (Phase 3).

Tests that a Poisson problem solved in SI (no reference quantities) and solved
with reference quantities and non-dimensional scaling on give the same physical
answer, validating the scaling system in a solver context. (Reference quantities
with scaling off is refused, so the dimensional baseline is the SI model.)
"""

import os
import pytest

# Physics solver tests - full solver execution
pytestmark = pytest.mark.level_3
import numpy as np

# DISABLE SYMPY CACHE
os.environ["SYMPY_USE_CACHE"] = "no"

import underworld3 as uw
from _units_helpers import model_units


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


def _poisson(mode, length_m, cell_fraction, source=None):
    """Solve -div(kappa grad T) = f on a square of side ``length_m`` metres, T = 0 K
    on the left and 1000 K on the right (or 0 K on both with a source), in
    ``mode``: "SI" (no reference quantities, scaling off) or "references"
    (reference quantities, scaling on). Returns x / length and T in K at the
    nodes."""
    uw.reset_default_model()
    uw.use_strict_units(False)          # a field with units without references
    q = uw.quantity
    if mode == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(length_m, "m"), temperature_diff=q(1000, "kelvin"), time=q(1, "s"))
        uw.use_nondimensional_scaling(True)
    else:
        uw.use_nondimensional_scaling(False)
    if mode == "references":
        corners = dict(minCoords=(q(0, "m"), q(0, "m")),
                       maxCoords=(q(length_m, "m"), q(length_m, "m")),
                       cellSize=q(cell_fraction * length_m, "m"))
    else:
        # plain metres: without reference quantities a plain number is SI. (A
        # quantity here would be reduced by the scales a previous model in the
        # same process left behind; that is a separate defect.)
        corners = dict(minCoords=(0.0, 0.0), maxCoords=(length_m, length_m),
                       cellSize=cell_fraction * length_m)
    mesh = uw.meshing.UnstructuredSimplexBox(**corners)
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2, units="kelvin")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = q(1.0, "m**2/s")
    hot = q(0.0, "kelvin") if source is not None else q(1000.0, "kelvin")
    if source is not None:
        poisson.f = source
    poisson.add_dirichlet_bc(q(0.0, "kelvin"), "Left")
    poisson.add_dirichlet_bc(hot, "Right")
    poisson.solve()
    coords = T.coords
    x = coords.to("m").magnitude[:, 0] if hasattr(coords, "to") else np.asarray(coords)[:, 0]
    values = T.array
    values = values.to("kelvin").magnitude if hasattr(values, "to") else np.asarray(values)
    return np.asarray(x) / length_m, np.asarray(values).ravel()


# The solver converges to its tolerance, not to round-off, so each mode is
# compared with the exact profile at 5e-5 of its scale (errors seen: up to
# 1.3e-5). The two meshes are the same geometry but not node for node, so the
# modes are compared with each other through the exact profile.
_TOL = 5e-5


def _same_answer(case):
    """Solve ``case`` in SI and scaled; returns both (x / length, T in K)."""
    return case("SI"), case("references")


@pytest.mark.parametrize("resolution", [0.25, 0.1])
def test_poisson_dimensional_vs_nondimensional(resolution):
    """A linear profile, 0 K to 1000 K across 1 km, solved in SI and scaled."""
    for x, T in _same_answer(lambda mode: _poisson(mode, 1000.0, resolution)):
        assert np.allclose(T, 1000.0 * x, rtol=0, atol=_TOL * 1000.0)


def test_poisson_with_source_term():
    """A heating rate of 10 K/s, T = 0 K at both ends of 1 m, kappa = 1 m**2/s:
    T = 5 x (1 - x) K, in SI and scaled alike."""
    for x, T in _same_answer(
            lambda mode: _poisson(mode, 1.0, 0.2, source=uw.quantity(10.0, "kelvin/s"))):
        assert np.allclose(T, 5.0 * x * (1.0 - x), rtol=0, atol=_TOL * 1.25)


def test_poisson_scaling_improves_conditioning():
    """With scaling on, the problem is solved in O(1) numbers and comes back in
    kelvin: a linear profile from 0 to 1000 K."""
    x, T = _poisson("references", 1.0, 0.2)
    assert T.min() >= -10.0 and T.max() <= 1010.0
    assert np.allclose(T, 1000.0 * x, rtol=0, atol=_TOL * 1000.0)


if __name__ == "__main__":
    # Run tests if executed directly
    pytest.main([__file__, "-v"])
