r"""A constraint assigned after a solve is the one the next solve uses.

``Stokes.constraints`` is compiled into the residual and the tangent. Its setter
set a flag that nothing read, so a solve after a new assignment kept the old
constraint and returned the old problem's answer: incompressible to
compressible, the second solve differed from a fresh solver's by 8.4e-2, the
whole difference between the two problems (measured 2026-12-10). Ramping a
compressibility through this setter is what its docstring invites.

An adjoint already taken for the old constraint is not about the new one: after
a reassignment, an adjoint needs a forward solve first (it converged about the
old state, 4% off, before the setter said so).
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2


def _box(mesh):
    x, y = mesh.X
    stokes = uw.systems.Stokes(mesh, degree=2)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(3 * x)]])
    stokes.add_essential_bc((0.0, 0.0), "Bottom")
    stokes.add_essential_bc((0.5, None), "Left")
    stokes.add_essential_bc((-0.5, None), "Right")
    stokes.tolerance = 1.0e-10
    return stokes


@pytest.mark.tier_b
def test_a_constraint_assigned_after_a_solve_is_used():
    """Solve incompressible, assign a compressible constraint, solve again: the
    answer is a fresh compressible solver's, to the solver tolerance."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 8)
    reused = _box(mesh)
    reused.solve(zero_init_guess=True)
    incompressible = np.array(reused.u.array)
    reused.constraints = sympy.Matrix([reused.div_u + reused.p.sym[0] / 2])
    reused.solve(zero_init_guess=True)
    second = np.array(reused.u.array)

    fresh = _box(mesh)
    fresh.constraints = sympy.Matrix([fresh.div_u + fresh.p.sym[0] / 2])
    fresh.solve(zero_init_guess=True)
    expected = np.array(fresh.u.array)

    scale = np.abs(expected - incompressible).max()
    assert scale > 1.0e-3                     # the two problems do differ
    assert np.abs(second - expected).max() < 1.0e-6 * scale


@pytest.mark.tier_b
def test_an_adjoint_after_a_reassigned_constraint_needs_a_forward_solve():
    """Solve, take an adjoint, assign a new constraint: the next adjoint is
    refused until the new problem is solved."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 8)
    stokes = _box(mesh)
    stokes.solve(zero_init_guess=True)
    x, y = mesh.X
    u_adj = uw.discretisation.MeshVariable("UA", mesh, 2, degree=2)
    p_adj = uw.discretisation.MeshVariable("PA", mesh, 1, degree=1)
    misfit = -stokes.dual_of(sympy.Matrix([[x * y, 1.0]]))
    _, reason = stokes.adjoint_solve(misfit, target=(u_adj, p_adj))
    assert reason > 0
    stokes.constraints = sympy.Matrix([stokes.div_u + stokes.p.sym[0] / 2])
    with pytest.raises(RuntimeError, match="no forward solve"):
        stokes.adjoint_solve(misfit, target=(u_adj, p_adj))
    stokes.solve(zero_init_guess=True)
    _, reason = stokes.adjoint_solve(misfit, target=(u_adj, p_adj))
    assert reason > 0
