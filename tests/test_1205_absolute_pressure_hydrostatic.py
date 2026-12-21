"""Absolute pressures in the compaction formulation: hydrostatic column test.

The compaction closure relates the *deviation* of the effective pressure from its
static value to the volumetric strain rate:

    (P - P_f - S) / zeta = -div(u_s),      S = (rho_bulk - rho_f) * g * depth

If the solver is to carry ABSOLUTE pressures, that static term S must be
subtracted inside both scalar rows. Without it, a column at rest cannot satisfy
the closure: div(u_s) = 0 while P - P_f = S != 0, so the solve is wrong
everywhere.

S is a SymPy expression of the mesh coordinate, evaluated at quadrature points
like any other coefficient — the analytic overburden profile is not computed by
hand.

The two tests below are deliberately a pair: the first asserts the corrected
formulation reproduces the exact hydrostatic state, the second asserts the naive
formulation does not, so the test is known to discriminate rather than pass
vacuously.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_1

HEIGHT = 1.0
RHO_BULK = 2700.0
RHO_FLUID = 1000.0
GRAVITY = 9.81
ZETA = 1.0


def _column(absolute_correction):
    """Build the hydrostatic column; return the solver and the exact fields."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 16),
        minCoords=(0.0, -HEIGHT),
        maxCoords=(1.0, 0.0),
        qdegree=4,
    )
    x, y = mesh.X
    depth = -y  # y is up, the top of the column is y = 0

    exact_pf = RHO_FLUID * GRAVITY * depth
    static_effective = (RHO_BULK - RHO_FLUID) * GRAVITY * depth
    exact_pc = static_effective

    u_s = uw.discretisation.MeshVariable("hc_u_s", mesh, 2, degree=2, continuous=True)
    p_c = uw.discretisation.MeshVariable("hc_p_c", mesh, 1, degree=1, continuous=True)
    p_f = uw.discretisation.MeshVariable("hc_p_f", mesh, 1, degree=1, continuous=True)

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_c,
        p_f,
        xi_inv=1.0 / ZETA,
        lambda_inv=0.0,
        e=0.0,
        pressure_mode="compaction",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0

    # Absolute-pressure frame: gravity appears in both rows as the full weight.
    solver.bodyforce = sympy.Matrix([0.0, -RHO_BULK * GRAVITY])
    solver.fluid_model.Parameters.s = sympy.Matrix([[0.0, -RHO_FLUID * GRAVITY]])

    if absolute_correction:
        # Remove the static effective pressure inside the closure, with opposite
        # signs on the two rows so that mass balance is preserved.
        solver.continuity_source = -static_effective / ZETA
        solver.darcy_source = static_effective / ZETA

    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
        solver.add_dirichlet_bc(sympy.Matrix([exact_pf]), boundary, field_id=2)

    solver.tolerance = 1.0e-10
    return solver, (u_s, p_c, p_f), (exact_pc, exact_pf)


def _relative_l2(field, exact):
    numerical = field.sym[0]
    error = uw.maths.Integral(field.mesh, (numerical - exact) ** 2).evaluate()
    norm = uw.maths.Integral(field.mesh, exact**2).evaluate()
    return float(np.sqrt(max(float(error), 0.0) / max(float(norm), np.finfo(float).tiny)))


@pytest.mark.tier_b
def test_absolute_pressures_reproduce_the_hydrostatic_column():
    """With the static term subtracted in the closure, the column is at rest.

    The exact state is u_s = 0, p_f = rho_f g z, p_c = (rho_bulk - rho_f) g z.
    """
    solver, (u_s, p_c, p_f), (exact_pc, exact_pf) = _column(absolute_correction=True)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    velocity = np.asarray(u_s.array)
    assert np.max(np.abs(velocity)) < 1.0e-8, "column should be at rest"

    error_pc = _relative_l2(p_c, exact_pc)
    error_pf = _relative_l2(p_f, exact_pf)
    print(
        f"hydrostatic column: max|u_s|={np.max(np.abs(velocity)):.3e} "
        f"p_c rel L2={error_pc:.3e} p_f rel L2={error_pf:.3e}"
    )
    assert error_pc < 1.0e-8, f"p_c relative L2 error {error_pc:.3e}"
    assert error_pf < 1.0e-8, f"p_f relative L2 error {error_pf:.3e}"


@pytest.mark.tier_b
def test_without_the_static_term_the_column_is_wrong():
    """The uncorrected formulation cannot satisfy the closure at rest.

    This is the failure mode the static term exists to remove; if it ever stops
    failing, the first test has stopped discriminating.
    """
    solver, (u_s, p_c, p_f), (exact_pc, _exact_pf) = _column(absolute_correction=False)
    solver.solve(zero_init_guess=True)

    error_pc = _relative_l2(p_c, exact_pc)
    print(f"uncorrected formulation: p_c rel L2={error_pc:.3e}")
    assert error_pc > 1.0e-2, (
        f"expected the uncorrected formulation to be wrong, got {error_pc:.3e}"
    )
