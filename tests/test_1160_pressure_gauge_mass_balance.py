"""The total-mode gauge term, and what it costs in mass conservation.

``TwoPhaseStokesDarcy`` in ``pressure_mode="total"`` carries a scalar
``lambda_inv`` in the mass row. It is not a mass-conservation penalty: summing
the mass and Darcy rows in their strong form gives

    div(u_s) + div(q) = -lambda_inv p_t - (xi_e^-1 - xi^-1) p_f,

so the term *relaxes* the mixture balance, by ``lambda_inv * p_t``, in exchange
for removing the common-mode null space ``(p_t, p_f) -> (p_t + C, p_f + C)``
that the unanchored pair would otherwise have. The class docstring states the
trade-off; the tests here pin its size.

The measurement is a hydrostatic column with ``xi_inv = 0``, which leaves the
gauge term as the only thing that can move the matrix:

    mass row:   div(u_s) = -lambda_inv p_t
    Darcy row:  div(kappa (grad p_f - s)) = 0

With ``lambda_inv = 0`` the column is at rest to solver tolerance. With
``lambda_inv > 0`` the matrix acquires a downward compaction flow proportional
to ``lambda_inv`` and vanishing with it, which is the statement a user needs in
order to choose the coefficient: make ``lambda_inv * p_t`` small against the
divergence you care about.

Neither test depends on a closed form for the velocity profile: the boundary
conditions on the top and bottom walls fix ``w`` at both ends, so the profile is
the *sum* of the gauge-driven flow and whatever the momentum row needs to absorb
it. The two robust facts are the rest state at zero and the linear scaling.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_2

RHO_S = 2700.0
RHO_F = 1000.0
GRAVITY = 9.81
HEIGHT = 1.0


def _build(lambda_inv):
    """Hydrostatic column with ``xi_inv = 0``, so only the gauge term can flow."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 24),
        minCoords=(0.0, -HEIGHT),
        maxCoords=(0.1, 0.0),
        qdegree=4,
    )
    depth = -mesh.X[1]
    variable = uw.discretisation.MeshVariable
    u_s = variable("gauge_u_s", mesh, 2, degree=2, continuous=True)
    p_t = variable("gauge_p_t", mesh, 1, degree=1, continuous=True)
    p_f = variable("gauge_p_f", mesh, 1, degree=1, continuous=True)

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_t, p_f, xi_inv=0.0, lambda_inv=lambda_inv, e=0.0,
        pressure_mode="total",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0
    # The mixture carries its own weight; the fluid carries its own.
    solver.bodyforce = sympy.Matrix([0.0, -RHO_S * GRAVITY])
    solver.fluid_model.Parameters.s = sympy.Matrix([[0.0, -RHO_F * GRAVITY]])

    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
        solver.add_dirichlet_bc(
            sympy.Matrix([RHO_F * GRAVITY * depth]), boundary, field_id=2
        )
    solver.tolerance = 1.0e-11
    return solver, (mesh, u_s, p_t, p_f)


def _solve(lambda_inv):
    """Build and solve, returning the column profile before the model is reset.

    The profile is read out here rather than by the caller: building the next
    case calls ``uw.reset_default_model()``, which discards the previous
    model's arrays.
    """
    solver, fields = _build(lambda_inv)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    return solver, fields, _vertical_velocity(fields[1])


def _vertical_velocity(u_s):
    """Every nodal ``w``, copied out.

    Not the ``x = min`` column: that is the ``Left`` wall, where the velocity
    is held at zero by the boundary condition and the gauge-driven flow is
    invisible. The problem is 1-D in ``y`` away from the walls, so the maximum
    over the mesh is the interior value.
    """
    return np.array(np.asarray(u_s.array)[:, 0, 1], copy=True)


@pytest.mark.tier_a
def test_without_the_gauge_term_the_column_is_at_rest():
    """``lambda_inv = 0`` leaves the hydrostatic column stationary.

    Nothing else in this setup can move the matrix: the body force is balanced
    by the pressure gradient, the fluid is pinned to its own hydrostatic
    profile, and ``xi_inv = 0`` removes the compaction coupling. A non-zero
    velocity here would mean some other term is unbalanced, and the scaling
    test below would then be measuring the wrong thing.
    """
    _solver, _fields, velocity = _solve(0.0)
    print(f"lambda_inv=0: max|u_s| = {np.abs(velocity).max():.3e}")
    assert np.abs(velocity).max() < 1.0e-6


@pytest.mark.tier_b
def test_the_gauge_term_drives_a_flow_that_vanishes_with_it():
    """The spurious flow is downward at mid-column and linear in ``lambda_inv``.

    ``div(u_s) = -lambda_inv p_t`` with ``p_t > 0`` makes the matrix converge:
    the interior velocity is negative, zero on both walls, and its magnitude is
    proportional to ``lambda_inv`` once the flow is small enough not to perturb
    the pressure field. The factor of ten here is asserted, not assumed — a
    misplaced gauge term, or one with the wrong sign, fails on the sign or the
    ratio.
    """
    _coarse, _coarse_fields, coarse_w = _solve(1.0e-4)
    _fine, _fine_fields, fine_w = _solve(1.0e-5)

    coarse_max = float(np.abs(coarse_w).max())
    fine_max = float(np.abs(fine_w).max())
    ratio = coarse_max / fine_max
    interior = int(np.argmax(np.abs(coarse_w)))

    print(
        f"lambda_inv=1e-4: max|w| = {coarse_max:.4e}, w at the maximum = "
        f"{coarse_w[interior]:+.4e}; lambda_inv=1e-5: max|w| = {fine_max:.4e}; "
        f"ratio {ratio:.2f}"
    )
    assert coarse_w[interior] < 0.0, "the gauge-driven compaction flow is downward"
    assert 9.0 < ratio < 11.0, f"expected a factor ten, got {ratio:.2f}"
    # It is a real, measurable flow at this setting, not solver noise.
    assert coarse_max > 1.0e-2
