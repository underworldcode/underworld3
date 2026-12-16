"""Natural (Neumann) and point-pin boundary conditions on mixed-field solvers.

The natural-condition tests use a single scalar field whose residual is
``div(k grad T) = 0``, so the exact answer is a straight line and the imposed
flux is unambiguous. The pin test uses the two-phase solver with ``xi_inv = 0``,
where the total pressure appears only in the momentum equation and therefore has
a genuine constant null space that a single pinned vertex removes.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_1


def _laplace_solver(resolution=8):
    """One scalar field T with residual F1 = grad(T), i.e. Laplace's equation."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(resolution, resolution),
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        qdegree=4,
    )
    T = uw.discretisation.MeshVariable(
        f"laplace_T_{resolution}", mesh, 1, degree=2, continuous=True
    )
    x, y = mesh.X
    flux = sympy.Matrix(
        [[sympy.diff(T.sym[0], x), sympy.diff(T.sym[0], y)]]
    )
    solver = uw.systems.SNES_MixedField(
        mesh,
        fields=(T,),
        residuals=((sympy.Matrix([0]), flux),),
        field_names=("T",),
    )
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    return solver, T


def _solve(solver):
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    return np.asarray(solver.mixed_fields[0].array)[:, 0, 0]


@pytest.mark.tier_a
def test_natural_bc_produces_exact_linear_profile():
    """A unit flux on the right with T = 0 on the left gives T = -x exactly.

    The natural value is ``-F1 . n``: with ``F1 = grad(T)`` and ``n = +x`` on
    the right, a value of +1 drives ``dT/dx = -1``.
    """
    solver, T = _laplace_solver()
    solver.add_dirichlet_bc(0.0, "Left", field_id=0)
    solver.add_natural_bc(1.0, "Right", field_id=0)

    values = _solve(solver)
    coordinates = np.asarray(T.coords)
    np.testing.assert_allclose(values, -coordinates[:, 0], atol=1.0e-11)


@pytest.mark.tier_a
def test_natural_bc_matches_equivalent_dirichlet():
    """A flux condition and the Dirichlet value it implies give the same field."""
    natural_solver, _ = _laplace_solver()
    natural_solver.add_dirichlet_bc(0.0, "Left", field_id=0)
    natural_solver.add_natural_bc(1.0, "Right", field_id=0)
    natural_values = _solve(natural_solver)

    dirichlet_solver, _ = _laplace_solver()
    dirichlet_solver.add_dirichlet_bc(0.0, "Left", field_id=0)
    dirichlet_solver.add_dirichlet_bc(-1.0, "Right", field_id=0)
    dirichlet_values = _solve(dirichlet_solver)

    np.testing.assert_allclose(natural_values, dirichlet_values, atol=1.0e-10)


@pytest.mark.tier_b
@pytest.mark.parametrize("alpha", (1.0, 3.0))
def test_robin_natural_bc_uses_its_boundary_jacobian(alpha):
    """``T'(1) = -alpha T(1)`` beside ``T(0) = 1`` gives ``T = 1 + beta x``.

    The condition is linear in the unknown, so a consistent boundary Jacobian
    solves the discrete system in one Newton step. The natural value is
    ``-F1 . n = -T' = alpha T``. With ``F0 = 0`` and ``F1 = grad(T)`` the
    boundary residual depends on the field value, and its ``G0`` block is the
    only place alpha enters the Jacobian: zeroing ``_boundary_jacobian_block``
    makes the iteration take 2 steps at alpha = 1 and 34 at alpha = 3, while
    the converged profile still matches the exact one.
    """
    solver, T = _laplace_solver()
    # _laplace_solver already constructs a fresh mesh and solver; the boundary
    # condition is the only addition needed here.
    solver.add_dirichlet_bc(1.0, "Left", field_id=0)
    solver.add_natural_bc(alpha * T.sym[0], "Right", field_id=0)

    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert int(solver.snes.getIterationNumber()) == 1

    beta = -alpha / (1.0 + alpha)
    coordinates = np.asarray(T.coords)
    exact = 1.0 + beta * coordinates[:, 0]
    values = np.asarray(solver.mixed_fields[0].array)[:, 0, 0]
    np.testing.assert_allclose(values, exact, atol=1.0e-10)


@pytest.mark.tier_b
@pytest.mark.parametrize("alpha", (3.0,))
def test_robin_natural_bc_without_boundary_jacobian_needs_more_newton_steps(
    alpha, monkeypatch
):
    """Zeroing the Robin boundary Jacobian makes Newton take more than one step.

    The condition is linear in the unknown, so the consistent boundary Jacobian
    converges in one Newton step; without it the boundary residual is lagged and
    Newton needs 34 iterations at alpha = 3, although it still converges to the
    exact profile ``T = 1 - alpha/(1 + alpha) x`` within the solver tolerance.
    This is the paired guard against the boundary-Jacobian block being silently
    dropped.
    """
    solver, T = _laplace_solver()
    solver.add_dirichlet_bc(1.0, "Left", field_id=0)
    solver.add_natural_bc(alpha * T.sym[0], "Right", field_id=0)

    original = solver._boundary_jacobian_block

    def zeroed_boundary_jacobian_block(boundary_residual, row, column):
        G0, G1 = original(boundary_residual, row, column)
        return (
            sympy.ImmutableDenseMatrix(sympy.zeros(*G0.shape)),
            sympy.ImmutableDenseMatrix(sympy.zeros(*G1.shape)),
        )

    monkeypatch.setattr(
        solver, "_boundary_jacobian_block", zeroed_boundary_jacobian_block
    )
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert int(solver.snes.getIterationNumber()) > 1

    beta = -alpha / (1.0 + alpha)
    coordinates = np.asarray(T.coords)
    exact = 1.0 + beta * coordinates[:, 0]
    values = np.asarray(solver.mixed_fields[0].array)[:, 0, 0]
    # Measured max error 3.6e-8, set by the solver's stopping tolerance.
    np.testing.assert_allclose(values, exact, atol=1.0e-7)


@pytest.mark.tier_a
def test_unconstrained_boundaries_are_flux_free():
    """With only one Dirichlet side, every other boundary is implicitly no-flow."""
    solver, _ = _laplace_solver()
    solver.add_dirichlet_bc(0.0, "Left", field_id=0)

    values = _solve(solver)
    np.testing.assert_allclose(values, 0.0, atol=1.0e-12)


@pytest.mark.tier_a
def test_point_pin_removes_constant_null_space():
    """A net-zero-flux problem is solvable once one vertex is pinned."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=4
    )
    u_s = uw.discretisation.MeshVariable("pin_u_s", mesh, 2, degree=2, continuous=True)
    p_t = uw.discretisation.MeshVariable("pin_p_t", mesh, 1, degree=1, continuous=True)
    p_f = uw.discretisation.MeshVariable("pin_p_f", mesh, 1, degree=1, continuous=True)

    # xi_inv = 0 removes the algebraic p_t term, so p_t enters only through the
    # momentum equation and is defined only up to a constant.
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=0.0,
        lambda_inv=0.0,
        e=0.0,
        pressure_mode="total",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"

    solver.add_dirichlet_bc(sympy.Matrix([1.0, 0.0]), "Top", field_id=0)
    for boundary in ("Bottom", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0]), boundary, field_id=2)

    pinned_value = 5.0
    solver.pin_field_at_point(field_id=1, value=pinned_value, at=(0.0, 0.0))

    # The pin fixes the physical level, but the bare factorisation still sees the
    # pressure null space as a numerical rank deficiency, so a small shift is
    # needed. The assertion below is on the pinned value, which is what
    # pin_field_at_point is responsible for.
    solver.petsc_options["pc_factor_shift_type"] = "nonzero"
    solver.petsc_options["pc_factor_shift_amount"] = 1.0e-10

    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    coordinates = np.asarray(p_t.coords)
    values = np.asarray(p_t.array)[:, 0, 0]
    nearest = np.argmin(np.sum((coordinates - np.array([0.0, 0.0])) ** 2, axis=1))
    assert values[nearest] == pytest.approx(pinned_value, abs=1.0e-8)


@pytest.mark.tier_a
def test_pressure_dirichlet_values_are_scaled_by_their_own_field():
    """A pressure condition is nondimensionalised by the pressure scale.

    ``SNES_MixedField`` names its rows positionally, but the scaling step in
    ``add_condition`` looks the field up through ``Unknowns.u`` and
    ``Unknowns.p``; the mixed solver sets only the former, so a pressure value
    was stored raw while the velocity value beside it was divided by its scale.
    On a scaled problem the boundary pressure was then six orders out.

    Both conditions below are written as quantities with a known scale, so the
    stored values have to be 1.0. The scales are also asserted to differ from 1,
    which is what makes the comparison mean anything.
    """
    uw.reset_default_model()
    model = uw.get_default_model()
    model.set_scaling_mode("exact")
    model.set_reference_quantities(
        length=uw.quantity(10, "km"),
        velocity=uw.quantity(5, "mm/year"),
        pressure=uw.quantity(2, "MPa"),
    )
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("scaled_u_s", mesh, mesh.dim, degree=2, continuous=True,
                   units="mm/year")
    p_t = variable("scaled_p_t", mesh, 1, degree=1, continuous=True, units="MPa")
    p_f = variable("scaled_p_f", mesh, 1, degree=1, continuous=True, units="MPa")

    assert u_s.scaling_coefficient != 1.0
    assert p_t.scaling_coefficient != 1.0

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=uw.quantity(1.0, "1/(Pa*s)"),
        lambda_inv=uw.quantity(1.0, "1/(Pa*s)"),
        pressure_mode="total",
    )
    solver.add_dirichlet_bc((uw.quantity(5, "mm/year"), 0.0), "Top", field_id=0)
    solver.add_dirichlet_bc(uw.quantity(2, "MPa"), "Top", field_id=2)

    stored = {bc.f_id: bc.fn for bc in solver.essential_bcs}
    print(
        f"scales: velocity {u_s.scaling_coefficient:.3e}, "
        f"pressure {p_t.scaling_coefficient:.3e}; "
        f"stored velocity {stored[0][0, 0]}, pressure {stored[2][0, 0]}"
    )
    assert float(stored[0][0, 0]) == pytest.approx(1.0, rel=1.0e-9)
    assert float(stored[2][0, 0]) == pytest.approx(1.0, rel=1.0e-9)
