"""Buoyant melt segregation: the solved Darcy flux is McKenzie's ``C``.

This is the only test in which the *mixture* body force of
``TwoPhaseStokesDarcy`` produces flow. ``test_1143``'s manufactured problems
cancel that force by construction (its buoyancy reaches only Darcy's ``s``
term), and ``test_1142`` pins the momentum row's sign symbolically on a state
that is never solved. A density contrast moving melt is the physical core of
the two-phase formulation, so it needs one solved check against a closed form.

Setup: uniform porosity, constant mobility, rigid closed box, both buoyancy
terms on, no source. With ``w_s`` the matrix velocity, ``xi_eff = xi + (4/3)eta``
and ``rho_bar = phi rho_f + (1 - phi) rho_s``, the three compaction rows reduce
to one constant-coefficient equation,

    lambda^2 w_s'' - w_s = C,    lambda = sqrt(K xi_eff),
    C = K (rho_bar - rho_f) g = K (1 - phi) (rho_s - rho_f) g,

and with ``w_s = 0`` on both rigid walls and no fluid flux through the floor,

    q(y) = C [1 + tanh(H/2 lambda) sinh(y/lambda) - cosh(y/lambda)]
    w_s  = -q

exactly (McKenzie, *J. Petrol.* **25**, 713-765, 1984). Two consequences are
asserted below: in the interior ``q = C``, the classical buoyancy-driven
segregation flux, and it is *measured* rather than imposed, because no boundary
condition in this setup mentions any velocity other than zero. The matrix sinks
at the same rate, which is zero net volume flux in a closed box.

The walls' boundary layers are excluded from the pointwise comparison: the
no-flux condition is satisfied weakly, so the flux extrapolated from the P1
pressure is inaccurate in the last cell against the wall even where the
integrated flux there is right.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_2


#: Background porosity. Small and dimensional, so ``1 - phi`` is a genuine
#: small-porosity prefactor rather than the O(1) variable of the Simpson &
#: Spiegelman benchmark.
PHI_0 = 0.01

#: Solid and melt densities [kg m^-3]; the contrast drives the segregation.
RHO_S = 3000.0
RHO_F = 2500.0
GRAVITY = 10.0

#: Lumped permeability ``k / mu`` [m^3 s kg^-1].
MOBILITY = 1.0e-8

#: Viscosities [Pa s]. Their uniaxial combination gives ``xi_eff = 4.667e7`` and
#: ``lambda = 0.683 m``, so ``H/lambda = 14.6``: many compaction lengths, which
#: is what leaves a genuine interior between the two boundary layers.
SHEAR_VISCOSITY = 2.0e7
BULK_VISCOSITY = 2.0e7

#: Column height [m].
HEIGHT = 10.0


def _compaction_length():
    """``lambda = sqrt(K xi_eff)``, the decay length of a compaction mode."""
    return np.sqrt(MOBILITY * (BULK_VISCOSITY + (4.0 / 3.0) * SHEAR_VISCOSITY))


def _segregation_flux():
    """``C = K (1 - phi) (rho_s - rho_f) g``, McKenzie's segregation flux."""
    return MOBILITY * (1.0 - PHI_0) * (RHO_S - RHO_F) * GRAVITY


def _closed_box_flux(y):
    """Exact Darcy flux ``q(y)`` of the closed box, uniform porosity."""
    length = _compaction_length()
    u = np.asarray(y, dtype=float) / length
    tail = np.tanh(HEIGHT / (2.0 * length))
    return _segregation_flux() * (1.0 + tail * np.sinh(u) - np.cosh(u))


def _build(cells_y=140, gravity=True):
    """The column: three fields, rigid walls, buoyancy in both terms."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, cells_y),
        minCoords=(0.0, 0.0),
        maxCoords=(0.1, HEIGHT),
        qdegree=5,
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_c = variable("p_c", mesh, 1, degree=1, continuous=True)
    p_f = variable("p_f", mesh, 1, degree=1, continuous=True)

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_c, p_f, xi_inv=1.0 / BULK_VISCOSITY,
        pressure_mode="compaction",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = SHEAR_VISCOSITY
    solver.fluid_model.Parameters.permeability = MOBILITY
    # The mixture carries its own weight and the fluid carries only its own, so
    # the drive is the difference, (1 - phi)(rho_s - rho_f) g.
    solver.bodyforce = (PHI_0 * RHO_F + (1.0 - PHI_0) * RHO_S) * sympy.Matrix(
        [0.0, -GRAVITY if gravity else 0.0]
    )
    solver.fluid_model.Parameters.s = sympy.Matrix(
        [[0.0, -RHO_F * GRAVITY if gravity else 0.0]]
    )
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.petsc_options["snes_rtol"] = 1.0e-11
    solver.petsc_options["snes_atol"] = 1.0e-14
    solver.petsc_options["snes_max_it"] = 30
    solver.tolerance = 1.0e-11

    # No flow through any wall, free slip along it: u_x = 0 on Left/Right and
    # u_y = 0 on Top/Bottom. `oo` leaves the other component unconstrained.
    solver.add_condition(0, "dirichlet", sympy.Matrix([[0.0, sympy.oo]]), "Left")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[0.0, sympy.oo]]), "Right")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[sympy.oo, 0.0]]), "Top")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[sympy.oo, 0.0]]), "Bottom")
    # p_f enters only through its gradient, so one datum removes the null space.
    # The analytic solution has q = 0 at the top, so the datum constrains the
    # level without adding flux.
    solver.add_dirichlet_bc(sympy.Matrix([0.0]), "Top", field_id=2)
    return solver, u_s, p_f


@pytest.mark.tier_a
def test_buoyant_segregation_flux_is_mckenzies_c():
    """The solved flux is ``C`` in the interior and ``-u_s`` everywhere."""
    solver, u_s, p_f = _build(cells_y=140)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    length = _compaction_length()
    flux_scale = _segregation_flux()
    coordinates = np.asarray(p_f.coords)
    y = coordinates[np.abs(coordinates[:, 0] - coordinates[:, 0].min()) < 1.0e-9, 1]
    y = np.sort(y)
    points = np.column_stack([np.full_like(y, 0.05), y])

    flux = uw.function.evaluate(-solver.darcy_flux[1], points).reshape(-1)
    expected = _closed_box_flux(y)
    velocity = uw.function.evaluate(u_s.sym[1], points).reshape(-1)

    # One compaction length clear of each wall.
    interior = (y > length) & (y < HEIGHT - length)
    profile_error = (
        float(np.abs(flux[interior] - expected[interior]).max()) / flux_scale
    )
    counterflow_error = float(np.abs(velocity + flux)[interior].max()) / flux_scale

    # In that interior the fluid pressure gradient is lithostatic: p_f is P1 and
    # its interior solution is linear, so a centred two-point slope over one
    # compaction length is exact up to the solve. A wider window would average in
    # the boundary-layer tails, where p_f' still carries the decaying flux.
    window = np.array([[0.05, 0.5 * HEIGHT - length], [0.05, 0.5 * HEIGHT + length]])
    pressure = uw.function.evaluate(p_f.sym[0], window).reshape(-1)
    slope = (pressure[1] - pressure[0]) / (window[1, 1] - window[0, 1])
    lithostatic = -(PHI_0 * RHO_F + (1.0 - PHI_0) * RHO_S) * GRAVITY
    slope_error = abs(slope / lithostatic - 1.0)

    middle = int(np.argmin(np.abs(y - 0.5 * HEIGHT)))
    print(
        f"segregation: lambda={length:.4f} m (H/lambda={HEIGHT / length:.2f}), "
        f"C={flux_scale:.4e} m/s; q mid={flux[middle]:.6e} "
        f"({flux[middle] / flux_scale:.6f} C); max|q - exact|/C = {profile_error:.2e}; "
        f"max|u_s,y + q|/C = {counterflow_error:.2e}; "
        f"dp_f/dy = {slope:.4e} (lithostatic {lithostatic:.4e}, "
        f"{slope_error:.1e} relative)"
    )
    assert np.all(flux[interior] > 0.0), "melt must migrate upward"
    assert profile_error < 1.0e-3
    assert abs(flux[middle] / flux_scale - 1.0) < 5.0e-3
    assert counterflow_error < 1.0e-3
    assert slope_error < 1.0e-3

    # The flow is buoyancy-driven: with no density contrast nothing moves.
    quiet_solver, quiet_u_s, quiet_p_f = _build(cells_y=140, gravity=False)
    quiet_solver.solve(zero_init_guess=True)
    assert int(quiet_solver.snes.getConvergedReason()) > 0
    quiet_coordinates = np.asarray(quiet_p_f.coords)
    quiet_y = np.sort(
        quiet_coordinates[
            np.abs(quiet_coordinates[:, 0] - quiet_coordinates[:, 0].min()) < 1.0e-9, 1
        ]
    )
    quiet_points = np.column_stack([np.full_like(quiet_y, 0.05), quiet_y])
    quiet_flux = uw.function.evaluate(
        -quiet_solver.darcy_flux[1], quiet_points
    ).reshape(-1)
    quiet_velocity = uw.function.evaluate(quiet_u_s.sym[1], quiet_points).reshape(-1)
    print(
        f"  no gravity: max|q| = {np.abs(quiet_flux).max():.3e}, "
        f"max|u_s| = {np.abs(quiet_velocity).max():.3e} "
        f"({np.abs(quiet_velocity).max() / flux_scale:.2e} C)"
    )
    assert np.abs(quiet_flux).max() < 1.0e-6 * flux_scale
    assert np.abs(quiet_velocity).max() < 1.0e-6 * flux_scale
