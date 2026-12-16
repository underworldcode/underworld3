# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
"""
# Two-Phase Stokes-Darcy: Coupled Deformation and Fluid Flow

**PHYSICS:** porous_flow
**DIFFICULTY:** intermediate

## Description

A monolithic three-field solver for a deformable porous matrix saturated with a
fluid. The unknowns are the solid velocity `u_s`, a solid pressure field, and the
fluid pressure `p_f`. Deformation squeezes fluid out of the pore space, the fluid
pressure resists further compaction, and the two are solved together in one
Newton system rather than by operator splitting.

This example shows how to build and run that model, and verifies the setup
against a manufactured solution with a known exact answer. The problem setup
follows the reference implementation distributed with Lu, May & Huismans (2024).

## Two pressure formulations

The solver takes `pressure_mode`:

- `"total"` -- the solid pressure field is the **total pressure** `p_t`. The
  continuity and Darcy rows carry the `xi^-1`, `lambda^-1` couplings and a small
  `e` regularisation.
- `"compaction"` -- the solid pressure field is the **compaction pressure**
  `p_c = p_t - p_f = -zeta * div(u_s)`. Momentum sees `p_c + p_f`, and the
  `lambda` and `e` regularisers are dropped.

The two are algebraically equivalent at `lambda_inv = 0, e = 0` with
`p_t = p_c + p_f`, which this script checks numerically.

## Key Concepts

- **Stock constitutive models**: `ViscousFlowModel` for the matrix,
  `DarcyFlowModel` for the fluid. The solver does not invent its own rheology.
- **Effective vs total pressure**: the matrix responds to `p_t - p_f`.
- **Compaction viscosity** `zeta` sets how much pressure a given volume change
  generates (`xi_inv = 1/zeta`).
- **Manufactured solution**: the sources are derived symbolically from an
  assumed exact solution, so the discretisation error can be measured.
- **Pressure datum**: the `xi_inv` coupling ties the solid pressure to
  `div(u_s)`, so it is fully determined and needs no pin. Only `xi_inv = 0`
  leaves it a free Lagrange multiplier.

## Parameters

- `uw_resolution`: mesh resolution (default 16, i.e. 16x16 elements)

Override from the command line:

```bash
python Ex_TwoPhase_Stokes_Darcy.py -uw_resolution 24
```
"""

# %% [markdown]
"""
## Setup

A small relative-L2 norm makes the rest of the script self-checking: every run is
compared against the exact solution it was built from.
"""

# %%
import numpy as np
import sympy
import underworld3 as uw

params = uw.Params(
    uw_resolution=16,  # Mesh resolution: 16 gives 16x16 elements
)

uw.reset_default_model()
mesh = uw.meshing.StructuredQuadBox(
    elementRes=(params.uw_resolution, params.uw_resolution),
    minCoords=(0.0, 0.0),
    maxCoords=(1.0, 1.0),
    qdegree=8,
)


def relative_l2(field, exact):
    """Volume-weighted relative L2 error of a field against an exact expression."""
    exact_components = tuple(exact) if field.num_components > 1 else (exact,)
    numerical = tuple(field.sym[index] for index in range(field.num_components))
    error_integrand = sum(
        (n - e) ** 2 for n, e in zip(numerical, exact_components)
    )
    exact_integrand = sum(e**2 for e in exact_components)
    error = float(uw.maths.Integral(field.mesh, fn=error_integrand).evaluate())
    norm = float(uw.maths.Integral(field.mesh, fn=exact_integrand).evaluate())
    return np.sqrt(max(error, 0.0) / max(norm, np.finfo(float).tiny))


# %% [markdown]
"""
## Material properties

For the manufactured solution we keep these constant so the exact answer is
analytically simple. `zeta` is the compaction viscosity: the pressure generated
per unit volumetric strain rate is `p_c = -zeta * div(u_s)`, so `xi_inv = 1/zeta`.
`kappa` is the fluid mobility (permeability over fluid viscosity).
"""

# %%
x, y = mesh.X

eta_0 = 1.0
phi = 0.1
eta_phi = (1.0 - phi) * eta_0  # effective matrix viscosity
zeta = eta_phi / phi  # compaction viscosity
xi_inv = 1.0 / zeta
kappa = 5000.0 * phi**3  # fluid mobility
c = sympy.Rational(2, 3)  # deviatoric projection coefficient
P0 = 1000.0

print(f"eta_phi = {eta_phi:.4g}   zeta = {zeta:.4g}   xi_inv = {xi_inv:.4g}")
print(f"kappa   = {kappa:.4g}   deviatoric c = {c}")

# %% [markdown]
"""
## The manufactured solution

Pick smooth expressions for `u_s`, `p_c` and `p_f`, then derive the sources that
make them exact solutions. Because the sources are computed symbolically from the
same strong form the solver discretises, any sign or coefficient error in the
setup shows up as a non-zero residual.

The velocity is deliberately non-divergence-free: `div(u_s)` is what drives the
compaction pressure, so a solenoidal field would not exercise the coupling.
"""

# %%
exact_u = sympy.Matrix([sympy.sin(10 * x + 9 * y), sympy.cos(9 * x + 6 * y**2)])
exact_pc = P0 * sympy.exp(sympy.Rational(1, 10) * x**3 - sympy.Rational(2, 5) * y**2)
exact_pf = 20 * phi * P0 * sympy.exp(
    sympy.Rational(11, 100) * x + sympy.Rational(17, 100) * y
)
exact_pt = exact_pc + exact_pf

grad_u = exact_u.jacobian(mesh.CoordinateSystem.N)
div_u = sympy.trace(grad_u)

# The stock viscous model returns eta*(grad(u) + grad(u)^T); subtracting
# c*eta*div(u)*I leaves the deviatoric stress in plane strain.
stress = eta_phi * (grad_u + grad_u.T) - c * eta_phi * div_u * sympy.eye(2)


def divergence_of_matrix(matrix):
    return sympy.Matrix(
        [
            sum(
                sympy.diff(matrix[row, column], mesh.CoordinateSystem.N[column])
                for column in range(mesh.dim)
            )
            for row in range(mesh.dim)
        ]
    )


# Momentum:  -bodyforce - div(stress - p_t*I) = 0
bodyforce = divergence_of_matrix(exact_pt * sympy.eye(mesh.dim) - stress)

# Continuity:  div(u) + xi_inv*p_c + continuity_source = 0
continuity_source = -div_u - xi_inv * exact_pc

# Darcy:  -xi_inv*p_c + darcy_source - div(kappa*grad(p_f)) = 0
darcy_source = (
    kappa * (sympy.diff(exact_pf, x, 2) + sympy.diff(exact_pf, y, 2))
    + xi_inv * exact_pc
)

print("manufactured sources derived symbolically")

# %% [markdown]
"""
## Building the model

Everything below the `TwoPhaseStokesDarcy(...)` call is ordinary UW3: assign the
stock constitutive models, set their parameters, attach sources, and apply
boundary conditions. Velocities and `p_f` are Dirichlet on all four sides, and
no pressure pin is required.

`lambda_inv` and `e` are zero here so that the two pressure modes solve exactly
the same equations. In a production run you would leave `e` at its default and
choose `lambda_inv` for the mass-conservation penalty.
"""

# %%
def build_model(pressure_mode):
    """Create a fresh set of fields and a solver for the requested pressure mode."""
    tag = pressure_mode
    u_s = uw.discretisation.MeshVariable(
        f"u_s_{tag}", mesh, 2, degree=2, continuous=True
    )
    p_solid = uw.discretisation.MeshVariable(
        f"p_solid_{tag}", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        f"p_f_{tag}", mesh, 1, degree=1, continuous=True
    )

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_solid,
        p_f,
        xi_inv=xi_inv,
        lambda_inv=0.0,
        e=0.0,
        c=c,
        pressure_mode=pressure_mode,
    )

    # The stock models do the constitutive work; we only supply parameters.
    solver.solid_model.Parameters.shear_viscosity_0 = eta_phi
    solver.fluid_model.Parameters.permeability = kappa

    solver.bodyforce = bodyforce
    solver.continuity_source = continuity_source
    solver.darcy_source = darcy_source

    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(
            sympy.Matrix([exact_u[0], exact_u[1]]), boundary, field_id=0
        )
        solver.add_dirichlet_bc(sympy.Matrix([exact_pf]), boundary, field_id=2)

    # No pressure pin is needed: xi_inv couples the solid pressure
    # algebraically to div(u_s), so it is fully determined. Set xi_inv = 0 and
    # it becomes a free Lagrange multiplier that must be pinned at one vertex.

    solver.tolerance = 1.0e-10
    solver.petsc_options["snes_type"] = "newtonls"
    solver.petsc_options["snes_rtol"] = 1.0e-10
    solver.petsc_options["snes_atol"] = 1.0e-10
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.petsc_options["pc_factor_mat_solver_type"] = "mumps"
    return solver, (u_s, p_solid, p_f)


# %% [markdown]
"""
## Solve: total-pressure form

`p_solid` holds `p_t` here.
"""

# %%
solver_total, (u_total, p_total, pf_total) = build_model("total")
solver_total.solve(zero_init_guess=True)
print(
    f"total mode: converged={int(solver_total.snes.getConvergedReason()) > 0}, "
    f"iterations={int(solver_total.snes.getIterationNumber())}"
)
errors_total = {
    "u_s": relative_l2(u_total, exact_u),
    "p_t": relative_l2(p_total, exact_pt),
    "p_f": relative_l2(pf_total, exact_pf),
}
print("  relative L2:", {k: f"{v:.3e}" for k, v in errors_total.items()})

# %% [markdown]
"""
## Solve: compaction-pressure form

Here `p_solid` holds `p_c`, and momentum internally uses `p_c + p_f`.
"""

# %%
solver_comp, (u_comp, pc_comp, pf_comp) = build_model("compaction")
solver_comp.solve(zero_init_guess=True)
print(
    f"compaction mode: converged={int(solver_comp.snes.getConvergedReason()) > 0}, "
    f"iterations={int(solver_comp.snes.getIterationNumber())}"
)
errors_comp = {
    "u_s": relative_l2(u_comp, exact_u),
    "p_c": relative_l2(pc_comp, exact_pc),
    "p_f": relative_l2(pf_comp, exact_pf),
}
print("  relative L2:", {k: f"{v:.3e}" for k, v in errors_comp.items()})

# %% [markdown]
"""
## The two formulations agree

If the substitution `p_t = p_c + p_f` is right, the total pressure recovered from
the compaction run must match the total pressure solved directly. This is the
cheapest end-to-end check of the setup: two different parameterisations of the
same physics, agreeing to solver tolerance.
"""

# %%
p_total_values = np.asarray(p_total.array)[:, 0, 0]
p_from_compaction = np.asarray(pc_comp.array)[:, 0, 0] + np.asarray(pf_comp.array)[:, 0, 0]

max_pressure_mismatch = float(np.max(np.abs(p_total_values - p_from_compaction)))
pressure_scale = float(np.max(np.abs(p_total_values)))
max_velocity_mismatch = float(
    np.max(np.abs(np.asarray(u_total.array) - np.asarray(u_comp.array)))
)

print(f"max |p_t - (p_c + p_f)| = {max_pressure_mismatch:.3e}")
print(
    f"  relative to max |p_t| = {max_pressure_mismatch / pressure_scale:.3e}"
)
print(f"max |u_s(total) - u_s(compaction)| = {max_velocity_mismatch:.3e}")

assert all(value < 1.0e-2 for value in errors_total.values()), errors_total
assert all(value < 1.0e-2 for value in errors_comp.values()), errors_comp
assert max_pressure_mismatch / pressure_scale < 1.0e-3, max_pressure_mismatch
assert max_velocity_mismatch < 1.0e-8, max_velocity_mismatch
print("\nAll checks passed: model setup is consistent in both pressure modes.")

# %% [markdown]
"""
## Where to go next

- **Convergence study**: solve at several resolutions and confirm the errors fall
  at the expected order (velocity degree 2 -> third order, scalars degree 1 ->
  second order). `tests/test_1202_stokes_darcy_mms.py` does exactly this.
- **Nonlinear rheology**: assign `solver.solid_model.Parameters.yield_stress` and
  switch to `ViscoPlasticFlowModel` for pressure-dependent strength. The solver
  uses the *constructed* viscosity, so yielding is accounted for consistently.
- **Physical boundary conditions**: prescribe `p_f` only at a drained surface and
  leave the other sides no-flow. If you do that, a manufactured `p_f` must also
  have zero normal derivative on the no-flow sides, or the comparison is invalid.
- **Physical problem**: replace the manufactured sources with a body force and
  real boundary conditions. The compaction length
  `delta_c = sqrt(kappa * (zeta + 4*eta/3))` sets how far pressure perturbations
  spread.
"""
