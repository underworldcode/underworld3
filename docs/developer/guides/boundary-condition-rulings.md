---
name: boundary-condition-rulings
description: Which boundary treatment to use in Underworld3 and why — rotated strong free-slip over Nitsche or penalty, Nitsche only for a condition that must evolve, natural tractions, essential data as controls in an adjoint, what happens at corners, and the mesh-side traps that leave a condition silently empty. Read with the class-level view of a solver, which lists the mechanisms it accepts.
families: [Stokes, Stokes_Constrained, VE_Stokes, NavierStokes, Poisson, Diffusion, AdvDiffusion, SteadyStateDarcy, TransientDarcy, Richards, Elasticity, Elasticity_Mixed]
kind: guide
---

# Boundary conditions: the rulings

A solver lists the mechanisms it accepts (`uw.systems.Stokes.view()`:
essential, natural, Nitsche, rotated free-slip, fault contact, and for a
saddle point the multiplier constraint). This page says which to choose,
and what each one commits you to.

## Free-slip: rotated strong free-slip, not Nitsche or penalty

`solver.add_rotated_freeslip_bc(conds, boundary, normal=None)`, value first:
`conds=0` is free-slip, a scalar or expression prescribes the wall-normal
datum strongly.

- It enforces $v\cdot\hat n = 0$ to machine precision; Nitsche and penalty
  leak at about $10^{-3}$.
- It is correct on curved, tilted and deformed boundaries: the normal is
  taken per node, measure-weighted to match the facet integral the
  assembler evaluates (#560). A given `normal=` does not change that
  direction (#1168, ruled 2026-12-14): it sets the normal's sense, is the
  direction the declared rigid-rotation modes are tested against, and is the
  direction of a non-zero wall-normal datum. Before the ruling a given normal
  was the constraint direction, and on walls with facets of unequal length
  (an ellipse, or an adapted or graded circle) it cost most of the wall slip
  (43.7 % from the reference on an elliptical annulus, against 0.19 % with the
  facet normal).
- It works inside the nonlinear SNES and with geometric multigrid, and is
  transparent to the tangent (`consistent_jacobian` behaves as it would
  without it).
- Its reaction is the boundary normal traction, read with
  `solver.boundary_normal_traction(boundary)`; no augmented-Lagrangian
  splitting is involved.
- Where the rotated wall meets an essential wall, a component the essential
  condition constrains contributes zero to σ_nn, and the free components keep
  their load (Louis, 2026-11-04, #936).

Governing document: [rotated free-slip](../subsystems/rotated-freeslip.md).

## Nitsche: only for a condition that must evolve

A hard rotated constraint cannot morph. A condition that changes character
in time, a Dirichlet-to-Neumann ramp or a traction that switches on, is a
Nitsche condition (`add_nitsche_bc`). These rulings come with it:

- The condition's traction and penalty read the constitutive model when
  the solver builds its kernels, not when `add_nitsche_bc` is called. A
  viscoelastic model is elastic only once a solve sets its step, so a
  condition added before that now carries the elastic stress and its
  history, as the volume does. Before #1391 it kept the viscous stress: on
  an 8 x 8 box with a body force it was 29-80 % off rotated free slip after
  one step. The traction is the model's flux only; a grad-div penalty or a
  DEVSS term in the volume flux is not in it.
- A transversely isotropic model stays further from rotated free slip
  than an isotropic one (about 1 % at $\eta_1/\eta_0 = 0.1$ on that box,
  viscous or viscoelastic) and converges more slowly. The viscous one is
  1.1e-2, 3.5e-3 and 1.0e-3 at 8, 16 and 32 cells a side, about
  $h^{1.8}$; an isotropic viscoelastic one converges at about $h^3$. The
  cause is not settled (that part of #1391 is open).

- The penalty scale must be recalibrated whenever the cell size is
  redefined (#734). A value of 10 was a cliff, a hundred times worse than
  12.5, after the cell size changed under it; the scale is tied to the
  cell size by #697.
- Nitsche is the one mechanism whose boundary Jacobian reads the unknown,
  so a solver carrying it takes the matrix route for its adjoint and
  refuses a parameter in a Dirichlet datum until the boundary tangent is
  in the reaction term.
- On Stokes, a parameter in a Nitsche datum also enters the condition's
  continuity-row term, which is tested against the pressure adjoint: pass
  `lam=` (the pressure part of the `adjoint_solve` target) to
  `sensitivity`, which refuses without it (#1143).

## Natural conditions: tractions and fluxes

`add_natural_bc(value, boundary)` is a facet load. The value is the boundary term
of the residual, $-F_1\cdot\hat{\mathbf n}$ with $\hat{\mathbf n}$ outward. On a vector
solver whose flux is the stress (Stokes, Elasticity) that is **minus the traction**,
$-\boldsymbol\sigma\cdot\hat{\mathbf n}$: a pressure $p$ on a boundary is `p * n`. On the
generic vector solver and the projections it is $-F_1\cdot\hat{\mathbf n}$ of whatever
flux they are given. Measured on Lamé's cylinder, and pinned for the vector
solvers by the traction patch tests in `tests/test_1401_elasticity_static.py` and
for Stokes by `tests/test_1393_compressible_saddle_point_tangent.py`.
`mesh.Gamma` in the
expression resolves to the facet normal: exact per quadrature point on an
external boundary, the declared analytic normal on an internal one, where
PETSc's normal is orientation-ambiguous (#327). A parameter in a natural
condition is differentiated by the adjoint as a facet part with nothing
further from the user.

In 3-D, an expression in the coordinates (a load, a radial normal) is
evaluated at the point where the fields and basis are, on every triangular
face whatever its orientation in its cell, so a load on a refined mesh keeps
its moments, and a load on an internal surface does not depend on which of a
face's two cells assembles it (#1188). Quadrilateral faces of hexahedral
meshes are not covered.

## Essential data

`add_essential_bc` and `add_dirichlet_bc` are the same call. Components
given as `None` (or `sympy.oo`) are left free. Three things to know:

- PETSc constrains the closure of each labelled boundary, corner vertices
  included, and inserts the data boundary by boundary in the order they
  were registered, so where two boundaries meet the later one's datum is
  the one applied. Register the lid last if the lid's value is the one the
  corner should carry.
- A named parameter in a datum is a control: `solver.gradient(...)`
  carries its reaction term (#762). A bare number is not a control, since
  it has no name.
- A datum given as a plain number is scaled by the model's units at
  registration; a symbolic datum is scaled when it is compiled. Either way
  the transcript's key shows the value as applied.

## Physical circular walls on affine annulus meshes (experimental)

`Stokes.add_cylindrical_wall_transfer` registers a lagged rotated normal
constraint and tangential natural load for free slip on the true circle.
`Stokes.add_cylindrical_zero_slip_transfer` registers a full-vector shifted
Dirichlet condition. These replace the ordinary wall registration on each
boundary. Both require nondimensional affine triangles, continuous
P2 velocity/P1 regular pressure, and a complete inner/outer circle pair.

Each wall's circle is the one the mesh declares for it
(`mesh.analytic_surface(label)`), never a radius from the caller, and the
same holds for the sheet and outer wall of `cylindrical_pressure_lifting`. A
boundary the mesh does not declare as an origin-centred circle is refused:
undeclared (a mesh read from a file declares nothing), released (after
`mesh.deform` or a direct coordinate write), or declared as a plane. If a
mover slides the walls and keeps them on their circles, the next lagged solve
builds the wall geometry again and restarts the lagged datum from zero.

Call `solve_cylindrical_wall_updates(walls=walls, updates=...)` for free slip,
or `solve_cylindrical_zero_slip_updates` for zero slip, with the pressure
nullspace enabled. The explicit update count performs one initial solve plus
that many numerical wall updates. Check the returned physical-circle residuals
and update changes; a solver convergence flag alone does not establish wall
iteration convergence. Free-slip transfer also requires constant viscosity.

Pressure splitting remains separate. For free-slip transfer, pass the known
`pressure_jump` expression from `cylindrical_pressure_lifting`, or the scalar
DG P1 `pressure_jump_field` from `pressure_split`; pass zero without splitting.
The latter uses one-sided cell coefficients, without averaging a jump at
facets. Keep the split's exterior natural datum on natural components.
Zero-slip transfer needs only velocity, so it accepts either pressure-split
workflow without a wall pressure input. The wall traction after these solves
is read with the existing `boundary_normal_traction` and `boundary_flux`, on
the polygonal wall. Method docstrings give the equations, references and
limitations; see also [Prescribed pressure jumps](../../advanced/prescribed-pressure-jumps.md).

These methods are opt-in and experimental: no stability or convergence theorem
is claimed, and the wall updates are not recorded in the run transcript, so a
run that uses them inside `model.step` understates what it did.

## The mesh side: conditions that come out empty

- Gmsh physical groups must be numbered in the order of the boundary
  enumeration, or the conditions attach to the wrong stratum and are
  silently empty. Check `mesh.view()`, which lists the boundaries with
  their sizes at level 1.
- A patch on a fault must be at least three cells across to be split;
  smaller, the split refuses.
- A boundary condition on a field that is not the solver's unknown (a
  pressure datum on a Stokes solver) is accepted by the solver but not by
  the adjoint, which refuses rather than drop it.
