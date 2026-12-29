# Rotated strong free-slip and the prescribed-normal datum

The rotated free-slip boundary condition imposes

$$\mathbf{u}\cdot\hat{\mathbf{n}} = \tilde u_n$$

strongly — as an exact per-node constraint, not a weak (Nitsche/penalty) term —
by rotating each boundary node's velocity components into a (normal,
tangential) frame and constraining the rotated normal component. `conds = 0`
(the default datum) is free-slip; a non-zero scalar `conds` prescribes the
wall-normal velocity, which is what the free-surface manager uses to keep the
surface a material boundary.

```python
stokes.add_rotated_freeslip_bc(0, "Upper", normal=nhat)          # free-slip
stokes.add_rotated_freeslip_bc(h_dot.sym[0], "Upper", normal=nhat)  # u·n̂ = field
```

A free-slip wall is constrained along its geometric facet normal, measure-weighted
so that it is consistent with what the assembler integrates (see below). `normal=`
(a sympy `1×dim` matrix in `mesh.X`, such as `X/|X|` on a spherical cap, or a
constant array) does not change that direction (#1168). It sets the normal's
**sense** (which way σ_nn points) and is the direction the declared
rigid-rotation modes are tested against. A wall with a non-zero datum is the
exception: it is constrained along its given normal, the direction the datum
prescribes (a free surface's `u·ẑ = ḣ`). The datum must be a
*scalar* (a number, an expression of `mesh.X`, or a scalar field read); on an
enclosed boundary it must be discretely flux-free for incompressibility. A
corner or 3D-edge node shared between rotated boundaries has no single normal
and stays at the free-slip pinning (the datum is ignored there).

### The nodal normal is measure-weighted, not a bisector

A node that sits on more than one facet — a vertex in 2D, a vertex or an
edge-midpoint in 3D — gets one nodal normal, while the assembler integrates the
boundary term facet by facet. The two only agree when the node's normal is
parallel to the **measure-weighted** sum `Σ_f |f| n̂_f` (edge length in 2D, face
area in 3D), which is what the geometric path accumulates. Plain bisector
averaging `Σ_f n̂_f` — what UW3 did before issue #560 — is right only where the
facets are equal; on a **kinked** wall with unequal facets it leaves a residual
`sin(Δ/2)·(|f₁|−|f₂|)/6` in the node's free tangential row (Δ = kink angle), the
exact constant-pressure vector stops being a null vector of the constrained
operator, and the pressure gauge goes unpinned. **Axis-aligned** walls are
unchanged to the last bit — their facet normals have exactly 0/±1 components, so
`Σ_f |f| n̂_f` normalises to the same floats as `Σ_f n̂_f` whatever the weights.
A flat but *tilted* wall is not covered by that argument and can move by one ulp.

The sum runs over ALL facets meeting the node, so it must be completed **across
ranks**. Each boundary facet is labelled on exactly one rank, so a node on a
partition seam sees only some of its facets locally; the contributions are
summed through the DM's local↔global scatter before normalising, which is what
makes the normal partition-independent. Two things had to go with it: the
outward test now points away from the facet's own support cell (the mean of the
rank's coordinates is rank-local, and would let two facets of one node cancel),
and the node list comes from the local mesh's exterior facets rather than the
labelled subset, because a rank can own a node whose labelled facets are all on
neighbours.

### Which way is "outward" — and the sign of σ_nn on an inner boundary

The geometric normal points away from the facet's own support cell, which is the
**domain's** outward normal on any boundary. On a concave boundary — an annulus
or spherical-shell **inner** arc, the CMB — that points *toward* the centre of
curvature.

This changed at #560. The old rule pointed away from the mean of the mesh
coordinates, which on an inner arc is *into* the domain. So on a concave
boundary, through the geometric normal:

| quantity | before #560 | after |
|---|---:|---:|
| nodal radial component, annulus `Lower` | +1.000000 | **−1.000000** |
| `boundary_normal_traction("Lower")` | −5.233110e-02 | **+5.233110e-02** |

Magnitudes are identical to every digit; only the sign moves. `dynamic_topography_field`
is `h = −σ_nn/(Δρ g)` on top of that number, so it reverses there too, as does the
sign of a non-zero prescribed wall-normal datum (`u·n̂ = ũ_n`: positive now means
outflow *from the domain* on an inner arc, where before it meant inflow). Convex
boundaries — every box wall, an outer arc, a spherical cap — are unaffected: the two
rules agree there.

A given `normal=` sets the normal's **sense**: where it points against the
domain-outward facet normal, the facet normal is reversed. So `X/|X|` on an inner
arc is inward-of-domain and gives σ_nn of the opposite sign to the default. That is
deliberate — silently flipping it would change the meaning of a user's datum — but
it means **you must pass `-X/|X|` on an inner boundary if you want the
domain-outward convention.** The direction is the facet normal's either way (#1168).
`test_1018_rotated_nodal_normal.py` pins both halves.

### What a given normal does (#1168)

Every free-slip wall (datum zero) is constrained along its geometric facet normal,
whatever `normal=` says. A given normal is used for three things only:

- the normal's **sense**: where the given normal points against the domain-outward
  facet normal, the facet normal is reversed, so a wall-normal datum and σ_nn keep
  the orientation the caller chose (see above);
- the declared rigid-rotation modes: a declared mode is tested against the given
  normal at the wall's nodes (a rotation about the centre is exactly tangent to
  `X/|X|` on a circle or a sphere), and, being inexact against the facet-normal
  constraint rows, is removed along the directions the solve leaves free
  (`_finalize_rotated_solution`);
- the direction of a wall-normal datum: a wall with a non-zero datum is constrained
  along its given normal, since the datum is a velocity along it. The free surface
  prescribes the surface's vertical motion this way, and its flux gauge is taken
  along the same normal; along the facet normal its volume flux leaked 0.24 and the
  prescribed rate was missed by 0.31 (`test_1070`).

The facet normal is the direction the straight-facet boundary integral actually
sees, so the constant pressure stays a null vector of the constrained operator to
machine precision. `|A z|/|A|_F` on an annulus (`cellSize=0.15`), `z` = the
attached constant pressure, with the constraint along each normal:

| boundary | np | facet normal | constraint along `X/|X|` (before #1168's ruling) |
|---|---:|---:|---:|
| uniform arcs | 1 | **6.6e-20** | 1.1e-14 |
| uniform arcs | 4 | **6.7e-20** | 1.1e-14 |
| skewed (non-uniform facets) | 1 | **6.6e-20** | 3.1e-07 |
| skewed (non-uniform facets) | 4 | **6.7e-20** | 3.1e-07 |

**Why not constrain along the given normal.** When the normal velocity is fixed on
the whole boundary, the continuity row tested with a constant pressure is a sum,
over the boundary, of the facet-weighted normal flux. With the constraint along the
facet normal that sum is exactly the constraint already imposed. Constrained along
a given normal that varies along a faceted wall, each wall node's normal differs
slightly from its facet-weighted one, so the same row held a weighted sum of the
wall *slip* fixed, with the mean pressure as its multiplier: a constraint the
continuous problem does not have. At a wall node of a circle the weight is
$(|f_1|^2 - |f_2|^2)/12R$, for the lengths of the two facets that meet there, so it
vanished where the facets are equal (an `Annulus` as built) and not where the wall
nodes had slid along the wall (a mesh mover with slip, adaptation, a free surface)
or on a wall that is not a circle. On the direct-LU route the pressure pin then
replaced a real equation.

Manufactured Stokes solutions with free slip exact on both walls (viscosity 1),
relative L2 velocity error, modulo a rigid rotation on the annulus:

| case | normal | cell 0.1 | cell 0.05 | cell 0.025 |
|---|---|---:|---:|---:|
| annulus 1/2 < r < 1, nodes slid along the circles (θ → θ + 0.1 sin 2θ), slip ~ sin 2θ | default | 1.434e-2 | 2.502e-3 | |
| | `X/|X|`, now | 1.434e-2 | 2.502e-3 | |
| | `X/|X|`, constrained along it (before) | 32 % | 34 % | 34 % |
| same, nodes slid by θ → θ + 0.1 cos 3θ, slip ~ cos 3θ | default and `X/|X|` now (identical) | 1.714e-2 | 3.197e-3 | 5.850e-4 |
| elliptical annulus (outer semi-axes 1.5 and 1, inner circle 0.5), slip odd in x and y | default and the exact normal now (identical) | 2.066e-2 | 5.113e-3 | |
| | exact normal, constrained along it (before) | 63 % | 66 % | 67 % |

With a given normal on a free-slip wall the answer is now the default normal's to
the solve tolerance; the given normal changes only the sense of σ_nn and the
rigid-rotation gauge.

In parallel both normals constrain the same wall nodes. Each boundary facet is
labelled on one rank, so a rank can own a wall node whose facets all sit on
neighbours. The geometric path finds it by summing the facet normals over the
point SF; the analytic path sums a marker through the same scatter and then
evaluates the normal once per node, so every rank holding a node gives it the
same normal to the bit. Both paths are collective. Before #935 the analytic
path took only the nodes of the facets labelled on its rank, and such a node
got no constraint row: on coarse boxes a corner, from np 2; on a production
annulus an arc node, from np 24. The readers that take their nodes from the same
list (`boundary_normal_traction`, `boundary_normal_traction_integral` and the
dynamic topography field) dropped that node too.
`FreeSurface._surface_node_coords` completes its vertex set the same way.
Guard: `tests/parallel/test_1140_rotated_analytic_normal_wall_nodes_parallel.py`.

Why strong rather than Nitsche/penalty: the constraint holds to machine
precision (a penalty leaks ~1e-3, and the leak grows exactly where anisotropy
makes the boundary condition matter), it is correct on curved/tilted/deformed
boundaries, and the constraint **reaction is the boundary normal traction**
σ_nn (`solver.boundary_normal_traction`, `solver.dynamic_topography`) — the
quantity the free-surface machinery consumes. Reserve Nitsche for conditions
that must morph in time (Dirichlet→Neumann ramps).

**Implementation**: `src/underworld3/utilities/rotated_bc.py`; registration and
dispatch in `petsc_generic_snes_solvers.pyx` (`add_rotated_freeslip_bc`).

### The same rule holds for the other two free-slip paths

`add_constraint_bc` (the Lagrange-multiplier free-slip) and `add_nitsche_bc` do
not use `_boundary_velocity_nodes`. Their default constraint direction is
`mesh.boundary_normal(boundary)`, a P1 field assembled by
`Mesh._assemble_boundary_normal` — a second copy of the same accumulation, and
it was left rank-local when #560/#561 fixed the rotated one. That is **#564**:
on `Annulus(cellSize=0.12)` the worst nodal normal on the Upper arc was 3.0e-10
from the exact radial one in serial and **5.8e-02 (3.3°) at np=2, 3 and 4** —
one facet's normal instead of the average of two, so its size is set by the
facet's angular span and does not shrink with more ranks. End to end that moved
a constrained free-slip velocity by **3.4 %** between np=1 and np=2 (#495).

It is fixed the same way — the weighted contributions are summed through the
variable's own sub-DM local↔global scatter before normalising — and all three
accumulators now take their orientation and measure from one shared
`utilities/facet_normals.facet_measure_and_normal`, so they cannot drift apart
again. `boundary_flux._node_normals` is the third; its geometric branch is
unreachable today (its caller guards it with `if normal is not None`) and it
carries a `TODO(parallel)` rather than its own reduction.

Guard: `tests/parallel/test_1069_boundary_normal_parallel.py` (an analytic
oracle on the annulus, a global-facet-sum oracle in 2-D and 3-D, corner
preservation, a negative control, and the Nitsche end-to-end).

Two caveats that are *not* the normal, recorded so they are not re-derived:

* an **internal** boundary's facets have two support cells, so
  `Mesh._assemble_boundary_normal` skips them and
  `mesh.boundary_normal("Internal")` comes back **zero**. `rotated_bc` keeps
  PETSc's own face normal there instead. Neither is a supported configuration;
  do not read either as an endorsement.
* `add_nitsche_bc`'s default `local_h=True` scales the penalty by
  `mesh.cell_size()`, which is **partition-dependent in its own right** (it
  comes from a kd-tree query against this rank's centroids — see the
  `TODO(BUG)` on `Mesh._assemble_cell_size`). With `local_h=False` the Nitsche
  annulus agrees to 3.6e-10 at np=1…4; with it, to 6.6e-03. That is a separate
  defect from #564 and is not fixed by it.

## One solve path

There is a single driver, `solve_rotated_freeslip`: a manual outer
Newton/Picard loop that rotates the residual and tangent every iteration
(`F̂ = Q F`, `Ĵ = Q J Qᵀ`), imposes the constraint on the rotated normal rows,
and solves each increment with a self-contained fieldsplit-Schur KSP (geometric
FMG on the custom prolongation when the solver has a hierarchy, else GAMG; the
native 1/μ pressure mass as the Schur preconditioner). There is no separate
linear path and no up-front nonlinearity probe: a linear model converges after
its first increment and the loop self-terminates.

### Where the multigrid hierarchy comes from

Native geometric FMG cannot serve a rotated solve at all — the DM-coupled
hierarchy has no way to express the per-node rotation — so custom-P multigrid is
not an optimisation here, it is the only geometric option. The hierarchy is
resolved by `custom_mg.build_transfers`, which is the **same rule the standard
path uses**:

1. an explicit `set_custom_fmg` registration on the solver wins; otherwise
2. a **mesh-owned** coarse tail (`mesh._custom_mg_coarse_meshes`, what
   `mesh.adapt()` leaves on a refinement child) is picked up opportunistically,
   with the barycentric→RBF builder fallback, so a failed build degrades to GAMG
   rather than crashing the solve. In parallel the retry and the degrade happen
   on a verdict every rank holds: a builder failure, which is agreed across
   ranks as soon as the builder returns, or a check on allreduced sizes
   (`custom_mg.CollectiveBuildError`). Any other exception is one rank's while
   the others are inside the build's collectives, so it is raised rather than
   retried alone (#886);
3. for a Stokes velocity block, the **mesh's own refinement levels**
   (`dm_hierarchy`, wrapped in `custom_mg._DMLevelView`), taken automatically
   when the mesh was built with `refinement=N`. `rotated_bc._rotated_mesh_levels_wanted`
   decides it, on settings every rank holds: a `SNES_Stokes` (the mixed
   elasticity solver, a subclass, is left out), a mesh with at least two levels
   and no split-node fault, and a preconditioner that is `"auto"` or `"fmg"`, with
   no velocity `pc_type` of the user's own in `petsc_options` (which is told, not
   read; see below). The build is barycentric only. A failure goes
   straight to GAMG with one notice on rank 0, is recorded in `pc_fallbacks`,
   and is not tried again until the mesh moves; a moved mesh that fails again
   gives the notice again, so the fallback is never silent. There is no RBF
   retry, whose wider stencils are a poorer transfer. The pickup is kept on the solver as a
   resolution product (`auto_cached`): an explicit preconditioner choice drops
   it, and after a move of the mesh it is resolved again, so the levels follow
   the finest mesh and the transfers are rebuilt on them.

Before step 3, a refined mesh's levels reached a rotated solve only through a
hand registration: native FMG is what the options give a P2 Stokes velocity on a
refined mesh, and the rotated route does not read it. On a spherical shell at
np 4 with one refinement, GAMG hit its 200-iteration cap (105 s) where the
registered levels took 9 iterations (40 s).

`preconditioner="fmg"` on a mesh without refinement levels says so in the
fallback notice. An explicit `preconditioner="gamg"` is a choice, not a symptom,
and is not told to register levels.

The rotated route does not read `fieldsplit_velocity_pc_type` from
`petsc_options`: it builds its velocity block from index sets, as geometric
multigrid or GAMG. A value of the user's own (one that differs from what UW3
recorded writing) is told once per solver and value, with the method the solve
used and a pointer to `preconditioner=` and `set_custom_fmg`. Set before the
first solve, such a value also turns the automatic levels off, so a refined
mesh gets GAMG (33 velocity iterations against 5 on one annulus); set after an
automatic solve, the levels already taken are kept. A user's `"gamg"` is not told, since UW3
writes that value there itself, and the automatic levels are still taken, as on
the standard route; `preconditioner="gamg"` is the way to insist on GAMG.

Step 2 used to be unreachable from here. The standard path's injection hook runs
*after* the rotated dispatch has already returned, and the rotated builder
consulted only `solver._custom_mg` — so an `adapt()` child under rotated
free-slip reported `velocity_pc == "GAMG"`, indistinguishable from having no
hierarchy at all, and lost its multigrid silently (#467). That is the
`adapt-on-top-faults` workflow's own configuration: a fault resolved by local
refinement on an adapt child, with rotated free-slip chosen over Nitsche because
it composes with transverse isotropy.

The option bundle for both the FMG and the GAMG velocity block comes from
`utilities/multigrid_options.py`, shared with the native and standard custom-P
routes, so the rotated block cannot be configured differently by accident. The
coarse solve is the shared one, a redundant LU with a nonzero factor shift that
acts only on a pivot below PETSc's zero-pivot tolerance (#901). This route
writes the bundle under a prefix unique to the solve and drops it when the
set-up is done, so its coarse solve cannot be overridden through
`petsc_options`. See
[the solvers subsystem doc](solvers.md) for the bundle itself.

The free-slip gauge is fixed on the fine operator, by the verified rigid
rotations, never by the coarse solve. The Galerkin-coarsened rotated block
inherits those rotations only nearly: the coarse operator is near-singular, not
singular. lambda_min/lambda_max is 2.0e-5 to 2.4e-8 on the annulus with 40 to 600
bottom cells, and 2.8e-4 on the spherical shell. The LU factors those levels at
the same answer and iteration counts as the solve it replaced, and also on a
faulted annulus with rotated coarse levels. The shift matters only on a singular
level, such as one that is the fine operator itself (#306's situation,
test_1111).

The coarse levels are rotated as well (`fault_mg.level_wall_rotation`, since
2026-10-14): each takes the per-node wall frame on its own nodes and loses its
normal rows, so the coarse space is exactly the constrained motion. A Cartesian
coarse level under a rotated finest keeps wall-normal unknowns the fine operator
reaches only through vanishing sines, and the smoother's nodal block inversion
meets a zero pivot there. Details in
[the split-level multigrid doc](fault-split-multigrid.md).

### The velocity sub-KSP must converge, not just apply

The velocity block is preconditioned by multigrid, but the KSP *around* that
multigrid is FGMRES to `0.1 × tolerance` — never `preonly`. This is not a
tuning preference. `PCFieldSplit` forms the Schur complement
`S = A₁₁ − A₁₀ A₀₀⁻¹ A₀₁` and applies `A₀₀⁻¹` through this same velocity KSP,
so `preonly` replaces `A₀₀⁻¹` with a single multigrid cycle and hands the
pressure Krylov a *different* system `S̃ ≠ S`, preconditioned by a 1/μ mass
matrix built for `S`.

Measured on an annulus with a weak plane reaching the constrained boundary
(`η₁/η₀ = 1e-3`, transversely isotropic): under `preonly` the pressure residual
falls by 4.4e4 in about 16 iterations and then **stagnates at a floor ≈ 3.1e-7**,
spending the remaining 184 iterations of its cap for nothing — on every outer
iteration, 9 outer iterations in total. Under FGMRES it converges by 1.1e8
monotonically in 17 pressure iterations, and the outer solve takes 1. The
isotropic control moves the same way (5 → 1), so this is a property of the Schur
application rather than of the anisotropy.

Note the Schur application is bitwise reproducible under both settings, so the
floor is *not* "the operator changes between applications" — `S̃` is a fixed
linear operator, just the wrong one. The precise origin of the floor (most
plausibly a range/null-space inconsistency between `S̃` and the constant-pressure
null space attached to `S`) has not been isolated.

The native (non-rotated) Stokes path and the GAMG fallback have always wrapped
their multigrid this way; the rotated custom-FMG branch was the sole exception.
`max_it` matches both (200); `rtol` matches the GAMG fallback (0.1 × tol), where
the native path asks for 0.033 × tol.

Two things make this easy to miss, and both are now instrumented. The outer
iteration count does not reveal it — a full Schur factorisation with a good
pressure mass still reports ~1 outer iteration while the inner solve grinds
underneath. And a velocity FGMRES that exhausts its cap returns
`KSP_DIVERGED_ITS`, which `KSPCheckSolve` deliberately does not escalate, so it
would degrade silently where `preonly` simply could not fail; the rotated path
now warns on it.

`solver._rotated_freeslip_info` therefore reports `velocity_pc`, `schur_pre` and
`velocity_pc_type` (PETSc's own view of the sub-PC), plus `vel_its_last` and
`pres_its_last`. The last two are **last-application samples, not work**:
`KSPGetIterationNumber` reports only the most recent solve, and the velocity KSP
is applied once per Schur `MatMult`. They are named `_last` so they are not
confused with the summed counts `solver_health` uses as its work axis; wiring
the rotated path into `SolverInstrumentation.sub_reports()` is the proper fix and
has not been done. On the opt-in `solver._rotated_use_lu` path there are no
sub-KSPs at all and both fields record `None`.

**An exact rotation is kept out of the multigrid's directions (#963).** Take an
analytic normal on a circle or sphere: the constraint then leaves a rotation an
exact null vector of the rotated velocity block, its Jacobi-scaled residual
max |(D⁻¹ A m)ᵢ| / max |mᵢ| about 1e-15. A multigrid cycle returns a rounding-level component along
it in each direction it makes. The KSP's null space removes the mode from the
right-hand side and the solution only, so the inner FGMRES floored near 1e-7
against its 3.3e-11 and ran to its cap of 200. Whether the outer solve converged
after that depended on rounding, so on the OpenBLAS kernel: on CI it did not, and
the job hung.

On the custom-FMG route the velocity sub-PC is therefore a projection around the
multigrid, `z = P M (P r)`. `P` removes every admitted rotation whose Jacobi-scaled
residual is at or below `max(1e-10, min(1e-6, 100 tol))`, orthonormalised; the
inner solve then takes about 4 cycles. Each row is scaled by its own diagonal, so
the measure is local: a viscosity contrast does not move it, and it tracks the
mode's constraint violation (2 to 3 times it). The scale it replaced,
|A m| / (|A|_F |m|), took its size from the stiffest cells, and a contrast of 1e5
or more then classed a faceted rotation as exact and projected it, at 2 to 4 times
the cost (#964, round 3).

The threshold follows the tolerance because what projecting a near-null mode costs
does (#964, round 4, a Linux workstation). On walls slid along their circles, at tol 1e-9 and
np 2:
- projecting paid at 62 tol: 19464 GMRES orthogonalisations against 140115 left
  unprojected;
- it cost at 180 tol: 49014 against 10528;
- at 620 tol it cost 2 times at np 2 and 4.5 times at np 4.

At tol 1e-11, a mode at 6.2e-8 projected ran the velocity solve into its cap. At
tol 1e-6 the cases from 6e-7 to 6e-6 cost the same either way, hence the cap at
1e-6. The floor keeps a mode exact to rounding projected at any tolerance. Left
unprojected, such a mode makes the count depend on the BLAS kernel (#963). A tolerance
change drops the workspace's KSP context, whose KSP tolerances and projection were set
for the old one, and keeps its rotation, operator and prolongation. A warm re-solve
already inside the new tolerance builds no context and records `None` for the
projection; the next solve that needs one builds it. At np 4, tol 1e-11, slide 1e-5,
projecting would have been 2.7 times cheaper (74392 against 203893): which side is
cheaper still depends on the rank count, and the threshold does not follow it. The record carries the threshold as
`null_mode_threshold`.

A rotation above the threshold is near-null and is left to the multigrid: a declared
rotation on a faceted sphere (6e-3 to 2e-2 on test_1131's shell), or on a circle
whose wall vertices are unevenly spaced, as a mover leaves them (6e-4 for walls slid
0.1 rad along their circles). The annulus as gmsh builds it has equal edges, so its
facet-averaged normal is radial at the vertices and its rotation is exact (4e-11):
it is projected under either normal.

The record carries `projected_null_modes`, the number projected, and
`null_mode_ratios`, that residual for each admitted rotation, on the custom-FMG
route. The GAMG velocity route projects nothing and records 0 and `[]`; the rotated
vector route and the direct LU record `None`. `velocity_pc_type` still names the
multigrid. The projection owns the multigrid it wraps and destroys it with itself.

The manual loop exists because the rotated operator `Q A Qᵀ` carries no DM
field information, so PETSc's DM-coupled fieldsplit cannot precondition it;
the increment is solved by an IS-built fieldsplit instead, driven from the
loop. The loop honours `zero_init_guess`, `picard`, the solver's
`consistent_jacobian` tangent policy (frozen / Newton / continuation), and a
user-set `snes_max_it` as its cap on Newton increments, 50 otherwise
(`_rotated_max_it`; #920, `test_1136`). As in PETSc's SNES, the residual is
tested after the last increment, so `snes_max_it = 0` is one residual
evaluation. Unlike the standard path's Picard warm-up, staged Picard steps count
against the cap.

### How the datum passes through Newton

The constraint is affine, and the design keeps every **accepted iterate
feasible** (`u·n̂ = ũ_n` exactly, via an affine snap in the rotated frame), so
each Newton increment satisfies the *homogeneous* constraint `n̂·δ = 0` — the
datum never touches the tangent, the increment right-hand side, the FMG
prolongation, or the null-space handling.

The one deliberate exception is a **cold start with a non-zero datum**: the
first increment carries the datum jump through the affine lift
(`zeroRowsColumns(rows, diag, x̂, b̂)`) at the rest-state tangent, and is
accepted without a line search. Snapping the zero state onto the datum instead
manufactures an extreme boundary-strip strain state whose shear-thinning
tangent produces a first step orders of magnitude too large — no line-searched
step descends (measured). A warm start is assumed smooth and takes the exact
snap directly.

### Convergence semantics

The loop converges on `‖F̂‖ ≤ rtol·ref + atol` with
`ref = max(‖F̂(u₀)‖, ‖F̂(0)‖)`: the **rest-state residual is the intrinsic
forcing scale**, so a good warm start (whose own initial residual is small) is
not punished with an ever-stricter absolute target. A step-norm exit (tiny
Newton step) is *verified* against the same reference before it may report
convergence — a stiff tangent also produces tiny steps far from the solution,
and an unverified tiny step goes back through the line search (a slow crawl
continues; a genuine stall ends the loop with an explicit warning). An
unconverged exit warns and leaves the last iterate in the fields, except for the
one case that raises, below.

**The absolute floor follows the problem's size (#1423).** With no `snes_atol`
set, `atol = c·S` with `c = min(1e-9, rtol)` and `S` the residual of the problem
at rest: zero velocity and pressure, the wall datum imposed, the stress history
in the fields. On a cold start and on a warm start of a stationary equation,
`S = max(r0, ‖F̂(0)‖)` (a cold start's `r0` is `‖F̂(0)‖`, with a lifted datum's
forcing joined to it); a warm start of an equation with memory, or with a datum,
evaluates one more residual, at zero velocity and pressure with the datum
imposed, and takes the larger of it and the reference. The loop's target is
then `T = rtol·ref + c·S <= 2 rtol max(ref, S)`. A linear problem therefore gives the same answer,
divided by its load, at every load. The fixed floor it replaces, 1e-11, decided
alone below a load of about 1e-7 and accepted the zero guess as converged from
1e-10, and a warm viscoelastic step was accepted unchanged once its residual fell
below it. A user's `snes_atol` is absolute and used as given; an explicit zero
(the elasticity solvers set one) is a zero floor. A tolerance of 0 now gives a
zero target, so the loop runs to its iteration cap (the old fixed floor stopped
it at 1e-11). The result dictionary reports `atol_floor` and `floor_scale`.

The constant was set from the round-off a converged solve reaches, `‖F̂‖/S`:
1e-15 to 1e-13 at viscosity contrasts up to 1e4, 2e-12 to 2e-11 at 1e6 and
8e-11 at 1e8 (annuli at three mesh sizes, a spherical shell, a large hydrostatic
pressure, a wall datum, a viscoelastic split fault near steady state). 1e-9 is
ten times the worst, and at load 1 it is looser than the old floor on those
meshes, never tighter. Round-off grows with the contrast and with refinement:
**viscosity contrasts of 1e8 to 1e10 may need a user `snes_atol`**. A solve that
ends above its target but within 100 times the floor says so and points at
`snes_atol`.

A cold start whose only forcing is the prescribed datum has a zero residual at
`u = 0`, before the lift. Its reference is then taken from the lifted iterate:
`rnorm0`, and so `ref`, is the residual measured after the first increment, and
a zero residual at iteration 0 is not accepted as convergence until the lift
has been applied. For a linear model such a solve takes two increments where
the lift alone would do (#883). The result dictionary reports the pieces: `rnorm0`, `ref`,
`fnorm_rest` (the rest-state residual, measured only for a warm start of a
stationary equation) and `rnorm_history` (one entry per pass of the loop).

A **cold start whose first linear solve fails** raises on every rank (#907). The
outer KSP of an increment (fieldsplit-Schur, vector or direct LU) can fail hard:
a preconditioner that failed (reason −11), a breakdown, a NaN, or a residual that
grew. On the first step of a solve from a zero guess (a warm request on zero fields
counts, with or without a datum), nothing has been produced.
With a preconditioner failing at iteration 0, the route used to write the zero
guess into the fields as if it were a solution.

The exception names the reason. `Stokes.solve` and `fault_contact.solve_with_fault`
(and so `FaultNetwork.solve`) raise it after the result is recorded: a caller
that catches it reads `converged = False`, the KSP reason in
`_rotated_freeslip_info`, and a negative SNES reason. The fields are not written.
Set `solver.tolerate_linear_failure = True` to warn and continue instead, as the
route used to; the fields then hold the zero guess. A cold datum lift whose solve
failed is not applied.

Elsewhere a hard failure only warns, and the line search rejects the failed
increment:
- on a warm start, the fields keep the caller's state;
- after an accepted step, they keep that iterate, and the loop's convergence
  verdict stands. A solve driven past round-off can fail its last linear solve
  this way with Newton already at 2e-10 of the reference residual, and a warm
  re-solve of such a state fails its first one.

**A workspace whose KSP failed hard is never cached**, whether the failure raised
or warned. PCMG and PCREDUNDANT do not reset a failed preconditioner's reason at
set-up, so a cached workspace fails every later solve at iteration 0, even after
the cause is gone. The next solve builds its workspace afresh, which costs one
full KSP set-up. On a 39k-dof FMG fixture that doubles the solve, 38.7 s to
76.5 s. A time loop driven past round-off fails its last increment every step,
so it pays that set-up every step.

An iteration cap (reason −3, petsc4py's `DIVERGED_MAX_IT`) only warns. So does
the velocity sub-solve's own reason, because the outer FGMRES absorbs an inexact
inner solve; when the outer solve failed hard, only the outer failure is
reported. The standard SNES path only warns on divergence.

### Null-space handling

The rigid-rotation candidates are the modes the mesh **declares** in
`mesh.nullspace_rotations` (#906): one on an annulus, three on a spherical shell
or a sheet on a sphere. A box declares nothing; detection then finds no mode. The mesh factories declare them, and the
standard Stokes path reads the same list for `petsc_use_nullspace`. A mesh built
without them (a gmsh import, a wrapped DM) declares its modes by assignment,
`mesh.nullspace_rotations = [sympy.Matrix([-y, x])]`. Assigning `[]` declares
that it has none. The setter refuses a field that is not a rigid rotation
(affine, with a nonzero antisymmetric gradient, zero on its axis: a screw is
refused). A mesh adapted, cut, split or placed into from a declaring mesh
inherits its modes, rewritten in its own coordinates, at any rank count; so does
the mesh the add-on partition moves a level into. `remesh` works in place and
keeps them. A mesh reloaded from a file declares nothing, like a gmsh import.

A declared mode is exempt from the test against the constraint rows when the
faceting is the only reason it could fail it (`_declared_mode_flags`):

- the exemption covers every wall's constraint rows. A wall with a given normal is
  also tested against that normal at its own nodes, which an exact normal passes to round-off and a wrong one fails
  (`_declared_mode_given_dofs`; the rows come from `build_rotation`, grouped by
  wall). Every free-slip wall is constrained along its facet normal (#1168), so the rotation
  fails the constraint rows by the faceting error on a given-normal wall too, and
  the inexact-mode correction removes it. Until #968 a mix of given and
  facet-averaged walls refused the exemption for every wall, so on a faceted wall
  the rotation stayed in the answer (rate 0.084 in a v_rms of 0.105 on a shell at
  cell size 0.35);
- the declared modes rotate about one point, their centre (all of `A c = -m0` at
  once; a single declared rotation in 3-D leaves a line, and is not exempt);
- each facet-averaged wall's vertices, the closure of its labelled facets, are
  equidistant from that centre to 1e-9 relative: the wall is a sphere (a circle in
  2-D) about it. Faceting keeps the vertices on the sphere and only the edge
  midpoints off it. Any other surface of revolution is tested.

A deformed wall fails the last check, a free surface after its first step for
example, or a cut that puts chord vertices on a wall. The modes then take the
constraint test like undeclared ones, and the solve warns once, naming the wall
and the spread of its vertices. The warning also says that the answer may carry a
rigid rotation. A mesh moved rigidly (translated by `mesh.deform`) still declares
its rotation about the old centre. The rotation it then carries is not a round-off
effect: an annulus shifted by 1e-3 carried 0.60 of its v_rms as a rigid rotation
about the new centre under the custom FMG, and 0.030 under GAMG, with the solve
reporting converged (serial, #969). The warning tells the user to declare it about
the new one through `mesh.nullspace_rotations`. The library does not fit a centre
to the moved walls (#969, ruled 2026-11-12). The verdict, the same for every mode, is in the
solve's `declared_modes_exempt` entry; which modes were admitted is in
`rotation_gauge`. Past the 1e-9 threshold the answer changes sharply: a rotation
that is only near-null is not removed, and the answer carries a poorly
determined rotation (measured on a shell, Linux: unmoved, rate 3.7e-15 in a v_rms
of 1.79; a wall moved by 5e-10, enough to cross the threshold, rate 5.6 in 4.59,
and the same up to a 1e-6 move).

That is the intended behaviour (ruling, 2026-11-08). A deformed wall's rotation is
kept as a near-null mode and is not removed as a gauge, because "the deformation
may not eliminate the null space". Projecting out a mode that is not exactly null
would also remove the part of it that the operator does determine. A model that
wants the rotation gone removes it after the solve: a least-squares projection of
the velocity against the rotation field, as `_project_out_rotation` in the
free-surface convection driver does (`free-surface-convection.md` §3). In parallel
its two sums are global reductions.

An exempt mode has its constrained rows zeroed, in the null space and in the
gauge removal alike, which makes it exactly compatible with `v·n = 0`. A test
against the rows would reject the modes on a faceted sphere: there the
facet-averaged normal leaves each declared rotation a violation of the order of
the discretisation error (0.0075-0.0164 on a 0.5 shell built on macOS; 0.0037-0.0054
on a 0.3 shell built on Linux), against a 1e-8 tolerance. Under the analytic
normal the modes are exact.

The outer Newton test is measured in the quotient space of the admitted modes.
A guard warns when the projected-out component dominates the converged
residual, which means the forcing has a net torque that free-slip walls cannot
balance. A declared mode with violation $s$ also carries a component of a
torque-free forcing, about $s^2/3$ of the forcing scale, so the guard warns only
above $10 s^2$ of the convergence reference. On #906's shell that component was
8.8e-5 of the forcing at $s = 0.016$ and 6.0e-6 at $s = 0.0042$ (the shells at
cell sizes 0.5 and 0.25). A torque of 1 %
of the forcing gave 1.7e-2 under either normal. For an exact mode $s = 0$, and
the guard is unchanged.

The size of the projected-out component is kept on the solver after every
rotated solve as `solver._rotated_rotation_gauge_residual` (zero when no mode
was admitted). It is the number the guard compares with the converged
residual. Its counterpart for the pressure gauge,
`_rotated_pressure_gauge_residual`, exists only when the solve ran with
`petsc_use_pressure_nullspace`.

A mesh that declares nothing is offered the Cartesian rotations. Each is
admitted to the increment null space and the post-solve gauge removal only if
it passes **two** tests: tangential to every rotated constraint row
(`Q·m ≈ 0` there), **and** a null vector of the assembled operator (`‖J·m‖ ≈ 0`
against the velocity diagonal scale). A declared mode takes the second test
too. The second test is what catches pinning the first cannot see — an essential condition on another
boundary leaves the mode tangential to the rotated wall while the eliminated
operator is *not* null on it, and admitting it projects an irreducible
component out of every increment (the residual then floors far above
tolerance instead of converging). The null space is therefore built after the
first Jacobian assembly.

### Parallel notes

- Every branch the loop takes is decided **collectively**. The datum-activity
  flag rides a PETSc `Vec` norm of the lift vector (the datum bookkeeping
  itself is rank-local — only owners of datum boundary nodes hold entries —
  and branching on it per-rank desynchronises the collective sequences: the
  np>1 deadlock class).
- All row surgery on vectors uses ownership-relative indices
  (`_zero_rows_local` / `_set_rows_local`); indexing a local slice with global
  rows is the np>1 crash class.
- Direct LU per increment (`solver._rotated_use_lu = True`) is a
  preconditioner-free diagnostic; use it to separate "the operator/constraint is
  wrong" from "the preconditioner is struggling". It fixes the pressure gauge by
  pinning one pressure DOF, the lowest global pressure row, chosen over all ranks
  (`_global_pressure_pin`). Each rank used to pin the first pressure DOF of its
  own chart, so at np > 1 the gauge was over-constrained and the answer depended
  on the partition (#348). The pin is a valid gauge only where constant pressure
  is an exact null mode of the constrained operator. A pressure Dirichlet
  condition already fixes the gauge, so nothing is pinned. On an open boundary
  the pin replaces a real equation (a given normal no longer can: the constraint is
  along the facet normal whatever `normal=` says, #1168):
  the direct solve then reports convergence to a different problem, and its
  answer is not a reference for the iterative one.
  A split fault inside closed walls keeps the null mode. The residual zeroes the
  pinned row after the pressure-mean projection, not before; before, the mean
  of the pinned row's residual was spread over the other pressure rows, and a
  pin beside a Dirichlet wall stalled the direct solve on a fault (#899).

## Result and reaction

The solve fills the solver's fields and stores a result dict
(`solver._rotated_freeslip_info`) with the rotation, the constrained rows, the
per-increment KSP iteration counts, the convergence verdict, and the
**reaction** — the converged Cartesian residual `F(u)`, which for a linear
residual equals `A·u − b` exactly. `boundary_normal_traction` projects the
nodal reaction onto the boundary normal (corner-correct) and de-smears it with
the shared boundary-mass machinery in `utilities/boundary_flux.py`;
`dynamic_topography_field` writes `h = −(σ_nn − σ̄_nn)/(Δρ g)` onto a surface
field for the free-surface integrator.

At a node an essential wall also constrains (a corner with a Dirichlet wall),
the constrained components are not in the reaction vector. They read zero and
contribute nothing to σ_nn; the free components keep their load (Louis's
ruling, 2026-11-04, #936). A fully constrained corner therefore carries zero
load; the de-smear can still give it a nonzero σ_nn from its neighbours (3-D
P2). `boundary_normal_traction` and
`boundary_normal_traction_integral` take the loads from one helper
(`_wall_normal_loads`), which counts each node once, on the rank owning its
first free component. Before #936 both read those components from an unzeroed
pooled vector, and the integral dropped a node whose first component was
constrained.

At such a corner the rotated constraint is reduced onto the free components
with the pinned ones at their values: `n_F·v_F = −n_P·g_P` (#939). With the
lid normal (3/5, 4/5) meeting `u_z = 1/20` on a side wall, the corner takes
`u_x = −1/15`. Before the fix the reduction held the pinned components at zero,
so `n·v = 0.04` there. A solver whose corner pin is anything but a plain zero
rebuilds its rotation at every solve, so a pin that follows the model clock is
read again each time. The solve still warns where the wall's condition cannot
hold: every component pinned, a wall normal lying wholly in the pinned
components, or a pin that cannot be evaluated at the node (a field).

### Which de-smearing mass (3-D)

`mass="auto"` uses the **P1-projected** recovery on a 3-D P2 trace. The full
("consistent") P2 **triangle** mass has vertex rows summing to exactly zero, so
it is singular on constants along those rows and `M⁻¹` amplifies any
perturbation of the nodal load at *vertices* by O(1) — independently of
resolution. Measured on the Zhong l=2 shell (#633): consistent-mass vertex
values are 7.6% low with no grad-div penalty, 28% low at `penalty=10` and 79%
low at 100, and the error is flat across a 3.2× refinement. The 2-D P2 **line**
mass has positive vertex row sums and is unaffected — which is why this appears
only in 3-D, and not because of dimension or curvature as such.

This is a trade rather than a strict improvement. Consistent-mass *midpoint*
values are superconvergent (0.1–1.5% at every penalty) and the P1 projection
gives that up, because under it the midpoints are the P1 interpolant of the
vertices. `"p1"` is the default because its error converges under refinement
(worst node 0.170 → 0.049 over cellSize 0.30 → 0.16) where the consistent
vertex error does not. **If you sample only midpoints, pass
`mass="consistent"`.** See also #404 (the vertex-integral checkerboard) and
#637 (only P1/P2 triangular traces are supported in 3-D at all).

## The adjoint transposes the rotated operator, not the Jacobian

`solver.adjoint_solve(b)` under rotated free-slip does not transpose `K`. The
forward solve never inverted `K` — it inverted `Â = Q K Qᵀ` with the wall-normal
rows struck out — so the adjoint is the transpose of that, taken in the same
frame and rotated back. `rotated_bc.solve_rotated_adjoint` owns the sequence,
and the solver dispatches to it whenever `_rotated_freeslip_bcs` is non-empty.

Everything follows from `Q` being orthogonal. Writing `μ̂ = Q μ` and `b̂ = Q b`,

```
⟨μ̂, Â δ̂⟩ = ⟨Qμ, Q K Qᵀ Q δ⟩ = ⟨μ, K δ⟩        ⟨b̂, δ̂⟩ = ⟨Q b, Q δ⟩ = ⟨b, δ⟩
```

so the rotated adjoint system is the physical one written in the boundary
frame, and `μ = Qᵀ μ̂` takes the answer back. Three consequences worth stating
because each one is a place the wiring could be wrong and still look plausible:

* **The constraint is part of the adjoint.** `zeroRowsColumns` zeroes the row
  *and* the column and puts a scalar on the diagonal, so it commutes with
  transposition: eliminating the constrained rows from `Âᵀ` gives exactly the
  transpose of the operator the forward solve ran on. The multiplier's
  wall-normal component is *set* to zero, not iterated towards it — the dual of
  a strong constraint is a strong homogeneous constraint on the same degrees of
  freedom.
* **The block structure survives.** UW3 assembles the velocity flux as `τ − pI`
  against `+div u`, so the operator is `[[A, −Bᵀ], [B, 0]]` and its transpose is
  `[[Aᵀ, Bᵀ], [−B, 0]]` — the off-diagonal **signs swap**, the blocks do not
  move, and the two swapped signs cancel in `B A⁻ᵀ Bᵀ` so the Schur complement
  keeps its sign as well as its sparsity. The fieldsplit-Schur setup, the 1/μ
  pressure-mass block and the custom-FMG prolongation all apply to `Âᵀ`
  unchanged. (That `−Bᵀ` is also why a symmetry check on the COMPOSITE matrix
  says nothing: it reads ~2.5e-2 for constant isotropic viscosity. The velocity
  block is the one to measure — 5.3e-17 there, against 5.7e-2 for a power-law
  TI tangent.)
* **The null space is shared.** A rigid rotation has zero strain rate, so
  `∫C:ε(·):ε(·)` annihilates it read from either side whatever the symmetry of
  `C`; the constant-pressure mode couples only through `Bᵀ`, which both
  operators carry in the same block. `_rotated_nullspace` therefore serves the
  adjoint as it does the forward — measured, not argued: on a free-slip annulus
  with a power-law TI tangent the admitted modes give `‖Â v‖` = 4.8e-17 / 2.3e-10
  and `‖Âᵀ v‖` = 4.8e-17 / 2.4e-10. Those are exact modes; a declared mode on a
  faceted sphere, or on a circle with unequal edges, is near-null, and leaves
  `‖Â v‖` of the order of its slack.

**Where there is a null space, the multiplier is returned modulo it.** Pinning
one boundary with an essential condition removes it — `_rotated_nullspace` then
returns `None`, and the gradient is unambiguous. That is the configuration to
prefer when a sensitivity is the point, and it is what
`test_0022_rotated_adjoint`'s gradient fixture uses. An enclosed free-slip
domain has an undetermined pressure level and, on an annulus or shell, an
undetermined rigid rotation. The forward fixes the gauge after the fact; the
adjoint has no rest state to fix it against, so the component of `b` along
those modes is projected out (`nsp.remove`). A misfit that is itself invariant
under rigid rotation loses nothing to this. One that is not is asking for the
sensitivity of a quantity the forward problem does not determine, and the
projection is what says so — so pin the gauge in the forward problem (a
Dirichlet boundary) rather than reading a rotation-sensitive gradient.

### What the test cannot see, and why `Qt` is still built

In 2-D with one normal per node **`Q` is exactly symmetric**: the frame
`numpy.linalg.svd` returns for a single normal is the Householder reflection
`[[nx, ny], [ny, -nx]]`, and `‖Q - Qᵀ‖` measures **zero** on an annulus. So
swapping `Q` for `Qᵀ` anywhere in either the forward or the adjoint path is
numerically invisible there — substituting one for the other in the adjoint's
dual rotation moves the gradient in the eighth digit (measured). That is an
accident of the 2-D single-normal case, not a licence to alias the two: a 3-D
boundary frame is a 3×3 orthogonal matrix whose two tangent rows are not pinned,
and a multi-normal corner block is not a reflection either. `build_rotation`
assembles `Qt` explicitly for that reason, and the adjoint uses `Q` for the dual
and `Qᵀ` for the answer because that is what the duality says, not because a 2-D
test forced it. **A 3-D rotated adjoint test would be the one that pins this
axis down; there isn't one.**

### Cost, and what is not cached

The adjoint builds a fresh KSP/PC every call (`ctx=None`), so each one pays a
full fieldsplit plus GAMG/FMG `PCSetUp` — the cost the #417 cross-solve cache
exists to avoid, on the one path an inversion calls in a loop. The prolongation
IS reused from that cache when the forward built one (it depends only on `Q` and
the hierarchy), which matters for more than speed: `_build_rotated_custom_Pl`
leaks the velocity submatrix and the rotated fine prolongation on every call —
nothing owns them, and `_destroy_rotated_linear_cache` only dereferences the
list. An adjoint workspace cache keyed the same way as the forward's would fix
both; it is not built.

`tests/test_0022_rotated_adjoint.py` is serial: at np>1 it trips the JIT
rank-divergence guard about half the time (#752), in the forward solve rather
than the adjoint.

`J` must be assembled with the **consistent** tangent. A forward that ran
Picard leaves the frozen-viscosity operator on the SNES, which is not `∂R/∂u`;
`adjoint_solve` rebuilds it, and `adjoint_support()` says so in its reason.

**Fault contact still refuses.** Its rotated operator carries an additive
interface tangent, reassembled at every iterate, and that term's transpose is
not routed into the adjoint.


## Tests

`tests/test_1018_rotated_freeslip.py` (serial: essential-equivalence, FMG,
tangent policies, datum linear + nonlinear),
`tests/parallel/test_1066_rotated_datum_parallel.py` (np≥2: partition
independence of the linear datum and the nonlinear Newton datum path),
`tests/test_0022_rotated_adjoint.py` (the adjoint gradient against a central
finite difference on an annulus with a transversely isotropic viscosity — a
curved boundary so the rotation is a real per-node frame, and a tangent with no
major symmetry so a wrong transpose cannot hide behind a symmetric operator).
