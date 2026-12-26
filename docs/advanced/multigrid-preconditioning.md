---
title: "Multigrid Preconditioning (FMG vs GAMG)"
---

# Multigrid Preconditioning: FMG vs GAMG

Underworld3 solvers are preconditioned with multigrid. There are two flavours,
and choosing the right one — or letting the solver choose for you — makes a large
difference to robustness and cost, especially on adapted or anisotropic meshes.

- **GAMG** (*algebraic* multigrid) builds its coarse levels from the assembled
  operator's connection graph. It is general and needs no mesh hierarchy, but it
  is **sensitive to anisotropy**: stretched cells (exactly what mesh adaptation
  produces) degrade the aggregates and the iteration count can cliff.
- **FMG** (geometric *Full Multigrid*) builds its coarse levels from a genuine
  **mesh refinement hierarchy**. Because the hierarchy is geometric, it is
  **inherently robust to anisotropy** — the coarse spaces are correct regardless
  of how the operator is stretched.

## The one-liner: build a mesh with `refinement`

Geometric multigrid needs a refinement hierarchy. Build one by passing
`refinement=N` to any mesh constructor:

```python
import underworld3 as uw

# refinement=2 -> a 3-level geometric hierarchy (coarse -> medium -> fine)
mesh = uw.meshing.Annulus(radiusInner=0.5, radiusOuter=1.0,
                          cellSize=0.1, refinement=2)

stokes = uw.systems.Stokes(mesh)
# ... constitutive model, body force, boundary conditions ...
stokes.solve()        # velocity block is preconditioned with geometric FMG
```

That is the whole story for the common case. When the mesh carries a hierarchy,
the solver **automatically** uses geometric Full Multigrid on the velocity block
(for Stokes) or the top-level preconditioner (for scalar/vector solvers). When it
does not, the solver falls back to GAMG. You do not need to set any PETSc options.
This holds for a Stokes solve with rotated free-slip walls too: it builds its own
linear solver, and takes the mesh's levels through custom transfers, since native
multigrid cannot express the rotation.

## The `preconditioner` knob

Every Stokes / scalar / vector solver exposes a `preconditioner` property:

```python
stokes.preconditioner = "auto"   # default: FMG if the mesh has a hierarchy, else GAMG
stokes.preconditioner = "fmg"    # force geometric multigrid (warns + falls back if no hierarchy)
stokes.preconditioner = "gamg"   # force algebraic multigrid (the historical default)
```

`"mg"` is accepted as an alias for `"fmg"`.

```{note}
`"auto"` is conservative. It only ever *adds* geometric multigrid on top of an
untouched default — it never rewrites a preconditioner you configured yourself. If
you set `pc_type` directly through `solver.petsc_options[...]`, or a solver applies
its own tuned options internally, `"auto"` leaves those settings alone.
```

## What the FMG bundle actually sets

For reference (you should rarely need to set these by hand), selecting geometric
multigrid is equivalent to the following options on the relevant block
(`fieldsplit_velocity_` for Stokes, top-level for scalar/vector):

```python
pc_type                      = "mg"
pc_mg_type                   = "full"        # Full Multigrid (F-cycle)
pc_mg_galerkin               = "both"        # RAP coarse operators (see below)
mg_levels_ksp_type           = "chebyshev"
mg_levels_pc_type            = "sor"
mg_levels_ksp_max_it         = 4
mg_coarse_pc_type            = "redundant"   # direct coarse solve, on every rank
mg_coarse_redundant_pc_type  = "lu"
```

**Why Galerkin coarse operators?** Underworld3 does not install
residual/Jacobian callbacks on the coarse DMs, so the coarse operators must be
formed by Galerkin projection ($R A P$) from the fine operator rather than by
re-discretising on the coarse mesh. `pc_mg_galerkin = both` does this.

## Hierarchy and mesh adaptation

This is the key reason to prefer FMG when you adapt:

- The coordinate-deforming adaptation movers (the MMPDE mover /
  `follow_metric`) **preserve mesh topology**. The refinement
  hierarchy survives them, so geometric multigrid keeps working as the mesh
  deforms — precisely where GAMG struggles with the resulting anisotropy.
- A **true remesh** (a topology change) collapses the hierarchy to a single
  level. In `"auto"` mode the solver detects this and transparently reverts to
  GAMG on the next solve, so nothing breaks — you simply lose the geometric path
  until a hierarchy is available again.

## The coarse level must be small, or the bottom solve stops being free

Multigrid is cheap because each level costs a fraction of the one above it, and
the bottom of the hierarchy is solved **exactly** at negligible cost. The word
doing the work in that sentence is *negligible*. A direct coarse solve
is only free if the coarsest level is genuinely tiny; nothing in the method makes
it so, and nothing warns you when it is not.

### What the default does, and why

The bundle sets a redundant direct solve:

```python
mg_coarse_pc_type                         = "redundant"
mg_coarse_redundant_pc_type               = "lu"
mg_coarse_redundant_pc_factor_shift_type  = "nonzero"
```

`redundant` copies the whole coarse system to **every rank** and factors it
there. For a genuinely small system that is the right trade: communicating
across ranks to solve a few thousand unknowns collectively costs more than
solving the same thing everywhere. It is also np-safe, which a bare `lu` is not
— a serial LU cannot factor a distributed matrix and fails at `np > 1` with
`DIVERGED_LINEAR_SOLVE` after zero iterations. In serial, `redundant` + `lu` is
identical to `lu`.

The shift acts only when the LU meets a pivot below PETSc's zero-pivot
tolerance (2.2e-14 times the sum of the magnitudes of the off-diagonal entries in
that row); it then
refactors with a small shift added to the diagonal. A coarse level whose pivots
stay above that tolerance factors exactly as it would without it: native and
standard custom-P FMG give bitwise-identical answers at the same iterations with
and without it (measured on test_1021's fixtures). A singular level factors instead of failing.
PETSc's manual recommends a nonzero factor shift for a singular system (*Solving
Singular Systems*). The same shift is set on every route, rotated free-slip
included.

This is not an Underworld idiosyncrasy, and it is worth being clear about that
before blaming the choice for a memory problem. **PETSc makes the same choice on
its own.** With nothing set under `mg_coarse_*`, `PCMGSetLevels_MG` selects
`PCREDUNDANT` when the communicator has more than one rank and `PCLU` when it
does not — its own source comment reads "coarse solve is (redundant) LU by
default" (`src/ksp/pc/impls/mg/mg.c`) — and gives it a factor shift of its own,
`MAT_SHIFT_INBLOCKS`. Confirmed by inspection at `np` = 1, 2 and 4 on PETSc 3.25.

Underworld sets it explicitly rather than inheriting it, so a bundle applied
after another cannot pick up a sibling's leftover options (#468) — but the solver
is the one PETSc would have picked anyway. The shift type differs: PETSc's
default shifts in blocks, the bundle uses `NONZERO`, and it sets it at every rank
count (in serial, replacing PETSc's `PCLU` with `redundant` drops PETSc's own
shift). On a coarse level whose pivots stay clear of zero, deleting these keys
and letting PETSc decide would change nothing; the leverage is in the hierarchy,
not the bottom solve.

### The failure mode: replicated memory

Because the factorization is replicated, its memory is paid **per rank**, and
the total scales with the coarse system size *times* the core count. That is
harmless for a small bottom level and fatal for a large one.

Measured on Setonix (issue #644), a production model at `np = 30` under a
900 MB/rank cgroup cap:

| Base mesh | Refinement | Coarsest velocity DOFs | Peak RSS/rank | Linear solve |
|---|---|---|---|---|
| 10 km | 2 | 14,195 | **683 MB** — OOM killed | ~100 s |
| 20 km | 3 | ~1,900 | **416 MB** | 111 s (+11%) |

Both configurations have essentially the same *finest* grid (233k vs 227k
velocity DOFs) and converge identically — the same SNES iteration sequence. The
only real difference is how far down the hierarchy goes. Shrinking the coarsest
level alone removed 261 MB/rank, which matches the gather-plus-fill arithmetic
(~45 MB for the gathered copy, ~232 MB for the factor at a 5.16x fill ratio).

### The fix is the hierarchy, not the coarse solver

The instinct on an OOM is to reach for a different bottom solve. That treats the
symptom. A 14,000-DOF coarsest level means the hierarchy was built from too fine
a base with too few levels — the bottom of the ladder never got small, so the
"solve the coarse problem exactly, for free" premise never held.

Keep the finest resolution you need and add levels underneath it:

```python
# OOM: fine base, few levels -> the bottom is still large
mesh = uw.meshing.UnstructuredSimplexBox(..., cellSize=0.10, refinement=2)

# same finest grid, one more level, a much smaller bottom
mesh = uw.meshing.UnstructuredSimplexBox(..., cellSize=0.20, refinement=3)
```

Each refinement level divides cell size by two, so the level above has 4x the
cells in 2-D and 8x in 3-D — measured exactly, 66 / 264 / 1056 and
184 / 1472 / 11776 on a `refinement=2` box. Doubling the base cell size and
adding one level therefore lands on the same finest grid while making every
coarser level — the bottom one included — about 4x (or 8x) smaller.

"The same finest grid" is approximate, because the base mesh is unstructured and
gmsh does not produce exactly 4x the cells for half the target size. Measured on
a unit box, `cellSize=0.10, refinement=2` gives 3,872 finest cells against
`cellSize=0.20, refinement=3` at 4,224 — 9% more, while the coarsest level drops
to 27% of its former size. The production model in #644 landed the other way:
227k against 233k. Expect a few percent either side, and check rather than
assume.

Check what you actually built rather than assuming; `dm_hierarchy[0]` is the
coarsest level and `[-1]` is the mesh you solve on:

```python
for i, dm in enumerate(mesh.dm_hierarchy):
    cells = uw.mpi.comm.allreduce(dm.getStratumSize("depth", mesh.dim))
    uw.pprint(f"level {i}: {cells} cells")
```

There is no single DOF number that is "small enough", because the quantity that
has to fit is the replicated factor **per rank**, against your per-rank memory
budget — the core count is in the arithmetic, not just the coarse size. The #644
measurement calibrates it: ~14k velocity DOFs cost ~300 MB/rank at a 5.16x LU
fill, so a 900 MB/rank cap is already lost before the rest of the solver is
counted, while ~1.9k DOFs cost little enough to disappear.

As a working rule, keep the coarsest level in the low thousands of DOFs, and
treat five figures as a bug in the hierarchy rather than a tuning question. If
you are near the line, estimate it rather than guessing: the factor grows faster
than the DOF count, and you pay it on every rank at once.

### A null space is fixed on the fine level, not by the coarse solve

Some problems leave a direction free: the pressure constant, or the rigid
rotations a closed circle (one) or a spherical shell (three) leaves under
free slip. That gauge is fixed on the **fine** operator, by the null space
attached there; the rotated route admits a rotation only if it satisfies the
constraint and, once the operator is assembled, the operator to a relative
1e-8. The coarse solve sits inside the preconditioner. A direction it handles
badly costs iterations; the converged answer is set by the fine operator, to
the solver's tolerance.

The Galerkin coarse operator is exactly singular only if the fine operator has
an exact null vector **and** the transfer carries it exactly. On every hierarchy
measured it is near-singular instead: lambda_min/lambda_max is 2.0e-5 to
2.4e-8 on an annulus and 2.8e-4 on a spherical shell. The shifted LU above
solves those levels at the same answer and iteration counts as the dense solve
it replaced, and a level that is singular, such as the fine mesh used as its
own coarse level, factors through the shift (#901). So no route configures its
coarse solve differently, and nothing needs setting for a null space beyond the
null space itself.

```{warning}
On the **rotated** path the coarse solve cannot be changed through
`petsc_options`. That route writes its multigrid bundle under the velocity
sub-PC's own prefix, applies it, and deletes the keys again; anything you set
through `solver.petsc_options[...]` lives under the solver's SNES prefix and
never reaches it. The override below works on the standard path only.
```

### A bottom level too large to gather: GAMG as the coarse solve

Sometimes the coarsest mesh that can be built is too large for every rank to
factor a gathered copy, for instance a geometry that a coarser gmsh base cannot
represent. For that one case, a custom-P hierarchy can solve its coarse level
with GAMG instead:

```python
custom_mg.set_custom_fmg(stokes, coarse_meshes, field_id=0, coarse_solve="gamg")
```

The coarse level then runs FGMRES to a relative tolerance of 1e-2, with GAMG on
the Galerkin coarse operator and a redundant LU at GAMG's own, much smaller,
base. The coarse solve stays distributed. On the rotated saddle route and the
standard Stokes route, GAMG is given the rigid-body modes as its near-null
space: the translations and rotations, carried into the wall frame on the
rotated route. The rotated thin-sheet route and single-field solvers leave GAMG
its own. GAMG is given the verified rotations, where they exist, as an exact
null space.

The answer is unchanged, and so are the outer iterations. The cost is not. It
was measured at np 4 on 600-cell bottom levels: a spherical shell (2900 coarse
rows) and an annulus (2400). The coarse work is 4 times a gathered LU's on the
shell and 1.7 times on the annulus. That comes from GAMG's own 14.6 and 3.9
cycles per coarse solve; its base costs at most 6% of it (#901). (At a coarse
tolerance of 1e-6 the shell takes 38 cycles and 10 times the work.) So it is
never chosen automatically. Ask for it only when the gathered factorisation no longer
fits, and prefer a coarser bottom level wherever the geometry allows one.

### Overriding the coarse solve yourself

On the standard (non-rotated) path, `"auto"` does not overwrite options you set
yourself, so you can keep `preconditioner = "auto"` and change just the bottom
solve:

```python
stokes.preconditioner = "auto"
stokes.petsc_options["fieldsplit_velocity_mg_coarse_redundant_pc_factor_shift_type"] = "none"
```

This restores plain LU. Do not read a clean factorisation without the shift as
proof that the coarse level is nonsingular: plain LU stops at a zero pivot
(`DIVERGED_PC_FAILED`) only when round-off leaves that pivot below PETSc's
zero-pivot tolerance. On the one singular coarse level measured, the fine mesh
used as its own coarse level, it did not stop, and the solve converged 5e-7 from
the shifted answer (test_1111). Any other PETSc coarse solver can be set the
same way, an SVD included, but nothing in Underworld sets one and none is
needed.

```{note}
`PCTELESCOPE` — the usual PETSc answer to "replicating onto every rank is too
many copies", which gathers the coarse system onto a sub-communicator instead —
**is not available here**. It has no DMPlex support, and every Underworld mesh
is a DMPlex, so requesting it aborts the solve with `Support for DMPLEX is
currently not available` (PETSc error 56). For an over-large coarse level the
hierarchy is the lever, and on a custom-P hierarchy `coarse_solve="gamg"`
(above) is the escape hatch.
```

## Benchmark: FMG vs GAMG on a deforming adaptive mesh

The payoff is clearest on an aggressively adapted mesh. The figure below is a
Stokes convection run (annulus, Ra = 10⁷, Δη = 10³, res 32, resolution-ratio
R = 8, mode-1, `np = 5`) whose mesh is continuously deformed by the MMPDE
coordinate mover, adapted every timestep. The geometric hierarchy (3 levels)
survives every step — topology is preserved — and both engines converge cleanly
(`snes` reason 3) throughout. FMG (`PCVEL=gmg MG_TYPE=full`) and GAMG
(`PCVEL=amg`) ran the *identical* adapted-mesh sequence over 50 steps.

```{figure} figures/bench_fmg_vs_gamg_velocity_ksp.svg
:alt: Inner velocity-block KSP iterations and Stokes-solve wall time versus adaptation step, for FMG and GAMG.

**Velocity-block solver scaling under adaptive remeshing.** Inner velocity-block
KSP iterations (top) and Stokes-solve wall time (bottom) versus adaptation step.
Geometric full multigrid (FMG) keeps a mesh-independent ≈ 5 inner iterations as
the cells stretch, where algebraic multigrid (GAMG) runs a volatile ≈ 64–131
(≈ 23×) without cliffing at this anisotropy. The wall-clock gap is only ≈ 1.8×:
each GAMG V-cycle is far cheaper than an FMG F-cycle, and the cold-start Stokes
solve after each adapt (common to both) dominates the time. The outer Schur KSP
converges in one iteration for both — the difference is entirely in the inner
velocity block.
```

The metric that matters is the **inner velocity-block KSP iteration count** — the
outer Schur KSP is one iteration for both engines, so the entire difference lives
in this inner block:

- **FMG** holds a **mesh-independent ≈ 5** iterations (3–6) as the anisotropy
  sharpens — the geometric-MG signature.
- **GAMG** runs a **volatile ≈ 64–131** (median ≈ 114, so ≈ 23×) as the algebraic
  aggregates cope with the stretched cells. It does *not* cliff at R = 8 over
  these 50 steps, but it is unpredictable from step to step.

The wall-clock gap is only **≈ 1.8×**, not 23×: a single GAMG V-cycle is far
cheaper than an FMG F-cycle, and the cold-start Stokes solve after each adapt
(common to both engines) dominates the per-step time. So the value of geometric
FMG here is **predictability and mesh-independence** — properties that widen with
problem size and multigrid depth — rather than a large raw speed-up. The iteration
gap is also where GAMG eventually loses robustness on harder problems (higher
anisotropy, more levels).

The per-step data is in
[`figures/bench_fmg_vs_gamg_velocity_ksp.csv`](figures/bench_fmg_vs_gamg_velocity_ksp.csv);
the reproduction command and full provenance are in the companion note
`figures/bench_fmg_vs_gamg_velocity_ksp.md`.

## When to use which

| Situation | Recommended |
|-----------|-------------|
| Adapted / deformed / anisotropic meshes | **FMG** (build with `refinement`) |
| Uniform mesh, want mesh-independent iteration counts | **FMG** |
| No refinement hierarchy available / quick prototype | GAMG (automatic fallback) |
| Reproducing historical results exactly | `preconditioner = "gamg"` |

## See also

- {doc}`mesh-adaptation` — the movers whose anisotropy FMG handles gracefully
- {doc}`performance` — profiling and scaling
- `docs/developer/design/solver-strategies-catalogue.md` — the solver-strategy
  design notes (developer-facing)
