---
name: plasticity-solvers
description: How to get hard-Min viscoplastic / visco-elastic-plastic (VEP) Stokes solves to CONVERGE in Underworld3 — Newton (solver.consistent_jacobian) warmed by real Picard steps via solve(picard=N) (one is automatic on a cold start), which tangent per model, grid sequencing for the hard cases, and the δ-soft-min substrate (yield_mode / yield_smoother / yield_anchor) as a modelling choice. Reach for THIS first when a Drucker-Prager / yield-stress Stokes solve stalls, diverges (DIVERGED_LINEAR_SOLVE / line-search fail), or grinds through ~20+ nonlinear iterations. Tells you which tangent to use per model, how to confirm you are actually running Newton, and the measured failure modes. For the solver-config trap list and multigrid, see `nonlinear-solver`.
families: [Stokes, ViscoPlasticFlowModel, ViscoElasticPlasticFlowModel, TransverseIsotropicVEPFlowModel]
kind: recipe
---

# plasticity-solvers

The workable recipe for **nonlinear convergence of yielding (viscoplastic / VEP)
Stokes** in Underworld3. Hard-`Min` yield laws have a non-differentiable kink that
breaks naive solvers; this encodes what the yield campaigns measured actually works —
and records what was retired.

**The default call is now just:**

```python
stokes.constitutive_model = cm           # ViscoPlastic / ViscoElasticPlastic / TI-VEP
cm.Parameters.yield_stress = tau_y       # finite -> plasticity active
cm.Parameters.yield_stress_min = tau_r   # residual strength: REQUIRED if tau_y reads a field (-sympy.oo if positive by construction)
stokes.consistent_jacobian = True        # Newton tangent (non-elastic DP; see table)
stokes.solve()                           # cold: ONE Picard step automatically, then Newton
stokes.solve(picard=3)                   # the recipe: a few Picard steps, then Newton
```

---

## The doctrine (measured, 2026-07 campaigns)

Yielding viscoplasticity is `η_eff = Min(η_visc, η_yield)`,
`η_yield = τ_y/(2·ε̇_II)`. The `Min` kink is what makes it hard.

1. **"A few Picard steps, then Newton" is one flag: `solve(picard=N)`.** Under
   `consistent_jacobian=True` it takes exactly N Picard steps — successive substitution,
   a linear Stokes solve with the viscosity frozen at the current state — then Newton.
   A cold start takes ONE automatically; `picard=-1` switches it off. It matters most for
   BOUNDARY-DRIVEN problems: measured on a sheared box, pure Newton from rest stalls on
   step size (`CONVERGED_SNORM_RELATIVE` at ||F|| = 4.5e-5 — reported as "converged"),
   while one or three Picard steps first give true residual convergence in fewer
   iterations. (Mechanism: the Jacobian is compiled in the blended form
   J_p + alpha (J_n - J_p); alpha = 0 is the Picard step, alpha = 1 is Newton, and
   switching needs no recompile.) ⚠️ #791: the former warm-up was an nrichardson
   residual sweep, not a Picard step; measurements quoted for "opening Picard steps"
   before 2026-09-26 were of that sweep and are withdrawn.

2. **Newton-first; spend Picard only to rescue.** When Newton fails
   (`DIVERGED_LINE_SEARCH` / `DIVERGED_LINEAR_SOLVE`) **or stalls admissibly**
   (steps accepted, residual flat — no FAIL reason ever fires), revert to the best
   iterate and buy a Picard block: `solve(picard=N)` (N Picard steps, then Newton), or
   `consistent_jacobian="continuation"` (one solve, α-blend keyed on the residual
   relative to ‖F(u=0)‖, α a `constants[]` atom, no recompile), or `consistent_jacobian=False` for Picard throughout. Rescue on *stagnation*, not only on a
   failure reason — the failure-only trigger measured byte-identical to doing
   nothing at the cliff.

3. **Grid sequencing is the validated warm start for hard problems.** Solve
   coarse (it finds the localisation structure cheaply), transfer the state up
   (the linear-exact local RBF, #430), warm-start the fine solve. Measured on the
   notch: 2–3× deeper residual, more localised, fewer iterations than any cold
   fine strategy. No packaged API yet — hand-roll the cascade with
   `uw.function.evaluate` per level; PETSc's `-snes_grid_sequence` does NOT work
   on UW3 meshes. See `docs/developer/design/multilevel-nonlinear-stokes-strategy.md`.

4. **`solver.has_solution` / tri-state `zero_init_guess`** make warm-started
   campaigns safe: `None` (default) auto-detects; a diverged solve or a remesh
   clears the flag so the next solve cold-starts instead
   of warming off a corrupted iterate.

---

## The retired doctrine — do not resurrect it

An earlier line of work paired the δ-soft-min with a **yield homotopy** and shipped
a model-level enable method for an in-SNES δ-ramp. That API **has been removed from
the source**, and the doctrine it taught rested on a unit-scaling error in the
campaign that motivated it.
Re-measured on the correctly-scaled problem (13 points across two parameter axes):

- the δ-march **never succeeded where a direct hard-Min solve failed**, and where
  both work the direct solve is 4–5× faster with better residuals;
- homotopy rescues **Picard**, not Newton — under the consistent tangent it adds
  nothing;
- ramping δ **inside** a single SNES solve is separately proven dead (diverges
  `DIVERGED_LINEAR_SOLVE` within ~2 iterations even on the proven config).

The ruling that closed the campaign: **regularise the PROBLEM (give the shear band
a physical length scale), not the solver.** Where a hard-Min solve will not
converge, sharpening δ is not the missing lever — a viscous seed, the Picard
rescue, and grid sequencing are.

---

## Which tangent for which model (measured)

`solver.consistent_jacobian` takes `False` | `True` | `"continuation"`; the default is
`True` for every solver class since 2026-10-05, so a model that wants the frozen tangent
must ask for it:

| Model | Use | Why |
|-------|-----|-----|
| `ViscoPlasticFlowModel` (non-elastic) | **`True`** (Newton) | Quadratic near the solution; a cold start takes one Picard step automatically — use `solve(picard=N)` for more. |
| `ViscoElasticPlasticFlowModel` (VEP) | **`False`** (Picard), set explicitly | The consistent yield tangent over the elastic stress-history block makes the Jacobian **indefinite → `DIVERGED_LINEAR_SOLVE`**. Picard is contractive. (The review of PR #794 found `test_1052`'s loading-through-yield converging under the Newton default with the smooth law, nl = 1 per step; the measurement below predates the smooth default.) |
| `TransverseIsotropicVEPFlowModel` (TI-VEP) | **`False`** (Picard) | Same as VEP (elastic). |
| Any, far from the solution | **`"continuation"`** | One solve: α (0 Picard → 1 Newton) set each iteration from F/‖F(u=0)‖ — leaves 0 at 0.1, reaches 1 at 5e-4 — with an `l2` line search (`bt` stops the Picard end). Warm starts enter at the α their residual calls for. Converged the hard notch (η_bg 5e24, also at δ 0.1) and a power law n = 5 where pure Newton fails; 3–9x fewer KSP than cold Newton where both converge. Known stall: the blended iteration oscillates at α ≈ 0.4–0.6 (notch at refinement 2; power law n = 3 with yield). |

> Measured: VEP loading-through-yield — Picard converges (σ locks at τ_y),
> Newton diverges every step (`DIVERGED_LINEAR_SOLVE`).

---

## Confirm you are actually running Newton

A consistent-Newton solve on a smooth-enough problem converges **quadratically** —
the residual roughly squares each iteration and reaches ~1e-12 in 3–6 nonlinear
steps. A **linear** tail (a roughly constant reduction factor over ~15–25 steps)
means you are on the Picard tangent — check `solver.consistent_jacobian is True`
and that the viscosity is a function of the unknowns, not a constant. (On genuinely
hard localising problems the quadratic phase may never be reached — that is the
problem, not the tangent; see the doctrine above.)

Direct symbolic check that the Newton term is present (`dF1/dL` differs between the
frozen and unwrapped flux by exactly the `∂η/∂(grad v)` term):

```python
import sympy
import underworld3 as uw
from underworld3.function.expressions import unwrap_expression
F1 = sympy.Array(stokes.F1.sym)
L  = sympy.Array(stokes.Unknowns.L)
G_picard = uw.function.derive_by_array_wrt_field(F1, L)
F1_unwrapped = sympy.Array(
    [unwrap_expression(e, mode="symbolic_keep_constants") for e in F1], F1.shape)
G_newton = uw.function.derive_by_array_wrt_field(F1_unwrapped, L)
# a nonzero difference == the Newton form is present
```

The solver forms the same tangent without expanding the flux: each named quantity is a
node whose partial derivatives the chain rule composes (#823), so its compiled kernel
computes each quantity once. Its blocks (`stokes._uu_G3`, ...) hold those nodes;
`unwrap_expression` expands them.

## Rule the JIT out

If a solve misbehaves in a way the physics does not explain, solve it again with the
JIT's other route: `stokes.jit_route = "expanded"` compiles the solver the way it was
compiled before #823 (every named quantity expanded into one expression), keeps the
solver's state, and rebuilds its kernels at the next solve. The two routes agree to
round-off. If the behaviour follows the route, report it as a JIT defect; if it
appears on both, the model is the place to look. `stokes.jit_route = None` returns to
the default.

Differentiate with respect to fields the way the solvers do, with
`uw.function.derive_by_array_wrt_field` (or `uw.function.diff_wrt_field` for one
entry), never plain `sympy.diff` or `sympy.derive_by_array`, in this check and in a
hand-written tangent or `flux_jacobian`. Field values and gradients are declared
real, so a yield floor at softness 0 contains `Abs`, and SymPy differentiates with
respect to a field through a stand-in with no assumptions: it leaves
`Derivative(u, u)` unevaluated in the `Abs` term, which cannot be compiled (#823).

---

## δ smoothing — a modelling choice, not a convergence strategy (#475 substrate)

If you want a *rounded* yield law at all (as physics or as a formulation choice),
the substrate is three model properties; δ is a `constants[]` atom, so changing it
never recompiles:

- **`yield_mode`**: `"softmin"`, the δ-parameterised family below (DEFAULT since
  2026-10-05: `sqrt` smoother, `"onset"` anchor, δ = 0.1 — the viscous branch exact
  as f → 0 and the plastic limit exact, short of yield a stress deficit of about
  δ² f / (4(1 − f)) for δ ≪ 1 − f, paid again at every step with elasticity, the yield point
  itself 4.5 % under-stressed, the yielded
  tangent ≥ −1e-4 of the viscous one); `"min"` (exact hard `Min`, an explicit choice,
  the default until 2026-10-05); `"harmonic"` (a **distinct physical model**, a
  parallel blend — not an approximation to `Min`).
- **`yield_smoother`**: `"sqrt"` or `"powermean"`. **δ is NOT the same parameter
  in the two families**: the power mean's sharpness is `s = 1/(δ + 0.001)`, so
  δ ≤ 1 and δ = 1 IS the harmonic mean; the sqrt family's δ is a percentage stress
  deviation, generous entry O(10), and δ = 0 is exactly `Min`. The power mean at
  δ = 0 lands within 0.07 % of `Min` — an order of magnitude inside a 1e-8 solver
  tolerance.
- **`yield_anchor`**: which point is pinned to the exact law — the SIDE of `Min`
  belongs to the anchor, not the family. `"onset"` (default) is exact on the
  unyielded branch only as f → 0 (short of yield it sits below `Min` by about
  δ² f / (4(1 − f)) of the stress), and sits further BELOW `Min` at and above yield — a *weaker* problem than
  the sharp one, by 4.5 % at the yield point at δ = 0.1 and by a third at δ = 64.
  `"yield"` pins τ/τ_y = 1 exactly and sits on-or-above `Min` everywhere; the cost is
  stiffer unyielded material EVERYWHERE below yield, not just near it (×1/(1 − δ/2)
  for sqrt — 5 % at δ = 0.1; ×2^δ for powermean), and for sqrt a stress that falls back
  to τ_y from 1.033 τ_y above yield, i.e. a NEGATIVE yielded tangent (−0.029 of the
  viscous slope at δ = 0.1). A δ-march entry, not a single-solve law; it was refused
  as the default in review (PR #794).

### With elasticity, the rounding is paid at every step (#1432)

The `"onset"` anchor keeps the viscous branch exact only in the limit: short of
yield the sqrt law sits below `Min` by about $\delta^2 f / (4(1 - f))$ of the
stress for $\delta \ll 1 - f$, where $f$ is the trial stress over the yield stress (1 % at $f = 0.8$ and
δ = 0.1). A viscous model gives that up once, as a change of law. A visco-elastic
model gives it up again at every step, because its stress history stores the
lowered stress and the next step starts from it, so the loss grows with the
number of steps, not with time. A yielding fault slips a little extra at every
step for the same reason: as the time step halves, the slip moves by 2.2 % and
then 3.4 % with softmin, where with `"min"` the change shrinks (0.74 %, then
0.51 %). Measured on a box strained toward 0.8 of yield in one step and then held
(VEP and TI-VEP alike); the loss is relative to the stress after loading, 0.793
with softmin at δ = 0.1:

| law | stress lost, 4 steps | 8 steps | 16 steps |
|---|---|---|---|
| softmin, δ = 0.1 (default) | 3.3 % | 6.1 % | 10.8 % |
| softmin, δ = 0.01 | 0.04 % | 0.08 % | 0.16 % |
| `"min"` | 0 | 0 | 0 |

An elastic yielding model on softmin with δ > 0 is told so at the first step it
runs with that law (a model put on a solver is told when it arrives; a
multi-material model is told when any constituent qualifies). With the `"yield"`
anchor the law sits above `Min` below yield instead, and the held stress rises to
the yield stress (0.832 after loading, 0.99997 after 16 held steps at δ = 0.1);
the notice names the anchor and does not quote the loss above. `yield_mode =
"harmonic"` is a different law, not an approximation, and is not told, but it too
pays its difference from `Min` at every step: the same held box loses 64 % of its
stress in 4 steps. The options:

- `yield_mode = "min"` is exact, at about the same Newton cost as softmin on the
  fault, band and held-box fixtures. It fails from a warm start where the whole
  domain yields together at the guess. After a held traction changes, the second
  step under it starts from the first step's velocity, which carries at least
  twice the stress the step needs (three times after a symmetric reversal); where
  every point is then past yield, nothing stiffer is left to carry the load and
  the solve fails. A uniform box (yield stress 0.3, a traction on three sides, a
  fixed base, viscosity 1e4, dt 0.05) failed on that step at 0.83 and at 0.95 of
  yield, as did the box in #1432. A weak band across the box, or a yielding region
  inside stronger material, converged warm in every case measured, in 2-D and in
  3-D. Where the whole domain can yield at once, solve the first two steps after
  each change of a held traction from zero (`zero_init_guess=True`, which adds one
  Picard step). Through a load, unload, reverse and reload cycle of the uniform
  box, every step then converged in one nonlinear iteration. These measurements
  are of Stokes under traction loading; loading by a wall velocity, and a load
  that changes at every step, were not measured.

  A step that fails this way is slow. On the uniform box the first failed step
  took 814 s, and two later steps, started from a history two steps stale, took
  more than 5 h each, all under the standard solve path's default linear-solve
  cap (PETSc's 10,000 outer iterations). `solver.petsc_options["ksp_max_it"] = 30`
  cut the first failed step to 61 s. Every converged step measured took one outer
  Krylov iteration per Newton step (869 steps in 2-D serially, and the 3-D runs at
  np 4). That count reflects the adaptive (Eisenstat-Walker) linear tolerance the
  Stokes solver uses, not an easy linear solve: with it switched off
  (`petsc_options["snes_ksp_ew"] = "false"`; `ksponly` keeps it on), the counts
  rise and the cap must rise with them. On your own problem,
  `solve_report.ksp_its / solve_report.nl_its` gives the mean outer count per
  Newton step (`ksp_its` is the total over the solve); set the cap well above
  it. The `nonlinear-solver` guide's general advice
  is a cap of about 80; 30 is the value measured here. A rotated free-slip solve
  builds its own linear solver with a fixed cap of 300 and does not read
  `ksp_max_it`.
- A smaller δ loses less, roughly as δ² (δ = 0.01 lost 68 to 83 times less than
  0.1 over 16 to 4 steps in the table), and keeps a smooth tangent.
- A δ march inside each step (0.1, 0.01, then 0, the history kept until the last
  solve) gives the `"min"` answer and never failed, at 4.7–7.2 times the Newton
  cost of `"min"` on a yielding fault and about 36 times on the traction box
  (some 440 Newton iterations against 12 from zero). `stokes.solve(homotopy=True)`
  refuses a model with a stress history, so it is not packaged.

**If you march δ toward the sharp law, the only sound discipline is multi-solve:**
hold δ constant for a full solve to tolerance, warm-start the next smaller δ,
sharpen only between converged solves. Never ramp δ inside one SNES solve. The
packaged march is `stokes.solve(homotopy=True)` /
`underworld3.systems.yield_continuation` — usable, with two open caveats (#473):
its documented cold-start guarantee does NOT hold on a multi-material
(`Piecewise`) yield stress, so give it a viscous pre-solve anyway; and its
adaptive step control is effectively one-shot (one early decision pins the step
for the whole march). Do not expect it to cross a cliff the direct solve cannot —
measured, it never has.

---

## Declared regularisation: `plastic_rate_strengthening`

A yielded cell's consistent tangent has no modulus along its own strain-rate direction
(perfect plasticity), so a yielded layer is a near-null mechanism mode of the velocity
block (Spiegelman notch: Rayleigh quotient 1.8e-7). The model can state a
regularisation for it:

```python
cm.Parameters.plastic_rate_strengthening = 1.0e19      # eta_reg, units of viscosity
```

The law becomes `eta_pl -> tau_y / (2 edot_II) + m * eta_reg` on ViscoPlastic, VEP and
TI-VEP. It floors the plastic viscosity AND adds `2 m eta_reg` to the tangent along the
flow in every yielded cell. Its scale is the model's: there is no universal
dimensionless value (a 1 % overstress on the notch is 20 x sigma_y in a convective lid),
which is why the default is 0 (no term) and a pressure-dependent yield stress under the
consistent tangent without it warns. `m` (`rate_strengthening_scale`, default 1) is a
`constants[]` multiplier, so changing it is a repack, not a recompile.

`stokes.solve(homotopy="rate_strengthening")` ladders `m` from the viscous limit down to
exactly 1 (ViscoPlastic only — the elastic models would advance their stress history on
every rung): one solve at an entry multiplier `1e3 x max(eta_ve / eta_reg)` at which
nothing yields, then the largest `m` at which a cell still yields there, read from the
fields, then rungs down to `m = 1`, each warm-started, failed rungs retried from the last
converged one. A ladder that stops above 1 leaves the model at `m = 1`, the fields at
the last converged rung, and warns. The summary carries `scale0`, `rungs`,
`reached_one`, `converged`. Measured on the notch: the equivalent ladder keeps the
velocity block healthy on every rung and reaches a converged state no single solve
could.

## A length scale: `plastic_regularisation = Micromorphic(...)`

Rate strengthening bounds the tangent but gives a band no width of its own: the band
narrows with the mesh. The micromorphic regularisation gives the yield law a length
scale:

```python
cm.Parameters.yield_stress_min = uw.quantity(1, "MPa")      # residual strength, > 0
cm.Parameters.plastic_regularisation = uw.constitutive_models.Micromorphic(
    length=uw.quantity(1, "km"))                   # modulus default 0.1 x a constant shear_viscosity_0
```

The model owns a field chi, the strain-rate invariant smoothed over `length`, and the
solver solves it with the flow: `H (chi - m edot) - div(H l^2 grad chi) = 0`, with the
yield stress shifted by `m H (edot - chi)` before its floor. Modes longer than `l` see
no extra stiffness; a collapsing band (shorter than `l`) sees about `H`. On ViscoPlastic,
VEP (the effective strain rate, elastic history included) and TI-VEP (the in-plane shear
rate on the weak plane). In a `MultiMaterialConstitutiveModel` each material's chi
source is masked by its own indicator; `mask=` overrides.

The default modulus is 0.1 x `shear_viscosity_0` and needs that viscosity to be a
constant. With a viscosity that reads a field, the coordinates or the model time,
state the modulus,
a constant: `Micromorphic(length=..., modulus=uw.quantity(1e22, "Pa*s"))`.

The shift can lower the yield stress, so a floor that is not positive is refused, as
for a yield stress that reads a field (#759): state the residual strength, or set
`yield_stress_min = -sympy.oo` if the yield stress is known to stay positive.

What comes with it, without being asked for:
- chi is a coupled field (`add_coupled_field`), registered at the first solve and
  kept in step with the regularisation at every solve (replace it or set it to
  `None` and the field follows).
- Newton only, with the automatic cold Picard warm-up; `consistent_jacobian = False`
  is refused for the regularisation.
- The default fieldsplit groups velocity and chi in split 0 under the velocity
  multigrid; native nested FMG and custom non-nested FMG (`set_custom_fmg`) both
  build the multi-field transfer.
- Rotated free-slip and fault contact carry chi, with the automatic warm-up; a
  rigid-rotation null mode is completed on every coupled field from the operator
  (zero for chi).
- The adjoint (`adjoint_solve`) transposes the whole coupled operator, through the
  assembled matrix. Under rotated free-slip the adjoint with coupled fields is refused
  until a finite-difference test covers it.

The setting the shear-band campaign uses (`uw3-campaigns/notch_length_scale`): `H =
0.1 eta_bg`, `l` physical (1 km on the 30 km Spiegelman notch), capped Eisenstat-Walker
(`snes_ksp_ew` with rtol0 = rtolmax = 1e-2). Design record:
`docs/developer/design/micromorphic-plasticity.md`.

## Floors

- With `plastic_rate_strengthening` stated, the viscosity floor is redundant on the
  plastic branch wherever `m * eta_reg >= shear_viscosity_min`; the floor remains a
  safeguard for the creep branch. `yield_stress_min` (the POSITIVE residual strength in
  tension) is a statement of the yield law and stays.
- **`yield_stress_min` must be stated when the yield stress reads a field** (a
  Drucker-Prager `C + sin(phi) p`, a cohesion weakening with damage). At the zero
  default a yield stress cut off in tension gives `eta_pl = 0`, a singular operator
  (`DIVERGED_LINEAR_SOLVE`, #759); the model refuses it. State the residual strength
  in stress units, or `-sympy.oo` for a yield stress positive by construction.

- **`shear_viscosity_min`** (default `-oo` = off) is applied through
  `uw.maths.smooth_max`, but the default rounding scale is zero under
  `yield_mode="min"` and `δ·|floor|` under the smooth modes — so it **vanishes as
  δ → 0**, leaving an exact `Max` corner that kills the consistent tangent
  (`nl=0, DIVERGED_LINEAR_SOLVE`). Set **`viscosity_min_rounding`** (a few per
  cent of the floor) and the cutoff is differentiable at any δ, including 0.
- A viscosity floor bounds the viscosity contrast and therefore how localised the
  solution can be — relaxing it toward zero is a solution-SELECTION continuation,
  independent of δ. Use it deliberately.
- **Do not add a strain-rate floor for the cold start.** At `ε̇=0`, `η_pl=+inf`
  is carried correctly to the viscous branch by `Min` and by both smooth families;
  only a hand-rolled product-over-sum harmonic blend breaks (`inf/inf`) — write it
  as `η_ve/(1+f)`.

---

## Failure modes → fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `DIVERGED_LINEAR_SOLVE`, 0 iters, VEP | consistent Newton over the elastic block → indefinite | Picard (`consistent_jacobian=False`) |
| `DIVERGED_LINEAR_SOLVE` at nl=0 with a viscosity floor set | δ→0 leaves the floor's `Max` corner exact | set `viscosity_min_rounding` |
| `ValueError: the yield stress depends on a field ... residual strength` | a field-dependent yield stress with the zero default floor (#759) | set `yield_stress_min` to the residual strength, or `-sympy.oo` if the yield stress cannot reach zero |
| Newton stalls with no divergence reason | admissible uselessness — steps accepted, residual flat | revert to best iterate, Picard block (`solve(picard=N)` or `"continuation"`); consider grid sequencing |
| Converges but σ sits **below** τ_y | a fixed δ>0 soft-min under the default `"onset"` anchor is a WEAKER law (4.5 % at the yield point at δ = 0.1) | that is the modelling choice you made — a smaller δ, or `yield_mode="min"` for the exact surface (`yield_anchor="yield"` reaches τ_y but stiffens every unyielded cell and softens above yield) |
| Linear (~20-iter) convergence | Picard tangent when you wanted Newton | `consistent_jacobian=True` on a non-elastic model (see "Confirm" above) |

---

## Gotchas

- **`./uw build` → `amr-dev` env.** Verify `uw.__file__` is the worktree site-packages.
- **Run VEP tests UNFORKED** — `pytest --forked` SIGABRTs here (fork of multithreaded PETSc).
- `harmonic` yield mode is a **distinct physical model**, not an approximation to Min.
- If you project η, use a **low-order** field (P0/P1) — higher order overshoots and η
  is not guaranteed positive.

---

## Reference

- Yield law: `ViscousFlowModel._combine_yield`, `yield_anchor`, `yield_smoother`,
  `viscosity_min_rounding` in `constitutive_models.py`.
- Tangent: `solver.consistent_jacobian` / `_jacobian_source` in
  `petsc_generic_snes_solvers.pyx`; design
  `docs/developer/design/jacobian-consistent-tangent.md`.
- Warm start / continuation: `docs/developer/design/nonlinear-solver-homotopy-warmstart.md`;
  grid sequencing: `docs/developer/design/multilevel-nonlinear-stokes-strategy.md`.
- Tests: `test_0201_solver_has_solution_warmstart.py`, `test_1055_yield_smoother.py`,
  `test_1057_yield_homotopy_solve.py`, `test_1059_yield_anchor.py`.
- Solver-config traps, smoother, FMG/multigrid: the `nonlinear-solver` skill.

<sub>Footnote: before this work UW3 differentiated the flux with the viscosity still
wrapped, so `∂η/∂(grad v)` was dropped and viscoplastic solves silently ran the Picard
tangent — the origin of the "~20 iterations is intrinsic" folklore.</sub>

## SNESFAS — do not reach for it

Nonlinear multigrid (SNESFAS) looks tempting for hard viscoplastic solves but is
**not a viable option** at present (maintainer ruling 2026-07-17): there are no
good preconditioners for the nonlinear hierarchy, and it abandons the robust
linear-solver path (consistent tangent / continuation + fieldsplit + MG) that
this skill is built around. It stays options-only for experiments; treat it as a
future investigation. See `docs/developer/design/solver-strategies-catalogue.md`
and `MULTIGRID_MINIMAL_CONTROL_2026-07.md` (ruling 6).
