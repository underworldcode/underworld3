# Elastic displacement solver: design

**Status**: Proposed (2026-12-09). Revised 2026-12-10: every claim checked against the code,
with probes where a claim could be measured; then restructured after the maintainer's
decisions of 2026-12-10, all recorded in section 10. For maintainer approval. No solver code
until approved. Branch `feature/elastic-displacement-solver`.

## Goal

A displacement-formulation solid-mechanics solver for earthquake-cycle and rupture work:
quasi-static elasticity first, then Maxwell / power-law viscoelasticity and elastoplasticity,
then faults with prescribed and spontaneous slip, then inertia for dynamic rupture with
wave propagation (stress transfer and dynamic triggering, not seismic forward modelling).

The community yardstick is the set of capabilities, benchmarks and outputs PyLith users
expect. No PyLith code is used or transcribed: residuals and tangents come from the
symbolic route underworld3 already has, and faults use the existing split-node method, not
cohesive cells with Lagrange multipliers.

## 1. Formulation: total displacement, with or without a pressure unknown

The unknown is the **total displacement** $\mathbf u$, and every step solves total
equilibrium implicitly. The volumetric stress is carried in one of two ways, from the same
constitutive laws. In the **mixed (saddle-point) form** the pressure $p$ is a second unknown:

$$
\nabla\cdot\boldsymbol\tau - \nabla p = -\mathbf f, \qquad
\nabla\cdot\mathbf u - \operatorname{tr}\boldsymbol\varepsilon^{\rm in} + \frac{p}{K} = 0,
\qquad
\boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau .
$$

This is the Stokes problem with displacement in place of velocity, a shear modulus in place
of a viscosity, and a compressibility term in the constraint row. $\boldsymbol\tau$ is the
deviatoric stress the constitutive law returns. $\boldsymbol\varepsilon^{\rm in}$ is the
inelastic strain; it is traceless unless a plastic law dilates, so for every law in this
plan the constraint is $\nabla\cdot\mathbf u + p/K = 0$. $\boldsymbol\sigma_0$ is an initial
stress, a constant or a field. Every rupture benchmark is posed as a prestress plus a
perturbation (TPV3: 70 MPa shear on 120 MPa normal), and a cycle model loads from a
background state.

In the **displacement form** the pressure is eliminated,
$p = -K(\nabla\cdot\mathbf u - \operatorname{tr}\boldsymbol\varepsilon^{\rm in})$. The problem
is then a vector Poisson problem with flux
$\boldsymbol\sigma_0 + K(\nabla\cdot\mathbf u - \operatorname{tr}\boldsymbol\varepsilon^{\rm in})\mathbf I
+ \boldsymbol\tau$.

**Gravity without mesh motion.** On a fixed mesh, a displaced free surface or density
interface still has to feel gravity. In small strain that is a linearised restoring traction
on the surface and on each density interface,
$\mathbf t = -\Delta\rho\,g\,(\mathbf u\cdot\hat{\mathbf n})\,\hat{\mathbf n}$, together with the
lithostatic reference state in $\boldsymbol\sigma_0$. Postseismic relaxation under gravity
needs it: without it, the relaxed state has no isostatic support. It enters as a natural
condition through `add_gravity_restoring_bc(conds, boundary)`, with $\Delta\rho\,g$ as `conds`
(built 2026-12-15; $\Delta\rho$ is the density below the boundary less that above, in the
direction of gravity, and the traction does not depend on the orientation of the normal).

**A purely elastic problem is one direct solve**, $\boldsymbol\tau =
2\mu\operatorname{dev}\boldsymbol\varepsilon(\mathbf u)$, with no time step and no history.
Relaxation and plasticity are added afterwards as an update at the integration points
(section 2). The global unknown stays the total displacement, as in standard
computational solid mechanics.

**Which form where.** The displacement form is the cheaper one: one field and no Schur
complement. It is right for elasticity at crustal Poisson ratios, and it is the form the
explicit dynamic stage steps (section 5). The mixed form is needed once a material relaxes
or yields. The first draft dismissed it because crustal rock has $\nu \approx 0.25$, but that
is the elastic $\nu$, and the argument fails exactly where this solver is headed:

- Over a step much longer than the Maxwell time, a relaxing material's deviatoric stiffness
  is about $\mu\,\tau_M/\Delta t$, far below $K$. The effective Poisson ratio tends to
  $\tfrac12$, so a displacement-only P1 element locks and P2 becomes ill-conditioned.
  Postseismic and interseismic steps are in this regime.
- Plastic flow without dilatancy is isochoric. Displacement-only low-order elements lock at
  limit loads (Nagtegaal, Parks and Rice, 1974); the strip-footing benchmark of stage 4
  tests exactly this.

The Stokes saddle point is underworld3's most tuned solve: Taylor–Hood elements, the Schur
complement split, multigrid on the displacement block, rotated free-slip and the split-node
fault path. It works for a compressible problem. The constraint row is a settable property
(`constraints`), so the compressible constraint needs no change to the generic solver.

The augmented-Lagrangian penalty $\lambda$ needs one reinterpretation. With a penalty, the
flux carries the mechanical pressure $P = p - \lambda\mu\,\nabla\cdot\mathbf u$ (the Stokes
`stress` already forms it), and the constraint must be written in $P$. As built, the row is
written in units of stress, $K(\nabla\cdot\mathbf u - \operatorname{tr}\boldsymbol\varepsilon^{\rm in})
+ P = 0$, so its residual counts like the momentum residual (written in strain,
$\nabla\cdot\mathbf u + P/K = 0$, its residual was $K$ times too small to count, and a nearly
incompressible column stopped 5 % off its closed form at the default tolerance). Eliminating
$p$ then gives the same continuous problem for any $\lambda$. Discretely the penalty moves the solution between the two forms: at zero
the pressure term is $-K\,\Pi\nabla\cdot\mathbf u$, projected onto the pressure space (the
mixed form), and at $\lambda = K/\mu$ the multiplier is identically zero and the solution is
the displacement form's, exactly (measured: the same displacement as `Elasticity` on the
same mesh, to the solver tolerance; between the two, a relative difference of 1.7e-4 on
Lamé's cylinder at $h = 0.1$, the size of the discretisation error). With the penalty at
zero (the mixed form's default), $P = p$. Above $K/\mu$ the row's coefficient of
$\operatorname{tr}\boldsymbol\varepsilon$ changes sign, so such a penalty, or a negative one,
is refused, checked against the moduli at every solve. Whether a penalty improves the
compressible solve is for measurement, not assumption.

**Plane strain.** Use the 3-D bulk modulus $K = \lambda + \tfrac23\mu$ and the 3-D deviator.
Then $\nabla\cdot\mathbf u = \operatorname{tr}\boldsymbol\varepsilon$ (since
$\varepsilon_{zz} = 0$), and $p$ is the true mean stress. The in-plane deviatoric strain
$\operatorname{dev}_3\boldsymbol\varepsilon$ subtracts $\tfrac13\operatorname{tr}$ and is not
traceless in 2-D. The out-of-plane components of the 3-D deviators are minus the trace of
their in-plane blocks: $e_{zz} = -\operatorname{tr}\mathbf e_{\rm in}$, and the same holds
for $\tau_{zz}$ and $\varepsilon^{\rm in}_{zz}$. So the 2×2 stored state carries them, and
the yield invariant
$\tau_{II} = \sqrt{\tfrac12(\tau_{ij}\tau_{ij} + (\operatorname{tr}\boldsymbol\tau)^2)}$
includes $\tau_{zz}$. The thin sheet already uses this algebra for plane stress. The first
draft's split ($\tfrac12\operatorname{tr}$, bulk modulus $\lambda+\mu$) was exact for linear
elasticity only: under Maxwell relaxation it holds the in-plane mean stress 20 % too high at
$\nu = \tfrac14$.

## 2. Constitutive laws: a family of their own

Two maintainer decisions of 2026-12-10 shape this section:

> "I was expecting us to solve an elastic / displacement formulation as an implicit stokes
> solve and then think about adding viscous relaxation or plasticity."

> "Our constitutive models are really just templates that name things for the user in the
> way they expect. EVP and VEP are different user contexts. I feel that the user should
> better interact with a law that holds clear documentation and introspection."

So the displacement solver has its own laws, in their own namespace,
`uw.constitutive_models.solid` (decision 9). The elasticity solvers accept only this family,
and the flow solvers refuse it. The laws are written the way a solid mechanician writes
them: in total form, with the inelastic strain as stored state,

$$
\boldsymbol\tau = 2\mu\left(\operatorname{dev}\boldsymbol\varepsilon(\mathbf u)
- \boldsymbol\varepsilon^{\rm in}\right).
$$

Each step updates $\boldsymbol\varepsilon^{\rm in}$ at the integration points (backward Euler,
a return map). Where the update has a closed form, the JIT differentiates it, and that
derivative *is* the consistent algorithmic tangent: no hand-derived tangent.

| Stage | Law | Stored state | Update in a step |
|---|---|---|---|
| 1 | `LinearElastic` ($\mu$, $K$; or $E$, $\nu$) | none | none |
| 3 | `MaxwellViscoelastic` ($\eta$), built, order 1 or 2 | viscous strain $\boldsymbol\varepsilon^v$ (and the previous level for BDF2) | closed form: $\boldsymbol\tau = 2\mu(\mathbf e - \boldsymbol\varepsilon^{v*})/(1 + \beta\Delta t/\tau_M)$, with $\boldsymbol\varepsilon^{v*} = \boldsymbol\varepsilon^v_n$, $\beta = 1$ for backward Euler and $\boldsymbol\varepsilon^{v*} = \alpha_1\boldsymbol\varepsilon^v_n - \alpha_2\boldsymbol\varepsilon^v_{n-1}$, $\beta = (1+\omega)/(1+2\omega)$ for variable-step BDF2 |
| 3 | power-law creep ($\eta_0$ at $\tau_0$, $n$), built | $\boldsymbol\varepsilon^v$ | the radial return $r + g\,r^n = 1$, $g = \beta\Delta t\,\mu/\eta_0\,(T/\tau_0)^{n-1}$, per point by the pointwise implicit-solve primitive (decision 6): `PowerLawRatio`, a Newton loop in the kernel (a GNU statement expression, no change to the JIT) with the implicit function theorem's derivative. The unrolled fallback was measured and set aside: its derivative is 1.5 million operations at the five iterations it needs; the first solve did not finish in ten minutes at five iterations, nor in 25 at three |
| 4 | `ElastoPlastic`: J2 / Drucker–Prager ($C$, $\phi$, hardening $H$), built | plastic strain $\boldsymbol\varepsilon^p$, accumulated $\bar\varepsilon^p$ | closed-form radial return, $\Delta\bar\varepsilon^p = (T - \tau_y)/(2\mu + H)$, $\boldsymbol\tau = (1 - 2\mu\Delta\bar\varepsilon^p/T)\,\boldsymbol\tau^{\rm tr}$ ($\min(1, \tau_y/T)\,\boldsymbol\tau^{\rm tr}$ for perfect plasticity), with $\tau_y = \max(C\cos\phi + P\sin\phi, 0) + H\bar\varepsilon^p_n$ reading the pressure unknown (the mixed form) or $-K\operatorname{tr}\boldsymbol\varepsilon$; deviatoric flow, no dilatancy. Not yet with an initial stress |
| 3–4 | Maxwell with a yield cap | $\boldsymbol\varepsilon^v$, $\boldsymbol\varepsilon^p$ | closed form: both returns are radial in deviatoric space |

**The documentation and introspection contract.** Each law:

- states its equations in its docstring: the continuous law, the discrete update, and the
  tangent;
- names its parameters as a solid mechanician expects (`shear_modulus`, `bulk_modulus`,
  `cohesion`, `friction_angle`, `hardening_modulus`), with units;
- declares its state variables by name, shape and evolution equation, and the solver
  allocates them from that declaration;
- shows all of this through the same `view()` introspection the other models have.

**What is shared with the viscous-elastic-plastic (VEP) models, and what is not.** Shared:
the infrastructure. That means the parameter containers, the expression atoms that carry
values to the kernels as constants, units, `view()`, and the smoothing helpers in
`uw.maths` (a smoothed `min` for the yield cap). Not shared: the laws themselves.

The first draft fed the VEP models a strain rate built from the displacement,
$(\varepsilon(\mathbf u) - \varepsilon(\mathbf u_n))/\Delta t$. That route works
algebraically. For constant moduli and backward Euler, storing the stress and storing the
inelastic strain are the same discretisation ($\boldsymbol\tau_n = 2\mu(\mathbf e_n -
\boldsymbol\varepsilon^{\rm in}_n)$), and the VEP yield construction reduces to the radial
return above. It was set aside for the user's sake: a law written in strain, named in a solid
mechanician's terms, reads better than a viscous template fed a displacement difference over
a time step that cancels. The check of that route also found two things outside this solver,
reported separately: the exponential integrator loses the elastic increment when
$\mu\Delta t/\eta < 10^{-12}$, and the transversely isotropic models read `Unknowns.u`
directly rather than through `Unknowns.E`.

## 3. State at the integration points

The inelastic strain lives where the weak form reads it, in `IntegrationPointVariable`s on
the mesh rule: one value per quadrature point, read by the kernels with no interpolation.
The update must evaluate the law at those points with each element's own gradient. Every
existing route projects instead:

- `uw.function.evaluate` resolves any derivative by an L2 projection onto a continuous
  field. Measured: on a P2 field at $h = 1/8$, `evaluate` of $\partial u_x/\partial x$ at the
  integration points differs from the element's own gradient there by $2.3\times10^{-2}$,
  against a gradient of size 3.0 (0.75 %).
- The stress-history managers commit through Galerkin projections onto nodal fields. They
  are built around transport, which for this solver would be along the displacement, as if
  it were a velocity.
- `uw.systems.Projection` with an integration-point target would be exact, because the delta
  element's mass matrix is diagonal. Measured: it does not build that element, and the solve
  ends with a shape error in the generic `SNES_Scalar.solve`, which this work does not touch.

So stage 1 builds a small **integration-point state store**: the laws' declared state as
integration-point variables, and an update that evaluates the law's expression at the rule's
points from each cell's own field values and gradients. The first plan assembled the
delta-element residual once and divided it by its diagonal mass $w_q\lvert J\rvert$. As built,
the update evaluates each field on every cell at the rule's reference points with PETSc's
`DMFieldEvaluateFE` (the cell's own basis there), maps the gradients to physical coordinates
with each point's own inverse Jacobian (`DMPlexComputeCellGeometryFEM` on the same rule),
substitutes them into the expression, and writes the result. That is the value the
diagonal-mass division would give, with no assembly. There is no point location, no solve, no
projection and no transport, so the update is exact to round-off, nothing reads across a
fault's slit, and no rank waits on another. Every new value is evaluated before any is
written, so an update reads the start-of-step state.

A first build located each integration point again (`DMFieldEvaluate`). PETSc's locator treats
a cell's faces as planes, so on hexahedra with non-planar faces it put points in a neighbouring
cell (11 of 8000 on a box whose interior vertices were moved by 0.01) or failed to locate them
(the cubed sphere), and a failure on one rank left the others waiting. The cell-wise
evaluation removed all three; `tests/test_1404` keeps both meshes.

Measured (2026-12-11), against an independent oracle: a per-cell polynomial fit of exactly
interpolated values, differentiated. On a P2 field whose gradient jumps between cells, the
update agrees with it to 4e-14 on triangles, tetrahedra and quadrilaterals; the projected
gradient misses by 1.0e-2, 1.8e-1 and 8.6e-3, and a store that projects fails the test on all
three. The state checkpoints with the native writer (`write_timestep(..., petsc_reload=True,
create_xdmf=False)`; XDMF output refuses integration-point fields) and reloads exactly on the
mesh read back from its file, also across rank counts (written at 1 and 2 ranks, read at 1,
3 and 4). The store's reader refuses a file written with another quadrature degree, whose
values would land on other points (0.19 off).

**Acceptance test, written first and able to fail** (`tests/test_1404`, the first part). On a
spatially varying field, the stored state at every integration point must equal the law's
update evaluated there independently, from the element-exact gradient, to round-off. A
uniform field cannot fail this test, since every store reproduces it. Then (stage 3, with the
first law that has state), on a uniform field, Maxwell relaxation under fixed strain must
follow the backward-Euler recurrence
$\boldsymbol\tau_n = \boldsymbol\tau_0/(1 + \Delta t/\tau_M)^n$ exactly. The law's
declaration of its state, and the solver's call to the update at the end of a step, come with
that law.

## 4. Class layout

A new module `systems/elasticity.py` with two solver classes, one per form of section 1,
mirroring the `SNES_Vector` / `SNES_Stokes` pair. Everything else is shared: the laws, the
integration-point state store, the integrators, initial stress, faults and diagnostics.

```text
SNES_Elasticity(SNES_Vector)            uw.systems.Elasticity: displacement form;
                                        unknown u; p = -K(div u - tr eps_in)
SNES_Elasticity_Mixed(SNES_Stokes)      uw.systems.Elasticity_Mixed: mixed form;
                                        unknowns u, p; constraint K (div u - tr eps_in) + P,
                                        in stress so its residual counts like momentum's
    (both)
    Unknowns.E                          the strain eps(u)
    velocity (v)                        solver-owned MeshVariable, from the start
    displacement_old (u_n)              solver-owned, the start-of-step state
    initial_stress                      sigma_0 in the flux (default zero)
    density                             enters only with inertia
    integrator                          a TimeIntegrator (section 5)
    constitutive_model                  the laws of section 2 only
    state                               the integration-point state store (section 3)
    pressure                            the unknown (mixed), or the expression (displacement)
    add_dirichlet_bc / add_natural_bc / add_rotated_freeslip_bc / add_fault_bc   inherited
    solve(timestep=None)                elastic: one solve; with state: one step
    stress, strain                      diagnostics
    energy                              the energy budget (section 8)
```

A relaxing or plastic law given to `Elasticity` warns that the displacement form locks near
incompressibility, and points to `Elasticity_Mixed` (decision 7).

Nothing in `cython/petsc_generic_snes_solvers.pyx` changes. In the mixed class, several
things in the Stokes class assume $\nabla\cdot\mathbf u = 0$, and each is handled:

- a pressure null space is refused, since the constraint's $P$ term removes it;
- the penalty stays available, with the constraint written in the mechanical pressure
  (section 1);
- the DEVSS split and the VEP models are refused.

The pressure–pressure tangent of a compressible constraint, $\partial h_0/\partial p$, is
assembled by the saddle-point solver when the constraint depends on the pressure, and the
pressure preconditioner gains its magnitude (#1389). Without it a linear compressible solve
took 83 Newton iterations; with it, one. With the row in stress, $\partial h_0/\partial p = 1$,
and the mixed form's own preconditioner term defaults to $K/\mu$, so the pressure block is
$(1 + K/\mu)M$, the Schur complement's scale: across a jump from $K = 5/3$ to 5000 the
pressure sub-solve takes 9 iterations, against 53 with a constant term.

The end-of-step order matters: the state update reads $\mathbf u$ and the stored state, so
it runs before $\mathbf u_n \leftarrow \mathbf u$.

## 5. The time-integrator interface

The integrator is an object the solver holds; `solve(timestep)` delegates one step to it.

| Method | Meaning |
|---|---|
| `predict(solver, dt)` | write the start-of-step state (`u_n`, `v_n`, predictors) |
| `residual_terms(solver, dt)` | symbolic additions to $F_0$ and its $g_0$ (inertia), or none |
| `advance(solver, dt)` | the step: a SNES solve (implicit) or a residual evaluation and update (explicit) |
| `correct(solver, dt)` | update the integration-point state; then `u_n`, `v` (and `a`); fault state |
| `stable_timestep(solver)` | $\infty$ for implicit schemes; the stability bound for explicit ones |

The quasi-static scheme is backward Euler with no inertia. As built (stage 3, with the first
law that has state), it is `solve(timestep=dt)` on the solvers themselves: the law's step
length is set, the solve is the step, the state is updated at the integration points, and
the step length returns to zero. It is not yet an integrator object, and $\mathbf u_n$ and
$\mathbf v$ are not yet fields: no law of stage 3 reads them (Maxwell's step reads only its
stored viscous strain). Both come with the first scheme or condition that does read them
(implicit Newmark, the absorbing boundary, rate-and-state friction), and the table above is
the interface they take then; no stub or reserved branch ships before it is needed
(Charter §5). A purely elastic solve takes no time step at all.

The inertia stage adds `Newmark(beta, gamma)`:

- **implicit** ($\beta = \tfrac14,\ \gamma = \tfrac12$): `residual_terms` returns
  $F_0 \mathrel{+}= \rho\,(\mathbf u - \tilde{\mathbf u})/(\beta\Delta t^2)$ with the predictor
  $\tilde{\mathbf u}$ as an auxiliary field and $g_0 = \rho/(\beta\Delta t^2)\,\mathbf I$, a
  symbolic addition through the existing JIT. This is the scheme for the slow-to-fast
  transition of a cycle model.
- **explicit central difference** ($\beta = 0,\ \gamma = \tfrac12$): no solve, on the
  displacement form. The bulk is elastic in rupture runs, far from incompressible, so a
  pressure unknown would only add a global solve per step. The pieces are below.

No existing solver changes for either scheme. underworld3 has no general time stepper: it
does not use PETSc's TS, and time dependence lives in each solver's history manager. Implicit
Newmark adds terms to the existing implicit solve. The explicit scheme is a new integrator
in the new module, built on residual-only evaluation, `snes.computeFunction(u, F)`. That is
an established pattern: the adjoint, the rotated free-slip loop and the custom multigrid use
it. PETSc's generalised-α for second-order systems, with adaptive steps, would suit the later
full-dynamic cycles. But it would mean wiring the JIT kernels into PETSc's time-stepping
interface, which is generic setup code, so it is set aside and revisited with decision 1's
full-cycle route.

**The explicit step.** Each step:

1. evaluates the internal force $\mathbf f_{\rm int}(\mathbf u_n)$ with
   `snes.computeFunction`, on the displacement form's DM;
2. updates $\mathbf v_{n+1/2} = \mathbf v_{n-1/2} + \Delta t\,\mathbf M_L^{-1}(\mathbf f_{\rm ext}
   - \mathbf f_{\rm int})$, then $\mathbf u_{n+1} = \mathbf u_n + \Delta t\,\mathbf v_{n+1/2}$;
3. applies the constraints per node in the update:
   - Dirichlet values at $t_{n+1}$, read through the model clock `mesh.t`;
   - rotated free-slip, by removing the normal component at boundary nodes in the existing
     rotation frames;
   - split-node faults, by the traction-at-split-nodes update below;
4. advances `mesh.t`.

Everything assembled is summed across ranks by the local-to-global addition, so the step is
parallel like a residual evaluation.

**The lumped mass, and the check that replaces an element list.** The lumped mass is one
assembly of $\int\rho\,\phi_i$ through the JIT, the residual of $F_0 = \rho$ against the test
functions, which is exactly the row sum. The integrator refuses to step if any entry is zero
or negative, and names the node. That check, not a list of allowed elements, is what refuses
P2 simplices: row-sum lumping gives them zero vertex masses on triangles and negative ones
on tetrahedra. P1 and Q1 pass. Q2 passes too, since its row sums are products of the 1-D
weights $\tfrac16, \tfrac46, \tfrac16$, and so does any element that lumps positively. HRZ
lumping for P2 simplices is deferred.

**The stable step.** $C\,h_{\min}/c_p$ with $c_p = \sqrt{(K + \tfrac43\mu)/\rho}$ is a cheap
bound, but only if $h_{\min}$ is the smallest altitude of the worst cell. Check what
`mesh.cell_size()` returns before relying on it: a mean size overestimates the stable step
on a sliver. The exact limit is $\Delta t \le 2/\omega_{\max}$ of $\mathbf M_L^{-1}\mathbf K$.
A few power iterations of the compiled residual give $\omega_{\max}$ for the actual mesh, and
`stable_timestep` uses that and reports the cell that sets it.

**Damping.** Rupture codes damp the grid-scale noise a sudden stress drop excites with a
small stiffness-proportional (Kelvin–Voigt) viscosity, $2\eta_d\operatorname{dev}\dot{\boldsymbol\varepsilon}$
with $\eta_d$ a fraction of $\mu\Delta t$. In the explicit step it reads
$\mathbf v_{n-1/2}$, which keeps the scheme explicit and lowers the stable step slightly; the
power iteration includes it. It is an option of the integrator, off by default, and it
dissipates energy, so its share is reported in the energy budget.

**Absorbing boundaries.** The Lysmer–Kuhlemeyer dashpot, a natural condition that reads the
velocity field:
$\mathbf t = -\rho\,[c_p (\mathbf v\cdot\hat{\mathbf n})\hat{\mathbf n}
+ c_s(\mathbf v - (\mathbf v\cdot\hat{\mathbf n})\hat{\mathbf n})]$, through
`add_absorbing_bc(boundary)`. This is why `v` is a field from the start. PML is out of scope.

**How the fault law changes between regimes** (decision 1): it does not change; its
solution procedure does. The law $\tau(V, \sigma_n, \theta)$ is the same object in both.
Quasi-statically (and with implicit Newmark) it is assembled into the global Newton solve
with its symbolic tangent, as today. With explicit stepping it is solved **per split node**.
The trial velocities from the unconstrained update give the traction that would lock the
pair. Where that traction exceeds the strength, a scalar Newton solve on $\tau(V)$ at that
node, using the existing `dtau_dV`, sets the slip rate. A slip-weakening law needs no Newton
solve, since its strength does not depend on $V$. This is the classical
traction-at-split-nodes scheme, the one the split-node representation exists for. It reuses
the pair maps, frames and fault area per pair node in `fault_contact.py`; it also needs the
two nodes' lumped volume masses, which the integrator holds.

## 5a. Restart, checkpoints and output

**What a rupture run takes from a quasi-static one.** A rupture run is elastic and posed as
a prestress plus a perturbation. So the handover is the **stress**, which becomes the rupture
run's `initial_stress`, together with the **fault state**: $\theta$, the normal and shear
traction, and the cumulative slip where a law reads it. The rupture run solves for the
dynamic increment from $\mathbf u = 0$, and it does not need the quasi-static displacement.

The stress is evaluated at the rupture run's integration points with each element's own
gradient, the same exact evaluation the state store uses (section 3). The fault nodes are
mesh vertices, which every element shares. So a P2–P1 quasi-static run can hand over to a P1,
Q1 or Q2 explicit run on the same mesh, with no lossy displacement transfer. Two cases are
not this simple:

- **A refined mesh** for the rupture run, which P1 may want, needs the stress and fault state
  transferred between meshes.
- **A different quadrature rule** between the runs would need the stored inelastic strain
  interpolated. It does not matter for an elastic rupture, which carries none.

**Checkpoints.** A quasi-static checkpoint holds $\mathbf u$, $p$ (mixed form), the
integration-point state, the fault state and `mesh.t`.

- Integration-point variables write natively. XDMF output of them is refused.
- Reloading them on a different partition is unverified. It is checked when the store is
  built (stage 1), since the state is keyed by cell.
- The fault state is held per pair node in the assembler's dictionaries, and must be written
  with it.

**Output the community compares.**

| Stage | Output | Format |
|---|---|---|
| quasi-static | surface displacement and velocity profiles | uw parallel output |
| SEAS BP3 | on- and off-fault station time series | SEAS format |
| SCEC TPV | **on-fault stations** (slip, slip rate, shear and normal traction, state) and **off-fault stations** (displacement, velocity) | SCEC TPV upload format |
| SCEC TPV | **rupture-front time** over the fault | SCEC TPV upload format |

On-fault values are read from the pair nodes. Off-fault values are interpolated from
$\mathbf u$ and $\mathbf v$ at the station points, which needs no derivative and so no
projection. The writers use underworld3's own parallel output and record every
`n_output` steps.

## 6. Faults in displacement form

The pair transform, no-opening constraint, frame, normals and reaction-fed normal stress
are reused as they are, in both forms. The rotated path reads field 0, which is the
displacement in each, and the mixed form is the Stokes solve the path was built for. The jump
of $\mathbf u$ is slip $D$, not slip rate.

- **Prescribed slip** (Okada, Savage–Prescott) is a datum on the slip row, and **that datum
  does not exist yet**. Only the jump-normal row is constrained (to zero, no opening); the
  slip row is left free, and `rotated_bc.py` records a datum on it as future work. Stage 2
  adds it, and a nonzero jump-normal datum for an opening dislocation. That is a change to
  `utilities/rotated_bc.py`, the rotated free-slip path: not the generic SNES, but
  solver-critical. Approved on these terms (decision 8): rotated free-slip and the existing
  fault tests are benchmarked on `development` before and after, at the same tolerances, and
  nothing changes when no datum is given. Essential conditions on both sides of the fault are
  not a substitute: they prescribe both sides, not the jump.
- **Friction, quasi-statically**: the law is expressed in $V = (D - D_n)/\Delta t$, with
  tangent $\partial\tau/\partial D = (1/\Delta t)\,\partial\tau/\partial V$. The interface
  assembler's `_nodal_slip` returns the jump of the unknown, and `residual_add`, `tangent`
  and `update_fault_state` all read it as $V$. In displacement form each needs $D_n$ (one new
  per-node value, stored beside $\theta$) and $\Delta t$, and the tangent takes the factor
  $1/\Delta t$. These are changes in `utilities/fault_contact.py`, the interface layer.
- **State evolution**: `update_fault_state` integrates the ageing law exactly for a
  piecewise-constant $V$, and only the ageing law. A slip-weakening law (TPV3, TPV5) is a law
  in the cumulative slip. It fits the state slot with a different evolution,
  $\dot\theta = |V|$, so stage 7 makes the evolution a property of the law.
- **Prestress on the fault**: the law's normal and shear tractions are those of
  $\boldsymbol\sigma_0$ on the fault plus the reaction-fed increment. This generalises the
  constant `background` normal stress the Coulomb law takes today to a resolved tensor.
- **Time-dependent nucleation.** TPV101 and TPV102 nucleate with a shear-traction
  perturbation that grows smoothly over the first second, inside a patch. That is a fault
  traction that is a function of position and the model clock `mesh.t`, added to the
  resolved prestress. TPV3 and TPV5 use a fixed overstressed patch, which is simply part of
  $\boldsymbol\sigma_0$.
- **Radiation damping** (stage 5, SEAS BP3 quasi-dynamic). Quasi-dynamic cycles subtract
  $\tfrac{\mu}{2c_s}V$ from the shear traction, the one-sided radiation of a plane shear
  wave. It is a viscous term composed with the law, $\tau(V) + \eta_{\rm rad}V$ with
  $\eta_{\rm rad} = \mu/(2c_s)$. The symbolic laws already compose this way, and its tangent
  comes with it.
- **Adaptive steps for cycles** (stage 5). A cycle runs from centuries of loading to seconds
  of slip, so its step follows the slip rate: $\Delta t = \min(\zeta D_c/V_{\max},
  \Delta t_{\max})$, with $\zeta$ well below one (Lapusta et al. 2000 give a bound on
  $\zeta$ from the law's stiffness). `QuasiStatic` gains `suggested_timestep`, the quasi-static
  counterpart of `stable_timestep`. The implicit-Newmark full-dynamic cycles of decision 1
  use the same controller.
- **Antiplane problems are not representable** by a plane-strain solver. The 2-D screw
  dislocation, the 2-D Savage–Prescott problem and the SEAS BP1 cycle benchmark have a single
  out-of-plane displacement $u_z(x, y)$, a scalar. They are replaced by in-plane analogues
  and 3-D runs (decision 5).
- **Mesh quality (#1352, open).** Snapping in `add_fault` can invert or flatten cells and
  leave the fault welded. For rupture this is worse than for flow: one flattened cell sets
  the explicit time step. The benchmarks use conforming meshes with the fault as an internal
  surface (the submesh-surface entry path), not snapping. The solver refuses to step when a
  split fault has unpaired nodes (`warn_unpaired_split_faults` becomes an error here).
- **3-D faults in parallel.** A 3-D fault may lie anywhere in a parallel mesh. The
  3-D split needs the fault's whole cell star on one rank, but `add_fault` /
  `split_fault` meet that by construction: they first gather the star, plus one
  growth layer, onto the rank that already owns most of it, and everything else
  keeps the balanced partition (`SPLIT_NODE_FAULT_METHOD_2026-08.md` §3.5; the gate
  that decides when to redistribute was fixed by #1345). What remains:
  - **Load balance**, a risk for stage 7, not a blocker. The rank holding the fault
    carries its star: measured 1.8x the mean at np 8 on a graded box, growing with
    the fault's size and the rank count. TPV3 to TPV102 have large 3-D faults and
    want many ranks. The quasi-static stages are not affected.
  - **Later faults.** A mesh already split across seams (`across_seams=True`) is not
    repartitioned for a later fault; that call is refused, so a fault network goes
    in one call (`docs/advanced/split-node-faults.md`).
  - **A distributed 3-D split**, with one fault spread over several ranks, is not
    built. If stage 7's scaling needs it, it goes to the maintainer as a decision
    of its own, with the imbalance measured on the TPV meshes.

## 7. Scaling and small strain

**Scaling** (decision 2). Use the existing `set_reference_quantities`, which takes named
quantities of any dimension; no new mechanism. The natural set is a length $L$ (fault or
domain size), a modulus $\mu$ (stress scale) and a time: the Maxwell time $\eta/\mu$ for
viscoelastic cycle work, or the shear-wave transit $L/c_s$ (equivalently, give the density)
for rupture. All three are derived through the units system's dimensional analysis. Two
checks belong to stage 1: a modulus given as a reference quantity produces a stress scale of
order one, and a cycle model (seconds of rupture, centuries of interseismic loading) keeps
its time steps representable.

**Small strain, on a fixed mesh** (decision 3). Linearised strain, no geometric stiffness,
and no mesh motion. Gravity acts through the linearised restoring traction of section 1.
Earthquake rupture and the cycle benchmarks are small-strain problems.

- **Large deformation with inelasticity** stays on the Stokes/VEP path with mesh motion,
  which exists. An updated-Lagrangian displacement solver would duplicate it. The two paths
  connect one way: a VEP model's stress field can seed `initial_stress`.
- **A total-Lagrangian elastic option comes later.** Finite rotation of a stressed elastic
  body, still on the fixed reference mesh: $\mathbf F = \mathbf I + \nabla\mathbf u$, a
  finite strain measure and a hyperelastic law (Saint Venant–Kirchhoff, neo-Hookean). It is
  mostly symbolic: the JIT differentiates the nonlinear kinematics, so the geometric
  stiffness comes for free. Finite-strain inelasticity (the multiplicative split
  $\mathbf F = \mathbf F_e\mathbf F_p$) is not planned here.
- **Large fault offset** is outside the split-node method in either case. Pairs stay paired
  in the reference mesh, and slip beyond a cell changes the physical contact partners.

## 8. Energy budget

Built in from the dynamic stage, as `solver.energy`, all through `uw.maths.Integral` and
boundary integrals (parallel-safe):

- kinetic $\tfrac12\int\rho\,|\mathbf v|^2$, strain $\tfrac12\int\boldsymbol\sigma:\boldsymbol\varepsilon^{e}$;
- work of boundary tractions and body forces;
- energy absorbed by the dashpots, $\int\!\int \rho(c_p v_n^2 + c_s |\mathbf v_t|^2)\,dA\,dt$;
- fault dissipation $\int\!\int \boldsymbol\tau\cdot\mathbf V\,dA\,dt$ on the fault trace;
- bulk viscous and plastic dissipation, $\int\!\int \boldsymbol\tau : \dot{\boldsymbol\varepsilon}^{\rm in}\,dV\,dt$.
- the work of the optional damping of the explicit step, $\int\!\int 2\eta_d\,|\operatorname{dev}\dot{\boldsymbol\varepsilon}|^2\,dV\,dt$.

The balance closes to the integrator's error, and that closure is itself a test (a
conservation identity, Charter §8). Radiated energy is the absorbed flux plus the change in
kinetic and strain energy away from the fault.

## 9. Validation plan, in order

Each stage ships its benchmark and tests first. Tier B until hardened.

1. **Linear elasticity, static.** In both forms against the same closed forms: a
   manufactured solution (convergence order), and a pressurised thick-walled cylinder (Lamé).
   Then $\nu \to \tfrac12$ to show the mixed form does not lock, and the penalty
   reinterpretation (at $\lambda = K/\mu$ the mixed solution is the displacement form's).
   Also the state-store
   acceptance test of section 3. Then a uniform initial stress in equilibrium with its
   tractions leaves $\mathbf u = 0$ to round-off. Finally the state written and reloaded on a
   different rank count is the same state. Plane strain and 3-D.
2. **Prescribed slip, static.** Needs the slip-row datum (section 6). The plane-strain edge
   dislocation and a dip-slip fault in a half-space (closed forms); the 3-D Okada rectangular
   fault, surface displacement. No antiplane screw dislocation (decision 5).
3. **Viscoelastic relaxation.** Maxwell relaxation under fixed strain, in plane strain and
   3-D (closed form in $K$ and $\mu$; the plane-strain case checks section 1's 3-D deviator),
   into the relaxed, near-incompressible limit. Built (2026-12-14): backward Euler and BDF2
   with variable steps, against the discrete recurrences point by point, against the
   continuous solution of a confined column (orders 1 and 2), and against the flow solver's
   viscoelastic path on the shear box (the same recurrence at order 1: 2e-11). A surface load on a Maxwell layer over an
   inviscid substrate relaxes to isostatic support, $\Delta\rho\,g\,w = q$ (closed form for
   the final state; checks the gravity restoring traction). Power-law creep against the
   $n = 3$ closed form of the update (decision 6). Savage–Prescott over a Maxwell half-space,
   post-seismic surface velocity, run in 3-D as PyLith does (decision 5).
4. **Elastoplasticity.** J2 and Drucker–Prager under uniaxial and biaxial loading against the
   return-map closed form, in plane strain and 3-D; the strip-footing limit load (Prandtl),
   which checks both the yield surface and the absence of locking. Built (2026-12-15): a
   uniform strain loaded, unloaded, reversed and turned against the scalar return at every
   integration point (J2, Drucker–Prager, hardening; both forms in plane strain, the mixed
   form in 3-D), past the apex, and pure shear under tractions with hardening in closed
   form. The strip footing converges at first order in both forms, the displacement form's
   excess 2.5 to 3 times the mixed form's on the same mesh (1.7% and 4.7% above Prandtl's
   load at five elements across the half-footing); a coarse case is a test.
5. **Quasi-static friction.** A block slider with rate-and-state friction (closed-form steady
   state and the velocity-step response). Then the SEAS community cycle benchmark, as the
   bridge to stage 6: BP3 (plane strain, dipping fault, quasi-dynamic with radiation damping,
   on adaptive steps), compared with the published SEAS results in their format.
6. **Inertia.**
   - Lamb's problem or a 1-D bar wave, for wave speed and dispersion.
   - The absorbing boundary's reflection coefficient at normal and oblique incidence.
   - Energy closure: conserved to the integrator's error with no damping and no absorbing
     boundary, with the damping work accounted for when it is on.
   - The lumped-mass check refuses a P2 simplex mesh and accepts P1, Q1 and Q2.
   - On a uniform mesh, the power-iteration stable step matches the closed form for that
     mesh, and a step 1 % above it diverges.
   - Implicit Newmark conserves energy on the same problems at any step.
7. **Dynamic rupture.**
   - **The handover test first.** A rupture run restarted from a quasi-static checkpoint,
     with its fault locked and no perturbation, must stay at rest: zero acceleration to
     round-off. The handed-over stress balances the loads exactly, or the restart is wrong.
   - 2-D in-plane slip-weakening rupture, as the cheap smoke test.
   - SCEC/USGS TPV3 (slip-weakening, 3-D, homogeneous) and TPV5 (heterogeneous prestress),
     then TPV101/102 (rate-and-state, ageing law, time-dependent nucleation). Each is compared
     with the published results through the station and rupture-time output, in their
     format.

## 10. Decisions (maintainer, 2026-12-10)

1. **From quasi-static to dynamic.** Rupture runs restart from a quasi-static checkpoint,
   which covers TPV-style events, dynamic triggering and wave-borne stress transfer. The
   restart hands over the stress, as `initial_stress`, and the fault state, not the
   displacement (section 5a). So any quasi-static element feeds any explicit element that
   lumps positively, on the same mesh. Full-dynamic cycles come later, through implicit
   Newmark with adaptive steps in one run.
   There is no switching between implicit and explicit stepping within a run. The fault law
   is one object throughout: a global Newton solve in the implicit schemes, a per-split-node
   solve in the explicit one.
2. **Scaling.** The existing `set_reference_quantities`: a length, a modulus, and the
   Maxwell or shear-wave time. The elasticity guide shows the pattern.
3. **Kinematics.** Small strain on a fixed mesh, with gravity through a linearised
   restoring traction. Large deformation with inelasticity stays on the Stokes/VEP path. A
   total-Lagrangian elastic option comes later (section 7).
4. **Constitutive laws.** A family of laws for the displacement solver, in total form with
   stored inelastic strain, each documented and introspectable (section 2). Shared
   infrastructure, separate laws.
5. **Antiplane problems.** No antiplane mode. In-plane analogues serve the 2-D ladder: the
   edge dislocation, plane-strain Maxwell relaxation, SEAS BP3 and 2-D in-plane rupture.
   Savage–Prescott runs in 3-D, as PyLith does. An antiplane mode is revisited only if cheap
   2-D antiplane rupture becomes a working need.
6. **Power-law creep.** A pointwise implicit-solve primitive: a sympy function whose C code
   is a short Newton loop, with its derivative from the implicit-function theorem,
   $d\tau/d\tau^{\rm tr} = 1/(1 + 2n\mu\Delta t A\,\tau^{n-1})$, so the JIT's tangent is
   consistent. The stable closed form for $n = 3$,
   $\tau = 2(3c)^{-1/2}\sinh\!\left(\tfrac13\operatorname{asinh}(\tfrac32\tau^{\rm tr}\sqrt{3c})\right)$
   with $c = 2\mu\Delta t A$, is the test oracle. An unrolled Newton iteration is the fallback
   if the JIT cannot take a custom helper cleanly.
7. **Two forms, two classes.** `uw.systems.Elasticity` is the displacement form, on
   `SNES_Vector`. `uw.systems.Elasticity_Mixed` is the mixed form, on `SNES_Stokes`. They share
   everything but the volumetric stress. Building on `SNES_Stokes` rather than the bare
   saddle-point base, `SNES_Stokes_SaddlePt`, is confirmed in stage 1 by what handling its
   viscous-flow wiring costs.
8. **Prescribed slip touches `rotated_bc.py`**, with before and after benchmarks and no
   behaviour change without a datum (section 6).
9. **Namespace.** The laws live in `uw.constitutive_models.solid`.

## 11. Stages and what each touches

| Stage | New | Touched outside the new module |
|---|---|---|
| 1 Elastic, static | `Elasticity`, `Elasticity_Mixed`, `QuasiStatic`, `uw.constitutive_models.solid` with `LinearElastic`, initial stress, the integration-point state store (with its checkpoint and its reload on another partition) | none expected (the constraint row is settable) |
| 2 Prescribed slip | tests, benchmarks; surface-profile output | `rotated_bc.py`: a datum on the slip row (and the jump-normal row); benchmarked |
| 3 VE / power law | `MaxwellViscoelastic`, power-law creep, the gravity restoring traction | the JIT: the pointwise implicit-solve primitive |
| 4 Plasticity | J2 / Drucker–Prager laws | none expected |
| 5 Friction | $D_n$ and $\Delta t$ in the interface assembler; radiation damping; `suggested_timestep`; resolved prestress on the fault; SEAS output | `fault_contact.py` |
| 6 Inertia | `Newmark`; the explicit integrator (lumped mass and its check, the per-node constraint update, the stable step, optional damping); `add_absorbing_bc`; `energy` | none |
| 7 Rupture | the split-node explicit fault update; slip-weakening law; time-dependent nucleation; the stress and fault-state handover from a checkpoint; SCEC station and rupture-time output | `fault_contact.py` (state evolution per law) |

**Risks and dependencies outside this work**, through the hub:

- **The load balance of large 3-D faults** (section 6): the rank holding a fault carries
  its cell star. A risk for stage 7 at many ranks, measured there on the TPV meshes; a
  distributed 3-D split, if needed, is a decision of its own.
- **#1352** (`add_fault` snapping that flattens cells), which matters for any benchmark that
  places a fault by snapping rather than meshing it as an internal surface.

The total-Lagrangian elastic option (decision 3) is unscheduled: it follows stage 4 at the
earliest, when a target problem asks for it.

Guides to update in the same change as each stage: a new elasticity guide from stage 1, the
plasticity guide (stage 4), and the fault guides (stages 2, 5 and 7).
