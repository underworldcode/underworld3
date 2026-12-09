# Elastic displacement solver: design

**Status**: Proposed (2026-12-09). Revised 2026-12-10: every claim checked against the code,
with probes where a claim could be measured; then restructured after two maintainer
decisions (section 2). For maintainer review. No solver code until approved. Branch
`feature/elastic-displacement-solver`.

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
`stress` already forms it), and the constraint must be written in $P$:
$\nabla\cdot\mathbf u + P/K = 0$. Eliminating $p$ then gives the same displacement problem for
any $\lambda$. At $\lambda = K/\mu$ the multiplier $p$ is identically zero, and the system is
the displacement form. With the penalty at zero (the Stokes default), $P = p$. Whether a
penalty improves the compressible solve is for measurement, not assumption.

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

So the displacement solver has its own laws, written the way a solid mechanician writes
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
| 3 | `MaxwellViscoelastic` ($\eta$) | viscous strain $\boldsymbol\varepsilon^v$ | closed form: $\boldsymbol\tau = \boldsymbol\tau^{\rm tr}/(1 + \Delta t/\tau_M)$, $\boldsymbol\tau^{\rm tr} = 2\mu(\mathbf e - \boldsymbol\varepsilon^v_n)$ |
| 3 | power-law creep ($A$, $n$) | $\boldsymbol\varepsilon^v$ | a scalar equation in $\tau_{II}$ per point, no closed form for general $n$ (decision 6) |
| 4 | J2 / Drucker–Prager ($C$, $\phi$, hardening $H$) | plastic strain $\boldsymbol\varepsilon^p$, accumulated $\bar\varepsilon^p$ | closed-form radial return, $\boldsymbol\tau = \min(1, \tau_y/\tau^{\rm tr}_{II})\,\boldsymbol\tau^{\rm tr}$ (perfect plasticity; linear hardening also closed form), with $\tau_y = C\cos\phi + p\sin\phi$ reading the pressure unknown |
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
integration-point variables, and an update that assembles the delta-element residual once,
then divides it by its diagonal mass $w_q\lvert J\rvert$. There is no solve, no projection and
no transport, so the update is exact to round-off, and nothing reads across a fault's slit.
That assembly is not built yet; the acceptance test decides whether it works.

**Acceptance test, written first and able to fail.** On a spatially varying field, the stored
state at every integration point must equal the law's update evaluated there independently,
from the element-exact gradient, to round-off. A uniform field cannot fail this test, since
every store reproduces it. Then, on a uniform field, Maxwell relaxation under fixed strain
must follow the backward-Euler recurrence
$\boldsymbol\tau_n = \boldsymbol\tau_0/(1 + \Delta t/\tau_M)^n$ exactly.

## 4. Class layout

A new module `systems/elasticity.py` with two solver classes, one per form of section 1,
mirroring the `SNES_Vector` / `SNES_Stokes` pair. Everything else is shared: the laws, the
integration-point state store, the integrators, initial stress, faults and diagnostics.

```text
SNES_Elasticity(SNES_Vector)            displacement form: unknown u; p = -K(div u - tr eps_in)
SNES_Elasticity_SaddlePt(SNES_Stokes)   mixed form: unknowns u, p; constraint div u + P/K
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

User-facing names (`uw.systems.Elasticity` and a name for the mixed form) are the
maintainer's choice (decision 7).

Nothing in `cython/petsc_generic_snes_solvers.pyx` changes. In the mixed class, several
things in the Stokes class assume $\nabla\cdot\mathbf u = 0$, and each is handled:

- a pressure null space is refused, since the $1/K$ term removes it;
- the penalty stays available, with the constraint written in the mechanical pressure
  (section 1);
- the DEVSS split and the VEP models are refused.

The Schur preconditioner is scaled by $1/\mu + 1/K$. A stage-1 probe confirms that the
pressure–pressure tangent picks up the $1/K$ term.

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

Stage 1 ships **one** implementation, `QuasiStatic` (backward Euler: no inertia,
$\mathbf v = (\mathbf u - \mathbf u_n)/\Delta t$ after the step). A purely elastic solve
takes no time step at all. The table is written down now so that the inertia stage adds a
class rather than rewriting the solver; no stub or reserved branch ships before it is
needed (Charter §5).

The inertia stage adds `Newmark(beta, gamma)`:

- **implicit** ($\beta = \tfrac14,\ \gamma = \tfrac12$): `residual_terms` returns
  $F_0 \mathrel{+}= \rho\,(\mathbf u - \tilde{\mathbf u})/(\beta\Delta t^2)$ with the predictor
  $\tilde{\mathbf u}$ as an auxiliary field and $g_0 = \rho/(\beta\Delta t^2)\,\mathbf I$, a
  symbolic addition through the existing JIT. This is the scheme for the slow-to-fast
  transition of a cycle model.
- **explicit central difference** ($\beta = 0,\ \gamma = \tfrac12$): no solve, on the
  displacement form. The bulk is elastic in rupture runs, far from incompressible, so a
  pressure unknown would only add a global solve per step. Each step evaluates the internal
  force through the compiled residual, divides by the **lumped mass** and updates
  $\mathbf v_{n+1/2}$, $\mathbf u_{n+1}$. Essential conditions are imposed through the
  section, as in a solve.

**The stable step.** $C\,h_{\min}/c_p$ with $c_p = \sqrt{(K + \tfrac43\mu)/\rho}$ is a cheap
bound, but only if $h_{\min}$ is the smallest altitude of the worst cell. Check what
`mesh.cell_size()` returns before relying on it: a mean size overestimates the stable step
on a sliver. The exact limit is $\Delta t \le 2/\omega_{\max}$ of $\mathbf M_L^{-1}\mathbf K$.
A few power iterations of the compiled residual give $\omega_{\max}$ for the actual mesh, and
`stable_timestep` uses that and reports the cell that sets it.

**The lumped mass and the element.** Row-sum lumping of a P2 simplex gives zero vertex
masses on triangles and negative ones on tetrahedra, so explicit stepping excludes P2
simplices (HRZ lumping on them is deferred). Tensor-product elements lump positively: the
row sums are products of the 1-D weights $\tfrac16, \tfrac46, \tfrac16$, so Q2 is allowed
alongside P1 and Q1. A cycle model that ruptures from a checkpoint should use an element the
explicit stage accepts from the start, so the restart needs no transfer between
discretisations.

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
traction-at-split-nodes scheme, the one the split-node representation exists for. The
assembler already holds the fault area per pair node; the scheme also needs the two nodes'
lumped volume masses.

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
  solver-critical. So stage 2 benchmarks rotated free-slip and the existing fault tests
  before and after. Essential conditions on both sides of the fault are not a substitute:
  they prescribe both sides, not the jump.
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
  $\boldsymbol\sigma_0$ on the fault plus the reaction-fed increment.
- **Antiplane problems are not representable** by a plane-strain solver. The 2-D screw
  dislocation, the 2-D Savage–Prescott problem and the SEAS BP1 cycle benchmark have a single
  out-of-plane displacement $u_z(x, y)$, a scalar. See decision 5.
- **Mesh quality (#1352, open).** Snapping in `add_fault` can invert or flatten cells and
  leave the fault welded. For rupture this is worse than for flow: one flattened cell sets
  the explicit time step. The benchmarks use conforming meshes with the fault as an internal
  surface (the submesh-surface entry path), not snapping. The solver refuses to step when a
  split fault has unpaired nodes (`warn_unpaired_split_faults` becomes an error here).

## 7. Scaling and small strain

**Scaling** (decision 2). Use the existing `set_reference_quantities`, which takes named
quantities of any dimension; no new mechanism. The natural set is a length $L$ (fault or
domain size), a modulus $\mu$ (stress scale) and a time: the Maxwell time $\eta/\mu$ for
viscoelastic cycle work, or the shear-wave transit $L/c_s$ (equivalently, give the density)
for rupture. All three are derived through the units system's dimensional analysis. Two
checks belong to stage 1: a modulus given as a reference quantity produces a stress scale of
order one, and a cycle model (seconds of rupture, centuries of interseismic loading) keeps
its time steps representable.

**Small strain only** (decision 3). Fixed mesh, linearised strain, no geometric stiffness.
Earthquake rupture and the cycle benchmarks are small-strain problems; large deformation in
underworld3 belongs to the Stokes/VEP path with mesh motion, which exists. Revisit only if a
target problem needs finite rotation of a stressed body.

## 8. Energy budget

Built in from the dynamic stage, as `solver.energy`, all through `uw.maths.Integral` and
boundary integrals (parallel-safe):

- kinetic $\tfrac12\int\rho\,|\mathbf v|^2$, strain $\tfrac12\int\boldsymbol\sigma:\boldsymbol\varepsilon^{e}$;
- work of boundary tractions and body forces;
- energy absorbed by the dashpots, $\int\!\int \rho(c_p v_n^2 + c_s |\mathbf v_t|^2)\,dA\,dt$;
- fault dissipation $\int\!\int \boldsymbol\tau\cdot\mathbf V\,dA\,dt$ on the fault trace;
- bulk viscous and plastic dissipation, $\int\!\int \boldsymbol\tau : \dot{\boldsymbol\varepsilon}^{\rm in}\,dV\,dt$.

The balance closes to the integrator's error, and that closure is itself a test (a
conservation identity, Charter §8). Radiated energy is the absorbed flux plus the change in
kinetic and strain energy away from the fault.

## 9. Validation plan, in order

Each stage ships its benchmark and tests first. Tier B until hardened.

1. **Linear elasticity, static.** In both forms against the same closed forms: a
   manufactured solution (convergence order), and a pressurised thick-walled cylinder (Lamé).
   Then $\nu \to \tfrac12$ to show the mixed form does not lock, and the penalty
   reinterpretation (any $\lambda$ gives the same displacement). Also the state-store
   acceptance test of section 3. Plane strain and 3-D.
2. **Prescribed slip, static.** Needs the slip-row datum (section 6). The plane-strain edge
   dislocation and a dip-slip fault in a half-space (closed forms); the 3-D Okada rectangular
   fault, surface displacement. The 2-D screw dislocation waits on decision 5.
3. **Viscoelastic relaxation.** Maxwell relaxation under fixed strain, in plane strain and
   3-D (closed form in $K$ and $\mu$; the plane-strain case checks section 1's 3-D deviator),
   into the relaxed, near-incompressible limit. Savage–Prescott over a Maxwell half-space,
   post-seismic surface velocity: an antiplane problem, run in 3-D (as PyLith does) or by
   decision 5.
4. **Elastoplasticity.** J2 and Drucker–Prager under uniaxial and biaxial loading against the
   return-map closed form, in plane strain and 3-D; the strip-footing limit load (Prandtl),
   which checks both the yield surface and the absence of locking.
5. **Quasi-static friction.** A block slider with rate-and-state friction (closed-form steady
   state and the velocity-step response). Then the SEAS community cycle benchmark, as the
   bridge to stage 6: BP3 (plane strain, dipping fault, quasi-dynamic with radiation damping),
   or BP1 (antiplane) by decision 5.
6. **Inertia.** Lamb's problem or a 1-D bar wave (speed and dispersion); the absorbing
   boundary's reflection coefficient at normal and oblique incidence; energy closure.
7. **Dynamic rupture.** SCEC/USGS TPV3 (slip-weakening, 3-D, homogeneous), TPV5
   (heterogeneous prestress), then TPV101/102 (rate-and-state, ageing law). 2-D in-plane
   variants first as the cheap smoke test, and antiplane ones if decision 5 provides them.

## 10. Decisions

1. **Time integrator and the fault law across regimes.** Backward Euler quasi-static,
   implicit Newmark for slow-to-fast transitions, explicit central difference with lumped
   mass for rupture. One fault-law object: a global Newton solve in the implicit schemes, a
   per-split-node solve in the explicit one. *Open for the maintainer*: does a single run
   switch between implicit and explicit stepping, or does the dynamic stage start from a
   quasi-static checkpoint? Recommended: restart from a checkpoint, on an element both stages
   accept. The time steps differ by ten or more orders of magnitude, and the explicit stage
   constrains the element and eliminates the pressure.
2. **Scaling.** A length, a modulus, and the Maxwell or shear-wave time, through
   `set_reference_quantities`.
3. **Strain.** Small strain only.
4. **Constitutive laws.** *Decided (maintainer, 2026-12-10)*: a family of laws for the
   displacement solver, in total form with stored inelastic strain, each documented and
   introspectable (section 2). Shared infrastructure, separate laws.
5. **Antiplane problems.** *Open for the maintainer.*
   - (a) Run them in 3-D, as a slab one cell thick with the in-plane motion constrained. This
     needs no new code, but needs a 3-D fault surface.
   - (b) An antiplane mode: a scalar $u_z$ with a vector shear stress. This is a second set
     of laws, plus scalar pair blocks in the fault layer.
   - (c) In-plane analogues only: the edge dislocation, SEAS BP3 and 2-D in-plane rupture.

   Recommended: (c) for the 2-D ladder and (a) for Savage–Prescott, with (b) only if cheap
   2-D antiplane rupture runs become a need.
6. **Power-law creep** (stage 3). Backward Euler gives a scalar equation in $\tau_{II}$ at
   each point, with no closed form for general $n$, and the kernels are closed-form
   expressions. The options:
   - (a) a fixed number of Newton iterations written into the expression;
   - (b) a pointwise solve compiled as a helper the kernels call;
   - (c) the viscosity lagged to the start of the step.

   Decided when stage 3 starts, with a convergence test for each.
7. **Two forms, two classes.** The displacement form on `SNES_Vector`, the mixed form on
   `SNES_Stokes` (section 4), sharing everything but the volumetric stress. Choosing
   `SNES_Stokes` over the bare saddle-point base, `SNES_Stokes_SaddlePt`, gives the Schur and
   multigrid setup and the rotated and fault paths, at the cost of the viscous-flow wiring
   the mixed class must handle. That is settled in stage 1 by what the handling costs.
   *Open for the maintainer*: the user-facing names.

## 11. Stages and what each touches

| Stage | New | Touched outside the new module |
|---|---|---|
| 1 Elastic, static | both solver classes, `QuasiStatic`, `LinearElastic`, the integration-point state store | none expected (the constraint row is settable) |
| 2 Prescribed slip | tests, benchmarks | `rotated_bc.py`: a datum on the slip row (and the jump-normal row); benchmarked |
| 3 VE / power law | `MaxwellViscoelastic`, power-law creep | none expected |
| 4 Plasticity | J2 / Drucker–Prager laws | none expected |
| 5 Friction | $D_n$ and $\Delta t$ in the interface assembler | `fault_contact.py` |
| 6 Inertia | `Newmark`, lumped mass, `add_absorbing_bc`, `energy` | none |
| 7 Rupture | split-node explicit fault solve, slip-weakening law | `fault_contact.py` (state evolution per law) |

Guides to update in the same change as each stage: a new elasticity guide from stage 1, the
plasticity guide (stage 4), and the fault guides (stages 2, 5 and 7).
