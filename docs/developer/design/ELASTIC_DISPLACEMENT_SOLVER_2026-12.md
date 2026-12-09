# Elastic displacement solver: design

**Status**: Proposed (2026-12-09), for maintainer review. No solver code until approved.
Branch `feature/elastic-displacement-solver`.

## Goal

A displacement-formulation solid-mechanics solver for earthquake-cycle and rupture work:
quasi-static elasticity first, then Maxwell / power-law viscoelasticity and elastoplasticity,
then faults with prescribed and spontaneous slip, then inertia for dynamic rupture with
wave propagation (stress transfer and dynamic triggering, not seismic forward modelling).

The community yardstick is the set of capabilities, benchmarks and outputs PyLith users
expect. No PyLith code is used or transcribed: residuals and tangents come from the
symbolic constitutive route underworld3 already has, and faults use the existing
split-node method, not cohesive cells with Lagrange multipliers.

## 1. The central observation: the constitutive library is already shared

The viscoelastic-plastic models never touch the velocity field. They read the solver's
kinematics through one hook, `Unknowns.E`, and `ViscousFlowModel.grad_u` says so in a
comment: the solver owns the kinematics (the thin sheet already exploits this with a
projected in-plane strain rate). With backward Euler (BDF-1) the Maxwell stress is

$$
\boldsymbol\tau = 2\eta_{ve}\left(\dot{\boldsymbol\varepsilon}
  + \frac{\boldsymbol\tau^*}{2\mu\Delta t}\right),
\qquad \eta_{ve} = \frac{\eta\mu\Delta t}{\eta + \mu\Delta t}.
$$

A displacement solver that defines its rate as the backward difference of the strain,

$$
\dot{\boldsymbol\varepsilon} \equiv
  \frac{\operatorname{dev}\left[\boldsymbol\varepsilon(\mathbf u)
  - \boldsymbol\varepsilon(\mathbf u_n)\right]}{\Delta t},
$$

hands the *same* model an expression in its unknown $\mathbf u$. In the elastic limit
($\eta \to \infty$, $\eta_{ve} \to \mu\Delta t$) this is
$\boldsymbol\tau = \boldsymbol\tau^* + 2\mu\,\operatorname{dev}\Delta\boldsymbol\varepsilon$:
incremental Hooke's law, with $\Delta t$ cancelling. Maxwell, power-law and the yield
machinery (`yield_mode`, the δ-soft-min, the consistent tangent, ETD-1) come along unchanged,
because they are written in terms of `E` and `E_eff`.

So the recommendation is **one constitutive library, no fork**. The displacement solver
adds only what the incompressible models do not carry:

- the **volumetric stress**, $-p = K\,\operatorname{tr}\boldsymbol\varepsilon(\mathbf u)$, in
  total form (bulk response is elastic and path-independent, so it needs no history);
- the **deviatoric projection** of the strain increment, which an incompressible
  velocity solver never needed.

The price, stated plainly:

- **Plane strain and the out-of-plane stress.** The models are 2×2 in 2-D. For a
  compressible material in plane strain $\tau_{zz} = -\tfrac{2}{3}\mu\,
  \operatorname{tr}\boldsymbol\varepsilon \ne 0$, which the 2×2 history does not carry. Linear
  elasticity and Maxwell viscoelasticity are exact anyway with the 2-D split
  ($\operatorname{dev}$ with $\tfrac12\operatorname{tr}$, bulk modulus $\lambda + \mu$). The
  yield invariant is not: it omits $\tau_{zz}$. This is the same approximation the 2-D
  Stokes VEP path makes, but there it is exact (incompressible, $\tau_{zz} = 0$) and here it
  is not. For 2-D plasticity benchmarks either accept the documented approximation or
  carry $\tau_{zz}$ as one extra scalar history; I recommend the latter, decided when the
  plasticity stage starts, not now.
- **The pure-elastic static solve** goes through the VEP model with
  $\eta = \infty$. Whether `ve_effective_viscosity` simplifies cleanly with `sympy.oo` or
  needs an explicit elastic limit is a probe, not a design question; if it needs one, the
  limit goes into the model (useful to Stokes too), not into a parallel elastic model.
- **Units.** The rate is in s⁻¹, so the model's units checks are satisfied without
  special cases. A plain `ViscousFlowModel` fed the strain itself would be linear
  elasticity by the correspondence principle, but its modulus would carry Pa·s; that
  shortcut is rejected.

## 2. Class layout

A new module `systems/elasticity.py`, class `SNES_Elasticity`, exported as
`uw.systems.Elasticity`. The thin sheet is the precedent: a vector problem on
`SNES_Vector` with the stress-history mixin, rotated constraints and split-node faults
composing with it.

```text
SNES_Elasticity(_StressHistoryMixin, _ConstitutiveModelStateMixin, SNES_Vector)
    _Unknowns(SNES_Vector._Unknowns)    u setter defines E = dev[eps(u) - eps(u_n)] / dt
    displacement (u)                    the unknown
    velocity (v)                        solver-owned MeshVariable, from the start
    displacement_old (u_n)              solver-owned, the start-of-step state
    bulk_modulus                        expression, volumetric stress K tr eps(u)
    density                             expression, enters only with inertia
    integrator                          a TimeIntegrator (section 3)
    constitutive_model                  any deviatoric model: Viscous, VEP, TI-VEP, MultiMaterial
    add_dirichlet_bc / add_natural_bc / add_rotated_freeslip_bc / add_fault_bc   inherited
    solve(timestep)                     one step of the integrator
    stress, strain                      diagnostics (projections)
    energy                              the energy budget (section 6)
```

Nothing in `cython/petsc_generic_snes_solvers.pyx` changes. `add_rotated_freeslip_bc` and
`add_fault_bc` live on `SolverBaseClass` already, and the rotated solve indexes field 0,
which is the displacement here. The residual is the plain vector form
$F_1 = \boldsymbol\sigma(\mathbf u)$, $F_0 = -\mathbf f$ (+ inertia, section 3).

Not in this solver: mixed $\mathbf u$–$p$ for near-incompressibility. The displacement-only
form locks as $\nu \to \tfrac12$ on P1; crustal rock ($\nu \approx 0.25$) is far from it.
A refusal or warning above a stated $\nu$ on P1, and a mixed formulation only if a
benchmark asks for it.

## 3. The time-integrator interface

The integrator is an object the solver holds; `solve(timestep)` delegates one step to it.
Its contract:

| Method | Meaning |
|---|---|
| `predict(solver, dt)` | write the start-of-step state (`u_n`, `v_n`, predictors) |
| `residual_terms(solver, dt)` | symbolic additions to $F_0$ and its $g_0$ (inertia), or none |
| `advance(solver, dt)` | the step: a SNES solve (implicit) or a residual evaluation and update (explicit) |
| `correct(solver, dt)` | update `v` (and `a`) from the new `u`; commit the stress history; fault state |
| `stable_timestep(solver)` | $\infty$ for implicit schemes; the CFL bound for explicit ones |

Stage 1 ships **one** implementation, `QuasiStatic` (backward Euler: no inertia,
$\mathbf v = (\mathbf u - \mathbf u_n)/\Delta t$ after the step). The table is written down
now so that the inertia stage adds a class rather than rewriting the solver; no stub or
reserved branch ships before it is needed (Charter §5).

The inertia stage adds `Newmark(beta, gamma)`:

- **implicit** ($\beta = \tfrac14,\ \gamma = \tfrac12$, unconditionally stable): `residual_terms`
  returns $F_0 \mathrel{+}= \rho\,(\mathbf u - \tilde{\mathbf u})/(\beta\Delta t^2)$ with the
  predictor $\tilde{\mathbf u}$ as an auxiliary field and $g_0 = \rho/(\beta\Delta t^2)\,\mathbf I$.
  This is a pure symbolic addition through the existing JIT, and it is the scheme for
  the slow-to-fast transition of a cycle model, where an explicit step is wasteful.
- **explicit central difference** ($\beta = 0,\ \gamma = \tfrac12$): no SNES solve. Each step
  evaluates the internal-force residual through the DM (the same compiled $F_1$), divides
  by the **lumped mass** and updates $\mathbf v_{n+1/2}$, $\mathbf u_{n+1}$. Essential
  conditions are imposed through the section, as in a solve. `stable_timestep` returns
  $C\,h_{\min}/c_p$ with $c_p = \sqrt{(K + \tfrac43\mu)/\rho}$, $h_{\min}$ from the
  existing `mesh.cell_size()`.

**The lumped mass and the element.** Row-sum lumping of a P2 simplex gives zero vertex
masses on triangles and negative ones on tetrahedra, so explicit stepping needs P1
simplices or Q1 quads/hexes (or HRZ lumping on P2, deferred). The quasi-static stages are
element-agnostic; the dynamic stage runs on P1/Q1. The TPV benchmarks are routinely run on
such meshes, so this costs nothing against the yardstick.

**Absorbing boundaries.** The Lysmer–Kuhlemeyer dashpot, a natural condition on the
displacement equation that reads the velocity field:
$\mathbf t = -\rho\,[c_p (\mathbf v\cdot\hat{\mathbf n})\hat{\mathbf n}
+ c_s(\mathbf v - (\mathbf v\cdot\hat{\mathbf n})\hat{\mathbf n})]$. A method
`add_absorbing_bc(boundary)` writing a boundary $F_0$; this is why `v` is a field from
the start. PML is out of scope.

**How the fault law changes between regimes** (decision 1): it does not change; its
solution procedure does. The law $\tau(V, \sigma_n, \theta)$ is the same object in both.
Quasi-statically (and with implicit Newmark) it is assembled into the global Newton
solve with its symbolic tangent, as today. With explicit stepping, it is solved **per split
node**: the trial velocities from the unconstrained update give the traction that would
lock the pair; where that exceeds the strength, a scalar Newton solve on
$\tau(V)$ at that node (using the existing `dtau_dV`) sets the slip rate. This is the
classical traction-at-split-nodes scheme, which is what the split-node representation is
for; no global solve, no Lagrange multiplier.

## 4. Faults in displacement form

The pair transform, no-opening constraint, frame, normals and reaction-fed normal stress
are reused as they are: the jump of $\mathbf u$ is slip $D$, not slip rate.

- **Prescribed slip** (Okada, Savage–Prescott): the datum on the jump row *is* $D$.
  This is simpler than the velocity form, not harder.
- **Friction, quasi-statically**: the law is expressed in $V = (D - D_n)/\Delta t$, with
  tangent $\partial\tau/\partial D = (1/\Delta t)\,\partial\tau/\partial V$. The assembler
  needs one new per-node quantity, $D_n$, stored beside $\theta$ in the fault state. That is
  a change in `utilities/fault_contact.py` (the interface layer), not in the generic
  solvers.
- **State evolution**: `update_fault_state` already integrates ageing exactly for a
  piecewise-constant $V$; in displacement form it takes the step's $V$ as defined above.
- **Stress history next to the fault**: no transport (small strain, section 5), so no
  trace can read across the slit and the reason the tracing flavours are refused on split
  meshes (#871) does not arise.
- **Mesh quality (#1352, open).** Snapping in `add_fault` can invert or flatten cells and
  leave the fault welded. For rupture this is worse than for flow: one flattened cell
  sets the explicit timestep. The benchmarks use conforming meshes with the fault as an
  internal surface (the submesh-surface entry path), not snapping; the solver refuses to
  step when a split fault has unpaired nodes (`warn_unpaired_split_faults` becomes an error
  here) and reports the cell that sets `stable_timestep`.

## 5. Scaling, small strain, and the history store

**Scaling** (decision 2). Use the existing `set_reference_quantities`; no new mechanism.
The natural set is a length $L$ (fault or domain size), a modulus $\mu$ (stress scale) and
a time: the Maxwell time $\eta/\mu$ for viscoelastic cycle work, or the shear-wave transit
$L/c_s$ (equivalently, give the density) for rupture. All three are derived through the
units system's dimensional analysis; nothing elastic-specific is hard-wired. Two checks
belong to stage 1: that a modulus given as a reference quantity produces a stress scale
of order one, and that a cycle model (seconds of rupture, centuries of interseismic loading)
keeps its time steps representable, which it does in floating point at any scale choice.

**Small strain only** (decision 3). Fixed mesh, linearised strain, no geometric stiffness.
Earthquake rupture and the cycle benchmarks are small-strain problems; large deformation
in underworld3 belongs to the Stokes/VEP path with mesh motion, which exists. An
incremental (updated-Lagrangian) displacement solver would duplicate it. Revisit only if a
target problem needs finite rotation of a stressed body.

**Shared stress history** (decision 4). Yes: the same `_StressHistoryMixin`, the same DDt
classes, the same commit hooks. One correction to the brief's premise: no existing flavour
is quite right.

- `stress_transport="none"` exists, but stores the history on the nodal grid (an
  `EulerianSUPG` with transport off), which reintroduces an interpolation per step.
- The integration-point flavour holds the history at the quadrature points but round-trips
  every commit through a nodal snapshot by L2 projection (needed for its trace-back); with
  no transport that projection is pure error, accumulated over thousands of loading steps.
- `Lagrangian_Swarm` with `proxy_location="integration_points"` (the path fixed this week)
  with particles held at the quadrature points is the closest fit.

Recommendation: a no-transport quadrature-point store that commits the flux evaluated at
the points with no projection, reached either through `Lagrangian_Swarm` with frozen
particles or as a no-trace mode of the integration-point flavour. Which one is settled by a
probe, with the acceptance test written first: uniaxial elastic loading in 1000 increments
reproduces the total-form stress to round-off.

## 6. Energy budget

Built in from the dynamic stage, as `solver.energy`, all through `uw.maths.Integral` and
boundary integrals (parallel-safe):

- kinetic $\tfrac12\int\rho\,|\mathbf v|^2$, strain $\tfrac12\int\boldsymbol\sigma:\boldsymbol\varepsilon_e$;
- work of boundary tractions and body forces;
- energy absorbed by the dashpots, $\int\!\int \rho(c_p v_n^2 + c_s |\mathbf v_t|^2)\,dA\,dt$;
- fault dissipation $\int\!\int \boldsymbol\tau\cdot\mathbf V\,dA\,dt$ on the fault trace;
- bulk viscous and plastic dissipation.

The balance closes to the integrator's error, and that closure is itself a test (a
conservation identity, Charter §8). Radiated energy is the absorbed flux plus the change
in kinetic and strain energy away from the fault.

## 7. Validation plan, in order

Each stage ships its benchmark and tests first. Tier B until hardened.

1. **Linear elasticity, static.** Manufactured solution (convergence order on P1 and P2);
   a pressurised thick-walled cylinder (Lamé); the 1000-increment total-vs-incremental
   identity above. Plane strain and 3-D.
2. **Prescribed slip, static.** 2-D infinite strike-slip (screw) dislocation,
   $u = \tfrac{D}{\pi}\arctan(\ldots)$; 3-D Okada rectangular fault, surface displacement.
3. **Viscoelastic relaxation.** Uniaxial Maxwell relaxation (closed form, BDF-1 and ETD-1);
   Savage–Prescott 2-D strike-slip over a Maxwell half-space, post-seismic surface velocity.
4. **Elastoplasticity.** Drucker–Prager under uniaxial / biaxial loading against the
   return-map closed form; a strip-footing limit load (Prandtl) as the yield-surface check.
5. **Quasi-static friction.** Block slider with rate-and-state (closed-form steady state and
   the velocity-step response); a 2-D quasi-dynamic cycle with radiation damping as the
   bridge to stage 6.
6. **Inertia.** Lamb's problem or a 1-D bar wave (speed and dispersion); the absorbing
   boundary's reflection coefficient at normal and oblique incidence; energy closure.
7. **Dynamic rupture.** SCEC/USGS TPV3 (slip-weakening, 3-D, homogeneous), TPV5
   (heterogeneous prestress), then TPV101/102 (rate-and-state). 2-D antiplane/in-plane
   variants first as the cheap smoke test.

## 8. Decisions, with recommendations

1. **Time integrator and the fault law across regimes.** Backward Euler quasi-static,
   implicit Newmark for slow-to-fast transitions, explicit central difference with lumped
   mass for rupture. One fault-law object; global Newton in the implicit schemes,
   per-split-node scalar solve in the explicit one. *Open for the maintainer*: whether a
   single run switches between implicit and explicit stepping (a full cycle in one model),
   or the dynamic stage starts from a quasi-static checkpoint. The interface allows both;
   switching mid-run is later work.
2. **Scaling.** Length, modulus, and the Maxwell or shear-wave time through
   `set_reference_quantities`; nothing new in the units system.
3. **Strain.** Small strain only.
4. **Shared stress history.** Shared, through a no-transport quadrature-point store chosen
   by probe (section 5).

## 9. Stages and what each touches

| Stage | New | Touched outside the new module |
|---|---|---|
| 1 Elastic, static | `SNES_Elasticity`, `QuasiStatic` | the quadrature-point store (ddt), possibly the VEP elastic limit |
| 2 Prescribed slip | tests, benchmarks | none (jump datum already exists) |
| 3 VE / power law | tests, benchmarks | none expected |
| 4 Plasticity | $\tau_{zz}$ history in 2-D, if chosen | constitutive models (additive) |
| 5 Friction | $D_n$ in fault state | `fault_contact.py` |
| 6 Inertia | `Newmark`, lumped mass, `add_absorbing_bc`, `energy` | none |
| 7 Rupture | split-node explicit fault solve | `fault_contact.py` |

Guides to update in the same change as each stage: the plasticity and nonlinear-solver
guides (stage 4), the fault guides (stages 5 and 7), and a new elasticity guide from
stage 1.
