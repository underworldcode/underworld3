# Elastic displacement solver: design

**Status**: Proposed (2026-12-09); revised 2026-12-10 after a check of every claim against the
code, with probes where a claim could be measured. For maintainer review. No solver code until
approved. Branch `feature/elastic-displacement-solver`.

## Goal

A displacement-formulation solid-mechanics solver for earthquake-cycle and rupture work:
quasi-static elasticity first, then Maxwell / power-law viscoelasticity and elastoplasticity,
then faults with prescribed and spontaneous slip, then inertia for dynamic rupture with
wave propagation (stress transfer and dynamic triggering, not seismic forward modelling).

The community yardstick is the set of capabilities, benchmarks and outputs PyLith users
expect. No PyLith code is used or transcribed: residuals and tangents come from the
symbolic constitutive route underworld3 already has, and faults use the existing
split-node method, not cohesive cells with Lagrange multipliers.

## 1. The constitutive library is shared, on four conditions

The isotropic viscous, viscoplastic and viscoelastic-plastic models read the solver's
kinematics through one hook, `Unknowns.E` (`ViscousFlowModel.grad_u` says so: the solver owns
the kinematics, and the thin sheet already hands them a projected in-plane strain rate).
With backward Euler (BDF-1) the Maxwell stress is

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

hands the same model an expression in its unknown $\mathbf u$. In the elastic limit
($\eta \to \infty$, $\eta_{ve} \to \mu\Delta t$) this is
$\boldsymbol\tau = \boldsymbol\tau^* + 2\mu\,\operatorname{dev}\Delta\boldsymbol\varepsilon$:
incremental Hooke's law, with $\Delta t$ cancelling. Maxwell, power law and the yield
machinery (`yield_mode`, the δ-soft-min, the consistent tangent) come along, because they
are written in terms of `E` and `E_eff`.

So the recommendation stands: **one constitutive library, no fork**. The check against the
code adds four conditions the solver must enforce.

1. **Small strain means no objective rate.** The models do not read the kinematics only
   through `E`. `objective_rate="upper_convected"` and `convected_step="deformation"` build
   $L = \nabla\mathbf u$ from `Unknowns.u` directly, and `"jaumann"` reads `Unknowns.W`. In
   displacement form that $L$ would be a displacement gradient. The solver refuses any
   objective rate other than `"none"`, and the log-conformation history.
2. **The strain rate carries the order of the history.** The BDF-$k$ stress solves
   $(c_0\boldsymbol\tau + \sum_{i\ge1} c_i\boldsymbol\tau_i)/(2\mu\Delta t) +
   \boldsymbol\tau/(2\eta) = \dot{\boldsymbol\varepsilon}$, so the strain rate it is given
   must be the same BDF-$k$ difference of the strain:
   $\dot{\boldsymbol\varepsilon} = \operatorname{dev}\left[c_0\boldsymbol\varepsilon(\mathbf u)
   + c_1\boldsymbol\varepsilon(\mathbf u_n) + c_2\boldsymbol\varepsilon(\mathbf u_{n-1})\right]/\Delta t$.
   With the first-order difference above and order 2, the elastic limit gives
   $c_0\boldsymbol\tau + c_1\boldsymbol\tau_n + c_2\boldsymbol\tau_{n-1} =
   2\mu\operatorname{dev}(\boldsymbol\varepsilon - \boldsymbol\varepsilon_n)$, which is not Hooke's
   law. Stages 1 to 5 run at order 1, and the solver refuses order 2. Order 2 needs
   $\mathbf u_{n-1}$ and the model's own coefficient atoms in `E`; it is added when a
   benchmark asks for it.
3. **BDF only, for now.** The exponential integrator forms its coefficients as floats, and
   when $x = \mu\Delta t/\eta < 10^{-12}$ it clamps them to $\alpha = \varphi = 1$. The ETD-1
   stress $\alpha\boldsymbol\tau^* + 2\eta(1-\alpha)\dot{\boldsymbol\varepsilon}$ is then
   $\boldsymbol\tau^*$: the strain increment carries no stress. Measured on the current
   code, a Maxwell element with $\mu = 1$, $\Delta t = 0.01$, $\dot\varepsilon_{xy} = \tfrac12$
   and no history gives $\tau_{xy} = 0.0100$ under BDF at $\eta = 10^6$ and $10^{30}$, and under
   ETD at $\eta = 10^6$; under ETD at $\eta = 10^{30}$ it gives $0$. Every purely elastic
   material ($\eta = \infty$) is in that regime, and so is a stiff viscoelastic one at
   rupture time steps ($\mu = 30$ GPa, $\eta = 10^{21}$ Pa s, $\Delta t = 1$ ms gives
   $x = 3\times10^{-14}$). Above the clamp, $1-\alpha$ loses digits to cancellation
   (relative error about $\epsilon_{\rm mach}/x$: five digits at $\eta = 10^{19}$ Pa s,
   $\Delta t = 0.01$ s, $x = 3\times10^{-11}$). The cure is in the model, not here: write the ETD-1 stress as
   $\alpha\boldsymbol\tau^* + 2\mu\Delta t\,\varphi\,\dot{\boldsymbol\varepsilon}$, since
   $2\eta(1-\alpha) = 2\mu\Delta t\,\varphi$, with $\varphi = (1-\alpha)/x$ formed by `expm1`.
   The displacement solver refuses `integrator="etd"` until the model does that.
4. **The pure-elastic limit is explicit.** Measured: `shear_viscosity_0 = sympy.oo` makes
   `ve_effective_viscosity` unwrap to `nan`. The model takes the limit $\mu\Delta t/c_0$ when
   $\eta$ is infinite, a small additive change to `ve_effective_viscosity` that Stokes can use
   too. It is not a parallel elastic model.

The transversely isotropic models are not yet on the hook: `TransverseIsotropicFlowModel.grad_u`
is `mesh.vector.strain_tensor(Unknowns.u)`, which in displacement form is a strain, not a
rate. On a thin sheet on a manifold it is also the full embedding gradient rather than the
projected in-plane rate. Changing it to `Unknowns.E` is one line, made when a stage first
needs an anisotropic material.

What the displacement solver adds that the incompressible models do not carry:

- the **volumetric stress**, $-p = K\,\operatorname{tr}\boldsymbol\varepsilon(\mathbf u)$, in
  total form. The bulk response is elastic and path-independent, so it needs no history, and
  it is the pressure a Drucker–Prager yield stress reads;
- the **deviatoric projection** of the strain increment, which an incompressible velocity
  solver never needed;
- an **initial stress** $\boldsymbol\sigma_0$ (a constant or a field) in the flux. Every
  rupture benchmark is posed as a prestress plus a perturbation (TPV3: 70 MPa shear on
  120 MPa normal), and a cycle model loads from a background state.

### Plane strain is exact with the 3-D deviator

The first draft split the 2-D strain with $\tfrac12\operatorname{tr}$ and bulk modulus
$\lambda + \mu$, and claimed this exact for Maxwell. It is exact only for linear
elasticity. Under Maxwell relaxation in plane strain the out-of-plane deviatoric stress
relaxes too, so the in-plane mean stress relaxes from $(\lambda+\mu)\operatorname{tr}\boldsymbol\varepsilon$
to $K\operatorname{tr}\boldsymbol\varepsilon$ with $K = \lambda + \tfrac23\mu$. The 2-D split
holds it at $(\lambda+\mu)\operatorname{tr}\boldsymbol\varepsilon$ for ever, 20 % too high at
$\nu = \tfrac14$.

The plain fix needs no extra history:

- use the **3-D deviator** in plane strain. `E` is the in-plane block of
  $\operatorname{dev}_3\Delta\boldsymbol\varepsilon/\Delta t$, which subtracts
  $\tfrac13\operatorname{tr}$ and is not traceless in 2-D. The volumetric stress takes
  $K = \lambda + \tfrac23\mu$;
- the 3-D deviator is traceless, and the isotropic models are linear in the history, so at
  every step $\tau_{zz} = -\operatorname{tr}\boldsymbol\tau_{\rm in}$ exactly. The 2×2 history
  already carries $\tau_{zz}$;
- the yield invariant needs $\tau_{zz}$, and the solver supplies it through
  `Unknowns.second_invariant`,
  $M_{II} = \sqrt{\tfrac12\left(M_{ij}M_{ij} + (\operatorname{tr}M)^2\right)}$. This is the
  thin sheet's hook with the thin sheet's formula: plane stress and plane strain share the
  algebra.

Linear elasticity, Maxwell, power law and the yield check are then exact in plane strain.
This replaces the first draft's choice between accepting the approximation and carrying
$\tau_{zz}$ as an extra scalar.

**Units.** The rate is in s⁻¹, so the model's units checks pass without special cases. A
plain `ViscousFlowModel` fed the strain itself would be linear elasticity by the
correspondence principle, but its modulus would carry Pa·s; that shortcut is rejected.

## 2. Class layout

A new module `systems/elasticity.py`, class `SNES_Elasticity`, exported as
`uw.systems.Elasticity`. The thin sheet is the precedent: a vector problem on
`SNES_Vector` with the stress-history mixin and an `_Unknowns` that owns the kinematics.
Rotated constraints and split-node faults compose with it.

```text
SNES_Elasticity(_StressHistoryMixin, _ConstitutiveModelStateMixin, SNES_Vector)
    _Unknowns(SNES_Vector._Unknowns)    u setter defines E = dev3[eps(u) - eps(u_n)] / dt
                                        (in-plane block in 2-D), Einv2, and
                                        second_invariant (plane strain); L stays grad u,
                                        which the Newton tangent differentiates against
    displacement (u)                    the unknown
    velocity (v)                        solver-owned MeshVariable, from the start
    displacement_old (u_n)              solver-owned, the start-of-step state
    bulk_modulus                        expression, volumetric stress K tr eps(u)
    initial_stress                      expression, sigma_0 in the flux (default zero)
    pressure                            expression, -K tr eps(u), for pressure-dependent yield
    density                             expression, enters only with inertia
    integrator                          a TimeIntegrator (section 3)
    constitutive_model                  isotropic deviatoric models: Viscous, VP, VEP,
                                        MultiMaterial; BDF, order 1, objective_rate "none"
    add_dirichlet_bc / add_natural_bc / add_rotated_freeslip_bc / add_fault_bc   inherited
    solve(timestep)                     one step of the integrator
    stress, strain                      diagnostics (projections)
    energy                              the energy budget (section 6)
```

Nothing in `cython/petsc_generic_snes_solvers.pyx` changes. `add_rotated_freeslip_bc` and
`add_fault_bc` live on `SolverBaseClass` already, and the rotated solve indexes field 0,
which is the displacement here. The residual is the plain vector form
$F_1 = \boldsymbol\sigma_0 + K\operatorname{tr}\boldsymbol\varepsilon(\mathbf u)\,\mathbf I
+ \boldsymbol\tau$, $F_0 = -\mathbf f$ (plus inertia, section 3).

The order of the end-of-step work matters: the history commit evaluates the flux, which
reads $\mathbf u_n$, so it runs before $\mathbf u_n \leftarrow \mathbf u$.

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
| `correct(solver, dt)` | commit the stress history; then update `u_n`, `v` (and `a`); fault state |
| `stable_timestep(solver)` | $\infty$ for implicit schemes; the stability bound for explicit ones |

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
  conditions are imposed through the section, as in a solve.

**The stable step.** $C\,h_{\min}/c_p$ with $c_p = \sqrt{(K + \tfrac43\mu)/\rho}$ is a cheap
bound, but only if $h_{\min}$ is the smallest altitude of the worst cell. Check what
`mesh.cell_size()` returns before relying on it: a mean size overestimates the stable step
on a sliver. The exact limit is $\Delta t \le 2/\omega_{\max}$ of $\mathbf M_L^{-1}\mathbf K$,
and a few power iterations of the same compiled residual give $\omega_{\max}$ for the
actual mesh. `stable_timestep` uses that, and reports the cell that sets it.

**The lumped mass and the element.** Row-sum lumping of a P2 simplex gives zero vertex
masses on triangles and negative ones on tetrahedra, so explicit stepping excludes P2
simplices (HRZ lumping on them is deferred). Tensor-product elements lump positively to
second order: the row sums are products of the 1-D weights $\tfrac16, \tfrac46, \tfrac16$,
so Q2 quads and hexes are allowed alongside P1 simplices and Q1. The quasi-static stages are
element-agnostic. A model that runs quasi-statically and then ruptures from a checkpoint
should use an element the explicit stage accepts from the start, so the restart needs no
transfer between discretisations. The TPV benchmarks are routinely run on such meshes.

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
$\tau(V)$ at that node (using the existing `dtau_dV`) sets the slip rate. A slip-weakening
law needs no Newton solve there: its strength does not depend on $V$. This is the classical
traction-at-split-nodes scheme, which is what the split-node representation is for; no
global solve, no Lagrange multiplier. The assembler already holds the fault area per pair
node (its lumped trace mass); the scheme also needs the two nodes' lumped volume masses.

## 4. Faults in displacement form

The pair transform, no-opening constraint, frame, normals and reaction-fed normal stress
are reused as they are: the jump of $\mathbf u$ is slip $D$, not slip rate.

- **Prescribed slip** (Okada, Savage–Prescott) is a datum on the slip row, and **that datum
  does not exist yet**. Only the jump-normal row is constrained (to zero, no opening); the
  slip row is left free, and `rotated_bc.py` records a datum on it as future work. Stage 2
  adds it, and a nonzero jump-normal datum for an opening dislocation. That is a change in
  `utilities/rotated_bc.py`, the rotated free-slip path. It is not the generic SNES, but it
  is solver-critical, so stage 2 benchmarks rotated free-slip and the existing fault tests
  before and after. Essential conditions on both sides of the fault are not a substitute:
  they prescribe both sides, not the jump.
- **Friction, quasi-statically**: the law is expressed in $V = (D - D_n)/\Delta t$, with
  tangent $\partial\tau/\partial D = (1/\Delta t)\,\partial\tau/\partial V$. Today the
  interface assembler's `_nodal_slip` returns the jump of the unknown, and `residual_add`,
  `tangent` and `update_fault_state` all read it as $V$. In displacement form each needs
  $D_n$ (one new per-node value, stored beside $\theta$) and $\Delta t$, and the tangent takes
  the factor $1/\Delta t$. These are changes in `utilities/fault_contact.py`, the interface
  layer, not in the generic solvers.
- **State evolution**: `update_fault_state` integrates the ageing law exactly for a
  piecewise-constant $V$; in displacement form it takes the step's $V$ as defined above.
  It integrates only the ageing law. A slip-weakening law (TPV3, TPV5) is a law in the
  cumulative slip, which fits the state slot with a different evolution
  ($\dot\theta = |V|$). So stage 7 makes the evolution a property of the law.
- **Prestress on the fault**: with an initial stress the law's normal stress is
  $\hat{\mathbf n}\cdot\boldsymbol\sigma_0\cdot\hat{\mathbf n}$ plus the reaction-fed
  increment, and the shear traction likewise. The reaction feed reads only the increment.
- **Stress history next to the fault**: no transport (small strain, section 5), so no
  trace can read across the slit, and the reason the tracing flavours are refused on split
  meshes (#871) does not arise.
- **Antiplane problems are not representable** by a plane-strain solver. The 2-D screw
  dislocation, the 2-D Savage–Prescott problem and the SEAS BP1 cycle benchmark have a
  single out-of-plane displacement $u_z(x, y)$, a scalar. The fault pairing and the
  constitutive tensors are in-plane. See decision 5.
- **Mesh quality (#1352, open).** Snapping in `add_fault` can invert or flatten cells and
  leave the fault welded. For rupture this is worse than for flow: one flattened cell
  sets the explicit timestep. The benchmarks use conforming meshes with the fault as an
  internal surface (the submesh-surface entry path), not snapping; the solver refuses to
  step when a split fault has unpaired nodes (`warn_unpaired_split_faults` becomes an error
  here) and reports the cell that sets `stable_timestep`.

## 5. Scaling, small strain, and the history store

**Scaling** (decision 2). Use the existing `set_reference_quantities`, which takes named
quantities of any dimension; no new mechanism.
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

**Shared stress history** (decision 4). Yes: the same `_StressHistoryMixin`, the same
prepare / advance / commit hooks. But no existing store holds what the weak form used.
The incremental form is exact only if the history read at an integration point is the
stress the previous solve formed at that point. Every existing commit passes through a
projection instead:

- **The grid store** (`stress_transport="none"`, an `EulerianSUPG` with transport off)
  commits by a Galerkin projection, with zero smoothing, onto a continuous field of degree
  one below the displacement. For linear increments the projections telescope, so this is a
  fixed $O(h^k)$ bias, not a drift. But the weak form reads $P\boldsymbol\sigma$, not
  $\boldsymbol\sigma$, so the incremental solution differs from the one-shot one. At yield,
  the projected stress is not on the yield surface at the points. On P1 the store's degree
  is 0.
- **The integration-point flavour** holds the history at the points but commits through a
  projection onto a nodal snapshot, which its trace-back needs: the same bias.
- **`Lagrangian_Swarm` with `proxy_location="integration_points"`**, the first draft's
  choice, commits by `uw.function.evaluate` of the flux at the particles. `evaluate` resolves
  every derivative by an L2 projection onto a continuous field. Measured: on a P2 field at
  $h = 1/8$, `evaluate` of $\partial u_x/\partial x$ at the integration points differs from
  the element's own gradient there by $2.3\times10^{-2}$, against a gradient of size 3.0
  (0.75 %). The swarm also needs `step_averaging=1`: the default 2 stores half the old value
  with half the new, which loses half of every increment. Its particles must sit on the
  mesh rule, and it pays for migration.
- An L2 projection whose target is an `IntegrationPointVariable` would be exact, since the
  delta element's mass matrix is diagonal. Measured: `uw.systems.Projection` does not build
  the delta element for such a target. Its solve ends with a shape error in
  `SNES_Scalar.solve`, copying a nodal solution into the integration-point variable. That is
  the generic solver, which this work does not touch.

**Recommendation**: a new no-transport history flavour in `systems/ddt.py`. Its slots are
`IntegrationPointVariable`s on the mesh rule, which the weak form reads directly. Its
commit evaluates the flux at the integration points with each element's own gradients: one
assembly of the delta-element residual, divided by its diagonal mass
$w_q\lvert J\rvert$. There is no solve, no projection and no particle, so the commit is exact
to round-off. It lives in new code, not in the generic solvers. With no transport, nothing
reads across a fault's slit. That assembly is not built yet: it is the first piece of stage
1, and the acceptance test below decides whether it works.

**The acceptance test is written first, and it must be able to fail.** Uniform uniaxial
loading cannot discriminate: every store reproduces a uniform field exactly. Load a
spatially varying field that lies outside the history space, either the Lamé cylinder or a
manufactured field, in 1000 increments, and compare with the one-shot solve. The
displacement and the integration-point stress must agree to round-off. A tier-C
characterisation runs the grid store through the same test and records its bias, which
shows that the test detects one.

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
   a pressurised thick-walled cylinder (Lamé); the 1000-increment total-against-incremental
   identity on a non-uniform field (section 5). Plane strain and 3-D.
2. **Prescribed slip, static.** Needs the slip-row datum (section 4). The plane-strain edge
   dislocation and a dip-slip fault in a half-space (closed forms); the 3-D Okada
   rectangular fault, surface displacement. The 2-D screw dislocation waits on decision 5.
3. **Viscoelastic relaxation.** Plane-strain and 3-D Maxwell relaxation under fixed strain
   (closed form in $K$ and $\mu$; the plane-strain case checks the 3-D deviator of
   section 1). Savage–Prescott over a Maxwell half-space, post-seismic surface velocity: an
   antiplane problem, run in 3-D (as PyLith does) or by decision 5.
4. **Elastoplasticity.** Drucker–Prager under uniaxial / biaxial loading against the
   return-map closed form, in plane strain and 3-D; a strip-footing limit load (Prandtl) as
   the yield-surface check.
5. **Quasi-static friction.** Block slider with rate-and-state (closed-form steady state and
   the velocity-step response); then the SEAS community cycle benchmark, BP3 (plane strain,
   dipping fault, quasi-dynamic with radiation damping) or BP1 (antiplane, by decision 5),
   as the bridge to stage 6.
6. **Inertia.** Lamb's problem or a 1-D bar wave (speed and dispersion); the absorbing
   boundary's reflection coefficient at normal and oblique incidence; energy closure.
7. **Dynamic rupture.** SCEC/USGS TPV3 (slip-weakening, 3-D, homogeneous), TPV5
   (heterogeneous prestress), then TPV101/102 (rate-and-state, ageing law). 2-D in-plane
   variants first as the cheap smoke test, and antiplane ones if decision 5 provides them.

## 8. Decisions, with recommendations

1. **Time integrator and the fault law across regimes.** Backward Euler quasi-static,
   implicit Newmark for slow-to-fast transitions, explicit central difference with lumped
   mass for rupture. One fault-law object; global Newton in the implicit schemes,
   per-split-node solve in the explicit one. *Open for the maintainer*: whether a
   single run switches between implicit and explicit stepping (a full cycle in one model),
   or the dynamic stage starts from a quasi-static checkpoint. Recommended: restart from a
   checkpoint, on an element both stages accept (section 3). The time steps differ by ten or
   more orders of magnitude, and the explicit stage constrains the element. The interface
   allows switching later.
2. **Scaling.** Length, modulus, and the Maxwell or shear-wave time through
   `set_reference_quantities`; nothing new in the units system.
3. **Strain.** Small strain only, so objective rates are refused.
4. **Shared stress history.** Shared hooks, with a new no-transport integration-point store
   whose commit is exact (section 5).
5. **Antiplane problems.** *Open for the maintainer.* (a) Run them in 3-D, a slab one cell
   thick with in-plane motion constrained. This needs no new code, but needs a 3-D fault
   surface. (b) An antiplane mode: a scalar $u_z$ with a vector shear stress. That is new code
   in shared layers: a vector-stress path through the constitutive models, and scalar pair
   blocks in the fault layer. (c) Use in-plane analogues only: the edge dislocation, SEAS BP3
   and 2-D in-plane rupture. Recommended: (c) for the 2-D ladder and (a) for Savage–Prescott,
   with (b) only if cheap 2-D antiplane rupture runs become a need.
6. **Integrator and order.** BDF-1 only through stage 5 (section 1, conditions 2 and 3). ETD
   is refused until its stress is written without cancellation; that fix belongs to the
   constitutive models, not to this solver.

## 9. Stages and what each touches

| Stage | New | Touched outside the new module |
|---|---|---|
| 1 Elastic, static | `SNES_Elasticity`, `QuasiStatic`, the integration-point store (`ddt.py`) | `ve_effective_viscosity` (the $\eta = \infty$ limit) |
| 2 Prescribed slip | tests, benchmarks | `rotated_bc.py`: a datum on the slip row (and on the jump-normal row); benchmarked |
| 3 VE / power law | tests, benchmarks | none expected |
| 4 Plasticity | tests, benchmarks | none expected (the plane-strain invariant is the solver's hook) |
| 5 Friction | $D_n$ and $\Delta t$ in the interface assembler | `fault_contact.py` |
| 6 Inertia | `Newmark`, lumped mass, `add_absorbing_bc`, `energy` | none |
| 7 Rupture | split-node explicit fault solve, slip-weakening law | `fault_contact.py` (state evolution per law) |

An anisotropic material at any stage adds the one-line `TransverseIsotropicFlowModel.grad_u`
change (section 1).

Guides to update in the same change as each stage: the plasticity and nonlinear-solver
guides (stage 4), the fault guides (stages 2, 5 and 7), and a new elasticity guide from
stage 1.
