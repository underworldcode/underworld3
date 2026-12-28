---
name: elasticity
description: How to set up a static linear-elastic problem in displacement form with uw.systems.Elasticity and the solid-mechanics laws (uw.constitutive_models.solid, written in strain, separate from the flow laws). Covers the plane-strain convention (3-D bulk modulus, 3-D deviator), the traction sign of add_natural_bc (minus the traction), initial stress, units through set_reference_quantities (a length, a modulus and a time), the mixed displacement-pressure form uw.systems.Elasticity_Mixed for nearly incompressible materials, Maxwell viscoelasticity (the first law with state, stepped with solve(timestep=...)), the gravity restoring traction of a displaced surface or interface (add_gravity_restoring_bc), power-law creep (PowerLawViscoelastic, on a pointwise implicit solve), elastoplasticity (ElastoPlastic: J2 or Drucker-Prager with hardening, a closed-form radial return), and what is not there yet (faults). Reach for THIS before writing an elastic or earthquake-cycle model; the design and the stage plan are in docs/developer/design/ELASTIC_DISPLACEMENT_SOLVER_2026-12.md.
families: [Elasticity, Elasticity_Mixed, LinearElastic, MaxwellViscoelastic, PowerLawViscoelastic, ElastoPlastic]
kind: guide
---

# Elasticity

`uw.systems.Elasticity` solves total equilibrium for the **displacement**
$\mathbf u$ in small strain on a fixed mesh:

$$
\nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0, \qquad
\boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau, \qquad
p = -K\operatorname{tr}\boldsymbol\varepsilon .
$$

This is the **displacement form**: the pressure is eliminated, and the problem is
a vector Poisson problem with no Schur complement. A purely elastic problem is
linear: one Newton step, with no time step, its linear solve iterative (GMRES with
algebraic multigrid by default). The solver's tolerance defaults to 1e-6 (at the
solvers' shared 1e-4 the solver error on Lamé's cylinder exceeded the P2
discretisation error). It is relative to the loads: a solve has converged only when
its residual meets it or is at round-off, not when Newton's step is small or the
residual is small in the model's units. PETSc's `snes_stol`, `snes_atol` and `ksp_atol` are zero unless
you set them (`ksp_atol` after the tolerance, which sets it back to zero).

```python
solver = uw.systems.Elasticity(mesh, degree=2)
solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
solver.constitutive_model.Parameters.shear_modulus = 30.0e9      # mu, Pa
solver.constitutive_model.Parameters.bulk_modulus = 50.0e9       # K, Pa
solver.bodyforce = [0.0, -rho * g]
solver.add_essential_bc([0.0, 0.0], "Bottom")
solver.solve()
```

These plain numbers are SI only in a model **without** reference quantities. In
a model with them a plain number is a model-unit value, so `30.0e9` pasted into a
scaled model is 3e10 times the reference modulus, with no error; give moduli as
quantities there (see Units).

## The laws are a family of their own

The laws of this solver live in `uw.constitutive_models.solid` and are written in
**strain**. The flow laws (`ViscousFlowModel`, `ViscoElasticPlasticFlowModel`, ...)
are written in strain rate. `Elasticity` refuses a flow law, and a flow solver
refuses a solid law: the strain read in the other's place would be the wrong
quantity, not a different model.

`LinearElastic` takes the shear modulus $\mu$ and the bulk modulus $K$. Lamé's
$\lambda$, Poisson's ratio and Young's modulus are read-only views of them. A law
returns the deviatoric stress $\boldsymbol\tau = 2\mu\operatorname{dev}\boldsymbol\varepsilon$
as its `flux`, and the solver adds the volumetric part. A modulus given with units
must be a pressure; a value in Pa s (a viscosity) is refused when it is set.

## Plane strain

A 2-D problem is plane strain. The deviator is the 3-D one in 2-D as well,
$\operatorname{dev}\boldsymbol\varepsilon = \boldsymbol\varepsilon -
\tfrac13\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I$, and $K$ is the 3-D bulk
modulus, $\lambda + \tfrac23\mu$. The in-plane stress is then exactly
$\lambda\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I + 2\mu\boldsymbol\varepsilon$, and
$\sigma_{zz} = \lambda\operatorname{tr}\boldsymbol\varepsilon$. Do not give the 2-D bulk
modulus $\lambda + \mu$.

## Boundary conditions: the traction sign

`add_essential_bc` prescribes displacement components, with `None` for a free one
(a roller is `[0.0, None]`); `add_rotated_freeslip_bc` is free slip on a curved or
oblique wall. `add_nitsche_bc` is refused on this solver: the vector solvers'
Nitsche term is built from the law's flux, which for a solid law is the
deviatoric stress only. `add_natural_bc` takes the **boundary term of the
residual, which is minus the traction**, $-\boldsymbol\sigma\cdot\hat{\mathbf n}$, with
$\hat{\mathbf n}$ the outward normal. So a pressure $p$ acting on a boundary is
`p * n`. In the bore of Lamé's cylinder, where the outward normal is
$-\hat{\mathbf r}$, the pressure is `-p * r_hat`. This is the convention of every
underworld3 vector solver whose flux is the stress; the tests pin it with an
affine patch test, where a traction of the wrong sign moves the solution by its
own size.

Some displacement condition is required. With none (tractions alone) the
rigid-body motions are undetermined, and the solve is refused; a condition that
fixes some rigid motions and not others (rollers on one wall only) is not
detected. `add_fault_bc` is refused: its law is viscous, written for a velocity.

## Initial stress

`solver.initial_stress` is $\boldsymbol\sigma_0$, a symmetric matrix of numbers or
expressions. It is part of the stress, so a body whose initial stress is not
balanced by its boundary tractions and body force deforms until it is. A rupture
problem is posed this way: a prestress, and a perturbation. A prestress in
equilibrium with its loads (lithostatic under gravity, or balanced by its face
tractions, or confined by its constraints) leaves the body at rest, and the
solve converges: where the loads cancel, the convergence target is floored at
the residual's round-off rather than at their vanishing sum, on the classic route
and on the rotated free-slip route alike. The round-off is read from the loads at
rest with the constrained rows included, since a confining stress on rollers acts
only there. A perturbation on such a prestress, a rupture problem's load, is
solved to the solver's tolerance relative to itself.

## Units

Give three reference quantities: a **length** (the domain or fault size), a
**modulus** (it sets the stress scale) and a **time** (the Maxwell time for
relaxation, or the shear-wave transit time for dynamics; a static problem needs
one only to close the scales):

```python
uw.get_default_model().set_reference_quantities(
    domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
    loading_time=uw.quantity(1, "kyr"))
u = uw.discretisation.MeshVariable("u", mesh, mesh.dim, degree=2, units="m")
solver = uw.systems.Elasticity(mesh, displacementField=u)
solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
solver.constitutive_model.Parameters.shear_modulus = uw.quantity(30, "GPa")
solver.constitutive_model.Parameters.bulk_modulus = uw.quantity(50, "GPa")
solver.initial_stress = [[uw.quantity(-100, "MPa"), 0], [0, uw.quantity(-100, "MPa")]]
```

A displacement field you pass needs units, as above, to read in metres. The solver's
own field, when you pass none, is in metres in a model with reference quantities.
Give loads and moduli units too. With reference quantities and a displacement in metres, a
plain nonzero number for a body force or an initial stress is refused as
ambiguous, and so is a modulus given as a quantity without units. A modulus
given as a **plain number** is accepted and read in model units, as every
underworld3 parameter is: `shear_modulus = 30.0e9` is then 3e10 reference
moduli, not 30 GPa. A value of
the wrong dimension (a modulus in Pa s, an initial stress in Pa s, a body force
in Pa) is refused in either mode. A displacement solved this way equals the SI
one to the solver's tolerance (`tests/test_1402_elasticity_units.py`).

## What is validated

`tests/test_1400_solid_laws.py`, `tests/test_1401_elasticity_static.py`,
`tests/test_1402_elasticity_units.py`: affine patch tests (exact), Lamé's cylinder
and a manufactured solution against their closed forms (second order at P1;
third order at P2 on a box, second on the polygonal boundary of the cylinder), an
initial stress relaxing to its closed-form strain, and the SI and scaled solves
agreeing. `tests/test_1403_elasticity_mixed.py`: the mixed form's traction patch
(exact, pressure included), Lamé's cylinder at $\nu = 1/4$ and $0.4999$ in one Newton
step, its identity with the displacement form at $\lambda = K/\mu$, and its refusals.

## The mixed form, for a nearly incompressible material

`uw.systems.Elasticity_Mixed` carries the pressure as an unknown, on the
saddle-point solver, with the compressible constraint row

$$
K\left(\operatorname{tr}\boldsymbol\varepsilon - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right)
+ P = 0, \qquad P = p - \lambda\mu\nabla\cdot\mathbf u ,
$$

with $P$ the mechanical pressure ($p$ itself at the default penalty $\lambda = 0$).
The row is written in stress, so its residual weighs in the convergence test like
the momentum rows'; the pressure preconditioner is $(1 + K/\mu)M$, the Schur
complement's scale for it.
It does not lock as $K/\mu$ grows: on Lamé's cylinder at $\nu = 0.4999$ its error is
that of $\nu = 1/4$. Use it once a material relaxes or yields, where the effective
Poisson ratio tends to one half. Its laws, loads, initial stress and boundary
conditions are the displacement form's; it takes P2–P1 (Taylor–Hood) by default.
A linear problem takes one Newton step when the inner solves are exact; with the
inexact inner solves a nearly incompressible problem may take two or three, and the
displacement is within the tolerance (a confined column at $K/\mu = 5000$ at a
tolerance of 1e-4: 1.2e-6). The penalty is checked against the moduli at every
solve: negative, or above $K/\mu$, it is refused where both are numbers.

```python
solver = uw.systems.Elasticity_Mixed(mesh, degree=2)
solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
solver.constitutive_model.Parameters.shear_modulus = 1.0
solver.constitutive_model.Parameters.bulk_modulus = 1.0e4
```

The constraint row is the law's, so `constraints` is read-only. The pressure has no
null space (the constraint's $P$ term removes it), so `petsc_use_pressure_nullspace` is
refused; a rigid-body displacement basis, if a problem needs one (tractions
alone), is `petsc_velocity_nullspace_basis`, and a solve with no displacement
condition is then accepted; a pressure gauge is refused too. The penalty
moves the discrete solution between the two forms: at $\lambda = K/\mu$ the
multiplier vanishes and the solution is `Elasticity`'s on the same mesh. A penalty
above $K/\mu$ would change the sign of the row's $\operatorname{tr}\boldsymbol\varepsilon$
term and is refused where the moduli are numbers.

In 3-D, set a penalty where the displacement conditions allow a uniform dilation
$\mathbf u = c\,\mathbf x$, as rollers on three walls that meet at a corner do. A
dilation has no deviatoric strain, so at $\lambda = 0$ the displacement block is
singular. The problem is still well posed (the constraint row holds the volume), but
the preconditioner inverts that block, and the iterative solve stalls and warns that it
diverged. A linear elastic bar pulled along $x$ between such rollers stopped 5% off
after 24 s with no penalty, and took one linear iteration and 0.6 s at
$\lambda = 0.1$ or 1 (100 tetrahedra). `solver.penalty = 1.0` will do, or $K/\mu$ if
that is smaller. A wall held in every component, or rollers on two opposite walls,
exclude the dilation. So does plane strain, where in-plane dilation has a deviator.

## Laws with state: Maxwell viscoelasticity

`uw.constitutive_models.solid.MaxwellViscoelastic` adds a dashpot in series
with the shear spring: $\boldsymbol\tau = 2\mu(\mathbf e - \boldsymbol\varepsilon^v)$,
$\dot{\boldsymbol\varepsilon}^v = \boldsymbol\tau/2\eta$, the bulk elastic. The viscous
strain is the law's state, which the solver keeps at the integration points
(`solver.law_state["viscous_strain"]`). A step is `solver.solve(timestep=dt)`:
backward Euler, with $x = \Delta t\,\mu/\eta$, the stress over the step is
$2\mu(\mathbf e - \boldsymbol\varepsilon^v_n)/(1 + x)$, linear in the displacement (one
Newton step when the linear solve is exact), and after it the viscous strain is
updated at every point from that cell's own strain. A solve with no time step is
elastic and keeps the state; between steps `solver.stress` is the elastic stress
of the current state. Read it at the integration points, where the state is
exact (`evaluate_at_integration_points` in
`underworld3.systems._integration_point_state`): `uw.function.evaluate` projects
the strain onto a continuous field first, which near a fixed corner moved the
stress by 11% of its largest value. A step is a positive, finite quantity of
time (a plain number only without reference quantities); a step that does not
converge raises, and the displacement, the pressure and the state are as they were
before it, so a smaller load or step can be tried at once. Giving a solver the law
it holds keeps the state; a new law starts from zero; a law held by another solver is
refused. Inside `model.step` the solve records the step length, and the state
update is an event of its own, whose adjoint the transcript walk does not
differentiate.

```python
solver = uw.systems.Elasticity_Mixed(mesh)
solver.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
law = solver.constitutive_model
law.Parameters.shear_modulus = uw.quantity(30, "GPa")
law.Parameters.bulk_modulus = uw.quantity(50, "GPa")
law.Parameters.shear_viscosity = uw.quantity(1.0e19, "Pa*s")
solver.solve()                                   # the elastic response
for step in range(n):
    solver.solve(timestep=uw.quantity(10, "year"))
```

**Order in time.** `law.order = 1` (the default) is backward Euler: stable at
any step and relaxing to the right state, but first order, so the transient is
accurate only for $\Delta t \ll \tau_M$ (after one Maxwell time a fixed strain's
stress is 0.5% off at $\Delta t = 0.01\tau_M$, 4.8% at $0.1\tau_M$, 36% in one step
of $\tau_M$). `law.order = 2` is BDF2 on the viscous strain, with variable steps:
second order for a load that is smooth in time, and stable at any step. Its
first step, and any step $1 + \sqrt2$ or more times the one before (where
variable-step BDF2 is not zero-stable), is a backward-Euler step; the
transcript's `state_update` event records the order each step took. A run whose
step ratio keeps crossing that bound falls back to first order; near the bound
the scheme is stable but amplifies a disturbance of its history for a while
(27 times at a ratio of 2.41, against 5 at 2). Use order 2 for transients, and:

- **where the load jumps or its rate changes**, call `solver.reset_step_history()`
  before the next step. BDF2's history carries the old rate: after a jump the run
  drops to first order (measured 1.03 to 1.20) unless the step after it is a
  backward-Euler step, which the reset makes it (back to 2.0); and in the stiff
  limit ($x \gg 1$) a change of rate makes the stress overshoot for one step, to
  minus half the previous viscous stress.
- **after a restart from a checkpoint**, set `solver.previous_time_step` to the
  last step's length, which the files do not hold; left unset, the first step
  is backward Euler (3.7% off the uninterrupted run, measured). An in-memory
  snapshot (`model.save_state`) carries it with the solver's step state.

**Checked against the flow solver's viscoelasticity.** The Maxwell shear box
of `test_1051`, run by `Stokes` with `ViscoElasticPlasticFlowModel` (a velocity
and a stress history) and by `Elasticity_Mixed` with `MaxwellViscoelastic` (a
displacement and a viscous strain): with backward Euler the two are the same
recurrence and agree to 2e-11. At order 2 this path is the textbook variable-step
BDF2 recurrence at every step (to 1e-9). The flow path agrees on the first,
backward-Euler, step and leaves the recurrence at its first BDF2 step (its second
step's stress is 21/121 against 31/176); it is still second order, but its error
on the shear box is about 7 times this one's. That is a question for the flow
path, reported separately.

As it relaxes the material approaches a fluid of bulk modulus $K$, nearly
incompressible: give a relaxing law to `Elasticity_Mixed`. The displacement form
takes it with a warning. Validated against the continuous solutions (`tests/test_1406_viscoelastic_time_accuracy.py`:
a confined column under a constant load, whose deviatoric stress decays as
$e^{-t/\tau_c}$ with $\tau_c = \tau_M(1 + 4\mu/3K)$, converges at order 1 and 2;
the shear box against the flow solver's path) and against the discrete
recurrences (`tests/test_1405_maxwell_viscoelastic.py`), exact for a uniform
strain: under a fixed
strain the stress decays as $(1+x)^{-n}$ in plane strain and 3-D, in both forms;
a confined column under a constant load creeps step by step to its relaxed
strain $-q/K$, at $K/\mu = 1000$ too; a strain that varies in space relaxes point
by point with the step length changing between steps; a step in years with a
viscosity in Pa s gives the same relaxation.

## Power-law creep

`uw.constitutive_models.solid.PowerLawViscoelastic` is Maxwell with a power-law
dashpot, $\dot{\boldsymbol\varepsilon}^v = \boldsymbol\tau(\tau_{II}/\tau_0)^{n-1}/2\eta_0$:
`Parameters.shear_viscosity` is $\eta_0$, the viscosity at the reference stress
`Parameters.reference_stress`, $\tau_0$ (so the units are Pa s and Pa whatever the
exponent), and `law.stress_exponent` is $n$, a number (1, or 3 and above; it shapes
the compiled kernel). A step is a radial return: the stress is the trial stress
times the ratio $r$, the root of $r + g r^n = 1$, which `PowerLawRatio` solves at
each integration point by a short Newton loop in the kernel, with its derivative
from the implicit function theorem. So the solve on the displacement converges
as Newton should: on the shear box loaded a little more at each step, 4 iterations
a step at n = 3 and 5 to 7 at n = 5, against 11 to 20 and 50 to 55 with the ratio's
derivative dropped. A first step that imposes a large strain from rest is farther
from Newton's basin and takes 12 to 14. Orders 1 and 2 as for Maxwell; `n = 1` is
Maxwell.

The defaults are $n = 3$ and $\tau_0 = 1$. Set both: $\tau_0 = 1$ is a value in the
model's own numbers, and in a model with reference quantities, where a bare 1 is no
stress, the first solve refuses it. A $\tau_0$ with another dimension is refused when
it is set.

```python
solver.constitutive_model = uw.constitutive_models.solid.PowerLawViscoelastic
law = solver.constitutive_model
law.stress_exponent = 3.5
law.Parameters.shear_viscosity = uw.quantity(1.0e19, "Pa*s")   # at tau_0
law.Parameters.reference_stress = uw.quantity(1.0, "MPa")
```

**The coefficient is written in the second invariant**, not in uniaxial stress:
$\tau_{II} = \sqrt{\boldsymbol\tau:\boldsymbol\tau/2}$. A laboratory flow law is measured
in uniaxial tests, $\dot\varepsilon = A|\sigma|^n$ along the load. There
$\tau_{II} = |\sigma|/\sqrt 3$ and the deviator along the load is $2\sigma/3$, so

$$
\eta_0 = \frac{1}{3^{(n+1)/2}\,A\,\tau_0^{\,n-1}}
$$

for any chosen $\tau_0$ (at $n = 1$, the familiar $\eta = 1/3A$).

Tested so far (`tests/test_1409_power_law_creep.py`), against closed forms and
recurrences rather than a published creep benchmark:
- the ratio against the cubic's closed form over 20 decades, its derivative
  against a central difference;
- pure shear under constant tractions, creeping at the closed-form rate
  $\tau(\tau/\tau_0)^{n-1}/2\eta_0$ (both forms, both orders, n = 3 and 3.5, the
  step changing). Here the solution is shaped by the compiled stress; in the tests
  below the displacement is imposed, and what is checked is the state update and,
  through Newton's iteration count, the tangent;
- a 3-D bar under a uniaxial stress, creeping at the laboratory rate $A|\sigma|^n$
  through the conversion above, and at half of it across the load (n = 3 pulled, 3.5
  pushed);
- the stress in Pa in a units model, against the radial return;
- fixed strain stepped against the radial-return recurrence (n = 3 and 5, both
  forms, 2-D and 3-D, and BDF2);
- `n = 1` against Maxwell;
- relaxation at a fixed strain against the continuous solution,
  $\tau_{II} = \tau_i\,(1 + (n-1)x_i t)^{-1/(n-1)}$ with $x_i = (\mu/\eta_0)(\tau_i/\tau_0)^{n-1}$
  and $\tau_i$ the invariant at the start: order 0.96 with backward Euler and 2.03
  with BDF2 (n = 3, t = 0.3, 10 and 20 steps);
- in a units model, a $\tau_0$ of another dimension, or left at its default, refused;
- the shear box at a constant rate levelling at the steady stress
  $\tau_{II} = (2\eta_0\dot\varepsilon_{II}\,\tau_0^{n-1})^{1/n}$, with $\dot\varepsilon_{II}$
  the invariant of the deviatoric strain rate, at both orders.

The kernel's Newton loop is a GNU statement expression, which the JIT's compilers
(GCC, Clang) accept; a compiler without that extension would need the loop as a
helper in the JIT's preamble. The loop is printed wherever the ratio appears in a
kernel, not computed once and shared: the 3-D mixed form's Jacobian holds 282
copies at n = 3 and 816 at n = 3.5, and assembles in 1.1 and 1.7 times Maxwell's
time (measured on 1597 tetrahedra).

## Gravity on a fixed mesh: the restoring traction

In small strain the mesh does not move, but a displaced free surface or density
interface still carries the weight of the material moved across it.
`solver.add_gravity_restoring_bc(drho_g, boundary)` adds that weight, linearised:
$\mathbf t = -\Delta\rho\,g\,(\mathbf u\cdot\hat{\mathbf n})\hat{\mathbf n}$, with
$\Delta\rho$ the density below the boundary less the density above it (below in the
direction of gravity: the rock's density for a free surface, a positive contrast for
a stable interface). The coefficient is a weight per volume, in Pa/m. It reads the
displacement, so it is in the Jacobian too, and it holds a body against vertical
rigid motion as an inviscid substrate does. It is the incompressible (Winkler)
form, and it holds where the normal is along gravity (horizontal surfaces, or
concentric ones under radial gravity), not on a dipping interface.

The traction alone gives the response to a load. A reference (lithostatic) state
in `initial_stress` with the body force matters only for a law that reads the
total stress, and then the substrate boundary needs the reference weight
$\rho g H$ as a natural condition, or the body sinks. A relaxing body that is
nearly incompressible comes to isostatic support; a compressible one comes to a
nearby state, because the top's restoring traction counts the body's own
compression as material displaced: for a column on a substrate the relative
difference is $k_t k_b H/(M(k_t + k_b))$ ($M$ its uniaxial modulus; 3e-4 for a
10 km column of rock, 19% for the test's column at $K/\mu = 5/3$). On an internal
interface of the mixed form, use `p_continuous=False`: with a continuous pressure
the interface's displacement is first order.

```python
solver.add_natural_bc([0.0, q], "Top")                        # a load
solver.add_gravity_restoring_bc(rho_rock * g, "Top")          # the free surface
solver.add_gravity_restoring_bc((rho_mantle - rho_rock) * g, "Bottom")   # the substrate
```

Validated (`tests/test_1408_gravity_restoring_traction.py`): a column on an inviscid
substrate, restored on its top and base, at its closed form elastic (2-D and 3-D,
both forms) and stepped by Maxwell relaxation to its relaxed closed form, and
nearly incompressible to isostasy; a layer sheared along its restored top (the
traction is normal only); the same column in SI and in a scaled model; and a
plane-strain annulus under a pressure on its outer wall, against Lamé's solution
with the restoring traction there (second order, as the pressure alone).

## Elastoplasticity

`uw.constitutive_models.solid.ElastoPlastic` is J2 (von Mises) plasticity, or
Drucker-Prager with a friction angle, with linear isotropic hardening:
$\tau_{II} \le \tau_y = \max(C\cos\phi + P\sin\phi,\ 0) + H\bar\varepsilon^p$, with
$\tau_{II}$ the 3-D invariant (in plane strain it includes $\tau_{zz}$), $P$ the
pressure, positive in compression, and $\bar\varepsilon^p$ the accumulated plastic
strain. The plastic flow is deviatoric (isochoric; for Drucker-Prager, no
dilatancy), so the pressure is not changed by yielding. A step is a radial return
in closed form, $\Delta\bar\varepsilon^p = (T - \tau_y)/(2\mu + H)$ and
$\boldsymbol\tau = (1 - 2\mu\Delta\bar\varepsilon^p/T)\,\boldsymbol\tau^{\rm tr}$, and
its derivative, which the JIT takes, is the consistent tangent.

```python
solver = uw.systems.Elasticity_Mixed(mesh)
solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
law = solver.constitutive_model
law.Parameters.shear_modulus = uw.quantity(30.0, "GPa")
law.Parameters.bulk_modulus = uw.quantity(50.0, "GPa")
law.Parameters.cohesion = uw.quantity(20.0, "MPa")
law.Parameters.friction_angle = uw.quantity(30.0, "degree")   # a plain number is radians
law.Parameters.hardening_modulus = 0.0
for load in loads:
    ...                                             # set the step's load
    solver.solve(timestep=dt)                       # a step: the law yields
```

- **Defaults.** $C = 1$, $\phi = 0$ (J2) and $H = 0$ (perfectly plastic). Set the
  cohesion: 1 is a value in the model's own numbers, and in a model with reference
  quantities, where a bare 1 is no stress, the first solve refuses it. A cohesion or
  a hardening modulus with another dimension is refused when it is set. A plain
  number is accepted for the friction angle in such a model too: it is radians.
- **Weak zones.** The cohesion, the friction angle and the hardening modulus can each
  vary in space. A zone that differs is a `sympy.Piecewise` of the coordinates or of a
  field; with reference quantities, give each value as an expression that holds one:

  ```python
  weak = uw.expression("C_w", uw.quantity(5.0, "MPa"), "cohesion of the weak zone")
  strong = uw.expression("C_s", uw.quantity(20.0, "MPa"), "cohesion elsewhere")
  top = uw.expression("y_w", uw.quantity(500.0, "m"), "top of the weak zone")
  law.Parameters.cohesion = sympy.Piecewise((weak, mesh.X[1] < top), (strong, True))
  ```

  The values' ranges are checked for a number, not for an expression in space.
- **From Mohr-Coulomb parameters.** With the same $C$ and $\phi$ the law is
  Mohr-Coulomb's where the intermediate principal stress is the mean of the other two:
  in plane strain once the stress in the flow is steady, with no dilatancy. In 3-D it
  is not the cone through the triaxial compression corners, where Mohr-Coulomb is
  stronger, by 1.15 ($\phi = 0$) to 1.39 ($30°$). For that cone, set
  $\sin\phi^* = 2\sqrt3\sin\phi/(3-\sin\phi)$ and
  $C^*\cos\phi^* = 2\sqrt3\,C\cos\phi/(3-\sin\phi)$, for $\phi$ below $42°$.
- **Steps.** The law has no rate: `solve(timestep=...)` takes a step (any
  positive length; it is not read), and only a step yields and updates the state
  (`plastic_strain`, `accumulated_plastic_strain`). Between steps, and in a
  `solve()` with no time step, the law is elastic about its current state, so
  after a step `solver.stress` is the stress the step returned to.
- **Pressure.** The displacement form's yield reads $-K\operatorname{tr}\boldsymbol\varepsilon$;
  the mixed form's reads the mechanical pressure (`solver.pressure`), and its
  tangent couples the two fields. A penalty moves the solved $p$, not the pressure
  the yield reads, so one can be set with a friction angle.
- **The apex.** In tension past $P = -C\cot\phi$ the cohesion-and-pressure part
  of the yield stress is zero and the hardening alone holds the stress. With no
  hardening a point there carries no deviatoric stress and has no shear stiffness, so
  its plastic strain is not unique. The displacement form can still converge, to one
  answer of many, and so can the mixed form with a penalty: the step then warns, once,
  with the number of such points and the largest accumulated plastic strain, which can
  be far beyond small strain (147 in one test). The mixed form with no penalty does not
  converge, and the step raises. Keep the pressure above the apex, or give a hardening
  modulus.
- **Newton.** The return's derivative is the consistent tangent, so the convergence is
  quadratic once the set of points that yield has settled. How long that takes depends
  on how much of the body changes from elastic to yielding in the step, and on the
  hardening:

  | iterations a step | displacement form | mixed form |
  |---|---|---|
  | uniform strain, $H = 0.25\mu$ | 1 to 2 | 1 to 2 |
  | sheared box, $h = 1/4$, $\phi = 0.3$, $H = 0$ | 8 to 11 | 6 to 7 |
  | the same, $h = 1/12$ | 13 to 24 | 17 to 34 |
  | the same, $h = 1/12$, $H = 0.2\mu$ | 5 to 9 | 13 to 20 |
  | the same, $h = 1/12$, $\phi = 0$, $H = 0$ | 19 to 49 | 23 to 33 |
  | the same, $h = 1/12$, $\phi = 0$, $H = 0.2\mu$ | 7 to 9 | 5 to 8 |

  The box is held at its base and moved at its top, in four steps that end with half
  to two thirds of it yielding. With $\phi = 0$ and $H = 0$ the displacement form's
  four large steps failed in the line search at $h = 1/8$ and $1/24$. Sixteen smaller
  ones converged, in 6 to 12 iterations at $h = 1/8$ and 14 to 53 at $1/24$, where
  PETSc's limit of 50 had to be raised (`petsc_options["snes_max_it"]`). Take smaller
  steps, or give a little hardening. The strip footing below, with $\phi = 0$ and
  $H = 0$, takes at most 10 iterations in small steps, and 13 in seven large ones.
  With the elastic tangent a step past yield does not converge.
- **Past the limit load** there is no solution, and the step raises: the displacement,
  the pressure and the law's state are as they were before it, and no step is
  recorded. The next step starts from that displacement. Near the limit the tangent is
  nearly singular, so the linear solves are slow, and past it Newton can take all of its
  `snes_max_it` (50) iterations before the step raises. With the default options that
  can take hours, even in 2-D: a thick cylinder at 1.02 of its collapse pressure had
  not raised after 115 minutes. Two settings end it sooner. The times are for that step
  (mixed form, $h = 0.1$ and $0.07$). They depend on the machine, and two runs differed
  by a factor of 2 to 3; what matters is their order:
  - a direct solve of the displacement block,
    `petsc_options["fieldsplit_velocity_ksp_type"] = "preonly"` and
    `["fieldsplit_velocity_pc_type"] = "lu"`: 2 to 10 s, and every step that converged
    with the default solver still did. Use this one in 2-D;
  - `petsc_options["snes_max_it"] = 15`, with the default linear solver: 11 to 200 s.
    It gives up good steps near the limit. Loaded through 0.5, 0.75, 0.9 and 0.97 to
    0.995, the cylinder took 10 and 13 iterations for the step to 0.97, and 20 to 34 for
    the step to 0.995, which 15 refuses. A limit that lets that step through gives up the
    saving: at 25 the step to 1.02 had not raised after 10 minutes.
- **Use the mixed form.** Prandtl's strip footing (a smooth rigid footing of
  half-width $b$ pushed into a weightless J2 half-space, limit pressure
  $(2+\pi)C = 5.142\,C$) levels, in a half model:

  | mesh, across the half-footing | mixed form | displacement form |
  |---|---|---|
  | 2 elements ($4b \times 4b$) | $5.331\,C$ (3.7% above) | $5.690\,C$ (10.7%) |
  | 4 elements ($5b \times 5b$) | $5.255\,C$ (2.2%) | $5.431\,C$ (5.6%) |
  | 5 elements ($5b \times 5b$) | $5.231\,C$ (1.7%) | $5.385\,C$ (4.7%) |
  | 6 elements ($4b \times 4b$) | $5.217\,C$ (1.5%) | |
  | 10 elements ($5b \times 5b$) | | $5.268\,C$ (2.4%) |

  Both converge, at about first order in the element size (the stress is singular
  at the footing's edge); the displacement form's excess is 2.5 to 3 times the
  mixed form's on the same mesh, the stiffness of isochoric flow carried by the
  displacement alone. The solver warns when a yielding law is given to the
  displacement form.
- **Not yet**: an initial stress with this law (the yield would not see it;
  refused), and Maxwell with a yield cap.

`K`, the stiffness the solver scales its preconditioner and penalty by, is the
elastic shear modulus: over a step the stiffness falls to zero where a perfectly
plastic material flows. The parameters' ranges are checked when they are set and
again at every solve (a value set through `.sym`, or a named value changed later,
does not pass the setter).

Tested (`tests/test_1410_elastoplastic.py`), against closed forms:
- a uniform strain loaded past yield, unloaded, yielding in the opposite
  direction, then turned while yielding, against the scalar return at every
  integration point (J2, Drucker-Prager, hardening; both forms in plane strain,
  the mixed form in 3-D and with a penalty);
- a 3-D bar with friction and hardening, squeezed on rollers on three walls that
  meet at a corner, in the mixed form with a penalty, against its closed form;
- past the apex with hardening, against the same return, with a second step at
  the same strain elastic; with none, the displacement form's warning and the mixed
  form's failure with no penalty; the warning said once, by rank 0, wherever the points
  are;
- a weak layer, by a `Piecewise` in each of the three parameters, sheared under a
  traction to its closed form; all three jumping inside cells, against the scalar
  return at each point; and one given in MPa and metres;
- pure shear under constant tractions with hardening, whose displacement is
  affine and in closed form, so the solution shows the compiled stress, through
  loading and an elastic unloading;
- a thick cylinder under an internal pressure: a step to 0.97 of the collapse
  pressure converges, and one to 1.02 raises with everything restored, on two meshes;
- the strip footing at two elements across the half-footing: the mixed form
  within 5% above Prandtl's load, the displacement form's excess at least twice
  the mixed form's;
- below yield, the linear elastic law's solution; between steps, elastic about
  the state; Newton's iteration count, for a uniform strain and on the sheared box;
  the refusals, at the setter and at the solve, and on every rank when the value is
  wrong on one;
- in a units model, a cohesion or a hardening modulus of another dimension, or a
  cohesion left at its default, refused;
- after the first step, no step and no solve between steps sets the solver up
  again: whether the return applies is a runtime constant, not a parameter reset.

The tests fail on each of these mutants of the law: no hardening in the return's
denominator, the 2-D invariant, no $\cos\phi$, the pressure's sign flipped or
dropped, the solved $p$ read in place of the mechanical pressure, nothing
accumulated, the plastic strain not stored, the return applied between steps, the
return never applied, the step's switch set as a parameter (the solver set up again
at every step), and, at the apex, no floor, the floor's sign guard dropped, and the
hardening inside the floor. The units refusals fail with either check removed. The
tests also fail with the elastic tangent, with the parameters inside a sympy
condition, with the yield surface's round-off margin on the other side, with PETSc's
step-norm exit left on, with a failed step not restored, and with the refusal or the
warning not agreed between ranks.

## Not here yet

- **More laws with state** keep their state in the same store
  (`underworld3.systems._integration_point_state`): named integration-point
  variables, updated from each cell's own field values and gradients at the
  points (no point location, no projection; exact to round-off on simplices,
  quadrilaterals and curved hexahedra, `tests/test_1404`), checkpointed with
  `write_timestep(..., petsc_reload=True, create_xdmf=False)` and read back with
  the store's `read_checkpoint` on another partition (another quadrature degree
  is refused).
- **The other stage-3 benchmarks**: the flexure of a loaded elastic layer over a
  relaxing one, Savage-Prescott in 3-D.
- **Faults**: prescribed slip and friction on split-node faults.

The design note, `docs/developer/design/ELASTIC_DISPLACEMENT_SOLVER_2026-12.md`,
gives the order in which they come.
