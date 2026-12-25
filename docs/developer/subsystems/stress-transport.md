# Viscoelastic stress transport

A viscoelastic constitutive model carries the stress from one step to the next. The
solver owns the unknowns (velocity, pressure); the stress history is a transported
field managed by one of the `DDt` flavours, chosen with `solver.stress_transport`
before the constitutive model is assigned. This page says what each flavour does,
what limits it, and how to keep a run inside those limits.

```python
stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
stokes.stress_transport = "integration_point"       # or "semi_lagrangian" (the default), "forward", "eulerian", "lagrangian", "none"
stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
    stokes.Unknowns, order=1, integrator="bdf", objective_rate="upper_convected")
stokes.constitutive_model.Parameters.shear_viscosity_0 = eta_p
stokes.constitutive_model.Parameters.shear_modulus = G
stokes.constitutive_model.Parameters.solvent_viscosity = eta_s    # Oldroyd-B; omit for Maxwell
stokes.constitutive_model.Parameters.dt_elastic = dt
```

## The six histories

| `stress_transport` | storage | carried by | stable at | fails by |
|---|---|---|---|---|
| `semi_lagrangian` (nodal) | continuous P1 at the vertices | vertex trace-back, interpolation at the foot | any Courant number | excess stress in the first cells off a no-slip wall; on the confined cylinder that excess loses the conformation and the solve hangs (both measured on the defect in the warning below) |
| `integration_point` | continuous P1 store, sampled at the quadrature points | trace-back of every quadrature point | Courant near one, or below one with store smoothing | a cell-scale mode of the stress that grows below Courant one when the solvent viscosity is small |
| `forward` | discontinuous P1 per cell, fitted from the arrivals | fixed launch set of interior points (the integration points), one forward trajectory a step; the flux is read back at the launch points through a continuous P1 projection; an inflow cell's uncovered share is filled with the inflow value | the cylinder walls at dt 0.04; below Courant one with `flux_smoothing` at c = 0.023 (Waters-King 1/16, dt 0.0125: 0.9543 at t 1 and 0.5185 at t 6.5, against nodal 0.9622 and 0.5171) | the same cell-scale mode as the integration-point history without that smoothing (diverges at t 2.4 there); first order only; does not cross a periodic seam or follow a moving mesh |
| `lagrangian` (particles) | a swarm the solver owns and advects, one value per particle, read through a discontinuous cells proxy | the material points themselves: the constitutive flux is evaluated at the particles each step and never projected back to the mesh; a particle that entered through an inflow takes the inflow value | any Courant number; no numerical diffusion of the history | the cost and bookkeeping of a swarm, and a proxy that needs its cells kept populated (population control refills them); the conformation check does not read a per-point tensor from it |
| `eulerian` (SUPG grid) | continuous P1 | assembled transport equation with streamline upwinding | with DEVSS | without DEVSS the velocity block loses its preconditioner as the stress grows |
| `none` (grid, untransported) | continuous P1; on a mesh with a split-node fault, discontinuous P1 (the default there) | nothing: the history stays where it was made | any step whose displacement is far below a cell (a tidal or seismic cycle: the box fault model moves 1e-3 of a cell a step) | it is not a transport at all, so it is wrong as soon as material moves by a cell (a faulted run is told once the material has moved half a cell); a traced-back history on a split-node fault reads the other side of the slit (measured: a quarter of the slip rate on the second step), which this flavour avoids by not tracing |

```{warning}
From beb4f2e3 (2026-04-25) until this fix (2026-11) the nodal history did not
carry the stress it stored: its commit projection read the history as it was
*before* the trace-back, so the stored stress was rebuilt every step where it
was made, exactly as with `"none"` (`test_1106`: a stress turned 0.5 rad by
rigid rotation, error 0.000 against where it was made and 1.538 against where
the flow took it; 0.285 with the fix). The Eulerian flavours refreshed in the
same wrong order but never took the snapshot (the request came before their
projection existed, and lapsed), so their results were not affected; both now
refresh after the carry. Every nodal result from that period was measured on a
history that did not move, the confined cylinder and its wall layer (#735)
among them, and needs re-measuring. On Waters and King the stress is uniform
along the flow, so a history that does not move is exact there, and the fixed
history's error is the trace's own: see the section on Waters and King below.
```

The nodal and integration-point flavours store the stress after every solve by
the same global L2 projection onto the continuous space. The integration-point
flavour differs only in where it samples that field: the quadrature points along
their own characteristics, rather than the vertices. Nothing is carried at the
points from one step to the next. The forward flavour is the exception among the
mesh-based ones: its launch values persist, and a cell that receives no fit keeps
its previous one. The Lagrangian flavour is a swarm history, not a mesh one: the
solver creates and advects a swarm, evaluates the constitutive flux at the
particles after each solve, and reads it back through a discontinuous cells proxy;
every tensor component is evaluated before any is written, so the proxy is never
half-updated. The same scheme on a user-supplied swarm (a material swarm that
already exists) is :class:`~underworld3.systems.ddt.Lagrangian_Swarm`, passed to
the solver as ``DFDt=``.

The momentum equation sees the stress only through $\int \sigma : \nabla v$, so
only its per-cell P1 projection matters, and the viscous part is rebuilt from
$\nabla u$ every step while the memory part decays on the relaxation time. That
is why an interpolating history that would be too diffusive for temperature or
velocity is acceptable for stress. Where it fails is where the projection itself
is wrong: sub-cell layers and no-slip walls.

### On a mesh with a split-node fault: the discontinuous store

A continuous store cannot hold a stress that jumps between cells. Each save
projects the step's stress onto it and drops the part it cannot hold, a stress
$\delta\sigma$ that the next step makes again by deforming: a strain of about
$\delta\sigma/2G$ each step, so a creep rate of about $\delta\sigma/(2G\,\Delta t)$,
a fixed deformation per step whatever the step. The loss is largest where the
stress is singular or under-resolved. At the tips of a split-node fault it is a
spurious slip. On a frictionless fault in a Maxwell host with a held load
(`tests/test_1314_split_fault_ve_slip_is_dt_independent.py`), the slip grew by
17 % over four steps of 0.05 and by 29 % over eight steps of 0.025, while the
host's own creep is about 1e-4 of the slip over that time (#1314). The mechanism
is not the fault's: a continuous store drops stress the same way on an unfaulted
mesh wherever the stress is singular or under-resolved, at a corner or in a
sub-cell layer. The defaults there are unchanged.

So on a mesh with a split-node fault the default history is the **discontinuous store**:
`"none"`, held at the stress's own degree, discontinuous, never transported. With
a P2 velocity on simplex cells, the stress of a law that is linear with
coefficients constant in each cell, and with no objective-rate term, is
discontinuous P1, and the store holds the solve's stress to the projection's
tolerance: saving it loses nothing (measured on the same fixture: 1.5e-4 of growth
at both steps, and the same slip to seven digits). Where the stress is not in that
space (a field-dependent viscosity, yielding, a Jaumann rate, the tangent rewrite
of a curved thin sheet) the projection is cell by cell, and what it drops does not
couple neighbouring cells. Keeping a history in its own discontinuous space,
rather than projecting it onto a continuous field, is the standard practice of
integration-point history (Simo and Hughes). The store does not cure a yielding
fault: the default yield law (`yield_mode = "softmin"`) gives up a little of the
stress below yield, an elastic model gives it up again at every step, and the
fault slips a little extra at each step (#1432).

`"eulerian"` is refused on a faulted mesh, as the tracing flavours are (#871).
`"lagrangian"` stays available for a deformation large enough that the stress
must move with the material (first order in time). Since the store places a
stress no better than about a cell, a faulted run is told, once, when the
material has moved half a cell diameter (the longest edge of the largest cell at
the node) from where its stress was stored: the net displacement since the
history was made, a vector sum, so a cyclic load does not add up.

### Units

Every history store holds non-dimensional values in `.data`, whichever flavour
holds it; that is what the solver reads and what copies between stores go
through. A solver builds its stress history with the stress's units, so the
store's `.array`, and `evaluate` of its symbol, read back in pascals when
reference scales are set. What enters is reduced on the way in: the timestep
where each flavour receives it, and anything a flavour writes from `evaluate`
(which returns dimensional values). `test_1064` runs every flavour in a units
model with the timestep in kyr and as the same problem in plain numbers, from a
moving start, at orders 1 and 2: the stores agree to solver precision.

## The timestep is set by the wall strain rate, not the far-field Courant number

The objective-rate source $L\sigma^* + \sigma^* L^T$ acts on the carried stress
with the current velocity gradient, so over one step it stretches the conformation
by about $(1 + \Delta t\,\dot\gamma)^2$ before relaxation acts. When
$\Delta t\,\dot\gamma$ is of order one that update loses the positive-definiteness
of the conformation $c = \sigma^*/G + I$ in the first step, and no arrangement of
the split recovers it. That is the default, linear step; the deformation step
below does not have the limit. On the confined cylinder at Courant one on the far-field
mesh the wall shear rate is ten times the far-field one: every history lost the
conformation at the cylinder top in step one, the nodal history then ran away and
the solve hung (measured on the defect in the warning above), and the integration-point history gave out at Wi 0.6. At a step
ten times smaller the integration-point history is admissible everywhere to Wi 0.6,
and at Wi 0.8 the conformation is mildly indefinite on two percent of its points.

```python
dt = min(courant_dt, stokes.constitutive_model.max_elastic_timestep(safety=0.3))
```

`max_elastic_timestep` is the safety factor over the largest strain-rate magnitude
$\sqrt{2\,\mathbf{D}:\mathbf{D}}$ (the shear rate in simple shear), read from the
continuous projection of the strain rate at the points of the carried stress. That
projection sits a little below the per-cell gradient at a wall, which the safety
factor covers: 0.3 kept the conformation positive on the cylinder. The value is a
physical time when reference scales are active, as `estimate_dt` is.

## Watching the conformation

```python
health = stokes.constitutive_model.conformation_min_eigenvalue()
# {'min': 0.29, 'max': 79.3, 'fraction_negative': 0.0, 'where': (0.001, 1.07)}
```

An Oldroyd-B or Maxwell stress is $G(c - I)$ with $c$ positive-definite, so the
most compressive eigenvalue of the polymer stress is bounded by $-G$, and the
symmetric part of the momentum tangent stays positive exactly as long as that
holds. A negative `min` is a discretisation defect and it tells the two failure
modes apart: a solve that has lost its preconditioner (the non-symmetric,
co-rotational part of the tangent grows with $|W||\sigma^*|/G$ and is a solver
setting) from a solve that has lost its problem (nothing recovers it). Print this
line every step on a new problem.

## Past the conformation limit: the deformation step and the log-conformation history

Two things lose the conformation at a re-entrant corner or a stagnation point at
high Weissenberg number, and each has its own remedy.

**The step.** Written in the conformation, the linear upper-convected BDF-1 step is

$$c\,(1 + \Delta t/\lambda) = c^* + \Delta t\,(L c^* + c^* L^T) + (\Delta t/\lambda)\,I,$$

the deformation $F c^* F^T$ with $F = I + \Delta t\,L$ less its second-order term
$\Delta t^2 L c^* L^T$. Dropping that term is what makes the step indefinite once
$\Delta t\,|L|$ is of order one. `convected_step="deformation"` keeps it: the
step is $F c^* F^T + (\Delta t/\lambda) I$, positive-definite for any step and
any velocity gradient, and still first order. With the exponential integrator the
stretching of the relaxation target is completed to a product the same way. The
relaxation itself needs nothing: it is linear in $c$. `max_elastic_timestep`
returns no limit for this step.

**The store.** A history stores the stress at its own points and hands it back by
interpolation, projection or a per-cell fit. Near a corner singularity those
undershoot, and a linear fit extrapolates to the cell edges; the stress they return
can be indefinite although every stored value is not.
`stress_history="log_conformation"` stores $\psi = \log c$ and the model reads
$\sigma^* = G(e^{\psi^*} - I)$, which is a conformation whatever was done to
$\psi$. It implies the deformation step. Every flavour transports the stored
tensor by pure advection, so none of them changes; the step is still taken on $c$,
so neither integrator changes.

```python
stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
    stokes.Unknowns, order=1, objective_rate="upper_convected",
    stress_history="log_conformation")
```

The store then holds the dimensionless $\psi$. Read the carried stress through the
model (`constitutive_model.stress_star`, in pascals in a units model) or
`stokes.tau` (a projection of it); `DFDt.psi_star` is the raw record. The inflow
datum is given as a stress and stored through the same encoding;
`set_initial_history` takes stored values. The health check reports
`fraction_floored`, where the logarithm's floor ($10^{-12}$, reached only by
round-off after a positive-definite step) acted on the record.

Measured on the cross-slot (creeping UCM, full resolution, forward history): the
linear step with the stress stored stalls or hangs at every De from 0.5
($\lambda U/H$, $H$ the half-width); with the log-conformation history the
conformation stays above 0.33 everywhere, and a seeded run finds the purely
elastic pitchfork, the symmetric state stable at De 0.65 and unstable at 0.8,
onset near 0.71.

Limits: first order only (the second-order schemes combine history levels with
negative weights); the log-conformation history is 2-D only (closed-form 2x2
logarithm and exponential); `objective_rate="upper_convected"` only. A
geodynamic viscoelastic-plastic model with no objective rate carries stresses
that are not conformations (compression beyond $G$ is legitimate there), so
neither option applies to it. The deformation term makes the momentum equation
quadratic in the velocity gradient: a solve at $\Delta t\,|L| \sim 1$ everywhere
needs a starting velocity, as every step after the first has. The log costs about
a quarter more error in the stress near a singular corner than storing the stress.
`SNES_NavierStokes` (the Navier-Stokes solver that reads its history directly as
a flux) and the multi-material model refuse the log-conformation history.

## The recommended configuration

Integration-point history, the step set by the wall strain rate
(`max_elastic_timestep`), store smoothing at c = 0.07 when the solvent viscosity
is a small fraction of the total, DEVSS off. That combination is characterised on
Waters and King (regular and irregular meshes) and on the confined cylinder,
admissible to Wi 0.6 and mildly indefinite at Wi 0.8. The coefficient 0.023 is
the least that holds the mode on a regular mesh; 0.07 holds it on an irregular
one as well and costs half a percent, so it is the recommended value. The forward flavour is the same scheme with a per-cell fit and interior
launch points, measured at 17 s a step against 28 on the cylinder, parallel by
handing the arrivals that cross a seam to the rank that owns them; it needs its read-back smoothing (`DFDt.flux_smoothing = 0.023 * mesh.cell_size()**2`). Neither transports its memory without a cell-scale mode below Courant
one on a Maxwell element: a version that did not ring turned out not to be
transporting the memory at all.

### Measured since: the cylinder at a coarse resolution (2026-11-20)

The confined DFG cylinder, Re 100, Wi 0.5, β 0.5, resolution 20 (the campaign
driver, upper-convected, log-conformation, ETD), with the nodal history
carrying its stress (#1231). Drag at t 2:

| history | drag |
|---|---|
| grid (SUPG) | 4.505 |
| nodal | 4.985 |
| integration point, unsmoothed | 3.370 |
| integration point, c = 0.07 | 3.046 |

The grid history's own reference is 4.593 at resolution 20 and 4.134 at 80.
The integration-point history is a quarter low here even unsmoothed, and
smoothing at c = 0.07 removes about a tenth more; it does not "cost nothing"
at this resolution. On Waters and King at 1/16, Δt 0.0125, the unsmoothed
integration-point history is the most accurate at t 2 (0.72143 against exact
0.72077; nodal 0.72379) and rings by t 6.5 (0.59863, transverse velocity
1.95), while c = 0.07 holds it at a cost of 1.2e-2 at t 2. The configuration
above is characterised at finer resolution; at this one it is not the most
accurate.

## Store smoothing for the integration-point history below Courant one

The store cycle of the integration-point flavour, sample at the points then
project, is a consistent-mass Galerkin transport of the carried stress. It has no
dissipation at the cell scale, so below Courant one a cell-scale mode grows from
round-off at a rate $\gamma$ set by the elastic feedback: about 2.4 per unit time
on the Maxwell Waters-King start-up, 1.8 with a solvent fraction of 0.2, and not
observed at 0.59 over the run lengths used. The vertex interpolation of the nodal
flavour damps that mode; a discontinuous store (private nodes per cell) frees it
and diverges; DEVSS does not touch it.

A Laplacian term in the store projection does. It multiplies wavenumber $k$ by
$1/(1 + \alpha k^2)$ once per step, so the mode is held when
$\alpha \approx \gamma\,\Delta t\,(h/\pi)^2$. The coefficient is a field, so the
dose follows the local cell on a graded mesh:

```python
stokes.DFDt.store_smoothing = 0.07        # alpha = 0.07 * mesh.cell_size()**2
```

Measured on the Waters-King start-up at 1/32 and $\Delta t = 0.01$: $c = 0.023$
($\alpha = 10^{-5}$) holds the mode for eight time units at 0.1% on the peak,
$c = 0.07$ holds it unconditionally at 0.5%, and $c = 0.23$ (ten times 0.023)
costs 3%. The irregular mesh needs 0.07. Zero, the default, is the plain projection. When the
solvent viscosity is a fair fraction of the total, as on the cylinder benchmark,
the mode does not grow and the smoothing is unnecessary. It is not free there at
a coarse resolution: at resolution 20 it takes about a tenth off the drag (see
"Measured since" above).

## DEVSS

`solver.devss_viscosity = eta_a` adds $2\eta_a(\mathbf{D} - \bar{\mathbf{D}})$
to the momentum flux, with $\bar{\mathbf{D}}$ the continuous projection of the
strain rate, iterated within the solve until the pair cancels. It is a viscosity
on cell-scale velocity modes only. It rescues the grid (SUPG) history on the
cylinder at Wi 0.4 (80,000 inner solves at the iteration cap without it, none
with), is harmless on the integration-point history, does nothing for the nodal
collapse, and does nothing for the store-cycle mode above. Use it with the grid
history; treat it as optional elsewhere.

## Waters and King as the discriminating test

The start-up of plane Poiseuille flow of a Maxwell fluid (Waters and King 1970)
has a reference solution and separates the histories: the integration-point
history rings then diverges as the step falls without smoothing, and the grid
history diverges at every step (#749). The exact solution is independent of
$x$, so $u\cdot\nabla\sigma \equiv 0$ there and a history that does not move
is exact: the nodal history's earlier convergence here ("converges as the step
falls") was measured while it did not move (the warning above). Carried, the
nodal history traces with the discrete velocity, whose small transverse part
samples the stored stress off the node's own height; the bias that adds does
not fall with refinement at fixed Courant number (centre velocity at t 2,
exact 0.72077, #1009):

| 1/h, Δt | not moving (before the fix) | carried | carried, trace velocity $(u, 0)$ |
|---|---|---|---|
| 16, 0.0125 | 0.72156 | 0.72379 | 0.72150 |
| 32, 0.00625 | 0.72116 (#1009) | 0.72380 | 0.72144 |

Removing the transverse part of the trace velocity removes the bias at 1/16 and
nine-tenths of it at 1/32, so it is the nodal trace's own error, not the
fix's. A pure Maxwell element is also the most demanding case for anything
explicit in the stress.

Related: [constitutive models](constitutive-models.md),
[integration-point variables](integration-point-variables.md),
[solvers](solvers.md). Tests: `tests/test_1059_stress_transport.py` (the
histories, the conformation check, the elastic timestep), `test_1060` (store
smoothing below Courant one), `test_1061` (the forward flavour on Waters and
King), `tests/parallel/test_1062` (the forward flavour at np 2), `test_1063`
(save and restore), `test_1106` (a stored stress carried by a rigid rotation:
the trace-back itself, which the uniform benchmarks cannot see).

## A smooth yield law in the history

Every history stores the stress the law produced, so a law that sits below the
exact one is paid for again at every step. The default smooth yield law
(`yield_mode = "softmin"`, δ = 0.1) gives up about $\delta^2 f/(4(1-f))$ of the
stress short of yield, $f$ being the trial stress over the yield stress: a stress
held near 0.8 of yield loses a further 10.8 % over 16 steps (VEP and TI-VEP
measured). An elastic yielding model on softmin is told so at the first step it
runs with that law, by every solver that carries a stress history (#1432). The
measurements and the options (`"min"`, a smaller δ, a δ march inside each step)
are in the plasticity-solvers guide.
