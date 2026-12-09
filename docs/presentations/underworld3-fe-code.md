---
slides:
  title: Underworld3 as a finite element code
---

<!-- .slide: class="title-slide" -->

# Underworld3

<p class="subtitle">How you state a problem, and what the code does with it</p>

Louis Moresi

<p class="aside">Press <b>S</b> for speaker notes, <b>O</b> for an overview, and the down arrow for optional detail</p>

Note:
This talk follows "The finite element method: a first look" (Computational
Geodynamics Primer), which ends with the weak form turned into a matrix
problem K d = F. Here we look at one package that does that for you,
Underworld3, and at what it asks you to write down. The notes under each
slide are the commentary.

<--o-->

## Packages differ in what they ask of you

Every finite element package solves $\mathbf K \mathbf d = \mathbf F$. They
differ in how you **formalise the problem**:

- how the equations are written down
- how the domain, the mesh and the boundaries are described
- how boundary conditions and material properties are attached

and in their **solvers**, which you may need to know something about to get
good performance and accurate answers.

<p class="aside">Background: <a href="https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/slides/fem-introduction/">The finite element method: a first look</a> (Primer)</p>

Note:
Some packages fix the equations and let you choose parameters; some give you
a language for writing weak forms; some generate code from symbolic
expressions. The choice decides how easily you can change the physics, how
you set up a geometry, and how much of the solver you see. Underworld3 is in
the third group.

<--o-->

## How Underworld3 is put together

<img class="fig" src="figures/uw3-pipeline.svg" style="width: 1000px" alt="Boxes and arrows: Equations (SymPy expressions) to Code generation (SymPy writes C for residual and Jacobian) to PETSc (DMPlex assembles, SNES Newton, KSP and PC linear solves); a Mesh box (gmsh or a mesh file, named boundaries, boundary conditions) feeds PETSc; PETSc produces the Solution (mesh variables).">

- **SymPy** for the equations
- **gmsh** and Underworld's own meshing tools for the domain
- **PETSc** to assemble and solve the matrix equations

Note:
Underworld3 itself is mostly the glue: it turns the symbolic statement of the
problem into the pointwise functions PETSc needs, and it keeps track of
meshes, variables and boundary labels. The heavy numerical work is PETSc's.
Each of the next slides takes one box.

<--o-->

## Equations: SymPy

> "SymPy is a Python library for symbolic mathematics. It aims to become a
> full-featured computer algebra system (CAS) while keeping the code as simple
> as possible in order to be comprehensible and easily extensible. …
> Beyond use as an interactive tool, SymPy can be embedded in other
> applications and extended with custom functions."

Equations are written the way a textbook writes them, and can be displayed,
rearranged, simplified and differentiated interactively:

```python
x, y = mesh.X
T = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)

gradT = mesh.vector.gradient(T.sym)
kappa = 1 + gradT.dot(gradT)      # a conductivity that depends on the gradient
```

<p class="aside">sympy.org · Meurer et al. (2017), SymPy: symbolic computing in Python, <i>PeerJ Computer Science</i> 3:e103</p>

Note:
Coordinates and mesh variables are SymPy symbols, so a material property, a
source or a boundary value is an ordinary expression. In a notebook every
expression and every solver displays as mathematics (try
uw.systems.Poisson.view()), which makes it possible to check that the model
is the equation you meant. Nothing is evaluated until the solver needs it.

<--o-->

## The template, again

Every conservation law has the same form; only the coloured terms change:

$$
\textcolor{#1b6f6a}{\dot{\mathbf u}} - \nabla \cdot \textcolor{#3a6ea5}{\mathbf F} - \textcolor{#b23a6e}{\mathbf h} = 0
$$

$$
\def\arraystretch{2.2}
\begin{array}{rl}
\textcolor{#1b6f6a}{\underbrace{\left[ \frac{\partial T}{\partial t} + \mathbf v \cdot \nabla T \right]}_{\dot{\mathbf u}}}
- \nabla \cdot \textcolor{#3a6ea5}{\underbrace{\left[ \kappa \nabla T \right]}_{\mathbf F}}
- \textcolor{#b23a6e}{\underbrace{\left[ H \right]}_{\mathbf h}} = 0
& \quad \text{heat} \\
- \nabla \cdot \textcolor{#3a6ea5}{\underbrace{\left[ \eta \left( \nabla \mathbf u + \nabla \mathbf u^{\mathsf T} \right) - p \mathbf I \right]}_{\mathbf F}}
- \textcolor{#b23a6e}{\underbrace{\left[ \rho \mathbf g \right]}_{\mathbf h}} = 0
& \quad \text{Stokes flow}
\end{array}
$$

The flux $\textcolor{#3a6ea5}{\mathbf F}$ comes from a **constitutive law**: a
relation to the gradients, with material properties that we measure.

Note:
A reminder of the template from "The finite element method: a first look":
a rate of change (including advection), the divergence of a flux, and a
source. Heat, groundwater, slow viscous flow and inertial flow differ only in
what goes in the three brackets. The colours are the ones used for these
terms throughout; Underworld3's solvers are organised around exactly these
three terms.

<--o-->

## Strong form, weak form, template

Steady diffusion of $u$ with conductivity $\kappa$ and source $f$:

<div class="forms">

**Strong form**, at every point:
$$
-\nabla \cdot \left( \kappa \nabla u \right) = f \;\; \text{in } \Omega, \qquad
u = g \;\; \text{on } \Gamma_D, \qquad
\kappa \nabla u \cdot \mathbf n = q \;\; \text{on } \Gamma_N
$$

**Weak form**, multiplied by any $w$ (zero on $\Gamma_D$) and integrated by parts:
$$
\int_\Omega \nabla w \cdot \kappa \nabla u \, d\Omega
- \int_\Omega w \, f \, d\Omega
- \int_{\Gamma_N} w \, q \, d\Gamma = 0
$$

**Template**, the form PETSc assembles:
$$
\int_\Omega w \, \textcolor{#b23a6e}{f_0} \, d\Omega + \int_\Omega \nabla w \cdot \textcolor{#3a6ea5}{\mathbf F_1} \, d\Omega = \text{boundary terms},
\qquad
\textcolor{#b23a6e}{f_0} = \textcolor{#1b6f6a}{\dot{\mathbf u}} - \textcolor{#b23a6e}{\mathbf h} = -f,
\quad
\textcolor{#3a6ea5}{\mathbf F_1} = \textcolor{#3a6ea5}{\mathbf F} = \kappa \nabla u
$$

</div>

Note:
The three statements say the same thing. The strong form is the one in the
textbook; the weak form is what the finite element method works with (the
fixed value goes into the choice of functions, the flux condition into the
boundary integral); the template is the weak form sorted into the terms that
multiply w and the terms that multiply its gradient. A solver needs only
f0 and F1 (and the boundary terms), so one code serves every equation of the
template's shape. For time-dependent problems f0 also carries the rate of
change, u̇.

<--o-->

## The template, in code

```python
poisson = uw.systems.Poisson(mesh, u_Field=T)

# F: the flux, from a constitutive model
poisson.constitutive_model = uw.constitutive_models.DiffusionModel
poisson.constitutive_model.Parameters.diffusivity = kappa

# h: the source
poisson.f = 1.0

# the terms the solver hands to PETSc
poisson.F0.sym        # f0 = -f
poisson.F1.sym        # F1 = kappa * grad(T)
```

<div class="cols smaller">
<div>

- $\textcolor{#3a6ea5}{\mathbf F}$: `constitutive_model` and its `Parameters`
- $\textcolor{#b23a6e}{\mathbf h}$: `poisson.f` (Stokes: `bodyforce`)

</div>
<div>

- $\textcolor{#1b6f6a}{\dot{\mathbf u}}$: added by the time-dependent solvers
- boundaries: `add_essential_bc`, `add_natural_bc`

</div>
</div>

Note:
The user sets the physical pieces: the constitutive model (which makes the
flux), the source, and the boundary conditions. The solver assembles f0 and
F1 from them; they are read-only expressions that can be inspected at any
time. Stokes is the same with a body force and the deviatoric stress, plus
the incompressibility constraint as a second equation.

<--o-->

## The same mathematics in the documentation

<img class="fig" src="figures/api-poisson.png" style="width: 860px; border: 1px solid #ddd" alt="The Underworld3 API documentation for SNES_Poisson: the equation minus divergence of kappa grad u equals f, the flux F equals kappa grad u, and the entries for F0 (the source term) and F1 (the diffusive flux term).">

The API reference is generated from the docstrings, with the equations
rendered: the documentation states the same template as the code.
<span class="aside">underworld3.readthedocs.io → API reference → solvers</span>

Note:
Every solver and constitutive model documents its equation in the template's
terms. The screenshot is the Poisson solver's entry: its equation, the flux,
and the two terms F0 and F1 that it builds.

<--o-->

## What you see in a notebook

<div class="cols">
<div class="nb" style="flex: 0 0 640px">

```python
gradT = mesh.vector.gradient(T.sym)
kappa = 1 + gradT.dot(gradT)
kappa
```

<div class="out">

$$
T_{,0}(\mathbf{x})^2 + T_{,1}(\mathbf{x})^2 + 1
$$

</div>

```python
poisson.F1.sym
```

<div class="out">

$$
\left[ \begin{matrix} \upkappa T_{,0}(\mathbf{x}) & \upkappa T_{,1}(\mathbf{x}) \end{matrix} \right]
$$

</div>

```python
poisson.F0.sym
```

<div class="out">

$$
\left[ \mathbf{x}^2 + \mathbf{y}^2 \right]
$$

</div>
</div>
<div>

Every expression displays as mathematics, the way SymPy renders LaTeX.

- $T_{,0}$, $T_{,1}$: the components of $\nabla T$
- $\upkappa$: the diffusivity, a named expression that can be expanded
- $f_0 = -f$: the sign of the template

</div>
</div>

Note:
These are the outputs of the commands in a Jupyter notebook. A mesh variable
appears as T(x), its derivatives as T with a comma subscript, and named
quantities (the diffusivity, a viscosity) as single symbols that can be
expanded when needed. The flux F1 here is kappa times the gradient, with
kappa itself depending on the gradient: the nonlinear diffusion of the
example.

<--o-->

## The model describes itself: view()

<div class="cols">
<div class="nbview" style="flex: 0 0 700px">

```python
poisson.view()
```

<div class="panel">

### solver SNES_Poisson

SNES_Poisson for T, 2-D

Residual $\int F_0 \, \phi + F_1 \cdot \nabla \phi = 0$ with

$$
f_0(\mathbf{u}) = \left[ \mathbf{x}^2 + \mathbf{y}^2 \right]
\qquad
\mathbf{F}_1(\mathbf{u}) = \left[ \begin{matrix} \upkappa T_{,0}(\mathbf{x}) & \upkappa T_{,1}(\mathbf{x}) \end{matrix} \right]
$$

where $\upkappa = T_{,0}(\mathbf{x})^2 + T_{,1}(\mathbf{x})^2 + 1$, Diffusivity

**Boundary conditions:** essential on Bottom: $[0]$, essential on Top: $[1]$

</div>
</div>
<div>

`view()` shows any object:

- a solver: its residual, terms, parameters and boundary conditions
- a class, `uw.systems.Poisson.view()`: the equation it solves and its documentation
- a mesh: cells, boundary names, cell quality
- a constitutive model: the flux it defines and its parameters

</div>
</div>

Note:
view() works on classes and on instances. On the class it shows what the
solver solves and how to set it up (the same text as the API reference); on
an instance it shows the actual terms of this model, with this mesh variable,
this conductivity and these boundary conditions. mesh.view() lists the
dimension, number of cells, the boundary names you can attach conditions to,
and the cell quality. The output here is abridged from a notebook.

<--o-->

## Meshes and boundaries

<div class="cols">
<div style="flex: 0 0 470px">

Every mesh constructor builds its mesh with **gmsh**; PETSc reads it as a
DMPlex.

- boxes, annuli, spherical shells, regional sections of a sphere
- any gmsh mesh file, with its own boundary labels

Boundaries have names, and conditions are attached by name.

</div>
<div>

```python
mesh = uw.meshing.UnstructuredSimplexBox(
    minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
    cellSize=1 / 12,
)

poisson.add_essential_bc([0], "Bottom")  # value
poisson.add_essential_bc([1], "Top")
# add_natural_bc: a flux or traction
```

</div>
</div>

<p class="aside">uw.meshing: UnstructuredSimplexBox, StructuredQuadBox, Annulus, SphericalShell, CubedSphere, RegionalSphericalBox, RegionalGeographicBox, …</p>

Note:
Each constructor carries an enumeration of its boundaries: Bottom, Top, Left,
Right for a box; Lower and Upper for an annulus or shell. A fixed value is an
essential (Dirichlet) condition; a flux or traction is a natural condition,
the boundary integral of the weak form. A mesh made in gmsh by hand is loaded
with uw.discretisation.Mesh, and its physical groups become the boundary
names.

<--o-->

## Geographic and geological meshes

<div class="cols">
<div>

```python
mesh = uw.meshing.RegionalGeographicBox(
    lon_range=(135.0, 140.0),
    lat_range=(-35.0, -30.0),
    depth_range=(0.0, 400.0),     # km
    ellipsoid="WGS84",
)
lon, lat, d = mesh.X.geo[:]       # symbols, for equations
```

</div>
<div>

- regional boxes in longitude, latitude and depth below an ellipsoid
- `mesh.X.geo`: coordinates and the local "down" direction
- embedded **surfaces** for faults, horizons (e.g. the Moho) and material
  boundaries, and fault networks

</div>
</div>

Note:
RegionalGeographicBox builds a section of the Earth (or of Mars, the Moon or
Venus) between two depths; RegionalSphericalBox is the cubed-sphere version.
mesh.X.geo gives longitude, latitude and depth as arrays and as symbols, so
a property can be written as a function of depth. Surfaces (uw.meshing
Surface and SurfaceCollection) carry faults and horizons inside the mesh,
with distance fields for weak zones; FaultNetwork handles junctions.
Topography is not yet a meshing option: it comes from deforming the mesh or
from the free-surface solver.

<--o-->

## Faults in the mesh

<img class="fig" src="figures/fault-anatomy.png" style="height: 470px" alt="Three panels, each the same triangulation. (a) A curved fault trace crosses the flat grid, and the cells near it are tinted, each with a short stroke perpendicular to the trace. (b) The grid is bent so that the trace runs along element edges, and the cells either side of it are tinted. (c) The bent grid again, with each interior vertex of the trace duplicated: a solid upper copy, v-plus, and a dashed lower copy, v-minus, meeting at a single vertex marked tip at each end.">

<div class="caption" style="text-align: left">

One fault, three strategies, on one mesh. (a) The non-conforming paint: the
trace across the flat grid, and the band is whichever cells fall within $w/2$
of it. (b) The ribbon: the mesh is bent so that the same trace runs along
element edges, and the band is the cells either side of it, each carrying a
director; nothing is duplicated and every field is continuous. (c) The split,
on the bent mesh: each interior vertex of the chain is duplicated and the
cells on the Minus side are rewired to the replica; the tips are not
duplicated.

</div>

<p class="aside">UWTN: <a href="https://www.underworldcode.org/putting-a-fault-in-a-mesh/">Faults: to mesh or not to mesh?</a></p>

Note:
A fault is a discontinuity and a mesh represents continuity, so the first
question is whether the fault has to go into the mesh at all. A painted band
(a) costs no mesh work: the cells near the trace get a weak, anisotropic
viscosity. The ribbon (b) bends the mesh so the band follows element edges.
The split (c) duplicates the vertices along the trace, so the velocity can
jump across it; the condition between each vertex and its replica is the
fault law (no opening, free slip, or friction). The tips are not split, so
slip goes to zero there. In the lower panel the copies are drawn apart only
so that they can be seen: they are at the same position.

<--o-->

## A fault that moves: subduction in an annulus

<video class="fig" data-autoplay controls loop muted playsinline poster="figures/fault-annulus-still.jpg" data-src="https://www.underworldcode.org/build/annulus-movie-4eda9b3ffa430bb8ff74324ca15bcffd.mp4" style="display: block; margin: 0.3em auto; width: 900px"></video>

<div class="caption" style="text-align: left">

The trench run, 3–1,103 Myr. Left: the annulus, with the initial trench at
the top and the black arc marking rollback. Right: a view centred on the
moving trench, with surface velocity above it. Temperature runs from blue
(cold) to red (hot); green marks the melange layer, orange the oceanic crust
and black the fault.

</div>

<p class="aside">UWTN: <a href="https://www.underworldcode.org/faults-on-an-add-on-mesh/">Faults and patch-refinement of the mesh</a></p>

Note:
A subducting plate in a mantle-depth annulus, with free-slip walls, basal
and internal heating, and a continent behind the incoming plate. A
frictionless fault follows the base of the melange layer at the plate
interface, with a weak zone continuing it to the surface. The fault is cut
into a short-lived add-on mesh: a copy of the base mesh's finest level with a
narrow band of cells along the fault, split so the two sides can slip. The
base mesh holds the fields, the particles and the multigrid levels; as the
trench moves the add-on is rebuilt around the fault and the base is reused.
The trench rolls back 2,228 km, then advances again. The model demonstrates
the numerical method; the subduction science is still being developed.

The movie streams from the technical note's site (about 13 MB), so it needs
the network; the poster frame is part of the deck.

<--o-->

## A fault network

<img class="fig" src="figures/fault-network-stress-slip.png" style="width: 1000px" alt="Two square panels of the same fault network, coloured by the logarithm of the second stress invariant: an S-bent main fault running from lower left to upper right, a parallel branch, a short stepover segment at each end, and three short en-echelon strands. Each trace is drawn as a tube coloured by its slip rate, dark green on the main fault. Bright stress concentrations sit at the fault tips and dark low-stress lobes flank the traces. Left: split nodes; right: a transversely isotropic band. The two look the same at this scale.">

<div class="caption" style="text-align: left">

The same network as a cut (left) and as a band (right), both at $w = 0.005$
with $\eta_1/w = 0.1$. Background: log10 of the second stress invariant on one
scale. Traces: each representation's own slip rate.

</div>

<p class="aside">UWTN: <a href="https://www.underworldcode.org/putting-a-fault-in-a-mesh/">Faults: to mesh or not to mesh?</a></p>

Note:
A synthetic fault network, in the style of a strike-slip plate boundary,
that we use to test the fault implementations: several faults in one domain,
a curved main fault, junctions, and steps and breaks along a single fault.
There is a viscosity jump across the main fault, and the system is driven by
shear on the boundaries. As a cut and as a band the network gives the same
picture; the two part company at the junctions, where a cut cannot join
another cut and a band can. The band's strength is the ratio of its
viscosity to its width, not the viscosity alone.

<--o-->

## PETSc does the heavy lifting

- SymPy writes the residual and Jacobian as **C functions** at each
  quadrature point; they are compiled once and cached
- PETSc's **DMPlex** loops over the elements and assembles
  $\mathbf K$ and $\mathbf F$
- **SNES** runs Newton's method; **KSP** and **PC** solve each linear system

Changing a constant does not recompile anything; changing the form of an
expression does.

<p class="aside">PETSc: the Portable, Extensible Toolkit for Scientific Computation (petsc.org)</p>

Note:
The generated functions have exactly the signatures PETSc's finite element
framework expects (PetscDS pointwise residual and Jacobian functions), so
PETSc does the element loops, the quadrature, the parallel decomposition and
the solve. Constants are passed to PETSc separately, so a parameter sweep
re-uses the compiled code. The first solve of a new model pays the
compilation; later ones do not.

<--v-->

## From SymPy to C

- mesh variables become PETSc's arrays of values and gradients at a
  quadrature point; coordinates and normals likewise
- constant expressions go into PETSc's constants array, updated without
  recompiling
- SymPy's C99 printer writes the functions with PETSc's pointwise
  signatures; Cython compiles them, keyed by a hash of the source
- named sub-expressions are kept as shared temporaries in the C code

<p class="aside">underworld3/utilities/_jitextension.py</p>

Note:
This is the step that makes symbolic input fast: the expression a user
writes in Python runs as compiled C at every quadrature point, with no Python
in the inner loop.

<--o-->

## Nonlinear problems: derivatives for free

When the conductivity depends on the temperature gradient, the equations are
nonlinear and Newton's method needs their derivatives. SymPy differentiates
the weak form exactly:

$$
G_0 = \frac{\partial f_0}{\partial u}, \quad
G_1 = \frac{\partial f_0}{\partial \nabla u}, \quad
G_2 = \frac{\partial \mathbf F_1}{\partial u}, \quad
G_3 = \frac{\partial \mathbf F_1}{\partial \nabla u}
$$

- an exact Jacobian: Newton converges quadratically near the solution
- no hand-derived tangents: change the constitutive law and the Jacobian follows

Note:
These four terms are the Jacobian blocks PETSc's finite element framework
asks for; Underworld3 forms them with sympy differentiation and compiles them
with the residual. In a notebook, display(poisson._G3) shows the result. For
strongly nonlinear laws (yielding, power-law creep) a full Newton step can be
too aggressive from a poor starting point, so solvers can also use a Picard
tangent or ramp from Picard to Newton (consistent_jacobian). The usual
practice is to solve a linear version first and use it as the starting
guess.

<--v-->

## The Jacobian, as SymPy writes it

<div class="nb">

```python
poisson.solve()
poisson._G3
```

<div class="out">

$$
\left[ \begin{matrix}
\alpha_N \left( -\upkappa + \partial_0 \upkappa T_{,0}(\mathbf{x}) + \upkappa \right) + \upkappa & \alpha_N \partial_1 \upkappa T_{,0}(\mathbf{x}) \\
\alpha_N \partial_0 \upkappa T_{,1}(\mathbf{x}) & \alpha_N \left( -\upkappa + \partial_1 \upkappa T_{,1}(\mathbf{x}) + \upkappa \right) + \upkappa
\end{matrix} \right]
$$

</div>

```python
uw.expand(poisson._G3)
```

<div class="out">

$$
\left[ \begin{matrix}
3.0 T_{,0}^2(\mathbf{x}) + T_{,1}^2(\mathbf{x}) + 1 & 2.0 T_{,0}(\mathbf{x}) T_{,1}(\mathbf{x}) \\
2.0 T_{,0}(\mathbf{x}) T_{,1}(\mathbf{x}) & T_{,0}^2(\mathbf{x}) + 3.0 T_{,1}^2(\mathbf{x}) + 1
\end{matrix} \right]
$$

</div>
</div>

$G_3 = \partial \mathbf F_1 / \partial \nabla T$, with $\alpha_N$ the Picard–Newton fraction (0: Picard, 1: Newton).
`uw.expand` substitutes the named expressions: with $\upkappa = 1 + |\nabla T|^2$ and
$\alpha_N = 1$ this is $\upkappa \mathbf I + 2 \nabla T \otimes \nabla T$, the exact Newton tangent.

Note:
The first output is what the solver holds: the diffusivity is a named
expression, and the derivative of the flux keeps it named (the -kappa + kappa
terms are different objects, the named diffusivity and its stand-in in the
derivative, so SymPy does not cancel them). uw.expand replaces each name by
its definition; then everything cancels, and the result is the textbook
Jacobian of kappa(grad T) grad T. This is after solve(), when the Newton
fraction alpha_N has been ramped to 1, so it appears as a number. The user
never writes this matrix.

The expansion is for reading only. The solver compiles the unexpanded form,
with each named expression computed once and shared in the generated C:
simplifying large expressions before compiling can make them slower to
compile and to evaluate, not faster.

<--v-->

## Stokes: four blocks

For velocity and pressure the Jacobian has four blocks,

$$
\begin{bmatrix} \mathbf K_{uu} & \mathbf K_{up} \\ \mathbf K_{pu} & 0 \end{bmatrix}
$$

each formed by differentiating the stress and the constraint. PETSc solves it
with a Schur complement split: multigrid on the velocity block, and $1/\eta$
as the pressure preconditioner.

Note:
The default Stokes solver is a field split (Schur complement, full
factorisation) with FGMRES on the outside, algebraic multigrid on the
velocity block and the inverse viscosity scaling the pressure block. The
Primer's chapter on solvers explains why the saddle-point structure needs
this treatment.

<--o-->

## Solver skills worth having

<div class="cols">
<div>

- the defaults work for most problems
- `solver.tolerance` sets how hard each solve tries
- `solver.petsc_options[...]` passes any PETSc option
- Stokes strategies: `"robust"`, `"fast"`, `"bulletproof"`
- multigrid from mesh refinement: `refinement=N`

</div>
<div>

```python
stokes.tolerance = 1.0e-5
stokes.petsc_options["snes_monitor"] = None
stokes.petsc_options["ksp_monitor"] = None
stokes.solve()
```

</div>
</div>

<p class="moral"><b>Watch the convergence.</b> A solve that stops at its
iteration limit returns an answer anyway; the monitors show whether it
converged.</p>

Note:
For heat and Poisson problems the defaults (Newton, GMRES, algebraic
multigrid) are rarely worth changing. For Stokes with large viscosity
contrasts the preconditioner matters: building the mesh with refinement
levels gives geometric multigrid, which is more robust than algebraic
multigrid on adapted or anisotropic meshes. The "bulletproof" strategy is
slow but takes the linear solve out of the question when something goes
wrong. As in the Primer deck: a method can work perfectly in one setting and
fail in a slightly different one, so check.

<--o-->

## A complete model

```python
import underworld3 as uw

mesh = uw.meshing.UnstructuredSimplexBox(
    minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1 / 12, qdegree=3)
x, y = mesh.X
T = uw.discretisation.MeshVariable("T", mesh, 1, degree=3)

poisson = uw.systems.Poisson(mesh, u_Field=T)
poisson.constitutive_model = uw.constitutive_models.DiffusionModel
poisson.f = -(x**2 + y**2)
poisson.add_essential_bc([0], "Bottom")
poisson.add_essential_bc([1], "Top")

poisson.constitutive_model.Parameters.diffusivity = 1       # linear first
poisson.solve(zero_init_guess=True)

gradT = mesh.vector.gradient(T.sym)
poisson.constitutive_model.Parameters.diffusivity = 1 + gradT.dot(gradT)
poisson.solve(zero_init_guess=False)                         # then nonlinear
```

<p class="aside">After tutorial 4 (Solvers i: Poisson) in the Underworld3 documentation</p>

Note:
A nonlinear diffusion problem in about fifteen lines. The linear solve gives
Newton's method a good starting point; the second solve uses the
gradient-dependent conductivity, with the Jacobian formed automatically.
Every object here can be displayed in a notebook to see the equations it
represents.

<--o-->

## Where to go next

- Documentation and tutorials: [underworld3.readthedocs.io](https://underworld3.readthedocs.io/)
- Methods, benchmarks and examples: the [Underworld Technical Notes](https://www.underworldcode.org/), including the fault notes [Faults: to mesh or not to mesh?](https://www.underworldcode.org/putting-a-fault-in-a-mesh/) and [Faults and patch-refinement of the mesh](https://www.underworldcode.org/faults-on-an-add-on-mesh/)
- Install and a first model with an AI assistant: [Underworld3 quickstart, with AI](../underworld3-quickstart-ai/)
- Run the tutorials in a browser: [Binder](https://mybinder.org/v2/gh/underworldcode/uw3-binder-launcher/development?labpath=docs%2Fbeginner%2Ftutorials%2FNotebook_Index.ipynb)
- Source: [github.com/underworldcode/underworld3](https://github.com/underworldcode/underworld3)
- The finite element method itself: [the Primer deck](https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/slides/fem-introduction/) and the [Computational Geodynamics Primer](https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/)

Note:
The beginner tutorials go from meshes and variables through Poisson, Stokes,
advection–diffusion and particle swarms; each runs on Binder without
installing anything.
