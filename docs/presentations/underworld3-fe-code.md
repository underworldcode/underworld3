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

## The template, in code

Each solver states its equation in the form PETSc assembles, the weak form

$$
\int_\Omega w \, f_0 \, d\Omega + \int_\Omega \nabla w \cdot \mathbf F_1 \, d\Omega = 0
$$

For steady diffusion, $\mathbf F_1$ is the flux from the constitutive model and $f_0 = -f$:

```python
poisson = uw.systems.Poisson(mesh, u_Field=T)
poisson.constitutive_model = uw.constitutive_models.DiffusionModel
poisson.constitutive_model.Parameters.diffusivity = kappa
poisson.f = 1.0

poisson.F1.sym        # the flux: kappa times the gradient of T
```

Note:
This is the template of the Primer deck: the terms that multiply the weight
function w (rates of change and sources) and the terms that multiply its
gradient (the flux). The user does not write f0 and F1 directly; a solver
builds them from its constitutive model, its source and its boundary terms,
and they can be inspected (F0.sym, F1.sym). Stokes is the same with a body
force and the deviatoric stress, plus the incompressibility constraint.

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
- Run the tutorials in a browser: [Binder](https://mybinder.org/v2/gh/underworldcode/uw3-binder-launcher/development?labpath=underworld3%2Fdocs%2Fbeginner%2Ftutorials%2FNotebook_Index.ipynb)
- Source: [github.com/underworldcode/underworld3](https://github.com/underworldcode/underworld3)
- The finite element method itself: [the Primer deck](https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/slides/fem-introduction/) and the [Computational Geodynamics Primer](https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/)

Note:
The beginner tutorials go from meshes and variables through Poisson, Stokes,
advection–diffusion and particle swarms; each runs on Binder without
installing anything.
