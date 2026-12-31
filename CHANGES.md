# CHANGES: Underworld3

## 2026-12-30

  - **A refined ``BoxInternalBoundary`` solves Stokes with geometric multigrid
    (#1490)**: the constructor made its wall and region labels on ``mesh.dm``
    only, after the refinement hierarchy was built, so the coarse levels had no
    walls and the first Stokes solve with geometric multigrid (the default once
    the mesh has a hierarchy) failed with PETSc error 63, simplex,
    quadrilateral and 3-D, serial and parallel. Every level is now labelled as
    a fresh build of it would be. ``All_Boundaries`` on each level holds that
    level's boundary facets only, as ``mesh.dm`` already did: on the issue's
    mesh 64 facets, where refining the coarse label gave 96 points (the facets
    and their new midpoint vertices). Geometric multigrid had
    never worked on this mesh: before #1283 the constructor ignored
    ``refinement`` and the solve fell back to GAMG.
  - **A moving mesh no longer keeps the cell geometry of every position it has
    had**: each ``mesh.deform`` followed by a solve left one cell geometry
    (Jacobians, determinants and quadrature points of every cell) cached in
    PETSc for good, so memory grew by a fixed amount per move: about 170 KB on a
    2-D mesh of 2,592 cells, in proportion to the cells, so gigabytes over a long
    moving-mesh run in 3-D. PETSc keeps that geometry on the depth label's stratum
    of cells, keyed by the coordinate field, and every move makes a new field.
    A move now releases the geometry of the field it replaces, on the mesh and on
    every multigrid level (#1489). Answers and iteration counts are unchanged. Meshes
    built without ``refinement`` have leaked since at least v3.2.0; refined
    meshes since their finest level has followed a move (#1037).

## 2026-12-29

  - **Viscoelastic steps of the elasticity solvers no longer derive their forms
    again**: ``solver.solve(timestep=dt)`` with ``MaxwellViscoelastic`` or
    ``PowerLawViscoelastic`` assigned the step length and the BDF weights as
    parameters, so every step derived the residual and Jacobian forms again, to
    find the same compiled kernels. They are now set as runtime constants, as the
    elastoplastic law's already were. Answers are unchanged. On 944 triangles a
    power-law step of the displacement form takes 0.49 s in place of 1.69 s, and a
    Maxwell step 0.26 s in place of 0.35 s; the saving is a fixed cost per step, so
    it matters less on larger meshes.
    A named value switched from a number to a field between steps (``E.sym = 1 + x``)
    is now refused with a request to rebuild, as in the other solvers; before, every
    step derived the forms again, so it was accepted. Assigning the parameter again
    (``Parameters.shear_modulus = E``) is enough.

## 2026-12-27

  - **A warm start worse than zero starts from zero (#1450)**: with the default
    ``zero_init_guess=None``, a solve warm-started from the last solution now
    starts from zero when the residual there, ``||F(x0)||``, is larger than the
    residual at zero, ``||F(0)||``. This is what happens after a large drop in
    the load: the old field is further from the new answer than zero is.
    Before this change, the warm start kept the old field. With the default
    tolerances, the solve then stopped once the residual fell below the
    relative tolerance of a residual that had been inflated by the stale field,
    and the answer kept part of the old load. In a Stokes annulus with the load
    dropped tenfold, the velocity error after one solve was 6e-4 against 7e-5
    now. On the rotated free-slip route it was 2.6e-4 against 3e-5.
    - The comparison uses the residual the solve already measures for its
      convergence reference: the stationary ``||F(0)||``, the elastic solver's
      floored reference, and on the rotated route the load scale of #1458.
    - Where that reference is exactly zero (a homogeneous problem, where zero
      is itself a solution), the old field is kept. Only an exact zero is
      protected: an ``||F(0)||`` of round-off size, or one that is floored (the
      elastic solver's reference, as in a prestressed elastic body), is not, and
      the solve can then leave a nonzero answer for zero. A problem with several
      solutions needs ``zero_init_guess=False``.
    - The decision is the same on every rank.
    - It is skipped for solves whose reference is their own increment (a
      history held in ``DuDt``/``DFDt``, such as a viscoelastic Stokes flow), for
      a weakly imposed datum, and for projections. A solid law that keeps its
      history in its own state (Maxwell, power-law viscoelastic, elastoplastic on
      the elasticity solvers) is stationary at each step, and its step can start
      from zero after a drop or a reversal of the load.
    - An explicit ``zero_init_guess=True`` or ``False`` is always honoured. A
      problem with several solutions, whose answer must be followed from one
      solve to the next, should pass ``zero_init_guess=False``.
    - Ordinary time stepping keeps its field where the last answer is a better
      guess than zero, and is then unchanged. It can switch where it is not: with
      a strong viscosity anomaly (contrast e^12) moved a fifth of its width per
      step, every step started from zero, in the same number of Newton steps.
    - The classic route needs no extra residual evaluation; the rotated route
      needs one.

  - **A changed constitutive parameter reaches every product of it, with units
    (#1463)**: with reference quantities, a number or a quantity times (or over)
    a named quantity follows a reassignment since #1465, but only one name deep.
    A constitutive parameter is itself a named expression holding the user's, so
    after ``eta.sym = ...`` or ``G.sym = ...`` between two solves of one solver,
    the products the solvers build from the parameter kept their old value:
    - ``LinearElastic`` and ``ElastoPlastic``, displacement and mixed forms:
      a changed shear modulus gave the **old modulus's answer** (15% off after
      a threefold change for ``LinearElastic``, 2% for ``ElastoPlastic``); a
      changed bulk modulus gave the right answer in 20 to 28 Newton steps
      instead of 1 or 2;
    - Stokes: a changed viscosity reached the residual but not the Jacobian or
      the pressure preconditioner, so a linear problem took 50 to 60 Newton
      steps or stopped at the iteration limit, on every solver route tested.

    Models without reference quantities were not affected, nor were changes of a
    body force or a viscoelastic time step. The whole chain of names is now
    followed, to the quantity at its end; the workaround (assigning the
    parameter again after changing its value) is no longer needed.

    Also since #1465: once its named operand was given a plain number
    (``L.sym = 5.0`` after building ``2*L``), reading such a product's
    ``.value``, ``.units`` or ``.to()`` raised ``AttributeError``, as did a solve
    that read it. It now reads as the plain product (``10.0``, no units), and as
    a quantity again if the operand becomes one.

  - **``evaluate(..., evalf=True)`` flags only the points it could not locate
    (#798)**: it flagged every point as extrapolated, so at np > 1 every rank
    warned that all its query points were "not located on this rank", and every
    swarm advection (``Swarm.estimate_dt`` evaluates this way on the swarm's own
    particles) printed the warning on every rank, every step. ``evaluate``'s
    values were right. ``global_evaluate(..., evalf=True)``'s were not always:
    at np > 1 it sent every point through its all-rank fallback, which takes
    the value from the rank with the nearest cell centroid, not from the rank
    holding the point. At np 2 it differed from the serial value at 6 of 6308
    points, by up to 2e-2 in a field of order 1. It now gives the serial value.
    ``rbf=True`` still reports every point as extrapolated, which is what it
    asks for.

    ``evaluate(..., evalf=True)`` on an expression that reads mesh data is now
    collective, as the default mode already was, because it locates the points
    in the mesh. Calling it on one rank alone, which happened to work before,
    now hangs.

  - **The facet restore's nearest-facet search is vectorised (#1460)**: it
    looped over the points in Python, each against its own candidate facets.
    It now takes a table of points at a time, in blocks of bounded size, and
    gives the same answers bit for bit. For 24k points the restore went from
    0.99 to 0.10 s on an annulus, 3.4 to 0.62 s on a spherical shell, and 3.3 to
    0.55 s on a dented 3-D box; five swarm advection steps on that box went
    from 22 to 2.9 s. Every mesh without an analytic restore uses it
    (``SphericalShell``, meshes read from a file, deformed meshes), as does
    swarm advection near a curved wall.

  - **The boundary restore works in model units with reference quantities
    (#1462)**: the general facet restore built its boundary facets from
    ``mesh.data``, which is in metres when the model has reference quantities,
    while the points it restores are in model units. It sent every point outside
    the mesh to a wall about a million times too far away. Affected, in a model
    with reference quantities set:
    - every mesh with no analytic restore, ``SphericalShell`` and meshes read from
      a file among them, and every mesh once deformed (free surface, movers,
      ``mesh.deform``);
    - swarm advection on those meshes: one step lost all 48200 particles of an
      undeformed ``SphericalShell``, and 5533 of 6140 of a deformed box;
    - semi-Lagrangian transport on those meshes (``AdvDiffusionSLCN``,
      ``SemiLagrangian`` histories, the default ``semi_lagrangian`` stress
      history of viscoelastic solvers): one ``AdvDiffusionSLCN`` step on a
      ``SphericalShell`` differed from the same problem without units by up to
      0.61 in a temperature of order 1 (mean temperature 0.16 against 0.32;
      mean error over the nodes 0.16), and on a deformed box by up to 8e-4. A
      viscoelastic stress history on the shell was off by up to 0.99 (53%).

    Models without reference quantities, and meshes whose analytic restore was in
    use (an undeformed box, annulus or ``CubedSphere``), were not affected. The
    facets are now built from the mesh's model coordinates; the same problem now
    gives the same answer with and without units to round-off.
  - **Swarm outflow walls (#1446)**: ``swarm.outflow_boundaries = ["Bottom"]``
    names the walls particles may leave through. A particle that crosses one is
    removed at the end of the step and counted per wall in ``swarm.left_through``
    (cumulative) and ``swarm.left_through_last_step``. Every other wall is closed.
    Nothing enters through any wall, so where flow comes in through an outflow
    wall the region behind it empties until inflow is built. Setting
    ``mesh.return_coords_to_bounds = None``, which older docs gave as the way to
    delete leaving particles, has not done that since the facet restore became
    the fallback: it restores them against the facets. Nor does a closure of
    your own that leaves points outside the mesh, such as an identity
    (``lambda coords: coords``) or one that returns only some walls (an inflow
    wall, leaving the outlet open): swarm advection now restores what the
    closure leaves outside against the facets, so those particles stay on the
    wall instead of leaving. Until now such a closure was the one way left to
    let particles go. Name the open walls in ``outflow_boundaries`` instead.
    The closure is still applied first, and the semi-Lagrangian trace-back,
    which calls ``mesh.return_coords_to_bounds`` alone, is unchanged.
    ``outflow_boundaries`` needs a simplicial mesh (triangles or tetrahedra)
    and is refused on others when the walls are set; ``All_Boundaries`` opens
    every wall.
  - **A closed curved wall keeps its particles (#1446)**: an annulus or shell's
    outer wall is straight edges (flat faces) between nodes on the circle
    (sphere). A particle between an edge and the arc was not restored by the
    radial closure, and the advection's migrate deleted it silently (12 of 13940
    in 100 steps of convection). Swarm advection now also restores against the
    real boundary facets. A box's face clamp is exact, so a box skips that step
    while its walls have not moved.
  - **A box whose wall a mover has moved keeps its particles (#1446)**: the face
    clamp tested the old wall, and 646 of 2420 particles were lost in five steps
    of flow towards a dented wall. Once the geometry changes, the facet step runs.
  - **``restore_points_to_domain_func`` is deprecated (#1446)**: the argument to
    ``Swarm.advection`` has had no effect since 2024 and now warns.
    ``ddt.Lagrangian`` and ``FreeSurface`` no longer pass it, and
    ``FreeSurface``'s ``swarm_restore_fn`` is deprecated with it.

## 2026-12-26

  - **QuarterAnnulus is removed in favour of SegmentofAnnulus (#1442)**: with an
    inner radius, ``QuarterAnnulus`` built a skewed region. At its default
    ``angle=45`` the outer arc spanned 90 to 135 degrees and the inner arc 45 to
    90, half the area of a quarter annulus, with no warning. It now raises an
    error that gives the equivalent call,
    ``SegmentofAnnulus(radiusOuter=..., radiusInner=..., angleExtent=90, cellSize=...)``,
    a quarter annulus from 45 to 135 degrees. An error rather than a silent
    redirect, for two reasons: scripts that used an inner radius have been
    solving on the wrong region and should be told, and the two functions name
    the radial edges the other way round (``SegmentofAnnulus``'s ``Right`` is the
    edge at the smaller angle, which ``QuarterAnnulus`` called ``Left``), so
    conditions written for one put the other's edges wrong. Scripts that used
    ``radiusInner=0`` had a proper 90-degree sector and need the one-line change.
  - **SegmentofAnnulus takes radiusInner=0**: a sector of a disc, with its
    corner at the centre and the centre vertex in the ``Centre`` label. The
    extent stays strictly between 0 and 180 degrees, and refinement works as for
    the annular segment.

## 2026-11-27

  - **The rotated free-slip operator is bit-identical from run to run (#1341)**:
    the diagonal written on the eliminated wall-normal rows (the mean |diag| of
    the rotated velocity block) came from PETSc's ``NORM_1``, which is BLAS dasum.
    On AVX-512 OpenBLAS, dasum of the same data can differ by an ulp depending on
    where the array sits in memory. The ulp moved Krylov round-off: a warm
    re-solve's pressure sub-solve took 12, 13 or its 200-iteration cap from run
    to run at np 2, with the same answer. The scale is now a deterministic sum
    (``math.fsum`` per rank, gathered and summed the same way), so the rotated
    operator is bit-identical every run at a given rank count.

## 2026-05-20

  - **Snapshot toolkit (PRs #195, #196, #198)**: unified
    state-capture mechanism for Underworld3 models.

    User-facing API on `Model`:

    ```python
    token = model.save_state()                  # in-memory "stash for timesteps"
    model.load_state(token)                     # exact restore from token

    model.save_state(file="step42.snap.h5")     # persistent on-disk snapshot
    model.load_state("step42.snap.h5")          # restore from disk
    ```

    Same call, two storage modes. Captures the full model — every
    registered mesh and mesh-variable, every swarm with per-particle
    data, every solver-internal state-bearer (`ModelTracker`, `DDt`
    instances, anything exposing the `Snapshottable` contract). User
    guide: `docs/advanced/snapshot-restore.md`.

    - **In-memory mode** (#195): bit-exact discard-of-a-step
      guarantee, proven through real PETSc solves; parallel-correct
      under MPI at any fixed rank count (recovers from genuine
      cross-rank particle loss); rebuild-on-restore semantics for
      swarms (the discarded step *is* what restore exists to undo).
    - **`Model.tracker`** (#196): model-dwelling, snapshot-managed
      record of where a run is. Holds `time` / `step` / `dt` plus
      any quantity the user parks on it (`model.tracker.foo = ...`)
      — anything on the tracker reverts with the model. Solvers do
      not depend on it; using it is optional. A loose Python
      variable is not reverted by `load_state`; the same value on
      the tracker is.
    - **On-disk mode (v1.1, #198)**: HDF5 wrapper file + companion
      `.bulk/` directory. Wrapper is `h5ls`-inspectable without UW3
      in the loop (carries run name, schema version, sim time, step,
      MPI rank count, mesh/swarm/variable inventories). Bulk data
      uses PR #146's PETSc DMPlex primitives for mesh + meshvars;
      swarms get per-rank h5py sidecars for parallel correctness.
      Same-rank-count restart contract; clean errors on rank-count
      mismatch.

    Related API changes:

    - `MeshVariable.read_timestep` is now format-aware: detects
      whether the file is a legacy `write_timestep` per-variable
      file or a v1.1 snapshot wrapper and dispatches internally.
      Existing scripts that call `var.read_timestep(...)` work
      transparently against new files via a KDTree bridge over
      `MeshVariable.read_checkpoint` (#146).
    - `mesh.write_timestep()` / `mesh.write_checkpoint()` (PR #146)
      remain unchanged — they serve different use cases
      (visualisation + flexible/cross-resolution restart;
      memory-efficient same-rank PETSc reload for postprocessing).
      See "Choosing between paths" in the user guide.

    State-as-dataclass contract for solver helpers:
    `docs/developer/guides/state-as-dataclass.md` — declare
    mutable evolution state as a `SnapshottableState` dataclass
    and the snapshot mechanism captures/restores it with no extra
    plumbing. Retrofitted for all five DDt flavors in this work
    (`Symbolic`, `Eulerian`, `SemiLagrangian`, `Lagrangian`,
    `Lagrangian_Swarm`).

  - **Fix(ddt): `Lagrangian.__init__` typo (`uw.swarm.UWSwarm` →
    `uw.swarm.Swarm`)** (PR #184). Lagrangian DDt had been
    unconstructible since commit `0778b7d` (2025-07-07) — typo
    introduced during the unrelated `evalf` cleanup. Surfaced
    during the snapshot toolkit's retrofit work.

## 2026-03-14

  - **Release v3.0.0**: Merged development (398 commits) to main, tagged v3.0.0
  - **Release v0.99**: Tagged pixi-compatible snapshot of previous main for JOSS compatibility
  - Binder infrastructure overhaul:
    - Four versioned binder links: v0.99, v3.0.0, main, development
    - CI workflow handles nested branch names and `v*` tag builds
    - Manual dispatch overrides (`uw3_branch`, `image_tag`) for building old tags
    - Launcher dispatch payload fixed (field name mismatch prevented branch creation)
    - Dockerfile made resilient to different dependency versions (no hardcoded paths)
    - Deleted obsolete `uw3-release-candidate` branch
  - README updated: versioned binder badges, fixed CI badge filenames (.yml → .yaml)
  - `petsc_save_checkpoint()` now delegates to `write_timestep()` (fixes #80):
    - Gains vertex/cell compat groups, field projection, tensor repacking
    - Single checkpoint code path for easier maintenance
  - Cleaned up 10 merged feature/bugfix branches

## 2026-03-13

  - New `uw.maths.BdIntegral` for boundary and surface integrals (closes #47):
    - Wraps PETSc `DMPlexComputeBdIntegral` with MPI Allreduce and units support
    - Works on external boundaries, internal boundaries (`AnnulusInternalBoundary`, etc.)
    - Integrand can reference outward unit normal via `mesh.Gamma` / `mesh.Gamma_N`
    - Handles PETSc API change in v3.22.0 (function pointer signature)
  - PETSc patch for internal boundary assembly in parallel (fixes #77):
    - `plexfem-internal-boundary-ownership-fix.patch`
    - Ghost facet filtering in boundary integral, residual, and Jacobian paths
    - Part-consistent assembly (`support[key.part]`) with support-size guards
    - Fixes rank-dependent L2 norms for internal boundary natural BCs
  - MPI regression test: `tests/parallel/test_0765_internal_boundary_integral_mpi.py`
  - Boundary integral tests: `tests/test_0502_boundary_integrals.py`
  - Fixed binder image building from stale branch (fixes #71):
    - Dockerfile now uses build-arg for branch instead of hardcoded `uw3-release-candidate`
    - CI workflow passes triggering branch name to Docker build
  - Prevented worktree symlinks from being accidentally committed:
    - `.gitignore` patterns match both directories and symlinks
    - `./uw worktree create` writes exclusions to `.git/info/exclude`

## 2025-12-21

  - PETSc 3.24 compatibility verified (conda-forge petsc 3.24.2 works correctly)
  - Enhanced `uw.doctor()` diagnostics to detect PETSc version mismatches:
    - New check compares compile-time vs runtime PETSc library versions
    - Detects when extensions link to wrong `libpetsc.X.Y.dylib`
    - Provides clear fix instructions for rebuild
  - Updated `./uw doctor` to detect PETSc library mismatches even when import fails
  - Migrated all example files from `uw.options.get*` to new `uw.Params` pattern
  - Added `uw.pause()` for interactive notebook development:
    - Displays tidy, formatted message without Python tracebacks
    - Automatically skipped in non-notebook environments (scripts, HPC)
    - Same notebook runs interactively or unattended without modification
    - Override with `UW_NOTEBOOK_EMULATION` environment variable
  - Fixed problematic example files:
    - `Ex_SphericalStokes_Visualise.py`: Added configurable checkpoint paths
    - `Theory_VE_NavierStokes.py`: Marked WIP implementation sections
    - `Ex_Sheared_Layer_Test.py`: Fixed undefined `strain` variable, added `uw.pause()` for development review points

## 2024-09-01

  - Add Notebooks for the quickstart guide (quarto backend for rendering)
  - html5 embedded renders for 3D examples (low res, can be checked in)
  - Update the version numbering to match 3.x.x (consistent with UW1 and UW2)
  - uw expressions - updated interface
  - many bug fixes including advection-diffusion (fixed severe error in parallel implementation)

## 2024-06-15

  - Add JOSS submission information
  - Add licence file (licensing code and documentation in line with UW1 and UW2)
  - Add quickstart guide (and test on binder)
  - Clean up repository files

## 2024-04-30

  - uw expressions (sympy symbols that contain other expressions / functions)
  - use uw expressions for viscoplastic / viscoelastic constitutive models.

## 2024-01-31

 - Introduce particle sub-steps along path to improve accuracy in advection schemes
 - Bug fixes associated with benchmarking
 - Finalise the ability to create Meshvariables / Swarmvariables (with proxies) on the fly


## 2023-12-12

  - Surface integrals implementation in weak form (integrated into boundary conditions)
  - DDt interface (Semi-Lagrangian, Lagrangian)
  - Solver base class, add an Unknowns class to manage generic form of unknowns

## 2023-08-27

  - Geometrical multigrid (necessary changes to DM setup)

## 2023-05-20

  - Rewrite the constitutive model to understand the concept of materials
  - function.evalf is the rbf equivalent to function.evaluate it is fast but approximate

## 2023-03-29

  - Swarm reading using kd-tree to speed up locations
  - Swarm cycling now reverts to positions defined on the mesh and uses randomness to avoid
      unexpected jamming of particles in stagnant regions
  - viscoplasticity seems to be doing the right thing


## 2023-03-01

 - Use dmplex / dm adaptor to refine meshes
 - use kd-tree to find points across a partitioned mesh
 - use local kd-tree distances for fast, local rbf interpolants (approximate)
 - swarm cycling version of pop control
 - integrals are working ok


## 2023-01-15

 - >10000 core runs / timings
 - swarm checkpointing
 - mesh checkpointing
 - read back from mesh using kd-tree in order to provide flexible reading across different decompositions / mesh resolutions


## 2022-09-01

 - Release 0.3.0
 - Quarterly tidy up

## 2021-08-12

* Added our own kdtree functionality.

## 2021-03-12


* Added a mesh-variable proxy for swarm variables.
  This variable is automatically kept in sync with
  the swarm variable. Currently we use the SciPy
  kdtree methods to map from swarm variables to
  mesh variable nodes.

* Added the `Stateful` mixin which helps to keep
  track of the state of objects.


## 2021-03-11

* Added `MeshVariable.coord` attribute. Mesh variables
  now record their vertex coordinates array directly.
* Added `parse_cmd_line_options()` routine which
  ingests PETSc command line options.

## Release 0.0.2 []

* Addition of `underworld3.maths.Integral` class for calculating integrals via PETSc & UW3 JIT method.
* Rearrangement of UW3 classes to closer align with UW2.
* Addition of Rayleigh-Taylor model.


## Release 0.0.1 []

* Big rework of PETSc API usage. Now all
  systems create their own private solve
  PETSc variables, and all user facing variables
  (as encapsulated by the MeshVariable class)
  are effectively Aux variables.
* Systems retain public versions of their solution
 variables (stokes.u, stokes.p, poisson.u). These
  are copies of the actual solution variables
  (which are private).
* All variable read access must be done within
 the `mesh.access()` context manager. Write
 access is achieved by supplying a list of
  writeable variables (`mesh.access(stokes.u)`).
  Let's have a play with this and see if it feels
  like the way forward. It is a bit cumbersome
  for read access.
* Stokes velocity variable is now a vector instead
  of being a flat array.
* Swarm variable `project_from()` function. Not
  sure if we'll retain this one, but it's there for
  now. It uses a least squares approach.
* Documention updates.
* Introduced Python3 annotated parameters
  for testing.
* Model updates for interface changes.
* Update lavavu/plot prototype for swarm.
* Init commit of RT example. WIP. Need to fix
  fix interpolation routines which currently take
  20x the solve time.
* Updates for dockerfile and setup.py.
* Added `CHANGES.md`


---


## Development milestones

Reproduce the existing UW2 examples and extend to spherical / cylindrical

- [x] Spherical stokes
- [x] Buoyancy driven stokes (various geometries)
- [x] Compositional Buoyancy (Rayleigh-Taylor) level set
- [x] Compositional Buoyancy (Rayleigh-Taylor) via swarms (benchmark)
- [x] Advection/diffusion (slcn)
- [x] Advection/diffusion (swarm)
- [x] Constant viscosity convection
- [x] Convection, strongly temp-dep viscosity (stagnant lid)
- [x] Non-linear viscosity convection
- [ ] Quantitative Convection benchmarks (various geometries)
- [ ] Viscoelasticity (linear) benchmarks
- [x] Inertial terms (Navier-Stokes benchmarks)
- [x] Anisotropic viscosity

## Repository milestones

 - [x] pip install
 - [ ] conda install
 - [x] auto-formatting (e.g. black)
 - [x] pytest setup
 - [ ] pytest full-coverage
 - [x] pytest on commit / PR
 - [x] api docs (pdoc3)
 - [ ] jupyterbook docs (autobuild / publish)
 - [ ] JOSS compatibility:
   - [ ] LICENCE
   - [ ] citation txt
   - [ ] PR / Commit templates
   - [ ] Policies

### Checklist

Ingredients in achieving the above

Outcomes of Dec 22 Canberra Catch up

- [ ] Better constraint interface
- [ ] Small technical document on penalty constraint applications, ellipse geometry !!!
- [ ] UW2 examples reproduction.
- [ ] Mesh Variable constraints based on masks, using labels to apply penalty constraints.
 - requires label generation to use constraints.
- [ ] work out timing model and create user guide


[[T](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L174)] Topology & Meshing

- [x] spherical, annulus
- [x] Cartesian
- [x] Different element types (at least Linear / Quadratic & Hex, Tet)
- [ ] Sandbox-style deforming mesh
  - [ ] Sandbox-style deforming mesh *with particles*
- [ ] Remeshing examples / adaptivity
- [ ] Earth topography / plate boundary adapted mesh

[[D](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L268)] Disc

- [x] Cont Galerkin
- [ ] ~Disc Galerkin~
- [x] Semi-lagrangian
- [x] Free-slip BC on surface
  - [ ] Penalty - Needs improved interface for users)


[[P](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L73)] Physics

- [x] Stokes-Boussinesq
- [x] Temp-dep rheology
- [x] Buoyancy driven convection
- [x] Non-linear viscosity / yielding
- [ ] Viscoelasticity
- [x] Navier-Stokes / interial terms
- [ ] Energy equation, resolve bdry layers
- [ ]
- [ ] ~kermit the 🐸~

[[S](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L354)] Solvers

- [x] SNES - generic vector / scalar
- [x] Block Stokes solvers
- [x] Semi-lagrangian
- [x] Swarm-projected history terms
- [x] Projection solvers for function (sympy / variables) evaluation
- [ ] ~TS~  (address this later)

PIC for composition

- [x] Viscosity, buoyancy, ...
- [x] Nearest neighbour (k-d tree ? 🌳 )
- [ ] ~2D - L2 projection into FEM space (Petsc shall provide)~
- [ ] ~3D - L2 projection into FEM space (Petsc shall provide but not in 3D)~
- [x] Petsc Integrals
- [x] uw.function evaluate (for Sympy functions)

[[O1](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L218) [O2](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L382)] Output

- [x] HDF5 -> XDMF -> Paraview
- [x] pyvista (serial)
- [ ] LavaVu (or pyvista parallel workflow)

[[V](https://github.com/underworldcode/underworld3/blob/master/src/ex1.c#L35)] Exact solutions
- [ ] MMS
- [ ] Analytical
  - https://www.solid-earth-discuss.net/se-2017-71/se-2017-71.pdf
  -https://www.researchgate.net/publication/304784132_Benchmark_solutions_for_Stokes_flows_in_cylindrical_and_spherical_geometry


### Tasks

  - [x] Solver options - robust for viscosity contrasts, customisable and quick.
  - [ ] Investigate generalising context managers
  - [ ] ~Proper quadratic mesh interpolations for deformed meshes.~
  - [ ] DMLabels for higher order meshes, ie. using a label to set values in a Vec. How do you label mid-points?
  - [ ] Further integrals/reduction operators on fields variables.
  - [x] nKK nanoflann exposure.
  - [ ] create developer docs for software stack and general development strategy.
