# Meshing

```{eval-rst}
.. automodule:: underworld3.meshing
   :no-members:
```

## In-memory Gmsh transfer

All 19 Gmsh constructors default to `in_memory=True`. UW3 transfers
coordinates, cell connectivity and physical groups directly to PETSc DMPlex
without creating intermediate `.msh` or `.h5` files.

To use the file workflow, set `in_memory=False` for automatic naming or
supply a `filename`. A filename takes precedence over `in_memory`, as does
`write_mesh_files_only=True` on `SphericalShellInternalBoundary`.
Distributed partitioning and HXT require in-memory transfer.

```python
import underworld3 as uw

mesh = uw.meshing.StructuredQuadBox(elementRes=(32, 16))
disk_mesh = uw.meshing.StructuredQuadBox(elementRes=(32, 16), in_memory=False)
```

Under MPI, call the constructor on every rank. By default rank 0 runs Gmsh and holds
the complete base mesh while UW3 builds the initial DMPlex collectively.
PETSc then distributes the mesh. Where the constructor supports refinement,
the ranks refine their partitions in parallel. Size the base mesh to fit
in rank 0 memory.

The transfer supports one first-order cell type per mesh (triangles,
quadrilaterals, tetrahedra or hexahedra). Field degree is independent of
cell geometry. Both spherical surface constructors keep three Cartesian
coordinates. `SegmentedSphericalSurface2D` supports only the in-memory path.
Its legacy longitude–latitude mode remains unavailable.

For planar triangles, UW3 matches the 16 significant digits of Gmsh's
ASCII mesh coordinates before refinement. This keeps nearly tied edge
lengths consistent across both transfer paths.

### Checkpoint reads

Write the final mesh and fields with `write_timestep(..., petsc_reload=True)`.
Keep the matching `<name>.mesh.<index>.h5` and field files together. The
constructor still needs no temporary mesh files.

For tetrahedral Gmsh meshes, `read_checkpoint()` can switch between
`in_memory=True` and `in_memory=False` and change MPI size. UW3 checks
the saved fine mesh against the new mesh, matches vertices and connectivity,
and distributes the field with PETSc. This also works after uniform
refinement when both meshes have the same final geometry and connectivity.
The point map is reused for subsequent fields. Missing or ambiguous vertex
matches and incompatible field layouts are refused.

If remeshing, smoothing or a change of generator produced a different mesh,
reload the original with `uw.discretisation.Mesh(mesh_file)` before reading
its fields. This also works for older UW3 versions. For other element types
and embedded manifolds, use the saved mesh for a changed partition.
Only use `same_layout=True` if the field ordering and ownership are identical.

To run the box and shell restart tests across all nine MPI size pairs,
use an empty output directory and run both phases in order.

```sh
test_file=tests/parallel/test_1472_checkpoint_transfer_parallel.py
for phase in write read; do
    for ranks in 1 2 4; do
        mpiexec -n "$ranks" python "$test_file" "$phase" /tmp/uw3-checkpoints
    done
done
```

### Distributed tetrahedral construction

Pass the same `parallel_partition` on every MPI rank. Distributed
construction supports these seven tetrahedral constructors.

| Constructor | Geometry constraints during repair |
| --- | --- |
| `UnstructuredSimplexBox` (3D) | Box planes, edges and corners |
| `BoxInternalBoundary` (3D, `simplex=True`) | Box planes and a pinned internal interface |
| `BoxInternalPatch` | Box planes and pinned patch vertices |
| `SphericalShell` | Inner and outer radii |
| `SphericalShellInternalBoundary` | Inner, internal and outer radii |
| `SegmentofSphere` | Radii about the specified centroid and four side planes |
| `RegionalGeographicBox` (`simplex=True`) | Original discrete boundary triangle planes and winding |

For tetrahedral `UnstructuredSimplexBox` and `RegionalGeographicBox`,
`gmsh_threads` controls threads per generating rank. Set `gmsh_algorithm` to
1 for Delaunay, 10 for HXT or 11 for Parallel Delaunay (Gmsh 5).
Omit both options to keep Gmsh's thread and algorithm defaults.
Morton import skips Gmsh's final renumbering for these boxes because
UW3 maps the node tags itself. Other ranks wait during generation,
then participate in partitioning, DMPlex construction and repair.

Internal triangles are matched by their three global vertex IDs on each
partition. Both layered constructors retain the Inner and Outer regions.
For a direct Morton mesh with repair, use the following options.

```python
mesh = uw.meshing.SphericalShell(
    radiusInner=0.5, cellSize=1/32, in_memory=True,
    parallel_partition="morton", smooth_refinement=False, min_scaled_jacobian=0.2,
)
```

- `"contiguous"` splits the Gmsh cell list into equal-sized ranges.
- `"morton"` redistributes cells by spatially sorting their centroids.
- `"parmetis"` starts with Morton ordering and repartitions the distributed
  mesh using PETSc's ParMETIS partitioner. It requires PETSc with ParMETIS.
- `None` keeps the existing rank-zero construction.

With a single volume, rank 0 generates the mesh and extracts Gmsh arrays. With the original transfer each rank
temporarily holds the coordinate table and vertex labels. Ranks build
local cells and shared topology through PETSc's parallel cell-list routines.
The direct paths preserve the input tetrahedra. They do not repair their
quality automatically. Use enough cells to populate every rank.

For direct parallel meshes, pass `smooth_refinement=False` and
`min_scaled_jacobian=0.2` to repair the distributed DMPlex before UW3 builds coordinate caches.
Repair keeps connectivity fixed. The target is checked after repair and
unattainable targets raise a warning.

### Distributed HXT generation

Use `hxt_ranks=8`, `16`, `32`, `64` or `128` with any of the seven constructors above.
The MPI job must have at least that many ranks. Use the same options on
every rank. Leave `gmsh_blocks` and `depth_blocks` at 1.

```python
mesh = uw.meshing.SphericalShell(
    radiusInner=0.5,
    cellSize=1/128,
    in_memory=True,
    parallel_partition="morton",
    hxt_ranks=16,
    min_scaled_jacobian=0.2,
)
```

The selected workers share the CAD description. Each curve and surface
has one meshing owner. Neighbouring volumes receive the same triangles
and vertex IDs. HXT fills each volume independently. Workers send
tetrahedra straight to their Morton partitions and distribute vertex
coordinates by global ID. All ranks participate in DMPlex construction,
label checks and quality repair. Rank 0 holds only its share of the
mesh. Entity counts, label ranges and Morton samples are shared.

The partition layout changes at 64 generators to limit the area of
artificial interfaces. More blocks can still increase the tet count.

| Domain | 8–32 generators | 64 generators | 128 generators |
|---|---|---|---|
| Cartesian boxes | Depth slices | 4 × 4 × 4 | 4 × 4 × 8 |
| Spherical shells | Eight octants | 32 sectors × 2 bands | 32 sectors × 4 bands |
| Spherical segments | Two radial bands | 4 × 4 × 4 | 8 × 4 × 4 |
| Geographic boxes | Depth intervals | 4 × 4 × 4 | 8 × 4 × 4 |

- Layered boxes retain a cut at the interface. A horizontal rectangular
  patch whose rim follows grid edges can use the tiled layout. Other
  patches use depth slices and must fit between cuts without local grading.
- Shells require a positive inner radius. Larger layouts split each octant
  into four spherical triangles and space radial cuts for equal volume
  within each material. Internal radii stay fixed.
- Spherical segments split both angles and radius about the given centre.
- Geographic boxes subdivide the original grid along each axis. Provide
  at least one interval per block in each direction.
  The optional `gmsh_size_max` uses mesh coordinate units. If HXT creates
  a roundoff-thick tetrahedron on a flat exterior wall, UW3 can remove
  it before assembly by switching the diagonal of two coplanar triangles
  on a convex quadrilateral. This preserves wall coordinates and excludes
  shared depth cuts.

Artificial cuts have no boundary labels. The final minimum scaled Jacobian
must exceed 0.2 or a higher requested target. UW3 raises an error on a missed
target or inconsistent face counts. Changing the number of workers changes
the triangulation and can change the element count. Compare resolution,
memory and run time before selecting a worker count.

### Eight concurrent HXT volumes

Use `gmsh_blocks=8` on at least eight MPI ranks with in-memory Morton
tetrahedra. The default `gmsh_blocks=1` keeps the single-generator path.
For example, this shell has eight octants and uses HXT automatically.

```python
mesh = uw.meshing.SphericalShell(
    radiusInner=0.5,
    cellSize=1/128,
    in_memory=True,
    parallel_partition="morton",
    gmsh_blocks=8,
    min_scaled_jacobian=0.2,
)
```

| Constructor | Partition and constraints |
|---|---|
| `UnstructuredSimplexBox` | Eight horizontal slices in 3D. |
| `BoxInternalBoundary` | Eight slices with a cut at `zintCoord`. Set `simplex=True`. |
| `BoxInternalPatch` | Cuts move to keep each polygon inside one slice. Use one block if no cut fits or if using `patch_cellSize`. |
| `SphericalShell` | Eight octants. A positive inner radius is required. |
| `SphericalShellInternalBoundary` | Each octant meshes both sides of the shared internal sphere. |
| `SegmentofSphere` | Two divisions in each angle and in radius, about the supplied centroid. Each angular extent must be below 180 degrees. |

Rank 0 generates the shared triangular surfaces once. Eight ranks each
run HXT on their assigned volume or volumes, using the same vertex IDs
on both sides of every cut. Rank 0 gathers the connectivity and interior
vertices before all ranks construct the Morton-distributed DMPlex.
Allow memory on rank 0 for the complete mesh and the gather. The artificial
cuts carry no physical labels. The original interfaces keep their names.

The wall mesh can differ from the single-volume triangulation. UW3 checks
that HXT preserves the supplied triangles and verifies physical face counts
after distribution. This option enables constrained repair and raises an
error if the final minimum scaled Jacobian does not exceed 0.2 or a higher
requested threshold. Changing `cellSize` can help when constraints prevent
repair. Check tet counts and memory at the intended resolution before
choosing this option for a production run.

### Parallel depth intervals for RegionalGeographicBox

For a large tetrahedral box, set `depth_blocks=8` to run eight Gmsh HXT
instances concurrently. Call this example on at least eight MPI ranks.

```python
mesh = uw.meshing.RegionalGeographicBox(
    numElements=(216, 216, 216),
    in_memory=True,
    parallel_partition="morton",
    depth_blocks=8,
    smooth_refinement=False,
    min_scaled_jacobian=0.2,
)
```

The depth count must divide evenly among the intervals. Each interval
uses one rank and defaults to one thread. Additional ranks participate in
Morton partitioning, DMPlex construction and quality repair. Split volumes
require `simplex=True` and HXT (`gmsh_algorithm=10`, selected automatically).
Omitting `depth_blocks` or setting it to 1 retains the single-volume workflow.

Rank 0 builds the original six exterior grids, gathers the interval meshes
and checks matching triangles before joining them. It must hold the complete
mesh during assembly. The joins have no boundary labels. A mismatched seam
or changed exterior triangulation raises an error on all ranks.

The interior tetrahedra can differ from a single-volume mesh. For split
volumes, `gmsh_size_max` optionally caps the requested interior size in mesh
coordinate units. For the example above, `gmsh_size_max=2.505` was tested
with the default WGS84 box in kilometres. Revisit that value when the
domain, resolution or unit scaling changes. The exterior counts still
come from `numElements`.

## Tetrahedral mesh quality

Standard constructors retain the original refinement coordinates by default,
including the usual boundary projections. This applies to file and in-memory
transfer. Leave both quality options unset when a solver relies on physically
nested coordinates. Moving fine vertices can affect multigrid transfers and
adaptive refinement.

- Set `smooth_refinement=True` to smooth refined tetrahedra and repair them
  with a target of 0.2, or supply a different `min_scaled_jacobian`.
- Supply only `min_scaled_jacobian` for repair without smoothing.
- Explicit distributed HXT and eight-block workflows retain their required
  quality checks. Triangles, quadrilaterals and hexahedra skip optimisation.

The target applies to the finest mesh. Earlier levels retain their original
coordinates and can have smaller scaled Jacobians. Uniform refinement gives
PETSc a nested reference-element map. Projecting a boundary or smoothing
vertices can move fine nodes away from their original physical midpoints.
Use the fine mesh's coordinates when evaluating its geometry.

| Constructor | Constraints |
|---|---|
| `UnstructuredSimplexBox` (3D) | Repair can slide vertices along box faces. Edges and corners stay fixed. |
| `BoxInternalBoundary` (3D simplex), `BoxInternalPatch` | Same box constraints, with the internal boundary or named patches fixed. |
| `RegionalGeographicBox` (simplex) | Repair keeps every boundary triangle in its original plane, preserving the discrete geographic surface. |
| `SphericalShell`, `SphericalShellInternalBoundary`, `CubedSphere` (simplex) | Spherical walls and internal layers retain their radii. |
| `RegionalSphericalBox` (simplex), `SegmentofSphere` | Side planes and wall radii are preserved relative to the sphere centre. |
| `SegmentedSphericalShell`, `SegmentedSphericalBall` | Repair allows motion within slice planes. Pole axes remain fixed during repair. |

### Choosing the amount of work

```python
import underworld3 as uw

box = dict(minCoords=(0., 0., 0.), maxCoords=(1., 1., 1.),
           cellSize=1/28, refinement=1, in_memory=True)

# Smooth and repair the refined mesh with the default target of 0.2.
mesh = uw.meshing.UnstructuredSimplexBox(**box, smooth_refinement=True)

# Repair only. Omit the explicit target to disable both steps.
mesh = uw.meshing.UnstructuredSimplexBox(
    **box, smooth_refinement=False, min_scaled_jacobian=0.2,
)
```

An explicit `min_scaled_jacobian` between 0 and 1 also enables optimisation
without refinement. Set `smooth_refinement=False` for repair alone. Only
tetrahedral meshes accept an explicit target.

1. Up to 16 smoothing sweeps reduce the Frobenius condition number of the
   maps from a regular tetrahedron. MPI ranks share vertex corrections.
2. On refined spherical tetrahedra, `radial_grading=True` biases spacing
   towards the smaller radius of each layer. Normalised radius `t` becomes
   `t - 0.35*t*(1-t)`. Grading requires smoothing and defaults to off.
   It moves segmented seams and plane intersections along their radial rays.
3. Repair targets a minimum signed scaled Jacobian above the requested
   threshold. Each active corner contributes a correction weighted by the
   inverse square of its scaled Jacobian. This gives thin cells more influence
   when neighbouring cells compete for a shared vertex. All ranks sum the
   weighted corrections and weights before averaging. For the default
   threshold of 0.2, corners below 0.202 receive corrections towards 0.209.
   All cells touching moved vertices are rechecked, so a corner can become
   active again. Acceptance still requires a global minimum above 0.2.
   The displacement limit starts at 12% of the initial shortest edge and
   grows by at most 10% per sweep, up to 45% of that edge. The worst current
   scaled Jacobian limits growth while very thin cells remain.
   Repair stops after 1,500 iterations or 100 iterations without
   significant progress. If the target is missed, UW3 warns and keeps the best
   minimum from the original mesh and the repair iterates. If the
   refinement inversion guard held vertices off a sphere, optimisation
   is skipped to preserve that safeguard.

At a crease, repair restricts movement to the intersection of the incident
planes. Corners stay fixed. UW3 checks the original planes and orientation of
all sliding triangles before committing the coordinates. Repair changes
neither connectivity nor cell counts. The target is a quality goal.

For simplex `CubedSphere` and `RegionalSphericalBox` meshes, requesting
optimisation selects Delaunay volume meshing unless an explicit regional
algorithm overrides it. This reduces thin cells whose
four vertices lie on the same spherical wall. The base connectivity and
cell count can therefore differ from the legacy advancing-front mesh.
Use `smooth_refinement=False` without a repair target to retain that path.

## Cartesian Meshes

### StructuredQuadBox

```{eval-rst}
.. autofunction:: underworld3.meshing.StructuredQuadBox
```

### UnstructuredSimplexBox

```{eval-rst}
.. autofunction:: underworld3.meshing.UnstructuredSimplexBox
```

### BoxInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.BoxInternalBoundary
```

### BoxInternalPatch

```{eval-rst}
.. autofunction:: underworld3.meshing.BoxInternalPatch
```

## Annulus Meshes

### Annulus

```{eval-rst}
.. autofunction:: underworld3.meshing.Annulus
```

### SegmentofAnnulus

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentofAnnulus
```

### QuarterAnnulus (removed)

```{eval-rst}
.. autofunction:: underworld3.meshing.QuarterAnnulus
```

### AnnulusWithSpokes

```{eval-rst}
.. autofunction:: underworld3.meshing.AnnulusWithSpokes
```

### AnnulusInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.AnnulusInternalBoundary
```

### DiscInternalBoundaries

```{eval-rst}
.. autofunction:: underworld3.meshing.DiscInternalBoundaries
```

## Spherical Meshes

To build a tetrahedral shell with one parallel refinement level, use

```python
import underworld3 as uw

mesh = uw.meshing.SphericalShell(
    radiusInner=0.5, radiusOuter=1.0, cellSize=1/8,
    refinement=1, in_memory=True,
)
```

Each tetrahedron splits into eight children per level. The nominal spacing
of 1/16 in this example does not imply uniform edge lengths.

To measure creation without setting up a solver, run
`mpiexec -n 4 python scripts/sessions/spherical_mesh_only.py --case kramer --ranks 4`.
Use `--file` for the disk comparison. The reported hierarchy time includes
distribution. Peak resident memory includes imports and stops before validation.

### SphericalShell

```{eval-rst}
.. autofunction:: underworld3.meshing.SphericalShell
```

### CubedSphere

```{eval-rst}
.. autofunction:: underworld3.meshing.CubedSphere
```

### SegmentofSphere

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentofSphere
```

### SphericalShellInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.SphericalShellInternalBoundary
```

### SphericalManifold

```{eval-rst}
.. autofunction:: underworld3.meshing.SphericalManifold
```

## Geographic Meshes

Regional meshes defined using longitude/latitude coordinates.

### RegionalSphericalBox

```{eval-rst}
.. autofunction:: underworld3.meshing.RegionalSphericalBox
```

### RegionalGeographicBox

```{eval-rst}
.. autofunction:: underworld3.meshing.RegionalGeographicBox
```

## Segmented Meshes

Meshes with internal segment boundaries for multi-region problems.

### SegmentedSphericalShell

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalShell
```

### SegmentedSphericalSurface2D

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalSurface2D
```

### SegmentedSphericalBall

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalBall
```

## Faults and Internal Boundaries

Tools for creating meshes with fault surfaces and internal boundaries.

### FaultSurface

```{eval-rst}
.. autoclass:: underworld3.meshing.FaultSurface
   :members:
   :show-inheritance:
```

### FaultCollection

```{eval-rst}
.. autoclass:: underworld3.meshing.FaultCollection
   :members:
   :show-inheritance:
```

## Surfaces

Tools for working with surface meshes and embedded boundaries.

### Surface

```{eval-rst}
.. autoclass:: underworld3.meshing.Surface
   :members:
   :show-inheritance:
```

### SurfaceCollection

```{eval-rst}
.. autoclass:: underworld3.meshing.SurfaceCollection
   :members:
   :show-inheritance:
```

### SurfaceVariable

Variables defined on surface meshes.

```{eval-rst}
.. autoclass:: underworld3.meshing.SurfaceVariable
   :members:
   :show-inheritance:
```
