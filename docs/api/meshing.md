# Meshing

```{eval-rst}
.. automodule:: underworld3.meshing
   :no-members:
```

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

## Annulus Meshes

### Annulus

```{eval-rst}
.. autofunction:: underworld3.meshing.Annulus
```

### QuarterAnnulus

```{eval-rst}
.. autofunction:: underworld3.meshing.QuarterAnnulus
```

### SegmentofAnnulus

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentofAnnulus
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

For tetrahedral shells, pass `in_memory=True` to transfer Gmsh nodes,
tetrahedra and physical groups directly to PETSc. Omit `filename`.
This skips intermediate MSH and HDF5 files. The default file path is unchanged.

```python
import underworld3 as uw

mesh = uw.meshing.SphericalShell(
    radiusInner=0.5, radiusOuter=1.0, cellSize=1/8,
    refinement=1, in_memory=True,
)
```

Rank zero builds the entire base mesh. PETSc distributes it, then refines
each tetrahedron into eight children per level. A nominal spacing of 1/16
in this example does not imply uniform edge lengths. Use a base that fits
on rank zero. The same option works with `SphericalShellInternalBoundary`
and `RegionalSphericalBox(simplex=True)`.

### Refined tetrahedral shell quality

With `refinement=1` or higher, `SphericalShell`, `SphericalShellInternalBoundary`
and `RegionalSphericalBox(simplex=True)` optimise the finest mesh by default.
This works with both file and in-memory transfer. Direct meshes and hexahedra
are unchanged.

1. Up to 16 smoothing sweeps reduce the Frobenius condition number of the
   maps from a regular tetrahedron. MPI ranks share vertex corrections.
2. Optional `radial_grading=True` concentrates points towards the inner
   radius of each layer. Within a layer, normalised radius `t` becomes
   `t - 0.35*t*(1-t)` before repair.
3. Repair targets a minimum signed scaled Jacobian above 0.2. If constraints
   prevent this, UW3 warns and retains the best minimum from the original
   mesh and repair iterates. If the refinement inversion guard already held
   vertices off a sphere, UW3 skips optimisation to preserve that safeguard.

The process moves vertices without changing cell counts, connectivity or the
number of multigrid levels. Spherical walls and fitted interfaces retain their
radii. Regional side vertices stay fixed during smoothing. Grading moves them
along radial rays and repair restricts motion to the side planes. Set
`smooth_refinement=False` to skip both smoothing and repair. Radial grading
requires smoothing.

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
