"""
Spherical mesh generation functions for Underworld3.

This module contains mesh generation functions for spherical shells and
3D spherical geometries.
"""

from typing import Optional, Tuple
from enum import Enum

import tempfile
import numpy as np
import petsc4py
from petsc4py import PETSc
import os
import math

import underworld3 as uw
from ._gmsh_transfer import _generation, _configure_volume, _generate_mesh
from underworld3.meshing._mesh_files import mesh_file_dir
from underworld3.meshing._sphere_surface import _generate_volume_on_convex_spheres
from underworld3.discretisation import Mesh
from underworld3 import VarType
from underworld3.coordinates import CoordinateSystemType
from underworld3.discretisation import _gmsh_to_h5 as gmsh2h5
import underworld3.timing as timing
import underworld3.cython.petsc_discretisation

import sympy


@timing.routine_timer_decorator
def SphericalShell(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    cellSize: float = 0.1,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
    parallel_partition=None,
    gmsh_blocks=1,
    hxt_ranks=None,
    gmsh_algorithm=None,
    gmsh_threads=None,
    smooth_refinement=True,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    r"""
    Create a 3D spherical shell mesh.

    Generates a tetrahedral mesh on a full spherical shell (or solid
    sphere if ``radiusInner=0``) using Gmsh's OpenCASCADE geometry
    kernel. Provides :math:`(r, \theta, \phi)` coordinates for
    convenient representation of radial problems.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the spherical shell.
    radiusInner : float, default=0.547
        Inner radius of the spherical shell. Set to 0 for a solid
        sphere extending to the centre.
    cellSize : float, default=0.1
        Far-field target edge length.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply. Each level
        approximately octruples element count.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    smooth_refinement : bool, default=True
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Refined tetrahedra default to 0.2. An explicit
        target also enables optimisation on direct tetrahedral meshes.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    hxt_ranks : int, optional
        Distribute surface and volume generation over 8, 16, 32, 64 or 128 workers.
        Leave gmsh_blocks at 1. Requires in-memory Morton tetrahedra.
    gmsh_blocks : int, default=1
        Set to 8 for concurrent HXT volumes on at least eight MPI ranks.
        Requires in-memory Morton tetrahedra. The minimum scaled Jacobian
        must exceed 0.2 or a higher requested target.
    parallel_partition : str, optional
        For in-memory tetrahedra, choose contiguous, morton or parmetis.
        None retains the original rank-zero construction.
    in_memory : bool, optional
        Transfer first-order cells directly to PETSc without temporary mesh files.
        Supply no filename. Distribution precedes uniform refinement.
    gmsh_algorithm : int, optional
        Override volume meshing with Delaunay (1), HXT (10), or parallel
        Delaunay (11, Gmsh 5). Leave unset for the generator's usual choice.
    gmsh_threads : int, optional
        Number of Gmsh threads on the generating rank.

    Returns
    -------
    Mesh
        A 3D mesh with boundaries:

        - ``Lower``: Inner surface at :math:`r = r_{inner}`
        - ``Upper``: Outer surface at :math:`r = r_{outer}`
        - ``Centre``: Centre point (if radiusInner=0)

        The mesh includes a refinement callback that snaps boundary
        nodes back to true spherical geometry after refinement.

    See Also
    --------
    Annulus : 2D equivalent.
    SphericalShellInternalBoundary : Spherical shell with internal surface.
    CubedSphere : Structured spherical shell mesh.

    Examples
    --------
    Create a spherical shell for mantle convection:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.SphericalShell(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.547,
    ...     cellSize=0.1
    ... )

    Create a solid sphere:

    >>> mesh = uw.meshing.SphericalShell(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.0,
    ...     cellSize=0.1
    ... )

    Notes
    -----
    The inner radius default of 0.547 corresponds approximately to the
    Earth's core-mantle boundary radius ratio (3480/6371).

    The mesh coordinate system provides unit vectors via
    ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: colatitude direction :math:`(\theta)`
    - ``unit_e_2``: longitude direction :math:`(\phi)`

    For free-slip boundary conditions on vector problems (e.g., Stokes),
    use a penalty on the normal velocity component::

        Gamma_N = mesh.Gamma  # discrete normal, or
        Gamma_N = mesh.CoordinateSystem.unit_e_0  # analytic radial
        stokes.add_natural_bc(
            penalty * Gamma_N.dot(v_soln.sym) * Gamma_N, "Upper"
        )

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=True, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Lower = 11
        Upper = 12
        Centre = 1

    import gmsh

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = (
            f"{mesh_file_dir()}/uw_spherical_shell_ro{radiusOuter}_ri{radiusInner}_csize{cellSize}.msh"
        )
    else:
        uw_filename = filename

    from ._hxt_blocks import _validate, _generate, _check_quality, _shell

    block_minimum = _validate(
        gmsh_blocks, in_memory, parallel_partition, True,
        gmsh_algorithm, target, ranks=hxt_ranks,
    )
    if gmsh_blocks == 8 or hxt_ranks is not None:
        target = block_minimum
        if not refinement:
            smooth_refinement = False
        generated = [_generate(
            _shell, (radiusInner, radiusOuter), cellSize, boundaries, "shell", gmsh_threads, ranks=hxt_ranks
        )]
    else:
        with _generation(uw_filename, in_memory, label_mode="shell", parallel_partition=parallel_partition) as generated:
            if uw.mpi.rank == 0:
                gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
                gmsh.model.add("Sphere")

                ball1_tag = gmsh.model.occ.addSphere(0, 0, 0, radiusOuter)

                if radiusInner > 0.0:
                    ball2_tag = gmsh.model.occ.addSphere(0, 0, 0, radiusInner)
                    gmsh.model.occ.cut(
                        [(3, ball1_tag)], [(3, ball2_tag)], removeObject=True, removeTool=True
                    )

                else:
                    # Use the sphere's OCC kernel so the point cannot alias a pole.
                    centre = gmsh.model.occ.addPoint(0.0, 0.0, 0.0, meshSize=cellSize)

                gmsh.option.setNumber("Mesh.CharacteristicLengthMax", cellSize)
                gmsh.model.occ.synchronize()

                surfaces = gmsh.model.getEntities(2)
                volume = gmsh.model.getEntities(3)[0]

                if radiusInner > 0.0:
                    for surface in surfaces:
                        if np.isclose(gmsh.model.get_bounding_box(surface[0], surface[1])[-1], radiusInner):
                            gmsh.model.addPhysicalGroup(
                                surface[0],
                                [surface[1]],
                                boundaries.Lower.value,
                                name=boundaries.Lower.name,
                            )
                            print("Created inner boundary surface")
                        elif np.isclose(
                            gmsh.model.get_bounding_box(surface[0], surface[1])[-1], radiusOuter
                        ):
                            gmsh.model.addPhysicalGroup(
                                surface[0],
                                [surface[1]],
                                boundaries.Upper.value,
                                name=boundaries.Upper.name,
                            )
                            print("Created outer boundary surface")

                    gmsh.model.addPhysicalGroup(volume[0], [volume[1]], 99999)
                    gmsh.model.setPhysicalName(volume[0], 99999, "Elements")

                else:
                    outerSurface = surfaces[0]
                    gmsh.model.addPhysicalGroup(
                        outerSurface[0],
                        [outerSurface[1]],
                        boundaries.Upper.value,
                        name=boundaries.Upper.name,
                    )
                    gmsh.model.addPhysicalGroup(volume[0], [volume[1]], 99999)
                    gmsh.model.setPhysicalName(volume[0], 99999, "Elements")
                    gmsh.model.mesh.embed(0, [centre], 3, volume[1])
                    gmsh.model.addPhysicalGroup(0, [centre], tag=boundaries.Centre.value)
                    gmsh.model.setPhysicalName(
                        0,
                        boundaries.Centre.value,
                        boundaries.Centre.name,
                    )

                gmsh.model.occ.synchronize()

                _configure_volume(gmsh, gmsh_algorithm, gmsh_threads)
                _generate_volume_on_convex_spheres()

    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    def spherical_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        # print(f"Refinement callback - spherical", flush=True)

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 3)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)
        # print(f"Refinement callback - Upper {len(upperIndices)}", flush=True)

        if r_i > 0:
            lower = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
                dm, "Lower"
            )
            coords[lower] *= r_i / R[lower, None]

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    # Correct the distributed linear mesh before constructing coordinate caches.
    if parallel_partition is not None and target is not None and not refinement and not smooth_refinement:
        _improve_tetrahedra(generated[0], target, False, radii={"Lower": radiusInner, "Upper": radiusOuter}, pinned=("Centre",))
        target = None

    new_mesh = Mesh(
        generated[0],
        degree=degree,
        qdegree=qdegree,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_mesh_refinement_callback,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(
            new_mesh, target, smooth_refinement,
            radii={"Lower": radiusInner, "Upper": radiusOuter}, pinned=("Centre",),
            radial_grading=radial_grading,
        )

    class boundary_normals(Enum):
        Lower = 11
        Upper = 12
        Centre = 1

    # Full spherical shell: 3 rigid rotation modes
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),   # rotation about x
        sympy.Matrix([z, 0, -x]),   # rotation about y
        sympy.Matrix([-y, x, 0]),   # rotation about z
    ]

    # Bounding-surface objects for tangent slip: Upper/Lower are radial about the
    # origin at the known radii (see docs/developer/design/boundary-slip-strategy.md).
    from underworld3.meshing.bounding_surface import register_radial_surfaces
    register_radial_surfaces(
        new_mesh, centre=(0.0, 0.0, 0.0),
        label_radius={"Upper": radiusOuter, "Lower": radiusInner})

    if gmsh_blocks == 8 or hxt_ranks is not None:
        _check_quality(new_mesh, block_minimum)
    return new_mesh


@timing.routine_timer_decorator
def SphericalManifold(
    radius: float = 1.0,
    cellSize: float = 0.1,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    r"""
    Create a 2-manifold mesh of a spherical surface, embedded in 3-D.

    Produces a triangular surface mesh with topological dimension
    ``dim=2`` and coordinate dimension ``cdim=3``: a 2-sphere lying in
    Euclidean 3-space. This is the manifold sibling of
    :func:`SphericalShell` (which builds a 3-D volume between two
    radii); both share the spherical coordinate system so
    :math:`(r, \theta, \phi)` accessors are available on either.

    The mesh is generated by building a 3-D ball in gmsh, extracting
    its boundary surface, and meshing only the surface — no volume
    cells are produced. The resulting DM has a clean three-stratum
    chart (cells, edges, vertices) and supports PDEs solved on the
    manifold (Laplace–Beltrami, surface advection-diffusion, surface
    flow).

    Parameters
    ----------
    radius : float, default=1.0
        Radius of the sphere.
    cellSize : float, default=0.1
        Target mesh element size (chord length).
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the gmsh ``.msh`` file.
    refinement : int, optional
        Number of uniform refinement levels to apply.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2-manifold mesh with ``dim=2``, ``cdim=3``. The closed
        sphere has no boundary curve; ``boundaries`` carries a single
        ``Surface`` label covering the whole manifold for
        convenience. The mesh registers spherical coordinate
        accessors (``mesh.X.spherical.r``, ``.theta``, ``.phi``;
        symbolic ``mesh.r`` etc.) the same way :func:`SphericalShell`
        does.

    See Also
    --------
    SphericalShell : 3-D volume sibling.
    extract_surface : extract a manifold from an existing volume mesh's
        boundary (alternative construction path).

    Notes
    -----
    The closed sphere has 3 rigid-body rotation modes (about each
    Cartesian axis) which are recorded on ``mesh._nullspace_rotations``
    just as for ``SphericalShell``. These tangent-to-surface vector
    fields lie in the kernel of the surface Stokes / shallow-water
    operators and must be projected out in solvers.

    Examples
    --------
    Construct a unit-sphere manifold mesh and inspect its dimensions::

        >>> import underworld3 as uw
        >>> sphere = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.1)
        >>> sphere.dim, sphere.cdim
        (2, 3)

    Access spherical coordinates::

        >>> r     = sphere.X.spherical.r        # constant == radius
        >>> theta = sphere.X.spherical.theta    # co-latitude
        >>> phi   = sphere.X.spherical.phi      # longitude
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    class boundaries(Enum):
        Surface = 12  # the manifold itself (closed sphere has no boundary curve)

    import gmsh

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = (
            f"{mesh_file_dir()}/uw_spherical_manifold_r{radius}_csize{cellSize}.msh"
        )
    else:
        uw_filename = filename

    def _build_geometry():
        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("SphericalManifold")

        ball_tag = gmsh.model.occ.addSphere(0, 0, 0, radius)
        gmsh.model.occ.synchronize()

        # Extract the 2-D boundary surfaces of the ball, then discard
        # the volume — we want a surface-only mesh.
        surfaces = gmsh.model.getEntities(2)
        gmsh.model.occ.remove([(3, ball_tag)], recursive=False)
        gmsh.model.occ.synchronize()

        # Tag the surface so it has a name we can refer to.
        surface_dim_tags = [s[1] for s in surfaces]
        gmsh.model.addPhysicalGroup(
            2,
            surface_dim_tags,
            boundaries.Surface.value,
            name=boundaries.Surface.name,
        )

        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", cellSize)
        gmsh.model.mesh.generate(2)  # 2-D mesh in 3-D space

    source = _generate_mesh(_build_geometry, uw_filename, in_memory, coordinate_dim=3)

    if in_memory:
        surface_dm = source
    else:
        # Force the PETSc gmsh reader to preserve the 3-D embedding when
        # loading the 2-D surface mesh. Without this, DMPlexCreateGmsh
        # defaults coordDim = dim (= 2) and drops the z-coordinate, which
        # collapses the manifold to its xy-projection. We load the DM
        # directly here (rather than going through ``_from_gmsh``'s
        # h5 round-trip, which lost the explicit coordinate dimension until
        # #870; ``_from_plexh5`` now restores it), then hand the DM to Mesh()
        # which accepts either a filename or a DMPlex object. A mesh built from
        # a DM has no topology SF, so ``read_checkpoint`` on it needs
        # ``same_layout=True``, or a mesh rebuilt from its checkpoint file.
        # The option is global: left in place it would load every LATER gmsh
        # mesh in this process with three coordinates (a 2-D box after a sphere
        # failed on a 3:2 vector-length mismatch), so it is cleared once consumed.
        PETSc.Options().setValue("dm_plex_gmsh_spacedim", 3)
        try:
            surface_dm = PETSc.DMPlex().createFromFile(
                uw_filename, interpolate=True, comm=PETSc.COMM_WORLD,
            )
        finally:
            PETSc.Options().delValue("dm_plex_gmsh_spacedim")
        surface_dm.setName("uw_mesh")
        surface_dm.markBoundaryFaces("All_Boundaries", 1001)
    assert surface_dm.getCoordinateDim() == 3, (
        f"SphericalManifold expected cdim=3, got "
        f"cdim={surface_dm.getCoordinateDim()} after gmsh load"
    )

    def spherical_manifold_refinement_callback(dm):
        """Snap refined vertices back onto the true sphere."""
        c = dm.getCoordinatesLocal()
        coords = c.array.reshape(-1, 3)
        R = np.sqrt((coords ** 2).sum(axis=1))
        # Every vertex should lie on the sphere — push it back exactly.
        coords *= (radius / np.maximum(R, 1.0e-30)).reshape(-1, 1)
        c.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c)

    def sphere_manifold_return_coords_to_bounds(coords):
        """Project arbitrary R^3 points onto the sphere surface.

        Plugged into ``Mesh.return_coords_to_bounds`` so the SLCN
        semi-Lagrangian trace-back machinery automatically maps each
        Euler-step launch point back to the manifold after sampling
        a tangent velocity field. The Euler step in R^3 leaves the
        surface by O((|v| dt)^2 / R) per substep; this projection
        wipes that drift between substeps. The closed-form sphere
        projection is exact — no kd-tree or per-cell barycentric
        needed for the spherical case.

        Coords are modified in-place AND returned, matching the
        contract used by box/annulus/geographic factories.
        """
        R = np.sqrt((coords ** 2).sum(axis=1))
        scale = radius / np.maximum(R, 1.0e-30)
        coords *= scale.reshape(-1, 1)
        return coords

    new_mesh = Mesh(
        surface_dm,
        degree=degree,
        qdegree=qdegree,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_manifold_refinement_callback,
        return_coords_to_bounds=sphere_manifold_return_coords_to_bounds,
        verbose=verbose,
    )

    # The closed sphere has 3 rigid-body rotation modes — same as
    # SphericalShell. These tangent-to-surface vector fields live in
    # the kernel of surface Stokes / shallow-water operators and need
    # projecting out at solve time.
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),   # rotation about x
        sympy.Matrix([z, 0, -x]),   # rotation about y
        sympy.Matrix([-y, x, 0]),   # rotation about z
    ]

    return new_mesh


@timing.routine_timer_decorator
def SphericalShellInternalBoundary(
    radiusOuter: float = 1.0,
    radiusInternal: float = 0.8,
    radiusInner: float = 0.547,
    cellSize: float = 0.1,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    write_mesh_files_only=False,
    *,
    in_memory=False,
    parallel_partition=None,
    gmsh_blocks=1,
    hxt_ranks=None,
    gmsh_algorithm=None,
    gmsh_threads=None,
    smooth_refinement=True,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    """
    Generates a spherical shell with an internal boundary using Gmsh. The function creates a 3D mesh of a spherical shell
    defined by outer, internal, and inner radii. Mesh size, polynomial degree, and Gmsh verbosity can be customized.

    Parameters
    ----------
    radiusOuter : float, optional
        The outer radius of the spherical shell. Default is 1.0.
    radiusInternal : float, optional
        The radius of the internal boundary. Default is 0.8.
    radiusInner : float, optional
        The inner radius of the spherical shell. Default is 0.547.
    cellSize : float, optional
        The target size for the mesh elements. Default is 0.1.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, optional
        The quadrature degree for integration. Default is 2.
    filename : str, optional
        The name of the file where the mesh will be saved. Default is None.
    refinement : optional
        Refinement level for the mesh. Default is None.
    gmsh_verbosity : int, optional
        Gmsh output verbosity (0=quiet). Default is 0.
    verbose : bool, optional
        If True, print additional information. Default is False.
    write_mesh_files_only : bool, optional
        If True, write the Gmsh ``.msh`` and PETSc ``.msh.h5`` files, return
        the HDF5 path as a string, and stop without constructing an in-memory
        Underworld mesh. This skips HDF5 reloading, coordinate-system setup,
        and cell-region classification. If False, return a fully initialized
        :class:`underworld3.discretisation.Mesh`, including the ``Inner`` and
        ``Outer`` cell-region labels. Default is False.

    smooth_refinement : bool, default=True
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Refined tetrahedra default to 0.2. An explicit
        target also enables optimisation on direct tetrahedral meshes.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    hxt_ranks : int, optional
        Distribute surface and volume generation over 8, 16, 32, 64 or 128 workers.
        Leave gmsh_blocks at 1. Requires in-memory Morton tetrahedra.
    gmsh_blocks : int, default=1
        Set to 8 for concurrent HXT volumes on at least eight MPI ranks.
        Requires in-memory Morton tetrahedra. The minimum scaled Jacobian
        must exceed 0.2 or a higher requested target.
    parallel_partition : str, optional
        Use "morton", "contiguous" or "parmetis" for distributed construction
        of in-memory tetrahedra. None keeps the original transfer.
    in_memory : bool, optional
        Transfer first-order cells directly to PETSc without temporary mesh files.
        Supply no filename. Distribution precedes uniform refinement.
    gmsh_algorithm : int, optional
        Override volume meshing with Delaunay (1), HXT (10), or parallel
        Delaunay (11, Gmsh 5). Leave unset for the generator's usual choice.
    gmsh_threads : int, optional
        Number of Gmsh threads on the generating rank.

    Returns
    -------
    Mesh or str
        The PETSc HDF5 path when ``write_mesh_files_only=True``; otherwise, a
        fully initialized spherical-shell mesh.

    Examples
    --------
    >>> mesh = uw.meshing.SphericalShellInternalBoundary(
    ...     radiusOuter=2.0,
    ...     radiusInternal=1.5,
    ...     radiusInner=1.0,
    ...     cellSize=0.05,
    ... )
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=True, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Centre = 1
        Lower = 11
        Internal = 12
        Upper = 13

    # Gmsh embeds the Internal surface in one OCC volume, so it supplies no
    # Inner/Outer volume groups. Their labels are reconstructed from fitted
    # mesh connectivity below, with Internal facets acting as barriers.
    class regions(Enum):
        Inner = 101
        Outer = 102

    import gmsh

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory and write_mesh_files_only:
        raise ValueError("in_memory=True cannot write mesh files")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_spherical_shell_ro{radiusOuter}_rint{radiusInternal}_ri{radiusInner}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    if radiusInner <= 0:
        raise ValueError("The inner radius must be greater than 0.")
    if not radiusInner < radiusInternal < radiusOuter:
        raise ValueError(
            "SphericalShellInternalBoundary requires "
            "radiusInner < radiusInternal < radiusOuter."
        )

    from ._hxt_blocks import _validate, _generate, _check_quality, _shell

    block_minimum = _validate(
        gmsh_blocks, in_memory, parallel_partition, True,
        gmsh_algorithm, target, ranks=hxt_ranks,
    )
    if gmsh_blocks == 8 or hxt_ranks is not None:
        target = block_minimum
        if not refinement:
            smooth_refinement = False
        generated = [_generate(
            _shell, (radiusInner, radiusOuter, radiusInternal), cellSize, boundaries, "shell", gmsh_threads, ranks=hxt_ranks
        )]
    else:
        with _generation(uw_filename, in_memory, label_mode="shell", parallel_partition=parallel_partition) as generated:
            if uw.mpi.rank == 0:
                gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
                gmsh.model.add("SphereShell_with_Internal_Surface")

                # Create the spherical shell volume.
                outer = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radiusOuter)
                inner = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radiusInner)
                gmsh.model.occ.cut(
                    [(3, outer)],
                    [(3, inner)],
                    removeObject=True,
                    removeTool=True,
                )

                # Create an internal shell only to obtain a clean spherical surface at
                # radiusInternal. That surface is embedded into the shell volume below;
                # the duplicate volume and duplicate lower surface are removed before
                # meshing.
                internal = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radiusInternal)
                inner_copy = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, radiusInner)
                gmsh.model.occ.cut(
                    [(3, internal)],
                    [(3, inner_copy)],
                    removeObject=True,
                    removeTool=True,
                )

                gmsh.model.occ.synchronize()
                gmsh.option.setNumber("Mesh.CharacteristicLengthMax", cellSize)

                def bbox_radius(dimtag):
                    """Estimate a concentric sphere radius from the bounding box."""
                    bb = gmsh.model.get_bounding_box(dimtag[0], dimtag[1])
                    return np.sqrt(bb[3]**2 + bb[4]**2 + bb[5]**2) / np.sqrt(3.0)

                # TODO(BUG): the radii are told apart to within half a cell size, so a cell
                # size of twice the gap between two radii or more matches both (radii 0.75
                # and 1.0 at cell size 0.5 raise below). The tolerance belongs to the radii,
                # not the cell size.
                volumes = gmsh.model.getEntities(3)
                # The OCC radii are exact, so a surface or volume is told from its
                # neighbour by a fraction of the gap between the radii. Half a cell, the
                # earlier tolerance, is the whole gap on a coarse shell (#949).
                radius_tolerance = 0.25 * min(radiusOuter - radiusInternal,
                                              radiusInternal - radiusInner)
                shell_vols = [
                    vol
                    for vol in volumes
                    if np.isclose(bbox_radius(vol), radiusOuter, atol=radius_tolerance)
                ]
                duplicate_vols = [
                    vol
                    for vol in volumes
                    if np.isclose(bbox_radius(vol), radiusInternal, atol=radius_tolerance)
                ]

                if len(shell_vols) != 1:
                    raise RuntimeError(
                        "Could not identify the spherical-shell volume while building "
                        "SphericalShellInternalBoundary."
                    )

                shell_vol = shell_vols[0]
                shell_boundary = {
                    dimtag[1]
                    for dimtag in gmsh.model.getBoundary([shell_vol], oriented=False, recursive=False)
                    if dimtag[0] == 2
                }

                lower_surface_tags = []
                internal_surface_tags = []
                upper_surface_tags = []
                duplicate_lower_tags = []

                for surface in gmsh.model.getEntities(2):
                    surface_tag = surface[1]
                    r_est = bbox_radius(surface)
                    if np.isclose(r_est, radiusInner, atol=radius_tolerance):
                        if surface_tag in shell_boundary:
                            lower_surface_tags.append(surface_tag)
                        else:
                            duplicate_lower_tags.append(surface_tag)
                    elif np.isclose(r_est, radiusOuter, atol=radius_tolerance):
                        upper_surface_tags.append(surface_tag)
                    elif np.isclose(r_est, radiusInternal, atol=radius_tolerance):
                        internal_surface_tags.append(surface_tag)

                if not lower_surface_tags or not upper_surface_tags or not internal_surface_tags:
                    raise RuntimeError(
                        "Could not identify Lower, Internal, and Upper spherical surfaces "
                        "while building SphericalShellInternalBoundary."
                    )

                gmsh.model.mesh.embed(2, internal_surface_tags, shell_vol[0], shell_vol[1])

                remove_dimtags = duplicate_vols + [(2, tag) for tag in duplicate_lower_tags]
                if remove_dimtags:
                    gmsh.model.remove_entities(remove_dimtags, recursive=False)
                    gmsh.model.occ.remove(remove_dimtags, recursive=False)
                    gmsh.model.occ.synchronize()

                gmsh.model.addPhysicalGroup(
                    2, lower_surface_tags, boundaries.Lower.value, name=boundaries.Lower.name
                )
                gmsh.model.addPhysicalGroup(
                    2, internal_surface_tags, boundaries.Internal.value, name=boundaries.Internal.name
                )
                gmsh.model.addPhysicalGroup(
                    2, upper_surface_tags, boundaries.Upper.value, name=boundaries.Upper.name
                )

                gmsh.model.addPhysicalGroup(shell_vol[0], [shell_vol[1]], 99999, "Elements")

                _configure_volume(gmsh, gmsh_algorithm, gmsh_threads)
                _generate_volume_on_convex_spheres()

    if write_mesh_files_only:
        return gmsh2h5(
            uw_filename,
            markVertices=True,
            useRegions=True,
            useMultipleTags=True,
        )

    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    # Refinement places the new vertices of each of the three surfaces on the chords
    # of the coarse one; the callback moves them back onto their spheres, the
    # embedded Internal surface included, so that the refined mesh is on the spheres
    # registered for it below (#949 item 3).
    def spherical_mesh_refinement_callback(dm):
        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 3)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2)

        for label, radius in (("Upper", radiusOuter), ("Lower", radiusInner),
                              ("Internal", radiusInternal)):
            indices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
                dm, label
            )
            coords[indices] *= radius / R[indices].reshape(-1, 1)

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    if target is not None:
        quality_options = dict(
            radii={"Lower": radiusInner, "Internal": radiusInternal, "Upper": radiusOuter}, pinned=("Centre",),
            radial_grading=radial_grading,
        )
        if parallel_partition is not None and not refinement and not smooth_refinement:
            _improve_tetrahedra(generated[0], target, False, **quality_options)
            target = None

    new_mesh = Mesh(
        generated[0],
        degree=degree,
        qdegree=qdegree,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_mesh_refinement_callback,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(new_mesh, target, smooth_refinement, **quality_options)

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Internal = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0

    # Consumed by Mesh.canonical_normal — mesh.Gamma on the Internal
    # boundary resolves to this analytic radial normal (issue #327).
    new_mesh.boundary_normals = boundary_normals

    new_mesh.regions = regions

    # A tetrahedron outside the chordal interface can have every vertex on
    # the sphere and a centroid below radiusInternal. Label the actual fitted
    # sides by topology, not by a smooth-sphere radius test.
    from underworld3.utilities._fitted_regions import _label_fitted_shell_regions

    _label_fitted_shell_regions(
        new_mesh.dm,
        (boundaries.Lower.name, boundaries.Lower.value),
        (boundaries.Upper.name, boundaries.Upper.value),
        (boundaries.Internal.name, boundaries.Internal.value),
        (regions.Inner.name, regions.Inner.value),
        (regions.Outer.name, regions.Outer.value),
    )

    # Full spherical shell with internal boundary: 3 rigid rotation modes
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),
        sympy.Matrix([z, 0, -x]),
        sympy.Matrix([-y, x, 0]),
    ]

    # Radial bounding surfaces: Upper/Lower slip+snap as usual; the embedded
    # Internal sphere is INTERIOR — adapt() snaps refinement onto its true
    # radius, but the movers keep its nodes pinned (interface motion is
    # physics-owned, 2026-07 round-3b ruling).
    from underworld3.meshing.bounding_surface import register_radial_surfaces
    register_radial_surfaces(
        new_mesh, centre=(0.0, 0.0, 0.0),
        label_radius={"Upper": radiusOuter, "Lower": radiusInner,
                      "Internal": radiusInternal},
        interior=("Internal",))

    if gmsh_blocks == 8 or hxt_ranks is not None:
        _check_quality(new_mesh, block_minimum)
    return new_mesh


@timing.routine_timer_decorator
def SegmentofSphere(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    longitudeExtent: float = 90.0,
    latitudeExtent: float = 90.0,
    cellSize: float = 0.1,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    centroid: Tuple = (0.0, 0.0, 0.0),
    *,
    in_memory=False,
    parallel_partition=None,
    gmsh_blocks=1,
    hxt_ranks=None,
    smooth_refinement=True,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    """
    Generates a segment of a sphere using Gmsh. This function creates a 3D mesh of a spherical segment defined by outer and inner radii,
    and the extent in longitude and latitude. The mesh can be customized in terms of size, polynomial degree, and verbosity.

    Parameters
    ----------
    radiusOuter : float, optional
        The outer radius of the spherical segment. Default is 1.0.
    radiusInner : float, optional
        The inner radius of the spherical segment. Default is 0.547.
    longitudeExtent : float, optional
        The angular extent in longitude (degrees). Default is 90.0.
    latitudeExtent : float, optional
        The angular extent in latitude (degrees). Default is 90.0.
    cellSize : float, optional
        The target size for the mesh elements. Default is 0.1.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, optional
        The quadrature degree for integration. Default is 2.
    smooth_refinement : bool, default=True
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Refined tetrahedra default to 0.2. An explicit
        target also enables optimisation on direct tetrahedral meshes.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    hxt_ranks : int, optional
        Distribute surface and volume generation over 8, 16, 32, 64 or 128 workers.
        Leave gmsh_blocks at 1. Requires in-memory Morton tetrahedra.
    gmsh_blocks : int, default=1
        Set to 8 for concurrent HXT volumes on at least eight MPI ranks.
        Requires in-memory Morton tetrahedra. The minimum scaled Jacobian
        must exceed 0.2 or a higher requested target.
    parallel_partition : str, optional
        Use "morton", "contiguous" or "parmetis" for distributed construction
        of in-memory tetrahedra. None keeps the original transfer.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        The name of the file where the mesh will be saved. Default is None.
    refinement : optional
        Refinement level for the mesh. Default is None.
    gmsh_verbosity : int, optional
        Gmsh output verbosity (0=quiet). Default is 0.
    verbose : bool, optional
        If True, print additional information. Default is False.
    centroid : tuple of float, optional
        The coordinates of the centroid of the sphere segment.
        Default is (0.0, 0.0, 0.0).

    Returns
    -------
    Mesh
        The generated spherical segment mesh.

    Examples
    --------
    >>> mesh = uw.meshing.SegmentofSphere(
    ...     radiusOuter=2.0,
    ...     radiusInner=1.0,
    ...     longitudeExtent=120.0,
    ...     latitudeExtent=60.0,
    ...     cellSize=0.05,
    ... )
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=True, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Lower = 11
        Upper = 12
        East = 13
        West = 14
        South = 15
        North = 16

    import gmsh

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_segmentofsphere_ro{radiusOuter}_ri{radiusInner}_longext{longitudeExtent}_latext{latitudeExtent}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    if radiusInner <= 0 or not (0 < longitudeExtent < 180) or not (0 < latitudeExtent < 180):
        raise ValueError(
            "Invalid input parameters: "
            "radiusInner must be greater than 0, "
            "and longitudeExtent and latitudeExtent must be within the range (0, 180)."
        )

    def _build_geometry():

        def getSphericalXYZ(point):
            """
            Perform Cubed-sphere projection on coordinates.
            Converts (radius, lon, lat) in spherical region to (x, y, z) in spherical region.

            Parameters
            ----------
            Input:
                Coordinates in rthetaphi format (radius, lon, lat)
            Output
                Coordinates in XYZ format (x, y, z)
            """

            (x, y) = (
                math.tan(point[1] * math.pi / 180.0),
                math.tan(point[2] * math.pi / 180.0),
            )
            d = point[0] / math.sqrt(x**2 + y**2 + 1)
            coordX, coordY, coordZ = (
                centroid[0] + d * x,
                centroid[1] + d * y,
                centroid[2] + d,
            )

            return (coordX, coordY, coordZ)

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("SegmentOfSphere")

        p0 = gmsh.model.geo.addPoint(centroid[0], centroid[1], centroid[2], meshSize=cellSize)

        # Create segment of sphere
        dim = 3

        long_half = longitudeExtent / 2
        lat_half = latitudeExtent / 2

        pt1 = getSphericalXYZ((radiusInner, -long_half, -lat_half))
        pt2 = getSphericalXYZ((radiusInner, long_half, -lat_half))
        pt3 = getSphericalXYZ((radiusInner, long_half, lat_half))
        pt4 = getSphericalXYZ((radiusInner, -long_half, lat_half))
        pt5 = getSphericalXYZ((radiusOuter, -long_half, -lat_half))
        pt6 = getSphericalXYZ((radiusOuter, long_half, -lat_half))
        pt7 = getSphericalXYZ((radiusOuter, long_half, lat_half))
        pt8 = getSphericalXYZ((radiusOuter, -long_half, lat_half))

        p1 = gmsh.model.geo.addPoint(pt1[0], pt1[1], pt1[2], meshSize=cellSize)
        p2 = gmsh.model.geo.addPoint(pt2[0], pt2[1], pt2[2], meshSize=cellSize)
        p3 = gmsh.model.geo.addPoint(pt3[0], pt3[1], pt3[2], meshSize=cellSize)
        p4 = gmsh.model.geo.addPoint(pt4[0], pt4[1], pt4[2], meshSize=cellSize)
        p5 = gmsh.model.geo.addPoint(pt5[0], pt5[1], pt5[2], meshSize=cellSize)
        p6 = gmsh.model.geo.addPoint(pt6[0], pt6[1], pt6[2], meshSize=cellSize)
        p7 = gmsh.model.geo.addPoint(pt7[0], pt7[1], pt7[2], meshSize=cellSize)
        p8 = gmsh.model.geo.addPoint(pt8[0], pt8[1], pt8[2], meshSize=cellSize)

        l1 = gmsh.model.geo.addCircleArc(p1, p0, p2)
        l2 = gmsh.model.geo.addCircleArc(p2, p0, p3)
        l3 = gmsh.model.geo.addCircleArc(p3, p0, p4)
        l4 = gmsh.model.geo.addCircleArc(p4, p0, p1)
        l5 = gmsh.model.geo.addCircleArc(p5, p0, p6)
        l6 = gmsh.model.geo.addCircleArc(p6, p0, p7)
        l7 = gmsh.model.geo.addCircleArc(p7, p0, p8)
        l8 = gmsh.model.geo.addCircleArc(p8, p0, p5)
        l9 = gmsh.model.geo.addLine(p5, p1)
        l10 = gmsh.model.geo.addLine(p2, p6)
        l11 = gmsh.model.geo.addLine(p7, p3)
        l12 = gmsh.model.geo.addLine(p4, p8)

        cl = gmsh.model.geo.addCurveLoop((l1, l2, l3, l4))
        lower = gmsh.model.geo.addSurfaceFilling([cl], tag=boundaries.Lower.value)

        cl = gmsh.model.geo.addCurveLoop((l5, l6, l7, l8))
        upper = gmsh.model.geo.addSurfaceFilling([cl], tag=boundaries.Upper.value)

        cl = gmsh.model.geo.addCurveLoop((l10, l6, l11, -l2))
        east = gmsh.model.geo.addPlaneSurface([cl], tag=boundaries.East.value)

        cl = gmsh.model.geo.addCurveLoop((l9, -l4, l12, l8))
        west = gmsh.model.geo.addPlaneSurface([cl], tag=boundaries.West.value)

        cl = gmsh.model.geo.addCurveLoop((l1, l10, -l5, l9))
        south = gmsh.model.geo.addPlaneSurface([cl], tag=boundaries.South.value)

        cl = gmsh.model.geo.addCurveLoop((-l3, -l11, l7, -l12))
        north = gmsh.model.geo.addPlaneSurface([cl], tag=boundaries.North.value)

        sloop = gmsh.model.geo.addSurfaceLoop([south, east, north, upper, west, lower])
        volume = gmsh.model.geo.addVolume([sloop])

        gmsh.model.geo.synchronize()

        # Add Physical groups
        for b in boundaries:
            tag = b.value
            name = b.name
            gmsh.model.addPhysicalGroup(2, [tag], tag)
            gmsh.model.setPhysicalName(2, tag, name)

        # Add the volume entity to a physical group with a high tag number (99999) and name it "Elements"
        gmsh.model.addPhysicalGroup(3, [volume], 99999)
        gmsh.model.setPhysicalName(3, 99999, "Elements")

        gmsh.model.occ.synchronize()

        _generate_volume_on_convex_spheres(centre=centroid)

    from ._hxt_blocks import _validate, _generate, _check_quality, _segment

    block_minimum = _validate(
        gmsh_blocks, in_memory, parallel_partition, True,
        None, target, ranks=hxt_ranks,
    )
    if gmsh_blocks == 8 or hxt_ranks is not None:
        target = block_minimum
        if not refinement:
            smooth_refinement = False
        source = _generate(
            _segment, (radiusInner, radiusOuter, longitudeExtent, latitudeExtent, centroid), cellSize, boundaries, "regions", ranks=hxt_ranks
        )
    else:
        source = _generate_mesh(_build_geometry, uw_filename, in_memory, parallel_partition=parallel_partition)

    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    # The walls are spheres about ``centroid``, so the snap is about it: about
    # the origin, a centroid off it moved the wall vertices off their sphere at
    # refinement (#949: Lower vertices 0.25 to 0.55 from the centroid against a
    # wall at 0.547, with the centroid at (0, 0, 0.3)).
    def spherical_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 3)
        centre = np.asarray(centroid, dtype=float)
        offset = coords - centre
        R = np.sqrt((offset ** 2).sum(axis=1))

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] = centre + offset[upperIndices] * (
            r_o / R[upperIndices].reshape(-1, 1))

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )
        coords[lowerIndices] = centre + offset[lowerIndices] * (
            r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1)))

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    if target is not None:
        tx, ty = np.tan(np.radians([longitudeExtent, latitudeExtent]) / 2)
        quality_options = dict(
            radii={"Lower": radiusInner, "Upper": radiusOuter}, centre=centroid,
            sides={
                "East": (1, 0, -tx), "West": (1, 0, tx),
                "North": (0, 1, -ty), "South": (0, 1, ty),
            },
            radial_grading=radial_grading,
        )
        if parallel_partition is not None and not refinement and not smooth_refinement:
            _improve_tetrahedra(source, target, False, **quality_options)
            target = None

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_mesh_refinement_callback,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(new_mesh, target, smooth_refinement, **quality_options)

    class boundary_normals(Enum):
        Lower = 11
        Upper = 12
        East = 13
        West = 14
        South = 15
        North = 16

    if gmsh_blocks == 8 or hxt_ranks is not None:
        _check_quality(new_mesh, block_minimum)
    return new_mesh


@timing.routine_timer_decorator
def CubedSphere(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    numElements: int = 5,
    degree: int = 1,
    qdegree: int = 2,
    simplex: bool = False,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
    smooth_refinement=True,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    r"""
    Create a cubed-sphere mesh with structured elements.

    Generates a spherical shell mesh using the cubed-sphere projection,
    which maps six cube faces onto the sphere. Produces hexahedral
    elements (or tetrahedra if ``simplex=True``) with uniform resolution.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the spherical shell.
    radiusInner : float, default=0.547
        Inner radius of the spherical shell.
    numElements : int, default=5
        Number of elements along each edge of each cube face. Total
        elements approximately ``6 * numElements^2`` per radial layer.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    simplex : bool, default=False
        If False, use hexahedra. Tetrahedral quality optimisation uses
        Delaunay volume meshing to avoid cells with four vertices on a wall.
        Disabling optimisation retains the original advancing-front method.
    smooth_refinement : bool, default=True
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Refined tetrahedra default to 0.2. An explicit
        target also enables optimisation on direct tetrahedral meshes.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 3D mesh with boundaries:

        - ``Lower``: Inner surface at :math:`r = r_{inner}`
        - ``Upper``: Outer surface at :math:`r = r_{outer}`

    See Also
    --------
    SphericalShell : Unstructured tetrahedral spherical mesh.
    SegmentofSphere : Partial spherical shell.

    Examples
    --------
    Create a cubed-sphere mesh with 10 elements per edge:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.CubedSphere(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.55,
    ...     numElements=10
    ... )

    Notes
    -----
    The cubed-sphere projection avoids polar singularities present in
    latitude-longitude grids, providing quasi-uniform element sizes
    across the sphere. This is particularly advantageous for global
    geodynamics simulations.

    The mesh coordinate system provides unit vectors via
    ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: colatitude direction :math:`(\theta)`
    - ``unit_e_2``: longitude direction :math:`(\phi)`

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=simplex, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Lower = 1
        Upper = 2

    r1 = radiusInner / np.sqrt(3)
    r2 = radiusOuter / np.sqrt(3)

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = f"{mesh_file_dir()}/uw_cubed_spherical_shell_ro{radiusOuter}_ri{radiusInner}_elts{numElements}_plex{simplex}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        # The advancing-front algorithm can put all four vertices of a
        # tetrahedron on the same wall. Snapping its children to the sphere
        # then leaves no interior vertex for quality repair.
        gmsh.option.setNumber("Mesh.Algorithm3D", 1 if target is not None else 4)
        gmsh.model.add("Cubed Sphere")

        center_point = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, tag=1)

        gmsh.model.geo.addPoint(r2, r2, -r2, tag=2)
        gmsh.model.geo.addPoint(-r2, r2, -r2, tag=3)
        gmsh.model.geo.addPoint(-r2, -r2, -r2, tag=4)
        gmsh.model.geo.addPoint(r2, -r2, -r2, tag=5)

        gmsh.model.geo.addCircleArc(3, 1, 2, tag=1)
        gmsh.model.geo.addCircleArc(2, 1, 5, tag=2)
        gmsh.model.geo.addCircleArc(5, 1, 4, tag=3)
        gmsh.model.geo.addCircleArc(4, 1, 3, tag=4)

        gmsh.model.geo.addCurveLoop([1, 2, 3, 4], tag=1)
        gmsh.model.geo.addSurfaceFilling([1], tag=1, sphereCenterTag=1)

        gmsh.model.geo.addPoint(r1, r1, -r1, tag=6)
        gmsh.model.geo.addPoint(-r1, r1, -r1, tag=7)
        gmsh.model.geo.addPoint(-r1, -r1, -r1, tag=8)
        gmsh.model.geo.addPoint(r1, -r1, -r1, tag=9)

        gmsh.model.geo.addCircleArc(7, 1, 6, tag=5)
        gmsh.model.geo.addCircleArc(6, 1, 9, tag=6)
        gmsh.model.geo.addCircleArc(9, 1, 8, tag=7)
        gmsh.model.geo.addCircleArc(8, 1, 7, tag=8)

        gmsh.model.geo.addCurveLoop([5, 6, 7, 8], tag=2)
        gmsh.model.geo.addSurfaceFilling([2], tag=2, sphereCenterTag=1)

        gmsh.model.geo.addLine(2, 6, tag=9)
        gmsh.model.geo.addLine(3, 7, tag=10)
        gmsh.model.geo.addLine(5, 9, tag=11)
        gmsh.model.geo.addLine(4, 8, tag=12)

        gmsh.model.geo.addCurveLoop([3, 12, -7, -11], tag=3)
        gmsh.model.geo.addSurfaceFilling([3], tag=3)

        gmsh.model.geo.addCurveLoop([10, 5, -9, -1], tag=4)
        gmsh.model.geo.addSurfaceFilling([4], tag=4)

        gmsh.model.geo.addCurveLoop([9, 6, -11, -2], tag=5)
        gmsh.model.geo.addSurfaceFilling([5], tag=5)

        gmsh.model.geo.addCurveLoop([12, 8, -10, -4], tag=6)
        gmsh.model.geo.addSurfaceFilling([6], tag=6)

        gmsh.model.geo.addSurfaceLoop([2, 4, 6, 3, 1, 5], tag=1)
        gmsh.model.geo.addVolume([1], tag=1)

        # Make copies
        gmsh.model.geo.rotate(
            gmsh.model.geo.copy([(3, 1)]), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, np.pi / 2.0
        )
        gmsh.model.geo.rotate(gmsh.model.geo.copy([(3, 1)]), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, np.pi)
        gmsh.model.geo.rotate(
            gmsh.model.geo.copy([(3, 1)]),
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            3.0 * np.pi / 2.0,
        )
        gmsh.model.geo.rotate(
            gmsh.model.geo.copy([(3, 1)]), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, np.pi / 2.0
        )
        gmsh.model.geo.rotate(
            gmsh.model.geo.copy([(3, 1)]), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -np.pi / 2.0
        )

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(2, [1, 34, 61, 88, 115, 137], boundaries.Upper.value)
        gmsh.model.setPhysicalName(2, boundaries.Upper.value, "Upper")

        gmsh.model.addPhysicalGroup(2, [2, 14, 41, 68, 95, 117], boundaries.Lower.value)
        gmsh.model.setPhysicalName(2, boundaries.Lower.value, "Lower")

        gmsh.model.addPhysicalGroup(3, [1, 13, 40, 67, 94, 116], 99999)
        gmsh.model.setPhysicalName(3, 99999, "Elements")

        for _, line in gmsh.model.get_entities(1):
            gmsh.model.mesh.setTransfiniteCurve(line, numNodes=numElements + 1)

        # On the legacy path a crease between wall patches is not reached by
        # the surface-by-surface flips below, so refinement holds back vertices off the
        # wall (#949). Measured on development 2026-11-21, vertices held: numElements
        # 2: 0 at refinement 1, 24 at 2; numElements 3: 1 and 21; numElements 4: 0
        # and 0. The transfinite arrangement does not cure it: "AlternateRight" is
        # the best (0 and 4 at numElements 3), and numElements 2 at refinement 2
        # holds 24 under every arrangement.
        for _, surface in gmsh.model.get_entities(2):
            gmsh.model.mesh.setTransfiniteSurface(surface)
            if not simplex:
                gmsh.model.mesh.set_recombine(2, surface)

        if not simplex:
            for _, volume in gmsh.model.get_entities(3):
                gmsh.model.mesh.set_transfinite_volume(volume)
                # if not simplex:
                gmsh.model.mesh.set_recombine(3, volume)

        # Generate Mesh
        _generate_volume_on_convex_spheres()

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    def sphere_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        ## Note these numbers should not be hard-wired

        coords[outside, :] *= 0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))

        return coords

    def spherical_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        # print(f"Refinement callback - spherical", flush=True)

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 3)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)
        # print(f"Refinement callback - Upper {len(upperIndices)}", flush=True)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))
        # print(f"Refinement callback - Lower {len(lowerIndices)}", flush=True)

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    # what to do when the refinement holds wall vertices back (#949, item 1):
    # measured on development, a simplex mesh at numElements 4 held none at
    # refinement 1 and 2, where 2 and 3 held up to 24
    spherical_mesh_refinement_callback.remedy = (
        "CubedSphere(simplex=True) leaves them on a crease between two wall "
        "patches (#949). numElements=4 held none at refinements 1 and 2 "
        "(measured); simplex=False has no such crease."
        if simplex else None)

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_mesh_refinement_callback,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        return_coords_to_bounds=sphere_return_coords_to_bounds,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(
            new_mesh, target, smooth_refinement,
            radii={"Lower": radiusInner, "Upper": radiusOuter},
            radial_grading=radial_grading,
        )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Full cubed sphere: 3 rigid rotation modes
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),
        sympy.Matrix([z, 0, -x]),
        sympy.Matrix([-y, x, 0]),
    ]

    # Bounding-surface objects for tangent slip: Upper/Lower are radial about the
    # origin at the known radii (see docs/developer/design/boundary-slip-strategy.md).
    from underworld3.meshing.bounding_surface import register_radial_surfaces
    register_radial_surfaces(
        new_mesh, centre=(0.0, 0.0, 0.0),
        label_radius={"Upper": radiusOuter, "Lower": radiusInner})

    return new_mesh
