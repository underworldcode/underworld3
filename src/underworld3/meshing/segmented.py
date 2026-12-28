"""
Segmented mesh generation functions for Underworld3.

This module contains mesh generation functions for multi-segment and
complex spherical geometries.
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
from ._gmsh_transfer import _generate_mesh, _composite_source
from underworld3.meshing._mesh_files import mesh_file_dir
from underworld3.meshing._sphere_surface import _generate_volume_on_convex_spheres
from underworld3.discretisation import Mesh
from underworld3 import VarType
from underworld3.coordinates import CoordinateSystemType
import underworld3.timing as timing
import underworld3.cython.petsc_discretisation

import sympy


def _refuse_native_coordinates(generator, alternative):
    """Raise for a generator's native-coordinate mode (#1283). The native
    coordinate systems (``SPHERE_SURFACE_NATIVE``, ``SPHERICAL_NATIVE``) were
    removed from ``CoordinateSystemType`` in ee29df2a (2025-10-10), with the
    vector calculus they needed; these paths have failed since. Raised before any
    work, on every rank alike."""
    raise NotImplementedError(
        f"{generator}: native (longitude, latitude) coordinates are not supported. "
        f"The native coordinate systems were removed from CoordinateSystemType in "
        f"ee29df2a (2025-10-10), with the vector calculus they needed. {alternative}")


@timing.routine_timer_decorator
def SegmentedSphericalSurface2D(
    radius: float = 1.0,
    cellSize: float = 0.05,
    numSegments: int = 6,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    r"""
    Create a 2D spherical surface mesh using orange-peel segmentation.

    The in-memory path embeds the surface in three Cartesian coordinates.
    The legacy longitude-latitude mode remains unavailable.

    Parameters
    ----------
    radius : float, default=1.0
        Radius of the sphere.
    cellSize : float, default=0.05
        Target mesh element size.
    numSegments : int, default=6
        Number of longitudinal segments (orange-peel divisions).
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Omit this parameter for the Cartesian surface.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2D surface mesh with point boundaries:

        - ``NPole``: North pole point
        - ``SPole``: South pole point
        - ``Poles``: Both poles combined

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    if not in_memory:
        _refuse_native_coordinates(
            "SegmentedSphericalSurface2D",
            "Use in_memory=True or uw.meshing.SphericalManifold for a Cartesian embedding.",
        )
    if filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if numSegments < 3:
        raise ValueError("At least three segments are required")

    class boundaries(Enum):
        NPole = 1000
        SPole = 2000
        Poles = 3000

    num_segments = numSegments
    meshRes = cellSize
    uw_filename = None

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("Segmented Sphere 2D Surface")

        # Mesh like an orange

        longitudesN = []
        longitudesS = []
        segments_surfs = []
        equator_pts = []

        centre = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, tag=-1)
        poleN = gmsh.model.geo.addPoint(0.0, 0.0, radius, tag=-1, meshSize=0.5 * meshRes)
        poleS = gmsh.model.geo.addPoint(0.0, 0.0, -radius, tag=-1, meshSize=0.5 * meshRes)

        for i in range(num_segments):
            theta = i * 2 * np.pi / num_segments
            x1 = radius * np.cos(theta)
            y1 = radius * np.sin(theta)
            equator_pts.append(gmsh.model.geo.addPoint(x1, y1, 0.0, tag=-1, meshSize=meshRes))

        for i in range(num_segments):
            pEq = equator_pts[i]
            longitudesN.append(gmsh.model.geo.addCircleArc(poleN, centre, pEq, tag=-1))
            longitudesS.append(gmsh.model.geo.addCircleArc(pEq, centre, poleS, tag=-1))

        gmsh.model.geo.synchronize()

        # Traverse the western meridian southwards for outward-facing triangles.
        for i in range(num_segments):
            j = (i + 1) % num_segments
            loop = gmsh.model.geo.addCurveLoop(
                [longitudesN[i], longitudesS[i], -longitudesS[j], -longitudesN[j]]
            )
            segments_surfs.append(
                gmsh.model.geo.addSurfaceFilling([loop], sphereCenterTag=centre)
            )

        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(0, [poleN], 1000)
        gmsh.model.addPhysicalGroup(0, [poleS], 2000)
        gmsh.model.addPhysicalGroup(0, [poleN, poleS], 3000)
        gmsh.model.setPhysicalName(0, 1000, "NPole")
        gmsh.model.setPhysicalName(0, 2000, "SPole")
        gmsh.model.setPhysicalName(0, 3000, "Poles")

        gmsh.model.addPhysicalGroup(2, segments_surfs, 10000)
        gmsh.model.setPhysicalName(2, 10000, "Elements")

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory, coordinate_dim=3)

    return Mesh(
        source, degree=degree, qdegree=qdegree, boundaries=boundaries,
        coordinate_system_type=CoordinateSystemType.SPHERICAL, verbose=verbose,
    )


@timing.routine_timer_decorator
def SegmentedSphericalShell(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    cellSize: float = 0.1,
    numSegments: int = 6,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    coordinatesNative=False,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
    smooth_refinement=False,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    r"""
    Create a 3D spherical shell mesh using orange-peel segmentation.

    Generates a spherical shell mesh by dividing the sphere into
    longitudinal wedge segments, similar to an orange peel. Each segment
    is a 3D wedge extending from the inner to outer radius.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the shell.
    radiusInner : float, default=0.547
        Inner radius of the shell.
    cellSize : float, default=0.1
        Target mesh element size.
    numSegments : int, default=6
        Number of longitudinal segments.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    smooth_refinement : bool, default=False
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Omit to skip repair unless smoothing refined
        tetrahedra (target 0.2) or using a quality-checked block generator.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply.
    coordinatesNative : bool, default=False
        Only Cartesian coordinates are supported. True raises NotImplementedError.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 3D mesh with boundaries:

        - ``Lower``: Inner surface at :math:`r = r_{inner}`
        - ``LowerPlus``: Inner surface + slice boundaries
        - ``Upper``: Outer surface at :math:`r = r_{outer}`
        - ``UpperPlus``: Outer surface + slice boundaries
        - ``Slices``: Radial slice boundaries between segments

        The mesh provides boundary normals for free-slip conditions
        on the radial boundaries.

    See Also
    --------
    SegmentedSphericalBall : Solid ball version (no inner boundary).
    SphericalShell : Standard unstructured spherical shell.
    CubedSphere : Alternative structured spherical mesh.

    Notes
    -----
    The ``LowerPlus`` and ``UpperPlus`` boundaries combine the radial
    surfaces with the slice boundaries, useful for applying no-slip
    conditions that include the radial walls.

    The coordinate system provides unit vectors via ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: colatitude direction :math:`(\theta)`
    - ``unit_e_2``: longitude direction :math:`(\phi)`
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=True, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Lower = 20
        LowerPlus = 21
        Upper = 30
        UpperPlus = 31
        Centre = 1
        Slices = 40

    meshRes = cellSize
    num_segments = numSegments

    if coordinatesNative:
        _refuse_native_coordinates(
            "SegmentedSphericalShell",
            "Use coordinatesNative=False (Cartesian coordinates).")
    coordinate_system = CoordinateSystemType.SPHERICAL

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = f"{mesh_file_dir()}/uw_segmented_sphere_ro{radiusOuter}_ri{radiusInner}_csize{cellSize}_segs{num_segments}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        ## Follow the lead of the cubed sphere and make copies of a segment

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.option.setNumber("Mesh.Algorithm3D", 4)
        gmsh.model.add("Segmented Sphere 3D")

        centre = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, tag=-1)

        poleNo = gmsh.model.geo.addPoint(0.0, 0.0, radiusOuter, tag=-1, meshSize=meshRes)
        poleSo = gmsh.model.geo.addPoint(0.0, 0.0, -radiusOuter, tag=-1, meshSize=meshRes)
        poleNi = gmsh.model.geo.addPoint(0.0, 0.0, radiusInner, tag=-1, meshSize=meshRes)
        poleSi = gmsh.model.geo.addPoint(0.0, 0.0, -radiusInner, tag=-1, meshSize=meshRes)

        dtheta = 2 * np.pi / num_segments

        r = radiusOuter
        equator_pts_0o = gmsh.model.geo.addPoint(r, 0.0, 0.0, tag=-1, meshSize=meshRes)
        equator_pts_1o = gmsh.model.geo.addPoint(
            r * np.cos(dtheta), r * np.sin(dtheta), 0.0, tag=-1, meshSize=meshRes
        )
        r = radiusInner
        equator_pts_0i = gmsh.model.geo.addPoint(r, 0.0, 0.0, tag=-1, meshSize=meshRes)
        equator_pts_1i = gmsh.model.geo.addPoint(
            r * np.cos(dtheta), r * np.sin(dtheta), 0.0, tag=-1, meshSize=meshRes
        )

        gmsh.model.geo.synchronize()

        # Make edges

        edgeWo = gmsh.model.geo.addCircleArc(poleNo, centre, equator_pts_0o, tag=-1)
        edgeEqo = gmsh.model.geo.addCircleArc(equator_pts_0o, centre, equator_pts_1o, tag=-1)
        edgeEo = gmsh.model.geo.addCircleArc(equator_pts_1o, centre, poleNo, tag=-1)

        edgeWi = gmsh.model.geo.addCircleArc(poleNi, centre, equator_pts_0i, tag=-1)
        edgeEqi = gmsh.model.geo.addCircleArc(equator_pts_0i, centre, equator_pts_1i, tag=-1)
        edgeEi = gmsh.model.geo.addCircleArc(equator_pts_1i, centre, poleNi, tag=-1)

        ## Struts

        radialW = gmsh.model.geo.addLine(equator_pts_0o, equator_pts_0i, tag=-1)
        radialE = gmsh.model.geo.addLine(equator_pts_1o, equator_pts_1i, tag=-1)
        radialN = gmsh.model.geo.addLine(poleNo, poleNi, tag=-1)

        # Make boundaries

        faceLoopo = gmsh.model.geo.addCurveLoop([edgeWo, edgeEqo, edgeEo], tag=-1, reorient=True)
        faceLoopi = gmsh.model.geo.addCurveLoop([edgeWi, edgeEqi, edgeEi], tag=-1, reorient=True)
        faceLoopW = gmsh.model.geo.addCurveLoop(
            [edgeWo, radialW, edgeWi, radialN], tag=-1, reorient=True
        )
        faceLoopE = gmsh.model.geo.addCurveLoop(
            [edgeEo, radialE, edgeEi, radialN], tag=-1, reorient=True
        )
        faceLoopS = gmsh.model.geo.addCurveLoop(
            [edgeEqo, radialW, edgeEqi, radialE], tag=-1, reorient=True
        )

        # Make surfaces

        face_o = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopo,
            ],
            tag=-1,
            sphereCenterTag=centre,
        )
        face_i = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopi,
            ],
            tag=-1,
            sphereCenterTag=centre,
        )
        face_W = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopW,
            ],
            tag=-1,
        )
        face_E = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopE,
            ],
            tag=-1,
        )
        face_S = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopS,
            ],
            tag=-1,
        )

        outer_faces = [face_o]
        inner_faces = [face_i]
        wedge_slices = [face_E, face_S, face_W]

        # Make volume

        wedge_surf = gmsh.model.geo.addSurfaceLoop([face_o, face_i, face_W, face_E, face_S], tag=-1)

        wedge_vol = gmsh.model.geo.addVolume([wedge_surf], tag=-1)
        wedges = [wedge_vol]

        gmsh.model.geo.synchronize()

        # Make copies

        for i in range(1, num_segments):
            new_wedge = gmsh.model.geo.copy([(3, 1)])
            gmsh.model.geo.rotate(new_wedge, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, i * dtheta)

            gmsh.model.geo.synchronize()

            _, new_faces = gmsh.model.get_adjacencies(3, new_wedge[0][1])

            wedges.append(new_wedge[0][1])
            outer_faces.append(new_faces[0])
            inner_faces.append(new_faces[1])
            wedge_slices.append(new_faces[2])
            wedge_slices.append(new_faces[3])
            wedge_slices.append(new_faces[4])

        mirror_wedge = gmsh.model.geo.copy([(3, 1)])
        gmsh.model.geo.mirror(mirror_wedge, 0.0, 0.0, 1.0, 0.0)

        gmsh.model.geo.synchronize()
        _, mirror_faces = gmsh.model.get_adjacencies(3, mirror_wedge[0][1])
        wedges.append(mirror_wedge[0][1])
        outer_faces.append(mirror_faces[0])
        inner_faces.append(mirror_faces[1])
        wedge_slices.append(mirror_faces[2])
        wedge_slices.append(mirror_faces[3])
        wedge_slices.append(mirror_faces[4])

        _, mirror_edges_w = gmsh.model.get_adjacencies(2, mirror_faces[2])
        _, mirror_edges_e = gmsh.model.get_adjacencies(2, mirror_faces[3])

        radialS = tuple(set(mirror_edges_e).intersection(set(mirror_edges_w)))[0]

        for i in range(1, num_segments):
            new_wedge = gmsh.model.geo.copy(mirror_wedge)
            gmsh.model.geo.rotate(new_wedge, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, i * dtheta)

            gmsh.model.geo.synchronize()

            _, new_faces = gmsh.model.get_adjacencies(3, new_wedge[0][1])

            wedges.append(new_wedge[0][1])
            outer_faces.append(new_faces[0])
            inner_faces.append(new_faces[1])
            wedge_slices.append(new_faces[2])
            wedge_slices.append(new_faces[3])
            wedge_slices.append(new_faces[4])

        gmsh.model.addPhysicalGroup(0, [poleNo], 1)
        gmsh.model.setPhysicalName(0, 1, "PolePtNo")

        gmsh.model.addPhysicalGroup(0, [poleNi], 2)
        gmsh.model.setPhysicalName(0, 2, "PolePtNi")

        gmsh.model.addPhysicalGroup(0, [poleSo], 3)
        gmsh.model.setPhysicalName(0, 3, "PolePtSo")

        gmsh.model.addPhysicalGroup(0, [poleSi], 4)
        gmsh.model.setPhysicalName(0, 4, "PolePtSi")

        gmsh.model.addPhysicalGroup(1, [radialN], 10)
        gmsh.model.setPhysicalName(1, 10, "PoleAxisN")

        gmsh.model.addPhysicalGroup(1, [radialS], 11)
        gmsh.model.setPhysicalName(1, 11, "PoleAxisS")

        gmsh.model.addPhysicalGroup(2, outer_faces, boundaries.Upper.value)
        gmsh.model.setPhysicalName(2, boundaries.Upper.value, boundaries.Upper.name)

        gmsh.model.addPhysicalGroup(2, inner_faces, boundaries.Lower.value)
        gmsh.model.setPhysicalName(2, boundaries.Lower.value, boundaries.Lower.name)

        gmsh.model.addPhysicalGroup(2, wedge_slices, boundaries.Slices.value)
        gmsh.model.setPhysicalName(2, boundaries.Slices.value, boundaries.Slices.name)

        # 99999 as the other generators: a volume tagged with a boundary's value
        # (Upper, 30) puts interior points in that boundary's label (#946)
        gmsh.model.addPhysicalGroup(3, wedges, 99999)
        gmsh.model.setPhysicalName(3, 99999, "Elements")

        gmsh.model.remove_entities([(0, centre)])

        _generate_volume_on_convex_spheres()

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)
    walls = (boundaries.Upper, boundaries.Lower)
    source = _composite_source(source, in_memory, boundaries, boundaries.Slices, walls)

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
        coordinate_system_type=coordinate_system,
        return_coords_to_bounds=sphere_return_coords_to_bounds,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(
            new_mesh, target, smooth_refinement,
            radii={"Lower": radiusInner, "Upper": radiusOuter},
            pinned=("PoleAxisN", "PoleAxisS"), slide_on=("Slices",),
            radial_grading=radial_grading,
        )

    class boundary_normals(Enum):
        Lower = sympy.UnevaluatedExpr(new_mesh.CoordinateSystem.unit_e_0) * sympy.UnevaluatedExpr(
            sympy.Piecewise((1.0, new_mesh.CoordinateSystem.R[0] < 1.01 * radiusInner), (0.0, True))
        )
        Upper = sympy.UnevaluatedExpr(new_mesh.CoordinateSystem.unit_e_0) * sympy.UnevaluatedExpr(
            sympy.Piecewise((1.0, new_mesh.CoordinateSystem.R[0] > 0.99 * radiusOuter), (0.0, True))
        )
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Full segmented spherical shell: 3 rigid rotation modes
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),
        sympy.Matrix([z, 0, -x]),
        sympy.Matrix([-y, x, 0]),
    ]

    return new_mesh


@timing.routine_timer_decorator
def SegmentedSphericalBall(
    radius: float = 1.0,
    cellSize: float = 0.1,
    numSegments: int = 6,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    coordinatesNative=False,
    verbosity=0,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
    smooth_refinement=False,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    r"""
    Create a 3D solid spherical ball mesh using orange-peel segmentation.

    Generates a solid sphere mesh (no inner cavity) by dividing it into
    longitudinal wedge segments extending from the centre to the surface.

    Parameters
    ----------
    radius : float, default=1.0
        Radius of the sphere.
    cellSize : float, default=0.1
        Target mesh element size.
    numSegments : int, default=6
        Number of longitudinal segments.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    smooth_refinement : bool, default=False
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Omit to skip repair unless smoothing refined
        tetrahedra (target 0.2) or using a quality-checked block generator.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply.
    coordinatesNative : bool, default=False
        Only Cartesian coordinates are supported. True raises NotImplementedError.
    verbosity : int, default=0
        Deprecated. Use ``verbose`` instead.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 3D mesh with boundaries:

        - ``Upper``: Outer surface at :math:`r = radius`
        - ``UpperPlus``: Outer surface + slice boundaries
        - ``Centre``: Central point
        - ``Slices``: Radial slice boundaries between segments

        The mesh provides boundary normals for free-slip conditions
        on the outer surface.

    See Also
    --------
    SegmentedSphericalShell : Shell version with inner boundary.
    SphericalShell : Standard unstructured spherical shell.

    Notes
    -----
    This mesh is useful for modelling solid bodies (e.g., planetary cores,
    asteroids) where elements must extend to the centre. The segmented
    approach avoids the pole singularity issues of latitude-longitude grids.

    The coordinate system provides unit vectors via ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: colatitude direction :math:`(\theta)`
    - ``unit_e_2``: longitude direction :math:`(\phi)`
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=True, radial_grading=radial_grading,
    )

    class boundaries(Enum):
        Upper = 30
        UpperPlus = 31
        Centre = 1
        Slices = 40

    meshRes = cellSize
    num_segments = numSegments

    if coordinatesNative:
        _refuse_native_coordinates(
            "SegmentedSphericalBall",
            "Use coordinatesNative=False (Cartesian coordinates).")
    coordinate_system = CoordinateSystemType.SPHERICAL

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = f"{mesh_file_dir()}/uw_segmented_ball_ro{radius}_csize{cellSize}_segs{num_segments}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        ## Follow the lead of the cubed sphere and make copies of a segment

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.option.setNumber("Mesh.Algorithm3D", 4)
        gmsh.model.add("Segmented Sphere 3D")

        centre = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, tag=-1, meshSize=meshRes)

        poleNo = gmsh.model.geo.addPoint(0.0, 0.0, radius, tag=-1, meshSize=meshRes)
        poleSo = gmsh.model.geo.addPoint(0.0, 0.0, -radius, tag=-1, meshSize=meshRes)

        dtheta = 2 * np.pi / num_segments

        r = radius
        equator_pts_0o = gmsh.model.geo.addPoint(r, 0.0, 0.0, tag=-1, meshSize=meshRes)
        equator_pts_1o = gmsh.model.geo.addPoint(
            r * np.cos(dtheta), r * np.sin(dtheta), 0.0, tag=-1, meshSize=meshRes
        )

        gmsh.model.geo.synchronize()

        # Make edges

        edgeWo = gmsh.model.geo.addCircleArc(poleNo, centre, equator_pts_0o, tag=-1)
        edgeEqo = gmsh.model.geo.addCircleArc(equator_pts_0o, centre, equator_pts_1o, tag=-1)
        edgeEo = gmsh.model.geo.addCircleArc(equator_pts_1o, centre, poleNo, tag=-1)

        ## Struts

        radialW = gmsh.model.geo.addLine(equator_pts_0o, centre, tag=-1)
        radialE = gmsh.model.geo.addLine(equator_pts_1o, centre, tag=-1)
        radialN = gmsh.model.geo.addLine(poleNo, centre, tag=-1)

        # Make boundaries

        faceLoopo = gmsh.model.geo.addCurveLoop([edgeWo, edgeEqo, edgeEo], tag=-1, reorient=True)
        # faceLoopi = gmsh.model.geo.addCurveLoop(
        #     [edgeWi, edgeEqi, edgeEi], tag=-1, reorient=True
        # )
        faceLoopW = gmsh.model.geo.addCurveLoop([edgeWo, radialW, radialN], tag=-1, reorient=True)
        faceLoopE = gmsh.model.geo.addCurveLoop([edgeEo, radialE, radialN], tag=-1, reorient=True)
        faceLoopS = gmsh.model.geo.addCurveLoop([edgeEqo, radialW, radialE], tag=-1, reorient=True)

        # Make surfaces

        face_o = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopo,
            ],
            tag=-1,
            sphereCenterTag=centre,
        )
        # face_i = gmsh.model.geo.addSurfaceFilling(
        #     [
        #         faceLoopi,
        #     ],
        #     tag=-1,
        #     sphereCenterTag=centre,
        # )
        face_W = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopW,
            ],
            tag=-1,
        )
        face_E = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopE,
            ],
            tag=-1,
        )
        face_S = gmsh.model.geo.addSurfaceFilling(
            [
                faceLoopS,
            ],
            tag=-1,
        )

        outer_faces = [face_o]
        wedge_slices = [face_E, face_S, face_W]

        # Make volume

        wedge_surf = gmsh.model.geo.addSurfaceLoop([face_o, face_W, face_E, face_S], tag=-1)

        wedge_vol = gmsh.model.geo.addVolume([wedge_surf], tag=-1)
        wedges = [wedge_vol]

        gmsh.model.geo.synchronize()

        # Make copies

        for i in range(1, num_segments):
            new_wedge = gmsh.model.geo.copy([(3, 1)])
            gmsh.model.geo.rotate(new_wedge, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, i * dtheta)

            gmsh.model.geo.synchronize()

            _, new_faces = gmsh.model.get_adjacencies(3, new_wedge[0][1])

            wedges.append(new_wedge[0][1])
            outer_faces.append(new_faces[0])
            wedge_slices.append(new_faces[1])
            wedge_slices.append(new_faces[2])
            wedge_slices.append(new_faces[3])

        mirror_wedge = gmsh.model.geo.copy([(3, 1)])
        gmsh.model.geo.mirror(mirror_wedge, 0.0, 0.0, 1.0, 0.0)

        gmsh.model.geo.synchronize()
        _, mirror_faces = gmsh.model.get_adjacencies(3, mirror_wedge[0][1])
        wedges.append(mirror_wedge[0][1])
        outer_faces.append(mirror_faces[0])
        wedge_slices.append(mirror_faces[1])
        wedge_slices.append(mirror_faces[2])
        wedge_slices.append(mirror_faces[3])

        _, mirror_edges_w = gmsh.model.get_adjacencies(2, mirror_faces[2])
        _, mirror_edges_e = gmsh.model.get_adjacencies(2, mirror_faces[3])

        radialS = tuple(set(mirror_edges_e).intersection(set(mirror_edges_w)))[0]

        for i in range(1, num_segments):
            new_wedge = gmsh.model.geo.copy(mirror_wedge)
            gmsh.model.geo.rotate(new_wedge, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, i * dtheta)

            gmsh.model.geo.synchronize()

            _, new_faces = gmsh.model.get_adjacencies(3, new_wedge[0][1])

            wedges.append(new_wedge[0][1])
            outer_faces.append(new_faces[0])
            wedge_slices.append(new_faces[1])
            wedge_slices.append(new_faces[2])
            wedge_slices.append(new_faces[3])

        # the centre is a vertex of every wedge; its tag is the enum's, so the
        # pole points take tags clear of it (they are labelled by name)
        gmsh.model.addPhysicalGroup(0, [centre], boundaries.Centre.value)
        gmsh.model.setPhysicalName(0, boundaries.Centre.value, boundaries.Centre.name)

        gmsh.model.addPhysicalGroup(0, [poleNo], 101)
        gmsh.model.setPhysicalName(0, 101, "PolePtNo")

        gmsh.model.addPhysicalGroup(0, [poleSo], 103)
        gmsh.model.setPhysicalName(0, 103, "PolePtSo")

        gmsh.model.addPhysicalGroup(1, [radialN], 10)
        gmsh.model.setPhysicalName(1, 10, "PoleAxisN")

        gmsh.model.addPhysicalGroup(1, [radialS], 11)
        gmsh.model.setPhysicalName(1, 11, "PoleAxisS")

        gmsh.model.addPhysicalGroup(2, outer_faces, boundaries.Upper.value)
        gmsh.model.setPhysicalName(2, boundaries.Upper.value, boundaries.Upper.name)

        gmsh.model.addPhysicalGroup(2, wedge_slices, boundaries.Slices.value)
        gmsh.model.setPhysicalName(2, boundaries.Slices.value, boundaries.Slices.name)

        # 99999 as the other generators: a volume tagged with a boundary's value
        # (Upper, 30) puts interior points in that boundary's label (#946)
        gmsh.model.addPhysicalGroup(3, wedges, 99999)
        gmsh.model.setPhysicalName(3, 99999, "Elements")

        # gmsh.model.remove_entities([(0, centre)])

        _generate_volume_on_convex_spheres()

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)
    walls = (boundaries.Upper,)
    source = _composite_source(source, in_memory, boundaries, boundaries.Slices, walls)

    def sphere_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2

        outside = Rsq > radius**2
        # inside = Rsq < radiusInner**2  # Not applicable for solid ball

        ## Note these numbers should not be hard-wired

        coords[outside, :] *= 0.99 * radius / np.sqrt(Rsq[outside].reshape(-1, 1))
        # coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))  # Not applicable

        return coords

    def spherical_mesh_refinement_callback(dm):
        r_o = radius
        # r_i = radiusInner  # Not applicable for solid ball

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

        # lowerIndices = (  # Not applicable for solid ball
        #     uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
        #         dm, "Lower"
        #     )
        # )

        # coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))
        # print(f"Refinement callback - Lower {len(lowerIndices)}", flush=True)

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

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
        coordinate_system_type=coordinate_system,
        return_coords_to_bounds=sphere_return_coords_to_bounds,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(
            new_mesh, target, smooth_refinement,
            radii={"Centre": 0.0, "Upper": radius},
            pinned=("PoleAxisN", "PoleAxisS"), slide_on=("Slices",),
            radial_grading=radial_grading,
        )

    class boundary_normals(Enum):
        Upper = sympy.UnevaluatedExpr(new_mesh.CoordinateSystem.unit_e_0) * sympy.UnevaluatedExpr(
            sympy.Piecewise((1.0, new_mesh.CoordinateSystem.R[0] > 0.99 * radius), (0.0, True))
        )
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Solid sphere: 3 rigid rotation modes
    x, y, z = new_mesh.X
    new_mesh._nullspace_rotations = [
        sympy.Matrix([0, -z, y]),
        sympy.Matrix([z, 0, -x]),
        sympy.Matrix([-y, x, 0]),
    ]

    return new_mesh
