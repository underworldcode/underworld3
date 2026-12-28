"""
Geographic mesh generation functions for Underworld3.

This module contains mesh generation functions for geographic/geodetic coordinate systems.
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
from ._gmsh_transfer import _generation, _configure_box_volume, _configure_volume, _generate_mesh
from underworld3.meshing._mesh_files import mesh_file_dir
from underworld3.meshing._sphere_surface import _generate_volume_on_convex_spheres
from underworld3.discretisation import Mesh
from underworld3 import VarType
from underworld3.coordinates import CoordinateSystemType
import underworld3.timing as timing
import underworld3.cython.petsc_discretisation

import sympy


@timing.routine_timer_decorator
def RegionalSphericalBox(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    SWcorner=[-45, -45],
    NEcorner=[+45, +45],
    numElementsLon: int = 5,
    numElementsLat: int = 5,
    numElementsDepth: int = 5,
    degree: int = 1,
    qdegree: int = 2,
    simplex: bool = False,
    filename=None,
    refinement=None,
    coarsening=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
    gmsh_algorithm=None,
    gmsh_threads=None,
    smooth_refinement=False,
    min_scaled_jacobian=None,
    radial_grading=False,
):
    r"""
    Create a regional spherical box mesh (cubed-sphere section).

    Generates a 3D structured mesh for a regional section of a spherical shell,
    using a cubed-sphere projection. The domain is defined by corner coordinates
    in degrees (longitude, latitude) and radial bounds.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the spherical shell.
    radiusInner : float, default=0.547
        Inner radius of the spherical shell.
    SWcorner : list of float, default=[-45, -45]
        Southwest corner as [longitude, latitude] in degrees.
    NEcorner : list of float, default=[+45, +45]
        Northeast corner as [longitude, latitude] in degrees.
    numElementsLon : int, default=5
        Number of elements in the longitude direction.
    numElementsLat : int, default=5
        Number of elements in the latitude direction.
    numElementsDepth : int, default=5
        Number of elements in the radial (depth) direction.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    simplex : bool, default=False
        If True, use tetrahedral elements; if False, use hexahedral.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply.
    coarsening : int, optional
        Number of coarsening levels to apply.
        PETSc coarsens through DMAdaptMetric, which needs a PETSc built with mmg
        (an external opt-in, not in conda-forge's PETSc); ``refinement`` works on
        any build.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    smooth_refinement : bool, default=False
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Omit to skip repair unless smoothing refined
        tetrahedra (target 0.2) or using a quality-checked block generator.
    radial_grading : bool, default=False
        Bias spacing towards smaller radii before repair. Requires smoothing
        and positive tetrahedral refinement.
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
        - ``North``: Northern boundary at :math:`\phi = \phi_{max}`
        - ``South``: Southern boundary at :math:`\phi = \phi_{min}`
        - ``East``: Eastern boundary at :math:`\lambda = \lambda_{max}`
        - ``West``: Western boundary at :math:`\lambda = \lambda_{min}`

        The mesh uses a SPHERICAL coordinate system and includes a refinement
        callback that snaps boundary nodes to true spherical geometry.

    See Also
    --------
    CubedSphere : Full cubed-sphere mesh.
    RegionalGeographicBox : Geographic mesh with ellipsoidal geometry.
    SphericalShell : Unstructured spherical shell.

    Examples
    --------
    Create a regional mesh for the Australian region:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.RegionalSphericalBox(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.9,
    ...     SWcorner=[110, -45],
    ...     NEcorner=[155, -10],
    ...     numElementsLon=10,
    ...     numElementsLat=8,
    ...     numElementsDepth=5
    ... )

    Notes
    -----
    This mesh uses a cubed-sphere projection, which provides more uniform
    element sizes than a latitude-longitude grid. The structured mesh is
    suitable for regional mantle convection models where boundary-aligned
    elements are beneficial.

    The coordinate system provides unit vectors via ``mesh.CoordinateSystem``:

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
        North = 4
        South = 3
        East = 6
        West = 5

    lt_min = np.radians(SWcorner[1])
    lt_max = np.radians(NEcorner[1])
    ln_min = np.radians(SWcorner[0])
    ln_max = np.radians(NEcorner[0])

    p2 = (
        radiusOuter * np.cos(lt_max) * np.cos(ln_max),
        radiusOuter * np.cos(lt_max) * np.sin(ln_max),
        radiusOuter * np.sin(lt_max),
    )

    p3 = (
        radiusOuter * np.cos(lt_max) * np.cos(ln_min),
        radiusOuter * np.cos(lt_max) * np.sin(ln_min),
        radiusOuter * np.sin(lt_max),
    )

    p4 = (
        radiusOuter * np.cos(lt_min) * np.cos(ln_min),
        radiusOuter * np.cos(lt_min) * np.sin(ln_min),
        radiusOuter * np.sin(lt_min),
    )

    p5 = (
        radiusOuter * np.cos(lt_min) * np.cos(ln_max),
        radiusOuter * np.cos(lt_min) * np.sin(ln_max),
        radiusOuter * np.sin(lt_min),
    )

    p6 = (
        radiusInner * np.cos(lt_max) * np.cos(ln_max),
        radiusInner * np.cos(lt_max) * np.sin(ln_max),
        radiusInner * np.sin(lt_max),
    )

    p7 = (
        radiusInner * np.cos(lt_max) * np.cos(ln_min),
        radiusInner * np.cos(lt_max) * np.sin(ln_min),
        radiusInner * np.sin(lt_max),
    )

    p8 = (
        radiusInner * np.cos(lt_min) * np.cos(ln_min),
        radiusInner * np.cos(lt_min) * np.sin(ln_min),
        radiusInner * np.sin(lt_min),
    )

    p9 = (
        radiusInner * np.cos(lt_min) * np.cos(ln_max),
        radiusInner * np.cos(lt_min) * np.sin(ln_max),
        radiusInner * np.sin(lt_min),
    )

    # lat_south = np.radians(centralLatitude - latitudeExtent/2)
    # lat_north = np.radians(centralLatitude + latitudeExtent/2)

    # ss = min(longitudeExtent / 90, 1.99) * np.cos(lat_south)/np.cos(np.pi/4)
    # sn = min(longitudeExtent / 90, 1.99) * np.cos(lat_north)/np.cos(np.pi/4)
    # t = min(latitudeExtent / 90, 1.99)

    # r1 = radiusInner / np.sqrt(3)
    # r2 = radiusOuter / np.sqrt(3)

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = f"{mesh_file_dir()}/uw_cubed_spherical_shell_ro{radiusOuter}_ri{radiusInner}_elts{numElementsDepth}_plex{simplex}.msh"
    else:
        uw_filename = filename

    with _generation(uw_filename, in_memory, label_mode="shell" if simplex else "regions") as generated:
        if uw.mpi.rank == 0:
            import gmsh

            gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
            # Advancing-front meshes can trap thin tetrahedra against constrained
            # walls. Prefer Delaunay for quality requests. An explicit algorithm
            # supplied to _configure_volume below still takes precedence.
            gmsh.option.setNumber("Mesh.Algorithm3D", 1 if target is not None else 4)
            gmsh.model.add("Cubed Sphere")

            center_point = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, tag=1)

            gmsh.model.geo.addPoint(p2[0], p2[1], p2[2], tag=2)
            gmsh.model.geo.addPoint(p3[0], p3[1], p3[2], tag=3)
            gmsh.model.geo.addPoint(p4[0], p4[1], p4[2], tag=4)
            gmsh.model.geo.addPoint(p5[0], p5[1], p5[2], tag=5)

            gmsh.model.geo.addCircleArc(3, 1, 2, tag=1)
            gmsh.model.geo.addCircleArc(2, 1, 5, tag=2)
            gmsh.model.geo.addCircleArc(5, 1, 4, tag=3)
            gmsh.model.geo.addCircleArc(4, 1, 3, tag=4)

            gmsh.model.geo.addCurveLoop([1, 2, 3, 4], tag=1)
            gmsh.model.geo.addSurfaceFilling([1], tag=1, sphereCenterTag=1)

            gmsh.model.geo.addPoint(p6[0], p6[1], p6[2], tag=6)
            gmsh.model.geo.addPoint(p7[0], p7[1], p7[2], tag=7)
            gmsh.model.geo.addPoint(p8[0], p8[1], p8[2], tag=8)
            gmsh.model.geo.addPoint(p9[0], p9[1], p9[2], tag=9)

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

            gmsh.model.geo.synchronize()

            gmsh.model.addPhysicalGroup(2, [1], boundaries.Upper.value)
            gmsh.model.setPhysicalName(2, boundaries.Upper.value, "Upper")

            gmsh.model.addPhysicalGroup(2, [2], boundaries.Lower.value)
            gmsh.model.setPhysicalName(2, boundaries.Lower.value, "Lower")

            # Side faces: verified correct (surface 3=South, 4=North, 5=East, 6=West)
            gmsh.model.addPhysicalGroup(2, [4], boundaries.North.value)
            gmsh.model.setPhysicalName(2, boundaries.North.value, "North")

            gmsh.model.addPhysicalGroup(2, [6], boundaries.West.value)
            gmsh.model.setPhysicalName(2, boundaries.West.value, "West")

            gmsh.model.addPhysicalGroup(2, [3], boundaries.South.value)
            gmsh.model.setPhysicalName(2, boundaries.South.value, "South")

            gmsh.model.addPhysicalGroup(2, [5], boundaries.East.value)
            gmsh.model.setPhysicalName(2, boundaries.East.value, "East")

            gmsh.model.addPhysicalGroup(3, [1], 99999)
            gmsh.model.setPhysicalName(3, 99999, "Elements")

            for curve in (1, 3, 5, 7):
                gmsh.model.mesh.setTransfiniteCurve(curve, numElementsLon + 1)
            for curve in (2, 4, 6, 8):
                gmsh.model.mesh.setTransfiniteCurve(curve, numElementsLat + 1)
            for curve in (9, 10, 11, 12):
                gmsh.model.mesh.setTransfiniteCurve(curve, numElementsDepth + 1)
            for _, surface in gmsh.model.get_entities(2):
                gmsh.model.mesh.setTransfiniteSurface(surface)
                if not simplex:
                    gmsh.model.mesh.set_recombine(2, surface)
            if not simplex:
                for _, volume in gmsh.model.get_entities(3):
                    gmsh.model.mesh.set_transfinite_volume(volume)
                    gmsh.model.mesh.set_recombine(3, volume)

            _configure_volume(gmsh, gmsh_algorithm, gmsh_threads)
            _generate_volume_on_convex_spheres()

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

    def sphere_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2 + coords[:, 2] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= (
            0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        )
        coords[inside, :] *= (
            1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))
        )

        return coords


    new_mesh = Mesh(
        generated[0],
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        refinement=refinement,
        refinement_callback=spherical_mesh_refinement_callback,
        coarsening=coarsening,
        coarsening_callback=spherical_mesh_refinement_callback,
        coordinate_system_type=CoordinateSystemType.SPHERICAL,
        return_coords_to_bounds=sphere_return_coords_to_bounds,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(
            new_mesh, target, smooth_refinement,
            radii={"Lower": radiusInner, "Upper": radiusOuter},
            sides={
                "North": np.cross(p2, p3),
                "South": np.cross(p4, p5),
                "East": np.cross(p2, p5),
                "West": np.cross(p3, p4),
            },
            radial_grading=radial_grading,
        )

    class boundary_normals(Enum):
        Lower = sympy.UnevaluatedExpr(new_mesh.CoordinateSystem.unit_e_0) * sympy.UnevaluatedExpr(
            sympy.Piecewise((1.0, new_mesh.CoordinateSystem.R[0] < 1.01 * radiusInner), (0.0, True))
        )
        Upper = sympy.UnevaluatedExpr(new_mesh.CoordinateSystem.unit_e_0) * sympy.UnevaluatedExpr(
            sympy.Piecewise((1.0, new_mesh.CoordinateSystem.R[0] > 0.99 * radiusOuter), (0.0, True))
        )

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    return new_mesh


@timing.routine_timer_decorator
def RegionalGeographicBox(
    lon_range: Tuple[float, float] = (135.0, 140.0),
    lat_range: Tuple[float, float] = (-35.0, -30.0),
    depth_range: Tuple[float, float] = (0.0, 400.0),
    ellipsoid="WGS84",
    numElements: Tuple[int, int, int] = (10, 10, 10),
    degree: int = 1,
    qdegree: int = 2,
    simplex: bool = True,
    filename: Optional[str] = None,
    refinement: Optional[int] = None,
    coarsening: Optional[int] = None,
    gmsh_verbosity: int = 0,
    verbose: bool = False,
    *,
    in_memory=False,
    parallel_partition=None,
    gmsh_algorithm=None,
    gmsh_threads=None,
    depth_blocks=1,
    hxt_ranks=None,
    gmsh_size_max=None,
    smooth_refinement=False,
    min_scaled_jacobian=None,
):
    """
    Create a regional geographic mesh with ellipsoidal geometry.

    This function creates a structured 3D mesh in geographic coordinates
    (longitude, latitude, depth) on an ellipsoidal planet. The mesh uses
    geodetic latitude (perpendicular to ellipsoid surface) and measures
    depth below the reference ellipsoid surface.

    Parameters
    ----------
    lon_range : tuple of float, optional
        Longitude range in degrees East (lon_min, lon_max).
        Default: (135.0, 140.0) for southeastern Australia.
    lat_range : tuple of float, optional
        Latitude range in degrees North (lat_min, lat_max).
        Geodetic latitude (perpendicular to ellipsoid).
        Default: (-35.0, -30.0) for southeastern Australia.
    depth_range : tuple of float, optional
        Depth range in km below ellipsoid surface (depth_min, depth_max).
        Positive downward. depth_min=0 means surface.
        Default: (0.0, 400.0) for 0-400 km depth.
    ellipsoid : str, tuple, or bool, optional
        Ellipsoid specification:
        - str: Name from ELLIPSOIDS dict ('WGS84', 'Mars', 'Moon', 'Venus', 'sphere')
        - tuple: (semi_major_axis_km, semi_minor_axis_km) for custom ellipsoid
        - True: Use WGS84 (default)
        - False or 'sphere': Use perfect sphere with Earth mean radius
        Default: 'WGS84'
    numElements : tuple of int, optional
        Number of elements in (lon, lat, depth) directions.
        Default: (10, 10, 10)
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, optional
        Quadrature degree for numerical integration.
        Default: 2
    simplex : bool, optional
        If True, use tetrahedral elements. If False, use hexahedral elements.
        Default: True
    smooth_refinement : bool, default=False
        Smooth refined tetrahedra before repair. False disables both steps
        unless a repair target is supplied.
    min_scaled_jacobian : float, optional
        Repair target in (0, 1). Omit to skip repair unless smoothing refined
        tetrahedra (target 0.2) or using a quality-checked block generator.
    gmsh_algorithm : int, optional
        Tetrahedral algorithm (1, 10, or 11 on Gmsh 5).
    gmsh_threads : int, optional
        Number of Gmsh threads on the generating rank. Reserve separate cores.
    hxt_ranks : int, optional
        Distribute HXT over 8, 16, 32, 64 or 128 ranks. Leave depth_blocks at 1.
        Integer depth intervals can differ by one layer.
    depth_blocks : int, default=1
        Keep one volume or split the depth grid into equal HXT intervals.
        For example, 8 requires at least eight ranks, a depth count divisible
        by eight, in-memory tetrahedra and Morton partitioning. Each generating
        rank defaults to one thread in this mode.
    gmsh_size_max : float, optional
        Maximum requested mesh size in mesh coordinate units for split HXT
        volumes. This controls interior density, leaving wall counts fixed.
    parallel_partition : str, optional
        Use "morton", "contiguous" or "parmetis" for distributed construction
        of in-memory tetrahedra. None keeps the original transfer.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save generated mesh file. If None, uses automatic naming.
        Default: None
    refinement : int, optional
        Number of uniform refinement steps to apply.
        Default: None
    coarsening : int, optional
        Number of coarsening steps to apply.
        PETSc coarsens through DMAdaptMetric, which needs a PETSc built with mmg
        (an external opt-in, not in conda-forge's PETSc); ``refinement`` works on
        any build.
        Default: None
    gmsh_verbosity : int, optional
        Gmsh output verbosity level (0=quiet, 5=very verbose).
        Default: 0
    verbose : bool, optional
        If True, print mesh generation details.
        Default: False

    Returns
    -------
    Mesh
        Underworld3 mesh object with GEOGRAPHIC coordinate system.
        Access geographic coordinates via mesh.geo:
        - mesh.geo.lon, mesh.geo.lat, mesh.geo.depth (data arrays)
        - mesh.geo[:] for symbolic coordinates (λ_lon, λ_lat, λ_d)
        - mesh.geo.unit_east, mesh.geo.unit_north, mesh.geo.unit_down (basis vectors)

    Examples
    --------
    Create mesh for southeastern Australia, 0-400 km depth::

        mesh = uw.meshing.RegionalGeographicBox(
            lon_range=(135, 140),
            lat_range=(-35, -30),
            depth_range=(0, 400),
            ellipsoid='WGS84',
            numElements=(20, 20, 10),
        )

    Access geographic coordinates::

        lon = mesh.geo.lon
        lat = mesh.geo.lat
        depth = mesh.geo.depth

    Notes
    -----
    Uses geodetic latitude (GPS/map standard), not geocentric latitude.
    Depth is measured from reference ellipsoid surface, not from center.
    ``mesh.R`` provides spherical coordinates for backward compatibility.
    ``mesh.geo`` provides geographic coordinates with ellipsoid geometry.
    Right-handed coordinate system: WE x SN = down.
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)
    from ._tetrahedral_quality import _improve_tetrahedra, _quality_target

    target = _quality_target(
        refinement, smooth_refinement, min_scaled_jacobian,
        tetrahedral=simplex,
    )

    from underworld3.coordinates import ELLIPSOIDS, geographic_to_cartesian
    from underworld3.units import (
        require_units_if_active,
        convert_angle_to_degrees,
        has_units,
    )

    # Check if units system is active
    model = uw.get_default_model()
    units_active = model is not None and model.has_units()

    # Process input parameters with unit awareness
    # Angles: accept quantities or raw (degrees)
    lon_min = convert_angle_to_degrees(lon_range[0], "lon_min")
    lon_max = convert_angle_to_degrees(lon_range[1], "lon_max")
    lat_min = convert_angle_to_degrees(lat_range[0], "lat_min")
    lat_max = convert_angle_to_degrees(lat_range[1], "lat_max")

    # Depths: require quantities when units active
    depth_min_nd = require_units_if_active(
        depth_range[0], "depth_min",
        expected_dimensionality="[length]",
        default_unit="km"
    )
    depth_max_nd = require_units_if_active(
        depth_range[1], "depth_max",
        expected_dimensionality="[length]",
        default_unit="km"
    )

    # Parse ellipsoid parameter
    if ellipsoid is True or ellipsoid == "WGS84":
        ellipsoid_dict = ELLIPSOIDS["WGS84"].copy()
    elif ellipsoid is False or ellipsoid == "sphere":
        ellipsoid_dict = ELLIPSOIDS["sphere"].copy()
    elif isinstance(ellipsoid, str):
        if ellipsoid not in ELLIPSOIDS:
            raise ValueError(
                f"Unknown ellipsoid '{ellipsoid}'. " f"Available: {list(ELLIPSOIDS.keys())}"
            )
        ellipsoid_dict = ELLIPSOIDS[ellipsoid].copy()
    elif isinstance(ellipsoid, (tuple, list)) and len(ellipsoid) == 2:
        # Custom ellipsoid (a, b)
        a, b = ellipsoid
        f = (a - b) / a if a != b else 0.0
        ellipsoid_dict = {
            "a": float(a),
            "b": float(b),
            "f": f,
            "planet": "Custom",
            "description": f"Custom ellipsoid (a={a} km, b={b} km)",
        }
    else:
        raise ValueError(
            f"Invalid ellipsoid parameter: {ellipsoid}. "
            "Use str name, (a, b) tuple, True for WGS84, or False for sphere."
        )

    # Get ellipsoid parameters (raw km floats from ELLIPSOIDS dict)
    a_km = ellipsoid_dict["a"]
    b_km = ellipsoid_dict["b"]

    if units_active:
        # Store as quantities — the units system handles nondimensionalisation
        # downstream (symbolic expressions via JIT, numeric via non_dimensionalise)
        ellipsoid_dict["a"] = uw.quantity(a_km, "km")
        ellipsoid_dict["b"] = uw.quantity(b_km, "km")

        # For mesh generation (gmsh addPoint), use nondimensional floats
        a = float(uw.non_dimensionalise(ellipsoid_dict["a"]))
        b = float(uw.non_dimensionalise(ellipsoid_dict["b"]))
        depth_min = float(depth_min_nd)
        depth_max = float(depth_max_nd)
    else:
        # No units — keep as km floats
        a = a_km
        b = b_km
        depth_min = float(depth_min_nd)
        depth_max = float(depth_max_nd)

    # Unpack element counts (angles already processed above)
    numLon, numLat, numDepth = numElements

    if (
        isinstance(depth_blocks, bool)
        or not isinstance(depth_blocks, (int, np.integer))
        or depth_blocks < 1
    ):
        raise ValueError("depth_blocks must be a positive integer")
    if depth_blocks > 1:
        if not simplex or not in_memory or parallel_partition != "morton":
            raise ValueError("depth_blocks > 1 requires in-memory Morton tetrahedra")
        if depth_blocks > uw.mpi.size or numDepth % depth_blocks:
            raise ValueError("depth_blocks must divide the depth count and fit the MPI rank count")
        if gmsh_algorithm not in (None, 10):
            raise ValueError("depth_blocks > 1 requires HXT (gmsh_algorithm=10)")
        gmsh_algorithm = 10
        if gmsh_threads is None:
            gmsh_threads = 1
    if hxt_ranks is not None:
        from ._hxt_blocks import _validate, _generate, _check_quality
        from ._distributed_hxt import _geographic
        block_minimum = _validate(depth_blocks,in_memory,parallel_partition,simplex,gmsh_algorithm,target,hxt_ranks)
        if hxt_ranks <= 32 and numDepth < hxt_ranks:
            raise ValueError("Need at least one depth layer per HXT rank")
        target=block_minimum
        if not refinement:
            smooth_refinement=False
    if gmsh_size_max is not None:
        if (depth_blocks == 1 and hxt_ranks is None) or not np.isfinite(gmsh_size_max) or gmsh_size_max <= 0:
            raise ValueError("gmsh_size_max requires split volumes and a finite positive size")

    # Validate inputs
    if not (-180 <= lon_min < lon_max <= 360):
        raise ValueError(f"Invalid longitude range: ({lon_min}, {lon_max}). Must be in [-180, 360].")
    if not (-90 <= lat_min < lat_max <= 90):
        raise ValueError(f"Invalid latitude range: ({lat_min}, {lat_max}). Must be in [-90, 90].")
    if not (0 <= depth_min < depth_max):
        raise ValueError(
            f"Invalid depth range: ({depth_min}, {depth_max}). Must be positive with depth_min < depth_max."
        )

    # Define boundary enum
    class boundaries(Enum):
        Surface = 1  # depth = depth_min (top)
        Bottom = 2  # depth = depth_max (bottom)
        North = 3  # lat = lat_max
        South = 4  # lat = lat_min
        East = 5  # lon = lon_max
        West = 6  # lon = lon_min

    # Generate mesh filename if not provided
    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)
        uw_filename = (
            f"{mesh_file_dir()}/uw_geographic_{ellipsoid_dict['planet']}_"
            f"lon{lon_min:.1f}_{lon_max:.1f}_"
            f"lat{lat_min:.1f}_{lat_max:.1f}_"
            f"d{depth_min:.0f}_{depth_max:.0f}_"
            f"n{numLon}x{numLat}x{numDepth}_"
            f"deg{degree}_{'simplex' if simplex else 'hex'}.msh"
        )
    else:
        uw_filename = filename

    # Corner points in geographic coordinates
    geo_corners = [
        (lon_min, lat_min, depth_min),  # SW surface
        (lon_max, lat_min, depth_min),  # SE surface
        (lon_max, lat_max, depth_min),  # NE surface
        (lon_min, lat_max, depth_min),  # NW surface
        (lon_min, lat_min, depth_max),  # SW bottom
        (lon_max, lat_min, depth_max),  # SE bottom
        (lon_max, lat_max, depth_max),  # NE bottom
        (lon_min, lat_max, depth_max),  # NW bottom
    ]

    # Convert to Cartesian coordinates
    cart_corners = []
    for lon, lat, depth in geo_corners:
        x, y, z = geographic_to_cartesian(lon, lat, depth, a, b)
        cart_corners.append((x, y, z))

    def _build_geometry(block=None, dim=3):
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("Geographic Box")

        corners = cart_corners
        layers = numDepth
        if block is not None:
            # Slice the original straight edges to keep the faceted exterior.
            top, bottom = np.array(cart_corners).reshape(2, 4, 3)
            layers = numDepth // depth_blocks
            corners = np.vstack(
                [top + (bottom - top) * (j / depth_blocks) for j in (block, block + 1)]
            )
        # Add points to gmsh
        for i, (x, y, z) in enumerate(corners, start=1):
            gmsh.model.geo.addPoint(x, y, z, tag=i)

        # Create box topology using lines and surfaces
        # Bottom face (depth=depth_min, surface)
        gmsh.model.geo.addLine(1, 2, tag=1)  # South edge
        gmsh.model.geo.addLine(2, 3, tag=2)  # East edge
        gmsh.model.geo.addLine(3, 4, tag=3)  # North edge
        gmsh.model.geo.addLine(4, 1, tag=4)  # West edge

        # Top face (depth=depth_max, bottom)
        gmsh.model.geo.addLine(5, 6, tag=5)
        gmsh.model.geo.addLine(6, 7, tag=6)
        gmsh.model.geo.addLine(7, 8, tag=7)
        gmsh.model.geo.addLine(8, 5, tag=8)

        # Vertical edges
        gmsh.model.geo.addLine(1, 5, tag=9)  # SW vertical
        gmsh.model.geo.addLine(2, 6, tag=10)  # SE vertical
        gmsh.model.geo.addLine(3, 7, tag=11)  # NE vertical
        gmsh.model.geo.addLine(4, 8, tag=12)  # NW vertical

        # Create surfaces (use Ruled Surface for compatibility with PETSc)
        # Surface (depth=depth_min)
        gmsh.model.geo.addCurveLoop([1, 2, 3, 4], tag=1)
        gmsh.model.geo.addSurfaceFilling([1], tag=1)

        # Bottom (depth=depth_max)
        gmsh.model.geo.addCurveLoop([5, 6, 7, 8], tag=2)
        gmsh.model.geo.addSurfaceFilling([2], tag=2)

        # South face (lat=lat_min)
        gmsh.model.geo.addCurveLoop([1, 10, -5, -9], tag=3)
        gmsh.model.geo.addSurfaceFilling([3], tag=3)

        # East face (lon=lon_max)
        gmsh.model.geo.addCurveLoop([2, 11, -6, -10], tag=4)
        gmsh.model.geo.addSurfaceFilling([4], tag=4)

        # North face (lat=lat_max)
        gmsh.model.geo.addCurveLoop([3, 12, -7, -11], tag=5)
        gmsh.model.geo.addSurfaceFilling([5], tag=5)

        # West face (lon=lon_min)
        gmsh.model.geo.addCurveLoop([4, 9, -8, -12], tag=6)
        gmsh.model.geo.addSurfaceFilling([6], tag=6)

        # Create volume
        gmsh.model.geo.addSurfaceLoop([1, 2, 3, 4, 5, 6], tag=1)
        gmsh.model.geo.addVolume([1], tag=1)

        gmsh.model.geo.synchronize()

        # Set physical groups for boundaries
        gmsh.model.addPhysicalGroup(2, [1], boundaries.Surface.value)
        gmsh.model.setPhysicalName(2, boundaries.Surface.value, "Surface")

        gmsh.model.addPhysicalGroup(2, [2], boundaries.Bottom.value)
        gmsh.model.setPhysicalName(2, boundaries.Bottom.value, "Bottom")

        gmsh.model.addPhysicalGroup(2, [3], boundaries.South.value)
        gmsh.model.setPhysicalName(2, boundaries.South.value, "South")

        gmsh.model.addPhysicalGroup(2, [4], boundaries.East.value)
        gmsh.model.setPhysicalName(2, boundaries.East.value, "East")

        gmsh.model.addPhysicalGroup(2, [5], boundaries.North.value)
        gmsh.model.setPhysicalName(2, boundaries.North.value, "North")

        gmsh.model.addPhysicalGroup(2, [6], boundaries.West.value)
        gmsh.model.setPhysicalName(2, boundaries.West.value, "West")

        gmsh.model.addPhysicalGroup(3, [1], 99999)
        gmsh.model.setPhysicalName(3, 99999, "Elements")

        # Set transfinite meshing for structured grid
        # Edges in longitude direction
        for edge in [1, 3, 5, 7]:
            gmsh.model.mesh.setTransfiniteCurve(edge, numNodes=numLon + 1)

        # Edges in latitude direction
        for edge in [2, 4, 6, 8]:
            gmsh.model.mesh.setTransfiniteCurve(edge, numNodes=numLat + 1)

        # Edges in depth direction
        for edge in [9, 10, 11, 12]:
            gmsh.model.mesh.setTransfiniteCurve(edge, numNodes=layers + 1)

        # Set transfinite surfaces
        for surface in range(1, 7):
            gmsh.model.mesh.setTransfiniteSurface(surface)
            if not simplex:
                gmsh.model.mesh.set_recombine(2, surface)

        # Set transfinite volume
        if not simplex:
            gmsh.model.mesh.set_transfinite_volume(1)
            gmsh.model.mesh.set_recombine(3, 1)
        else:
            # For simplex, don't use transfinite volume, just generate
            pass

        # Generate mesh
        if simplex:
            _configure_box_volume(gmsh, parallel_partition, gmsh_algorithm, gmsh_threads)
        if gmsh_size_max is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", gmsh_size_max)
        gmsh.model.mesh.generate(dim)

    if hxt_ranks is not None:
        source = _generate(_geographic,(np.asarray(cart_corners), numElements),gmsh_size_max or 1.e22,
                           boundaries,"regions",gmsh_threads,ranks=hxt_ranks)
    elif depth_blocks > 1:
        from ._geo_depth import _assemble

        source = _assemble(_build_geometry, depth_blocks, numElements, boundaries)
    else:
        source = _generate_mesh(
            _build_geometry, uw_filename, in_memory, parallel_partition=parallel_partition
        )

    def geographic_return_coords_to_bounds(coords):
        """Clamp Cartesian coordinates to the geographic domain bounds.

        Converts to geographic (lon, lat, depth), clamps each to the
        mesh's known ranges, and converts back to Cartesian. Small
        overshoot due to topography or mesh curvature is handled
        gracefully by the interior/exterior split in evaluate_nd.

        Coords must be in the mesh's internal coordinate system
        (nondimensional if scaling is active, km otherwise).
        """
        from underworld3.coordinates import cartesian_to_geographic

        # Work with raw numpy float arrays — coords may be UnitAwareArray
        raw = np.asarray(coords, dtype=np.float64)

        lon, lat, depth = cartesian_to_geographic(
            raw[:, 0], raw[:, 1], raw[:, 2], float(a), float(b)
        )

        # Ensure plain float arrays for clip
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        depth = np.asarray(depth, dtype=np.float64)

        np.clip(lon, lon_min, lon_max, out=lon)
        np.clip(lat, lat_min, lat_max, out=lat)
        np.clip(depth, float(depth_min) * 1.01, float(depth_max) * 0.99, out=depth)

        x, y, z = geographic_to_cartesian(lon, lat, depth, a, b)
        coords[:, 0] = x
        coords[:, 1] = y
        coords[:, 2] = z

        return coords

    # Load mesh on all ranks
    if target is not None:
        quality_options = dict(
            slide_on=tuple(b.name for b in boundaries),
        )
        if parallel_partition is not None and not refinement and not smooth_refinement and not coarsening:
            _improve_tetrahedra(source, target, False, **quality_options)
            target = None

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
        coarsening=coarsening,
        coordinate_system_type=CoordinateSystemType.GEOGRAPHIC,
        return_coords_to_bounds=geographic_return_coords_to_bounds,
        verbose=verbose,
    )

    if target is not None:
        _improve_tetrahedra(new_mesh, target, smooth_refinement, **quality_options)

    # Store ellipsoid parameters in coordinate system
    new_mesh.CoordinateSystem.ellipsoid = ellipsoid_dict

    # Recreate geographic accessor with updated ellipsoid (in case default was used)
    from underworld3.coordinates import GeographicCoordinateAccessor

    new_mesh.CoordinateSystem._geo_accessor = GeographicCoordinateAccessor(
        new_mesh.CoordinateSystem
    )

    # Define boundary normals using geographic basis vectors
    class boundary_normals(Enum):
        Surface = new_mesh.CoordinateSystem.geo.unit_up  # Outward at surface
        Bottom = new_mesh.CoordinateSystem.geo.unit_down  # Downward at bottom
        North = new_mesh.CoordinateSystem.geo.unit_north  # Northward at north boundary
        South = new_mesh.CoordinateSystem.geo.unit_south  # Southward at south boundary
        East = new_mesh.CoordinateSystem.geo.unit_east  # Eastward at east boundary
        West = new_mesh.CoordinateSystem.geo.unit_west  # Westward at west boundary

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    if hxt_ranks is not None:
        _check_quality(new_mesh,block_minimum)
    return new_mesh
