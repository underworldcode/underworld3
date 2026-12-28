"""
Annulus mesh generation functions for Underworld3.

This module contains mesh generation functions for 2D cylindrical/annular geometries.
"""

from typing import Optional, Tuple, Union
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
from underworld3.discretisation import Mesh
from underworld3 import VarType
from underworld3.coordinates import CoordinateSystemType
import underworld3.timing as timing
import underworld3.cython.petsc_discretisation

import sympy

# Note: Mesh coordinates are always in non-dimensional (scaled) units
# The uw.scaling.non_dimensionalise() function handles unit conversion for UWQuantity,
# UWexpression, and plain numbers (pass-through for plain numbers)


@timing.routine_timer_decorator
def QuarterAnnulus(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    angle: float = 45,
    cellSize: float = 0.1,
    centre: bool = False,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    r"""
    Create a quarter-annulus (wedge) mesh in 2D.

    Generates a pie-slice shaped mesh bounded by inner and outer circular
    arcs and two radial edges. Provides :math:`(r, \theta)` coordinates
    for convenient representation of radial problems.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the annulus. Supports UWQuantity objects for
        automatic unit conversion.
    radiusInner : float, default=0.547
        Inner radius of the annulus. Set to 0 for a disc sector
        extending to the centre.
    angle : float, default=45
        Angular extent of the wedge in degrees. The wedge spans from
        ``-angle`` to ``+angle`` (total sweep = 2 * angle).
    cellSize : float, default=0.1
        Target mesh element size.
    centre : bool, default=False
        Not used: QuarterAnnulus always marks the centre point as the
        ``Centre`` boundary when ``radiusInner=0``.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2D mesh with boundaries:

        - ``Lower``: Inner arc at :math:`r = r_{inner}`
        - ``Upper``: Outer arc at :math:`r = r_{outer}`
        - ``Left``: Left radial edge
        - ``Right``: Right radial edge
        - ``Centre``: Centre point (if :math:`r_{inner} = 0`)

    See Also
    --------
    Annulus : Full 360-degree annulus.
    SegmentofAnnulus : Partial annulus with arbitrary angle.

    Examples
    --------
    Create a quarter-disc (no inner hole):

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.QuarterAnnulus(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.0,
    ...     angle=45,
    ...     cellSize=0.05
    ... )

    Notes
    -----
    The mesh coordinate system provides unit vectors via
    ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: tangential direction :math:`(\theta)`

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    # This enables: QuarterAnnulus(radiusOuter=uw.quantity(6370, "km"), ...)
    radiusOuter = uw.scaling.non_dimensionalise(radiusOuter)
    radiusInner = uw.scaling.non_dimensionalise(radiusInner)
    cellSize = uw.scaling.non_dimensionalise(cellSize)
    # angle is in degrees, not a length - don't convert

    class boundaries(Enum):
        Lower = 1
        Upper = 2
        Left = 3
        Right = 4
        Centre = 10

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_QuarterAnnulus_ro{radiusOuter}_ri{radiusInner}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("QuarterAnnulus")

        p0 = gmsh.model.geo.add_point(0.0, 0.0, 0.0, meshSize=cellSize)

        loops = []

        if radiusInner > 0.0:
            p1 = gmsh.model.geo.add_point(radiusInner, 0.0, 0.0, meshSize=cellSize)
            p4 = gmsh.model.geo.add_point(0.0, radiusInner, 0.0, meshSize=cellSize)

        print("add points")

        p2 = gmsh.model.geo.add_point(radiusOuter, 0.0, 0.0, meshSize=cellSize)
        p3 = gmsh.model.geo.add_point(0.0, radiusOuter, 0.0, meshSize=cellSize)

        # gmsh.model.geo.rotate([(p2, p3)], 0, 0, 0, 0, 0.3, 0, math.pi / 2)

        if radiusInner > 0.0:
            gmsh.model.geo.rotate([(0, p2)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))
            gmsh.model.geo.rotate([(0, p3)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))

            gmsh.model.geo.rotate([(0, p1)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))
            gmsh.model.geo.rotate([(0, p2)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))

            l1 = gmsh.model.geo.add_line(p1, p2)
            l3 = gmsh.model.geo.add_line(p3, p4)

            print("add lines")

            c_upper = gmsh.model.geo.add_circle_arc(p2, p0, p3)
            c_lower = gmsh.model.geo.add_circle_arc(p4, p0, p1)

            print("add circles")

            loops = [l1, c_upper, l3, c_lower]

        else:
            gmsh.model.geo.rotate([(0, p2)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))
            gmsh.model.geo.rotate([(0, p3)], 0.0, 0.0, 0.0, 0, 0, 1, np.deg2rad(angle))

            l1 = gmsh.model.geo.add_line(p0, p2)
            l3 = gmsh.model.geo.add_line(p3, p0)

            c_upper = gmsh.model.geo.add_circle_arc(p2, p0, p3)

            loops = [l1, c_upper, l3]

        loop = gmsh.model.geo.add_curve_loop(loops)

        print("add loop")

        s = gmsh.model.geo.add_plane_surface([loop])

        print("add plane surface")

        gmsh.model.geo.synchronize()

        print("synchronize")

        gmsh.model.mesh.embed(0, [p0], 2, s)

        print("embed")

        if radiusInner > 0.0:
            gmsh.model.addPhysicalGroup(
                1,
                [c_lower],
                boundaries.Lower.value,
                name=boundaries.Lower.name,
            )
        else:
            gmsh.model.addPhysicalGroup(
                0, [p0], tag=boundaries.Centre.value, name=boundaries.Centre.name
            )

        gmsh.model.addPhysicalGroup(
            1, [c_upper], boundaries.Upper.value, name=boundaries.Upper.name
        )

        gmsh.model.addPhysicalGroup(1, [l1], boundaries.Left.value, name=boundaries.Left.name)

        gmsh.model.addPhysicalGroup(1, [l3], boundaries.Right.value, name=boundaries.Right.name)

        print("add physical groups")

        gmsh.model.addPhysicalGroup(2, [s], 666666, "Elements")

        print("add elements")

        gmsh.model.geo.synchronize()

        print("synchronize")

        gmsh.model.mesh.generate(2)

        print("generate")

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        boundary_normals=None,
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        verbose=verbose,
    )

    # add boundary normal information to the new mesh
    # this is done now because it requires the coordinate system to be
    # instantiated already (could/should this be done before the mesh is constructed ?)

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0
        Left = new_mesh.CoordinateSystem.unit_e_1
        Right = new_mesh.CoordinateSystem.unit_e_1
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    return new_mesh


@timing.routine_timer_decorator
def Annulus(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    cellSize: float = 0.1,
    cellSizeOuter: float = None,
    cellSizeInner: float = None,
    centre: bool = False,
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
    Create a full 2D annulus mesh.

    Generates a ring-shaped mesh (or disc if ``radiusInner=0``) using
    triangular elements. Provides :math:`(r, \theta)` coordinates with
    radial boundary normal directions.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the annulus. Supports UWQuantity objects.
    radiusInner : float, default=0.547
        Inner radius of the annulus. Set to 0 for a full disc.
    cellSize : float, default=0.1
        Default target mesh element size.
    cellSizeOuter : float, optional
        Element size at the outer boundary. Defaults to ``cellSize``.
    cellSizeInner : float, optional
        Element size at the inner boundary. Defaults to ``cellSize``.
        Use different sizes to create graded meshes.
    centre : bool, default=False
        If True and ``radiusInner=0``, mark the centre point as a
        boundary for applying point constraints.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels to apply. Each level
        approximately quadruples element count.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2D mesh with boundaries:

        - ``Lower``: Inner boundary at :math:`r = r_{inner}`
        - ``Upper``: Outer boundary at :math:`r = r_{outer}`
        - ``Centre``: Centre point (if :math:`r_{inner} = 0` and ``centre=True``)

        The mesh includes a refinement callback that snaps boundary
        nodes back to true circular geometry after refinement.

    See Also
    --------
    QuarterAnnulus : Partial annulus with radial edges.
    AnnulusInternalBoundary : Annulus with an internal interface.
    SphericalShell : 3D equivalent for spherical geometries.

    Examples
    --------
    Create a standard annulus for mantle convection:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.Annulus(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.547,
    ...     cellSize=0.05
    ... )

    Create a graded mesh (finer at inner boundary):

    >>> mesh = uw.meshing.Annulus(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.5,
    ...     cellSizeOuter=0.1,
    ...     cellSizeInner=0.02
    ... )

    Notes
    -----
    The inner radius default of 0.547 corresponds approximately to the
    Earth's core-mantle boundary radius ratio (3480/6371).

    The mesh coordinate system provides unit vectors via
    ``mesh.CoordinateSystem``:

    - ``unit_e_0``: radial direction :math:`(r)`
    - ``unit_e_1``: tangential direction :math:`(\theta)`

    For free-slip boundary conditions on vector problems (e.g., Stokes),
    use a penalty on the normal velocity component::

        Gamma_N = mesh.Gamma  # discrete normal, or
        Gamma_N = mesh.CoordinateSystem.unit_e_0  # analytic radial
        stokes.add_natural_bc(
            penalty * Gamma_N.dot(v_soln.sym) * Gamma_N, "Upper"
        )

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    # This enables: Annulus(radiusOuter=uw.quantity(6370, "km"), ...)
    radiusOuter = uw.scaling.non_dimensionalise(radiusOuter)
    radiusInner = uw.scaling.non_dimensionalise(radiusInner)
    cellSize = uw.scaling.non_dimensionalise(cellSize)
    if cellSizeOuter is not None:
        cellSizeOuter = uw.scaling.non_dimensionalise(cellSizeOuter)
    if cellSizeInner is not None:
        cellSizeInner = uw.scaling.non_dimensionalise(cellSizeInner)

    class boundaries(Enum):
        Lower = 1
        Upper = 2
        Centre = 10

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_ro{radiusOuter}_ri{radiusInner}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    if cellSizeInner is None:
        cellSizeInner = cellSize

    if cellSizeOuter is None:
        cellSizeOuter = cellSize

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("Annulus")

        p1 = gmsh.model.geo.add_point(0.00, 0.00, 0.00, meshSize=cellSizeInner)

        loops = []

        if radiusInner > 0.0:
            p2 = gmsh.model.geo.add_point(radiusInner, 0.0, 0.0, meshSize=cellSizeInner)
            p3 = gmsh.model.geo.add_point(-radiusInner, 0.0, 0.0, meshSize=cellSizeInner)

            c1 = gmsh.model.geo.add_circle_arc(p2, p1, p3)
            c2 = gmsh.model.geo.add_circle_arc(p3, p1, p2)

            cl1 = gmsh.model.geo.add_curve_loop([c1, c2], tag=boundaries.Lower.value)

            loops = [cl1] + loops

        p4 = gmsh.model.geo.add_point(radiusOuter, 0.0, 0.0, meshSize=cellSizeOuter)
        p5 = gmsh.model.geo.add_point(-radiusOuter, 0.0, 0.0, meshSize=cellSizeOuter)

        c3 = gmsh.model.geo.add_circle_arc(p4, p1, p5)
        c4 = gmsh.model.geo.add_circle_arc(p5, p1, p4)

        # l1 = gmsh.model.geo.add_line(p5, p4)

        cl2 = gmsh.model.geo.add_curve_loop([c3, c4], tag=boundaries.Upper.value)

        loops = [cl2] + loops

        s = gmsh.model.geo.add_plane_surface(loops)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.embed(0, [p1], 2, s)

        if radiusInner > 0.0:
            gmsh.model.addPhysicalGroup(
                1,
                [c1, c2],
                boundaries.Lower.value,
                name=boundaries.Lower.name,
            )
        else:
            if centre is True:
                gmsh.model.addPhysicalGroup(
                    0, [p1], tag=boundaries.Centre.value, name=boundaries.Centre.name
                )

        gmsh.model.addPhysicalGroup(1, [c3, c4], boundaries.Upper.value, name=boundaries.Upper.name)
        gmsh.model.addPhysicalGroup(2, [s], 666666, "Elements")

        gmsh.model.geo.synchronize()

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    def annulus_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 2)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    # This needs to respect the size of the elements so it
    # does not flag points that are actually in the mesh.

    def annulus_return_coords_to_bounds(coords):

        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= 0.99 * radiusOuter / (Rsq[outside] ** 0.5).reshape(-1, 1)
        coords[inside, :] *= 1.01 * radiusInner / (Rsq[inside] ** 0.5).reshape(-1, 1)

        return coords

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        refinement=refinement,
        refinement_callback=annulus_mesh_refinement_callback,
        return_coords_to_bounds=annulus_return_coords_to_bounds,
        verbose=verbose,
    )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Full annulus: rigid rotation about z-axis
    x, y = new_mesh.X
    new_mesh._nullspace_rotations = [sympy.Matrix([-y, x])]

    # Bounding-surface objects for tangent slip: Upper/Lower are radial about the
    # origin at the known radii (see docs/developer/design/boundary-slip-strategy.md).
    from underworld3.meshing.bounding_surface import register_radial_surfaces
    register_radial_surfaces(
        new_mesh, centre=(0.0, 0.0),
        label_radius={"Upper": radiusOuter, "Lower": radiusInner})

    return new_mesh


@timing.routine_timer_decorator
def SegmentofAnnulus(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    angleExtent: float = 45,
    cellSize: float = 0.1,
    centre: bool = False,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    """
    Generates a segment of an annulus using Gmsh. This function creates a 2D mesh of an annular segment defined by outer and inner radii,
    and the extent of the angle. The mesh can be customized with various parameters like cell size and verbosity.

    Parameters
    ----------
    radiusOuter : float, optional
        The outer radius of the annular segment. Default is 1.0.
    radiusInner : float, optional
        The inner radius of the annular segment. Default is 0.547.
    angleExtent : float, optional
        The angular extent of the segment in degrees. Default is 45.
    cellSize : float, optional
        The target size for the mesh elements. Default is 0.1.
    centre : bool, optional
        If True, the segment will be centered at the origin. Default is False.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, optional
        The quadrature degree for integration. Default is 2.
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

    Returns
    -------
    Mesh
        The generated annular segment mesh.

    Examples
    --------
    >>> mesh = uw.meshing.SegmentofAnnulus(
    ...     radiusOuter=2.0,
    ...     radiusInner=1.0,
    ...     angleExtent=90.0,
    ...     cellSize=0.05,
    ...     centre=True,
    ... )
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    radiusOuter = uw.scaling.non_dimensionalise(radiusOuter)
    radiusInner = uw.scaling.non_dimensionalise(radiusInner)
    cellSize = uw.scaling.non_dimensionalise(cellSize)
    # angleExtent is in degrees, not a length - don't convert

    class boundaries(Enum):
        Lower = 1
        Upper = 2
        Left = 3
        Right = 4
        Centre = 10

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_SegmentOfAnnulus_ro{radiusOuter}_ri{radiusInner}_extent{angleExtent}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    # error checks
    if radiusInner <= 0 or not (0 < angleExtent < 180):
        raise ValueError(
            "Invalid input parameters: "
            "radiusInner must be greater than 0, "
            "and angleExtent must be within the range (0, 180)."
        )

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("SegmentofAnnulus")

        p0 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, meshSize=cellSize)

        # angle Extent in radian
        angleExtentRadian = np.deg2rad(angleExtent)
        theta1 = (np.pi - angleExtentRadian) / 2
        theta2 = theta1 + angleExtentRadian

        loops = []

        if radiusInner > 0.0:
            p1 = gmsh.model.geo.addPoint(
                radiusInner * np.cos(theta1),
                radiusInner * np.sin(theta1),
                0.0,
                meshSize=cellSize,
            )
            p4 = gmsh.model.geo.addPoint(
                radiusInner * np.cos(theta2),
                radiusInner * np.sin(theta2),
                0.0,
                meshSize=cellSize,
            )

        p2 = gmsh.model.geo.addPoint(
            radiusOuter * np.cos(theta1),
            radiusOuter * np.sin(theta1),
            0.0,
            meshSize=cellSize,
        )
        p3 = gmsh.model.geo.addPoint(
            radiusOuter * np.cos(theta2),
            radiusOuter * np.sin(theta2),
            0.0,
            meshSize=cellSize,
        )

        if radiusInner > 0.0:
            l_right = gmsh.model.geo.addLine(p1, p2)
            l_left = gmsh.model.geo.addLine(p3, p4)
            c_upper = gmsh.model.geo.addCircleArc(p2, p0, p3)
            c_lower = gmsh.model.geo.addCircleArc(p4, p0, p1)
            loops = [c_lower, l_right, c_upper, l_left]
        else:
            l_right = gmsh.model.geo.addLine(p0, p2)
            l_left = gmsh.model.geo.addLine(p3, p0)
            c_upper = gmsh.model.geo.addCircleArc(p2, p0, p3)
            loops = [l_right, c_upper, l_left]

        loop = gmsh.model.geo.addCurveLoop(loops)
        s = gmsh.model.geo.addPlaneSurface([loop])

        # gmsh.model.mesh.embed(0, [p0], 2, s) # not sure use of this line

        if radiusInner > 0.0:
            gmsh.model.addPhysicalGroup(
                1, [c_lower], boundaries.Lower.value, name=boundaries.Lower.name
            )
        else:
            gmsh.model.addPhysicalGroup(
                0, [p0], tag=boundaries.Centre.value, name=boundaries.Centre.name
            )

        gmsh.model.addPhysicalGroup(
            1, [c_upper], boundaries.Upper.value, name=boundaries.Upper.name
        )
        gmsh.model.addPhysicalGroup(1, [l_left], boundaries.Left.value, name=boundaries.Left.name)
        gmsh.model.addPhysicalGroup(
            1, [l_right], boundaries.Right.value, name=boundaries.Right.name
        )
        gmsh.model.addPhysicalGroup(2, [s], 666666, "Elements")

        gmsh.model.geo.synchronize()

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    def annulus_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 2)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    # This needs to respect the size of the elements so it
    # does not flag points that are actually in the mesh.

    def annulus_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= 0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))

        return coords

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        refinement=refinement,
        refinement_callback=annulus_mesh_refinement_callback,
        return_coords_to_bounds=annulus_return_coords_to_bounds,
        verbose=verbose,
    )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    return new_mesh


@timing.routine_timer_decorator
def AnnulusWithSpokes(
    radiusOuter: float = 1.0,
    radiusInner: float = 0.547,
    cellSizeOuter: float = 0.1,
    cellSizeInner: float = None,
    centre: bool = False,
    spokes: int = 3,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    """
    Create an annulus mesh divided into sectors by radial spokes.

    Generates a ring-shaped mesh with radial internal boundaries (spokes)
    that divide the annulus into equal angular sectors. Useful for problems
    requiring sector-wise analysis or periodic boundary conditions.

    Parameters
    ----------
    radiusOuter : float, default=1.0
        Outer radius of the annulus.
    radiusInner : float, default=0.547
        Inner radius of the annulus.
    cellSizeOuter : float, default=0.1
        Element size at the outer boundary.
    cellSizeInner : float, optional
        Element size at the inner boundary. Defaults to ``cellSizeOuter``.
    centre : bool, default=False
        Mark the centre point as a boundary (if radiusInner=0).
    spokes : int, default=3
        Number of radial spokes dividing the annulus. Creates ``spokes``
        equal angular sectors.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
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
        A 2D mesh with boundaries:

        - ``Lower``: Inner boundary at :math:`r = r_{inner}`
        - ``LowerPlus``: Inner boundary + spokes (for BCs)
        - ``Upper``: Outer boundary at :math:`r = r_{outer}`
        - ``UpperPlus``: Outer boundary + spokes (for BCs)
        - ``Spokes``: Radial spoke boundaries

    See Also
    --------
    Annulus : Standard annulus without spokes.

    Examples
    --------
    Create a 6-sector annulus:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.AnnulusWithSpokes(
    ...     radiusOuter=1.0,
    ...     radiusInner=0.5,
    ...     spokes=6,
    ...     cellSizeOuter=0.05
    ... )

    Notes
    -----
    The ``LowerPlus`` and ``UpperPlus`` boundaries are composite labels
    that include both the curved boundaries and the spoke edges, useful
    for applying no-slip conditions that include radial walls.

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    radiusOuter = uw.scaling.non_dimensionalise(radiusOuter)
    radiusInner = uw.scaling.non_dimensionalise(radiusInner)
    cellSizeOuter = uw.scaling.non_dimensionalise(cellSizeOuter)
    if cellSizeInner is not None:
        cellSizeInner = uw.scaling.non_dimensionalise(cellSizeInner)
    # spokes is a count, not a length - don't convert

    class boundaries(Enum):
        Lower = 10
        LowerPlus = 11
        Upper = 20
        UpperPlus = 21
        Centre = 1
        Spokes = 99

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_ro{radiusOuter}_ri{radiusInner}_csize{cellSizeOuter}.msh"
    else:
        uw_filename = filename

    if cellSizeInner is None:
        cellSizeInner = cellSizeOuter

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("Annulus")

        theta = 2 * np.pi / spokes

        p0 = gmsh.model.geo.add_point(0.00, 0.00, 0.00, meshSize=cellSizeInner)

        loops = []
        outer_segments = []
        inner_segments = []
        spoke_segments = []

        if radiusInner > 0.0:
            p1 = gmsh.model.geo.add_point(0.0, radiusInner, 0.0, meshSize=cellSizeInner)
            p2 = gmsh.model.geo.add_point(
                radiusInner * np.sin(theta),
                radiusInner * np.cos(theta),
                0.0,
                meshSize=cellSizeInner,
            )
            c1 = gmsh.model.geo.add_circle_arc(p1, p0, p2)

            inner_segments.append(c1)

        p3 = gmsh.model.geo.add_point(0.0, radiusOuter, 0.0, meshSize=cellSizeOuter)
        p4 = gmsh.model.geo.add_point(
            radiusOuter * np.sin(theta),
            radiusOuter * np.cos(theta),
            0.0,
            meshSize=cellSizeOuter,
        )

        c2 = gmsh.model.geo.add_circle_arc(p3, p0, p4)

        outer_segments.append(c2)

        if radiusInner > 0.0:
            l1 = gmsh.model.geo.add_line(p1, p3)
            l2 = gmsh.model.geo.add_line(p2, p4)

            cl1 = gmsh.model.geo.add_curve_loop([c1, l2, -c2, -l1])

        else:
            l1 = gmsh.model.geo.add_line(p0, p3)
            l2 = gmsh.model.geo.add_line(p0, p4)

            cl1 = gmsh.model.geo.add_curve_loop([l2, -c2, -l1])

        spoke_segments.append(l1)
        spoke_segments.append(l2)

        gmsh.model.geo.addPlaneSurface([cl1], tag=-1)
        loops.append(cl1)

        # Now copy / rotate

        for i in range(1, spokes):
            new_slice = gmsh.model.geo.copy([(2, cl1)])
            gmsh.model.geo.rotate(new_slice, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, i * theta)
            gmsh.model.geo.synchronize()

            _, new_lines = gmsh.model.get_adjacencies(2, new_slice[0][1])

            loops.append(new_slice[0][1])

            if radiusInner > 0:
                inner_segments.append(new_lines[0])
                outer_segments.append(new_lines[2])
                spoke_segments.append(new_lines[1])
                spoke_segments.append(new_lines[3])
            else:
                outer_segments.append(new_lines[1])
                spoke_segments.append(new_lines[0])
                spoke_segments.append(new_lines[2])

        gmsh.model.geo.synchronize()
        # We finally generate and save the mesh:

        gmsh.model.addPhysicalGroup(1, outer_segments, boundaries.Upper.value)
        gmsh.model.setPhysicalName(1, boundaries.Upper.value, boundaries.Upper.name)

        gmsh.model.addPhysicalGroup(1, inner_segments, boundaries.Lower.value)
        gmsh.model.setPhysicalName(1, boundaries.Lower.value, boundaries.Lower.name)

        gmsh.model.addPhysicalGroup(1, spoke_segments, boundaries.Spokes.value)
        gmsh.model.setPhysicalName(1, boundaries.Spokes.value, boundaries.Spokes.name)

        gmsh.model.addPhysicalGroup(2, loops, 30)
        gmsh.model.setPhysicalName(2, 30, "Elements")

        if radiusInner > 0.0:
            gmsh.model.remove_entities([(0, p0)])
        elif centre is True:
            gmsh.model.addPhysicalGroup(
                0, [p0], tag=boundaries.Centre.value, name=boundaries.Centre.name
            )

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)
    walls = (boundaries.Upper, boundaries.Lower) if radiusInner > 0 else (boundaries.Upper,)
    source = _composite_source(source, in_memory, boundaries, boundaries.Spokes, walls)


    # Ensure boundaries conform (if refined)
    # This is equivalent to a partial function because it already
    # knows the configuration of THIS spherical mesh and
    # is called if the general mesh routine does some refinement
    # and the new dm object needs some tweeks

    def annulus_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 2)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))

        c2.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c2)

        return

    def annulus_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= 0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))

        return coords

    new_mesh = Mesh(
        source,
        degree=degree,
        qdegree=qdegree,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        boundaries=boundaries,
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        refinement=refinement,
        refinement_callback=annulus_mesh_refinement_callback,
        return_coords_to_bounds=annulus_return_coords_to_bounds,
        verbose=verbose,
    )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0 * sympy.Piecewise(
            (1.0, new_mesh.CoordinateSystem.R[0] < 1.01 * radiusInner),
            (0.0, True),
        )
        Upper = new_mesh.CoordinateSystem.unit_e_0 * sympy.Piecewise(
            (1.0, new_mesh.CoordinateSystem.R[0] > 0.99 * radiusOuter),
            (0.0, True),
        )
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Full annulus with spokes: rigid rotation about z-axis
    x, y = new_mesh.X
    new_mesh._nullspace_rotations = [sympy.Matrix([-y, x])]

    return new_mesh


@timing.routine_timer_decorator
def AnnulusInternalBoundary(
    radiusOuter: float = 1.5,
    radiusInternal: float = 1.0,
    radiusInner: float = 0.547,
    cellSize: float = 0.1,
    cellSize_Outer: float = None,
    cellSize_Inner: float = None,
    cellSize_Internal: float = None,
    centre: bool = False,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    """
    Create an annulus mesh with a circular internal boundary.

    Generates an annular mesh with an embedded internal boundary at a
    specified radius, useful for tracking flux across interfaces or
    defining different material layers.

    Parameters
    ----------
    radiusOuter : float, default=1.5
        Outer radius of the annulus.
    radiusInternal : float, default=1.0
        Radius of the internal boundary surface.
    radiusInner : float, default=0.547
        Inner radius of the annulus.
    cellSize : float, default=0.1
        Default target mesh element size.
    cellSize_Outer : float, optional
        Element size at the outer boundary.
    cellSize_Inner : float, optional
        Element size at the inner boundary.
    cellSize_Internal : float, optional
        Element size at the internal boundary.
    centre : bool, default=False
        Mark the centre point as a boundary (if radiusInner=0).
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2D mesh with boundaries:

        - ``Lower``: Inner boundary at :math:`r = r_{inner}`
        - ``Internal``: Internal boundary at :math:`r = r_{internal}`
        - ``Upper``: Outer boundary at :math:`r = r_{outer}`
        - ``Centre``: Centre point (if radiusInner=0 and ``centre=True``)

    See Also
    --------
    Annulus : Annulus without internal boundary.
    BoxInternalBoundary : Cartesian box with internal boundary.
    SphericalShellInternalBoundary : 3D spherical equivalent.

    Examples
    --------
    Create an annulus with an internal tracking surface:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.AnnulusInternalBoundary(
    ...     radiusOuter=1.0,
    ...     radiusInternal=0.7,
    ...     radiusInner=0.5,
    ...     cellSize=0.03
    ... )

    Notes
    -----
    The internal boundary is useful for calculating radial heat or
    mass flux across a specified radius (e.g., core-mantle boundary,
    thermal boundary layer).

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    radiusOuter = uw.scaling.non_dimensionalise(radiusOuter)
    radiusInternal = uw.scaling.non_dimensionalise(radiusInternal)
    radiusInner = uw.scaling.non_dimensionalise(radiusInner)
    cellSize = uw.scaling.non_dimensionalise(cellSize)
    if cellSize_Outer is not None:
        cellSize_Outer = uw.scaling.non_dimensionalise(cellSize_Outer)
    if cellSize_Inner is not None:
        cellSize_Inner = uw.scaling.non_dimensionalise(cellSize_Inner)
    if cellSize_Internal is not None:
        cellSize_Internal = uw.scaling.non_dimensionalise(cellSize_Internal)

    class boundaries(Enum):
        Lower = 1
        Internal = 2
        Upper = 3
        Centre = 10

    class regions(Enum):
        Inner = 101
        Outer = 102

    if cellSize_Inner is None:
        cellSize_Inner = cellSize

    if cellSize_Outer is None:
        cellSize_Outer = cellSize

    if cellSize_Internal is None:
        cellSize_Internal = cellSize

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_internalBoundary_rO{radiusOuter}rInt{radiusInternal}_rI{radiusInner}_csize{cellSize}_csizefs{cellSize_Outer}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("AnnulusFS")

        p1 = gmsh.model.geo.add_point(0.0, 0.0, 0.0, meshSize=cellSize_Inner)

        loops = []

        if radiusInner > 0.0:
            p2 = gmsh.model.geo.add_point(radiusInner, 0.0, 0.0, meshSize=cellSize_Inner)
            p3 = gmsh.model.geo.add_point(-radiusInner, 0.0, 0.0, meshSize=cellSize_Inner)

            c1 = gmsh.model.geo.add_circle_arc(p2, p1, p3)
            c2 = gmsh.model.geo.add_circle_arc(p3, p1, p2)

            cl1 = gmsh.model.geo.add_curve_loop([c1, c2], tag=boundaries.Lower.value)

            loops = [cl1] + loops

        p4 = gmsh.model.geo.add_point(radiusInternal, 0.0, 0.0, meshSize=cellSize_Internal)
        p5 = gmsh.model.geo.add_point(-radiusInternal, 0.0, 0.0, meshSize=cellSize_Internal)

        c3 = gmsh.model.geo.add_circle_arc(p4, p1, p5)
        c4 = gmsh.model.geo.add_circle_arc(p5, p1, p4)

        cl2 = gmsh.model.geo.add_curve_loop([c3, c4], tag=boundaries.Internal.value)

        # Outermost mesh

        p6 = gmsh.model.geo.add_point(radiusOuter, 0.0, 0.0, meshSize=cellSize_Outer)
        p7 = gmsh.model.geo.add_point(-radiusOuter, 0.0, 0.0, meshSize=cellSize_Outer)

        c5 = gmsh.model.geo.add_circle_arc(p6, p1, p7)
        c6 = gmsh.model.geo.add_circle_arc(p7, p1, p6)

        cl3 = gmsh.model.geo.add_curve_loop([c5, c6], tag=boundaries.Upper.value)

        # Create two surfaces sharing the internal boundary (no embed needed)
        if radiusInner > 0.0:
            s_inner = gmsh.model.geo.add_plane_surface([cl2, cl1])
        else:
            s_inner = gmsh.model.geo.add_plane_surface([cl2])

        s_outer = gmsh.model.geo.add_plane_surface([cl3, cl2])

        gmsh.model.geo.synchronize()

        if radiusInner == 0.0:
            gmsh.model.mesh.embed(0, [p1], 2, s_inner)
            gmsh.model.geo.synchronize()

        # Boundary physical groups (1D)
        if radiusInner > 0.0:
            gmsh.model.addPhysicalGroup(
                1, [c1, c2], boundaries.Lower.value, name=boundaries.Lower.name
            )
        else:
            if centre is True:
                gmsh.model.addPhysicalGroup(
                    0, [p1], tag=boundaries.Centre.value, name=boundaries.Centre.name
                )

        gmsh.model.addPhysicalGroup(
            1,
            [c3, c4],
            boundaries.Internal.value,
            name=boundaries.Internal.name,
        )
        gmsh.model.addPhysicalGroup(
            1,
            [c5, c6],
            boundaries.Upper.value,
            name=boundaries.Upper.name,
        )

        # Region physical groups (2D) — labels cells by region
        gmsh.model.addPhysicalGroup(
            2, [s_inner], tag=regions.Inner.value, name=regions.Inner.name
        )
        gmsh.model.addPhysicalGroup(
            2, [s_outer], tag=regions.Outer.value, name=regions.Outer.name
        )
        gmsh.model.addPhysicalGroup(2, [s_inner, s_outer], 666666, "Elements")

        gmsh.model.geo.synchronize()

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    ## This is the same as the simple annulus
    def annulus_internal_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= 0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))

        return coords

    ## This has an additional step to move the inner boundary
    def annulus_internal_mesh_refinement_callback(dm):
        r_o = radiusOuter
        r_i = radiusInner
        r_int = radiusInternal

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 2)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))

        internalIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Internal"
        )

        coords[internalIndices] *= r_int / (1.0e-16 + R[internalIndices].reshape(-1, 1))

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
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        refinement=refinement,
        refinement_callback=annulus_internal_mesh_refinement_callback,
        return_coords_to_bounds=annulus_internal_return_coords_to_bounds,
        verbose=verbose,
    )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0
        Internal = new_mesh.CoordinateSystem.unit_e_0
        Centre = None

    # Consumed by Mesh.canonical_normal — mesh.Gamma on the Internal
    # boundary resolves to this analytic radial normal (issue #327).
    new_mesh.boundary_normals = boundary_normals
    new_mesh.regions = regions

    # Full annulus with internal boundary: rigid rotation about z-axis
    x, y = new_mesh.X
    new_mesh._nullspace_rotations = [sympy.Matrix([-y, x])]

    # Radial bounding surfaces: Upper/Lower slip+snap as usual; the embedded
    # Internal circle is INTERIOR — adapt() snaps refinement onto its true
    # radius, but the movers keep its nodes pinned (interface motion is
    # physics-owned, 2026-07 round-3b ruling).
    from underworld3.meshing.bounding_surface import register_radial_surfaces
    register_radial_surfaces(
        new_mesh, centre=(0.0, 0.0),
        label_radius={"Upper": radiusOuter, "Lower": radiusInner,
                      "Internal": radiusInternal},
        interior=("Internal",))

    return new_mesh


@timing.routine_timer_decorator
def DiscInternalBoundaries(
    radiusUpper: float = 1.5,
    radiusInternal: float = 1.0,
    radiusLower: float = 0.547,
    cellSize: float = 0.1,
    cellSize_Upper: float = None,
    cellSize_Lower: float = None,
    cellSize_Internal: float = None,
    cellSize_Centre: float = None,
    degree: int = 1,
    qdegree: int = 2,
    filename=None,
    refinement=None,
    gmsh_verbosity=0,
    verbose=False,
    *,
    in_memory=False,
):
    """
    Create a disc mesh with multiple concentric internal boundaries.

    Generates a full disc (extending to centre) with two embedded
    circular internal boundaries at specified radii. Useful for
    multi-layer problems or tracking flux across multiple interfaces.

    Parameters
    ----------
    radiusUpper : float, default=1.5
        Outer radius of the disc.
    radiusInternal : float, default=1.0
        Radius of the middle internal boundary.
    radiusLower : float, default=0.547
        Radius of the inner internal boundary.
    cellSize : float, default=0.1
        Default target mesh element size.
    cellSize_Upper : float, optional
        Element size at the outer boundary.
    cellSize_Lower : float, optional
        Element size at the lower internal boundary.
    cellSize_Internal : float, optional
        Element size at the middle internal boundary.
    cellSize_Centre : float, optional
        Element size at the disc centre.
    degree : int, default=1
        Degree of the mesh coordinates. Only 1, straight-sided cells, is
        supported, and any other value raises (#978). A variable's own
        ``degree`` sets the order of its field.
    qdegree : int, default=2
        Quadrature degree for numerical integration.
    in_memory : bool, default=False
        Transfer the mesh directly to PETSc without intermediate files. Omit filename.
    filename : str, optional
        Path to save the mesh file.
    refinement : int, optional
        Number of uniform refinement levels; the walls are snapped back onto
        their circles at each level.
    gmsh_verbosity : int, default=0
        Gmsh output verbosity level.
    verbose : bool, default=False
        Print diagnostic information.

    Returns
    -------
    Mesh
        A 2D mesh with boundaries:

        - ``Lower``: Inner internal boundary at :math:`r = r_{lower}`
        - ``Internal``: Middle internal boundary at :math:`r = r_{internal}`
        - ``Upper``: Outer boundary at :math:`r = r_{upper}`
        - ``Centre``: Centre point

    See Also
    --------
    AnnulusInternalBoundary : Annulus with one internal boundary.

    Examples
    --------
    Create a disc with two tracking surfaces:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.DiscInternalBoundaries(
    ...     radiusUpper=1.0,
    ...     radiusInternal=0.7,
    ...     radiusLower=0.4,
    ...     cellSize=0.03
    ... )

    Notes
    -----
    Unlike AnnulusInternalBoundary, this mesh extends to the centre
    (no inner hole). All internal boundaries are embedded as mesh
    edges, allowing flux integration across each interface.

    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    radiusUpper = uw.scaling.non_dimensionalise(radiusUpper)
    radiusInternal = uw.scaling.non_dimensionalise(radiusInternal)
    radiusLower = uw.scaling.non_dimensionalise(radiusLower)
    cellSize = uw.scaling.non_dimensionalise(cellSize)
    if cellSize_Upper is not None:
        cellSize_Upper = uw.scaling.non_dimensionalise(cellSize_Upper)
    if cellSize_Lower is not None:
        cellSize_Lower = uw.scaling.non_dimensionalise(cellSize_Lower)
    if cellSize_Internal is not None:
        cellSize_Internal = uw.scaling.non_dimensionalise(cellSize_Internal)
    if cellSize_Centre is not None:
        cellSize_Centre = uw.scaling.non_dimensionalise(cellSize_Centre)

    class boundaries(Enum):
        Lower = 1
        Internal = 2
        Upper = 3
        Centre = 10

    if cellSize_Lower is None:
        cellSize_Lower = cellSize

    if cellSize_Upper is None:
        cellSize_Upper = cellSize

    if cellSize_Internal is None:
        cellSize_Internal = cellSize

    if cellSize_Centre is None:
        cellSize_Centre = cellSize

    if in_memory and filename is not None:
        raise ValueError("in_memory=True cannot be combined with filename")
    if in_memory:
        uw_filename = None
    elif filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_disc_internalBoundaries_rO{radiusUpper}rInt{radiusInternal}_rI{radiusLower}_csize{cellSize}_csizefs{cellSize_Upper}.msh"
    else:
        uw_filename = filename

    def _build_geometry():
        import gmsh

        gmsh.option.setNumber("General.Verbosity", gmsh_verbosity)
        gmsh.model.add("AnnulusFS")

        p1 = gmsh.model.geo.add_point(1.0e-16, 0.0, 0.0, meshSize=cellSize_Centre)

        loops = []

        p2 = gmsh.model.geo.add_point(radiusLower, 0.0, 0.0, meshSize=cellSize_Lower)
        p3 = gmsh.model.geo.add_point(-radiusLower, 0.0, 0.0, meshSize=cellSize_Lower)

        c1 = gmsh.model.geo.add_circle_arc(p2, p1, p3)
        c2 = gmsh.model.geo.add_circle_arc(p3, p1, p2)

        cl1 = gmsh.model.geo.add_curve_loop([c1, c2], tag=boundaries.Lower.value)

        # loops = [cl1] + loops

        p4 = gmsh.model.geo.add_point(radiusInternal, 0.0, 0.0, meshSize=cellSize_Internal)
        p5 = gmsh.model.geo.add_point(-radiusInternal, 0.0, 0.0, meshSize=cellSize_Internal)

        c3 = gmsh.model.geo.add_circle_arc(p4, p1, p5)
        c4 = gmsh.model.geo.add_circle_arc(p5, p1, p4)

        cl2 = gmsh.model.geo.add_curve_loop([c3, c4], tag=boundaries.Internal.value)

        # Outermost mesh

        p6 = gmsh.model.geo.add_point(radiusUpper, 0.0, 0.0, meshSize=cellSize_Upper)
        p7 = gmsh.model.geo.add_point(-radiusUpper, 0.0, 0.0, meshSize=cellSize_Upper)

        c5 = gmsh.model.geo.add_circle_arc(p6, p1, p7)
        c6 = gmsh.model.geo.add_circle_arc(p7, p1, p6)

        cl3 = gmsh.model.geo.add_curve_loop([c5, c6], tag=boundaries.Upper.value)

        loops = [cl3] + loops

        s = gmsh.model.geo.add_plane_surface(loops)

        ## Now add embedded surfaces

        gmsh.model.geo.synchronize()
        gmsh.model.mesh.embed(0, [p1], 2, s)

        gmsh.model.geo.synchronize()
        gmsh.model.mesh.embed(1, [c1, c2], 2, s)

        gmsh.model.geo.synchronize()
        gmsh.model.mesh.embed(1, [c3, c4], 2, s)

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [c1, c2], boundaries.Lower.value, name=boundaries.Lower.name)

        gmsh.model.addPhysicalGroup(
            0, [p1], tag=boundaries.Centre.value, name=boundaries.Centre.name
        )

        gmsh.model.addPhysicalGroup(
            1,
            [c3, c4],
            boundaries.Internal.value,
            name=boundaries.Internal.name,
        )
        gmsh.model.addPhysicalGroup(
            1,
            [c5, c6],
            boundaries.Upper.value,
            name=boundaries.Upper.name,
        )

        gmsh.model.addPhysicalGroup(2, [s], 666666, "Elements")
        gmsh.model.geo.synchronize()

        gmsh.model.mesh.generate(2)

    source = _generate_mesh(_build_geometry, uw_filename, in_memory)

    ## This is the same as the simple annulus
    def annulus_internal_return_coords_to_bounds(coords):
        Rsq = coords[:, 0] ** 2 + coords[:, 1] ** 2

        outside = Rsq > radiusOuter**2
        inside = Rsq < radiusInner**2

        coords[outside, :] *= 0.99 * radiusOuter / np.sqrt(Rsq[outside].reshape(-1, 1))
        coords[inside, :] *= 1.01 * radiusInner / np.sqrt(Rsq[inside].reshape(-1, 1))

        return coords

    ## This has an additional step to move the inner boundary
    def annulus_internal_mesh_refinement_callback(dm):
        # this generator's own radii (the callback once read another
        # generator's radiusOuter and radiusInner, and raised NameError)
        r_o = radiusUpper
        r_i = radiusLower
        r_int = radiusInternal

        import underworld3 as uw

        c2 = dm.getCoordinatesLocal()
        coords = c2.array.reshape(-1, 2)
        R = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)

        upperIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Upper"
        )
        coords[upperIndices] *= r_o / R[upperIndices].reshape(-1, 1)

        lowerIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Lower"
        )

        coords[lowerIndices] *= r_i / (1.0e-16 + R[lowerIndices].reshape(-1, 1))

        internalIndices = uw.cython.petsc_discretisation.petsc_dm_find_labeled_points_local(
            dm, "Internal"
        )

        coords[internalIndices] *= r_int / (1.0e-16 + R[internalIndices].reshape(-1, 1))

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
        coordinate_system_type=CoordinateSystemType.CYLINDRICAL2D,
        refinement=refinement,
        refinement_callback=annulus_internal_mesh_refinement_callback,
        return_coords_to_bounds=annulus_internal_return_coords_to_bounds,
        verbose=verbose,
    )

    class boundary_normals(Enum):
        Lower = new_mesh.CoordinateSystem.unit_e_0
        Upper = new_mesh.CoordinateSystem.unit_e_0
        Internal = new_mesh.CoordinateSystem.unit_e_0
        Centre = None

    # boundary_normals deprecated — use mesh.Gamma inside integrands and BCs,
    # or mesh.boundary_normal(boundary) for a per-boundary P1 normal field.
    # NOT mesh.Gamma_P1: it is deprecated too, and off-kernel it falls back to
    # a coordinate direction rather than a normal (#538).

    # Full disc with internal boundaries: rigid rotation about z-axis
    x, y = new_mesh.X
    new_mesh._nullspace_rotations = [sympy.Matrix([-y, x])]

    return new_mesh
