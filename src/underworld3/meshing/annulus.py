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
from underworld3.meshing._mesh_files import mesh_file_dir, write_gmsh
from underworld3.discretisation import Mesh
from underworld3 import VarType
from underworld3.coordinates import CoordinateSystemType
from underworld3.discretisation import _from_gmsh as gmsh2dmplex
import underworld3.timing as timing
import underworld3.cython.petsc_discretisation

import sympy

# Note: Mesh coordinates are always in non-dimensional (scaled) units
# The uw.scaling.non_dimensionalise() function handles unit conversion for UWQuantity,
# UWexpression, and plain numbers (pass-through for plain numbers)


def _as_python_argument(value):
    """``value`` as it would be written in a call: a quantity as ``uw.quantity(...)``."""
    if isinstance(value, uw.function.quantities.UWQuantity):
        return f'uw.quantity({value.magnitude!r}, "{value.units}")'
    return f"{value}"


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
):
    r"""
    Removed: use :func:`SegmentofAnnulus` (#1442).

    With an inner radius, QuarterAnnulus built a skewed region: at its default
    ``angle=45`` the outer arc spanned 90 to 135 degrees and the inner arc 45 to
    90, half the area of a quarter annulus, and ``angle`` never set the span
    its documentation gave. It now refuses, and its message gives the
    equivalent call:

    >>> mesh = uw.meshing.SegmentofAnnulus(
    ...     radiusOuter=1.0, radiusInner=0.547, angleExtent=90, cellSize=0.1
    ... )

    a quarter annulus from 45 to 135 degrees (``radiusInner=0`` gives a quarter
    disc). The two functions name the radial edges the other way round:
    SegmentofAnnulus's ``Right`` is the edge at the smaller angle, which
    QuarterAnnulus called ``Left``.

    Raises
    ------
    RuntimeError
        Always.
    """
    # the old signature stays, so an old call reaches this message, not a TypeError
    raise RuntimeError(
        "QuarterAnnulus has been removed (#1442): with an inner radius it built a "
        "skewed region (at angle=45, half the area of a quarter annulus), and its "
        "angle did not set the span it documented. Use "
        f"uw.meshing.SegmentofAnnulus(radiusOuter={_as_python_argument(radiusOuter)}, "
        f"radiusInner={_as_python_argument(radiusInner)}, angleExtent=90, "
        f"cellSize={_as_python_argument(cellSize)}), a "
        "quarter annulus from 45 to 135 degrees (radiusInner=0 gives a quarter "
        "disc; for 0 to 90 degrees, turn it by -45 degrees with mesh.deform). "
        "Left and Right are swapped between the two: SegmentofAnnulus's Right is "
        "the edge at the smaller angle, which QuarterAnnulus called Left, so "
        "check the boundary conditions on those edges."
    )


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
    SegmentofAnnulus : Segment of an annulus, or sector of a disc, with radial edges.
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
    radiusOuter = uw.scaling._length_in_model_units(radiusOuter, "radiusOuter")
    radiusInner = uw.scaling._length_in_model_units(radiusInner, "radiusInner")
    cellSize = uw.scaling._length_in_model_units(cellSize, "cellSize")
    if cellSizeOuter is not None:
        cellSizeOuter = uw.scaling._length_in_model_units(cellSizeOuter, "cellSizeOuter")
    if cellSizeInner is not None:
        cellSizeInner = uw.scaling._length_in_model_units(cellSizeInner, "cellSizeInner")

    class boundaries(Enum):
        Lower = 1
        Upper = 2
        Centre = 10

    if filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_ro{radiusOuter}_ri{radiusInner}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    if cellSizeInner is None:
        cellSizeInner = cellSize

    if cellSizeOuter is None:
        cellSizeOuter = cellSize

    if uw.mpi.rank == 0:
        import gmsh

        gmsh.initialize()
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
        write_gmsh(uw_filename)
        gmsh.finalize()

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
        uw_filename,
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
):
    r"""
    Create a segment of an annulus, or a sector of a disc, in 2D.

    The segment is centred on the :math:`y` axis: it spans
    :math:`90^\circ - \tfrac{1}{2}\,\mathrm{angleExtent}` to
    :math:`90^\circ + \tfrac{1}{2}\,\mathrm{angleExtent}`, between the inner and
    outer radii. With ``radiusInner=0`` it is a sector whose corner is the centre.

    Parameters
    ----------
    radiusOuter : float, optional
        The outer radius of the annular segment. Default is 1.0.
    radiusInner : float, optional
        The inner radius of the annular segment, or 0 for a sector of a disc.
        Default is 0.547.
    angleExtent : float, optional
        The angular extent of the segment in degrees, strictly between 0 and
        180. Default is 45.
    cellSize : float, optional
        The target size for the mesh elements. Default is 0.1.
    centre : bool, optional
        Not used: the centre point is marked as ``Centre`` whenever
        ``radiusInner=0``.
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

    Returns
    -------
    Mesh
        A 2D mesh with boundaries:

        - ``Lower``: inner arc at :math:`r = r_{inner}` (when :math:`r_{inner} > 0`)
        - ``Upper``: outer arc at :math:`r = r_{outer}`
        - ``Right``: the radial edge at the smaller angle,
          :math:`90^\circ - \tfrac{1}{2}\,\mathrm{angleExtent}`
        - ``Left``: the radial edge at the larger angle,
          :math:`90^\circ + \tfrac{1}{2}\,\mathrm{angleExtent}`
        - ``Centre``: the centre point (when :math:`r_{inner} = 0`)

    Examples
    --------
    A quarter annulus spanning 45 to 135 degrees:

    >>> mesh = uw.meshing.SegmentofAnnulus(
    ...     radiusOuter=2.0,
    ...     radiusInner=1.0,
    ...     angleExtent=90.0,
    ...     cellSize=0.05,
    ... )

    A quarter disc, with its corner at the centre:

    >>> mesh = uw.meshing.SegmentofAnnulus(
    ...     radiusOuter=1.0, radiusInner=0.0, angleExtent=90.0, cellSize=0.05
    ... )
    """

    uw.discretisation.Mesh._require_straight_sided_cells(degree)

    # Convert unit-aware quantities to non-dimensional units
    radiusOuter = uw.scaling._length_in_model_units(radiusOuter, "radiusOuter")
    radiusInner = uw.scaling._length_in_model_units(radiusInner, "radiusInner")
    cellSize = uw.scaling._length_in_model_units(cellSize, "cellSize")
    # angleExtent is in degrees, not a length - don't convert

    if radiusInner < 0:
        raise ValueError(
            f"radiusInner must be 0 (a sector of a disc) or positive, got {radiusInner}."
        )
    # at 180 degrees the two radial edges of a sector would be one straight line
    if not (0 < angleExtent < 180):
        raise ValueError(
            f"angleExtent must be strictly between 0 and 180 degrees, got {angleExtent}."
        )

    class boundaries(Enum):
        Lower = 1
        Upper = 2
        Left = 3
        Right = 4
        Centre = 10

    if filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_SegmentOfAnnulus_ro{radiusOuter}_ri{radiusInner}_extent{angleExtent}_csize{cellSize}.msh"
    else:
        uw_filename = filename

    if uw.mpi.rank == 0:
        import gmsh

        gmsh.initialize()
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
        write_gmsh(uw_filename)
        gmsh.finalize()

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
        uw_filename,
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
    radiusOuter = uw.scaling._length_in_model_units(radiusOuter, "radiusOuter")
    radiusInner = uw.scaling._length_in_model_units(radiusInner, "radiusInner")
    cellSizeOuter = uw.scaling._length_in_model_units(cellSizeOuter, "cellSizeOuter")
    if cellSizeInner is not None:
        cellSizeInner = uw.scaling._length_in_model_units(cellSizeInner, "cellSizeInner")
    # spokes is a count, not a length - don't convert

    class boundaries(Enum):
        Lower = 10
        LowerPlus = 11
        Upper = 20
        UpperPlus = 21
        Centre = 1
        Spokes = 99

    if filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_ro{radiusOuter}_ri{radiusInner}_csize{cellSizeOuter}.msh"
    else:
        uw_filename = filename

    if cellSizeInner is None:
        cellSizeInner = cellSizeOuter

    if uw.mpi.rank == 0:
        import gmsh

        gmsh.initialize()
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

        write_gmsh(uw_filename)

        # We need to build the plex here in order to make some changes
        # before the mesh gets built

        plex_0 = gmsh2dmplex(
            uw_filename,
            useMultipleTags=True,
            useRegions=True,
            markVertices=True,
            comm=PETSc.COMM_SELF,
        )

        # Composite label - upper + wedge slices

        ul = plex_0[1].getLabel(boundaries.Upper.name)
        sl = plex_0[1].getLabel(boundaries.Spokes.name)

        ul_is = ul.getStratumIS(boundaries.Upper.value)
        sl_is = sl.getStratumIS(boundaries.Spokes.value)

        new_is = ul_is.union(sl_is)

        plex_0[1].createLabel(boundaries.UpperPlus.name)
        both_lab = plex_0[1].getLabel(boundaries.UpperPlus.name)
        both_lab.setStratumIS(boundaries.UpperPlus.value, new_is)

        if radiusInner > 0.0:
            ll = plex_0[1].getLabel(boundaries.Lower.name)
            sl = plex_0[1].getLabel(boundaries.Spokes.name)

            ll_is = ll.getStratumIS(boundaries.Lower.value)
            sl_is = sl.getStratumIS(boundaries.Spokes.value)

            new_is = ll_is.union(sl_is)

            plex_0[1].createLabel(boundaries.LowerPlus.name)
            both_lab = plex_0[1].getLabel(boundaries.LowerPlus.name)
            both_lab.setStratumIS(boundaries.LowerPlus.value, new_is)

        ####

        viewer = PETSc.ViewerHDF5().create(uw_filename + ".h5", "w", comm=PETSc.COMM_SELF)

        viewer(plex_0[1])
        viewer.destroy()

    # Every rank reads this file next, collectively. Wait until rank 0 has
    # written and closed it.
    uw.mpi.barrier()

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
        uw_filename + ".h5",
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
    radiusOuter = uw.scaling._length_in_model_units(radiusOuter, "radiusOuter")
    radiusInternal = uw.scaling._length_in_model_units(radiusInternal, "radiusInternal")
    radiusInner = uw.scaling._length_in_model_units(radiusInner, "radiusInner")
    cellSize = uw.scaling._length_in_model_units(cellSize, "cellSize")
    if cellSize_Outer is not None:
        cellSize_Outer = uw.scaling._length_in_model_units(cellSize_Outer, "cellSize_Outer")
    if cellSize_Inner is not None:
        cellSize_Inner = uw.scaling._length_in_model_units(cellSize_Inner, "cellSize_Inner")
    if cellSize_Internal is not None:
        cellSize_Internal = uw.scaling._length_in_model_units(cellSize_Internal, "cellSize_Internal")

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

    if filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_annulus_internalBoundary_rO{radiusOuter}rInt{radiusInternal}_rI{radiusInner}_csize{cellSize}_csizefs{cellSize_Outer}.msh"
    else:
        uw_filename = filename

    if uw.mpi.rank == 0:
        import gmsh

        gmsh.initialize()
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
        write_gmsh(uw_filename)
        gmsh.finalize()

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
        uw_filename,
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
    radiusUpper = uw.scaling._length_in_model_units(radiusUpper, "radiusUpper")
    radiusInternal = uw.scaling._length_in_model_units(radiusInternal, "radiusInternal")
    radiusLower = uw.scaling._length_in_model_units(radiusLower, "radiusLower")
    cellSize = uw.scaling._length_in_model_units(cellSize, "cellSize")
    if cellSize_Upper is not None:
        cellSize_Upper = uw.scaling._length_in_model_units(cellSize_Upper, "cellSize_Upper")
    if cellSize_Lower is not None:
        cellSize_Lower = uw.scaling._length_in_model_units(cellSize_Lower, "cellSize_Lower")
    if cellSize_Internal is not None:
        cellSize_Internal = uw.scaling._length_in_model_units(cellSize_Internal, "cellSize_Internal")
    if cellSize_Centre is not None:
        cellSize_Centre = uw.scaling._length_in_model_units(cellSize_Centre, "cellSize_Centre")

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

    if filename is None:
        if uw.mpi.rank == 0:
            os.makedirs(mesh_file_dir(), exist_ok=True)

        uw_filename = f"{mesh_file_dir()}/uw_disc_internalBoundaries_rO{radiusUpper}rInt{radiusInternal}_rI{radiusLower}_csize{cellSize}_csizefs{cellSize_Upper}.msh"
    else:
        uw_filename = filename

    if uw.mpi.rank == 0:
        import gmsh

        gmsh.initialize()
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
        write_gmsh(uw_filename)
        gmsh.finalize()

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
        uw_filename,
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
