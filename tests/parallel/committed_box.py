"""A 2-D box mesh read from a committed gmsh file, for parallel tests whose serial
baseline must not depend on the platform.

``UnstructuredSimplexBox(regular=False)`` asks gmsh for an unstructured mesh, and
gmsh's unstructured mesher does not give the same mesh on every platform (the same
gmsh version gave a different mesh, and so a different serial answer, on an HPC
cluster). A regular mesh would remove the difference but also the irregularity some
tests need (a partition-dependent cell size is invisible on a regular mesh, #687).
So the irregular mesh is generated once, committed next to the test, and read here
with the arguments ``UnstructuredSimplexBox`` passes to ``Mesh``: the same boundary
labels and normals, the clamp of coordinates onto the faces, the box-face surfaces
and the analytic closure.

The files were made with ``UnstructuredSimplexBox(minCoords, maxCoords, cellSize,
regular=False, filename=...)`` (gmsh 4.15.2, a Linux workstation); ``make()`` below
regenerates one, which changes the mesh, so the test's serial baseline must be
re-recorded with it.
"""
import os
from enum import Enum

import sympy

import underworld3 as uw

HERE = os.path.dirname(os.path.abspath(__file__))


class _Boundaries(Enum):
    Bottom = 11
    Top = 12
    Right = 13
    Left = 14


class _Normals(Enum):
    Bottom = sympy.Matrix([0, 1])
    Top = sympy.Matrix([0, 1])
    Right = sympy.Matrix([1, 0])
    Left = sympy.Matrix([1, 0])


def committed_box(name, minCoords, maxCoords, qdegree=2, refinement=None, degree=1):
    """The committed mesh ``tests/parallel/<name>.msh`` of the box minCoords-maxCoords."""
    from underworld3.coordinates import CoordinateSystemType
    from underworld3.meshing.bounding_surface import register_box_face_surfaces

    def to_bounds(coords):
        for axis in range(2):
            coords[coords[:, axis] < minCoords[axis], axis] = minCoords[axis]
            coords[coords[:, axis] > maxCoords[axis], axis] = maxCoords[axis]
        return coords

    # read a copy in the mesh cache: the import writes an HDF5 copy beside the
    # file it reads, which should not land in the source tree. The copy goes to a
    # name of this process's own and is renamed into place, so another job that
    # shares the cache reads the old file or the new one, never half of one
    # (as _gmsh_to_h5 does for its output, #563).
    import shutil
    from underworld3.meshing._mesh_files import mesh_file_dir

    copy = os.path.join(mesh_file_dir(), f"committed_{name}.msh")
    if uw.mpi.rank == 0:
        os.makedirs(mesh_file_dir(), exist_ok=True)
        scratch = f"{copy}.{os.getpid()}.part"
        shutil.copyfile(os.path.join(HERE, f"{name}.msh"), scratch)
        os.replace(scratch, copy)
    uw.mpi.barrier()
    mesh = uw.discretisation.Mesh(
        copy,
        degree=degree,
        qdegree=qdegree,
        boundaries=_Boundaries,
        boundary_normals=_Normals,
        coordinate_system_type=CoordinateSystemType.CARTESIAN,
        useMultipleTags=True,
        useRegions=True,
        markVertices=True,
        refinement=refinement,
        refinement_callback=None,
        return_coords_to_bounds=to_bounds,
    )
    register_box_face_surfaces(mesh, minCoords, maxCoords)
    mesh._declare_analytic_closure_exact()
    return mesh


def make(name, minCoords, maxCoords, cellSize):
    """Regenerate ``<name>.msh`` (changes the mesh: re-record the baseline)."""
    return uw.meshing.UnstructuredSimplexBox(minCoords=minCoords, maxCoords=maxCoords,
                                             cellSize=cellSize, regular=False,
                                             filename=os.path.join(HERE, f"{name}.msh"))
