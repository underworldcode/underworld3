"""Check PETSc prolongation on both links of a refined in-memory shell."""

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc

import underworld3 as uw
from underworld3.cython.petsc_discretisation import petsc_dm_set_regular_refinement

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


def _nodal_values(dm, vertex_values, degree):
    """Evaluate a power of a P1 field at vertex and edge nodes."""
    section = dm.getLocalSection()
    local = dm.createLocalVec()
    start, end = dm.getDepthStratum(0)
    data = local.array
    for v in range(start, end):
        data[section.getOffset(v)] = vertex_values[v - start] ** degree
    if degree == 2:
        for e in range(*dm.getDepthStratum(1)):
            a, b = dm.getCone(e)
            midpoint = (vertex_values[a - start] + vertex_values[b - start]) / 2
            data[section.getOffset(e)] = midpoint**2
    del data
    result = dm.createGlobalVec()
    dm.localToGlobal(local, result, addv=PETSc.InsertMode.INSERT_VALUES)
    local.destroy()
    return result


def test_refined_shell_prolongation():
    """P2 prolongation of u² must equal the square of prolonged P1 u."""
    mesh = uw.meshing.SphericalShell(
        radiusInner=0.5, cellSize=0.3, refinement=2, in_memory=True,
        parallel_partition="morton", hxt_ranks=8 if MPI.COMM_WORLD.size >= 8 else None,
    )
    assert len(mesh.dm_hierarchy) == 3
    for coarse, fine in zip(mesh.dm_hierarchy, mesh.dm_hierarchy[1:]):
        x = coarse.getCoordinatesLocal().array.reshape(-1, 3)
        u = x @ np.array([1.0, 0.5, -0.75])
        for degree in (1, 2):
            prefix = "uw_test_transfer_"
            key = prefix + "petscspace_degree"
            options = PETSc.Options()
            options[key] = degree
            try:
                fe = PETSc.FE().createDefault(3, 1, True, 2, prefix, PETSc.COMM_SELF)
            finally:
                del options[key]
            a, b = coarse.clone(), fine.clone()
            for dm in (a, b):
                dm.addField(fe)
                dm.createDS()
            b.setCoarseDM(a)
            petsc_dm_set_regular_refinement(b)
            matrix, scale = a.createInterpolation(b)
            source = _nodal_values(a, u, degree)
            target = b.createGlobalVec()
            matrix.mult(source, target)
            if degree == 1:
                # Use the nested reference coordinates. Smoothing and projecting
                # the fine boundary move physical vertices away from midpoints.
                local = b.createLocalVec()
                b.globalToLocal(target, local)
                section = b.getLocalSection()
                data = local.array
                prolonged = np.array([data[section.getOffset(v)]
                                      for v in range(*b.getDepthStratum(0))])
                del data
                local.destroy()
            else:
                expected = _nodal_values(b, prolonged, degree)
                target.axpy(-1, expected)
                assert target.norm(PETSc.NormType.NORM_INFINITY) < 1.0e-11
                expected.destroy()
            source.set(1.0)
            matrix.mult(source, target)
            target.shift(-1.0)
            assert target.norm(PETSc.NormType.NORM_INFINITY) < 1.0e-11
            for obj in (source, target, scale, matrix, b, a, fe):
                if obj is not None:
                    obj.destroy()
