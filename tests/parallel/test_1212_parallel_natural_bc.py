"""Parallel (MPI) test: a natural (Neumann) BC on SNES_MixedField.

The natural-BC path registers a boundary residual and per-column Jacobian blocks
against a DMLabel. On a partitioned mesh some ranks hold no facets on the
boundary carrying the condition, so the registration must be correct on ranks
whose label is present but locally empty.

Problem: Laplace with F1 = grad(T), T = 0 on the left, unit flux on the right.
Exact solution T = -x, so accuracy is checkable rather than merely convergence —
a silently dropped surface term still converges, just to the wrong field.

Run:

    mpirun -n 2 python -m pytest test_1212_parallel_natural_bc.py

Asserts:
  1. Every rank converges.
  2. The global max|T + x| is below 1e-10.
  3. At least one rank holds the boundary (otherwise the test is vacuous).

Do NOT set ksp_type / pc_type here. UW3's solvers own those settings and
petsc_options["ksp_rtol"] is silently overridden; forcing a factorisation from
outside produced wrong, non-deterministic answers. Use ``solver.tolerance``.
"""

import numpy as np
import pytest
import sympy
from mpi4py import MPI

import underworld3 as uw


pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_3, pytest.mark.tier_a]

comm = uw.mpi.comm
rank = uw.mpi.rank


def test_parallel_natural_bc_is_registered_on_every_rank():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0, 0), maxCoords=(1, 1), qdegree=4
    )
    T = uw.discretisation.MeshVariable("T_nat_par", mesh, 1, degree=2, continuous=True)
    x, y = mesh.X
    flux = sympy.Matrix([[sympy.diff(T.sym[0], x), sympy.diff(T.sym[0], y)]])

    solver = uw.systems.SNES_MixedField(
        mesh, fields=(T,), residuals=((sympy.Matrix([0]), flux),), field_names=("T",)
    )
    solver.add_dirichlet_bc(0.0, "Left", field_id=0)
    solver.add_natural_bc(1.0, "Right", field_id=0)
    solver.tolerance = 1.0e-10
    solver.solve(zero_init_guess=True)

    # Points this rank holds that carry the natural-condition boundary label.
    right_label = mesh.dm.getLabel("Right")
    right_value = mesh.boundaries["Right"].value
    section = mesh.dm.getCoordinateSection()
    local_label_points = 0
    if right_label is not None:
        for point in range(*section.getChart()):
            if right_label.getValue(point) == right_value:
                local_label_points += 1
    total_label_points = comm.allreduce(local_label_points, op=MPI.SUM)

    coords = np.asarray(T.coords)
    values = np.asarray(T.array)[:, 0, 0]
    local_error = float(np.max(np.abs(values - (-coords[:, 0])))) if values.size else 0.0
    global_error = comm.allreduce(local_error, op=MPI.MAX)
    converged = int(solver.snes.getConvergedReason()) > 0

    uw.pprint(
        0,
        f"rank {rank}: right-boundary points={local_label_points} converged={converged} "
        f"local max|T+x|={local_error:.3e}",
    )
    uw.pprint(0, f"total right-boundary points across ranks = {total_label_points}")
    uw.pprint(0, f"global max|T+x| = {global_error:.3e}")

    assert converged, f"rank {rank} did not converge"
    assert total_label_points > 0, "no rank holds the natural-condition boundary"
    assert global_error < 1.0e-10, f"natural BC error {global_error:g} too large"
    uw.pprint(0, "PASS: natural BC exact on every rank")
