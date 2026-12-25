r"""A solve whose initial residual is exactly zero is converged, at once.

A body at rest (no load, zero boundary data) has the residual zero at the zero
guess. The convergence target is ``max(rtol * ||F_ref||, atol)``; on the saddle
point ``atol`` is zero, so the target was zero, PETSc's absolute test
(``||F|| < atol``) is strict, and the solve went on to a Newton step of zero
length, which the line search rejected: ``DIVERGED_LINE_SEARCH`` after no
iteration, with the answer (zero) right (measured 2026-12-15, plain Stokes; the
elastic mixed form inherits it). The vector solvers' ``atol`` is positive and
they converged. Now an exactly zero initial residual is converged; a residual
that is not zero is untouched (the solution hashes of the standard cases are
the same before and after).
"""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _global_max(local):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def test_a_stokes_solve_at_rest_converges_in_no_iterations():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.add_essential_bc([0.0, 0.0], "Bottom")
    stokes.solve()
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 0
    assert _global_max(np.abs(np.asarray(stokes.u.array)).max(initial=0.0)) == 0.0
    assert _global_max(np.abs(np.asarray(stokes.p.array)).max(initial=0.0)) == 0.0


def test_a_load_after_rest_is_still_solved():
    """The same solver, loaded after the solve at rest, solves the load: the
    exactly-zero case leaves no tolerance behind."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.add_essential_bc([0.0, 0.0], "Bottom")
    stokes.add_essential_bc([0.0, 0.0], "Top")
    stokes.add_essential_bc([0.0, None], "Left")
    stokes.add_essential_bc([0.0, None], "Right")
    stokes.solve()
    assert stokes.snes.getConvergedReason() > 0
    stokes.bodyforce = [0.0, -1.0]
    stokes.solve()
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() >= 1
    target = stokes._convergence_reference["target"]
    assert target > 1.0e-12 * stokes._convergence_reference["F_ref"]
